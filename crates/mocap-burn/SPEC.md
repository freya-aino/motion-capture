# mocap-burn

Status: draft · Owner: freya · Last revised: 2026-11-06

## Stack
- **Burn 0.22** as the tensor/autodiff/NN framework. Burn 0.22 uses a runtime-dispatched API: `Tensor<D>` and modules carry no backend type parameter, and the backend is chosen by the `Device` (`Device::flex()`, `Device::wgpu(..)`, `.autodiff()`).
  - `wgpu` feature (CubeCL): the primary GPU backend. Vulkan (NVIDIA/AMD/Intel), Metal (Apple), DX12 (Windows).
  - `flex` feature: pure-Rust CPU backend for unit tests and golden tests. (`ndarray` is deprecated in Burn 0.22.)
- No CUDA-only dependencies. Vendor-specific backends (e.g. CUDA/ROCm) MAY be optional features for speed but are never required for correctness.

### Framework seam (decided in M1)
Only the `mocap-burn` crate may depend on Burn. Everything else is framework-free:
- `mocap-data`: primitive data model (`TensorF32` = shape + flat `Vec<f32>`, `ImageBuf`, `BBox`, `Sample`/`Example`/`Batch`), the `Dataset` and `ObjectStore` traits, WIDER Face reader, preprocessing, seeded augmentation, deterministic splits and loader.
- `mocap-train`: the `TrainBackend` trait (`train_step`, `eval_step`, `predict`, `save_state`, `load_state`), cosine LR schedule, checkpoint envelope with resume, the `fit` loop, detection metrics and a scalar **reference implementation** of the IoU-family losses used as an oracle.
- `mocap-vision`: architecture configs with eager shape validation and constant tables (positional encodings).
- `mocap-burn`: layers, head, backbone, tensor-side losses and `BurnTrainer: TrainBackend`.

Switching framework means writing one new crate that implements `TrainBackend` and passes the same oracle tests; no dataset, loader, loop or checkpoint code changes. State crossing the seam is opaque bytes plus plain tensors.


## Vendor-agnostic validation
CI/test matrix: CPU `flex` (always), Vulkan (software or hardware runner), and manually run Metal/DX12. Each model has a numerical test comparing outputs to the CPU backend within a tolerance. Status (M1): the `wgpu` feature compiles; no GPU run has been done yet. M1 contains a **performance gate**: face detector training throughput on wgpu must be within an agreed factor of the PyTorch baseline, otherwise revisit the stack decision.

## Backbones
Strategy: reuse best-practice pretrained backbones rather than training from scratch.
1. Pick a small set per tier: **Transfer** is backbone-agnostic by measurement (ConvNeXt V2, DINOv2/DINOv3 ViTs, Sapiens as options; ViT support needs attention, positional embeddings and large-token inference in Burn); **Live** is whichever candidate wins the robustness bake-off ([vision survey](../../docs/research/vision-survey.md)), DINO-pretrained small models first. CNN details: ([vision survey](../../docs/research/vision-survey.md)): **ConvNeXt V2** for Transfer (start: V2-atto as in the prototype) and a **re-parameterised RepViT-class or MobileNetV4-class** student for Live, distilled from it. Heads: RTMDet-Ins-style segmentation, RTMW-style keypoints (coordinate classification), Multi-HMR-style SMPL-X. Port architectures, not AGPL code.
2. Port architecture to Burn; convert weights from timm/PyTorch via `safetensors` (preferred) or ONNX import; a one-off Python script in `tools/` does the export, the Rust side only reads files.
3. Verify with a parity test: same input tensor → feature maps within tolerance of the PyTorch outputs (golden tensors stored in the repo/test assets).
4. Fine-tune with the **two-step recipe** from the prototype: (a) freeze backbone, train head until converged; (b) unfreeze and fine-tune the whole network with a lower learning rate.

Fine-tuning modes: two-step freeze/unfreeze, frozen backbone with lightweight adapters, low-rank adapters for large ViTs, and distillation from ViT teachers into CNN students. Re-parameterisation: multi-branch blocks train and are folded into plain convolutions at export, so inference graphs are fixed and quantisation-friendly. Op coverage to verify in Burn/CubeCL: depthwise conv, LayerNorm, GELU, GRN, RoIAlign.

## Heads and layers to port
See the port table in [roadmap](../../docs/roadmap.md). Core: `ConvBlock`, `C2f`, `SPPF`, `Detection`, `PyramidTransformer`, `LL_LM_Attention`, `PyramidTransformerHead` (multi-scale residual refinement), positional encodings, and a `VQVAE` for the motion/latent prior.

## Losses and optimisation
- Box: Wise-IoU / EIoU family (port `IouLoss`), L1 on keypoints with residual supervision at every refinement stage. Oracle: `mocap_train::loss`; tensor version: `mocap_burn::iou` (tested for equality, including SIoU only in the oracle).
- Deviations from the legacy loss (documented in `mocap-burn/src/trainer.rs`): slot-aligned pairing of predictions and targets (legacy broadcast each prediction row against all target rows); degenerate predictions get an L1 penalty instead of being dropped; static shapes via masking.
- Optimiser: SGD with momentum; **SAM** (sharpness-aware) wrapper ported as a Burn optimiser adaptor; cosine LR annealing; optional mixed precision where the backend supports f16.
- Known prototype recipe values (starting point): lr 0.1, momentum 0.9, weight decay 5e-4, rho 0.4 (adaptive), 50 epochs, cosine to 1e-5, batch 64, 224×224 input.


## Inference
Same model code, no autodiff. Weights loaded from a Burn record/safetensors file. Optional quantisation (f16/int8) evaluated per model. Inference engine batches across subjects/cameras.

## Known legacy quirks found while porting
- The sinusoidal tables of `PyramidTransformer`/`LL_LM_Attention` are built with `d_model = length` and the sinusoid running over channels (argument order swapped). Ported faithfully (`mocap_vision::posenc::pyramid_positional_table`); whether to fix it is a modelling decision.
- The head's initial predictor uses `C2f(..., 2, ...)` where the third argument is the kernel size, so the feature map shrinks by 4 in total; the deepest map must be at least 5x5 (validated).
- PyTorch `MultiheadAttention` defaults to no dropout, Burn defaults to 0.1; the port sets 0.
- The head's outputs end in LayerNorm (`LN(attn) + previous`), so raw predictions have unit scale (values around ±1..5) while targets are normalised to `[0, 1]`; with raw outputs the port reduced the loss but did not localise (IoU ~0.005 after 150 steps on a fixed batch). Resolved by `mocap_burn::model::BoxParam::CenterSize` (default): sigmoid on the four channels, read as `(cx, cy, w, h)`, converted to corners, which also guarantees valid boxes. `BoxParam::Raw` keeps the legacy behaviour. With it a from-scratch backbone overfits four synthetic rectangles to IoU 0.95 in 400 steps (`detector_overfits_four_rectangles`). Whether the legacy recipe worked only because of its pretrained backbone and lr 0.1 is unknown.
- The legacy validity test (`|area| > eps`) accepts inverted boxes. The port requires positive width and height and applies an L1 pull to the target for invalid predictions.
- On an autodiff device, BatchNorm running statistics are only materialised by `Module::valid()`. Checkpoints are therefore recorded from `valid()` (found by a failing round-trip test).


## Model tiers and Live budget
Each model exists as a **Transfer** tier and one or more **Live** tiers (distilled, quantised). Requirements for Live tiers:
- Run within the Live GPU/VRAM budget on `wgpu` ([modes](../../docs/modes.md)); weights and activations are sized up front and the footprint is reported per tier.
- Fixed input shapes, pre-allocated buffers, no allocations on the hot path; f16 and int8 evaluated per model.
- Pass the causality test (no dependence on future frames beyond declared lookahead).
- Distillation losses (output and feature matching against the Transfer teacher) live in `mocap-burn`; the loop is in `mocap-train`.

## Open questions
- Is converting through safetensors enough for all chosen backbones, or will some need ONNX import?
- Does Burn's wgpu backend support all ops needed (deformable attention is on the reading list)? Spike in M1.
