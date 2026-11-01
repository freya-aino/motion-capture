# 04 Models and Training

Status: draft · Owner: freya · Last revised: 2026-11-01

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

### Object storage
Datasets and checkpoints are addressed by string keys through `ObjectStore` (`get`, `put`, `list`). Implemented: `LocalStore`, `MemoryStore`. The planned dataset source is an S3-compatible bucket from a service: an `S3Store` implementing `ObjectStore` is a pending task that needs the service's endpoint, addressing style (path vs virtual-host) and credential mechanism. Training then needs no code change beyond constructing that store.

## Vendor-agnostic validation
CI/test matrix: CPU `flex` (always), Vulkan (software or hardware runner), and manually run Metal/DX12. Each model has a numerical test comparing outputs to the CPU backend within a tolerance. Status (M1): the `wgpu` feature compiles; no GPU run has been done yet. M1 contains a **performance gate**: face detector training throughput on wgpu must be within an agreed factor of the PyTorch baseline, otherwise revisit the stack decision.

## Backbones
Strategy: reuse best-practice pretrained backbones rather than training from scratch.
1. Pick a small set (start: ConvNeXtV2-atto as in the prototype; candidates: ConvNeXt/EfficientNet/RepViT family for speed).
2. Port architecture to Burn; convert weights from timm/PyTorch via `safetensors` (preferred) or ONNX import; a one-off Python script in `tools/` does the export, the Rust side only reads files.
3. Verify with a parity test: same input tensor → feature maps within tolerance of the PyTorch outputs (golden tensors stored in the repo/test assets).
4. Fine-tune with the **two-step recipe** from the prototype: (a) freeze backbone, train head until converged; (b) unfreeze and fine-tune the whole network with a lower learning rate.

## Heads and layers to port
See the port table in [08](08-roadmap-and-migration.md). Core: `ConvBlock`, `C2f`, `SPPF`, `Detection`, `PyramidTransformer`, `LL_LM_Attention`, `PyramidTransformerHead` (multi-scale residual refinement), positional encodings, and a `VQVAE` for the motion/latent prior.

## Losses and optimisation
- Box: Wise-IoU / EIoU family (port `IouLoss`), L1 on keypoints with residual supervision at every refinement stage. Oracle: `mocap_train::loss`; tensor version: `mocap_burn::iou` (tested for equality, including SIoU only in the oracle).
- Deviations from the legacy loss (documented in `mocap-burn/src/trainer.rs`): slot-aligned pairing of predictions and targets (legacy broadcast each prediction row against all target rows); degenerate predictions get an L1 penalty instead of being dropped; static shapes via masking.
- Optimiser: SGD with momentum; **SAM** (sharpness-aware) wrapper ported as a Burn optimiser adaptor; cosine LR annealing; optional mixed precision where the backend supports f16.
- Known prototype recipe values (starting point): lr 0.1, momentum 0.9, weight decay 5e-4, rho 0.4 (adaptive), 50 epochs, cosine to 1e-5, batch 64, 224×224 input.

## Data layer
Rust readers for: WIDER Face, CelebA, WFLW, COCO 2017 (person keypoints, whole-body, panoptic), MPII, HAKE-Large; FreiHAND/COFW as hand/face extras. Requirements:
- Dataset roots come from config, not constants.
- Each dataset implements a common `Dataset` trait returning an image tensor and a typed annotation struct; a `Combined` adaptor concatenates datasets (as `CombinedDataset` in the prototype).
- Image decode and augmentation on CPU worker threads with prefetch; augmentations ported: colour jitter, Gaussian blur, elastic, posterize, sharpness, autocontrast, plus geometric ones with consistent annotation transforms.
- **Feature cache**: optional precomputed backbone features on disk (replaces `dataset_embedding.py`) for head-only training.
- Train/val split by fixed seed and stored split file to make experiments reproducible.

## Training infrastructure
- Training loop in `mocap-train` using Burn's learner abstractions where suitable, otherwise a custom loop (needed for SAM's two-step closure).
- Checkpointing: best-by-validation-metric plus last; resumable runs (the prototype had this commented out).
- Experiment tracking: structured `tracing` logs plus metrics written to disk (and optionally MLflow-compatible output, since the prototype used MLflow).
- CLI: `mocap train <config.toml>`, `mocap eval`, `mocap export`.

## Inference
Same model code, no autodiff. Weights loaded from a Burn record/safetensors file. Optional quantisation (f16/int8) evaluated per model. Inference engine batches across subjects/cameras.

## Known legacy quirks found while porting
- The sinusoidal tables of `PyramidTransformer`/`LL_LM_Attention` are built with `d_model = length` and the sinusoid running over channels (argument order swapped). Ported faithfully (`mocap_vision::posenc::pyramid_positional_table`); whether to fix it is a modelling decision.
- The head's initial predictor uses `C2f(..., 2, ...)` where the third argument is the kernel size, so the feature map shrinks by 4 in total; the deepest map must be at least 5x5 (validated).
- PyTorch `MultiheadAttention` defaults to no dropout, Burn defaults to 0.1; the port sets 0.
- The head's outputs end in LayerNorm (`LN(attn) + previous`), so predictions start at unit scale (values around ±1..5) while targets are normalised to `[0, 1]`. With a from-scratch backbone on a handful of synthetic images the port reduces the loss but does **not** yet learn to localise (IoU stays ~0.005 after 150 steps on a fixed batch). Open: whether a pretrained backbone, a final output scaling/sigmoid, or the legacy lr 0.1 + SAM recipe is what makes the prototype work. Resolve with real data in M1 before anything else is built on this head.
- The legacy validity test (`|area| > eps`) accepts inverted boxes. The port requires positive width and height and applies an L1 pull to the target for invalid predictions.
- On an autodiff device, BatchNorm running statistics are only materialised by `Module::valid()`. Checkpoints are therefore recorded from `valid()` (found by a failing round-trip test).

## Open questions
- Is converting through safetensors enough for all chosen backbones, or will some need ONNX import?
- Does Burn's wgpu backend support all ops needed (deformable attention is on the reading list)? Spike in M1.
- Which dataset licences allow the intended use (see 09)?
- MLflow compatibility worth the effort, or plain metric files only?
