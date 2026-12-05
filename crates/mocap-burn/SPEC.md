# mocap-burn

Status: implemented on CPU, unvalidated · Owner: freya · Last revised: 2026-12-05

## Stack
- **Burn 0.22** as the tensor/autodiff/NN framework. Burn 0.22 uses a runtime-dispatched API: `Tensor<D>` and modules carry no backend type parameter, and the backend is chosen by the `Device` (`Device::flex()`, `Device::wgpu(..)`, `.autodiff()`).
  - `wgpu` feature (CubeCL): the primary GPU backend. Vulkan (NVIDIA/AMD/Intel), Metal (Apple), DX12 (Windows).
  - `flex` feature: pure-Rust CPU backend for unit tests and golden tests. (`ndarray` is deprecated in Burn 0.22.)
- No CUDA-only dependencies. Vendor-specific backends (e.g. CUDA/ROCm) MAY be optional features for speed but are never required for correctness.

### Framework seam (decided in M1, moved to `mocap-nn`)
The seam itself now lives in **[mocap-nn](../mocap-nn/SPEC.md)**, a neutral crate: the mapper
side needs the same framework for its policy networks and may not depend on an extraction crate,
so the shared parts moved there and `tools/check_deps.py` enforces that only `mocap-nn` and
`mocap-burn` name `burn` directly. `mocap-nn` owns `backend` (the one place `Device::flex()` and
`autodiff()` are called), `convert`, the generic `blocks` (`ConvBlock`, `BottleneckBlock`, `C2f`,
`Sppf`, `AttentionBlock`, `constant_table`), `sam`, `optim`, `mlp`, `norm`, `policy`, `ppo` and
`checkpoint`. `mocap-burn` keeps what names a `mocap-vision` or `mocap-train` type: `backbone`,
`convnext`, `head`, `iou`, `model`, `trainer`, and a `layers` holding `PyramidTransformer` and
`LlLmAttention`. `layers` re-exports the moved blocks and `lib.rs` re-exports
`mocap_nn::{convert, sam}`, so the paths this spec used before still resolve.

Everything outside the two Burn crates is framework-free:
- `mocap-data`: primitive data model (`TensorF32` = shape + flat `Vec<f32>`, `ImageBuf`, `BBox`, `Sample`/`Example`/`Batch`), the `Dataset` and `ObjectStore` traits, WIDER Face reader, preprocessing, seeded augmentation, deterministic splits and loader.
- `mocap-train`: the `TrainBackend` trait (`train_step`, `eval_step`, `predict`, `save_state`, `load_state`), cosine LR schedule, checkpoint envelope with resume, the `fit` loop, detection metrics and a scalar **reference implementation** of the IoU-family losses used as an oracle.
- `mocap-vision`: architecture configs with eager shape validation and constant tables (positional encodings).
- `mocap-burn`: layers, head, backbone, tensor-side losses and `BurnTrainer: TrainBackend`.

Switching framework means writing one new crate that implements `TrainBackend` and passes the same oracle tests; no dataset, loader, loop or checkpoint code changes. State crossing the seam is opaque bytes plus plain tensors.


## Vendor-agnostic validation
CI/test matrix: CPU `flex` (always), Vulkan (software or hardware runner), and manually run Metal/DX12. Each model has a numerical test comparing outputs to the CPU backend within a tolerance. Status (M1): the `wgpu` feature compiles; no GPU run has been done yet. M1 contains a **performance gate**: face detector training throughput on wgpu must be within an agreed factor of the PyTorch baseline, otherwise revisit the stack decision.

**Blocked, not skipped:** the development machine has Intel integrated graphics with no Vulkan ICD installed, so the `wgpu` backend cannot be instantiated at all. The throughput gate, the cross-backend numeric agreement test and the VRAM footprint report therefore have no CPU-only stand-in and are waiting on a machine with a working driver — as is the deformable-attention op spike, which is a GPU question. Everything asserted today runs on `flex`.

## Backbones
Strategy: reuse best-practice pretrained backbones rather than training from scratch.
1. Pick a small set per tier: **Transfer** is backbone-agnostic by measurement (ConvNeXt V2, DINOv2/DINOv3 ViTs, Sapiens as options; ViT support needs attention, positional embeddings and large-token inference in Burn); **Live** is whichever candidate wins the robustness bake-off ([vision survey](../../docs/research/vision-survey.md)), DINO-pretrained small models first. CNN details: ([vision survey](../../docs/research/vision-survey.md)): **ConvNeXt V2** for Transfer (start: V2-atto as in the prototype) and a **re-parameterised RepViT-class or MobileNetV4-class** student for Live, distilled from it. Heads: RTMDet-Ins-style segmentation, RTMW-style keypoints (coordinate classification), Multi-HMR-style SMPL-X. Port architectures, not AGPL code.
2. Port architecture to Burn; convert weights from timm/PyTorch via `safetensors` (preferred) or ONNX import; a one-off Python script in `tools/` does the export, the Rust side only reads files.
3. Verify with a parity test: same input tensor → feature maps within tolerance of the PyTorch outputs (golden tensors stored in the repo/test assets). `tests/convnext.rs` holds the harness, factored into `load_golden_pair` and `check_parity`; it skips cleanly when the files are absent, which is the state here (no PyTorch environment, no network). What is asserted without them: the harness runs end to end against synthetic golden files the test writes itself — self-consistent rather than authoritative, but the same code path, file names, tensor names, shape checks and tolerance — and it reports the first missing tensor, a wrong golden and a misshapen golden by name rather than passing. Separately, dropping any one tensor `tools/export_timm.py` writes makes the loader fail and name it, so a renamed weight cannot leave a layer silently randomly initialised, and a test reads the exporter script to pin the names the two sides share. `--random-init` is enough to generate the files and needs no pretrained download.
4. Fine-tune with the **two-step recipe** from the prototype: (a) freeze backbone, train head until converged; (b) unfreeze and fine-tune the whole network with a lower learning rate.

Fine-tuning modes: two-step freeze/unfreeze, frozen backbone with lightweight adapters, low-rank adapters for large ViTs, and distillation from ViT teachers into CNN students. Re-parameterisation: multi-branch blocks train and are folded into plain convolutions at export, so inference graphs are fixed and quantisation-friendly. Op coverage to verify in Burn/CubeCL: depthwise conv, LayerNorm, GELU, GRN, RoIAlign.

## Heads and layers to port
See the port table in [roadmap](../../docs/roadmap.md).

**Landed.** `ConvBlock`, `BottleneckBlock`, `C2f`, `Sppf` and `AttentionBlock` (in
`mocap_nn::blocks`, re-exported from `layers`); `PyramidTransformer` and `LlLmAttention` (in
`layers`, because they name `mocap_vision::posenc`); `PyramidTransformerHead` and the
YOLOv8-style `Detection` (in `head`); `YoloBackbone` and `ConvNextV2` (in `backbone`,
`convnext`); positional encodings as constant tables in `mocap_vision::posenc`. Shape contracts
and a gradient-flow assertion for all of them are in `tests/layers.rs`.

**Not here.** The `VQVAE` for the motion/latent prior belongs in
[mocap-nn](../mocap-nn/SPEC.md), which already lists it as planned. The prior is consumed by the
mapper side (`mocap-rl`/`mocap-style` in the roadmap's port table), and the
[dependency rule](../../docs/architecture.md) forbids the mapper from depending on an extraction
crate — which is exactly why the framework seam moved out of here in the first place. Nothing in
a VQVAE names a `mocap-vision` or `mocap-train` type, so there is no reason for it to be the one
shared network that lives on the extraction side.

## Losses and optimisation
- Box: Wise-IoU / EIoU family (port `IouLoss`), L1 on keypoints with residual supervision at every refinement stage. Oracle: `mocap_train::loss`; tensor version: `mocap_burn::iou` (tested for equality, including SIoU only in the oracle).
- Equality is pinned in `tests/iou.rs` over every kind the tensor version implements (IoU, WIoU, DIoU, EIoU, GIoU, CIoU) and over 256 seeded random boxes plus the awkward cases: zero-area, identical, disjoint, nested, edge-sharing and inverted boxes. **No disagreement was found**: the worst relative deviation is just under 1e-6 (measured by tightening the bound until it fails at 1e-7), so the asserted tolerance is 1e-5 relative. Where the union is zero both implementations return the same kind of non-finite value, which the comparison requires rather than excuses; `trainer::detection_loss` masks such rows before calling in. `SIoU` panics in the tensor version and is asserted to.
- Deviations from the legacy loss (documented in `mocap-burn/src/trainer.rs`): slot-aligned pairing of predictions and targets (legacy broadcast each prediction row against all target rows); degenerate predictions get an L1 penalty instead of being dropped; static shapes via masking.
- Optimiser: SGD with momentum; **SAM** (sharpness-aware) wrapper ported as a Burn optimiser adaptor (`mocap_nn::sam`, two passes in `trainer.rs`); cosine LR annealing; optional mixed precision where the backend supports f16.
- SAM's contract is asserted in `tests/sam.rs`: perturb/restore round-trips every detector parameter for both flag settings, a full two-pass step at lr = 0 leaves the weights where they were (the leftover is 6e-8, the rounding of `w + e - e`), `adaptive` gives radius rho in the |p|-scaled metric rather than the Euclidean one and a visibly different direction, and a SAM-trained detector still descends on the rectangle overfit task.
- Known prototype recipe values (starting point): lr 0.1, momentum 0.9, weight decay 5e-4, rho 0.4 (adaptive), 50 epochs, cosine to 1e-5, batch 64, 224×224 input.


## Inference
Same model code, no autodiff. Weights loaded from a Burn record/safetensors file. Optional quantisation (f16/int8) evaluated per model. Inference engine batches across subjects/cameras.

## Known legacy quirks found while porting
- The sinusoidal tables of `PyramidTransformer`/`LL_LM_Attention` are built with `d_model = length` and the sinusoid running over channels (argument order swapped). Ported faithfully (`mocap_vision::posenc::pyramid_positional_table`); whether to fix it is a modelling decision.
- The head's initial predictor uses `C2f(..., 2, ...)` where the third argument is the kernel size, so the feature map shrinks by 4 in total; the deepest map must be at least 5x5 (validated).
- PyTorch `MultiheadAttention` defaults to no dropout, Burn defaults to 0.1; the port sets 0.
- The head's outputs end in LayerNorm (`LN(attn) + previous`), so raw predictions have unit scale (values around ±1..5) while targets are normalised to `[0, 1]`; with raw outputs the port reduced the loss but did not localise (IoU ~0.005 after 150 steps on a fixed batch). Resolved by `mocap_burn::model::BoxParam::CenterSize` (default): sigmoid on the four channels, read as `(cx, cy, w, h)`, converted to corners, which also guarantees valid boxes. `BoxParam::Raw` keeps the legacy behaviour. With it a from-scratch backbone overfits four synthetic rectangles to IoU 0.95 in 400 steps (`detector_overfits_four_rectangles`). Whether the legacy recipe worked only because of its pretrained backbone and lr 0.1 is unknown.
- The `Detection` head builds the second `ConvBlock` of each branch with kernel size 1 *and* padding 1, so both outputs are two pixels larger than the input map. Ported faithfully (`Detection::output_hw`) and pinned by a test; whether to fix it is a modelling decision, like the swapped table arguments.
- The legacy validity test (`|area| > eps`) accepts inverted boxes. The port requires positive width and height and applies an L1 pull to the target for invalid predictions. `tests/iou.rs` asserts the port's rule on both forms — including the doubly-inverted box whose *positive* area the legacy test accepted — and the mirror case that an inverted target counts as padding rather than a box.
- On an autodiff device, BatchNorm running statistics are only materialised by `Module::valid()`. Checkpoints are therefore recorded from `valid()` (found by a failing round-trip test). The mechanism, worked out while writing `tests/checkpoint.rs`: Burn's `RunningState` holds a *pending* per-thread value from the latest forward pass beside a settled one, `into_record` reads the settled value, and only `sync` folds the pending one in — from `Module::valid()` or `Module::train()`, or when a second forward pass on the same thread pushes the previous one out. Both halves are asserted: a checkpoint carries moved statistics into a freshly seeded model exactly, and a record taken from the training module instead differs by ~3e-2 in inference. If that second test ever passes, Burn has started syncing inside `into_record` and this quirk is stale.
- Two consequences of the same mechanism, which cost time before they were understood:
  - A `ModuleVisitor` sees the running statistics as ordinary float parameters, and SAM's *second* forward pass settles the first pass's pending values, so a whole-module snapshot appears to move by far more than rho within one step. Snapshots that are about weights filter on `is_require_grad`.
  - Deep in `PyramidTransformerHead` some gradients are around 1e-11 while the parameter is ~0.2, so `w - lr * g` is a no-op in f32. "A step moves the parameters" is therefore asserted only where the step is representable, and the count of unrepresentable ones is bounded rather than ignored.


## Model tiers and Live budget
Each model exists as a **Transfer** tier and one or more **Live** tiers (distilled, quantised). Requirements for Live tiers:
- Run within the Live GPU/VRAM budget on `wgpu` ([modes](../../docs/modes.md)); weights and activations are sized up front and the footprint is reported per tier.
- Fixed input shapes, pre-allocated buffers, no allocations on the hot path; f16 and int8 evaluated per model.
- Pass the causality test (no dependence on future frames beyond declared lookahead).
- Distillation losses (output and feature matching against the Transfer teacher) live in `mocap-burn`; the loop is in `mocap-train`.

## Tests
Unusually for this workspace, this crate's tests live in `tests/` rather than beside the code,
because most of them need a device and a trained-for-a-few-steps model:
- `backend.rs` — the detector's shapes, the loss's padding and degenerate-prediction rules, the
  `fit` loop end to end, eval-vs-train agreement once the BatchNorm statistics converge, and
  `detector_overfits_four_rectangles`, the model every learned assertion copies: a **decrease**,
  never an absolute quality bar. The slowest file, around a minute.
- `layers.rs` — shape contracts for every ported block and head, that a step moves every
  parameter whose gradient is representable, and that the positional tables stay constant.
- `iou.rs` — the family against the oracle, and the port's validity rule.
- `sam.rs` — the two-pass step.
- `checkpoint.rs` — the BatchNorm round trip and its failure mode.
- `convnext.rs` — the weight loader and the parity harness (parity itself skips).

No proptest; fixed seeds through `mocap_data::rng::Rng`. Burn's RNG seed is global to the device,
so every file that seeds keeps a `static SERIAL: Mutex<()>` and holds it for the duration of such
a test.

## Open questions
- Is converting through safetensors enough for all chosen backbones, or will some need ONNX import?
- Does Burn's wgpu backend support all ops needed (deformable attention is on the reading list)? Spike in M1, blocked on a machine with a Vulkan driver.
