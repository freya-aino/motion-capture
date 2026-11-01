# 04 Models and Training

Status: draft · Owner: freya · Last revised: 2026-11-01

## Stack
- **Burn** as the tensor/autodiff/NN framework, with:
  - `burn-wgpu` (CubeCL) as the primary GPU backend: Vulkan (NVIDIA/AMD/Intel), Metal (Apple), DX12 (Windows).
  - `burn-ndarray` (CPU) for unit tests and golden tests.
  - `burn-autodiff` for training, `burn-fusion` where it helps.
- Backend-generic model code (`B: Backend`) so the same model compiles for training (autodiff) and inference.
- No CUDA-only dependencies. Vendor-specific backends (e.g. CUDA/ROCm) MAY be optional features for speed but are never required for correctness.

## Vendor-agnostic validation
CI/test matrix: CPU (always), Vulkan (software or hardware runner), and manually run Metal/DX12. Each model has a numerical test comparing outputs to the CPU backend within a tolerance. M1 contains a **performance gate**: face detector training throughput on wgpu must be within an agreed factor of the PyTorch baseline, otherwise revisit the stack decision.

## Backbones
Strategy: reuse best-practice pretrained backbones rather than training from scratch.
1. Pick a small set (start: ConvNeXtV2-atto as in the prototype; candidates: ConvNeXt/EfficientNet/RepViT family for speed).
2. Port architecture to Burn; convert weights from timm/PyTorch via `safetensors` (preferred) or ONNX import; a one-off Python script in `tools/` does the export, the Rust side only reads files.
3. Verify with a parity test: same input tensor → feature maps within tolerance of the PyTorch outputs (golden tensors stored in the repo/test assets).
4. Fine-tune with the **two-step recipe** from the prototype: (a) freeze backbone, train head until converged; (b) unfreeze and fine-tune the whole network with a lower learning rate.

## Heads and layers to port
See the port table in [08](08-roadmap-and-migration.md). Core: `ConvBlock`, `C2f`, `SPPF`, `Detection`, `PyramidTransformer`, `LL_LM_Attention`, `PyramidTransformerHead` (multi-scale residual refinement), positional encodings, and a `VQVAE` for the motion/latent prior.

## Losses and optimisation
- Box: Wise-IoU / EIoU family (port `IouLoss`), L1 on keypoints with residual supervision at every refinement stage.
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

## Open questions
- Is converting through safetensors enough for all chosen backbones, or will some need ONNX import?
- Does Burn's wgpu backend support all ops needed (deformable attention is on the reading list)? Spike in M1.
- Which dataset licences allow the intended use (see 09)?
- MLflow compatibility worth the effort, or plain metric files only?
