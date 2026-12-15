# Homemade Motion Capture

> A (mostly cheap) alternative to high-end motion capture for personal use: camera footage in, believable and stylisable character animation out.

## Direction: Rust rewrite

The project is being re-founded as a Rust-native system built around two **decoupled** parts:

1. **Extraction**: hierarchical per-camera extraction (detect → refine → track) and multi-camera fusion, using fine-tuned vision models on [Burn](https://burn.dev) (wgpu, GPU-vendor-agnostic).
2. **Physics mapper + retargeter**: maps noisy mocap, metadata, VAE latents and classifications (e.g. facial expressions) onto an RL-trained, physically constrained rigid-body humanoid, then transfers digital characters onto it. A *style temperature* from 0 (physically realistic) to 1 (fully interpreted: squash and stretch, camera-aware staging, optional text guidance) acts on the mapper's input side.

Two operating modes share one contract: **Transfer** (offline, bidirectional, highest quality; output goes to Blender as animation priors) and **Live** (real time, causal, within 20 % of GPU/CPU/VRAM on a modern gaming PC; engine-ready export). Motion is retargeted through one **Canonical Rig** (humanoid, five-digit hands, Faceit face, Rigify baseline). A Blender addon exposes everything through a local Rust daemon. See [docs/modes.md](docs/modes.md).

## Repository layout
| Path | Contents |
| --- | --- |
| `crates/` | Cargo workspace; each crate documents itself in one file — `SPEC.md` until its registry first empties, `README.md` from then on |
| `docs/` | Cross-cutting specs (vision, architecture, modes, roadmap, open questions), `adr/` decision records and `research/` surveys |
| `addons/blender/` | Blender addon spec and the `mocap_blender` extension package (stub) |
| `config/` | Example configs (`example.toml`, `train.example.toml`) |
| `tools/` | Repo checks (`check_deps.py`, `check_docs.py`, `check_test_counts.py`) and the weight export script |
| `legacy/` | Python/PyTorch prototype, kept as reference |

Every decision is a record in **[docs/adr/](docs/adr/README.md)** — one file, with a status, a date, the alternatives measured and the consequences — and `tools/check_docs.py` refuses a landed work item that depends on a decision still marked `proposed`.

The design lives in **[docs/](docs/README.md)** (cross-cutting) and the spec next to each crate (draft, iterative) — `SPEC.md` until that crate's registry first empties, `README.md` from then on, one-way. Milestone **M0 is done**: the Cargo workspace (`crates/`), config system, Perception Stream schema + validation, CI and the extraction/mapper dependency check (`tools/check_deps.py`) exist, and the Python prototype lives in `legacy/`. M1 is in progress: the framework-agnostic data model and training loop, a Burn port of the face-box detector and a `mocap train` command exist and are tested on synthetic data; real-data training waits for the datasets (S3).

```sh
cargo test --workspace
python3 tools/check_deps.py
python3 tools/check_docs.py
python3 addons/blender/tests/run_tests.py
python3 tools/check_test_counts.py   # runs the Rust suite per crate, checks status.md's figures
cargo run -p mocap-cli -- check-config config/example.toml
```

---

# Legacy prototype (Python)

Everything below describes the Python/PyTorch prototype in `legacy/` (paths below are relative to it), which serves as the reference for the Rust port.

## What exists today

### Model building blocks (`motion_capture/`)

| Module | Contents |
| --- | --- |
| `model.py` | `Backbone` (YOLOv8-style conv backbone), `YOLOv8Head`, `PyramidTransformerHead` (multi-scale transformer head that iteratively refines landmark/box predictions, based on [RePFormer](https://arxiv.org/pdf/2207.03917.pdf)), and a `VQVAE` (transformer encoder/decoder with a codebook, intended for a discrete motion prior). |
| `components/convolution.py` | `ConvBlock`, `BottleneckBlock`, `C2f`, `SPPF`, `Detection` (YOLOv8-style layers). |
| `components/transformer.py` | `AttentionBlock`, `PyramidTransformer`, `LL_LM_Attention` (landmark-to-landmark / landmark-to-memory attention). |
| `components/special.py`, `components/RePFormer.py` | Experimental / mostly commented-out code (RNN energy net, spatio-temporal discriminator, earlier RePFormer head). |

Pretrained image backbones are loaded through [timm](https://github.com/huggingface/pytorch-image-models) (`utils/utils.py:load_timm_model`) and cached locally in `timm_models/`.

### Datasets (`motion_capture/data/`)

`datasets.py` wraps a number of public datasets as PyTorch `Dataset`s that return an image resized to a fixed shape plus an annotation dict:

- **Faces:** CelebA, WIDER Face (bounding boxes), WFLW (face landmarks)
- **Body / person:** COCO 2017 person keypoints, COCO 2017 whole-body (body + face + hands), COCO global person instance segmentation, COCO Panoptic object detection, MPII, HAKE-Large
- `CombinedDataset` to concatenate several datasets

Other files:

- `preprocessing.py` – image augmentations (colour jitter, blur, elastic, posterize, sharpness, autocontrast).
- `thirdpartyannotations.py` – helpers for auto-annotating videos with OpenPose and OpenSeeFace, and converting their output (with ICP alignment) into training targets. Experimental.

### Training (`trainings/`)

- `face_recognition.py` – PyTorch Lightning training script for **face bounding-box detection** (despite the file name, it currently trains on WIDER Face boxes, not identity recognition). A frozen (or optionally fine-tuned) timm `convnextv2_atto` backbone feeds the `PyramidTransformerHead`, which predicts up to 5 boxes with progressively refined residual predictions. Loss is [Wise-IoU / EIoU](https://github.com/Instinct323/Wise-IoU); the optimizer is [SAM](https://github.com/davda54/sam/) around SGD with cosine LR annealing. Runs are tracked with MLflow and the best checkpoint (by `val_loss`) is saved under `checkpoints/`.
- `dataset_embedding.py` – precomputes and stores backbone feature maps for a combined set of datasets (`dataset_embeddings/`), so heads can be trained without re-running the backbone.

### Utilities (`motion_capture/utils/`)

`WiseIoU.py` (IoU-family losses), `sam.py` (Sharpness-Aware Minimization optimizer), `ICP.py` (Procrustes / ICP point alignment), `torchhelpers.py` (positional encodings, quaternion math), `benchmark.py` (FPS / parameter-count speed test), `utils.py` (checkpoint lookup, timm loading).

### Notebooks (`notebooks/`)

[marimo](https://marimo.io) notebooks for inspecting datasets (`dataloader_test.py`) and trying out / visualising the model (`model_test.py`).

## Getting started

Requirements: Python ≥ 3.14, [uv](https://docs.astral.sh/uv/), and a CUDA-capable GPU (PyTorch is pulled from the `cu130` index).

```sh
cd legacy
uv sync
mkdir -p timm_models checkpoints

# explore datasets / models
uv run marimo edit notebooks/dataloader_test.py

# train the face bounding-box detector
uv run python -m trainings.face_recognition
```

Training configuration is currently set by constants in the `__main__` block of `trainings/face_recognition.py`. Dataset paths in the scripts and notebooks are hardcoded to a local network share (`//192.168.2.206/data/datasets/...`) and need to be changed to wherever you keep the datasets.

## Feature Roadmap
### 0.1
- [ ] Person Detection
- [ ] Body Part Detection
### 0.2
- [ ] Human Mesh Recovery ([link](https://github.com/akanazawa/hmr))
- [ ] Human Instance segmentation (for preprocessing)
### 0.3
- [ ] Joint Projection/Extraction (double-quaternion, 6DoF)
- [ ] Unsupervised Human Motion Prior (MoCap data) for motion generation and pose/motion correction
### 0.4
- [ ] Create Constraint Rigidbody Humanoid Model
- [ ] RL Policy for Controlling Humanoid Rigid Body for "Dynamic Animation Retargeting"
### 0.5
- [ ] Face Detection
- [ ] 2D Face Keypoints
- [ ] Face Emotion Recognition
- [ ] Face Segmentation
- [ ] Eye Tracking ([link](https://github.com/JEOresearch/EyeTracker))
### 0.6
- [ ] Hand Detection
- [ ] 2D Hand Keypoints
- [ ] Hand Segmentation
### 0.7
- [ ] Create Constrained Rigidbody Face Model
- [ ] Create Constraint Rigidbody Hand Model

### Unclear
- [ ] Multi Camera Tracking
- [ ] Full Body Motion Classification
- [ ] Full Body Motion from Text
- [ ] Discrete hand pose estimation (if there even is a dataset for this)
- [ ] Multi camera triangulation
- [ ] Object Detection
- [ ] Human object interactions

## Reading List
- [x] [Baidu's RT-DETR: A Vision Transformer-Based Real-Time Object Detector](https://docs.ultralytics.com/models/rtdetr/)
- [x] [Towards Accurate Facial Landmark Detection via Cascaded Transformer](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Towards_Accurate_Facial_Landmark_Detection_via_Cascaded_Transformers_CVPR_2022_paper.pdf)
- [x] [Sparse Local Patch Transformer for Robust Face Alignment and Landmarks Inherent Relation Learning](https://openaccess.thecvf.com/content/CVPR2022/papers/Xia_Sparse_Local_Patch_Transformer_for_Robust_Face_Alignment_and_Landmarks_CVPR_2022_paper.pdf)
- [x] [RePFormer: Refinement Pyramid Transformer for Robust Facial Landmark Detection](https://arxiv.org/pdf/2207.03917.pdf)
- [ ] [Revisiting Quantization Error in Face Alignment](https://openaccess.thecvf.com/content/ICCV2021W/MFR/papers/Lan_Revisting_Quantization_Error_in_Face_Alignment_ICCVW_2021_paper.pdf)
- [ ] [Learnable Triangulation of Human Pose](https://arxiv.org/pdf/1905.05754.pdf)
- [ ] [Shape Preserving Facial Landmarks with Graph Attention Networks](https://arxiv.org/pdf/2210.07233.pdf)
- [ ] [Vision Transformer with Deformable Attention](https://github.com/LeapLabTHU/DAT/tree/main)

## Acknowledgement
- A bunch of research projects all directly referenced by name with papers and links provided
- few code snippets used from [ultralytics/YOLOv8](https://github.com/ultralytics/ultralytics)
- ICP from [procrustes/ICP.py](https://github.com/bmershon/procrustes/blob/master/ICP.py)
- sam optimizer from [sam](https://github.com/davda54/sam/)
- WiseIoU from [WiseIoU](https://github.com/Instinct323/Wise-IoU)
- Facer from [FACER toolkit (FaRL models)](https://github.com/FacePerceiver/facer)
- Shape Preserving Facial Landmarks with Graph Attention Networks from [SPIGA](https://github.com/andresprados/spiga)

## License

GPL-3.0, see [LICENSE](LICENSE).
