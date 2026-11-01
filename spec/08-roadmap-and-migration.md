# 08 Roadmap and Migration

Status: draft · Owner: freya · Last revised: 2026-11-01

## Milestones
| M | Name | Scope | Exit criteria |
| --- | --- | --- | --- |
| M0 ✅ | Foundation | Cargo workspace; move Python to `legacy/`; crate skeletons; CI (fmt, clippy, tests, dependency-rule check); config system | `cargo test` green on CPU; dependency rule enforced in CI |
| M1 🟡 | Burn parity | Port conv blocks, `PyramidTransformerHead`, Wise-IoU, SAM, WIDER Face reader; port ConvNeXtV2-atto weights; train face-box detector on wgpu | Forward-pass parity vs PyTorch on golden tensors; model reaches comparable val IoU; **perf gate** vs PyTorch baseline met or stack revisited |
| M2 | Single-camera extraction | Person/body keypoints, face landmarks, tracking, smoothing; live and offline paths | Metrics on COCO/WFLW/MPII reported; latency per stage measured; Perception Stream emitted |
| M3 | Interchange + takes | Schema in `mocap-core`, wire protocol, Take files, BVH importer, daemon skeleton, CLI record/replay | Round-trip tests; a Take replays identically; mapper can be fed from BVH |
| M4 | Physical Body + policy | Body model, `PhysicsBackend` + Rapier, PPO imitation on clean mocap | Policy tracks walk/run clips with low fall rate; deterministic eval |
| M5 | Multi-camera fusion | Calibration, sync, association, triangulation, skeleton solve | Fused 3D beats best single view on a multi-view test set |
| M6 | Noise-aware mapping + Blender MVP | Noise profile export, noisy-input training, retarget to a rig, Blender addon (connect, replay takes, live to armature, bake) | End-to-end: camera video → Blender animation on a test character; `s = 0` path complete |
| M7 | Style | Style layer (procedural → learned), temperature, text conditioning, camera-referenced staging, squash/stretch channel | `s = 0` identity test; plausibility-vs-`s` curves; Blender slider working |
| M8 | Hands + face | Hand and face detection/keypoints/segmentation, expression classes, face and hand rigs | Hand/face data flows through the stream and drives a character |
| M9 | GPU sim | wgpu parallel articulated simulator validated against Rapier; large-scale RL | Equivalent policy quality, large speed-up |

Milestones M2 and M4 can proceed in parallel after M3 since the two systems are decoupled; synthetic and BVH-based Perception Streams let the mapper be developed before extraction is good.

### M1 status
Done (CPU, synthetic data): framework-free data model and training loop, Burn port of conv blocks, attention, `PyramidTransformerHead` and a from-scratch YOLO-style backbone, IoU-family losses verified against the oracle, `BurnTrainer`, checkpoint/resume, `mocap train`.
Not done: demonstrating that the detector learns to localise (see the output-scale finding in spec 04), real-data training (datasets pending, S3), `S3Store`, pretrained ConvNeXtV2 import, SAM optimizer (plain SGD+momentum for now), numeric parity against PyTorch golden tensors (needs a Python environment with weights), the wgpu throughput gate (needs a GPU run).

## Mapping from the previous README roadmap
| Old | New |
| --- | --- |
| 0.1 Person detection, body part detection | M2 |
| 0.2 Human mesh recovery, instance segmentation | M2 stretch / post-M5 |
| 0.3 Joint extraction (double-quaternion, 6DoF), motion prior | M3 (format), M4–M6 (prior, mapping) |
| 0.4 Rigid-body humanoid + RL retargeting policy | M4, M6, M9 |
| 0.5 Face detection, keypoints, emotion, segmentation, eye tracking | M2 (detection/landmarks), M8 (rest) |
| 0.6 Hand detection, keypoints, segmentation | M8 |
| 0.7 Constrained face/hand rigid-body models | M8 |
| Unclear: multi-camera tracking/triangulation | M5 |
| Unclear: motion classification, motion from text | Post-M7 |
| Unclear: object detection, human-object interaction | Not scheduled |

## Legacy port table
| Legacy file | Content | Rust destination | Notes |
| --- | --- | --- | --- |
| `motion_capture/model.py` | `Backbone`, `YOLOv8Head`, `PyramidTransformerHead`, `VQVAE` | `mocap-vision` (heads, backbone), `mocap-rl`/`mocap-style` (VQVAE prior) | `Backbone`/`YOLOv8Head` unused by training; port only if needed. `YOLOv8Head.compute_loss` references a missing attribute (legacy bug) |
| `components/convolution.py` | `ConvBlock`, `BottleneckBlock`, `C2f`, `SPPF`, `Detection` | `mocap-vision::layers` | Derived from ultralytics (AGPL), check licence |
| `components/transformer.py` | `AttentionBlock`, `PyramidTransformer`, `LL_LM_Attention` | `mocap-vision::layers` | RePFormer-based |
| `components/RePFormer.py`, `special.py` | Earlier head, RNN energy net, discriminator (mostly commented out) | Reference only | Stale imports in legacy; not ported unless needed |
| `data/datasets.py` | CelebA, WIDER Face, WFLW, MPII, COCO variants, HAKE, `CombinedDataset` | `mocap-train::datasets` | Rework path handling |
| `data/preprocessing.py` | Augmentations | `mocap-train::augment` | |
| `data/thirdpartyannotations.py` | OpenPose / OpenSeeFace auto-annotation, ICP prep | `mocap-train::annotate` (optional tool) | Depends on external programs and undefined globals in legacy |
| `utils/WiseIoU.py` | IoU-family loss | `mocap-train::loss` | |
| `utils/sam.py` | SAM optimiser | `mocap-train::optim` | |
| `utils/ICP.py` | Procrustes / ICP | `mocap-core::align` | |
| `utils/torchhelpers.py` | Positional encodings, quaternion maths | `mocap-core::math`, `mocap-vision::layers` | |
| `utils/benchmark.py` | Speed test | `mocap-cli bench` | |
| `utils/utils.py` | Checkpoint lookup, timm loader | `mocap-train::checkpoint`, tools script for weights export | |
| `trainings/face_recognition.py` | Face-box training (WIDER Face) | `mocap-cli train` + config | Name misleading in legacy; this is detection |
| `trainings/dataset_embedding.py` | Feature caching | `mocap-train::feature_cache` | Broken in legacy (undefined `conf`) |
| `notebooks/*.py` | marimo exploration | Optional Rust/Python visualisation tools | Not ported 1:1 |

## Risks
| Risk | Impact | Mitigation |
| --- | --- | --- |
| Burn wgpu perf/op coverage below PyTorch for training | Slow iteration, missing ops (e.g. deformable attention) | M1 perf gate and op spike; fall back to custom CubeCL kernels; keep PyTorch legacy as reference |
| Porting pretrained backbones | Effort, subtle numeric mismatch | Golden-tensor parity tests; limit to a few backbones |
| RL sample efficiency / stability on CPU Rapier | Slow policy training | Small body first, curriculum, early GPU sim if blocking |
| GPU articulated-body simulator effort | Schedule | Gated after a working pipeline; Rapier remains the reference |
| Style generalisation and data scarcity | Weak stylisation | Procedural baseline first; keep `s = 0` guarantee |
| Multi-camera calibration UX | Adoption | Simple charuco workflow; reuse existing calibration formats |
| Licences (AGPL snippets, research-only datasets/mocap) | Legal | Audit in M0/M1, record in 09 |

## Open questions
- Order of M2 vs M4: which first for early motivation (extraction demo or physics demo)?
- Retire `legacy/` at M1 parity, or keep until M6?
