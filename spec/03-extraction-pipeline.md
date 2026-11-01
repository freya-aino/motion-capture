# 03 Extraction Pipeline

Status: draft · Owner: freya · Last revised: 2026-11-01

## Goal
From one or more camera feeds, produce a Perception Stream (02) with the highest fidelity the hardware allows, by extracting information **hierarchically** (coarse to fine) per camera and then **fusing** across cameras.

## Hierarchy (per camera)
| Stage | Input | Output | Notes |
| --- | --- | --- | --- |
| 0 Detect | Full frame (downscaled, e.g. 224–640 px) | Person boxes; face and hand boxes | Starts from the existing face-box work (WIDER Face, `PyramidTransformerHead` predicting up to N boxes with IoU-family loss). Person detection is roadmap 0.1. |
| 1 Refine | Crop per subject/part at higher resolution | Body keypoints; face landmarks; hand keypoints | RePFormer-style iterative refinement: predictions at multiple backbone scales, each stage predicting a residual to the last. Heads share the backbone family. |
| 2 Detail | Tight face / hand crops | Fine landmarks, eye/gaze, expression class distribution, expression latent | Optional, can be skipped under latency pressure. |
| 3 Track | Stage outputs over time | Stable `track_id`, temporally smoothed keypoints | Association by IoU + appearance embedding; smoothing via a One-Euro style filter or a learned/Kalman filter operating on confidence-weighted measurements. |

Crops at stages 1–2 are derived from stage 0/1 output with a margin and a fixed aspect, so every head sees a canonical input. Each stage reports confidences, which gate whether the next stage runs for that subject.

## Multi-camera fusion
1. **Calibration**: intrinsics per camera (checkerboard/charuco or user-supplied) and extrinsics via a multi-view calibration routine (e.g. wand or charuco board seen by pairs). Stored as a calibration object referenced by sessions. Bundle adjustment refines.
2. **Time sync**: per-device clock offset estimation (cross-correlating a motion/flash signal or using hardware timestamps where available); all timestamps are mapped into the session clock. Sync error budget stated in ms.
3. **Association**: match subjects across views using epipolar distance on keypoints plus appearance embedding.
4. **Triangulation**: confidence-weighted DLT as the baseline; learnable triangulation (algebraic/volumetric) as the higher-fidelity option (reading list: *Learnable Triangulation of Human Pose*). Output joint 3D positions with covariance from the reprojection residuals.
5. **Skeleton solve**: fit a kinematic skeleton (bone lengths fixed per subject, joint limits soft) to the fused points, output joint rotations as `JointMeasurement`s. Bone lengths are estimated over a calibration segment (T-pose or running average).
6. **Fusion of low-level classes/latents**: expression distributions and latents are combined across views with confidence weighting (e.g. log-linear pooling).

Single-camera mode skips 1–4 and emits 2D observations with an estimated monocular 3D lift (human mesh recovery is roadmap 0.2) flagged as low-confidence depth.

## Modes
- **Offline**: process a recorded video or a take; may use bidirectional temporal smoothing and larger models.
- **Live**: causal only, fixed latency budget (target set per hardware; to be measured in M2), frame dropping policy defined in 01.

## Outputs for the mapper's training
The extraction system also has a **simulator/noise-model** use: the statistics of its errors (per-joint bias, jitter, dropout, occlusion patterns) are measured on labelled data and exported as a noise profile used to domain-randomise the RL policy training (05). This is the only coupling between the systems, and it goes through data (a profile file), not code.

## Failure modes and handling
- Occlusion / out of frame: confidence drops, joints become `None`; tracker keeps the track alive for a configurable time.
- Camera dropout: fusion degrades to fewer views and reports it in `sources` and frame `quality`.
- Identity switches: tracker emits track-break events in metadata.
- Motion blur / low light: quality score reduced, downstream consumers handle it.

## Evaluation
Per stage on public datasets (WIDER Face AP, WFLW NME, COCO keypoints OKS-AP, MPII PCKh); fusion on a self-captured multi-view set with a reference (e.g. existing mocap clips replayed, or synthetic renders with known ground truth). Report latency per stage on each supported backend.

## Open questions
- Which person/body-keypoint architecture to start from for stage 0/1 (the existing RT-DETR/YOLOv8-style blocks vs a simpler top-down design)?
- Is depth hardware (phone LiDAR, depth cameras) in scope, or RGB only?
- Calibration UX: how much can be automated in the Blender addon?
- Appearance embedding model for cross-view association: train one or reuse a public one?
