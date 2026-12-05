# 03 Extraction Pipeline

Status: draft · Owner: freya · Last revised: 2026-11-10

## Goal
From one or more camera feeds, produce a Perception Stream ([mocap-core](../mocap-core/SPEC.md)) with the highest fidelity the hardware allows, by extracting information **hierarchically** (coarse to fine) per camera and then **fusing** across cameras.

## Input
Camera capture, video decode, **multi-camera calibration and clock sync are done by the separate multi-device capture system** and are out of scope here. Per camera, this crate receives:
- **Frames with intrinsic calibration already applied** by the capture system (lens distortion corrected), timestamped in the session clock.
- **Extrinsic calibration parameters** (camera poses in a shared world frame), made available by the capture system upstream.

Recorded video reaches the pipeline through the same system.

## Subject
Humanoid, **five-digit hands** (21 keypoints per hand), and face output as **ARKit-52 blendshape weights** (Faceit baseline) plus head pose and gaze. The face detail stage therefore ends in a blendshape regressor (landmarks and image crop in, weights out), not just landmarks. In Live mode the face and hand heads are the first things the quality ladder disables.

## Hierarchy (per camera)
| Stage | Input | Output | Notes |
| --- | --- | --- | --- |
| 0 Detect | Full frame (downscaled, e.g. 224–640 px) | Person boxes; face and hand boxes | Starts from the existing face-box work (WIDER Face, `PyramidTransformerHead` predicting up to N boxes with IoU-family loss). Person detection is roadmap 0.1. |
| 1 Refine | Crop per subject/part at higher resolution | Body keypoints; face landmarks; hand keypoints | RePFormer-style iterative refinement: predictions at multiple backbone scales, each stage predicting a residual to the last. Heads share the backbone family. |
| 2 Detail | Tight face / hand crops | Fine landmarks, eye/gaze, expression class distribution, expression latent | Optional, can be skipped under latency pressure. |
| 3 Track | Stage outputs over time | Stable `track_id`, temporally smoothed keypoints | Association by IoU + appearance embedding; smoothing via a One-Euro style filter or a learned/Kalman filter operating on confidence-weighted measurements. |

Crops at stages 1–2 are derived from stage 0/1 output with a margin and a fixed aspect, so every head sees a canonical input. Each stage reports confidences, which gate whether the next stage runs for that subject.

## Algorithm
Decision: a **mask-first cascade on a shared CNN backbone**, with SMPL-X as the body parameterisation. Backbone by measurement: the **most robust real-time system** for Live (DINOv3-pretrained small models lead the shortlist; ViT or distilled-ConvNeXt form decided by the bake-off in the survey), best-measuring for Transfer and as teachers (DINOv2/DINOv3, Sapiens); survey and candidates in [vision survey](../../docs/research/vision-survey.md).

### Cascade
1. **Shared backbone** computes multi-scale features once per frame (Transfer: ConvNeXt V2 or a fine-tuned ViT, chosen by measurement; Live: the bake-off winner).
2. **Instance segmentation head** (RTMDet-Ins-style) on the backbone features: person masks and boxes. The masks give per-person crops and separate overlapping people.
3. **Body head on RoI-aligned features** of each person (no backbone re-run): body parts and **SMPL-X** parameters (pose, shape, hands, expression, Multi-HMR-style head design). SMPL-X is the accepted parameterisation; it converts to the Canonical Rig by the fixed joint mapping below.
4. **Keypoint head** (RTMW-style coordinate classification: body, 21 per hand, face) overlays, refines and **steers** the result: reprojection consistency with the SMPL-X output in training, and at inference the keypoints are effectors in the Canonical Solve ([mocap-rig](../mocap-rig/SPEC.md)). Transfer adds optional render-and-compare refinement against keypoints and silhouette.
5. **Part crops** for hands and face come from the keypoints, are re-run at higher resolution through the backbone (small inputs, only when needed), and give the detail features.
6. **Classification on the part crops** (expression from the face, hand state from hands, action/pose class from the body). Classes condition a second, light pose pass that runs only when gated by confidence, so they supplement pose generation without serialising every frame behind them.

### SMPL-X and the Canonical Rig
SMPL-X has 55 joints (pelvis, three spine joints, neck, head, collars, shoulders, elbows, wrists, hips, knees, ankles, feet, jaw, two eyes, thirty hand joints), which matches the Canonical Rig's 55 deform bones joint for joint (from my reading of SMPL-X; verified by a mapping test). Converting SMPL-X output is a rest-pose (T-pose to the Rigify pose) and proportion change, not a topology retarget. Direct regression of Canonical Rig parameters stays an option for the head if it proves better. The SMPL-X licence is research/non-commercial; compatibility with this GPL-3.0 repo must be checked before use, even for training or fitting.

### Modes
| | Transfer | Live |
| --- | --- | --- |
| Backbone | Large (ConvNeXt V2 or ViT) | Bake-off winner (DINO-pretrained shortlist), quantised |
| Segmentation | Full mask head every frame | Mask head every N frames; boxes and tracker between |
| Refinement | Render-and-compare fitting, bidirectional temporal encoder | Keypoint effectors through the causal IK solve |
| Classification | All part classes, two-pass | Gated, shared-feature heads only |

Both modes share the cascade and the output contract; Live only reduces how often and how large each stage runs, driven by the budget governor ([modes](../../docs/modes.md)).

## Multi-camera fusion
Uses the upstream extrinsics, the already-corrected frames and the synchronised timestamps (see [Input](#input)); no calibration is estimated here.

1. **Association**: match subjects across views using epipolar distance on keypoints plus appearance embedding.
2. **Triangulation**: confidence-weighted DLT as the baseline; learnable triangulation (algebraic/volumetric) as the higher-fidelity option (reading list: *Learnable Triangulation of Human Pose*). Output joint 3D positions with covariance from the reprojection residuals.
3. **Skeleton solve**: fit the Canonical Rig ([mocap-rig](../mocap-rig/SPEC.md)) using its FK and IK solvers (shared neutral crate) (bone lengths fixed per subject, joint limits soft) to the fused points, output joint rotations as `JointMeasurement`s. Bone lengths are estimated over a calibration segment (A-pose or running average).
4. **Fusion of low-level classes/latents**: expression distributions and latents are combined across views with confidence weighting (e.g. log-linear pooling).

Single-camera mode skips 1–2 and emits 2D observations with an estimated monocular 3D lift (human mesh recovery is roadmap 0.2) flagged as low-confidence depth.

## Other mode differences
Both modes emit the same Perception Stream; budget and rules in [modes](../../docs/modes.md). Beyond the cascade table above:

| | Transfer | Live |
| --- | --- | --- |
| Temporal | **Bidirectional temporal encoder** over the whole clip (smoothing, occlusion filling, monocular 3D lift) | Causal: One-Euro/Kalman filter, short causal conv/GRU |
| Fusion | Global: optimisation of the 3D solve over time, learnable triangulation | Confidence-weighted DLT, 2-3 cameras |
| Budget | None | ≤ 20 % GPU, CPU and VRAM; quality ladder driven by the budget governor |

Live students are distilled or fine-tuned from the Transfer models and tested for causality and for the Live gap.

## Outputs for the mapper's training
The extraction system also has a **simulator/noise-model** use: the statistics of its errors (per-joint bias, jitter, dropout, occlusion patterns) are measured on labelled data and exported as a noise profile used to domain-randomise the RL policy training ([mocap-rl](../mocap-rl/SPEC.md)). This is the only coupling between the systems, and it goes through data (a profile file), not code.

## Live quality ladder
Ordered degradations used by the governor when budget or deadline is at risk: lower input resolution → longer detect interval → disable face/hand detail → drop cameras → smaller model tier. Each step is reported in `quality` and `sources`.

## Failure modes and handling
- Occlusion / out of frame: confidence drops, joints become `None`; tracker keeps the track alive for a configurable time.
- Camera dropout: fusion degrades to fewer views and reports it in `sources` and frame `quality`.
- Identity switches: tracker emits track-break events in metadata.
- Motion blur / low light: quality score reduced, downstream consumers handle it.

## Evaluation
Per stage on public datasets (WIDER Face AP, WFLW NME, COCO keypoints OKS-AP, MPII PCKh); fusion on a self-captured multi-view set with a reference (e.g. existing mocap clips replayed, or synthetic renders with known ground truth). Report latency per stage on each supported backend.

## Open questions
- Which Live backbone wins the robustness bake-off (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt-T/S vs DINOv2 vs controls)? Measure in the M2 spike, with the metrics and selection rule in the vision survey.
- SMPL-X licence for training, fitting and shipping weights; which licence-compatible body model for silhouette fitting and penetration labels if it fails?
- Could ViT-based SMPL-X models serve as offline teachers for the CNN students (licence permitting)?
- Which person/body-keypoint architecture to start from for stage 0/1 (the existing RT-DETR/YOLOv8-style blocks vs a simpler top-down design)?
- Is depth hardware (phone LiDAR, depth cameras) in scope, or RGB only?
- Appearance embedding model for cross-view association: train one or reuse a public one?
