# 00 Vision

Status: draft · Owner: freya · Last revised: 2026-11-06

## Problem
High-end motion capture needs suits, markers and a studio. Video-based pose estimation is cheap but noisy, jittery and physically implausible (foot skating, floating, impossible joint angles), and it carries no animation intent. The result is rarely usable directly on a digital character.

## Goal
A personal-use system that turns ordinary camera footage (one or several cameras) into **believable character animation**, with an explicit, adjustable choice between *physically realistic* and *stylistically interpreted* motion, usable from Blender.

## The central idea: two decoupled systems
1. **Extraction** turns pixels into *uncertain observations* of a person (pose, face, hands, latents, classes).
2. **Mapper + retargeter** turns uncertain observations into *physically constrained motion* on a simulated rigid-body humanoid, then transfers that motion onto arbitrary digital characters. Both sides meet the character through a single **Canonical Rig** (hub and spoke), and motion is first replicated on it with IK before physics.

They meet only at the [Perception Stream](../crates/mocap-core/README.md). The mapper never sees pixels; extraction knows nothing about physics. Either can be replaced, tested or run offline on recorded data without the other. This separation is the project's primary design asset.

## Style temperature
A scalar `s ∈ [0, 1]`, optionally with a text prompt, applied on the *input side* of the physics mapper:
- `s = 0`: pure physical realism; the character moves as a real body would.
- `s = 1`: fully interpreted motion (animation principles such as squash and stretch, anticipation, camera-aware staging).
Details in [mocap-style](../crates/mocap-style/SPEC.md) and [mocap-retarget](../crates/mocap-retarget/SPEC.md).

## Operating modes
- **Transfer**: takes longer, uses the whole clip with bidirectional encoders, produces the best result.
- **Live**: real time, causal, built for mediocre or shared hardware (budget: ≤ 20 % GPU, CPU and VRAM on a modern gaming PC) while still producing convincing motion.

Both use the same Perception Stream, Physical Body and Retarget Rig. Details in [modes](modes.md).

## Subject and targets
- **Subject**: a **humanoid** with **five-digit hands** (all fingers articulated, thumb included) and a face driven by a range of expressions defined as a [Faceit](https://faceit-doc.readthedocs.io/en/latest/) rig (shape keys; ARKit-52 baseline, Faceit extras such as tongue, visemes and FACS later).
- **Baseline for all characters**: Blender's bundled humanoid rig (Rigify human meta-rig, **Blender LTS 5.2.2**, the version the shipped `rest_pose.toml` was extracted from; the Blender installed here is 5.2.3 and reproduces that baseline byte-identically, so the meta-rig is stable across the bump) combined with the Faceit face rig; rest pose is the meta-rig pose as loaded (an A-pose); **no twist or helper bones**, because game engines do not accept them.
- **Transfer mode → Blender**, as **animation priors**: a high-quality, editable base layer that animators refine (baked Actions, separate body/hands/face/deformation layers, keyframe-reduced), not a locked final.
- **Live mode → game-engine-ready export**: a fixed humanoid skeleton with fingers, plus face blendshape weights, as real-time streamed animation and as exportable clips (glTF-class). Blender is a preview client in Live mode, not the target.

Details in [modes](modes.md).

## Non-goals (for now)
- Marker-grade accuracy or medical/biomechanical use.
- Cloud service or multi-user product; this is a local, personal toolchain.
- Full-body deformable physics (cloth, soft tissue, hair).
- Non-humanoid characters (creatures, props) and other DCC tools beyond Blender and one game engine.

## Principles
1. **Separation of concerns**: enforced by crate dependencies (see [architecture](architecture.md)), not just convention.
2. **Noise is first-class**: every observation carries confidence/covariance; downstream components consume it rather than pretending data is clean.
3. **Vendor-agnostic compute**: training and inference run on any GPU supported by wgpu (Vulkan/Metal/DX12), with a CPU fallback for tests.
4. **Determinism where possible**: seeded training, replayable recorded takes, `s = 0` exactly reproducible.
5. **Two modes, one contract**: *Transfer* (offline, non-causal, bidirectional encoders, quality first) and *Live* (causal, real time, within 20 % of GPU/CPU/VRAM on a modern gaming PC). See [modes](modes.md).
6. **Most robust real-time system wins**: the Live backbone is whatever measures most robust within the Live budget (DINO-pretrained models lead the shortlist, ViT or CNN form decided by a bake-off); Transfer uses the best-measuring backbone and serves as teacher. Architecture class is not a goal. See [vision survey](research/vision-survey.md).
7. **Inspectable**: every stage can dump its intermediate output (boxes, landmarks, fused skeleton, sim state).

## Glossary
- **Perception Stream**: time-ordered sequence of frames of uncertain observations produced by extraction (or by any other source).
- **Motion Intent**: the mapper's cleaned-up target motion derived from the Perception Stream, before physics.
- **Style Temperature**: the `s` scalar above.
- **Physical Body**: the simulated, constrained rigid-body humanoid controlled by the RL policy.
- **Face Rig**: the Faceit-style expression rig (shape keys, optionally a slider control rig) on a character; the canonical face representation in the system.
- **Canonical Rig**: the reference humanoid skeleton (with IK setup) that all motion data is retargeted *to* and all characters are retargeted *from*; see [mocap-rig](../crates/mocap-rig/SPEC.md).
- **System bones**: non-deforming bones of the Canonical Rig (IK effectors, centre of mass) used for retargeting and post-processing, not required on characters.
- **Deformation layer**: the bounded channels (squash/stretch, limb stretch, spine curve, shapes, smear, overlap) through which post-physics animation methods act on the rig.
- **Canonical Motion**: motion expressed on the Canonical Rig (rotations, effector tracks, contacts, confidences).
- **Retarget Rig**: a user's digital character (armature, proportions, optional deformation channels) onto which Physical Body motion is transferred.
- **Transfer mode / Live mode**: the two operating modes, see [modes](modes.md).
- **Take**: a recorded Perception Stream (and optionally source video) stored on disk.

## Open questions
