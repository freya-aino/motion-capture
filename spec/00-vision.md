# 00 Vision

Status: draft · Owner: freya · Last revised: 2026-11-01

## Problem
High-end motion capture needs suits, markers and a studio. Video-based pose estimation is cheap but noisy, jittery and physically implausible (foot skating, floating, impossible joint angles), and it carries no animation intent. The result is rarely usable directly on a digital character.

## Goal
A personal-use system that turns ordinary camera footage (one or several cameras) into **believable character animation**, with an explicit, adjustable choice between *physically realistic* and *stylistically interpreted* motion, usable from Blender.

## The central idea: two decoupled systems
1. **Extraction** turns pixels into *uncertain observations* of a person (pose, face, hands, latents, classes).
2. **Mapper + retargeter** turns uncertain observations into *physically constrained motion* on a simulated rigid-body humanoid, then transfers that motion onto arbitrary digital characters.

They meet only at the [Perception Stream](02-interchange-format.md). The mapper never sees pixels; extraction knows nothing about physics. Either can be replaced, tested or run offline on recorded data without the other. This separation is the project's primary design asset.

## Style temperature
A scalar `s ∈ [0, 1]`, optionally with a text prompt, applied on the *input side* of the physics mapper:
- `s = 0`: pure physical realism; the character moves as a real body would.
- `s = 1`: fully interpreted motion (animation principles such as squash and stretch, anticipation, camera-aware staging).
Details in [06](06-retargeting-and-style.md).

## Non-goals (for now)
- Marker-grade accuracy or medical/biomechanical use.
- Cloud service or multi-user product; this is a local, personal toolchain.
- Full-body deformable physics (cloth, soft tissue, hair).
- Supporting every DCC tool; Blender is the first and only integration target.

## Principles
1. **Separation of concerns**: enforced by crate dependencies (see 01), not just convention.
2. **Noise is first-class**: every observation carries confidence/covariance; downstream components consume it rather than pretending data is clean.
3. **Vendor-agnostic compute**: training and inference run on any GPU supported by wgpu (Vulkan/Metal/DX12), with a CPU fallback for tests.
4. **Determinism where possible**: seeded training, replayable recorded takes, `s = 0` exactly reproducible.
5. **Offline first, real-time where feasible**: correctness of the pipeline comes before latency.
6. **Inspectable**: every stage can dump its intermediate output (boxes, landmarks, fused skeleton, sim state).

## Glossary
- **Perception Stream**: time-ordered sequence of frames of uncertain observations produced by extraction (or by any other source).
- **Motion Intent**: the mapper's cleaned-up target motion derived from the Perception Stream, before physics.
- **Style Temperature**: the `s` scalar above.
- **Physical Body**: the simulated, constrained rigid-body humanoid controlled by the RL policy.
- **Retarget Rig**: a user's digital character (armature, proportions, optional deformation channels) onto which Physical Body motion is transferred.
- **Take**: a recorded Perception Stream (and optionally source video) stored on disk.

## Open questions
- Is real-time (live preview in Blender) a hard requirement or a stretch goal?
- Humanoid only, or also non-humanoid characters (creatures, props)?
