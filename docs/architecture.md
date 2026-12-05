# 01 Architecture

Status: draft · Owner: freya · Last revised: 2026-11-10

## Overview
```
 multi-device capture system (intrinsics-corrected frames, extrinsics, session clock)
        │
        ▼
┌───────────────────┐   Perception Stream    ┌──────────────────────────────┐
│    EXTRACTION     │ ─────────────────────▶ │  MAPPER + RETARGETER         │
│ detect → refine → │   (uncertain  │ style(s) → motion intent →   │
│ track → fuse      │    observations)       │ RL policy + Physical Body →  │
└───────────────────┘                        │ retarget rig + deformation   │
        ▲                                    └──────────────┬───────────────┘
        │ control/config                                    │ Body State / Character pose
        └───────────────────┐     ┌─────────────────────────┘
                            ▼     ▼
                        mocap-daemon  ◀──── local socket ────▶  Blender addon (Python)
```

## Repository layout
```
crates/          Cargo workspace, one SPEC.md per crate
docs/            cross-cutting specs, research/ surveys
addons/blender/  addon spec + mocap_blender package (pure Python)
config/ tools/   example configs; dependency and docs checks, weight export
legacy/          Python prototype (reference only)
```
CI runs fmt, clippy, tests, `tools/check_deps.py` (separation rule) and `tools/check_docs.py` (every crate has a spec, every link resolves).

## Cargo workspace
The current Python code moves to `legacy/` at M0; the workspace lives at the repo root.

| Crate | Responsibility | May depend on |
| --- | --- | --- |
| `mocap-core` | Math (quaternions, dual quaternions, transforms), shared types, the Perception Stream schema and (de)serialisation, units/coordinate conventions | std libs only |
| `mocap-data` | Framework-agnostic data model: primitive tensors/images/boxes, `Dataset` and `ObjectStore` traits, dataset readers, preprocessing, loader | core |
| `mocap-io` | Take files, BVH/FBX import (via external crate or converter) | core |
| `mocap-vision` | Architecture configs/validation and constant tables; later tracking and multi-camera fusion | core, data, io |
| `mocap-train` | Dataset readers, augmentation, losses, optimizers (SAM), training loops, checkpointing | core, io, vision |
| `mocap-rig` | **Canonical Rig**: reference humanoid skeleton (55 bones, five-digit hands), FK, IK setup and solvers, rig description format. Neutral: usable by both sides | core |
| `mocap-physics` | Physical Body definition, `PhysicsBackend` trait, Rapier backend, later GPU sim | core, rig |
| `mocap-rl` | Environments, PPO, policy networks, reward terms, training harness | core, physics |
| `mocap-style` | Style temperature, motion-intent transforms, text conditioning | core |
| `mocap-retarget` | Retargeting engine (retarget-in/out, rig mapping), animation post-processing, deformation channels (squash/stretch), export | core, rig, physics |
| `mocap-nn` | Tensor-framework seam: Burn devices, conversions, generic blocks, optimisation | core, data |
| `mocap-daemon` | Process hosting both systems, protocol server | all of the above |
| `mocap-cli` | Developer CLI: train, evaluate, record, replay, export | all |

### Hard dependency rule
`mocap-vision`/`mocap-train` MUST NOT depend on `mocap-physics`/`mocap-rl`/`mocap-style`/`mocap-retarget`, and vice versa. Both sides depend only on the neutral crates: `mocap-core`, `mocap-rig`, `mocap-io`, `mocap-data`, `mocap-nn`. `tools/check_deps.py` enforces this.

The tensor framework is a special case of the same rule. Both sides need Burn, but neither may reach it through the other, so `mocap-nn` owns the Burn dependency and the device/tensor seam: `mocap-burn` builds the extraction models on it and the mapper side builds its policy networks on it. No other crate may depend on `burn` directly, which the same check enforces.

## Motion pipeline
1. **Ingest**: Perception Stream, or BVH/other skeletons via *retarget-in*.
2. **Canonical solve**: motion is replicated on the Canonical Rig with its IK setup (`mocap-rig`), giving Canonical Motion: joint rotations, effector tracks, contacts, confidences.
3. **Style** (`s`) alters the Motion Intent.
4. **Physics alignment**: the RL policy drives the Physical Body (the Canonical Rig plus mass and actuators) to track it.
5. **Post-processing** on the Canonical Rig: IK re-applied, cleanup, deformation channel, keyframe reduction.
6. **Retarget-out** to the character skeleton and export (Blender for Transfer, game engine for Live).

## Process model
- **Daemon**: one Rust process owns GPU contexts, models and simulation. It exposes a local socket (Unix domain socket / named pipe, with a TCP-localhost option) speaking the protocol defined in 02 (stream messages) plus a small control API (sessions, config, start/stop, recording, retarget requests).
- **Pipelines** inside the daemon run as independent tasks connected by bounded channels: `capture → extraction → (optional record) → mapper → retarget → client`. Back-pressure policy: drop oldest and degrade quality in Live mode, block in Transfer mode. Mode is a per-session setting ([modes](modes.md)); Live sessions run under a budget governor.
- **GPU sharing**: extraction and the policy may use the same wgpu device; scheduling is cooperative via a single submission queue owned by the daemon.
- **Transfer jobs** (take processing, training) run through the CLI or as daemon jobs with progress events.

## Modes
Every component has a **Transfer** variant (non-causal, bidirectional, large) and a **Live** variant (causal, distilled, budgeted), selected per session behind the same interfaces. The cross-cutting requirements (20 % GPU/CPU/VRAM cap, latency, causality tests) are in [modes](modes.md).

## Time model
All frames carry a monotonic capture timestamp in seconds (f64) from a single clock domain per session. The multi-device capture system does camera capture, calibration and multi-camera clock sync: it applies intrinsic calibration to the frames, provides the extrinsic parameters, and delivers frames already timestamped in that domain. The mapper resamples to the simulation tick (default 60 Hz, configurable) using timestamps, never frame counts.

## Cross-cutting concerns
- **Config**: typed config structs loaded from TOML; no hardcoded dataset or model paths (replaces the legacy hardcoded network share).
- **Errors/logging**: `thiserror` in libraries, `tracing` everywhere.
- **Testing**: unit tests on CPU backend; golden-file tests using recorded takes; GPU tests gated behind a feature/CI label.
- **Licensing**: the repo is GPL-3.0; ported third-party code must be compatibility-checked (see open-questions.md).

## Open questions
- Single daemon process vs separate extraction and mapper processes (the Perception Stream already allows the split; is it worth running them apart by default)?
- Async runtime choice (tokio vs plain threads + channels) given the GPU-bound workload.
