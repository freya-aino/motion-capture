# 01 Architecture

Status: draft · Owner: freya · Last revised: 2026-11-01

## Overview
```
 cameras / video files
        │
        ▼
┌───────────────────┐   Perception Stream    ┌──────────────────────────────┐
│    EXTRACTION     │ ─────────────────────▶ │  MAPPER + RETARGETER         │
│ detect → refine → │   (spec 02, uncertain  │ style(s) → motion intent →   │
│ track → fuse      │    observations)       │ RL policy + Physical Body →  │
└───────────────────┘                        │ retarget rig + deformation   │
        ▲                                    └──────────────┬───────────────┘
        │ control/config                                    │ Body State / Character pose
        └───────────────────┐     ┌─────────────────────────┘
                            ▼     ▼
                        mocap-daemon  ◀──── local socket ────▶  Blender addon (Python)
```

## Cargo workspace
The current Python code moves to `legacy/` at M0; the workspace lives at the repo root.

| Crate | Responsibility | May depend on |
| --- | --- | --- |
| `mocap-core` | Math (quaternions, dual quaternions, transforms), shared types, the Perception Stream schema and (de)serialisation, units/coordinate conventions | std libs only |
| `mocap-data` | Framework-agnostic data model: primitive tensors/images/boxes, `Dataset` and `ObjectStore` traits, dataset readers, preprocessing, loader | core |
| `mocap-io` | Camera capture, video decode, take files, BVH/FBX import (via external crate or converter) | core |
| `mocap-vision` | Architecture configs/validation and constant tables; later tracking and multi-camera fusion | core, data, io |
| `mocap-train` | Dataset readers, augmentation, losses, optimizers (SAM), training loops, checkpointing | core, io, vision |
| `mocap-physics` | Physical Body definition, `PhysicsBackend` trait, Rapier backend, later GPU sim | core |
| `mocap-rl` | Environments, PPO, policy networks, reward terms, training harness | core, physics |
| `mocap-style` | Style temperature, motion-intent transforms, text conditioning | core |
| `mocap-retarget` | Rig mapping, IK, deformation channels (squash/stretch), export | core, physics |
| `mocap-daemon` | Process hosting both systems, protocol server | all of the above |
| `mocap-cli` | Developer CLI: train, evaluate, record, replay, export | all |

### Hard dependency rule
`mocap-vision`/`mocap-train` MUST NOT depend on `mocap-physics`/`mocap-rl`/`mocap-style`/`mocap-retarget`, and vice versa. Both sides depend only on `mocap-core`. A CI check (`cargo deny`/`cargo tree` script) enforces this.

## Process model
- **Daemon**: one Rust process owns GPU contexts, models and simulation. It exposes a local socket (Unix domain socket / named pipe, with a TCP-localhost option) speaking the protocol defined in 02 (stream messages) plus a small control API (sessions, config, start/stop, recording, retarget requests).
- **Pipelines** inside the daemon run as independent tasks connected by bounded channels: `capture → extraction → (optional record) → mapper → retarget → client`. Back-pressure policy: drop oldest in live mode, block in offline mode.
- **GPU sharing**: extraction and the policy may use the same wgpu device; scheduling is cooperative via a single submission queue owned by the daemon.
- **Offline jobs** (training, take processing) run through the CLI or as daemon jobs with progress events.

## Time model
All frames carry a monotonic capture timestamp in seconds (f64) from a single clock domain per session. Multi-camera sync (03) maps device clocks into that domain. The mapper resamples to the simulation tick (default 60 Hz, configurable) using timestamps, never frame counts.

## Cross-cutting concerns
- **Config**: typed config structs loaded from TOML; no hardcoded dataset or model paths (replaces the legacy hardcoded network share).
- **Errors/logging**: `thiserror` in libraries, `tracing` everywhere.
- **Testing**: unit tests on CPU backend; golden-file tests using recorded takes; GPU tests gated behind a feature/CI label.
- **Licensing**: the repo is GPL-3.0; ported third-party code must be compatibility-checked (see 09).

## Open questions
- Single daemon process vs separate extraction and mapper processes (the Perception Stream already allows the split; is it worth running them apart by default)?
- Async runtime choice (tokio vs plain threads + channels) given the GPU-bound workload.
