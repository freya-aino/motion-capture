# 01 Architecture

Status: draft · Owner: freya · Last revised: 2026-12-15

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
crates/          Cargo workspace, one self-documenting file per crate
                 (SPEC.md until its registry first empties, README.md after — one-way)
docs/            cross-cutting specs, research/ surveys
addons/blender/  addon spec + mocap_blender package (pure Python)
config/ tools/   example configs; dependency and docs checks, weight export
legacy/          Python prototype (reference only)
```
CI runs fmt, clippy, tests, `tools/check_deps.py` (separation rule), `tools/check_docs.py` (every crate has a spec and a row in the table below, every link resolves, every work-item id is ordered by the plan, no retracted wording has come back, every tagged claim still matches the code), `tools/check_test_counts.py` (the Rust suite per crate, and every test figure in [status](status.md) against what it measured) and the addon's own suite (`addons/blender/tests/run_tests.py`; no Blender on the runner, so the Blender-gated sessions skip with an explained reason).

## Cargo workspace
The Python prototype now lives in `legacy/` (reference only) and the workspace is at the repo root. What is actually implemented in each crate, and what blocks it: [status](status.md).

| Crate | Responsibility | May depend on |
| --- | --- | --- |
| `mocap-core` | Math (quaternions, dual quaternions, transforms), shared types, the Perception Stream schema and (de)serialisation, units/coordinate conventions, the keypoint flip maps (`CORE-9`) | **no workspace crates** — that is the rule `tools/check_deps.py` enforces. It does carry external deps (`serde`, `toml`, `thiserror`, `ciborium`); "std only" was wrong and misled an item brief |
| `mocap-data` | Framework-agnostic data model: primitive tensors/images/boxes, `Dataset` and `ObjectStore` traits, dataset readers, preprocessing, loader | core |
| `mocap-io` | Take files, BVH/FBX import (via external crate or converter), glTF export | core, rig |
| `mocap-vision` | Architecture configs/validation and constant tables; multi-camera fusion (`VIS-1`) | core, data, io, **rig** (the fusion skeleton solve routes through the Canonical Rig's own IK rather than a second implementation; `rig` is neutral, so the rule holds) |
| `mocap-train` | Framework-free training: the `TrainBackend` seam, loops, schedules, checkpoints, the loss oracle, metrics, distillation and the Live gap. Readers and augmentation are `mocap-data`'s; SAM is `mocap-nn`'s | core, data, io, vision |
| `mocap-rig` | **Canonical Rig**: reference humanoid skeleton (55 bones, five-digit hands), FK, IK setup and solvers, rig description format. Neutral: usable by both sides | core |
| `mocap-physics` | Physical Body definition, `PhysicsBackend` trait, kinematic backend, Rapier backend (declared and unwritten — `rapier3d` resolves; `PHY-4`), later GPU sim | core, rig |
| `mocap-rl` | Environments, PPO, policy networks, reward terms, training harness | core, data, rig, physics, style, nn |
| `mocap-style` | Style temperature, motion-intent transforms, text conditioning | core, rig |
| `mocap-retarget` | Retargeting engine (retarget-in/out, rig mapping), animation post-processing, deformation channels (squash/stretch), export | core, rig, physics |
| `mocap-nn` | Tensor-framework seam: Burn devices, conversions, generic blocks, SAM and optimisation, MLP/actor-critic, PPO, running normalisation, checkpoint framing | core, data |
| `mocap-burn` | Extraction models on the Burn seam: blocks, `PyramidTransformer`, heads, `YoloBackbone`, `ConvNextV2`, the IoU family, `BurnTrainer`, weight folding | core, data, vision, train, nn |
| `mocap-daemon` | Process hosting both systems, protocol server | all of the above |
| `mocap-cli` | Developer CLI: train, evaluate, record, replay, export | all |

### Hard dependency rule
The decision and its reasoning: [DEC-22](adr/dec-22-extraction-mapper-separation.md).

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
- **Daemon** ([DEC-9](adr/dec-09-process-model-and-runtime.md)): one Rust process owns GPU contexts, models and simulation. It exposes a local socket (Unix domain socket / named pipe, with a TCP-localhost option) speaking the protocol defined in 02 (stream messages) plus a small control API (sessions, config, start/stop, recording, retarget requests).
- **Pipelines** inside the daemon run as independent tasks connected by bounded channels: `capture → extraction → (optional record) → mapper → retarget → client`. Back-pressure policy: drop oldest and degrade quality in Live mode, block in Transfer mode. Mode is a per-session setting ([modes](modes.md)); Live sessions run under a budget governor.
- **Stages are injected, not edited in.** A pipeline's stages come from `DaemonConfig::stages`, a factory the caller supplies, rather than from a hardcoded list in `pipeline.rs`. That is what makes the causality gate a reusable harness over `pipeline::Stages` instead of a test of one model: a future Live model is covered by pointing `DaemonConfig::stages` at its factory ([mocap-daemon](../crates/mocap-daemon/SPEC.md)). Tests substitute their own stages the same way.
- **GPU sharing**: extraction and the policy may use the same wgpu device; scheduling is cooperative via a single submission queue owned by the daemon.
- **Transfer jobs** (take processing, training) run through the CLI or as daemon jobs with progress events.

## Modes
Every component has a **Transfer** variant (non-causal, bidirectional, large) and a **Live** variant (causal, distilled, budgeted), selected per session behind the same interfaces. The cross-cutting requirements (20 % GPU/CPU/VRAM cap, latency, causality tests) are in [modes](modes.md).

## Time model
All frames carry a monotonic capture timestamp in seconds (f64) from a single clock domain per session. The multi-device capture system does camera capture, calibration and multi-camera clock sync: it applies intrinsic calibration to the frames, provides the extrinsic parameters, and delivers frames already timestamped in that domain. The mapper resamples to the simulation tick (default 60 Hz, configurable) using timestamps, never frame counts.

## Cross-cutting concerns
- **Config**: typed config structs loaded from TOML; no hardcoded dataset or model paths (replaces the legacy hardcoded network share).
- **Errors/logging**: `thiserror` in libraries, `tracing` everywhere.
- **Testing**: unit tests on the CPU backend; golden-file tests using recorded takes; GPU tests gated behind a feature/CI label. No GPU test has ever run (the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)` on the development machine), so every number in this workspace is a CPU number.
- **Licensing**: the repo is GPL-3.0; ported third-party code must be compatibility-checked (see open-questions.md).

## Open questions
Both of this document's long-standing questions — one process or two, and async runtime or threads
— are **taken**: [DEC-9](adr/dec-09-process-model-and-runtime.md). One process, threads plus
bounded channels, no async runtime, revisited only if the GPU submission queue forces it. They are
recorded here because they were asked here for eight days after the answer had already shipped in
`mocap-daemon`, which is the failure [DEC-15](adr/dec-15-decision-records.md) was written to stop.

The crate graph's own rule is [DEC-22](adr/dec-22-extraction-mapper-separation.md), and the two
decisions this document's shape rests on are [DEC-19](adr/dec-19-canonical-rig.md) (one Canonical
Rig) and [DEC-20](adr/dec-20-two-modes.md) (both modes first-class).

Nothing else about the architecture is open.
