# Specs

Living specifications for the Rust rewrite of the homemade motion capture system. Everything here is **draft** and expected to change; when code and spec disagree, fix one of them in the same change.

## Conventions
- Every spec starts with a header block: `Status` (draft / agreed / implemented), `Owner`, `Last revised`.
- Every spec ends with an **Open questions** section. Resolved questions move into the body; unresolved ones are mirrored in [09-open-questions.md](09-open-questions.md).
- Keywords MUST / SHOULD / MAY are used loosely, MUST marks things other specs depend on.

## Index
| Spec | Topic |
| --- | --- |
| [00-vision](00-vision.md) | Problem, goals, non-goals, principles, glossary |
| [01-architecture](01-architecture.md) | Two-system architecture, Cargo workspace, process model |
| [02-interchange-format](02-interchange-format.md) | The Perception Stream: contract between extraction and mapper |
| [03-extraction-pipeline](03-extraction-pipeline.md) | Hierarchical extraction and multi-camera fusion |
| [04-models-and-training](04-models-and-training.md) | Burn/wgpu stack, backbones, datasets, training |
| [05-physics-and-rl](05-physics-and-rl.md) | Physical body, simulation backends, RL policy |
| [06-retargeting-and-style](06-retargeting-and-style.md) | Retargeting, style temperature, squash and stretch |
| [07-blender-addon](07-blender-addon.md) | Blender integration via the daemon |
| [08-roadmap-and-migration](08-roadmap-and-migration.md) | Milestones, legacy port table, risks |
| [09-open-questions](09-open-questions.md) | Consolidated open questions |

## Decisions taken so far
- ML stack: **Burn** with wgpu/CubeCL backends (vendor-agnostic).
- Physics: **Rapier first**, custom GPU-parallel simulator later, behind one trait.
- Blender: pure-Python addon talking to a **standalone Rust daemon** (no PyO3).
- Repo: Cargo workspace in this repo; current Python code moves to `legacy/` at milestone M0.

## Traceability (brief → spec)
| Requirement | Where |
| --- | --- |
| Rewrite in Rust | 01, 04, 08 |
| GPU-vendor-agnostic training | 04 (backends, CI matrix) |
| Hierarchical extraction from camera feed | 03 |
| Multi-feed fusion for higher fidelity | 03 (multi-camera fusion) |
| Fine-tuned best-practice backbones, Rust-native | 04 (backbone strategy) |
| Noisy mocap, metadata, VAE latents, classifications as input | 02, 05 |
| RL-trained physically constrained rigid body | 05 |
| Characters transferred onto that body | 06 (retargeting) |
| Separation of extraction vs physics mapper + retargeter | 00, 01, 02 |
| Style temperature 0..1 (+ text prompt) | 06 |
| Squash and stretch, camera-referenced staging | 06 |
| Blender addon | 07 |
