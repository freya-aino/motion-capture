# Specs

Living specifications for the Rust rewrite of the homemade motion capture system. Everything here is **draft** and expected to change; when code and spec disagree, fix one of them in the same change.

A great deal of this workspace is implemented, tested and **not validated against reality**: there are no datasets, no usable GPU and no dynamics solver here. Read [status](status.md) before reading a green test suite as a working motion-capture system.

## Conventions
- Every spec (docs, and a crate's `SPEC.md` or `README.md`) starts with a header block: `Status` (draft / agreed / implemented), `Owner`, `Last revised`.
- Every spec ends with an **Open questions** section. Resolved questions move into the body; unresolved ones are mirrored in [open-questions.md](open-questions.md).
- Keywords MUST / SHOULD / MAY are used loosely, MUST marks things other specs depend on.
- A claim about the code can be **tagged so it cannot go stale quietly**, and
  `tools/check_docs.py` checks the tag against the source:
  `<!-- absent: <crate>::<Symbol> -->` says a symbol does not exist and fails when it
  appears; `<!-- pinned-by: <test> -->` says a test asserts the sentence and fails when that
  test is renamed or deleted. (Written with metavariables on purpose: a real tag here would
  be a real claim, and this file is describing the form, not asserting anything.) Both are opt-in, and they go on claims that have
  already gone stale once — four rows here described landed work as missing, each contradicted
  by a test sitting in the repo. Checking *every* identifier a spec cites was measured and
  rejected: 172 of 462 resolve to no definition and almost none are stale, being bone names,
  serde fields, dataset keys and Blender's own API.
- Wording the workspace has measured and withdrawn is listed in [retracted](retracted.md) as
  patterns, so a retraction cannot be half-applied; quoting or striking one through is how you
  cite it without re-asserting it.

## Index
Cross-cutting documents live here; each component documents itself next to its code, in
exactly one file. It starts as `SPEC.md`, carrying the missing-work registry the
[integration plan](integration-plan.md) orders; when that registry **first** empties the spec
becomes `README.md` and the `SPEC.md` is deleted, because the document has stopped being a
contract about work still to do. The transform is **one-way**: a `README.md` may carry a registry
again, so the name means "this component has been complete at least once" rather than "nothing is
outstanding right now" — `mocap-core` crossed that boundary four times in two days before the rule
was fixed, and every crossing renames a file every other document links to.
`tools/check_docs.py` refuses both names at once and never inspects which rows are in either.

| Document | Topic |
| --- | --- |
| [vision](vision.md) | Problem, goals, non-goals, principles, glossary |
| [modes](modes.md) | Transfer vs Live: requirements, resource budget, design rules |
| [architecture](architecture.md) | Two-system architecture, Cargo workspace, process model |
| [roadmap](roadmap.md) | Milestones, legacy port table, risks |
| [open-questions](open-questions.md) | Consolidated open questions and known defects |
| [status](status.md) | Per-component implementation status, test counts and blockers |
| [retracted](retracted.md) | Wording this workspace measured and withdrew, as patterns `check_docs.py` enforces |
| [integration plan](integration-plan.md) | What is missing, in what order: phases, gates, the vertical slice and the blocker-gated tracks |

| Component spec | Topic |
| --- | --- |
| [vision survey](research/vision-survey.md) | CNN and transformer backbones, segmentation, whole-body keypoints and SMPL-X heads: what exists, what we use per mode |
| [retargeting survey](research/retargeting-survey.md) | Learned retargeting methods and the conclusions drawn |
| [mocap-core](../crates/mocap-core/README.md) | Perception Stream: contract between extraction and mapper |
| [mocap-vision](../crates/mocap-vision/SPEC.md) | Hierarchical extraction and multi-camera fusion |
| [mocap-burn](../crates/mocap-burn/SPEC.md) | Burn/wgpu stack, backbones, heads, losses, legacy quirks |
| [mocap-nn](../crates/mocap-nn/README.md) | The tensor-framework seam: the only crate besides `mocap-burn` that may name `burn` |
| [mocap-data](../crates/mocap-data/SPEC.md) | Object storage, dataset readers, augmentation |
| [mocap-train](../crates/mocap-train/SPEC.md) | Training loop, checkpoints, tracking |
| [mocap-io](../crates/mocap-io/SPEC.md) | Takes, importers |
| [mocap-rig](../crates/mocap-rig/SPEC.md) | Canonical Rig: skeleton, FK, IK setup, IK replication |
| [mocap-physics](../crates/mocap-physics/SPEC.md) | Physical Body, simulation backends |
| [mocap-rl](../crates/mocap-rl/SPEC.md) | RL task, curriculum, metrics |
| [mocap-style](../crates/mocap-style/SPEC.md) | Style temperature, Motion Intent transforms |
| [mocap-retarget](../crates/mocap-retarget/SPEC.md) | Retargeting engine, post-processing, squash and stretch, export |
| [mocap-daemon](../crates/mocap-daemon/SPEC.md) | Process host and socket protocol |
| [mocap-cli](../crates/mocap-cli/SPEC.md) | Developer CLI |
| [Blender addon](../addons/blender/SPEC.md) | Blender integration via the daemon |

## Decisions taken so far
- ML stack: **Burn** with wgpu/CubeCL backends (vendor-agnostic).
- Physics: **Rapier first**, custom GPU-parallel simulator later, behind one trait.
- Blender: pure-Python addon talking to a **standalone Rust daemon** (no PyO3).
- Retargeting: one **Canonical Rig** (hub and spoke) with an IK setup; motion is IK-replicated on it before physics, post-processed after, then retargeted out to any conforming skeleton.
- Modes: **Transfer** (offline, bidirectional, quality) and **Live** (causal, real time, ≤ 20 % GPU/CPU/VRAM) are both first-class; see [modes](modes.md).
- Repo: Cargo workspace in this repo; current Python code moves to `legacy/` at milestone M0.

## Traceability (brief → spec)
| Requirement | Where |
| --- | --- |
| Rewrite in Rust | architecture, mocap-burn, roadmap |
| GPU-vendor-agnostic training | mocap-burn (backends, CI matrix) |
| Hierarchical extraction from camera feed | mocap-vision |
| Multi-feed fusion for higher fidelity | mocap-vision (multi-camera fusion) |
| Fine-tuned best-practice backbones, Rust-native | mocap-burn (backbones) |
| Noisy mocap, metadata, VAE latents, classifications as input | mocap-core, mocap-rl |
| RL-trained physically constrained rigid body | mocap-physics, mocap-rl |
| Characters transferred onto that body | mocap-retarget |
| Separation of extraction vs physics mapper + retargeter | vision, architecture, mocap-core |
| Style temperature 0..1 (+ text prompt) | mocap-style |
| Squash and stretch, camera-referenced staging | mocap-style, mocap-retarget |
| Blender addon | Blender addon |
