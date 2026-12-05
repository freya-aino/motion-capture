# 10 Component Status

Status: draft · Owner: freya · Last revised: 2026-12-05

Per-component state of the workspace, with the test count each component carries and what
blocks it from going further. It is deliberately separate from [roadmap](roadmap.md): the
milestones change rarely, this table changes whenever code lands.

**Read the test counts as coverage of the implementation, not as evidence that the system
works.** Almost nothing here has been run against real data, a real GPU or a real dynamics
solver. A green suite in this workspace means the code does what its spec says it does; it
does not mean the result is motion capture. Where a component is marked *implemented,
unvalidated*, that is the whole claim.

## Rust crates

Counts are from `cargo test --workspace --no-fail-fast` (unit plus integration tests per
crate, summed over a crate's test binaries, CPU only, default features).

| Component | Tests | State | What blocks further progress |
| --- | --- | --- | --- |
| `mocap-core` | 175 | Implemented. Perception Stream types, math, topologies, wire framing, protocol. | Wire encoding is still an open choice (serde/CBOR today); `RefusalKind` for machine-readable handshake refusals is unbuilt. |
| `mocap-rig` | 96 | Implemented. 55 deform + 27 system bones, FK, limits, analytic and whole-body IK, canonical solve. | Three defects in [open-questions](open-questions.md): the foot-lock release gate, `limits::compose`/`decompose` outside the π-ball, and the Transfer/Live contact-threshold disagreement. No real motion has been solved through it. |
| `mocap-physics` | 64 | Implemented. Body description as data, `PhysicsBackend` trait, kinematic backend, metrics. | `rapier3d` cannot be fetched (HTTP 403), so there is **no dynamics solver**: no articulated-body inertia, no constraint solve, no solved contact forces. The foot capsule's radius exceeds the ankle's height, so the canonical body rests inside the floor. No self-penetration metric. |
| `mocap-rl` | 94 | Implemented, unvalidated. Observation/action layouts, reward, episodes, `TrackingEnv`, PPO, checkpoints, evaluation harness. | No mocap corpus and no GPU, so no trained policy. No dynamics backend, so `fall_rate` is structurally unreachable and no number here is a dynamics result. Noise profiles are read in radians against a metres-valued format. |
| `mocap-style` | 46 | Implemented (procedural layer in full), unvalidated. Eight operators, `s = 0` identity asserted bitwise over every subset of the stack. | The learned style module needs stylised clips; the text encoder is undecided; camera-referenced staging needs a silhouette metric; plausibility-vs-`s` needs a trained policy. |
| `mocap-retarget` | 113 | Implemented (deterministic path in full), unvalidated. Conformance, auto-mapping, stages 1–6, post-processing, keyframe reduction, layer separation. | Retarget-**in** from a foreign skeleton is not written. The learned residual needs licences, paired data and meshes. Stage 6 can only assert penetration is non-increasing, because a legal canonical pose is not penetration-free. |
| `mocap-nn` | 55 | Implemented. Device seam, conversions, generic blocks, SAM, MLP/ActorCritic, PPO, running norm, checkpoint framing. | The VQVAE motion prior is planned, not written. `wgpu` unrun (no Vulkan ICD). |
| `mocap-burn` | 50 | Implemented on CPU (`flex`). Blocks, `PyramidTransformer`, heads, `YoloBackbone`, `ConvNextV2`, IoU family, SAM, `BurnTrainer`. | No GPU: the M1 throughput gate, cross-backend numeric agreement, the VRAM report and the deformable-attention spike have no CPU stand-in. No PyTorch environment and no network, so golden-tensor parity skips. `export_weights() -> FoldedWeights` is unwritten, which blocks Live export. |
| `mocap-data` | 114 | Implemented against fixtures. `ObjectStore` with a conformance suite, seven dataset readers, prefetch loader, splits, feature cache. | **No reader is validated against real data** — no corpus is present and none can be downloaded. `S3Store` needs the service's endpoint and credentials. HAKE, FreiHAND and COFW readers need a real annotation file to write against. Most augmentations and keypoint-aware preprocessing are unwritten. |
| `mocap-train` | 85 | Implemented against stub backends. `TrainBackend` seam, `fit`, schedules, checkpoints, loss oracle, metrics log, distillation loop, Live gap, feature-cache rules, export envelope. | No datasets, no GPU: every loop is exercised against deterministic stubs. The Live gap covers detection boxes only, the one head that exists. |
| `mocap-vision` | 106 | Declarative layer only. Stage/cascade configs with eager shape validation, output contracts, SMPL-X map, quality ladder, noise-profile format. | Framework-free by mandate, so no model lives here. The Live backbone bake-off needs a GPU; dataset metrics and measured noise statistics need corpora; SMPL-X use needs a licence answer. |
| `mocap-io` | 31 | Implemented. Take container with a truncation and corruption sweep, BVH import, glTF `.glb` export validated against headless Blender 5.2. | The container has no checksum (~6 % of single-byte flips decode to a well-formed frame). The exported `.glb` declares an unreferenced skin. No FBX writer; no engine importer tested. |
| `mocap-daemon` | 99 | Implemented. Transports, sessions, jobs, back-pressure, budget governor, quality ladder, causality harness, style and retarget stages. | The budget governor has no `GpuProbe` to read, so Live budget enforcement is untested against a real device. Refusals carry free text only. Process model and async-runtime choices still open. |
| `mocap-cli` | 48 | Implemented. `check-config`, `train`, `eval`, `export`, `record`, `replay`, `bench`. | `export --mode live` exits 3 by design until `mocap-burn` can fold weights. `bench` reports GPU/VRAM as *not measured*, so a Live verdict is **undecided**, not a pass, and will stay so until a reference machine exists. |

Workspace total: **1176** Rust tests, all passing, one doc-test ignored. Verified by a full
`cargo test --workspace --no-fail-fast` run on 2026-12-05.

## Blender addon

`python3 addons/blender/tests/run_tests.py` — **144** tests, 1 skipped.

The `bpy`-free half (CBOR codec, wire framing, protocol builders, client and handshake,
coordinate conversion, Faceit matching, runtime dispatch) is covered. Nothing in `ui/` is
verified beyond import and registration, because Blender's UI cannot be exercised outside
Blender. The headless `blender -b` session is written and skipped: the manifest pins
`blender_version_min = "5.2.3"` and the Blender at hand is 5.2.2.

## The three blockers, in order of how much they hold up

1. **No datasets.** Nothing in extraction has been trained or measured; no mocap corpus means
   no trained policy, no learned retarget residual, no learned style module, no motion prior
   and no measured noise profile. Pending in S3, and `mocap-data` has no `S3Store` yet.
2. **No usable GPU.** The development machine has Intel integrated graphics with no Vulkan
   ICD, so `wgpu` cannot be instantiated at all. That blocks the M1 performance gate, the
   backbone bake-off, every VRAM figure and any decided Live budget verdict.
3. **No dynamics solver.** `rapier3d` returns HTTP 403 from crates.io. `KinematicBackend` is a
   behavioural stand-in with no articulated-body inertia and no constraint solver, so no claim
   about physics, balance, falling or contact force rests on anything yet.
