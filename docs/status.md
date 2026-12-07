# 10 Component Status

Status: draft · Owner: freya · Last revised: 2026-12-06

Per-component state of the workspace, with the test count each component carries and what
blocks it from going further. It is deliberately separate from [roadmap](roadmap.md): the
milestones change rarely, this table changes whenever code lands. What to do about each blocker,
in what order, is [integration plan](integration-plan.md); every component's SPEC now carries a
**Missing work** table of numbered items, and the next one for each component is listed below.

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
| `mocap-core` | 201 | Implemented. Perception Stream types, math, topologies, wire framing, protocol. | All of this crate's founding questions are now decided and tested: CBOR (`CORE-2`), `RefusalKind` (`CORE-1`), the contact band (`CORE-3`), flip maps (`CORE-9`), latents inline under a budget (`CORE-4`) and calibration by reference (`CORE-5`). What remains are three additions consumers asked for: `CORE-6`, `CORE-7`, `CORE-8`. |
| `mocap-rig` | 106 | Implemented. 55 deform + 27 system bones, FK, limits, analytic and whole-body IK, canonical solve. | Three defects in [open-questions](open-questions.md): the foot-lock release gate, `limits::compose`/`decompose` outside the π-ball, and the Transfer/Live contact-threshold disagreement. No real motion has been solved through it. |
| `mocap-physics` | 92 | Implemented. Body description as data, `PhysicsBackend` trait, kinematic backend, metrics. | The Rapier backend is unwritten (`PHY-4`), so there is **no dynamics solver**: no articulated-body inertia, no constraint solve, no solved contact forces. `PHY-1` fixed the grounding (the foot and toe **boxes** — not a capsule radius, as D1 said) and `PHY-3` added the self-penetration metric; `PHY-2` then measured D2 to be a **rig-limits** question (hip adduction is a free-leg range), carried by `RIG-8`. |
| `mocap-rl` | 101 | Implemented, unvalidated. Observation/action layouts, reward, episodes, `TrackingEnv`, PPO, checkpoints, evaluation harness. | No mocap corpus and no GPU, so no trained policy. No dynamics backend, so `fall_rate` is structurally unreachable and no number here is a dynamics result. Noise profiles are read in radians against a metres-valued format. |
| `mocap-style` | 63 | Implemented (procedural layer in full), unvalidated. Eight operators, `s = 0` identity asserted bitwise over every subset of the stack. | The learned style module needs stylised clips; the text encoder is undecided; camera-referenced staging needs a silhouette metric; plausibility-vs-`s` needs a trained policy. |
| `mocap-retarget` | 129 | Implemented (deterministic path in full), unvalidated. Conformance, auto-mapping, stages 1–6, post-processing, keyframe reduction, layer separation. | Retarget-**in** from a foreign skeleton is not written. The learned residual needs licences, paired data and meshes. Stage 6 can only assert penetration is non-increasing, because a legal canonical pose is not penetration-free. |
| `mocap-nn` | 69 | Implemented. Device seam, conversions, generic blocks, SAM, MLP/ActorCritic, PPO, running norm, checkpoint framing. | The VQVAE motion prior is planned, not written. `wgpu` unrun (the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)`). |
| `mocap-burn` | 60 | Implemented on CPU (`flex`). Blocks, `PyramidTransformer`, heads, `YoloBackbone`, `ConvNextV2`, IoU family, SAM, `BurnTrainer`. | No GPU: the M1 throughput gate, cross-backend numeric agreement, the VRAM report and the deformable-attention spike have no CPU stand-in. No PyTorch environment and no network, so golden-tensor parity skips. `export_weights() -> FoldedWeights` is unwritten, which blocks Live export. |
| `mocap-data` | 179 | Implemented against fixtures. `ObjectStore` with a conformance suite, seven dataset readers, prefetch loader, splits, feature cache. | **No reader is validated against real data** — no corpus is present and none can be downloaded. `S3Store` needs the service's endpoint and credentials. HAKE, FreiHAND and COFW readers need a real annotation file to write against. `DATA-3` has since landed seven augmentations and keypoints through preprocessing (the flip permutes indices via `mocap_core::flip`, not just the coordinates); `DATA-7` is what remains (keypoints through `Batch`). |
| `mocap-train` | 95 | Implemented against stub backends. `TrainBackend` seam, `fit`, schedules, checkpoints, loss oracle, metrics log, distillation loop, Live gap, feature-cache rules, export envelope. | No datasets, no GPU: every loop is exercised against deterministic stubs. The Live gap covers detection boxes only, the one head that exists. |
| `mocap-vision` | 148 | Declarative layer only. Stage/cascade configs with eager shape validation, output contracts, SMPL-X map, quality ladder, noise-profile format. | Framework-free by mandate, so no model lives here. The Live backbone bake-off needs a GPU; dataset metrics and measured noise statistics need corpora; SMPL-X use needs a licence answer. |
| `mocap-io` | 34 | Implemented. Take container with a truncation and corruption sweep, BVH import, glTF `.glb` export validated against headless Blender 5.2. | The container has no checksum (~6 % of single-byte flips decode to a well-formed frame). The exported `.glb` declares an unreferenced skin. No FBX writer; no engine importer tested. |
| `mocap-daemon` | 134 | Implemented. Transports, sessions, jobs, back-pressure, budget governor, quality ladder, causality harness, style and retarget stages. | `DMN-1`/`DMN-5` have since asserted the probe contract (`None` is unmeasured, never zero) and driven the governor over a scripted load profile; a **real** probe still needs a device API, so Live enforcement remains untested against hardware. Refusals carry free text only. Process model and async-runtime choices still open. |
| `mocap-cli` | 73 | Implemented. `check-config`, `train`, `eval`, `export`, `record`, `replay`, `bench`. | `export --mode live` exits 3 by design until `mocap-burn` can fold weights. `bench` reports GPU/VRAM as *not measured*, so a Live verdict is **undecided**, not a pass, and will stay so until a reference machine exists. |

Workspace total: **1484** Rust tests (1176 when the integration plan was written), all passing,
one doc-test ignored. Verified by a full `cargo test --workspace --no-fail-fast` run on 2026-12-07.
Per-crate counts in the table above are from `cargo test -p <crate>` on the same date.

## What comes next per component

One item each: the next thing to build, by the ordering in the [integration plan](integration-plan.md).
`P0` is a decision, `P1`–`P3` need no dataset, GPU or solver, `P4` is gated on one of them.

| Component | Next item | Phase |
| --- | --- | --- |
| `mocap-core` | ✅ every item done (`CORE-1`…`CORE-11`) — 232 tests. `CORE-6`'s client half is still absent (`ADD-2`) and **no client has read a rig description** | P3 |
| `mocap-rig` | ✅ `RIG-1`…`RIG-5`, `RIG-7`, `RIG-8`, `RIG-9` landed — 121 tests. **Every item in this crate is done** except `RIG-6` (finger synergy), which needs hand data | P4 |
| `mocap-physics` | ✅ `PHY-3`, `PHY-1`, `PHY-2`, `PHY-8` landed; D2 settled by `RIG-8` · `PHY-4` waits on the solver, `PHY-6` is the only shape-side lead left | P1, P4 |
| `mocap-rl` | ✅ `RL-1`, `RL-2`, `RL-6`, `RL-4`, `RL-5`, `RL-8` landed · **every non-gated item in this crate is done** — 133 tests · `RL-3`/`RL-9`/`RL-11` need the solver or a layout change | P3, P4 |
| `mocap-vision` | ✅ `VIS-1`, `VIS-2`, `VIS-3`, `VIS-4`, `VIS-5`, `VIS-9` landed — 174 tests · **every non-gated item is done** — 180 tests, outlier rejection included; `VIS-6`/`VIS-7` and the appearance term need a corpus, a device or a model | P3, P4 |
| `mocap-retarget` | ✅ `RET-6`, `RET-1`, `RET-3`, `RET-7` landed · `RET-2` landed in its ground half (1.17346644e-7 m) with its self half closed as unreachable · `RET-4`/`RET-5` need data and a licence answer | P2, P4 |
| `mocap-io` | ✅ `IO-1`, `IO-2`, `IO-5` landed · `IO-3`/`IO-4` gated on the engine decision, `IO-6` (import an armature) is the one that bounds everything else | P2, P4 |
| `mocap-cli` | ✅ `CLI-1`, `CLI-3`, `CLI-4` landed — gate G3, the slice · next `CLI-5` (**no daemon binary exists**), `CLI-6` (assemble the Live gate) | P2, P3 |
| Blender addon | ✅ `ADD-1`, `ADD-3`, `ADD-2`, `ADD-4`, `ADD-5` landed — 250 tests · remainders: proportion fit (needs `CORE-8`), bone scale (needs a channel declaration), and `CLI-5` so a launch can target a real binary | P3 |
| `mocap-daemon` | ✅ `DMN-1`…`DMN-14` all landed — **188 tests**. Every non-gated item in this crate is done; `DMN-15` (re-measure the excluded IK re-apply in release on the reference machine) is gated on `DEC-11` | P4 |
| `mocap-burn` | ✅ `BURN-1`, `BURN-2` landed · `BURN-5` (the M2 heads) is the next CPU-writable item · `BURN-3`/`BURN-4`/`BURN-6` need a PyTorch env or a device | P3, P4 |
| `mocap-nn` | ✅ `NN-1`, `NN-2` landed, plus the supervised regression step `RL-10` needed — 79 tests. **Every item in this crate is done** | P3 |
| `mocap-train` | ✅ `TRAIN-1`…`TRAIN-5` landed — 125 tests. **Every item in this crate is done**; real runs need a corpus and a GPU | P4 |
| `mocap-data` | ✅ `DATA-1`, `DATA-2`, `DATA-3`, `DATA-5`, `DATA-7` landed — 187 tests · `DATA-4`/`DATA-6`/`DATA-8` all need the corpus or an endpoint | P4 |
| `mocap-style` | ✅ `STY-1`, `STY-4`, `STY-5`, `STY-6` landed — **every item in this crate is done**; `STY-2`/`STY-3` need stylised data and a text encoder | P4 |

## Blender addon

`python3 addons/blender/tests/run_tests.py` — **144** tests, 1 skipped.

The `bpy`-free half (CBOR codec, wire framing, protocol builders, client and handshake,
coordinate conversion, Faceit matching, runtime dispatch) is covered. Nothing in `ui/` is
verified beyond import and registration, because Blender's UI cannot be exercised outside
Blender. The headless `blender -b` session is written and skipped: the manifest pins
`ADD-1` has since settled this: the shipped baseline was extracted from **5.2.2** (`rest_pose.toml` records it) while the installed Blender is **5.2.3**, which reproduces that baseline byte-identically — so the meta-rig is stable across the bump; the manifest pins 5.2.2, the extraction version, and the session **runs** against a real Rigify meta-rig in `blender -b`. `ADD-3` then added the bake: five Actions on five NLA tracks (body, hands, face, deformation, confidence), the layer partition asserted against `canonical_rig.toml` — **167 tests**. Keys are **dense** (the reduction needs `CORE-7`), the daemon is still the Python mock, and most of `ui/` is still unexercised (`ADD-2`).

## The three blockers, in order of how much they hold up

1. **No datasets.** Nothing in extraction has been trained or measured; no mocap corpus means
   no trained policy, no learned retarget residual, no learned style module, no motion prior
   and no measured noise profile. Pending in S3, and `mocap-data` has no `S3Store` yet.
2. **No usable GPU — and `NN-2` narrowed why.** It is the Vulkan *loader*, not the driver: the Intel ICD manifest and Mesa libs are installed and a render node exists, but `libvulkan.so.1` is absent (as is `libEGL.so.1`, so GL fails the same way), and the smoke check reports 0 adapters over `Backends(VULKAN | GL)`. **That may be installable on this machine** rather than needing new hardware. The development machine has Intel integrated graphics with no Vulkan
   ICD, so `wgpu` cannot be instantiated at all. That blocks the M1 performance gate, the
   backbone bake-off, every VRAM figure and any decided Live budget verdict.
3. **No dynamics solver.** The Rapier backend is unwritten (`PHY-4`). `KinematicBackend` is a
   behavioural stand-in with no articulated-body inertia and no constraint solver, so no claim
   about physics, balance, falling or contact force rests on anything yet. This was recorded
   as `rapier3d` returning HTTP 403 from crates.io, which is false: the crate resolves, and
   only crates.io's web API refuses unknown user agents. Unlike the other two blockers, this
   one is a port waiting on a dependency go-ahead, not a missing external.
