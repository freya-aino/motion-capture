# 10 Component Status

Status: draft · Owner: freya · Last revised: 2026-12-28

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
| `mocap-core` | 242 | Implemented; **documented as [README](../crates/mocap-core/README.md)**, which it now stays whatever is filed against it — the SPEC→README transform was made one-way after this file crossed the boundary four times in two days. `CORE-1`…`CORE-13` all landed. Perception Stream types, math, topologies, wire framing, protocol. | All of this crate's founding questions are now decided and tested: CBOR (`CORE-2`), `RefusalKind` (`CORE-1`), the contact band (`CORE-3`), flip maps (`CORE-9`), latents inline under a budget (`CORE-4`) and calibration by reference (`CORE-5`). What remains are three additions consumers asked for: `CORE-6`, `CORE-7`, `CORE-8`. |
| `mocap-rig` | 126 | Implemented. 55 deform + 27 system bones, FK, limits, analytic and whole-body IK, canonical solve. | Its three defects are fixed — the foot-lock release gate (D3, `RIG-1`), `limits::compose`/`decompose` outside the π-ball (D4, `RIG-2`) and the Transfer/Live contact-threshold disagreement (D5, `CORE-3`/`RIG-3`). No real motion has been solved through it, and `RIG-6` needs hand data. |
| `mocap-physics` | 112 | Implemented. Body description as data, `PhysicsBackend` trait, kinematic backend, metrics, and — behind the non-default `rapier` feature — the **Rapier backend**. The 112 is the default feature set; with `rapier` on it is **128**, and CI now runs that build too. **Physics alignment** (`PHY-12`) is here: `align::Aligner` plays a reference on the body under the oracle action with a residual root wrench, and reports that wrench as a fraction of body weight — 0.034 W for a standing take on Rapier, the whole weight for a floating one. | `PHY-4` landed, so there is a dynamics solver: `RapierBackend` gives articulated-body inertia, a constraint solve and solved contact forces over a reduced-coordinate multibody. Re-measuring the metrics against it found **D13** — the foot had no collision shape where the rig's heel marker is, so a heel the retargeter had planted could not be realised — fixed by `PHY-11` with a heel pad at the rig's own marker, under [DEC-41](adr/dec-41-physics-refines-motion.md): physics refines a reference, and standalone balance is a non-goal. `PHY-9`'s second half is open, since no policy has been trained on it. `PHY-1` fixed the grounding (the foot and toe **boxes** — not a capsule radius, as D1 said) and `PHY-3` added the self-penetration metric; `PHY-2` then measured D2 to be a **rig-limits** question (hip adduction is a free-leg range), carried by `RIG-8`. |
| `mocap-rl` | 157 | Implemented, unvalidated. Observation/action layouts, reward, episodes, `TrackingEnv`, PPO, checkpoints, evaluation harness. | No mocap corpus and no GPU run, so no trained policy. A dynamics backend exists since `PHY-4` (`mocap-physics`' `RapierBackend`, behind the `rapier` feature) and answers that a fall is reachable, but no policy has been trained on it, so no `fall_rate` here has yet been measured on a solver (`RL-11`). The noise-profile units are no longer a defect: `VIS-3` declares `kind` and `units`, `RL-1` refuses a position profile by name, and the radian is pinned by arithmetic rather than by the field name ([DEC-6](adr/dec-06-noise-profile-units.md)) — what the profiles still lack is measured numbers (`VIS-6`, corpus-gated). |
| `mocap-style` | 64 | Implemented (procedural layer in full), unvalidated. Nine operators, `s = 0` identity asserted bitwise over every subset of the stack. <!-- pinned-by: every_subset_of_the_stack_is_bitwise_identity_at_zero_temperature --> | The learned style module needs stylised clips (`STY-2`); the text encoder is decided ([DEC-33](adr/dec-33-text-encoder.md)) but unbuilt behind it (`STY-3`); camera-referenced staging landed with its silhouette metric (`STY-1`); plausibility-vs-`s` needs a trained policy. |
| `mocap-retarget` | 155 | Implemented (deterministic path in full), unvalidated. Conformance, auto-mapping, stages 1–6, post-processing, keyframe reduction, layer separation. | Retarget-**in** landed (`RET-1`, `incoming.rs`) <!-- pinned-by: a_foreign_rig_maps_in_to_the_canonical_rig -->, but **no real foreign skeleton has been through it** — every source in its tests is `fixture::foreign` or another clone of `Rig::canonical()`. The learned residual needs licences, paired data and meshes. Stage 6 can only assert penetration is non-increasing, because a legal canonical pose is not penetration-free. |
| `mocap-nn` | 85 | Implemented; **documented as [README](../crates/mocap-nn/README.md), its registry empty**. Device seam, conversions, generic blocks, SAM, MLP/ActorCritic, PPO, running norm, checkpoint framing, the `Vqvae` motion prior and its trainer, distillation, int8 activation site hooks (`quant::act`). | Nothing is filed against this crate. `wgpu` has run one operation: since 2026-12-28 `NN-2`'s smoke check constructs a device on the AMD Radeon RX 9070 (Vulkan, radv Mesa 26.3.2) from inside the flake's dev shell (`nix develop`), which supplies the Vulkan loader that was missing. That is one multiply-add; no model has run on it. |
| `mocap-burn` | 86 | Implemented on CPU (`flex`). Blocks, `PyramidTransformer`, heads, `YoloBackbone`, `ConvNextV2`, IoU family, SAM, `BurnTrainer`. | No GPU run: the M1 throughput gate, cross-backend numeric agreement, the VRAM report and the deformable-attention spike have no CPU stand-in, and none has been run on the device that opens since 2026-12-28. No PyTorch environment and no network, so golden-tensor parity skips. `export_weights() -> FoldedWeights` **landed** (`BURN-1`) <!-- pinned-by: export_weights_round_trips_through_bytes --> and no longer blocks Live export; what is unwritten is wiring the calibration pass into `mocap export`, so the int8 artefact is weight-only (`BURN-8`). |
| `mocap-data` | 187 | Implemented against fixtures. `ObjectStore` with a conformance suite, seven dataset readers, prefetch loader, splits, feature cache. | **No reader is validated against real data** — no corpus is present and none can be downloaded. `S3Store` needs the service's endpoint and credentials. HAKE, FreiHAND and COFW readers need a real annotation file to write against. `DATA-3` has since landed seven augmentations and keypoints through preprocessing (the flip permutes indices via `mocap_core::flip`, not just the coordinates); `DATA-7` is what remains (keypoints through `Batch`). |
| `mocap-train` | 125 | Implemented against stub backends. `TrainBackend` seam, `fit`, schedules, checkpoints, loss oracle, metrics log, distillation loop, Live gap, feature-cache rules, export envelope. | No datasets, no GPU run: every loop is exercised against deterministic stubs. The Live gap covers detection boxes only, the one head that exists. |
| `mocap-vision` | 182 | Declarative layer only. Stage/cascade configs with eager shape validation, output contracts, SMPL-X map, quality ladder, noise-profile format. | Framework-free by mandate, so no model lives here. The Live backbone bake-off needs a GPU; dataset metrics and measured noise statistics need corpora; SMPL-X use needs a licence answer. |
| `mocap-io` | 46 | Implemented. Take container with a truncation and corruption sweep, BVH import, glTF `.glb` export validated against headless Blender 5.2. | The container has no checksum (~6 % of single-byte flips decode to a well-formed frame). The exported `.glb` declares an unreferenced skin. No FBX writer; no engine importer tested. |
| `mocap-daemon` | 220 | Implemented. Transports, sessions, jobs, back-pressure, budget governor, quality ladder, causality harness, style, physics alignment (opt-in, per session over the protocol, `DMN-20`/`DMN-21`) and retarget stages. | `DMN-1`/`DMN-5` have since asserted the probe contract (`None` is unmeasured, never zero) and driven the governor over a scripted load profile; a **real** probe still needs a device API, so Live enforcement remains untested against hardware. Refusals carry a machine-readable `RefusalKind` beside the free-text reason (`CORE-1`), including `Undecodable` for a message the daemon cannot decode — which it now answers and skips rather than dropping the connection (`DMN-16`). Process model and async-runtime choices still open. |
| `mocap-cli` | 123 | Implemented. `check-config`, `train`, `eval`, `export`, `serve`, `record`, `replay`, `bake`, `rollout`, `bench`, `gate`. | `export --mode live` is no longer refused up front — folding landed (`BURN-1`) — and the exit-3 path now survives only for an artefact nothing could fold. <!-- pinned-by: a_live_export_is_no_longer_refused_before_it_is_tried --> `bench` reports GPU/VRAM as *not measured*, so a Live verdict is **undecided**, not a pass, and will stay so until a reference machine exists. |

Workspace total: **1910** Rust tests (1176 when the integration plan was written), all passing,
three ignored. Verified by a full `cargo test --workspace --no-fail-fast` run on 2026-12-16, exit 0,
alongside **434** Python tests for the Blender addon (`python3 addons/blender/tests/run_tests.py`,
6 skipped — all six are the meta-tests that assert a skip is explained, so everything else ran).
That Python suite now costs 114 s, up from 34 s, and the increase is almost entirely real work
rather than overhead: about 45 s is `ADD-3`'s end-to-end bake of a 70-frame take, and ~14 s is
`ADD-1`'s real daemon inside Blender. The daemon solves a whole take before sending a frame, at
~0.9 s a frame, which is why `ADD-1`'s take is twelve frames: the reduction ratio is 34.5% at
twelve against 34.1% at seventy, so the full clip is baked where no Blender is paid for. Per-crate counts in the table above are that run's own figures, attributed by package,
and two of them were cross-checked against a separate `cargo test -p <crate>`: `mocap-core` 242 and
`mocap-daemon` 220 agree. The counts are **passing** tests, which is why a `#[test]` tally runs
higher where a crate has ignored tests: `mocap-daemon` carries 220 passing plus 2 ignored.

## What comes next per component

One item each: the next thing to build, by the ordering in the [integration plan](integration-plan.md).
`P1`–`P3` need no dataset, GPU or solver; `P4` is gated on one of them. **`P0` no longer appears
here**: every decision the plan reads is `taken`, so a decision is not a blocker class any more.
The records are [docs/adr/](adr/README.md), and `tools/check_docs.py` refuses a landed item that
depends on one still marked `proposed` — which is how four of them had gone quietly stale.

**Test counts belong to the table above and are not repeated here.** They used to be, and
three of them drifted: this table said 180, 199 and 107 where the crate table said 182, 208
and 118, because a landing updated one copy. A number stated twice in one document is a
number that will disagree with itself.

| Component | Next item | Phase |
| --- | --- | --- |
| `mocap-core` | ✅ `CORE-1`…`CORE-13` landed. `Reply::Rig` carries rest geometry a client can fit against, and `SessionOptions::target` is a `TargetSpec` carrying an inline armature as well as a diff, decoded by a hand-written `Deserialize` so neither form's bytes moved and both still name the key that is wrong. Nothing is outstanding; what is owed is a **client** that sends an armature, filed as `ADD-12`. `CORE-6`'s client half is still absent (`ADD-2`); the rig description is now read by a client (`ADD-8`, `ADD-9`), though the addon's UI still maps bones against the canonical name list | P3 |
| `mocap-rig` | ✅ `RIG-1`…`RIG-5`, `RIG-7`, `RIG-8`, `RIG-9` landed, now including `Rig::from_armature` so a rig can be built from outside the crate without arriving with a broken name index (`IO-6`). **Every item in this crate is done** except `RIG-6` (finger synergy), which needs hand data | P4 |
| `mocap-physics` | ✅ `PHY-1`, `PHY-2`, `PHY-3`, `PHY-4`, `PHY-5`, `PHY-8`, `PHY-11`, `PHY-12`, `PHY-13` landed — Rapier aligns a second of motion in 0.79 s now that the fingers are posed; D2 settled by `RIG-8`, D13 fixed under [DEC-41](adr/dec-41-physics-refines-motion.md) · `PHY-9` waits on a trained policy, `PHY-10` on the de Leva paper, `PHY-6` on meshes | P1, P4 |
| `mocap-rl` | ✅ `RL-1`, `RL-2`, `RL-4`, `RL-5`, `RL-6`, `RL-8`, `RL-9`, `RL-10`, `RL-13` landed · **every non-gated item in this crate is done** · `RL-3`/`RL-11` need the solver · `RL-12`'s **contact layout is corrected** ([DEC-12](adr/dec-12-contact-slots.md)): `hand_l/r` moved to `middle_3_l/r` and `thigh_l/r` were **added** beside `shin_l/r` rather than replacing them — the decision's own recommendation was to move the shins, and a sit plants them, so that half was measured wrong. Nine slots to eleven, `OBS_SCHEMA` 2 → 3, and a legal crawl now states its four contacts and reads `Support::Grounded` where it read `Flight`. What remains of `RL-12` is the `crawl` **generator** | P3 |
| `mocap-vision` | ✅ `VIS-1`, `VIS-2`, `VIS-3`, `VIS-4`, `VIS-5`, `VIS-9` landed · **every non-gated item is done**, outlier rejection included; what is left of `VIS-1`, plus `VIS-6`/`VIS-7`, needs a corpus, a device or both · `VIS-10` landed: the coordinate-classification bin count is declared and validated here rather than computed in `mocap-burn` | P4 |
| `mocap-retarget` | ✅ `RET-1`, `RET-2`, `RET-3`, `RET-6`, `RET-7` landed · `RET-2`'s ground half measured 1.17e-7 m and its self half is closed as unreachable · only `RET-4` (data) and `RET-5` (a licence answer) remain | P2, P4 |
| `mocap-io` | ✅ `IO-1`, `IO-2`, `IO-5`, `IO-6`, `IO-7` landed; a BVH armature *and* a glTF skin both import to a `Rig`, and `--target` reads both (`CLI-11`) — the skin recovering **55 of 55** bone frames at 0 rad where the hierarchy returns 50 of 55 *directions* and only **12** whole frames, because a BVH `OFFSET` states no roll · what is left: `IO-3`/`IO-4` on the engine decision, and a leaf bone's tail in a foreign skin, which glTF does not carry at all | P4 |
| `mocap-cli` | ✅ `CLI-1`, `CLI-3`…`CLI-9` landed, and `--target` now takes a `.bvh` armature as well as the diff format. `mocap serve` exists, the Live gate is assembled, all nine clips are reachable and an int8 export must name its calibration set · `CLI-7` has landed as `mocap shutdown` and needed **no** dependency — the rule said to forbid one was written down nowhere ([DEC-23](adr/dec-23-dependency-policy.md)) and [DEC-25](adr/dec-25-daemon-shutdown.md) took the protocol route; `CLI-2` still needs a real probe, and `CLI-10`/`CLI-11` have landed — `--target` reads a `.glb` skin as well as a `.bvh` hierarchy and the TOML diff, with `--target-up`, `--target-unit-scale` and `--target-leaf-length` reaching the importer and each refused by name on the formats it does not apply to, and an explicit scale that overrides a successful guess is **reported** on the run's own line rather than refused, because the guess has no failure case to defer to | P3, P4 |
| Blender addon | ✅ `ADD-1`, `ADD-3`…`ADD-5`, `ADD-7`…`ADD-9`, `ADD-11`, `ADD-12` landed and `ADD-2` all but one part · a real `mocap serve` runs *inside* `blender -b` and bakes a real take into `reduce`'s own key set; bone matching follows a described rig; declared channels drive bone scale; two of three overlays draw; the proportion fit measures a real armature against a described rig and the daemon applies it; the scene camera travels as `Style::view`, which closed `DMN-6`; and the scene's own armature travels inline, rolls intact to 1.9e-07 m · `ADD-6` is **decided** — [DEC-13](adr/dec-13-driven-bones.md) makes the **deform** bones the contract, with an optional FK-control pass outside it — so `ADD-10` now waits on a **Blender run** rather than on a ruling: its only coverage is the headless UI session, which needs a plausible character rig in place of four diagnostic joints and recomputed proportion-fit figures. What still needs a protocol stream is `ADD-2`'s Physical Body overlay, which has no `StreamKind` carrying a simulated body | P4 |
| `mocap-daemon` | ✅ `DMN-1`…`DMN-14`, `DMN-16`, `DMN-17`, `DMN-18`, `DMN-20`, `DMN-21` landed — physics alignment, asked for per session over the protocol behind `session_align` and reported back as each track's assist figure every frame — plus `ADD-3`'s reduced bake and the `bake_reduce` capability, and the job fixtures no longer have a wall clock to lose · `DMN-15` has landed as an **option** — the step is reachable per session and **off by default pending `DEC-11`**, because the measurements say it works and what is unsettled is which machine a Live verdict is about; a source above 30 Hz is refused by name rather than silently over budget, and [DEC-11](adr/dec-11-reference-machine.md) has since ruled that no reference machine is confirmed, which makes that default a settled consequence rather than a pending question · `DMN-3` has **landed**: [DEC-9](adr/dec-09-process-model-and-runtime.md) records one process, threads plus bounded channels and no async runtime, closing two questions `architecture.md` had gone on asking after the answer shipped | P3, P4 |
| `mocap-burn` | ✅ `BURN-1` (weights **and** activations), `BURN-2`, `BURN-5`, `BURN-9` landed; all three M2 heads overfit a synthetic batch, with the vacuity check run at learning rate 0 · `BURN-3`/`BURN-4`/`BURN-6`/`BURN-7` need a PyTorch env, a device or an int8 kernel | P4 |
| `mocap-nn` | ✅ `NN-1`, `NN-2` landed, plus the supervised regression step `RL-10` needed and `BURN-1`'s activation site hooks. **Every item in this crate is done**, and the spec is now a [README](../crates/mocap-nn/README.md) | P3 |
| `mocap-train` | ✅ `TRAIN-1`…`TRAIN-5` landed. **Every numbered item in this crate is done**; what is left is unnumbered and external — real runs need a corpus and a GPU, and the annotation port needs external programs | P4 |
| `mocap-data` | ✅ `DATA-1`, `DATA-2`, `DATA-3`, `DATA-5`, `DATA-7` landed · `DATA-4`/`DATA-6`/`DATA-8` all need the corpus or an endpoint | P4 |
| `mocap-style` | ✅ `STY-1`, `STY-4`, `STY-5`, `STY-6` landed — **every item in this crate is done**; `STY-2`/`STY-3` need stylised data and a text encoder | P4 |

## Blender addon

`python3 addons/blender/tests/run_tests.py` — **434** tests, 6 skipped. The six skips are the
meta-tests that assert a skip is explained: each one fires only when the session it guards *can*
run in this environment, so six skips mean every guarded session actually ran.

The `bpy`-free half (CBOR codec, wire framing, protocol builders, client and handshake,
coordinate conversion, Faceit matching, runtime dispatch) is covered against stubs. Three things
this section used to list as absent have since landed, and the earlier wording — 144 tests with
the headless session "written and skipped", the daemon a Python mock, the keys dense and `ui/`
unexercised — is withdrawn on all four counts:

- **The headless session runs.** `ADD-1` settled the version question: the shipped baseline was
  extracted from Blender **5.2.2** ([`rest_pose.toml`](../crates/mocap-rig/data/rest_pose.toml)
  records it) while the Blender installed here is **5.2.3**, which re-extracts that baseline
  byte-identically — so the Rigify meta-rig is stable across the bump. The manifest stays pinned
  at 5.2.2, the extraction version, so a user on 5.2.2 is not told to upgrade for a difference
  that does not exist; raising the pin needs a re-extraction, not an edit. The caveat is that
  5.2.2 produced the data but has never *hosted* the addon: every headless session here has run
  on 5.2.3, against a real Rigify meta-rig.
- **A real daemon runs inside Blender.** A real `mocap serve` is launched inside `blender -b` and
  bakes a real take. The Python mock is still what the fast tests talk to, but it is no longer
  the only daemon under test.
- **The bake is real and its keys are reduced.** `ADD-3` bakes a take into five Actions on five
  NLA tracks (body, hands, face, deformation, confidence), with the layer partition asserted
  against [`canonical_rig.toml`](../crates/mocap-rig/data/canonical_rig.toml). Poses still arrive
  **dense on the wire** — the reduction is a key set, not a decimation of the stream — and
  `mocap-retarget`'s `reduce` owns the algorithm: the addon sends `Command::Bake`'s `reduce`,
  reads `Event::BakeKeys` back and never reduces itself, because a second implementation of a
  fixed point is the one thing that could disagree with it. Confidence is exempt and stays one
  key per frame.
- **`ui/` is exercised.** Every panel draws and every operator runs in `blender -b`, checked
  against real RNA.

What is still unverified is narrower than "most of `ui/`", and it is bounded by what a headless
run can see rather than by effort. A `draw` is called, so what each panel *asks* for — its
properties, operators, text and icons — is checked; but no region is ever laid out, so whether
Blender then arranges it legibly is invisible here. The stream operator's modal path cannot run
under `-b` at all: it needs a window to deliver timer events. The body that timer runs is
`runtime.drain`, which is driven on the main thread exactly as the timer would drive it, so what
stays unexercised is Blender's own modal dispatch, not the work it dispatches.

`ADD-6` is now **decided** ([DEC-13](adr/dec-13-driven-bones.md)): the **deform** bones are the
contract — what the daemon describes, the applier indexes and the bake writer keys — with an
optional pass onto the FK controls for animators, explicitly outside the contract. `ADD-10` is
therefore effort rather than a ruling, and the effort is **Blender-gated**: `properties.bone_names`
and `properties.proportion_fit` have no coverage outside the headless UI session, so threading
`runtime.rig` through the UI cannot be verified in an environment without Blender — which includes
CI. `ADD-2`'s Physical Body overlay still needs a `StreamKind` carrying a simulated body.

## The blockers, in order of how much they hold up

One of the three remains, and it is external: datasets. The other two are kept below, struck
through rather than deleted, because what clearing each did *not* clear is the part the figures
in this document depend on.

1. **No datasets.** Nothing in extraction has been trained or measured; no mocap corpus means
   no trained policy, no learned retarget residual, no learned style module, no motion prior
   and no measured noise profile. Pending in S3. `mocap-data` does have an `S3Store`, and it has never spoken to a bucket: its transport and its SigV4 request signing are unimplemented seams (`DATA-6`), which needs a dependency go-ahead.
2. ~~**No usable GPU.**~~ **Cleared on 2026-12-28, as far as a device opening.** `flake.nix` adds a
   dev shell (`nix develop`) that puts the Vulkan loader and `libglvnd` on the library path, and
   inside it `NN-2`'s smoke check reports outcome 3/4 on the AMD Radeon RX 9070 (Vulkan, radv
   Mesa 26.3.2). `NN-2` had narrowed the cause to the *loader* rather than the driver, and that
   held: outside the shell `libvulkan.so.1` is still not on the library path. What did not hold is
   the hardware these documents named. `lspci` lists an RX 9070 and a Radeon 610M and no Intel
   device; Mesa installs an ICD manifest for every vendor, so a manifest says nothing about the
   card.

   **What is still not cleared.** One multiply-add has run. The M1 performance gate, cross-backend
   numeric agreement, the backbone bake-off, every VRAM figure and any decided Live budget verdict
   are unrun, and some of them wait on a corpus or a PyTorch baseline as well. CI runners have no
   GPU, so none of it is checked there.
3. ~~**No dynamics solver.**~~ **Cleared by `PHY-4`.** `RapierBackend` implements all eight
   `PhysicsBackend` methods over a reduced-coordinate multibody, so this workspace has
   articulated-body inertia and a constraint solve for the first time. It was the only one of the
   three that could be cleared from inside the workspace, and the only one that was never a
   missing external: it had been recorded as `rapier3d` returning HTTP 403 from crates.io, which
   is false — the crate resolves, and only crates.io's *web* API refuses unknown user agents. What
   it actually waited on was a rule nobody had written down, which
   [DEC-23](adr/dec-23-dependency-policy.md) found and [DEC-24](adr/dec-24-rapier-backend.md)
   settled.

   **The metrics have since been re-measured against it, and the first thing a solver found was a
   hole in the body: the foot had no collision shape where the rig's heel marker is (D13).** The
   foot box is centred on the ankle-to-toe bone, which tilts about 32° nose-down, so its sole was a
   ramp whose rear edge floated 5.9 cm up and nothing under or behind the ankle touched the
   ground — and the retargeter plants heels on exactly that marker. The symptom that surfaced
   first was a body dropped from rest with no reference toppling backwards, and it was filed as
   "the body cannot stand"; [DEC-41](adr/dec-41-physics-refines-motion.md) records that as a
   misreading. This simulation refines a reference and never balances from nothing, so what the
   defect cost was a planted heel the body could not realise, not a balance it does not have.
   `PHY-11` fixed it with a heel pad at the rig's own marker, and the acceptance is that the
   solver reports the planted heel as a load-bearing contact behind each ankle, which it does.
   `KinematicBackend` had reported a clean stand on the feet, which is **D9**: it lifts the body
   out of the plane and never rotates the free base, so it cannot topple. The evidence was already
   in the metrics — `support_polygon_margin` read −0.0708 m at rest and reads +0.0335 m now.

   **What is still not cleared.** `PHY-9`'s second half is open: no policy has been trained on the
   backend, so `Evaluation::fall_rate` has never returned `Measured` from a solver rather than from
   a replay where the state *is* the clip.
