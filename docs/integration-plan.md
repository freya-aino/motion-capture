# 11 Integration Plan

Status: draft · Owner: freya · Last revised: 2026-12-06

How the workspace gets from *implemented* to *integrated*, under the assumption recorded below
that none of the three blockers clears soon. It is the ordering document: [roadmap](roadmap.md)
says what the milestones are, [status](status.md) says where each component stands, this says
what to build next, in what order, and what each step has to prove.

Every work item here has an id (`RIG-1`, `PHY-2`, …). The same id appears in the owning crate's
SPEC under **Missing work**, which carries the detail and the acceptance criterion; this document
carries the ordering and the dependencies. One id, one owner, one acceptance criterion.

## Progress

Landed since the plan was written. The phase lists below are the plan of record and keep their
ordering; this table is the state. An item appears here only when its acceptance criterion is
asserted by a test and its owning SPEC has been updated.

| Item | Phase | What it established | Measured |
| --- | --- | --- | --- |
| `CORE-12` | P3 | `Reply::Rig` carries rest geometry: `RigJoint` gains one additive `rest: Option<RestBone>` of `{head, tail, parent}` in rig space, metres, `#[serde(default)]` so an older client ignores it and an older daemon's answer still decodes. `mocap-core` took **no** dependency on `mocap-rig` — it declares the shape and the daemon joins it, the same split `CORE-8` made for `JointGroup` | **Head *and* tail, not head plus length**, and the reason is a measurement: a bone's tail is not its child's head wherever the chain has a gap, so pelvis→thigh are **12 cm** apart while the thigh is **45 cm** long, and a length inferred from neighbouring heads is wrong precisely where the rig matters. A **parent index** travels because names cannot give the chains — `CORE-10` lets a character rename every bone and `RIG-5`'s profiles renumber what is left. Rejected, each with a reason: rest *rotation* (a retarget's input, not a fit's; `tail - head` already carries direction), parent-relative offsets (they would force the client to run FK, which means shipping rotations too), a separate height or scale number (it is one joint's `head[1]`, and a second definition of "how tall" is how two sides come to disagree), and a parallel geometry `Vec` beside `joints` (a second length that can disagree with the first). The proof is `a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else`: over a real socket, a character whose leg group is scaled **1.25** with **both leg bones renamed** is recovered as 1.25 from the two descriptions alone, walking thigh→shin by `parent` and checking the knee is one point to 1e-5 m. That is `ADD-2`'s blocked measurement, taken — the fit is no longer blocked on the protocol, only on doing it in Blender. Asserted at 55 joints and at 53 through the protocol, not simulated |
| `BURN-5` | P3 | All three M2 heads, in one file with 13 tests: `SegmentationHead` (RTMDet-Ins — a shared mask-feature map plus a per-instance **predicted dynamic kernel**, the dynamic convolutions done as a batched `matmul` because a 1×1 convolution *is* a contraction over channels), `SimccHead` (RTMW coordinate classification, its keypoint count and order taken from the declared `OutputContract`s rather than chosen) and `SmplxHead` (Multi-HMR — one query token per instance cross-attending the RoI patch). **No new dependency, no new primitive, no change to `BURN-6`'s op list**: every head reduced to blocks that already existed | Unrounded: segmentation **0.85288894 → 0.00088540395** with mask IoU **0.31363636 → 1** and box error 0.23519152 → 0.0006863368; SMPL-X **0.49239618 → 0.00993673** against targets averaging 0.4922436 in magnitude; keypoints 3.6397066 → **1.8244674**, with a decoded coordinate error of 0.32530713 → **0.007848422** against a 32-bin argmax floor of 0.016129032. **The keypoint loss is supposed to plateau**, and that is the sharpest claim in the set: the cross-entropy of a distribution against itself is its own entropy, so a Gaussian label at σ = 1.5 bins has a floor — the continuous form gives 1.8244036 and the measured plateau sits 6.4e-5 above it, which is the label being sampled onto bins and renormalised rather than integrated (two different quantities; the test computes the continuous figure and asserts within 1%). Reaching it says the predicted distribution **is** the target, not merely nearer it. **The `RL-10` vacuity trap was checked rather than assumed**: all three tests were re-run at learning rate **0** and all three failed, then with the descent assertion removed they each failed on their own quality figure instead (mask IoU 0.31363636 → 0.31363636, errors unchanged), so no head's claim rests on where its initialisation started. Heads are fed synthetic feature maps, not images, which is stated. `heads.rs` costs 5.2 s isolated. What it does **not** give: no head has seen data, none is wired to a backbone or `TrainBackend`, `mocap_data::Batch` has no field for a mask or a SMPL-X vector, the parameters never pass through a body model because there is none, and nothing ran on a GPU |
| `IO-6` | P4 | An armature imports: `Armature`/`ArmatureBone` in, `Rig::from_armature` out, a BVH hierarchy as the route, and `mocap bake --target` dispatching on extension so `.bvh` and the diff-against-canonical TOML both work. End to end on a Mixamo-renamed canonical hierarchy: **55 bones arrive, all 55 driven**, nothing required or optional missing, conformant, and the baked `.glb`'s nodes are `mixamorig:Hips` … with **no canonical bone name in the file** | **The route's cost was measured rather than asserted**, which is the part worth keeping: exporting the canonical rest pose and importing the hierarchy back returns all 55 bone **heads** to 0.1 mm and 50 of 55 bone frames and lengths — because a BVH joint states where the *next joint* is, never where a bone ends or how it is rolled. The five it cannot are pinned with their deviations: `head` at **2.063 rad** (its children are the jaw and the eyes, not the top of the skull), `clavicle_l/r` at 0.108 rad and `hand_l/r` at 0.126 rad (the tail sits past the joint the chain continues from). Everything else within 2e-3 rad, above `Quat::angle_to`'s ~9e-4 floor. That is a bound on the route and the thing a glTF skin would not lose — filed as `IO-7`. It is a **constructor and not a public `by_name`** so an imported rig cannot arrive with a broken name index: the index is built by the same `reindex` `RIG-9` added, a duplicate spelling is **refused** rather than resolved to its lowest index, and child lists, local transforms and mirror pairs are derived because they are functions of the structure and a consumer deriving them by hand is how `RIG-9`'s bug arrived. On the `RET-10` hazard specifically: **no name→index resolution for channels was added at all** — `bone_scales` iterates `rig.channels`, which is empty on an imported rig — so the wrong-bone write is closed by construction rather than by a new lookup that had to be got right. `like` is a hint for per-bone parameters, not an identity claim: an imported rig carries **no baseline names**, so it makes no claim `automap`'s baseline pass could read as one, and it declares no deformation channels. Eight malformed armatures are refused by name, the `like`-not-in-the-canonical-rig case using `knee_l` — because the knee is the head of the shin and there is no knee bone |
| `ADD-2` (channels + overlays) | P3 | Two of this row's three parts, and a fourth part of it found. The **deformation-channel declaration**: a child panel under Character setup whose rows are *the channels that have arrived*, because the canonical channel list is rig data and `Reply::Rig` does not carry it — so the operator **refuses** when none has arrived rather than offering a list it would have to invent. A declared channel drives *and* keys bone scale, mirroring `mocap_rig::deformation::bone_scales`: `axial` is `1+v` along the bone and `1/√(1+v)` across it, volume-preserving with `sx·sy·sz == 1` exactly; `limb` is `1+v` along only. The rig file's `min`/`max` clamp is deliberately **not** mirrored, because that is rig data the addon does not have, and the only bound applied is that `v ≤ -1` leaves the bone at rest. The **overlays** draw: the fused skeleton from `Event::Frame` and the confidence ramp from the pose stream | **`Event::Frame` was being dropped on the floor** — nothing in `runtime._on_event` handled it — which is the kind of defect only a consumer finds. Switching the overlay on subscribes to `Poses` **and** `Frames` together, because `Session::subscribe` *replaces* the connection's subscriber, so asking for `Frames` alone would have silently stopped the poses; nothing is unsubscribed on the way back for the same reason. Image-space observations are **counted, not projected**: there are no intrinsics and this addon estimates nothing about cameras. Bones resolve through the same `properties.bone_names` the applier and bake writer use, so the overlay cannot disagree with what it is drawing over, and an empty confidence stays empty rather than drawing the daemon's "all 1" as a measurement. Points, not segments, because nothing the addon receives carries parent indices. Coverage beat "untestable" by measurement: `draw_handler_add/_remove` work with no window, and `gpu.shader.from_builtin` + `batch_for_shader` work **after `gpu.init()`** — which the *test* calls, never the addon — so handler install and removal, per-toggle independence, shader compilation and batch construction are all asserted inside `blender -b`, leaving `GPUBatch.draw` itself, one call needing a region and a view matrix, as the whole remainder. The channel redirect is measured rather than assumed: the test asserts the `mocap_stretch_torso` custom property is **deleted and not rewritten**, that an undeclared channel still lands on its shape key, and that a frame with no channels returns the bone to rest. One gap documented rather than hidden: handlers sync from the toggle's `update` callback only, so a toggle saved *on* in a `.blend` installs nothing until touched — the fix is a `load_post` handler, not taken because asserting it needs a file load that would destroy the session's scene. **pyright went 110 → 99** on the way, the `Runtime.client` `Protocol` removing all 31 `FakeClient` errors |
| `ADD-1` | P2 | A real `mocap serve`, a real `.take` and real Blender in **one** run: `bpy.ops.mocap.launch_daemon` starts the daemon from inside `blender -b` through the addon's own launch path, the real daemon solves and reduces a real `mocap rollout` take, and real f-curves end up carrying exactly the key set `mocap_retarget::clip::reduce` produced. This discharges `ADD-3`'s dependency: "the keys an animator gets are `reduce`'s own output" was an inference across two tests that shared only the message shape, and is now one measurement | **232 keys of 672 dense — 34.5%** — plus 672 dense confidence keys. The session **states no values of its own**, which is the whole difficulty of the row, and draws on three independent sources instead: the **take file** (frame numbering and timestamps decoded in Python off `mocap-io`'s container, digest verified and leftover bytes refused — all a file-side decode can give, since the poses are the solver's and are not in the file), the **daemon's own bytes** (the key set decoded by the test's *own* `Curve` vocabulary rather than the addon's, so the addon's decoder does not mark its own homework, plus the assertion that `BakeKeys` was read *before* the first pose), and the **conversion rule** for values, applied to the pose that actually arrived on each kept frame — which is what makes "a reduction drops keys, it does not resample" a measurement. Mutation-checked: baking dense, and a sign flip in the Y-up/Z-up conversion, each fail. The take is **12 frames by measurement, not taste** — the daemon solves the whole take before sending a frame at ~0.9 s/frame, and the ratio is 34.5% at twelve against 34.1% at seventy-one, so the whole test costs 13.8 s and the full-clip bake stays in `test_daemon_launch.py` where no Blender is paid for. `DMN-18`'s rule now has one Python implementation, `tests/waiting.py::until`: the budget is consulted **only** when a poll saw nothing, so it can never measure the work, not even one poll's duration, and it is checked against an injected clock rather than by waiting — a test of a timing rule that waits for real seconds is the thing the rule exists to prevent. Three remainders stated rather than smoothed: the "a curve with no key-set entry is dense" rule stays fixture-only (a real daemon sends an entry per curve, so no real run can produce the case), a rollout take carries no ARKit weights and no deformation channels so the face and channel layers stay the fixture session's, and every session has still run on 5.2.3 LTS rather than the pinned 5.2.2 |
| `ADD-3` (reduced keys) | P2 | Reduced keys on the bake, end to end: the daemon's bake job resolves the delivered frames into a `Clip`, computes the key set with `mocap_retarget::clip::reduce`, sends it once as `Event::BakeKeys` **before** the first pose, and advertises `bake_reduce`; the addon asks for a reduction when the handshake offers it and keys only that set. No second reduction was written — the daemon translates `reduce`'s answer out of the clip's `0..n` into the take's `frame_index` and nothing more | **1338 of 3920 keys — 34.1%** — for 70 frames of a real `mocap rollout` take baked through a real `mocap serve`, which is what makes `docs/modes.md`'s "keys reduced to editable density" met rather than claimed. The fixtures were chosen by a measurement that invalidated the obvious one: the pre-existing job fixture's random per-frame poses drop **nothing** at 1 mrad, so they cannot tell a working reduction from a dropped field, and a held-pose take was added for that reason, with `a_lossless_reduction_keys_every_delivered_frame` pinning the other end. Three cases kept distinct in the writer because the protocol distinguishes them — no key set at all, a curve with no entry, and an entry — and the middle one is `Event::BakeKeys`' own rule, verified by mutation: making a missing entry mean "no keys" fails the Blender run. **Confidence stays dense by decision**: `Clip::curves` has no confidence curve, so no key set covers it, and inventing one would be exactly the second reduction this item refuses — it costs `joints + 1` dense curves, a third of the reduced bake's keys on the session fixture. Reported rather than smoothed: the criterion's "the session asserts the baked keys are `reduce`'s own output" is met by **two tests that share only the message shape** — Blender honours a key set the test wrote, because its mock has no retargeter, and the end-to-end test proves `reduce`'s own key set over a real socket with no Blender in it. Closing that needs a real daemon inside the Blender session, which is `ADD-1`'s missing piece, so the row now depends on it. Also found: `ciborium` writes floats at the narrowest lossless width and **1e-3 is not representable as an `f32`**, so a golden vector carrying the house tolerance could not be compared after decoding; the reduced vector uses powers of two and the default is asserted against the Rust default instead |
| `ADD-9` | P4 | Bone matching follows the rig the daemon described instead of a hardcoded name list: `rigmap.map_bones(names, rig=…)` builds a map against a `JointList` — the described rig's joints when one is in hand, `CANONICAL_NAMES` when none is, which is Character setup's own case, since it runs with no connection. A 53-joint session's map has **53 entries at that rig's indices**, and the armature's toe bones are reported *unused* rather than mapped onto the joints that moved up | The count is read from `len(RigDescription.names)` and **never** from `skeleton_id`, which is the trap `ADD-8` already paid for — the echo identifies the question, not the rig. Two smaller calls, both argued: the no-rewrite stem guard is the **matched** rig's spellings, so a rig that calls a joint `arm_l` keeps it instead of having the `arm → upperarm` synonym fire, while against the canonical list `arm_l` still reaches `upper_arm_l`; and a description carrying **zero** joints is read as no description, because a rig with no joints is not a rig and a `0/0 joints mapped` map would quietly drive nothing. Asserted on the toe-less 53-joint description obtained through the real `mocap serve`, alongside the mis-map it removes — the fallback puts `toe_l` at index 50 where the described rig has `thigh_r`. **The UI consequence is deliberately not closed and is filed as `ADD-10`**: the wiring was written, run and reverted, because `tests/test_headless_ui.py` describes an artificial 4-joint rig and the one long Blender session connects to it before character setup, so the wiring correctly produced `2/4 joints mapped` and failed that session's 55-row assertion. Rewriting it would re-express `ADD-2`'s non-baseline-rig coverage and the applier's index-zip proof, and would decide what the bake writer indexes by — which is `ADD-6`'s decision, not an implementation detail |
| `DMN-16` | P3 | An undecodable message is **answered and skipped**, not dropped: `serve_connection` reads the frame and decodes it as a separate step, so a decode error in the request loop is refused and the loop continues, while an undecodable *first* message is refused and then closed because nothing has been negotiated. `RefusalKind::Undecodable` is new in `mocap-core` — `Other` was unavailable by that enum's own test, which asserts every server refusal site names a cause other than `Other` | **The refusal carries no request id, and none was invented**: the id is a field *inside* the bytes that failed to decode, and `ServerMessage::Refused` has no id field, so a client correlating by id sees a message that does not pretend to be a `Response`. `Response { id: 0, result: Err(..) }` was rejected as strictly worse — 0 is a legal request id, so the client would pin the failure on an unrelated request. `reason` carries the decoder's own error plus the byte count. The test flips the one byte a case error flips (`"Poses"` → `"poses"`; CBOR writes a unit variant as its bare name, so the frame stays well formed), asserts the kind, asserts `reason` contains *this build's* decode error rather than any wording, then sends `Status` on the same socket. Adding a cause is non-breaking by design: an older client decodes it as `Other`, reason intact. Two consequences outside the daemon, both closed here: the addon's `REFUSAL_KINDS` learnt it (its cross-check against `RefusalKind::NAMES` failed until it did), and `test_a_command_the_real_daemon_cannot_decode_closes_the_connection` **asserted the opposite behaviour** — rewritten to assert the refusal, the absent id, and the socket surviving. Still open as its own decision: neither `Client::request` nor the addon's `call` can correlate an id-less refusal, so both wait out their timeout while the refusal surfaces as an event |
| `DMN-18` | P3 | The worker-thread tests no longer have a wall clock to lose: `jobs.rs` has **zero `pop_timeout` sites left**. The seam was already there and was checked rather than assumed — `jobs::run` always took `send` and `cancel` as parameters; only four lines of outcome mapping lived inside the spawned closure, now `jobs::report`, which `Job::start` calls on its thread and the tests call on their own. One test keeps the thread and waits with `Job::join`, no deadline | **Reproduced before it was fixed**, with 20 CPU spinners and the binary pinned to one core: at `ce9fd44`, **4 of 6 job tests failed in 123.45 s**, all as `went silent without reporting an outcome`; under `nice -n 19` at load 53–61, **5 of 6 failed in 400.30 s** with four job threads *still running* after their tests had panicked — starved, not silent. After the fix, **7 of 7 pass** on the same harness. Over the socket there is no such seam, so the rule there is that a budget bounds *silence*, never the work: `wait_for` now names which silence it found, the back-pressure helper fails only when the session's counters stop moving, the Live wait asks whether the missing poses were *dropped* before blaming the pipeline, and the `Shutdown` test joins with `Daemon::wait`. `take_replay_is_recorded_identically` resisted both: a deadline cannot tell a session thread on a sliver of a core from a stall, so the **work** came out of the fixture instead — it asserts the recording path, upstream of the mapper, so it runs with a mapper emitting no poses, 0.25 s unstarved. That coverage trade is flagged, not hidden: the default stages stay covered by the tests that assert poses. Found on the way, in the product rather than the tests: `Session::stop_recording` truncates on a 5 s wall clock and reports the short recording as `Recorded` success |
| `CLI-8` | P3 | `mocap rollout --clip` reaches **all nine** clips, with `--depth` and `--flexion` for the two that take a parameter, and the exhaustiveness assertion is a real call rather than a text scrape | **It changed two defaults, and both were bugs with a value.** `--clip crouch` defaulted to 0.15 m, which `crouch` clamped to **0.1323 m on every run** — the silent clamp this item exists to remove; `--clip run` defaulted to 2.0 m/s against `MAX_RUN_SPEED` 0.625, **3.2× the stride the leg can reach**, so the "run" clip was not a run. The rule it derived is the content: `mocap_rl::clips` has bounds it *clamps* and bounds it only *records*, and the CLI now treats them differently — clamped (`MAX_CROUCH_DROP`, `MIN_SIT_FLEXION`) is **refused** naming the constant, recorded-only (`MAX_SIT_FLEXION`) is reported on the run's line as unfaithful, and a parameter the clip does not take is refused as a wrong request. The test it shipped `include_str!`'d `mocap-rl/src/clips.rs` and parsed `pub fn` lines, because `clips::all()` was private to that crate's test module; `all()` is now public *for* this, documented as such, and `every_clip_mocap_rl_generates_is_namable` compares two `BTreeSet`s — 9 clips namable |
| `CLI-9` | P3 | `mocap export --precision int8` takes a `[calibration]` table on the run spec (`split` defaulting to `"val"`, `size` with **no** default) and feeds the first `size` examples in split order to `BurnTrainer::calibrate` | **No fallback, and the argument is the item**: an int8 artefact's 59 activation scales *are* a measurement of one forward pass, and which examples that pass saw is not recoverable from the artefact — the manifest carries the scales, not their provenance. A batch the command picked for itself would make two exports of the same checkpoint differ while both read `precision = int8`, with nothing in either file to say which was which. So the spec names it or the export exits printing the three lines to add. Calibrated int8 payload **161,136 bytes with 59 scales** against 555,641 for folded f32. One limitation recorded rather than papered over: the refusal fires *after* `prepare()`, so a user with no dataset sees the dataset error first — moving it needs the spec parsed twice or `prepare` split, and `export` needs a dataset either way |
| `BURN-9` | P3 | `FoldedWeights::dtype()` is **fallible**, returning `Result<WeightDtype, FoldError>` with `FoldError::Mismatch` when the tensors disagree, rather than answering from the first tensor only | Took the fallible branch rather than the rename because **both consumers use it as a verification**, so renaming it to `first_dtype()` would have deleted the only check either one had. It deliberately does **not** reject a mixed manifest in `from_bytes`: the artefact is well formed, and the error belongs where the question is asked, so a mixed artefact can still be loaded to diagnose it. The test hand-writes a mixed manifest with a payload in which **nothing but the dtypes** is wrong |
| `RL-13` | P4 | A clip that says nothing about contacts can no longer be read as airborne: `Clip::contacts_at` returns `ClipContacts::{Stated([bool; CONTACTS]), Unstated}`, and all-clear stays a *statement* — a body in the air — distinct from a silence | The hazard `RL-9` put weight on, closed. `stated()` returns an `Option`, so each of the three consumers has to say what it does with a silence and each difference is argued. A `ClipContacts` briefly carried a panicking `Index`, which existed only so `mocap-cli`'s skate gate kept compiling; the impl is **gone** and `gate.rs` unwraps `stated()` with its reason at the call site, because a type whose purpose is to delete a silent wrong answer should not hand a panic to a consumer that never asked for one. Nothing in `clips` changed behaviour: every one of the nine generators states every frame, asserted |
| `RL-11` / `PHY-9` | P4 | Fall reachability declared on `mocap_physics::PhysicsBackend` where the rest of what a backend says about itself lives, and `mocap-rl`'s local `FallCapable` **deleted** rather than kept in parallel | **The trait's default is `Unreachable`, deliberately**: a backend that has not declared has not said falls are measurable, and a `Reachable` default would have turned silence into a rate of zero, which is the entire hazard `RL-8` exists for. `FallReachability` and `KINEMATIC_CANNOT_FALL` are `mocap-physics`' own, re-exported from `metrics` so a report need not reach for the other crate, and the evaluation entry points are bounded on `PhysicsBackend` alone — so a backend written anywhere can be handed to this harness and *cannot* reach it unanswered. What is left of the pair is the one implementation that cannot be written yet: a backend on which a fall is actually reachable, which lands with `PHY-4` |
| `DMN-17` | P3 | A solve that cannot reach its tasks is **refused** rather than applied: `MAX_SOLVE_STRICT_ERROR` = `CONTACT_ENTER_HEIGHT` (0.03 m), argued from the measurement rather than picked round — step 1's strict tasks *are* contact tasks, so an effector left further from its task than the band that decides whether it is in contact has not been placed. On refusal the pose is restored from the clone the step already held as its prior and `PostReport::solve_refused` says so; the contact locks are deliberately **not** released, because it refuses a solve, it does not diagnose a stuck gate | The bound is bracketed by 4.3e4 above the converged 7.0e-7 m and 198× below the diverged 5.93 m, with **nothing in between to tune**: on the diverging fixture the error grows smoothly to 8.4e-3 m by frame 36 then jumps to **1.04 m at frame 37** (123× in one frame) and 5.933 m by frame 42. Release: **36 of 110 frames refused**, and the reported skate stops worsening — 5.41 → 6.87 m becomes 1.101e-1 → 8.706e-2 m. Converging hopping fixture: **0** refusals, worst `strict_max` 4.32e-7 m, skate 3.569e-2 → 4.000e-3 m. Shipped profile asserted unreachable by the guard; causality gate still green at tolerance exactly zero. `DMN-15`'s blocker is gone and what is left of it is the 60 Hz p95 |
| `BURN-1` (activations) | P3 | The other half of int8: `mocap-nn`'s `quant::act` as the in-forward-pass site hook (closure-scoped, per-thread, one `Option` check outside a context, so training and f32 inference are untouched), `Calibration`/`ActivationRanges`/`run_quantised` in `mocap-burn`, manifest **version 2** with version 1 refused rather than read as "f32 activations on purpose". A site is where a tensor leaves a block — **59** in the detector — deliberately not the pre-activation conv output, which is the int32 accumulator a real int8 kernel never stores | int8 weights **and** activations deviate **8.122e-3** from the folded f32 model against the weight-only **8.849e-3** — and that is **not an improvement**: the two roundings partly cancel at the worst-deviating output, and the activations' own contribution is **1.332e-3**. The statistic was chosen by measurement, not analogy: peak and the 99th percentile both read 8.122176e-3, the 90th 2.589e-2, the median 1.444e-1, so the percentile bought nothing measurable and costs a parameter nobody can tune without data — while still being a live comparison (it lowers 49 of 59 scales, the deepest to 0.651 of peak). Between blocks the tensor is genuinely int8, but `flex` has **no int8 convolution**, so this is int8 storage with f32 arithmetic — registered as `BURN-7`, no number invented |
| `RL-9` | P4 | Contact slots for what a sit and a crawl actually plant: `CONTACTS` 4 → 9, the four foot slots keeping their indices, the new ones `pelvis`, `hand_l/r` and **`shin_l/r`** — the canonical rig has no knee bone, the knee being the shin's head. `Support::{Flight, Feet, Grounded}` with `Flight` now requiring all nine clear. Checkpoints gain a **second hash** over `OBS_SCHEMA`, every block's name and width in order, and `CONTACT_BONES` by name and order, because a reordered contact block is the same width and a different observation | **The row's own premise was wrong and was corrected, not deleted**: nothing in the reward reads a contact flag — the "foot term" is `effector`, a world error — so a perfect track of a sit scores exactly 0. What read a grounded pose wrongly was the **termination**: the `sit` reference root sits at **0.0771** of rest height against `min_root_height` 0.5 and a crawl's root tilt is **1.5708 rad** against `max_tilt` 1.2, so `fallen` answered yes on a perfect track and every step of a sit ended as `Fall`. On `Support::Grounded` the two root criteria are not consulted — not loosened, as they cannot tell a reference from a collapse — and the episode ends on tracking error instead, which still fires. `sit` landed, flexion bound **1.4985 rad** bisected and *clamped* (the **shin box** saturates, 8.87 cm of penetration at 80°); `crawl` narrowed to `RL-12` with a measured reason (0.1080 m inside the floor; four-target whole-body IK). Observation 1285 → 1290 wide; learned figures re-measured, walk seed 1 now 0.3029 → 0.2280 rad |
| `PHY-5` | P4 | The second-body question **answered** rather than deferred: scaling the male de Leva table is the shipped answer, with the error it costs recorded and the condition that reopens it named (`PHY-4`'s Rapier backend, since the per-segment half is only invisible while nothing reads one link's inertia). No second body ships | Whole body, at de Leva's female reference adult: COM **6.494 mm** at rest, **9.280 mm** worst of 200 poses, inertia **6.53%** — against a 2.4 cm disagreement the crate already carries between its own two COM markers. Per segment it is **not** small: 17.4% of a forearm's mass, **94.5%** on a forearm principal moment, 1.04 kg at the spine, 23 mm of thigh COM. And it is **scale-invariant** — 0.003743 of subject height at 1.55 m/48 kg, 1.735 m/61.9 kg and 1.90 m/85 kg alike, inertia 6.5269% at all three — so it does not degrade for a taller, shorter, heavier or lighter woman; what it stops being true for is differing *proportions*, which is `Proportions` and not a de Leva column. The female column is quoted from recollection, **not verified against the paper** — registered as `PHY-10` |
| `RET-2` | P1 | The absolute **ground** bound in stage 6, as a **test-level conformance assertion rather than a runtime one**, justified from the stage's own shape: stage 6 *pins the root*, which is what stops a self-penetration win being paid for by sinking the feet, so it has neither the means nor the licence to lift a pose that arrives sunk and a runtime assert would fire on input it may not fix. A non-conformant target gets the non-increasing rule plus `ground_before`/`ground_after` instead. No self bound at any figure; the source-budget machinery untouched and still the rule | **1.17e-7 m** worst over 48 legal grounded poses on four conformant fixtures against the ≤ 1 mm criterion, **exactly 0** on the fixture that actually runs the relaxation, and a negative control that makes the bound mean something: the same poses sunk by the pre-`PHY-1` 0.053 m come back at 0.053000093 m, over by ~53×, **not rescued**. The first attempt read 0.575 m by grounding *before* the stage's clamp — clamping onto the target's limits re-poses the body under a root grounded for the old pose — so the test clamps, grounds, then runs the stage and asserts `clamped == 0` |
| `ADD-8` | P3 | The addon asks the daemon for the rig instead of mirroring it: `Commands.describe_rig`, `Reply::Rig` decoded into `protocol.RigDescription`, `runtime.rig` adopted off the drained `Response` the way `SessionCreated` is, and `clip.py`'s 55 copied `(name, group)` pairs **deleted** with their `canonical_rig.toml` cross-check | Proved against the **real** `mocap serve`, not the mock (`ADD-7`'s lesson): 55 joints in topology order matching `canonical_rig.toml` name for name, an unknown skeleton refused *without* dropping the connection, and the **53-joint toe-less** case reached through the protocol via `SessionOptions::target` rather than simulated. Omitting `session` and sending an explicit null were run against the real decoder and answer identically. Reported as a daemon defect and it is not one, corrected in the spec: `skeleton_id: "canonical55"` on a session driving a 53-joint character is **answered with 53 joints** with the id echoed back, which is `describe_rig`'s documented design (`session` resolves whose skeleton, the id only which spelling; "the length is not a constant"), asserted since `DMN-13`. The real consequence is the client's: the echo identifies the **question, not the rig**, so nothing may key identity or a joint count off it. The joint *names* stayed, in `rigmap`, because bone matching runs with no connection — narrowed to `ADD-9`. 260 → 296 addon tests |
| `DMN-15` (measurement) | P3 | The release re-measurement of the IK re-apply, with a fixture split that separates cost from divergence: standing, hopping (feet lift so the locks release) and planted-while-drifting. The measurement ships `#[ignore]`d and **prints the build it ran in**, so the figure cannot be read again without knowing which build produced it | **Both numbers the exclusion rested on were wrong.** Cost **4.52 ms p50 / 18.0 ms p95** in release, not 415 ms debug (~90×) — fits 30 Hz at p95, 60 Hz only at p50. And it is not buying nothing: skate **35.7 mm → 4.0 mm** on a moving subject, converged at `strict_max` 7.0e-7 m and 0.9 iterations a frame; the ~1e-5 m residual was a static four-frame fixture. `lock_contacts` changed neither figure. Found on the way: with contacts that never lift the solve **diverges** (`strict_max` 5.93 m, skate 5.41 → 6.87 m) with no divergence guard — now `DMN-17` |
| `DMN-15` (back-pressure) | P3 | The other half of the exclusion re-measured: the engine-clip session run twice in one process, shipped stages against a step-on factory built in the test, at the source's real rate and flooded | **Also a debug artefact.** At `realtime = true`: 30 frames in, **30 out, 0 dropped, 59 engine samples** with the step on — identical to without it, 9 ms of wall clock apart over a second of motion. Not the **zero** samples that excluded it. Flooded, 9 frames out either way, with the sample count ranging 15–59 on **both** sides over four repeats — a drop-oldest race, not a measurement, and recorded as such. So nothing measured supports the exclusion; what remains is a judgement, and it waits on `DMN-17` rather than shipping a guardless solve by default |
| `CORE-3` | P1 | One contact hysteresis band in `mocap-core`, with a compile-time assertion that it cannot be inverted | enter 3 cm / release 6 cm; D5 *decided*, not yet fixed — `RIG-3` wires the only consumer |
| `VIS-3` | P1 | `kind = position\|rotation` on the noise profile, unit validated against the kind, `bias` as a rotation vector in radians | `format_version` stays 1: an older reader fails closed on `units = "radians"` |
| `PHY-3` | P1 | `metrics::self_penetration` promoted beside the body it measures | agrees with `mocap-retarget`'s copy to 1.5e-8 over its own fixture (1265 pairs, 0.13576 m); in-limit sweep 0.134 m on the shipped body |
| **`bone_scales` wrong-bone write** | — | Found by `RIG-9`+`RET-10` making the name index live, which turned a silent corruption into a panic. `deformation::bone_scales` resolved **canonical** bone names against the **target** rig; it now resolves by the bone's *baseline identity* first, spelling second | **The damage was quantified, not just removed**: on `CLI-3`'s own slice, `stretch_torso`'s third scale had been landing on `mixamorig:Neck` and the right leg's on `RightLeg`/`RightFoot` (one bone down, because `toe_l` was dropped above them). Group addressing was rejected with a reason — a group cannot *address* a channel. A second defect fell out: `mocap-cli`'s `unstyled` fixture was still post-free after `DMN-11`, so its bitwise comparison differed by the whole post pass. **Workspace 1751 passing, 0 failing** |
| `RL-10` (rl half) | P3 | A Live student distilled from a Transfer teacher and measured on a **held-out** rollout | **Beat the trained-alongside gap 18× in the mean** (0.0101 vs 0.1834) and 2.4× at worst (0.3618 vs 0.8678), so `modes.md`'s "Live is distilled from Transfer" rule is *supported* at this budget — no tuning needed. It re-measured the alongside figure on the **same rows** rather than quoting `RL-4`'s, because a gap over one rollout is not a gap over another. And it kept the mean and worst apart: the mean says a 1-frame student can follow an 11-frame teacher almost everywhere; the worst stays **six times** `mocap-nn`'s same-architecture residual, which is what the missing lookahead costs where it matters. Three quantities, three stated scopes, not a series |
| `ADD-7` + `RET-10` | P3 | The addon run against the **real** `mocap serve` for the first time, and the stale-index workarounds deleted (63 `joint_index` call sites back to plain `Rig::index`) | **Five differences the mock had hidden**, all now asserted: the real handshake advertises `describe_rig` and the addon has **no constructor for it** (`ADD-8`); an undecodable command **closes the connection** rather than refusing it (`DMN-16`); a failing `Bake` answers `JobStarted` and fails *later*, while `CreateSession` on a missing Take **succeeds**; the daemon serves many connections where the mock served one; and the stale-socket stop makes the *next* launch report ready before it has bound. It also found a test passing blind — a refusal assertion that matched a *later* error's message — and that a quoted 7e-9 m figure was the first pose's, not the worst (9.9e-8 m). 250 → 260 addon tests |
| `TRAIN-5` + `VIS-1` (remainder) | P3 | The pose gap reads through the loader; exhaustive leave-one-out outlier rejection with three gates (cheirality, the solution's **own** uncertainty, and a leave-one-out residual) | **Corrected its own item's headline**: the 924 m figure was *pixels* in single-camera mode, so the fictional-limb-in-the-world-frame failure never existed as stated — the real blowup sits behind the association gate and needs the gate forced open to reach. Rejection costs **exactly zero** in the usable range (bit-identical at 0.5–20 px jitter), and it rejected its own first design on measurement: an absolute 20 px residual gate turned 94.6 mm into 122.8 mm. A view's residual *in the joint solution* is useless — a bad view drags the solution toward itself — measured as overlapping distributions. Two views can **refuse, never repair**. train 121 → 125, vision 174 → 180 |
| `RIG-9` + `CORE-11` | P3 | `Rig::reindex` so a structurally edited rig repairs its own name index (with `with_profile` refactored to use it — one rebuild in the crate, not two); `DescribeRig` gains `session: Option<SessionId>` | The safety property it kept is the point: `skeleton_id` still travels and is still echoed, so a client asking an **older** daemon about its character names a skeleton that daemon does not hold and is **refused** — rather than handed the canonical rig under its character's name. The session's rig is **rebuilt from the kept description** rather than stored, so no second copy can fall out of step with the driving stage. It also corrected my `RIG-9` row: `mocap-io`'s head-group fallback is about *renames*, not index staleness, and cannot be removed. rig 118 → 121, core 230 → 232, daemon 188 → 190 |
| `DMN-11` | P3 | Post-processing in the Live path: per-call style on `PostOptions` (so one `Post` can run hot and cold on alternating frames — a construction-time temperature could not), temporal cleanup and the deformation channels in every session | **Negative finding, which was the item's real output**: step 1 (IK re-apply with contact locks) costs **415 ms/frame** against 1.2 ms for the rest of the mapper, and leaving it in collapsed Live back-pressure to **zero** engine samples. It also buys almost nothing — `mocap-rig`'s causal contact lock already removes the skate (1.3e-5 m reaches the pass) — so the row's own criterion, naming skate as "the measurable one", was wrong. Excluded on **cost**, with both halves asserted so the exclusion cannot hide a broken step. Found by a flake that turned out to be real. 177 → 188 / 147 → 152 |
| `RL-10` (nn half) | P3 | A supervised regression step for an `ActorCritic`: MSE on the teacher's deterministic action, the critic only on request, the log standard deviation never | **Caught its own vacuity**: `ACTOR_GAIN = 0.01` leaves an untrained student within 0.0066 of a fresh teacher, so "convergence" would have proved nothing — it pre-fits the teacher so its actions span the box. Treated the three readings of "match the teacher" differently and said why: the log std is a *parameter*, not a function of the observation, and it means the teacher's exploration scale. Same-architecture residual 0.0136 mean / 0.0612 worst, explicitly **not** the same measurement as `RL-4`'s gap. 69 → 79 tests |
| `DATA-7` + `VIS-4` | P3 | `BatchKeypoints` collated with a two-tier refusal (loader construction first, collation as backstop), and a declared monocular-lift contract with **no lift implemented** | The collation rule is the interesting call: a landmark-free example beside landmarked ones contributes **`Absent` points** — not a drop, not an invention, because all-zero already *is* "no annotation here", and COCO-instances + WFLW in one `Combined` is the ordinary case. The lift contract makes covariance **mandatory** and pins depth uncertainty **relative to the depth** (≥10 %) — its first draft compared depth sigma to *pixel* sigma, which is dimensionally meaningless, and its own synthetic test caught it. A 3D-only consumer must reject a lift too: it is one view's guess wearing three components. data 179 → 187, vision 165 → 174. **Workspace 1705 passing** |
| `CORE-10` + `DMN-12` + `DMN-13` + `DMN-14` | P3 | A session names its own target character (resolved session → daemon → identity, refusal carrying the conformance report); `DescribeRig` answered **and** advertised together; `Style::view` read, geometry beating a name | Keyed `proportions.group` to the protocol's own `JointGroup` rather than a second vocabulary, so a misspelled group decodes to `Other` and is refused **by name** rather than silently ignored. Causality now **twelve** configurations (4 factories × 3 styles × 2 lookaheads), count asserted so a dropped factory fails instead of narrowing the gate. Every source break verified **by running** — including removing its own fixes to capture the errors. core 225 → 230, daemon 157 → 177, retarget 134 → 144 |
| `CLI-5` + `CLI-6` | P3 | `mocap serve` — the first thing in this repository that starts a daemon a separate process can connect to — and the Live gate assembled from all three crates that own its metrics | **Demonstrated, not reasoned**: daemon in one process, `mocap record` in a second recording 24 frames, a protocol client in a third sending `Shutdown`, asserting exit 0 **and the socket removed**. The gate's `Pass` is unreachable while any input is absent — 7 drop-one-input cases each assert `Undecided`, and one test proves foot skate is the *physics* definition read twice rather than two definitions. Found `CLI-7`, `ADD-7`. 68 → 92 tests |
| `IO-5` + `STY-6` + `CLI-4` | P3 | Bind bone resolved against the written rig; `StyleParams::camera` **deleted** as unreachable; and a real bug in `record` fixed | **`CLI-4` was not a flaky test**: `wait_until_done` returns on `SessionState::Finished`, which means the *reader* finished — frames already read are still in flight. A deterministic test (a stage sleeping 1 s/frame behind a deep queue) records **5 of 8** without the fix. The daemon's 5 s queue wait was all that had ever covered it. `IO-5`'s root cause is upstream too: `Rig::by_name` is **private**, so `mocap-cli`'s target loader cannot rebuild it and `idx("head")` returns the canonical index whatever sits there. Load demonstrated at load average ~29, 222 test runs green |
| `DMN-8` + `DMN-9` + `DMN-10` | P3 | A daemon can be given a target character (`retarget_onto`); VRAM made a cap in **both** directions; every part of the ladder's hysteresis named, with the two debatable constants as fields pinned against the policy they reject | **Answered the `post` question and found a bigger gap.** `post`'s temperature is fixed at construction (`style = 1.0`) while a session's `s` arrives per frame, so wiring it into the stage would write deformation channels at `s = 1` under a client asking for `s = 0` — now pinned bitwise. So `CLI-3` was right to avoid `RetargetStage` and wrong about why; the real gap is that **the daemon's Live path has no post-processing pass at all** — no contact locking, jitter/pop limiting, limit clamp or physical channels, and no physics alignment for one to follow (`DMN-11`). Causality now **nine** configurations. 142 → 157 tests |
| `CORE-6` + `CORE-7` + `CORE-8` | P3 | Camera geometry beside the name, a bake key set (`Command::Bake { reduce }` + `Event::BakeKeys`), and `Command::DescribeRig` → `Reply::Rig`; `Curve`/`ReduceOptions` moved into `mocap-core` | **Extended the versioning rule rather than applying it**: an added struct *variant* is not field-ignorable, so it recorded the two mechanisms that keep it minor — the length-prefixed socket skips an unknown message without desyncing (asserted on a three-message stream), and an added *command* is gated on a published `protocol::capability` because an older daemon cannot decode one at all. Also measured that `Quat::angle_to` reads a true **1e-4 rad as exactly 0.0** (quantum ~9.77e-4 at 1 mrad), so the specs' 7e-4 figure is one quantisation step, not the floor. core 210 → 225 |
| `TRAIN-2` + `TRAIN-4` | P3 | OKS-AP, PCKh and NME with every normaliser stated and hand-computed, the Live gap extended over them, and the MLflow hedge closed | `PERFECT_AGREEMENT` is four `1.0`s and a **`0.0`** — NME is an error term, not a similarity, which also sets the sign convention so positive always means the student is behind. Each deviation from a published metric is **named**: COCO's `s²` is a segmentation area (box substituted), slots are unranked so "AP" is threshold-averaged precision, MPII's own eval uses 0.6x the head *rectangle* the reader does not read. A protocol reports `None` rather than borrowing another's normaliser. 95 → 121 tests. Found `CLI-6` |
| `ADD-2` + `ADD-4` + `ADD-5` | P3 | Every operator (19) and every panel `draw` exercised in a second headless session against real RNA; an extension zip with the version tied to the protocol; daemon launch whose readiness is the **socket**, not the process | **Three bugs, one fatal in use**: `runtime` never adopted `Reply::SessionCreated`/`JobStarted`, so every session-scoped operator would have refused "no session" **forever in real use**; a `Response` carrying `Err(String)` — the daemon's own refusal — was **dropped**, so no panel could ever show it; and `ADD-1`'s session had a race (it waited on messages drained, not poses applied). "Baseline characters map automatically" is **false**: Rigify's own names match 50/55. 171 → 250 tests, 16 mutations verified to bite. Found `CLI-5` |
| `RL-4` + `RL-5` + `RL-8` | P3 | Two mode configurations with declared lookaheads, the learned plausibility term behind a two-value flag, and `fall_rate` as `FallRate::{Measured, NotMeasurable}` whose `Default` is **not** zero | Live's window must be **2 frames, not 1**: the reward judges the frame the step *arrives* at, so window 1 asks the policy to reach a target it has never been shown. The lookahead bound is proven **tight** — the perturbation first appears at exactly `g = p − lookahead` for both modes, at tolerance zero. Live gap measured **both** ways: 1.6 % on error, and 0.1839 mean per component (0.8776 worst) output-vs-output, which is what `modes.md` actually defines. Prior 0.6765 → 0.0003 at **0.061 ms/step**. 114 → 132 tests |
| `RIG-4` + `RIG-5` + `RIG-7` | P3 | Deformation ranges and 9 shape names enforced **in the loader** (not a report); a toe-less `Profile` whose absent-bone rule re-places anything on an absent bone at the nearest present ancestor's tail; the drift check delegated to the addon with a test pinning the delegate | **Exposed two latent index bugs**: `canonical::mapping` and `canonical::observe` both keyed `canonical55` by rig *index*, so on the 53-bone profile `toe_l`'s measurement would land on `thigh_r` and everything after off by one — invisible on the full rig, now resolved by name. The old version test compared only the *series*, which is what let 5.2.3 drift from the data's 5.2.2. 106 → 118 tests |
| `CORE-2` + `CORE-4` + `CORE-5` | P3 | Three founding decisions recorded with enforcing tests: CBOR, latents inline under a budget, calibration referenced | `CORE-5` landed by **not** adding a field — the reference already existed as `camera_id` in `Space::Image`/`SourceInfo`, and a second identifier would be a second thing to keep in step. Its test asserts by key-set **shape** with a positive control, so a pass is an absence rather than a blind spot. Reference frame 10 399 bytes; latent budget is per **subject**, refused over cap, never truncated. 201 → 210 tests |
| `VIS-2` + `VIS-9` | P3 | Tracking: IoU association on the **measured** box, three causal filters, track lifetime, and `track_breaks` in metadata naming both ids on a reassignment | **Fixed a real bug**: a retirement removed a track while the assignment loop still read matched tracks by pre-retirement index — wrong id or an index panic; the new test panics on the old code. Gating on the *smoothed* box had let the filter's lag decide max subject speed (20–40 px/frame instead of the gate's 43). Lookahead asserted **zero** by running the daemon's own perturbation method at tolerance zero. 148 → 165 tests |
| `BURN-2` | P3 | Distillation losses: soft targets through the detector's **own** pairing (same slot alignment, same degenerate masking), feature matching over the three backbone maps, convex mixing so `teacher_weight = 0` is *exactly* `train_step` | **No temperature** — these soft targets are four regressed coordinates, not class logits. A shape mismatch is **refused** by a typed error naming both shapes, with the rejected alternatives recorded. Soft 1.4473 → 1.0806, features 1.1549 → 0.8572. Self-gap exactly 0.0 with `matched_iou = 1.0`, so not the vacuous both-score-nothing case. 60 → 67 tests |
| `DMN-1` + `DMN-5` | P3 | The probe contract made explicit (`None` means unmeasured, never zero, asserted both ways) and the governor driven over a scripted load profile with the whole rung trace compared | **`DMN-1`'s premise was false** — `GpuProbe`/`NoGpu` already existed and were wired; what was missing was any assertion and any load test. Measured four unchosen behaviours → `DMN-9`, `DMN-10`. Also established the VRAM total **cannot** come from `NN-2`'s `DeviceFacts`: adapter maxima are not device memory. 134 → 142 tests |
| `RET-3` + `RET-7` | P3 | One hand-proximity bound, asserted end to end through `IkRetarget::transfer`/`::live`; `fixture` child lists derived from parents | **The 9.5 % figure does not reproduce** (38.6 % at stage 3) and was measured on a clap **outside the source rig's own limits** — withdrawn as unreproducible rather than restated. The shipped options *are* `transfer_options`; bare `SolveOptions::transfer()` ships nowhere, so the second number described a configuration that does not exist. On the closest clap the rig can hold (0.281 m) the shipped path reads 0.35 % / 0.10 % / exactly 0. 129 → 132 tests |
| `RL-2` + `RL-6` | P3 | `run`, `turn`, `jump`, `crouch`, each with its faithfulness bound bisected and recorded; the learning check moved onto `walk` | `MAX_RUN_SPEED` 0.625 m/s, `MAX_YAW_PER_STEP` 0.996 rad, `MAX_CROUCH_DROP` 0.1323 m — the crouch bound is the **ankle**, not the knee, and past it the toe box goes through the floor, so it is the one bound *clamped*. Walk descent 0.3023 → 0.2301 rad (seed 1), **not monotone**. The zero action scores exactly 0 rad on `stand` and 0.0406 on the walk — and 0.2301 is still far above 0.0406, so most of 30 iterations buys shrinking action noise. Found `RL-9` |
| `STY-4` + `STY-5` | P3 | The `s = 1` guarantee asserted per *operator* (limits, bone lengths, contact records), and `exaggerate`'s saturation recorded as intended with its boundary measured | **Found a real leak**: `anticipation`/`follow_through` carried a joint up to **0.205 rad outside its hard limits from in-limit input**; the stack only recovered because three later operators clamp — an accident of ordering that no reorder or subset would survive. `resample` now clamps only the rotations the warp moved, so the `s = 0` identity stays bitwise. Saturation boundary 1.96350 rad, reachable on **23 of 55 joints**, binding on 4.1 % of gained joints. 56 → 63 tests |
| `CORE-1` + `DMN-2` | P3 | `RefusalKind` finished: a hand-written `Deserialize` mapping unknown variants to `Other`, `NAMES` published, and enforcement that a new refusal site cannot land without a cause | **The seam was already mostly implemented and both spec rows were stale** — but its forward-compatibility doc comment was **false**: the derived `Deserialize` rejected unknown variants, so a later cause would have broken every older client (a major bump wearing a minor's clothes). The addon's CBOR goldens were also stale and the test passed only because stale bytes agreed with a stale expected dict |
| `DATA-3` | P3 | Seven augmentations with the annotation rule declared **in code** (`Stage::transforms_annotations`), and keypoints carried through preprocessing into `Example` | Elastic carries keypoints *exactly* rather than refusing them: the displacement field is chosen **invertible** (random-phase sinusoids with a bounded Jacobian, `MAX_LIPSCHITZ = 0.5`), a configuration above it refused by name. Flip asserts the left wrist lands on the **right wrist's index** and that the left index no longer holds it — the assertion a mirror-only implementation fails. 152 → 179 tests |
| `RIG-8` | P3 | **Settled D2 by measuring that neither option works**, and changed nothing: no bound moved, no concept entered `Limits` | The legs were never the worst case — the whole hard box reads **0.17220 m** on `upper_chest × thigh_r`, and a legal tuck with **no adduction** reads 0.11526 m with legs at zero (86 % of D2's figure). `PHY-2`'s ±3.5° narrowed the **wrong way** (symmetric, so it removed the abduction holding the legs apart). The inter-limb constraint was implemented and measured: same hole (69.70 mm over the box). 63 of 1326 pairs overlap **at rest** |
| `CLI-3` | P2 | **The slice as one command**: `mocap bake <take> --target <rig.toml> --out <out.glb>` — import, canonical solve, style, kinematic alignment under the oracle action, post-processing, retarget-out, glTF | Two bakes **byte-identical**; `s = 0` byte-identical to an explicitly unstyled chain end to end (and differing at `s = 1`, which is how the command observes that the default session really styles); **Blender imported the result** on a Mixamo-named foreign rig, 52 of 53 bones driven. 53 → 73 tests. Prints a note on every run saying what it does not prove |
| `NN-2` | P3 | A device smoke check (`cargo run -p mocap-nn --example gpu_smoke --features wgpu`) distinguishing four outcomes: feature absent, no device, constructed, constructed-and-failing | **Found the `wgpu` feature did not compile at all** (wrong `Device::wgpu()` arity against Burn 0.22) — so "the wgpu feature compiles" was stale and unbuilt. And corrected the blocker itself: the ICD manifests and Mesa libs are present; the **Vulkan loader** is what is missing. 66 → 69 tests |
| `DMN-7` | P2 | `default_stages` now builds `StyledMapper`, so a session a client can create actually applies `s` | Option 2 rejected on evidence: `StyledMapper` needs only the rig, which the factory already has. Causality at tolerance zero across **nine** configurations (3 factories × 3 styles since `DMN-8` added the retargeting factory), all with non-zero comparison counts. The `s = 0` baseline was replaced with an explicitly unstyled mapper so the assertion could not become a self-comparison. Found `DMN-8` |
| `CORE-9` | P3 | Flip maps moved to `mocap-core`, beside the name lists they derive from; `mocap-vision` keeps only `flip_map_for(OutputSet)` and re-exports the rest | 18 of 21 tests moved and all four properties re-asserted over 9 topologies, 184 sided names with the count floor intact; +1 test so the relocated cross-check cannot pass vacuously. core 47 → 66. **`DATA-3` is now unblocked.** Not a pure file move: `OutputSet` is a real coupling, and the cross-check needed new public surface |
| `PHY-8` | P3 | Action mapping normalises against the **attainable** set (range box ∩ `MAX_SWING` disc) by radial rescale — a bijection, nothing clipped; the duplicate swing constant deleted | Worst round trip over a 21³ grid × 51 joints **0.06720 → 1.73e-6**; the shoulder corner's two formerly-identical actions now 7.8e-2 apart. **Found that `Body::desc_hash` did not cover the mapping** — a stale checkpoint would have loaded silently; it now hashes an `ACTION_SCHEMA` and every actuated joint's hard bounds |
| `RIG-3` | P1 | Both modes read `mocap-core`'s band through one `contact_gate`; `CanonicalOptions`' two height fields **deleted**, with a test reading the shipped half of every file to assert no second threshold survives | Intervals now identical (3–6 and 0–8 on two clips, previously 2–6/3–6 and 0–3/0–8). D5 was wrong three ways: the fields were never the defect (a **stateless** Transfer pass was), the **speed** term it never mentions cost 5 frames against the height half's 1, and the disagreement was one-sided. 2.0 mm residual, from lock feedback |
| `DATA-5` + `TRAIN-1` | P3 | Feature-cache storage (one namespace per cache, a part per feature map, manifest written **last** as the seal) and the `ObjectStore`-backed `FeatureStore` + builder | Interrupted build asserted by construction: the stub backbone dies on sample 20 of 48 → 19 entries present, no manifest, `status == Missing` for both 48 and 19, `open` refuses by name. A copied manifest proves the *path* is not what refuses a changed preprocessing. data 146 → 152, train 85 → 95. No validity rule relaxed |
| `VIS-5` | P3 | Keypoint flip maps for 9 topologies, derived from the name lists via four declared side conventions, with block tables (`Midline`/`Palindrome`/`Mirrored`/`Paired`) where names carry no side | Every index must be claimed by exactly one block, so **a table with a hole or a contradiction does not build** — the silently-wrong permutation is unreachable, not merely tested. All four properties asserted over 184 sided names with a floor on the count. 145 → 166 tests. Found that the maps must move to `mocap-core` (`CORE-9`) to be usable at all |
| `RET-1` | P2 | Retarget-**in**: the hub's incoming spoke, reusing every stage by inverting the rest offsets and proportion ratios and routing through a "bridge" — the canonical rig as a target of itself, restricted to the bones the foreign rig drives, so a shorter foreign chain folds with no new code | Foreign round trip **8.4e-4 m / 0.0329 rad** against the proportioned-clone baseline of 1e-3 m / 1e-3 rad — i.e. **33x worse in rotation**, and that loss is quantified: stage 3 is not invertible, the proximity blend's thresholds are absolute metres, an undriven bone's rotation is dropped, and the face has no inverse at all. 116 → 129 tests |
| `ADD-3` (bake path) | P2 | Bake path: one Action per layer on its own NLA track, slotted Actions for the two that animate both armature and shape keys, a keyframed `mocap_confidence` channel (worst joint per frame, plus per-bone) | 152 → 167 tests; assertions verified to bite by mutating each expectation and confirming exit 1. Keys are **dense**: `reduce` is `mocap-retarget`'s fixed point and the protocol carries no key set, so `modes.md`'s "editable density" is unmet pending `CORE-7` |
| `VIS-1` | P3 | Multi-camera fusion: epipolar association (greedy + gate, **not** Hungarian — a complete assignment pairs a subject one camera cannot see), confidence-weighted DLT with covariance from residuals, rig skeleton solve, log-linear class/latent pooling | Fused **14.1 mm** vs 137.8 mm plane-depth baseline (**9.7×**) at 3 px jitter — but only **1.02×** against an unfair per-joint oracle depth. Fails below a **4° baseline**, loses to one good camera's oracle depth, and **had no outlier rejection** — now landed, and the headline figure was **wrong**: the "924 m" points were *pixel* coordinates of a 1280-wide image in single-camera mode, not world-frame blowups. At 30 px the epipolar gate refuses to merge at all (7 of 113 bodies fused, worst world coordinate **2.1 m**), so the failure mode said to put a fictional limb in the world frame did not exist as stated; the real blowup lives *behind* the association gate. Association failures are **refusals, not confident wrong 3D**; only exactly-coincident subjects swap. 113 → 145 tests |
| `DMN-6` | P3 | The style stage's camera resolved from the session's `Calibration` — zero protocol change, reusing state the daemon already holds | Causality at tolerance zero across six configurations (126/110 comparisons each, 0 violations), `s = 0` bitwise unchanged, abstention asserted *equal to* the no-camera output. 118 → 131 tests. Found two further gaps: `STY-6` and `DMN-7` |
| `RIG-1` | P1 | Foot-lock gate reads measured pivots, with a new **anchored** tier (measured anchor + solved offset) and `PivotSource`/`ContactReport` naming which tier was used | 3 cm slide 1.8e-5 → **0.900 m/s** (breaks); 5 mm bob 1.075 → **<1e-9 m/s** (holds). D3 missed that acquisition was affected too, that Transfer never was, and that Live has no measured pivots at all |
| `RL-1` | P1 | Consumer half of the noise-profile seam: a position or undeclared profile is refused by name, the rotation variant is read | Unit pinned by arithmetic — 0.1 rad bias reads back 5.7296° to 1e-6 — not by the field name; 96 to 100 tests |
| `RET-6` | P1 | Local self-penetration deleted; one definition in `mocap-physics`, `collidable_pairs` re-exported, tolerance shared | Agreement measured **before** deletion: 0e0 over 5 bodies x 41 poses, pair sets equal including order. Stage 6's acted-on depth now pinned equal to the depth it is judged by; costs one extra `fk` per candidate |
| `ADD-1` | P2 | The headless Blender session **runs**: addon registration, handshake over a real socket, three replayed poses landing on a real Rigify meta-rig, ARKit shape keys | Rest pose re-extracted from the installed 5.2.2 and **byte-identical** to the shipped files — because the baseline came from 5.2.2 all along; the 5.2.3 pin had no extraction behind it. 144 → 152 tests. Daemon is the Python mock, nothing is baked (`ADD-3`) |
| `PHY-2` | P1 | Settled D2: **no shape changed.** Hip adduction (±45°, a free-leg range) is the sole limit admitting the leg crossing; shrinking shapes measured and rejected | ≤ 1 mm needs radii summing to 13.57 mm vs 146.79 mm shipped, and still leaves 8.48 mm. Also: 0.13422 m is a **floor**, not a measure — `contact_spheres` samples capsule ends only, so a deep crossing reads *zero* past ~15° |
| `RIG-2` | P1 | `limits::project`, an exact closed-form projection onto rectangle ∩ disc in the chart metric; `clamp` routes through it | **D4's main claim falsified**: `clamp` was already a projection for all 55 shipped joints (worst excess 4.8e-7 rad / 40 000 rotations), because every range contains zero. Correction at the shoulder corner 1.4282 rad, identical before and after. The real half is `PHY-8` in `mocap-physics` |
| `DMN-4` | P2 | Engine output: the fixed-rate feed made an injected seam, and a glTF clip recorder for Live sessions | **Found a live invariant violation**: `PoseFrame::contacts[].effector` names `ik_foot_l`, so the shipped feed was leaking system bones against `modes.md`. Now stripped and pinned by a non-vacuous test. Causality holds at tolerance zero with the feed inside the harness; 99 → 118 tests |
| `DATA-2` | P3 | Arrival guards: declared COCO-WholeBody layout + box containment, MPII `.mat` refused by byte signature, CelebA column names and frame declaration | guard cost 0.7–1.2 µs per instance; 14 wrong-file fixtures, three of them *accepted* to pin the blind spots. Narrowed D12: only the two 21-point hands were ever silently swappable |
| `TRAIN-3` + `CLI-1` | P3 | `mocap export --mode live` writes a `fused` artefact at f32/f16/int8; **D11 closed** | `mocap-train` needed only one visibility change — the envelope already sufficed. `fused` is derived from the fold, and the written bytes are re-read to check the dtype matches the header |
| `IO-2` | P2 | `skins[0]` bound to a 1 mm skinned placeholder carrying `JOINTS_0`/`WEIGHTS_0`; the mesh node is now always emitted | Blender 5.2.2 **ran**, did not skip: evaluated vertices land where the file says to 0.1 mm on every keyframe, travelling 0.23 m. Dropping the skin instead was measured and gives 56 empties and zero bones |
| `STY-1` | P3 | Silhouette-clarity metric (torso overlap, limb overlap, out-of-frame) and a causal `stage` operator in the procedural stack | cost 0.157 → 0.088 (−44 %) on a hidden-limb pose; 17 cost evaluations per frame, zero lookahead; `s = 0` bitwise identity holds over every subset. **Inert in the daemon** until `DMN-6` plumbs the camera |
| `BURN-1` | P3 | Conv+BatchNorm folding (47 pairs in the detector), `FoldedWeights` through the existing checkpoint framing, f16/int8 weight quantisation | fold deviation 1.19e-7 (one ULP), f16 2.30e-4, int8 8.85e-3; folding the training module instead of `valid()` is wrong by 5.09e-2, asserted. The activation half landed separately, above |
| `DATA-1` | P3 | `S3Store` with injected `Transport`/`Signer` seams, conforming over an in-process S3 mock | transcript identical across `LocalStore`, `MemoryStore` and `S3Store` in both addressing styles — 59 observations, 4 backends; signing left unimplemented as `DATA-6` |
| `IO-1` | P2 | Take container v2: a per-record FNV-1a digest in the framing, v1 still readable | silent corruption 39/600 (6.5 %) → **0/600**; the v1 rate re-measured rather than quoted |
| `RL-7` | P2 | Rollout export: the evaluation harness hands every control step to a caller's sink (`mocap_rl::export`) — the achieved pose as a `stream::Frame`, plus the per-frame debug record the evaluator already computed and used to discard — and `mocap rollout` writes it as a Take, which `CLI-3` bakes | A 24-step replay exports, reads back through `TakeReader`'s v2 digests and bakes onto the foreign character: 24 frames in, **24 baked**, 53 target bones / 54 skin joints / 55 nodes / 63 animation channels, one glTF time per exported frame. The pose round trip (`to_pose` → observation → Take → read) is **exact**: worst rotation 0 rad, worst position 0 m over 55 joints × 24 frames — measured against the **body's** rig, because `Body::build` rescales the canonical rig to the subject's height and the same positions read 0.1177 m out against `Rig::canonical()`. Headless Blender imports the baked rollout: 1 armature, 54 bones, one keyframe per exported frame. A sink rather than a returned `Vec` on episode length (8 envs × 60 s × 60 Hz = 28 800 poses). `mocap-rl` gained **no** dependency on `mocap-io`. **Workspace 1761 passing, 0 failing** |

Two corrections the work produced, recorded because they change what later items mean:

- `PHY-3` found that `mocap-retarget`'s self-penetration excludes **pairs that overlap in the rest
  pose**, not pairs adjacent in the kinematic tree. Those are different sets — 21 non-adjacent
  pairs are excluded, and 9 of 51 parent/child pairs are not (11 before `PHY-1`) — so `PHY-2` must recompute the pair set after
  shrinking any shape, and must name which body its ≤ 1 mm criterion is measured on (the shipped
  body reads 0.134 m, the retargeter's fixture body 0.136 m).
- `BURN-1` found that the SPEC's "multi-branch blocks train and are folded into plain
  convolutions at export" describes the *planned* re-parameterised Live student, not anything in
  the crate: `C2f`/`Sppf`/`BottleneckBlock` concatenate across a SiLU and collapse into nothing,
  and `ConvNextV2` carries no BatchNorm at all. Conv+BatchNorm is the only foldable pattern that
  exists, which is why D11's closure is narrower than its wording suggests.
- D10's claim that the retargeter *and the RL reward* would share one definition is aspirational:
  `mocap-rl` has no self-penetration term at all, only ground penetration. `RET-6` closes the
  duplication; it does not give the reward a term it never had.

## Planning assumptions

1. **The three blockers stay blocked.** No corpus, the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)`, no `rapier3d`. Everything in
   phases P0–P3 is therefore work that needs no dataset, no GPU and no dynamics solver. Work that
   does need one is collected in P4, ordered, with the trigger that releases it.
2. **The first deliverable is a thin vertical slice**, not a finished component. One honest
   end-to-end run through every seam beats more depth landing upstream of real data — which is
   the schedule risk [roadmap](roadmap.md) already records.
3. **Nothing in the slice is a quality claim.** The slice proves formats, conventions, seams and
   determinism. It does not prove extraction, dynamics, policy quality or the Live budget, and
   the plan says so at every gate rather than once.

## The slice: Take → Blender bake

The target of phases P1–P2, in one command (`CLI-3`):

```
BVH / recorded Take
   └─▶ mocap-io import ──▶ Perception Stream (confidence = 1)
         └─▶ daemon Transfer session (mocap-daemon)
               ├─▶ canonical solve: IK replication on the Canonical Rig   (mocap-rig)
               ├─▶ style at s = 0 and s = 0.5                             (mocap-style)
               ├─▶ physics alignment, KinematicBackend + oracle action    (mocap-physics, mocap-rl)
               ├─▶ post-processing: locks, cleanup, deformation, reduction (mocap-retarget)
               └─▶ retarget-out onto a foreign target rig                 (mocap-retarget)
                     ├─▶ .glb                                             (mocap-io)
                     └─▶ Blender bake: layered Actions + Faceit shape keys (addon)
```

**What the slice proves.** That the whole chain runs on one input and produces an animation a
real consumer (headless Blender) reconstructs to the asserted tolerance; that `s = 0` is bitwise
the unstyled path end to end, not just per crate; that a Take round-trips with integrity; that a
*foreign* rig — not a proportioned clone of the canonical one — is a supported target in both
directions; that the daemon's stage wiring, back-pressure and determinism hold over a real take
length.

**What the slice does not prove.** Nothing about a camera (no extraction model), nothing about
dynamics (no solver: the physics stage is a kinematic stand-in and the policy is the oracle
action, not a trained one), nothing about the Live budget (no GPU figure, so the verdict stays
*undecided*), nothing about motion quality.

## Phases

| Phase | Theme | Gate | Blocker class |
| --- | --- | --- | --- |
| **P0** | Decisions that the rest of the plan reads | G1 | none (owner calls) |
| **P1** | Make the measured numbers mean something | G2 | none |
| **P2** | Close the slice | G3 | none |
| **P3** | Depth reachable without data, GPU or solver | G4–G7 | none |
| **P4** | Blocker-gated tracks | G8–G10 | data / GPU / solver |

### P0 — decisions (G1)

Nine of the twelve known defects and most of the open questions are **decisions, not bugs**:
they cannot be implemented until someone says what the behaviour should be. Each one below has a
recommendation; the recommendation is a proposal with its consequence stated, not a decision
taken. Until these are settled, P1 cannot start, because every number P1 re-measures depends on
them.

| Id | Question | Recommendation | Consequence if taken |
| --- | --- | --- | --- |
| DEC-1 | D1: the body stands inside the floor | Define *grounded* as sphere-grounded in one function in `mocap-physics`, and shrink the foot capsule radius below the ankle height | Every number measured against the body moves; `mocap-retarget`'s 0.053 m and `mocap-rl`'s 6.2 cm both become re-measurements |
| DEC-2 | D2: a legal canonical pose is not penetration-free | ~~Shrink the thigh and shin capsule radii~~ — **measured unreachable** by `PHY-2`: it is hip adduction, a free-leg range, and even geometric-fiction radii leave 8.48 mm. See `PHY-7`/`RIG-8` | Stage 6's absolute gate becomes reachable at **≤ 8.5 mm self** (adjacent finger phalanges), not 1 mm — or 1 mm over a pair set excluding the fingers |
| DEC-3 | D3: foot-lock release gate inverted | Gate release on the **measured** pivots, with the solved pivots as a documented fallback when no measurement is available | Live needs the measured effector track available at the gate; confirm it is |
| DEC-4 | D4: `limits::compose`/`decompose` not inverses outside the π-ball | Add `limits::project`, a cone-plus-twist projection in quaternion space, and route `clamp` through it; keep compose/decompose for display with an asserted domain | `clamp` becomes a true projection; `mocap-rl`'s quaternion observation stays correct and its workaround becomes a choice, not a necessity |
| DEC-5 | D5: Transfer and Live disagree on contact | One **hysteresis band** owned by `mocap-core` — enter at 3 cm, release at 6 cm — used by both modes | The two thresholds stop being two policies; the Live-gap number stops carrying an unrelated term |
| DEC-6 | D8: noise-profile units | A rotation-unit variant owned by `mocap-vision`: `units = "radians"` with an explicit `kind = "position"\|"rotation"`. The format is `VIS-3`; the consumer half — `mocap-rl` refusing a position profile — is `RL-1`, since it cannot be asserted from the extraction side | The seam becomes checkable instead of conventional; cheap now, expensive once profiles exist |
| DEC-7 | Wire encoding | Keep **serde + CBOR**. The addon's pure-Python codec is written and cross-checked against `ciborium`; a zero-copy schema would discard that for an unmeasured gain | Closes the oldest open question in `mocap-core`; add an encode/decode cost test so a future change is a measurement |
| DEC-8 | Refusals carry free text | Add `RefusalKind` beside `reason` in `mocap-core`'s protocol | The addon stops matching on the substring "incompatible" |
| DEC-9 | Process model and runtime | One daemon process, threads plus bounded channels, no async runtime — which is what landed | Closes two architecture questions; revisit only if the GPU queue forces it |
| DEC-10 | Minimum Blender version | Extract the rest pose from the Blender at hand and compare it against the shipped rig file; if it is identical, lower the manifest pin to that version | Un-skips the headless session test, which is the addon's only real-consumer coverage |
| DEC-11 | Reference machine for Live | Leave unconfirmed and keep the verdict *undecided*. Do not quote a Live number before it exists | The slice explicitly excludes a Live verdict |

### P1 — make the measured numbers mean something (G2)

The defects fixed here are all **upstream of measurement**: while they stand, every grounding,
penetration, contact and limit figure in the workspace is measuring the defect as much as the
code. Order within the phase matters, because the later items re-measure against the earlier.

1. `CORE-3` — one contact hysteresis band, owned in `mocap-core`. *(DEC-5)*
2. `PHY-1` — one grounding definition; fix `data/body.toml`'s foot capsule. *(DEC-1)*
3. `PHY-2` — leg capsule radii against the in-limit sweep. *(DEC-2)*
4. `PHY-3` — promote `self_penetration` into `mocap-physics::metrics`. *(D10)*
5. `RIG-2` — `limits::project`; `clamp` becomes a projection. *(DEC-4)*
6. `RIG-1` — release gate on the measured pivots. *(DEC-3)*
7. `RIG-3` — `CanonicalOptions` reads the band from `mocap-core`, not two thresholds.
8. `RET-6` — consume `PHY-3`, delete the local copy.
9. `RET-2` — stage 6 gains the absolute penetration gate. *(needs PHY-1, PHY-2)*
10. `VIS-3` — the rotation-unit noise profile. *(DEC-6)*
11. `RL-1` — refuse a position profile; read the rotation variant. *(needs VIS-3)*

**Gate G2, as restated by what P1 measured.** Every number in `status.md` that was measured
against the body is re-measured and recorded; `clamp` is a projection at the shoulder's far corner
(`RIG-2` — which also found it already was one for every shipped joint); a 3 cm horizontal slide
breaks a lock and a 5 mm vertical bob does not (`RIG-1`); one contact band is read by its only
consumer (`RIG-3` — `CORE-3` established the band, and the three-consumer wording was over-broad:
only `mocap-rig` ever carried a threshold); a position or undeclared noise profile is refused
(`RL-1`); one self-penetration definition remains in the workspace (`RET-6`);
`cargo test --workspace` green; `tools/check_docs.py` green.

**The penetration half of this gate was specified wrong and is hereby corrected.** It asked for a
*meaningful absolute penetration gate*, assuming ≤ 1 mm. `PHY-2` measured that unreachable by
either half: shapes would need thigh+shin radii summing to 13.57 mm against 146.79 mm shipped
(thinner than this body's own finger phalanx) and would *still* leave 8.48 mm, while the only
limit that admits the crossing is hip adduction, whose defensible range is the ±45° already
written. So G2 requires **≤ 1 mm ground penetration** (met: 1.3e-5 m at rest) and **no absolute
self-penetration criterion at all** — `RIG-8` then measured that the 8.5 mm figure I wrote here was
wrong twice over: it was the residual of a 30 % sample *with the hips bounded*, and both halves of
that premise are gone. Over the whole hard box the measure reads 0.17220 m, carried by a torso box
against a thigh at full hip flexion; a legal knees-to-chest tuck with no adduction in it reads
0.11526 m with the legs at zero; and 63 of 1326 pairs overlap in the **rest pose**. The shapes are
soft-tissue envelopes on a body of boxes, so a legal pose that folds flesh against flesh reads as
penetration because the stand-ins do not fold. `self_penetration` is a **comparative** measure —
"no worse than", never "below x" — stage 6's non-increasing rule is what the instrument supports,
and `RET-2`'s self half is **closed as unreachable** rather than pending. Its ground half
has since landed, at 1.17e-7 m against a 1 mm bound, as a conformance assertion.

### P2 — close the slice (G3)

12. `CLI-3` — `mocap bake <take> --target <rig.toml> --out <out.glb>`: the slice as one command.
13. `RET-1` — **landed**: retarget-**in** from a foreign skeleton, so the round trip is foreign →
    canonical → foreign rather than two retarget-outs. It also corrected a spec claim with product
    bearing: "no twist or helper bones are driven" is true of **stage 1 only** — the whole-body
    solves below it actuate every joint, so an undriven helper moves (measured 4.7 mrad), and no
    pipeline-level fixture had a helper bone to catch it.
14. `IO-1` — Take container v2 with a per-chunk digest. *(D6)*
15. `IO-2` — bind `skins[0]` to a real skinned placeholder, or drop it. *(D7)*
16. `ADD-1` — un-skip the headless Blender session. *(DEC-10)*
17. `ADD-2` — `apply_pose` for real, plus the bone-mapping and conformance-report UI.
18. `ADD-3` — the bake path: layered Actions, Faceit shape keys, keyframe reduction.
19. `RL-7` — rollout export, so the physics stage's output is inspectable in Blender.
20. `DMN-4` — engine output: the fixed-rate feed and the glTF clip recorder, wired.

**Gate G3 (the slice).** One command takes a Take to a `.glb` and to a Blender bake on a foreign
target rig; headless Blender reconstructs every bone to the tolerances `mocap-io` already
asserts; the run is bit-identical twice; `s = 0` output is bitwise equal to the unstyled path
through the whole chain, not per crate. The gate's report must state, in the same breath, that
extraction, dynamics and the Live budget are not in it.

### P3 — depth without data, GPU or solver (G4–G7)

Four independent tracks. They do not depend on each other and can be taken in any order or in
parallel; each has its own gate.

**Track E — export and inference artefacts (G4).** `BURN-1` (fold multi-branch blocks,
`export_weights() -> FoldedWeights`, f16/int8) → `TRAIN-3` (wire the reported-not-applied CLI
diff) → `CLI-1` (`export --mode live` stops exiting 3). Closes D11. All CPU work: folding and
quantisation need no device.
*G4: a Live artefact validates as `fused`, and a folded model's CPU output matches the unfolded
one within tolerance.*

**Track M — the mapper's missing halves (G5).** `NN-1` (the VQVAE motion prior) → `RL-5` (the
motion-prior reward term) ; `RL-2` (run, turn, jump, ground-contact clips) → `RL-6` (`walk` as
the loop's benchmark, not `stand`) ; `RL-4` (fixed-tick Live policy and distillation, through the
daemon's causality harness) ; `RL-3` (the perturbation API) ; `STY-1` (silhouette metric and camera-referenced
staging) **landed**, leaving `DMN-6` to plumb the camera to the daemon's style stage ; `STY-4` (the `s = 1` guarantee, asserted) ; `RIG-4`, `RIG-5`
(deformation channel limits and shape names; the toe-less profile).
*G5: every seam the mapper declares is filled or explicitly deferred with its blocker; the prior
and the reward term run end to end on procedural clips — as wiring, which is what the report must
call it. `STY-4` added a figure this gate should carry: at `s = 1` the foot effector drifts a mean
0.31 m (worst 1.66 m) from the point its own contact record locks it to. That is by design — the
style layer is on the input side and re-establishing contact is the policy's job — but it means
the work `s = 1` hands the physics is **unmeasured** until a trained policy exists.*

**Track F — fusion (G6).** `VIS-1` (association, confidence-weighted DLT, skeleton solve through
the rig's IK) and `VIS-2` (tracking and causal smoothing), validated against **synthetic
projections of canonical motion with known ground truth**. This is the one M5 deliverable that
needs neither a camera, a corpus nor a GPU, and it is the largest unstarted feature that is
reachable today.
*G6, as measured: fused 3D beats the best single synthetic view — **9.7× against a plane-depth
baseline, 1.02× against an unfair per-joint oracle depth**, and it *loses* to the oracle under
15 % dropout (17.0 vs 14.6 mm), which is asserted so it cannot change silently. Covariance scale
is right to within a quarter with ≥80 % inside 2σ. Degradation on view loss is declared and
asserted. Not met: outlier rejection, which is `VIS-1`'s remainder.*

**Track D — the data side, ready for arrival (G7).** `DATA-1` (`S3Store` against an in-process
mock, held to the same conformance transcript) **landed**, leaving `DATA-6` (a real transport and a
SigV4 signer) in P4 → `DATA-2` (the real-data guards: the
COCO-WholeBody order assertion that makes a differently ordered file **fail** instead of being
silently wrong, MPII's `.mat` either read or explicitly refused, CelebA's column names) →
`DATA-3` (the remaining augmentations and keypoint-aware preprocessing) **landed**, leaving `DATA-7` ;
`DATA-5` + `TRAIN-1` (feature-cache storage and the `FeatureStore` over `ObjectStore`) **landed** ;
`TRAIN-2` (OKS-AP, PCKh, NME and the Live gap over them) ; `DMN-1` (`GpuProbe` with a null
implementation) + `DMN-5` (budget enforcement against a scripted fake probe) ; `CORE-1` + `DMN-2`
(`RefusalKind`) ; `TRAIN-4`, `VIS-5`, `IO-3` (the remaining recorded decisions).
*G7: the day a corpus appears, the only change is a store construction and a config path — and a
mis-ordered or mis-converted file is refused by name rather than trained on.*

### P4 — blocker-gated tracks (G8–G10)

Nothing here can start today. Each track is ordered so that the first step is the one to take on
the day its blocker clears, and each names what it unblocks downstream.

**Track GPU (trigger: a machine with a working Vulkan/Metal/DX12 driver).**
`NN-2` (the device smoke test, which distinguishes *no ICD* from *failed* — write it in P3 so the
trigger is one command) → cross-backend numeric agreement on every ported block → the M1
throughput gate against the PyTorch baseline → the VRAM footprint report per tier → the
deformable-attention op spike → `VIS-7` (the Live backbone bake-off) → `CLI-2`/`DMN-1` with a real
probe → the first *decided* Live verdict, which also needs DEC-11.
*G8: M1's perf gate met or the stack decision revisited, in writing.*

**Track DATA (trigger: a corpus in the bucket).**
`DATA-6` (the real HTTP transport and the SigV4 signer `DATA-1` deliberately left unimplemented,
which also needs a decision on an HTTP and SHA-256/HMAC dependency) → `DATA-2`'s guards run first,
against the real files, before any training — that is the point of building them in P3 → reader
validation per corpus, MPII first as the highest risk →
`BURN-3` (golden-tensor parity, which also needs a PyTorch environment) → face-box detector to
comparable val IoU → `BURN-5` (the segmentation, keypoint and SMPL-X heads) → per-stage dataset
metrics → measured noise statistics, which is what finally makes `VIS-3`'s rotation profile carry
numbers → the learned retarget residual (`RET-4`) and the learned style module (`STY-2`), both
also licence-gated.
*G9: M1 and M2's dataset exit criteria met or revised against what the data actually is.*

**Track SOLVER (trigger: `rapier3d` fetchable, vendored or mirrored).**
`PHY-4` (the backend behind the existing feature, against the four acceptance tests already
written down) → re-measure every physics metric against it → a trained policy on procedural
clips with a reachable `fall_rate` → `RL-3`'s perturbation training becomes meaningful → M4's
exit criteria → the GPU simulator (M9), which is gated on this pipeline working end to end.
*G10: a policy tracks a clip with a fall rate that is a measurement rather than a structural
zero.*

## Dependency graph

Within-phase arrows are the hard ones; the tracks of P3 are mutually independent.

```
DEC-5 ─▶ CORE-3 ─▶ RIG-3 ─┐
DEC-1 ─▶ PHY-1 ────────────┼─▶ RET-2 ─▶ G2
DEC-2 ─▶ PHY-2 ────────────┘
         PHY-3 ─▶ RET-6
DEC-4 ─▶ RIG-2
DEC-3 ─▶ RIG-1
DEC-6 ─▶ VIS-3 ─▶ RL-1

G2 ─▶ CLI-3 ─┬─ RET-1
             ├─ IO-1, IO-2
             ├─ ADD-1 ─▶ ADD-2 ─▶ ADD-3
             ├─ RL-7
             └─ DMN-4            ─▶ G3

G3 ─┬─ Track E: BURN-1 ─▶ TRAIN-3 ─▶ CLI-1                        ─▶ G4
    ├─ Track M: NN-1 ─▶ RL-5 ; RL-2 ─▶ RL-6 ; RL-4 ; STY-1 ; RIG-4 ─▶ G5
    ├─ Track F: VIS-1 ; VIS-2                                      ─▶ G6
    └─ Track D: DATA-1 ─▶ DATA-2 ─▶ DATA-3 ; DATA-5 ─▶ TRAIN-1     ─▶ G7

G4..G7 ─┬─ Track GPU    (trigger: a driver)   ─▶ G8
        ├─ Track DATA   (trigger: a corpus)   ─▶ G9
        └─ Track SOLVER (trigger: rapier3d)   ─▶ G10
```

## Milestone mapping

What the phases do to [roadmap](roadmap.md)'s milestones, and what each milestone still needs
after P3.

| M | After P3 | Still needs |
| --- | --- | --- |
| M1 | unchanged 🟡 | GPU (perf gate, cross-backend), a corpus (val IoU), a PyTorch environment (parity) |
| M2 | declarative layer plus fusion and tracking | GPU (bake-off, latency), a corpus (every metric), the heads of `BURN-5` |
| M3 | ✅ plus container integrity and a bound skin | — |
| M4 | the mapper's seams filled, the oracle path end to end | the solver, then a corpus and a GPU for a policy worth the name |
| M5 | fusion mathematics and its stream contract landed and measured on synthetic views (`VIS-1`) | real extrinsics and clock sync, the 2D keypoint model (`BURN-5`), measured noise statistics (`VIS-6`), the appearance term, and outlier rejection before any of it meets real footage |
| M6 | the slice (G3) with a foreign target rig, both directions | an extraction model for *camera* → Blender; a decided Live verdict |
| M7 | procedural layer complete, staging landed, `s = 1` asserted | stylised clips, a text encoder, a trained policy for the curves |
| M8 | ⬜ | hand and face data and models; the rig and channels are ready |
| M9 | ⬜ | the solver first, by its own gate |

## How this document stays honest

- An item is **done** when its acceptance criterion in the owning SPEC is asserted by a test, not
  when the code exists. Every gate's report says what it did *not* prove.
- A gate that is met moves its items out of the owning SPEC's **Missing work** table and into its
  implemented section, in the same change.
- A decision taken in P0 is written into the owning SPEC and deleted from
  [open-questions](open-questions.md), which is the index, not the detail.
- If a blocker clears early, its P4 track preempts the rest of P3: validating against reality
  beats adding more unvalidated code, which is the whole lesson of *Why out of order* in
  [roadmap](roadmap.md).

## Appendix: the full work registry

Every numbered item in the workspace, in component order, so nothing is left unordered. The
detail and the acceptance criterion are in the owning SPEC's **Missing work** table; the phase
is this document's.

| Id | Item | Owner | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `CORE-3` | One contact hysteresis band | [`mocap-core`](../crates/mocap-core/SPEC.md) | DEC-5 | P1 |
| `CORE-1` | `RefusalKind` | [`mocap-core`](../crates/mocap-core/SPEC.md) | DEC-8 | P3 |
| `CORE-2` | The wire encoding recorded as decided | [`mocap-core`](../crates/mocap-core/SPEC.md) | DEC-7 | P3 |
| `CORE-4` | Latents inline or in a side channel | [`mocap-core`](../crates/mocap-core/SPEC.md) | — | P3 |
| `CORE-5` | Calibration in or out of the stream | [`mocap-core`](../crates/mocap-core/SPEC.md) | — | P3 |
| `RIG-2` | `limits::project` | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | DEC-4 | P1 |
| `RIG-1` | Release gated on the measured pivots | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | DEC-3 | P1 |
| `RIG-3` | `CanonicalOptions` stops owning contact thresholds | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | `CORE-3` | P1 |
| `RIG-4` | Deformation channel limits and shape names | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | — | P3 |
| `RIG-5` | A toe-less profile as a first-class rig profile | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | — | P3 |
| `RIG-7` | A baseline version-bump procedure | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | — | P3 |
| `RIG-6` | A finger synergy model | [`mocap-rig`](../crates/mocap-rig/SPEC.md) | corpus | P4 |
| `PHY-1` | One grounding definition, and a foot capsule that fits | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | DEC-1 | P1 |
| `PHY-2` | Collision shapes that fit the limits | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | DEC-2 | P1 |
| `PHY-3` | A self-penetration metric next to the body it measures | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | — | P1 |
| `PHY-10` | The de Leva female column `PHY-5` measured against, checked against the paper | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | the paper | P4 |
| `PHY-4` | The Rapier backend | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | solver | P4 |
| `PHY-6` | Collision shapes fitted to the character mesh | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | corpus / meshes | P4 |
| `RL-1` | The rotation-unit noise profile on the consumer side | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | `VIS-3`, DEC-6 | P1 |
| `RL-7` | Rollout export for inspection | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | — | P2 |
| `RL-2` | The rest of the curriculum as clips | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | — | P3 |
| `RL-6` | `walk` as the training-loop benchmark | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | `RL-2` | P3 |
| `RL-4` | The two modes configured | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | — | P3 |
| `NN-1` | The motion prior and its reward term | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | `NN-1` | P3 |

| `RL-5` | The learned motion-prior reward term | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | `NN-1` | P3 |
| `RL-12` | A crawl needs four-target whole-body IK and a gait that pitches, neither of which `clips` has | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | `RL-9` | P4 |
| `RL-3` | Perturbation training | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | solver | P4 |
| `RL-8` | `fall_rate` reported as unavailable rather than zero | [`mocap-rl`](../crates/mocap-rl/SPEC.md) | — | P3 |
| `STY-1` | Camera-referenced staging | [`mocap-style`](../crates/mocap-style/SPEC.md) | — | P3 |
| `STY-4` | The `s = 1` guarantee asserted | [`mocap-style`](../crates/mocap-style/SPEC.md) | — | P3 |
| `STY-5` | `exaggerate` past half a turn | [`mocap-style`](../crates/mocap-style/SPEC.md) | — | P3 |
| `STY-2` | The learned style module | [`mocap-style`](../crates/mocap-style/SPEC.md) | corpus | P4 |
| `STY-3` | The text encoder | [`mocap-style`](../crates/mocap-style/SPEC.md) | decision | P4 |
| `RET-6` | Consume `mocap-physics`' self-penetration metric | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | `PHY-3` | P1 |
| `RET-1` | Retarget-in from a foreign skeleton | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | — | P2 |
| `RET-3` | The hand-proximity bound met with shipped options | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | — | P3 |
| `RET-4` | The learned residual stage | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | corpus, licences | P4 |
| `RET-5` | Corrective shape keys | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | decision | P4 |
| `NN-1` | The VQVAE motion prior | [`mocap-nn`](../crates/mocap-nn/README.md) | — | P3 |
| `NN-2` | A device smoke test that distinguishes causes | [`mocap-nn`](../crates/mocap-nn/README.md) | — | P3 |
| `BURN-1` | `export_weights() -> FoldedWeights` | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | — | P3 |
| `BURN-2` | Distillation losses | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | — | P3 |
| `BURN-7` | A real int8 kernel: accumulation precision, and the speed and VRAM a Live tier gains | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | GPU | P4 |
| `BURN-4` | ViT support | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | GPU (for measurement) | P4 |
| `BURN-3` | Golden-tensor parity against PyTorch | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | PyTorch env | P4 |
| `BURN-6` | Op coverage | [`mocap-burn`](../crates/mocap-burn/SPEC.md) | GPU | P4 |
| `VIS-3` | A rotation-unit noise profile | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | DEC-6 | P1 |
| `VIS-1` | Multi-camera fusion beyond declarations | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | — | P3 |
| `VIS-9` | Delete this crate's duplicated name-list cross-check, now that `mocap-data` owns it | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | `DATA-3` | P3 |
| `VIS-2` | Tracking | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | — | P3 |
| `VIS-5` | Where the keypoint-flip index maps live | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | — | P3 |
| `VIS-4` | The monocular-lift path | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | — | P3 |
| `VIS-7` | The Live backbone bake-off | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | GPU | P4 |
| `VIS-6` | Dataset metrics | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | corpus | P4 |
| `DATA-6` | A real `Transport` and a SigV4 `Signer` (`DATA-1`'s remainder) | [`mocap-data`](../crates/mocap-data/SPEC.md) | decision, endpoint | P4 |
| `DATA-8` | One real image through augmentation and one real annotation file through the layout guards | [`mocap-data`](../crates/mocap-data/SPEC.md) | corpus | P4 |
| `TRAIN-5` | `live_pose_gap` can now read batches through the loader; `DATA-7` removed the reason it does not | [`mocap-train`](../crates/mocap-train/SPEC.md) | `DATA-7` | P3 |
| `DATA-2` | Real-data guards | [`mocap-data`](../crates/mocap-data/SPEC.md) | — | P3 |
| `DATA-3` | Augmentation and keypoint-aware preprocessing | [`mocap-data`](../crates/mocap-data/SPEC.md) | `VIS-5` | P3 |
| `DATA-5` | Feature-cache storage | [`mocap-data`](../crates/mocap-data/SPEC.md) | — | P3 |
| `DATA-4` | HAKE-Large, FreiHAND and COFW readers | [`mocap-data`](../crates/mocap-data/SPEC.md) | corpus | P4 |
| `TRAIN-3` | The `mocap-cli export` wiring | [`mocap-train`](../crates/mocap-train/SPEC.md) | `BURN-1` | P3 |
| `TRAIN-1` | A `FeatureStore` over `ObjectStore` | [`mocap-train`](../crates/mocap-train/SPEC.md) | `DATA-5` | P3 |
| `TRAIN-2` | Pose metrics and a Live gap over them | [`mocap-train`](../crates/mocap-train/SPEC.md) | `BURN-5` | P3 |
| `TRAIN-4` | The MLflow question closed | [`mocap-train`](../crates/mocap-train/SPEC.md) | — | P3 |
| `IO-1` | Container integrity | [`mocap-io`](../crates/mocap-io/SPEC.md) | — | P2 |
| `IO-2` | The unreferenced skin | [`mocap-io`](../crates/mocap-io/SPEC.md) | — | P2 |
| `IO-3` | An FBX writer | [`mocap-io`](../crates/mocap-io/SPEC.md) | decision | P4 |
| `IO-4` | A tested engine importer | [`mocap-io`](../crates/mocap-io/SPEC.md) | decision, engine | P4 |
| `DMN-4` | The engine output | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `IO-2` | P2 |
| `DMN-2` | `RefusalKind` populated | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `CORE-1` | P3 |
| `DMN-1` | A `GpuProbe` seam | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | — | P3 |
| `DMN-5` | Budget enforcement tested against pressure | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `DMN-1` | P3 |
| `DMN-6` | Plumb the camera to the style stage (`STY-1` is inert without it) | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `STY-1` | P3 |


| `CORE-6` | `protocol::Style` gains optional camera geometry (a named camera cannot describe a Blender scene camera) | [`mocap-core`](../crates/mocap-core/SPEC.md) | `DMN-6` | P3 |
| `IO-5` | `clip_glb` binds the placeholder through the canonical table, stale for a target rig | [`mocap-io`](../crates/mocap-io/SPEC.md) | `CLI-3` | P3 |
| `RET-8` | `conformance` ignores the rig's new channel-support verdict; plus a stale 5.2.3 claim | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | `RIG-4` | P3 |
| `RET-9` | The `angle_to` noise floor is misstated as 7e-4; measured, a true 1e-4 reads exactly 0 | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | `CORE-7` | P3 |
| `CORE-7` | A bake cannot ask for reduced keys (`Curve`/`ReduceOptions` must move here) | [`mocap-core`](../crates/mocap-core/SPEC.md) | `ADD-3` | P3 |
| `CORE-8` | Nothing describes the session's rig, so clients mirror the joint grouping | [`mocap-core`](../crates/mocap-core/SPEC.md) | `ADD-3` | P3 |

| `STY-6` | Two camera seams, one dead (`StyleParams::camera` is read by nobody) | [`mocap-style`](../crates/mocap-style/SPEC.md) | `DMN-6` | P3 |
| `DMN-8` | No session can retarget onto a character; `RetargetStage` is in no shipped factory | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `DMN-7` | P3 |
| `DMN-14` | Nothing reads `Style::view`, so a client sending camera geometry is still abstained on | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `CORE-6`, `STY-6` | P3 |
| `DMN-15` | Decide whether Live takes the IK re-apply: re-measured at 4.52 ms p50, and `DMN-17` has removed the guardless-solve objection, so what is left is the 60 Hz p95 | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `DMN-11`, `DEC-11` | P3 |
| `DMN-12` | Resolve a session-supplied target character; refusal carries the conformance report | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `CORE-10` | P3 |
| `DMN-13` | Answer `DescribeRig` from the session rig and advertise the capability | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | `CORE-8` | P3 |
| `RET-10` | Call `Rig::reindex` in `target::build` and delete the stale-index workarounds it made unnecessary | [`mocap-retarget`](../crates/mocap-retarget/SPEC.md) | `RIG-9` | P3 |

| `CLI-4` | A timing race in `record`'s own test (23 of 24 frames under load) | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | — | P3 |
| `CLI-5` | **There is no daemon binary**: no `serve` subcommand, so nothing starts a daemon a client can connect to | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | `ADD-5` | P3 |
| `CLI-7` | No clean way to stop a daemon: nothing sends `Shutdown` and SIGTERM is unhandled — **needs a dependency decision** | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | `CLI-5` | P3 |
| `ADD-10` | The addon's UI maps bones against the canonical name list, so a connected session's own rig is not what the panel, the applier or the bake writer index by | [blender addon](../addons/blender/SPEC.md) | `ADD-6` | P4 |
| `PHY-8` | Action parameterisation: `normalise`/`denormalise` non-injective at the shoulders (D4's surviving half) | [`mocap-physics`](../crates/mocap-physics/SPEC.md) | `RIG-2` | P3 |
| `DMN-3` | The process model and runtime decided | [`mocap-daemon`](../crates/mocap-daemon/SPEC.md) | DEC-9 | P3 |
| `CLI-3` | `mocap bake` | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | G2 | P2 |
| `CLI-1` | `export --mode live` | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | `BURN-1`, `TRAIN-3` | P3 |
| `CLI-2` | `bench` reading a real probe | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | a real probe, GPU, DEC-11 | P3/P4 |
| `ADD-2` | The UI's two blocked remainders: a proportion fit (needs `CORE-12`'s rest geometry) and the Physical Body overlay (needs a stream that carries a simulated body) | [blender addon](../addons/blender/SPEC.md) | `CORE-12`, a body-state stream | P4 |
| `ADD-11` | The addon sends its scene camera as a *name*; `Style::view` has been sendable since `CORE-6`/`DMN-14` and `protocol.style` has no `view` argument | [blender addon](../addons/blender/SPEC.md) | — | P3 |
| `IO-7` | No glTF **reader** exists, so a skin's bone rolls and true tails cannot be imported; the BVH route loses 5 of 55 bone frames | [`mocap-io`](../crates/mocap-io/SPEC.md) | — | P4 |
| `CORE-13` | `SessionOptions::target` carries a diff, so an *imported* armature cannot reach a session however well the CLI can bake one | [mocap-core](../crates/mocap-core/SPEC.md) | `IO-6` (landed) | P4 |
| `CLI-10` | `--target` reaches no importer options, so a Z-up or non-metre armature file imports with the defaults | [`mocap-cli`](../crates/mocap-cli/SPEC.md) | — | P3 |
| `VIS-10` | `mocap-vision` declares no bin count for the coordinate-classification head, though every other shape there is declared and eagerly validated | [`mocap-vision`](../crates/mocap-vision/SPEC.md) | — | P3 |
| `ADD-6` | Which bones are keyed | [blender addon](../addons/blender/SPEC.md) | decision | P2 |
| `ADD-4` | Packaging | [blender addon](../addons/blender/SPEC.md) | — | P3 |
| `ADD-5` | Launching the daemon as a subprocess | [blender addon](../addons/blender/SPEC.md) | capture system | P3/P4 |

## Open questions

- Is the slice's target rig a hand-written foreign rig description, or one exported from a real
  Blender character? The second is a better test and needs a character asset in the repo.
- Does P3's Track F need a synthetic *renderer* (silhouettes, occlusion) to be worth more than
  projected points, or is point projection with injected noise enough to settle fusion?
- Should P0's decisions be taken as one change or one per defect? One per defect keeps the
  re-measurements attributable, at the cost of eleven small commits.
