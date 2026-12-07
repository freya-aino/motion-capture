# mocap-cli

Status: implemented · Owner: freya · Last revised: 2026-12-07

Developer CLI over all crates: `train`, `eval`, `export`, `serve`, `record`, `replay`, `bake`, `rollout`, `bench` (including `bench --mode live`, the budget benchmark), `gate`, `check-config`. Subcommands land with their milestones ([roadmap](../../docs/roadmap.md)). No logic beyond argument parsing and wiring; training behaviour is specified in [mocap-train](../mocap-train/SPEC.md) and [mocap-burn](../mocap-burn/SPEC.md), Take handling in [mocap-io](../mocap-io/SPEC.md), session handling in [mocap-daemon](../mocap-daemon/SPEC.md).

All subcommands are declared from the start, so each one lands by filling in a handler rather than by restructuring argument parsing. A request whose prerequisite has not arrived exits `3` and names the case; today the only such request is an export of a model nothing could fold (see *Export fusion* below).

## What has landed

| Subcommand | State |
| --- | --- |
| `check-config` | Loads and validates a config TOML. |
| `train`, `eval` | Face-box detector training and validation metrics (M1). |
| `export` | Writes an inference artefact: a folded, optionally quantised one for `--mode live`, the training state for `--mode transfer` (see *Export fusion* below). |
| `serve` | Runs the daemon until it is shut down (see *Where the daemon comes from* below). |
| `record` | Records a daemon session to a Take. |
| `replay` | Replays a Take through the pipeline; with `--out`, records the result. |
| `bake` | The vertical slice as one command: a Take to a glTF clip on a named target character (see *Baking a Take onto a character* below). |
| `rollout` | Exports an RL rollout as a Take, with its per-frame debug records, so `bake` can turn it into a glTF (see *Exporting a rollout* below). |
| `bench` | CPU-side budget benchmark; the GPU figures need a labelled runner (see *What `bench` can measure* below). |
| `gate` | Assembles the full Live gate from the three metric crates and the budget benchmark. Its verdict is **undecided** and cannot be anything else today (see *The Live gate, assembled* below). |

## Baking a Take onto a character

`mocap bake <take> --target <rig.toml> --out <out.glb> [--style <s>]` runs the whole slice of the [integration plan](../../docs/integration-plan.md) on one input: Take import, canonical solve, style, physics alignment, post-processing, retarget-out, glTF. `--style` is the temperature and defaults to **0**, which is physical realism and the regression baseline; styling is always asked for.

**The daemon supplies the first three stages.** A Take *is* a source, so `bake` starts a daemon in-process on a loopback port of the kernel's choosing, exactly as `replay` and `bench` do, creates a Transfer session on the Take and reads the pose stream; `--style` reaches the style stack over the protocol (`SetStyle`), which the daemon rejects outside `[0, 1]` and this crate refuses before a daemon exists. Which stages that session runs is `DaemonConfig::stages`' business and nothing here assumes it — the shipped factory builds pass-through extraction, the canonical solve behind the procedural style stack **wrapped in `DMN-11`'s post-processing pass**, an identity retarget and the engine resampler — the post pass is the omission that left this crate's `unstyled` bake fixture stale and cost a bitwise comparison ([mocap-daemon](../mocap-daemon/SPEC.md)'s `default_stages`, which styles since `DMN-7`). That the session a client gets really styles is *observed* rather than assumed: a bake at `s = 1` differs from one through an explicitly unstyled mapper, asserted at the command level.

**The rest is this crate's wiring**, in the plan's order: the physics alignment (`mocap_physics::KinematicBackend` stepped under `mocap-rl`'s oracle action, with the reference grounded through the workspace's one definition of grounded), then `mocap_retarget::Pipeline`, which *is* post-processing followed by retarget-out, then `mocap_io::gltf`. Face weights and deformation channels are carried across the physics stage from the solved frame, because neither is simulated and `BodyState::to_pose` carries neither.

**The target is a rig description** (`--target`): a TOML saying how the character differs from the Canonical Rig — its name, the bones it does not have, the extra undriven ones it does, its per-group proportions, its bone names and, optionally, an explicit mapping instead of `mocap_retarget::automap`. It is derived from `Rig::canonical()` because **nothing in this workspace imports an armature**: `mocap-io` reads motion, and `mocap_rig::Rig::from_toml` accepts only the canonical bone list in order. A character whose differences the format cannot express cannot be baked onto today; importing an armature is `mocap-io`'s work, not this crate's. The test character is a foreign one in every way that matters — Mixamo naming, no `upper_chest`, no toes, an extra undriven neck segment, 0.85x arms and 1.15x legs — so the bake exercises the hub rather than the identity case.

```toml
schema = 1
name = "foreign"
drop = ["upper_chest", "toe_l", "toe_r"]   # bones the character does not have

[[insert]]                                  # an extra, undriven segment
name = "neck_twist"
above = "head"

[proportions]
scale = 1.0
group = { arm = 0.85, leg = 1.15 }

[names]                                     # target bone names, canonical bone -> character
pelvis = "mixamorig:Hips"
# ... one line per bone; anything unlisted keeps its canonical name

[mapping]                                   # optional; empty means automap
```

One wart, and it is `mocap-io`'s rather than this crate's: the glTF writer binds its placeholder mesh to the bone it finds by resolving `head` through `Rig::index`, which is the *canonical* lookup table, so for a target whose `head` has moved to another index the bind names whichever bone sits at the canonical one. It is right for the character above (its `head` happens to land back on index 5) and it affects only the 1 mm placeholder triangle, never a bone curve.

**What it reports.** Frames in, out and dropped; the track baked and how many the stream carried; frames written; the target's name with how many of its bones the retarget drives; the keyframes the reduction *would* keep per layer against the dense sample count (measured, not applied — the `.glb` carries every frame and the layer split is the Blender addon's); and, on every run, what the bake does not prove.

**What is refused.** Exit `1`, because the request is wrong: a `--style` outside `[0, 1]`; a target description this build cannot read (unknown schema, unknown key, a bone that is not there, a non-positive proportion); and a **non-conformant target**, whose message is [mocap-retarget](../mocap-retarget/SPEC.md)'s own conformance report rather than a paraphrase of it. Nothing is written in any of those cases. There is no exit `3` case: every prerequisite a bake needs landed with P1, so there is nothing to declare unavailable.

**Measured determinism.** Two bakes of one Take are **byte-identical `.glb` files**, asserted. `--style 0` is byte-identical to the same chain with the style stage taken out and nothing else changed, asserted end to end at the command level rather than per crate — which is where this workspace's hardest contract has to hold, since [mocap-style](../mocap-style/SPEC.md) and [mocap-daemon](../mocap-daemon/SPEC.md) assert it per operator and per stage. The written file is checked against `mocap-io`'s own structural rules (aligned chunks, views inside the buffer, a skin over `root` and every bone, every channel targeting a node that exists, one time per frame), and against a **real consumer**: Blender imports the bake and rebuilds the target character's bones and animation, skipping cleanly when Blender is absent (`MOCAP_BLENDER`, as [mocap-io](../mocap-io/SPEC.md)'s `blender_gltf.rs` does).

**What a bake does not prove.** It proves formats, conventions, seams and determinism, and that is all. It proves **nothing about extraction**: there is no model, and no camera has ever fed this workspace. **Nothing about dynamics**: the physics stage is `KinematicBackend`, a behavioural stand-in with no articulated-body inertia and no constraint solver, driven by the oracle action rather than a trained policy. **Nothing about the Live budget**: no GPU figure exists here, so that verdict is *undecided* (see *What `bench` can measure*). **Nothing about motion quality.** A user who runs `mocap bake` has a wired pipeline and a file a consumer accepts, not motion capture — the command says so on every successful run, not only in this spec.

## Exporting a rollout

`mocap rollout --out <path.take> [--clip stand|walk|run|crouch] [--steps <n>] [--debug <path.json>] [--replay]` runs `mocap-rl`'s evaluation harness and writes what the body did as a Take (`RL-7`), so `mocap bake` turns the physics stage's own output into a glTF and a consumer can look at it.

**Why a subcommand rather than a flag on `eval`.** `eval` reports validation metrics for a `mocap-train` *run specification* — a supervised run, a checkpoint, a dataset. An RL rollout shares none of that, and an `--export` on `eval` would have one subcommand mean two unrelated things.

**What is written.** An ordinary Transfer Take: world-space canonical body observations, one subject per environment numbered `env + 1`, one frame per control step, timestamps at the clip's own rate. The frames are `mocap-rl`'s (`mocap_rl::export`), which does not depend on `mocap-io`; this crate owns the writing, as it owns the baking. Every frame also carries the per-frame debug numbers in its metadata under `rl.<env>.<name>` — the reward's nine error terms, the reward, the tracking error, the root drift, the clip frame and, on a step that ended an episode, the reason. `--debug` writes the same records as JSON as well; the metadata copy is the one that cannot come apart from the poses. A step that ended an episode has a record and no subject, because the vectorised environment has already reset past the state that ended it, so the command reports frames and *poses with a body* separately.

**`--steps` and `--replay`.** The default step count is the clip's own length. `--replay` takes the controller-free kinematic path, where the body *is* the clip; it has no step budget of its own, so `--steps` is honoured there by shortening the clip.

**What a rollout export proves.** That the harness's output reaches a file a consumer reads. Nothing else: there is no trained policy in this workspace, so the controller is the **zero action**; the backend is `KinematicBackend`, which has no articulated-body inertia and no constraint solver; and the reference is a procedural clip rather than motion capture. The command prints that on every run, as `bake` does.

## Where the daemon comes from

**`mocap serve [--socket <path>] [--tcp <addr>]` is the daemon.** Before it there was none: `mocap-daemon` is a library, and the only daemons this workspace ever started were in-process ones on a loopback port of the kernel's choosing, which no other process can find (`ADD-5` found this). `serve` runs one until it is shut down, and it is **wiring, not policy** — every decision it looks like it is making is [mocap-daemon](../mocap-daemon/SPEC.md)'s: the default socket is `DaemonConfig::default_socket` (`$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir), the default TCP listener is loopback on the published `DEFAULT_TCP_PORT` (9510, part of the protocol contract so that a client with no way to be told a port defaults to the same one), non-loopback addresses are **refused** because remote daemons are out of scope, and the stages a session runs are `DaemonConfig::stages`' — the shipped factory, which styles (`DMN-7`). A run that names neither listener gets the per-user socket; `--tcp` alone means TCP alone, because also opening the per-user socket unasked would collide with a daemon already holding it.

**Shutdown.** `Daemon::wait` returns on the protocol's `Shutdown`, closes the sessions and removes the socket file, so the socket does not outlive the process — asserted, from a separate process. A **signal** is the one case it does not cover: this crate has no signal handling and will not take a dependency for one, so a daemon killed with Ctrl-C leaves its socket behind. The next daemon's bind clears a stale socket itself, and `serve` says both things on startup rather than leaving a reader to find out. Two consequences worth stating rather than discovering: **no subcommand sends `Shutdown`** — a protocol client does, and `record`/`replay` never do — and the addon's *Stop daemon* is `SIGTERM` followed by `SIGKILL`, so the addon's own stop path is the signal path and does leave the socket file behind. Observed, both of them: a served daemon terminated with `SIGTERM` leaves `/run/user/1000/mocap.sock` in place, and the next `mocap serve` binds over it and records a Take through it regardless. It also says, on every run, that nothing here pushes frames into the daemon: camera capture is external, so a Push session sits idle and a Take source is the only source that exists here.

**What an addon user configures.** `mocap` is a multi-command binary, so the Blender addon's `MocapPreferences.daemon_path` points at the **`mocap` binary itself** and its `daemon_args` is `serve`; the addon appends `--socket <path>` after those arguments, so the command it runs is `mocap serve --socket <path>`, which is exactly the shape above. Nothing has yet run that way — the addon's launch test is still the shell script, and this crate does not own that test ([the addon](../../addons/blender/SPEC.md)).

**What it is tested against.** The claim cannot be tested in process, so it is not: `tests/serve.rs` drives the real binary. A daemon in one process, `mocap record --from` in a second recording all 24 frames of a Take through it, a protocol client in a third listing its sessions and shutting it down, then the exit status and the absence of the socket file. `mocap replay --socket` attaching to the same served daemon is asserted the same way, and a non-loopback `--tcp` is asserted to exit non-zero, name the flag, and create no socket.

`record` **attaches** to a running daemon (`--socket`, default the per-user socket) and never starts one. The frames it records are pushed into that daemon by the external capture system, so a daemon started by `record` would have nobody pushing to it and would record an empty Take. A Push source has no end of its own, so `--frames` or `--seconds` is required; `--from <take>` records a Take source instead, which ends by itself.

**When a recording ends.** A source reaching its end means the *reader* is done, not the pipeline: frames already read are still in flight, and the recorder is fed as the processing thread reaches them. So `record` drains before it stops the recording, on the session's frame counts (`frames_out + dropped >= frames_in`, bounded by lack of progress rather than by a clock) — the same wait `replay` ends on. It does that only for the source's own end: a `--frames` or `--seconds` limit stops a recording deliberately early, and the frames that never got recorded are the point rather than a loss. Before this, `record` stopped the recording the moment the source reported finished, and the daemon's own five-second wait for its input queue was all that covered the difference: its test recorded 23 of 24 frames under concurrent builds and 24 of 24 idle. `record_waits_for_the_pipeline_rather_than_a_clock` now makes that deterministic rather than a matter of load — a mapper that sleeps a second per frame behind a queue deep enough to hold the whole Take, so the backlog outlives the daemon's five seconds; without the drain it records 5 of 8 frames. Demonstrated under load besides, concurrently with a from-scratch `cargo build --workspace --all-targets` on a 12-core machine: 18 runs of the `record` tests at load average ~20, then three copies of the whole suite at once (222 test runs, 74 each) at load average ~29, all green.

The same discipline applies to this crate's test fixtures. `bake`'s target description is written to a file per call rather than to one shared `foreign.toml`: the tests run in parallel threads of one process, so a second call's write truncated the file while the first call's bake was still reading it, and the bake failed with a missing `schema` field from a momentarily empty file. The directory keys on the process id and the file on a counter, as `mocap-io`'s Take fixtures do.

`replay`, `bake` and `bench` are the opposite case — the Take *is* the source — so they start a daemon **in-process**, on a loopback port of the kernel's choosing. `replay --socket` attaches to a running one instead. `bench` always runs its own, in this process, so that its CPU figure measures the pipeline rather than some other process's share of the machine.

## Replaying a Take identically

`mocap replay <take> --out <out>` reproduces the Take: every frame's observations are identical, and a Transfer session drops nothing. This is the M3 exit criterion, asserted at the CLI level; [mocap-daemon](../mocap-daemon/SPEC.md)'s suite asserts the same thing at the socket level, and the two agree.

## Export fusion

`mocap export` builds `ExportMeta` from the run spec, loads the checkpoint, and writes the envelope that [mocap-train](../mocap-train/SPEC.md) defines. This crate is the only one that may depend on both `mocap-train` and `mocap-burn`, which is why the folding seam is here: `mocap-train` must never name `burn`, so the payload cannot be produced there.

The two modes differ in what the payload is.

- **`--mode live` folds.** The payload is `BurnTrainer::export_weights()` ([mocap-burn](../mocap-burn/SPEC.md)'s `fold`): the re-parameterised, inference-only parameter set, serialised through `mocap_nn::checkpoint`'s section framing. The artefact is written `fused = true`, and that claim is read off the fold — how many tensors folding actually re-parameterised — rather than off the mode that was asked for.
- **`--mode transfer` does not fold.** Its payload is the checkpoint's state round-tripped through the training backend, because `TrainBackend` offers nothing else and a Transfer artefact is not required to be fused. It is written `fused = false, precision = f32`, which is what it is.

**Precision is a flag.** `--precision f32|f16|int8`, default `f32`. A flag rather than a run-spec field because the dtype is a property of the artefact being asked for and not of the run that produced it: the same checkpoint exports at all three, and the default is the one that costs nothing. It is honoured by construction and then *verified* — the payload is read back and its own manifest's dtype compared against the header about to be written — so a header saying `precision = int8` means the payload is int8 or there is no file.

**The deviations the command inherits.** [mocap-burn](../mocap-burn/SPEC.md) measures, on a detector three steps into training, over all four refinement stages of a fixed input whose outputs peak at 0.978, worst absolute deviations from its own unfolded f32 model of **1.1920929e-7** (folded f32), **2.2989511e-4** (f16 weights) and **8.848846e-3** (int8 weights). Those are that crate's measurements, cited here because they are what a `--precision` choice buys: they say how far a quantised artefact's output moves from this workspace's f32 output, and nothing about whether any of it is accurate.

**What is refused.** Exit `1`, because the request is wrong:
- `--lookahead` on a Transfer export, which sees the whole clip and has no frame-wise lookahead to declare (unchanged, and `Export::validate` enforces the same rule);
- `--precision f16` or `--precision int8` on a Transfer export, naming the precision: nothing on that path folds or quantises, so the label would not describe the payload.

Exit `3`, because the artefact cannot be produced: a Live export of a model folding could not re-parameterise at all, which would make `fused = true` a claim nothing did. No model this crate can train reaches it today — the detector's head carries `ConvBlock`s of its own, which fold, even behind a ConvNeXt backbone that folds nothing (`every_backbone_this_crate_exports_has_something_to_fold`) — and it stays because the `fused` claim is a measurement rather than an assumption, with `mocap-burn`'s `nothing_in_convnext_folds` pinning the case it guards. **Removed**: the blanket `--mode live` exit `3`, which named `BurnTrainer::export_weights()` as what would bring it. It has.

**What is still untrue of a Live artefact.** **No folded model has ever run on a GPU or in an engine**: there is the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)` here, every number above was measured on `flex`, and nothing has loaded one of these artefacts into an inference runtime. int8 is **weight-only** — activations stay f32, because `export` does not run [mocap-burn](../mocap-burn/SPEC.md)'s calibration pass, which exists now and would need a fixed batch from the run's own data (`BURN-8`). The deviations are against this workspace's own f32 output, not against a reference implementation. And the end-to-end path is asserted from the payload up: the tests build a trainer directly, fold it, write the envelope to a file and read it back at each precision, because `export` itself needs a dataset and a checkpoint that [no corpus is here to provide](../mocap-train/SPEC.md).

## What `bench` can measure

[docs/modes.md](../../docs/modes.md) defines the budget benchmark as running a reference Take at camera rate and reporting GPU/CPU/VRAM use, p50/p99 frame time and end-to-end latency per backend, and splits the gate: "CI gate on the CPU-side parts; GPU parts run on a labelled runner." This crate implements the CPU-side parts and refuses to invent the rest.

**Measured here.** Frame-time percentiles (nearest-rank, so every figure is a value some frame actually took); end-to-end latency from the daemon's own per-frame stamp; throughput against the camera rate; frames dropped; this process's CPU use as a fraction of all cores.

Frame time is only comparable to the frame budget when it is *service time*. An unpaced run's output intervals are service time. A camera-paced run's are the camera period, so its frame time comes from the Live governor's own stage timing instead, and when no governor report arrived (it reports about once a second, so a very short Take gets none) the frame time is reported as **not measured** rather than being compared to the budget regardless. `--mode live` is always camera-paced whatever `--realtime` says: a Live session fed faster than it solves drops the oldest frames by design, so an unpaced Live run measures the drop policy, not the pipeline.

**Not measured here.** GPU utilisation and VRAM come from a `GpuProbe`, which the daemon's CPU reference pipeline does not provide; and on a machine with no Vulkan ICD the wgpu backend cannot be instantiated at all, so there is nothing to probe. Those figures are reported as *not measured*, never as zero, and the backend label never claims a GPU measurement that a build flag alone would not justify. A Live verdict needs **every** cap respected *and* every figure measured: a missing GPU figure makes the benchmark **undecided**, not a pass. Getting a decided Live verdict needs a machine labelled as the reference one, and [docs/modes.md](../../docs/modes.md) still lists confirming that machine — and whether the 20 % cap applies to GPU and CPU both — as open questions.

The benchmark's report, including the budget verdict, is a pure function of the samples, so its tests inject measurements and assert structure (percentiles ordered, caps named, unmeasured figures named) rather than durations. Nothing in this crate's tests asserts a wall-clock number: that would test the machine's load.

## The Live gate, assembled

[docs/modes.md](../../docs/modes.md) gates Live on "OKS-AP, tracking error, foot skate per tier" plus the resource budget, and **no metric crate can assemble that.** `TRAIN-2` established that only OKS-AP of the three can live in [mocap-train](../mocap-train/SPEC.md): tracking error is temporal over an identity's trajectory and is [mocap-rl](../mocap-rl/SPEC.md)'s, foot skate is a solved skeleton's contacts in [mocap-physics](../mocap-physics/SPEC.md)' ground model, and the dependency rule forbids `mocap-train` from naming either — a reimplementation would be a second definition of another crate's metric. This crate is the only one that may depend on all of them, so `mocap gate <take>` assembles it, and it is *only* an assembly: every number is read from the crate that defines it.

| Metric | Defined in | Read from |
| --- | --- | --- |
| OKS-AP | `mocap_train::gap` | `LivePoseGap::gap()` |
| tracking error | `mocap_rl::metrics` | `Evaluation::tracking_error` |
| foot skate | `mocap_physics::metrics` | `Evaluation::foot_skate`, which `mocap-rl`'s evaluator fills with `mocap_physics::metrics::foot_skate` — asserted here by measuring the same clip twice, once through the evaluation and once through the defining function, and requiring the two to be equal |
| the resource caps | `mocap bench` | the budget benchmark's own verdict, in its own words |

**Shape.** Per tier — the tiers are the daemon's own quality ladder (`DaemonConfig::tiers`), one today — three metrics, each carrying the module that defines it, a gap **signed so that positive means Live is worse** whichever direction the underlying metric runs in, and, when there is no gap, *what is absent*. The assembly is a pure function of the evidence, as `bench`'s report is of its samples, so the decision is tested on injected measurements rather than on a run. A measured gap decides nothing on its own: the rule is "a change that **widens** the gap fails", so each gap is compared against the one a previous revision recorded, and nothing in this workspace records one.

**No Live verdict is decidable here, and will not be until four things land elsewhere.** That is the plain statement this section exists to make: there are no model tiers, no trained policy, no device figure and no machine confirmed as the reference one, so the gate this workspace can run today is *undecided* and anything calling it a pass would be wrong.

**It cannot pass, and does not pretend to.** Four inputs are missing and none of them is this crate's to supply: no model tiers to compare (`BURN-5`, `VIS-7` — there is no Live student and no Transfer teacher), no trained policy, so there is no Live trajectory to take a tracking error or a contact slide over, no GPU figure (`DEC-11`, and no machine labelled as the reference one), and no recorded baseline gap. So the verdict is **undecided** — the same rule `bench` already follows: a missing figure is reported as *not measured*, never as zero, and a pass needs every metric measured *and* nothing breached. A definite breach (a widened gap, an exceeded cap) outranks the missing inputs and reads *fail*, with the missing ones still listed beside it. That `Pass` is unreachable while anything is absent is asserted twice over: on injected evidence that is complete, where dropping any single input turns the pass into *undecided*, and on what this workspace can actually produce, where it is *undecided* and the three metrics are all unmeasured.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `CLI-8` | **`mocap rollout --clip` reaches four of nine clips.** `ClipKind` exposes `stand`, `walk`, `run` and `crouch`; `sway`, `step_in_place`, `turn`, `jump` and the `sit` that `RL-9` added are unreachable from the CLI, so the one command that turns a policy rollout into something a human can look at cannot be pointed at most of the skill set. Found by `RL-9`. | Every clip `mocap_rl::clips` generates is namable, with the clip-specific parameters each one takes (`flexion` for `sit`, `depth` for `crouch` and `jump`) reachable or explicitly defaulted, and the mapping asserted against `clips::all()` so a clip added there cannot be silently unreachable here. | `RL-9` | P3 |
| `CLI-9` | **`mocap export --precision int8` writes an uncalibrated artefact.** `BURN-1` landed the calibration pass in `mocap-burn` — one pass over a fixed batch producing a per-activation range for each of the detector's 59 sites — but this command does not run it, so the artefact it writes still has f32 activations and is int8 in its weights only. The wiring is CLI work, not `mocap-burn`'s: it needs a fixed batch drawn from the run's own data and a rule for what to do when the run spec names none. Filed here rather than against `mocap-burn`, where `BURN-1` first recorded it, because every open question in it is about this command's inputs. | `mocap export --precision int8` writes an artefact whose manifest carries the 59 activation scales, calibrated on a batch the run spec names, and **refuses** rather than silently writing an uncalibrated one. | `BURN-1` | P3 |
| `CLI-7` | **A daemon cannot be stopped cleanly from outside the protocol — and the stale socket it leaves is worse than it looks.** `ADD-7` measured the consequence: the addon's readiness check is *the socket file exists*, which a stale file already satisfies, so after a SIGTERM stop **the next launch is reported ready before the new daemon has bound** and an immediate connect is refused. The mitigation (the next bind clears a stale socket) holds only on a retry. A connect probe for Unix sockets — which the addon already does for TCP via `tcp_ready` — is the fix on that side, independently of the signal question. `serve` handles the protocol's `Shutdown` (closing sessions and removing the socket) but **no subcommand sends it**, and Ctrl-C/SIGTERM are not handled, so a signalled daemon leaves its socket file behind. That matters because the Blender addon's *Stop daemon* is exactly `SIGTERM` then `SIGKILL` (`addons/blender/mocap_blender/daemon.py`), i.e. the addon's only stop path is the unhandled one — mitigated solely by the next bind clearing a stale socket. Found by `CLI-5`. | Either a subcommand that sends `Shutdown` (`mocap serve --stop`, or a `shutdown` command), or signal handling so SIGTERM runs the same cleanup. **Signal handling needs a dependency** (`libc`/`signal-hook`), which the no-new-dependencies rule this workspace has worked under forbids — so this is an owner decision, not a coding task. | `CLI-5` | P3 |
| `CLI-2` | **`bench` reading a real probe.** The GPU and VRAM figures are *not measured*, which correctly makes the Live verdict *undecided*. | With `DMN-1`'s probe present, the figures are measured and the verdict becomes decidable; the rule that a missing figure means *undecided* rather than a pass does not change. | `DMN-1`, GPU, DEC-11 | P3/P4 |
