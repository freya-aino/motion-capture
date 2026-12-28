# mocap-daemon

Status: implemented (CPU reference pipeline) · Owner: freya · Last revised: 2026-12-28

One Rust process owning GPU contexts, models and simulation, serving a local socket (Unix domain socket / named pipe, TCP loopback option).

- Protocol: Perception Stream messages ([mocap-core](../mocap-core/README.md)) plus a control API: sessions, config, start/stop capture, recording, take loading, style (`s`, text, camera), retarget and bake requests, shutdown. Handshake exchanges schema versions and capabilities; incompatible majors are refused.
- Pipelines run as tasks connected by bounded channels: `capture → extraction → (record) → mapper → retarget → client`. Back-pressure: drop oldest in Live mode, block in Transfer mode.
- Extraction and the policy may share one wgpu device through a single submission queue owned by the daemon.
- Client: [Blender addon](../../addons/blender/SPEC.md). Process model details: [architecture](../../docs/architecture.md).

## Transports and the default port
A session is reached over a Unix domain socket (default path `$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir; `DaemonConfig::default_socket`) or over TCP restricted to loopback. Non-loopback addresses are refused, since remote daemons are an open question below.

The TCP port is published as `mocap_daemon::DEFAULT_TCP_PORT` (**9510**), with `DaemonConfig::default_tcp()` as the loopback address. It is part of the protocol contract, not a daemon detail: a client with nowhere to learn a port from — the addon's connection panel, an engine plugin — defaults to it, so the two sides do not have to guess at each other. `DaemonConfig::tcp` stays `Option<SocketAddr>`: the daemon listens on TCP only when asked to.

## An undecodable message is refused, not dropped (`DMN-16`)
A message that fails to decode is answered with `Refused`, carrying `RefusalKind::Undecodable`
and the decoder's own error, and **the connection stays open**. Before this, the decode error
came back through the connection loop's `?` and closed the socket: the daemon survived and other
connections were unaffected, but the client got no kind, no reason and no reply at all — the
diagnosis problem `CORE-1` exists to end, one layer down, and reachable from a hand-written
client (the addon's codec is hand-written) by a single spelling mistake, `"poses"` for `"Poses"`.

The loop now reads the frame with `wire::read_raw` and decodes it as a separate step, so a
decode error is a refusal and a `continue` rather than a return. The length prefix is what makes
that honest: the bad message's bytes are consumed in full before the decode is attempted, so the
next message starts where the framing says it does — the same property `CORE-7` asserts for an
unknown event. The handshake reads its first message the same way, and refuses an undecodable
`Hello` with the same kind before closing; nothing has been negotiated there, so the connection
does end, but the client is told why.

**The refusal carries no request id, and that is the answer rather than a gap.** The id is a
field *inside* the message that failed to decode, so the daemon does not have one; and
`ServerMessage::Refused` has no id field at all, so a client correlating replies by id sees a
message that is not a `Response` and does not claim to be one. The alternative —
`Response { id: 0, result: Err(..) }` — would be worse than useless: 0 is a legal request id, so
a client would match the refusal to an unrelated request and report the wrong command as having
failed. What a client needs instead is in `reason`: the decoder's error, which names the
offending variant, and the message's byte count, which is how a hand-written codec works out
which of its sends was refused.

Both halves are driven from a real client over a real socket.
`a_misspelled_variant_is_refused_and_the_connection_survives` encodes a genuine
`Subscribe { streams: [Poses] }`, changes the one byte a case error changes (CBOR writes a unit
variant as its bare name, so `"Poses"` and `"poses"` are the same length and the frame stays
well-formed), asserts the kind, asserts that `reason` contains *this build's own* decode error
rather than any particular wording, and then — the half that makes the item worth doing — sends
`Status` on the same connection and reads its `Response`, so the framing is proved still aligned
and the refusal cost one message instead of the session.
`an_undecodable_first_message_is_refused_rather_than_dropped` covers the pre-handshake path.

`RefusalKind::Undecodable` is a new variant in `mocap-core` rather than a reuse of `Other`:
`every_refusal_site_in_the_server_names_a_cause` requires each refusal site to name a cause of
its own, and `Other` is the catch-all no daemon emits deliberately. Adding a cause is not a
breaking change (an older client decodes it as `Other` with the reason intact), and the mirror in
the Blender addon, `protocol.REFUSAL_KINDS`, is held to `RefusalKind::NAMES` by the addon's own
test — so until that mirror learns the name, the addon suite fails by design rather than drifting.

## Modes and budget governor
Sessions are created with `mode = transfer|live`. Live sessions run a **budget governor**: it samples GPU/CPU/VRAM use and frame time, reserves VRAM up front for the chosen model tier (refusing a tier that does not fit), and steps the quality ladder when the 20 % cap or the frame deadline is at risk. It exposes current use and tier to clients. Transfer sessions are jobs with progress events and cancellation. See [modes](../../docs/modes.md).

### The ladder's hysteresis, as a design
`DMN-5` measured three behaviours of the ladder that nobody had chosen, and `DMN-10` is them
chosen. Every part is now a named constant in `governor`, each with a test — a controller
constant with no test is a comment — and the two that could plausibly be the other way round are
**fields** on `Governor`, so a test runs the controller both ways instead of reading a comment
about the way it does not run.

| Constant | Value | What it decides |
| --- | --- | --- |
| `DEFAULT_INTERVAL` | 1 s | The controller's sample rate, and the *only* damping in the down direction: one rung per interval, never one per frame. |
| `DEFAULT_PRESSURE_BEFORE_STEP_DOWN` | 0 s | How long pressure must last before a rung is given up. Zero by choice. |
| `DEFAULT_RECOVER_AFTER` | 5 s | Continuous headroom before a rung comes back. A step up clears the clock, so each further rung costs another five seconds. |
| `DEFAULT_RESET_RECOVERY_ON_PRESSURE` | true | Pressure inside the hold restarts it — the **ratchet**. |
| `RECOVERY_FRACTION` | 0.6 | The margin recovery asks of *every* signal, and therefore the comparison hysteresis: the band between the cap and the margin is a dead zone in which a rung is held. |
| `FRAME_TIME_WINDOW` | 600 samples | Depth of the frame-time and latency windows the p99 is taken over. |
| `FRAME_TIME_RECOVERY_SAMPLES` | 594 | Good frames needed to clear a window full of bad ones, **derived**: the p99 reads index `round(599 × 0.99) = 593`, so at most 6 samples may be over the deadline. |
| `frame_time_window_duration(rate_hz)` | 19.8 s at 30 Hz | That tail as a duration — the form the governor's other holds take. |

**Down is immediate, up is slow.** A budget is a cap and not a target: a cap already exceeded is
not a prediction, so there is nothing to confirm by waiting, and waiting would mean spending a
budget the session does not have for as long as the hold lasted. So the first evaluation that
sees pressure acts on it, and the rate limit that keeps that from being once per frame is
`interval`, which is asserted separately. The hold is a field, so the chosen zero is pinned
against a non-zero one: at three seconds the same pressure must *last* three seconds, and the
oscillating load below never steps at all.

**The ratchet is the policy, not an accident.** An oscillating load settles at the floor because
pressure inside the recovery hold throws away the headroom that had accumulated, and for a budget
that is the right way round: every rung given up is a cost paid once, whereas flapping across the
cap pays it on every interval *and* exceeds the cap on half of them. With
`reset_recovery_on_pressure` off, the same load climbs back through the oscillation — the
behaviour the default deliberately does not have, reachable and tested rather than described.

**The frame-time window is kept rather than decayed**, with its duration stated. The deadline
statistic a Live session is judged on *is* a p99 over a window; a decay would make the recovery
threshold depend on when the slow patch happened. What `DMN-10` asked for, and what landed, is
the number being named and derived: 594 frames, paced by the frame rate rather than by any of the
governor's durations, which is why it is exposed as a function of a rate — the governor is not
told the frame rate.

**VRAM is a cap in both directions** (`DMN-9`). `has_headroom` used to read CPU, GPU utilisation
and frame time and not `vram_used`, so a session sitting at exactly its VRAM cap climbed back to
full quality on the other signals — and the rung it climbed to is the one whose tier reservation
was sized against that cap. The choice recorded is the symmetric one rather than a statement that
VRAM is one-way: recovery asks VRAM for the same `RECOVERY_FRACTION` margin as everything else.
Sitting *at* the cap is still not a violation — the cap is inclusive, as tier reservation asserts
— but it is not headroom either, so the rung is held. An **unmeasured** figure stays no evidence
either way, and so does a used figure with no total, because the cap is a fraction of the total:
the probe seam's rule is unchanged, and VRAM does not become a cap by being unknown.

### The GPU probe
`governor::GpuProbe` is the seam the governor reads a device through: **this process's GPU utilisation, the VRAM used
by this process, and the device's total VRAM**, and nothing else — because nothing else is decided
on. `Governor::evaluate` compares utilisation against `LiveBudget::gpu_util` and the used VRAM
against `LiveBudget::vram_bytes(total)`, which is a *fraction*, so the cap exists only once the
total is known; and `reserve_tier` needs the total on its own, before a session has used any VRAM,
to refuse a tier that does not fit.

**Every figure is `Option`, and `None` means unmeasured rather than zero.** That is the whole
point of the seam rather than a convenience: `mocap bench` reports an unmeasured figure as *not
measured* and makes the Live verdict **undecided** instead of a pass
([mocap-cli](../mocap-cli/SPEC.md)), and a probe answering `Some(0.0)` would turn an unmeasured
cap into a satisfied one. `governor::NoGpu` — the daemon's default (`DaemonConfig::gpu`) and the
CPU reference pipeline's probe — reports unmeasured on all three, which is asserted in both
directions: `None`, and *not* `Some(0)`. The governor then has no opinion either way: with `NoGpu`
the status carries no GPU numbers at all, `over_budget` is false because nothing was measured
rather than because a cap was met, and no tier can be refused for not fitting a cap derived from
an unknown total.

**A real probe is one implementation of this**, swapped in at `DaemonConfig::gpu` with nothing
else changing, and since `CLI-2` one exists: `gpu::LinuxGpu`, which reads Linux DRM counters from
sysfs and procfs and has no dependency. The *total* cannot be taken from `mocap-nn`'s
`smoke::DeviceFacts` ([mocap-nn](../mocap-nn/README.md), `NN-2`): its limits are the adapter's
advertised maxima — `max_buffer_size` is not a device's memory — and it says so itself. Where no
API answers, a probe must report `None` rather than the closest number to hand.

**The kernel publishes two things, and they are measurements of two different things.**
`LinuxGpu` keeps them apart, and only one of them is on the seam.

| Figure | Read from | What it is a measurement of | On the seam |
| --- | --- | --- | --- |
| utilisation | `/proc/self/fdinfo/*`, `drm-engine-*` (cumulative ns) | **this process**: the busiest engine's time on this process's DRM clients between two readings, over the wall time between them | `utilisation()` |
| VRAM used | `/proc/self/fdinfo/*`, `drm-resident-vram` (`drm-memory-vram` on an older amdgpu) | **this process**: VRAM resident for this process's DRM clients, each client once however many fds hold it. A buffer shared between two of its own clients is counted in both, so an upper bound | `vram_used()` |
| VRAM total | `<card>/device/mem_info_vram_total` | **the device**: a fact about the card, nobody's share of it | `vram_total()` |
| device busy, device VRAM used | `<card>/device/gpu_busy_percent`, `mem_info_vram_used` | **the device, every process on it** — the compositor, a browser, a game | **no**: `LinuxGpu::device_load()`, a `DeviceLoad` |

The whole-device figures are off the seam on purpose. The caps are on what the daemon costs, and
a governor fed `gpu_busy_percent` would walk a session down the ladder — and, with the ratchet,
keep it at the floor — because another program is using the card, which is the situation Live
exists for. They are reported by `mocap bench` as context ([mocap-cli](../mocap-cli/SPEC.md)) and
decided on by nothing. The two sysfs counters named are **amdgpu's**; a card whose driver does not
publish one reads unmeasured for that figure and is still read for the others.

**A process with no DRM client reads unmeasured, not zero.** There is no fdinfo entry to read, so
`utilisation()` and `vram_used()` answer `None`. That is this daemon today — its stages are
CPU-side and open no device — so on the shipped pipeline the real probe measures the device's
total and nothing about the process, and the governor still has no GPU opinion. The alternative,
answering zero because a process with no client uses none of the card, is a true statement about
a pipeline with no GPU stage and would read as a satisfied GPU cap; it is refused for the reason
the seam exists. The only zero this probe answers is one the kernel reported for a client that
exists. The first `utilisation()` is a baseline and answers `None`, as `CpuProbe`'s first sample
does; and a client that has never run anything has no `drm-engine-*` line at all — observed on
this machine, where a freshly opened render node reads one client, 12288 bytes resident and no
engine — so its utilisation is unmeasured until it has one, and its first work is then counted
from zero. A file that is absent, unreadable or not a number is unmeasured; so is a `gpu_busy_percent`
above 100, and so is a **total of zero**, which no device has and which would make the cap a cap
of nothing.

**Which card.** `LinuxGpu::discover` reads the card this process already holds a DRM client on,
because that is where its work runs; with no client anywhere, the card with the most VRAM — the
discrete card rather than the integrated one — and `describe()` says which rule chose it. The
second rule is a guess about where work *would* run, labelled as one; `LinuxGpu::at` names a card
outright. The choice is made when the probe is built, and the daemon builds one per session.

**Where it is wired.** `DaemonConfig::new` still defaults to `NoGpu`, deliberately: the library's
behaviour, and every test of it, then does not depend on the machine. The two commands that run a
daemon for somebody set the real probe — `mocap serve` and `mocap bench`
([mocap-cli](../mocap-cli/SPEC.md)).

`governor::ScriptedGpu` is the probe's test counterpart, and a handle as much as a probe: one
clone goes to the governor and the other writes the next `GpuSample`, so a session's worth of load
is a profile the test walks rather than a governor rebuilt per sample. Both of the governor's reads
within one evaluation see the same sample, as they would of a device.

#### What this does not establish
**No GPU workload of this daemon has ever been measured.** A real probe now reads a real card:
on this development machine (2026-12-28) `LinuxGpu` reads the AMD Radeon RX 9070's total VRAM
and its whole-device counters, and a test opens the card's render node and reads this process's
own DRM client back out of fdinfo. What it has **not** read is a share that is anything but idle,
because nothing in this daemon runs on a GPU — the stages are CPU-side, and `mocap-nn`'s smoke
check, which does open a device, is a different process. So the 20 % GPU and VRAM caps have still
never been held against a workload, and three things about the probe are stated and not
established: that the busiest engine's time is the right reading of "utilisation" for a compute
workload (it is asserted on a written fdinfo tree, not against a load); that `drm-resident-vram`
is what a `wgpu` device's allocations appear under; and that the most-VRAM rule picks the card
`wgpu` would open — it does on this machine, which has one discrete and one integrated card, and
that is one machine. Only amdgpu's counters have been read; another driver's card has been
exercised as a written tree with the files missing, which shows the degradation and nothing about
that driver. No reference machine is confirmed, and that is now a ruling rather than an omission ([DEC-11](../../docs/adr/dec-11-reference-machine.md),
[integration plan](../../docs/integration-plan.md): leave it unconfirmed and keep the verdict
undecided; [modes](../../docs/modes.md) carries it as a proposal), so the caps do not even have a
denominator. The Live verdict
stays **undecided**, exactly as before: this makes the governor *testable*, not the budget
*verified*. The scripted profile is also an **open loop** — the scripted load does not fall
because the ladder stepped, since nothing here couples a rung to a device's utilisation, so what
is asserted is the controller's action and its report and not that degrading relieved anything.

## Output targets
Transfer jobs deliver to Blender (baked animation priors via the addon). Live sessions additionally expose the **engine output** of [modes](../../docs/modes.md): a streamed pose/blendshape feed and a clip recorder writing glTF animation. Both sit behind `DaemonConfig::stages` like every other stage, so the causality gate runs over them rather than around them.

### The streamed feed
`pipeline::EngineOutput` — implemented by `EngineResampler`, published as `StreamKind::Engine` / `Event::Engine`, and built by the stage factory.

- **Rate**: `SessionOptions::engine_rate_hz`, resolved at session creation against `DaemonConfig::sim_hz` (60 Hz, the simulation tick) when the client names none, so the factory and the session cannot end up on two rates. Each track gets its own grid, anchored on its first pose: sample *n* sits at `origin + n / rate`, not at an accumulated sum of periods.
- **Timestamp source**: the session clock (`PoseFrame::timestamp`), never wall time. The grid is a function of the poses' timestamps and not of when they arrived, so the same poses resample bit-identically twice over. Which frames survive a Live session's drop-oldest is still timing-dependent, as [modes](../../docs/modes.md) says of Live generally; the resampling of what does survive is not.
- **Late or early**: a sample is emitted only once a pose at or past it has arrived, interpolated between the two most recent poses *already seen*. When the pipeline is late — or Live dropped frames, which is the same thing from here — nothing is emitted while only one end of the span is known, and the backlog then arrives at its exact grid timestamps; nothing is extrapolated, so a consumer that needs a pose for *now* holds the newest sample it has. When poses arrive faster than the rate the surplus is decimated onto the grid, which is drop-oldest applied to the samples. A pose older than the newest one seen is dropped outright rather than rewinding a grid that has passed it. This costs at most one input frame of latency and no lookahead.
- **Carries**: the deform bones' rotations, root motion as `pose.root_position`, the `face_set` weights (ARKit-52 as the Faceit baseline), head pose and gaze as the `head` and `eye_*` bones the canonical solve drives, and the deformation channels. Contacts are **dropped**: `Contact::effector` names a system bone, and system bones never leave the daemon — `root` included, which is why root motion travels as a position and the `root` node is derived by [mocap-io](../mocap-io/SPEC.md)'s writer. In mocap-core's conventions throughout (Y-up, metres); the addon's Z-up conversion happens on the client side.
- **Engine-agnostic**: this is the daemon's own event on the daemon's own protocol, not a live-link dialect. No engine has been chosen (an open question in [modes](../../docs/modes.md)) and nothing here commits to one.

### The clip recorder
`clip::ClipRecorder`, through `mocap_io::gltf` — the daemon writes no glTF of its own.

- **Lifecycle**: `Command::StartRecording` with a path ending in `.glb` records a clip instead of a Take — the extension is the selector because that command carries only a path, and a command of its own would be a protocol change; the two share one exclusive slot, so a session records one or the other, and `SessionInfo::recording` reports whichever it is. What is recorded is the **engine feed**, so a recorded clip and a streamed session cannot disagree about rate, timestamps or contents. `StopRecording` drains the queued input, then builds the document and moves it into place; `Session::close` stops a clip that is still open.
- **Stopping mid-session** is an ordinary stop: the document is built whole in memory and renamed into place, so the path either does not exist yet or holds a complete clip — never a truncated one — and the session goes on capturing afterwards without the stopped clip growing. A sample the processing thread produces after the recorder has been taken is simply not in the clip.
- **Limits, stated rather than discovered**: the clip is held in memory until it is stopped, because a glTF document is written whole — a Take remains the way to record a long session. A clip is one animation on one skeleton, so the first track seen owns it and samples from other tracks are counted (`ClipRecorder::skipped`) and left out rather than interleaved. Stopping with nothing recorded is an error and leaves no file.

### What this does not establish
**No engine has ever consumed this feed.** No engine has been chosen, there is no engine-side plugin, and nothing outside this repository has read either the stream or a recorded clip. "Engine-ready" describes the *shape* of the output — fixed rate, timestamps, deform bones only, ARKit-52 weights, glTF the Blender import test accepts — not a verified integration. The clip's consumer evidence is Blender's importer ([mocap-io](../mocap-io/SPEC.md)), which is not a game engine. Separately, a Live **verdict** remains **undecided** for want of a GPU figure and a confirmed reference machine; this item does not change that.

## The process model (`DMN-3`)

One process, threads plus bounded channels, no async runtime:
[DEC-9](../../docs/adr/dec-09-process-model-and-runtime.md) carries the decision, the rejected
alternatives and the one condition that would reopen it. This section exists because the
implementation had already chosen and the specs went on asking — the daemon shipped with threads
and bounded channels while [architecture](../../docs/architecture.md) still listed both halves as
open questions.

## What a session's stages are
`DaemonConfig::stages` defaults to `pipeline::default_stages`, and that factory builds the
**styled, post-processed** mapper: `stages::PostMapper` over `stages::StyledMapper` over
`CanonicalMapper`. A session that asks for alignment (`SessionOptions::align`, `DMN-21`), or any
session on a daemon given a default, gets `align::AlignedMapper` between the last two (`DMN-20`,
*Physics alignment*). So a client that sets `s > 0`
over the protocol gets the procedural operators, and a client that names a resolvable camera gets
`STY-1`'s staging, without supplying a stage factory — which it has no way to supply, the factory
being an in-process Rust hook and not part of the protocol.

**Why the default styles rather than the SPEC explaining why it cannot.** Nothing is missing at
session creation: `StyledMapper` needs the rig (`DaemonConfig::rig`, which the factory is already
handed) and the style parameters, and those travel per frame on the `Style` message rather than
being configuration. [modes](../../docs/modes.md) asks *both* modes for "the procedural operators
scaled by `s`" — it is a rule about the mode, not about a particular deployment — so a plain
`CanonicalMapper` default meant the eight operators and the staging were live only where a caller
pointed the factory, which was the test gate. That was the state recorded as `DMN-7`, and a commit
message reading "wired the style and retarget stages into the pipeline" had made it look done.

The one thing the factory does not know is the session's **frame rate**: the camera rate is not a
session option, and the engine rate is the output grid rather than the input. `OperatorContext::dt`
is therefore seeded from the 60 Hz simulation tick (`stages::DEFAULT_STYLE_RATE_HZ`), which is a
*fallback* only — the velocity-driven operators measure the interval from the two frames' own
timestamps and fall back to `dt` only when that interval is not positive.

**What is unchanged.** `s = 0` is still bitwise the unstyled *output* — which since `DMN-11` means
the unstyled **post-processed** output, see the next section — and that is what makes styling
by default cost the realism path nothing — in result, that is: the stack has no `s == 0` bypass by
design, so at `s = 0` every Live session now pays for operators that write nothing (an FK over a
window of up to `stages::DEFAULT_HISTORY` frames per track). That cost has never been measured
against the Live budget, which has no device figure to measure against at all (*The GPU
probe* above: no real device has ever been probed); it is the
price of the guarantee being tested rather than arranged.

Transfer **jobs** are not touched at all: `jobs::run` goes through
`mocap_rig::canonical::solve_clip_with` and never builds a `Stages`, so the bake and retarget
paths — and their determinism — are exactly as they were.

### What this does not establish
**Styling a session is not the same as anyone having looked at styled output.** What is asserted
is that the default stages apply the stack, that `s = 0` is untouched and that the gate still
holds; no artist has reviewed a styled or staged take, and `mocap-style`'s silhouette metric is a
proxy measured on synthetic poses. And `STY-1`'s staging still needs a camera the Blender addon
cannot supply: the addon sends a scene camera's *name*, which no session calibration holds, so the
only client that can stage today is one whose camera is a capture camera (`DMN-6`, `CORE-6`).

## The post-processing pass (`DMN-11`)
`stages::PostMapper` runs `mocap_retarget::post` over the styled mapper's canonical poses, inside
`pipeline::default_stages`, so **every** session gets it and every factory below inherits it. Not
all of it: one step is excluded for measured cost and one is off by default, both named below.
[modes](../../docs/modes.md) puts post-processing between physics alignment and export in both
modes, and the Live path had none of it: no contact locking, no residual-skate removal, no jitter
smoothing, no pop slew-rate limit, no limit clamp, no physical deformation channels.

**What a session runs**: the temporal cleanup — exponential jitter smoothing against the previous
processed frame, a per-joint slew-rate limit for pops, and the clamp to the Canonical Rig's
limits — and then the style-dependent deformation channels: axial stretch and squash from root
acceleration, the smear vector, and overlap/follow-through as `deformation::OverlapState`
spring-damper offsets. `post`'s step 1, the IK re-application with contact locks, is **off by
default** and available per session at or below 30 Hz (`DMN-15`, below); where it is off its skate
measurement still runs, so a session reports the residual it does not correct.
The profile comes from the session's `mode`, the same way the retarget stage's does: Live is
causal at the smaller iteration budget. State is **per track** — previous frame, previous
velocity, overlap springs — so two performers in one frame do not share a take, which is asserted
rather than assumed.

**Why it is a mapper and not part of the retarget stage.** `post` is a Canonical-Rig pass that
belongs before retarget-out, so it is mapper-side work; *Driving an output character* above has
the argument, and the retarget stage is still asserted to add no style of its own.

**The API change this needed** (`mocap-retarget`): the style temperature used to be fixed when the
pass was constructed (`PostOptions::style`, 1.0 in `live_options`) while a session's `s` arrives
**per frame** on the `Style` message, so wiring the pass in as it stood would have written
deformation channels at `s = 1` under a client asking for `s = 0`. `Post::process` now takes `s`
per call and `PostOptions` carries none; `mocap_retarget::Pipeline` holds the temperature a bake
runs at, defaulting to 1.0, so no baked figure moves and `mocap-cli` needed no change.

**`s = 0` is still bitwise the unstyled path, and the unstyled path has moved.** The post pass is
not style: only its deformation channels are scaled by `s`, and those are *exactly* zero at
`s = 0` (`mocap-retarget` asserts the channels are exactly zero and the rotations and root
bitwise untouched there), while the temporal cleanup runs at every temperature, because
de-jittering is realism rather than style. So the baseline
the contract is asserted against is now **the canonical solve carrying this same pass at `s = 0`,
with no style stack** — at stage level and at session level both — and a companion test pins that
the shipped path at `s = 0` is *not* the bare solve, so neither assertion can pass for a pass that
does nothing. `DMN-8`'s bitwise equality against the bare solve was true only because the Live
path had no post pass at all; it pinned that absence, and it is gone.

**Nothing is excluded for causality.** Every step of the pass reads this frame and the state it
carried out of its own previous output, so the declared lookahead stays zero and the gate holds at
tolerance zero across the whole matrix, including a clip that plants contacts so the stateful half
is gated rather than left inert.

**Two things the Live path does not run by default, both measured.** First, **the IK re-apply
with its contact locks** — `post`'s step 1, and the step the `DMN-11` row expected to be the point of the item. It
is one `solver::WholeBody` solve per frame on every frame that carries a contact. Left in, Live
back-pressure collapses: `tests/protocol.rs`' `a_live_session_records_an_engine_clip` came back
with **zero** engine samples, drop-oldest having thrown away everything the pipeline could not
keep up with. So the Live path **reports** the skate and does not correct it, which is stated
rather than quietly dropped; a bake keeps the step, since `PostOptions::reapply_ik` defaults to
on.

**`DMN-15` re-measured the cost in release, and both numbers the exclusion rested on were
wrong.** `post_cost_of_the_ik_re_apply` (`src/stages.rs`, `#[ignore]`d because it is a
measurement; `cargo test --release -p mocap-daemon -- --ignored --nocapture post_cost`) prints the
build it ran in, so the figure cannot be read again without knowing which build produced it. It
measures three fixtures, because the cost depends on whether the solve is *reachable*:

| Fixture | Step off | Step on, p50 | p95 | Iterations | `strict_max` | Skate |
| --- | --- | --- | --- | --- | --- | --- |
| standing (root still, 4 contacts) | 0.087 ms | **4.66 ms** | 4.88 ms | 1.0 | 3.2e-7 m | 1.4e-6 → 7.5e-8 m |
| hopping (root drifts 4 mm/frame, feet lift, locks release) | 0.056 ms | **4.52 ms** | **18.0 ms** | 0.9 | 7.0e-7 m | **3.57e-2 → 4.00e-3 m** |
| planted-while-drifting (contacts never lift) | 0.055 ms | 18.0 ms | 19.0 ms | 3.7 | **5.93 m** | 5.41 → 6.87 m |

The third row's skate is a **pre-`DMN-17`** figure: those frames are now refused, and the same
fixture reports **1.101e-1 → 8.706e-2 m** instead — re-measured below. The other two rows are
unchanged by the guard, which refuses nothing on either.

So, against the per-frame budget of 33.3 ms at 30 Hz and 16.7 ms at 60 Hz:

- **The 415 ms figure was a debug artefact.** On the physical fixture the step costs **4.52 ms**
  at p50 in release — about **90× less**. It fits a 30 Hz budget with room to spare, and fits
  60 Hz at p50 but **not at p95** (18.0 ms), the spike being the frames where a contact re-plants
  after a hop and the solve is not already at its answer.
- **It does not buy "almost nothing".** The ~1e-5 m residual below was measured on a *static*
  four-frame fixture. On a subject whose root actually moves, the skate reaching the pass is
  **35.7 mm**, and the step takes it to **4.0 mm** — a 9× reduction, converged (`strict_max`
  7.0e-7 m) at under one solver iteration a frame.
- **Lock or no lock makes no difference to either.** The `lock_contacts: false` column was
  identical to the locked one on all three fixtures, so neither the cost nor the divergence below
  comes from the locking.

**The back-pressure half, also re-measured, also a debug artefact.**
`post_back_pressure_with_the_ik_re_apply` (`tests/protocol.rs`, `#[ignore]`d, same invocation
with `--test protocol`) runs the engine-clip session twice in one process — shipped stages, then
a step-on factory built in the test so that nothing shipped changes — and prints both:

| Source | | `frames_in` | `frames_out` | dropped | Engine samples | Wall |
| --- | --- | --- | --- | --- | --- | --- |
| `realtime = true` (the Take's own 30 Hz) | step off | 30 | 30 | 0 | 59 | 1.476 s |
| | **step on** | 30 | **30** | **0** | **59** | 1.485 s |
| `realtime = false` (flooded as fast as it reads) | step off | 30 | 9 | 21 | 15–59 | 0.517 s |
| | step on | 30 | 9 | 21 | 15–59 | 0.612 s |

**At the source's real rate the step is indistinguishable from its absence**: every frame through,
nothing dropped, the same 59 engine samples, 9 ms of wall clock between them over a second of
motion. The "zero engine samples" that excluded it was the debug build, the same artefact as the
415 ms. Flooded, the pipeline keeps the same 9 frames either way — so it does not collapse there
either, it was already dropping 70 % of a source arriving faster than any capture does. The
flooded sample count is **not a measurement**: over four repeats it ranged 15–59 on both sides
with no ordering between them, because which events survive drop-oldest on a flooded queue is a
race. Only the `realtime` row is stable, and it is also the only one that corresponds to a
capture.

So **nothing measured supported the exclusion**, and what was left was a judgement: the step goes
into Live only with a divergence guard in front of it, because enabling a solve that answers an
unreachable task with metres of nonsense, by default, on every session, is worse than the skate it
removes. That guard is `DMN-17`, and it has landed (below). The rate is what remained — 4.52 ms of
a 33.3 ms budget at 30 Hz is comfortable, while the 18.0 ms p95 does not fit 60 Hz — and that is
what `DMN-15` acted on: the step is now **available per session and off by default**, two sections
below.

Second, the two **penetration checks**, which are measurement and not correction: `post` records
ground and self-penetration in its report and corrects neither, and the self-penetration measure
walks every collidable sphere pair of the body on every frame (`PHY-1`'s 1263 pairs for the
canonical rig) for a number no session reads.
`PostOptions::checks` and `PostOptions::reapply_ik` make both optional,
`stages::session_post_options` switches both off, and the checks being off is asserted — in both
crates — to leave the output bitwise identical. The checks have no switch of their own and are not
getting one: they are a number no session reads. The IK re-apply does, below.

**So what a session actually runs by default** is the temporal cleanup — jitter smoothing, the pop
slew-rate limit, the limit clamp — and the deformation channels, with the contacts passed through
as the solver produced them. That is less than `post` is specified to do, and it is the part that
fits a causal per-frame budget at all.

### A solve that cannot reach its tasks is refused (`DMN-17`)
On the third fixture — all four contacts planted for the whole clip while the root translates,
i.e. a stuck contact gate — the solve is handed an unreachable task (hold the feet 44 cm behind
the body) and **diverges**: `strict_max` **5.93 m**, and the reported skate used to get *worse*
rather than better (5.41 → 6.87 m). Nothing rejected a task set the solver cannot reach and
nothing bounded how far a solve could move the pose, so the pass reported a number no consumer
could tell from a real one. The input is unphysical, so this is garbage-in — but a stuck contact
gate is a plausible way to produce it, and the pass answered with metres of nonsense rather than
refusing.

`post` now declares the bound it will accept, `post::MAX_SOLVE_STRICT_ERROR`, and a solve whose
`strict_max` exceeds it — or is not a number — is **refused**: the pose is restored *bitwise* to
what step 1 was handed, and `PostReport::solve_refused` says so beside the solver's own report, so
a consumer can see both that the number was thrown away and what it was. The contact locks are not
released: this guard refuses a solve, it does not diagnose whatever produced an unreachable task
set.

**The bound is `pose::CONTACT_ENTER_HEIGHT`, 0.03 m**, and it is that figure rather than a round
one because step 1's strict tasks *are* contact tasks: each asks one effector to be at one point,
and an effector left further from that point than the height at which it would not have been
judged to be in contact at all has not been placed. The measurements above bracket it on both
sides — the converging hopping fixture reports **7.0e-7 m** (4.3e4 below the bound) and the
standing one **3.2e-7 m**, while the diverging fixture reports **5.93 m** (198× above it) — and
there is nothing to tune in between: on the diverging fixture the error grows smoothly to
**8.4e-3 m** on frame 36 and then jumps to **1.04 m** on frame 37, a factor of 123 in one frame,
with the bound in that gap.

Asserted on the fixture that found it.
`a_diverging_ik_re_apply_is_refused_and_leaves_the_pose_alone` (`src/stages.rs`) runs 44 frames of
the planted-while-drifting clip with step 1 as the only pose-writing step, and pins that frames
0–36 are applied and move the pose while every frame from 37 is refused, comes back **bitwise**
the plain canonical solve's pose, and no longer has its skate made worse.
`the_divergence_bound_does_not_fire_on_a_converging_ik_re_apply` runs the hopping fixture through
the same guarded profile: no frame refused, worst `strict_max` **4.3e-7 m**, and the skate still
**3.569e-2 → 4.000e-3 m** against the 3.213e-2 m the shipped step-off profile leaves in — so the
bound does not fire on the work the step exists to do.
`mocap-retarget`'s `a_solve_that_cannot_reach_its_tasks_is_refused_and_leaves_the_pose_alone` is
the same contract on the pass itself, with the feet claimed 6 m apart.

**What the guard changes on the measurement above**, from `post_cost_of_the_ik_re_apply` re-run in
release with a refusal count added to it: on the planted-while-drifting fixture **36 of the 110
frames are refused**, `strict_max` still reaches **5.933 m** on them (the guard reports the
solver's number, it does not shrink it), and the reported skate goes from **5.41 → 6.87 m** to
**1.101e-1 → 8.706e-2 m** — no longer made worse, and two orders of magnitude smaller, because the
body is no longer being flung metres on the frames in between. The hopping and standing fixtures
refuse **0** frames and report the same `strict_max` (6.955e-7 m, 3.218e-7 m) and the same skate
as before. The timing columns are **not** re-measured here: that run was taken on a loaded machine
and its millisecond figures are not comparable with the table's.

**The shipped Live path is unchanged**, and provably so rather than by inspection: the step is off
in `session_post_options`, so there is no solve for the guard to refuse —
`the_live_profile_leaves_the_ik_re_apply_out` asserts `solve_refused` is false there alongside the
empty `SolveReport` — and the bitwise `s = 0` assertions and the causality gate at tolerance
**exactly zero**, including the clip that plants contacts, are untouched.

### The IK re-apply is available per session, and off by default (`DMN-15`)
`stages::session_post_options_with(mode, ReapplyIk::On { source_rate_hz })` carries `post`'s
step 1 — the IK re-apply **with its contact locks** — for a source at or below
`stages::MAX_REAPPLY_IK_SOURCE_HZ` (**30 Hz**), and `stages::stages_reapplying_ik(rate)` is
`default_stages` with it switched on. `session_post_options(mode)` is unchanged and still has the
step **off**, so every shipped factory, every session and every byte of the `s = 0` path is where
it was.

**Off by default by [DEC-11](../../docs/adr/dec-11-reference-machine.md), not because the step is bad.** Every measurement says the
opposite: 4.52 ms p50 against a 33.3 ms budget, 35.7 mm of skate taken to 4.0 mm on a moving
subject, back-pressure indistinguishable from the step's absence at the source's own rate, and
`DMN-17`'s guard in front of the one fixture where the solve diverges. What is not settled is the
*machine*: those figures were taken in release on this development box, and
[DEC-11](../../docs/adr/dec-11-reference-machine.md) has ruled that **no reference machine is
confirmed** and that a Live verdict stays *undecided* rather than drifting. A verdict is a claim
about a machine, so with no machine named the default stays off — that is now a consequence of a
taken decision rather than a question waiting on one, and it moves only if DEC-11 is **superseded**
by a record naming a machine.

**The 60 Hz p95 overrun is the stated limit.** The step's p95 on the hopping fixture —
the cost case, where a contact re-plants after a hop and the solve is not already at its answer —
is **18.0 ms**, against a per-frame budget of **16.667 ms at 60 Hz**. That does not fit, and at
60 Hz a frame that misses its budget is not a slower frame: Live's queue policy is drop oldest, so
it is a lost one. At 30 Hz the same p95 has 15.3 ms of the 33.333 ms budget left over. Both halves
of the figure are `stages::REAPPLY_IK_P95_MS` and the 30 Hz bound, as constants, so the bound and
the refusal cannot quote two different numbers. Re-run in release on 2026-12-08 the measurement
reproduces: hopping **4.409 ms p50 / 17.540 ms p95**, `strict_max` 6.955e-7 m, skate
3.569e-2 → 4.000e-3 m, 0 frames refused — and the back-pressure half, now driven through the
shipped option rather than a factory assembled in the test, reproduces exactly: **30 frames in,
30 out, 0 dropped, 59 engine samples**, 1.477 s against 1.486 s.

**A source above the bound is refused by name, not quietly honoured and not quietly dropped.**
`session_post_options_with` returns `SourceTooFastForReapplyIk`, whose message names
`MAX_REAPPLY_IK_SOURCE_HZ`, the rate asked for, the step's p95 and that rate's own budget;
`stages_reapplying_ik` refuses at configuration time, so a daemon configured for a faster source
fails to be configured rather than failing one session at a time. That is `CLI-8`'s rule for a
bound that would otherwise be **clamped** — a value that still produces output, all of it legal,
but not the output the option asked for, with nothing on the way saying so. A 60 Hz Live session
carrying an 18.0 ms p95 step is exactly that: it would still stream, every pose would be legal,
and it would not be the 60 Hz feed that was asked for.
`a_source_faster_than_the_rate_bound_is_refused_by_name` asserts the refusal, that it names the
constant, that the 60 Hz case really is the overrun it claims, and that the 40 Hz case is not;
`the_ik_re_apply_is_off_by_default_and_available_at_thirty_hertz` asserts the two ends of the
switch, in both modes. **Honouring it with a report was rejected**
— a note does not give the dropped frames back, and `CLI-8` reserves reporting for a bound it only
*records*, which here is the 60 Hz p95 itself, stated in this section. **Dropping the step
silently was rejected too**, as `CLI-10`'s failure mode: an option that reads as applied and is
not. The refusal is also the reversible direction — raise the constant if a record ever supersedes `DEC-11` with a machine
whose p95 fits; shipping the overrun cannot be taken back by a later measurement.

**30 Hz is the rate the step was measured at, which is a weaker claim than the rate the arithmetic
allows, and the bound is deliberately the weaker one.** Divide 18.0 ms into a budget and 55.6 Hz
comes out; the bound is not there. That p95 is one percentile of one fixture on one machine, so a
bound sitting on it would have no margin and would move with the machine — `DEC-11`'s subject,
not an arithmetic one — and 30 Hz is the only rate at which the step has been run end to end
(30 in, 30 out, 0 dropped, 59 engine samples), which is also what capture delivers and what every
fixture in this crate is timestamped at. A bound above 30 Hz would be extrapolation presented as a
limit, which is the kind of figure `DMN-15` exists to have stopped believing. So a 40 Hz request
is refused as well, and the refusal **says which case it is**: that the step would fit that rate's
budget arithmetically and has not been measured there, rather than claiming an overrun the crate
cannot show.

**The rate has to be stated by the caller, because nothing in the session's options carries it.**
`SourceSpec` has no rate at all — `Push`, `Take` and `Bvh` name a path and a `realtime` flag — and
`SessionOptions::engine_rate_hz` is the *output* grid the resampler runs on, not the rate frames
arrive at, so it cannot stand in. Whoever builds the stages knows the capture rate and names it,
which is `CLI-10`'s rule for a figure that cannot be derived. **A client cannot ask for the step
over the socket**: that needs a field on `SessionOptions`, which lives in `mocap-core` and is a
protocol-minor and capability question this item does not own. What a stage factory can do is
decide **per session** — it is handed the session's own `SessionOptions` — so an embedder that
knows which of its sources run at 30 Hz calls `session_post_options_with` per session.

**`lock_contacts` comes on with the step** rather than as a second knob, because `post`'s step 1
is the re-apply *with* the locks, every figure above was measured that way, and `DMN-15` measured
the unlocked column as identical on all three fixtures — a knob no measurement distinguishes.

**The bitwise and causality assertions hold, and are now asserted on the step-on path too.** The
default path is byte-for-byte where it was, because `session_post_options` is unchanged:
`at_s_zero_the_live_path_is_bitwise_the_unstyled_post_processed_path` and the whole four-factory
causality matrix are untouched. For the step-on path,
`the_step_on_factory_is_the_shipped_mapper_with_only_the_step_added` pins it from both sides —
`stages_with_post_options` at the default profile is **bitwise** `default_stages` on a planted
clip at `s = 0` and at `s = 1`, the step-on factory is **not**, and with the step on `s = 0` is
still
bitwise the same profile with no style stack over it and no deformation channel written (exactly
zero, not nearly). `tests/causality.rs`'
`the_ik_re_apply_at_thirty_hertz_is_causal` runs the gate over the step-on factory at tolerance
**exactly zero**, at `s = 0` and at `s = 1` with squash/stretch, at both lookaheads, over a clip
that **plants contacts** — so the solve and the locks are inside the gate rather than inert, which
the test asserts by checking that the step changes the poses at all. The solve is causal by
construction: it reads the pose the pass was handed and the locks the pass carried out of its own
previous output, and `DMN-17`'s guard, which the step can now actually reach, restores the *prior*
pose rather than anything from the future. One function —
`pipeline::stages_with_post_options` — builds the shipped mapper for both, so the step-on factory
cannot drift from `default_stages` in anything but that step.

### What this does not establish
**By default there is no physics alignment for this pass to follow.** `post` is specified to
run on a physically aligned pose ([mocap-retarget](../mocap-retarget/SPEC.md), *Animation
post-processing*). An alignment stage exists since `DMN-20` (*Physics alignment*, below) but is
opt-in — per session, or as a daemon default — so a default session post-processes the **solve's** output, and an aligned
session post-processes a pose aligned under the oracle action rather than a trained policy.

**The residual it removes is small, and measured.** On a twitching clip the worst joint step
between consecutive frames falls from **0.09476 rad to 0.08296 rad**, which is the shipped
smoothing gain (0.1) doing what it says, and the pop limiter and the limit clamp fire on neither
fixture — so of the cleanup, only the smoothing is doing anything on the evidence here. The
contact skate the `DMN-11` row named as "the measurable one" is **not** the residual this pass
removes *on a stationary subject*: `mocap-rig`'s canonical solver locks its own contacts causally,
so the worst slide reaching the pass on a static four-frame planted clip is **1.3e-5 m**. That
figure is fixture-bound, and `DMN-15` found how much: on a subject whose root moves it is
**35.7 mm**, which the step reduces to **4.0 mm** (above). With the step switched on it does
reduce the residual, which is asserted so the exclusion rests on cost rather than on the step not
working — and the cost it rests on is now a release figure, not the debug one.

**No engine has consumed any of it**, no real device has been probed, and the Live verdict stays
*undecided* — the pass adds per-frame CPU work to a budget that still has no device figure to
measure against.

## Physics alignment (`DMN-20`)

**A session can be aligned.** `align::AlignedMapper` runs `mocap_physics::align::Aligner`
(`PHY-12`) between the style stack and post-processing — where [modes](../../docs/modes.md) puts
it — one body per track. There is no separate factory: `default_stages` reads
`SessionOptions::align` and builds through `pipeline::stages_with` with alignment switched on, so
an aligned session differs from an unaligned one in the alignment and nothing else (*Asking for
alignment*, below). `mocap serve --align kinematic` makes it the daemon's default, and `--align
rapier` with the `rapier` build feature. A body that diverges restarts on the reference inside
the aligner (`PHY-12`), so no frame is lost to it; the mapper logs a warning naming the track
and frame. A track unseen for longer than the frame gap (0.25 s) is dropped. Before that, every
track id the session had ever seen kept a simulated body until the session ended, and a live
tracker can mint a new id each time a performer re-enters the frame. Its body would have
restarted on the next frame anyway, so dropping it loses only its grounding offset: a performer
who returns is grounded again.

**Off by default, for two reasons.** On `RapierBackend` a second of motion aligns in 0.79 s of
one core since `PHY-13` posed the fingers (4.08 s before): real time on the machine it was
measured on, per performer, but whether that fits Live's 20 % CPU budget is undecided, because
[`DEC-11`](../../docs/adr/dec-11-reference-machine.md) names no reference machine. On
`KinematicBackend` it is a stand-in whose body cannot fall and whose assist figure is not a
measurement (D9). So a session that does not ask gets exactly the mapper it got before, and every
existing test of the shipped path still drives it.

**What is asserted.** A floating take reports the whole body weight in assist, per track; two
performers in one frame are aligned on two bodies and read their own figures; a mapper that
sees a new performer id every second holds at most two bodies; a session that asks matches one
that does not frame for frame in count, track, index and timestamp and differs in the
poses, in both modes; and the stage is causal — `physics_alignment_is_causal` runs the causality
gate over a clip whose pelvis floats and drifts, at two styles and two lookaheads, after first
asserting alignment changes the poses so the gate is not inert. On the solver, a standing take
needs under 5 % of the body weight.

### What this does not establish

- **No policy.** The joints follow the oracle action. Alignment is the seam a trained policy
  plugs into (`RL-11`); until then the body's own balance is the wrench's.

## Asking for alignment (`DMN-21`)

**A client asks, per session, and is told what it got.** `SessionOptions::align` carries an
`AlignRequest { simulator }`, `Kinematic` or `Rapier`. The server resolves it the way it resolves
`engine_rate_hz`: the session's own request, else `DaemonConfig::align` (what `mocap serve
--align` sets), else none. `SessionInfo::align` reports the simulator the session aligns on — read
off its mapper through `Mapper::aligns` when it is built, not copied from the request — and every
frame each aligned track's `AlignReport` goes out as `Event::Assist` on `StreamKind::Assist`: the
residual force and torque as fractions of body weight, root and joint error, contacts, and
whether the body was restarted or diverged. A mapper drains its figures through
`Mapper::drain_assists`; `stages::PostMapper` forwards both methods, so the shipped stack and the
retargeting factory carry them. An assist follows its frame's pose. One costs **169 bytes** of
CBOR per track per frame — 1.6 % of the 10,399-byte reference frame — and a session nobody
subscribes it for sends nothing.

**What a daemon cannot perform it refuses.** A request for `Rapier` from a build without the solver
is refused by name, naming `align_rapier`, before anything is built. After the stages are built
the server reads `aligns()` back, and a session whose request they leave unmet — a daemon given
its own stage factory, or a rig the body cannot be built for — is refused and not created: a
session that reported alignment it did not perform would be the silent zero D9 was.

**The gate.** `session_align` is advertised, and `align_rapier` too in a build with the solver
(`server::capabilities`). The request field is additive and not written when `None`, so a client
that does not use it sends the bytes it always sent, and an older daemon skips it and creates the
session unaligned — which `SessionInfo::align` makes visible, since that daemon's listing has no
`align` and reads as none. The stream is what needs the capability: an older daemon cannot decode
a `Subscribe` naming `Assist`, and the event goes only to that stream's subscribers, so an older
client never receives a variant it cannot read.

**What is asserted.** Over a socket, a client sees `session_align`, asks for `Kinematic`, reads
it back from the listing, and receives one assist per frame for its track, in order and each after
its pose, ending at the whole body weight on a floating take
(`a_client_asks_for_alignment_and_reads_each_tracks_assist`); a session that does not ask
reports none and sends no assist to a subscriber; a daemon default aligns a session that does not
ask; a request the stages leave unmet and a `Rapier` request without the solver are both refused
with nothing left behind; and `align_rapier` is advertised exactly when a `Rapier` session can be
created. `physics_alignment_is_causal` now drives the shipped factory with a request, so the gate
runs over the path a client gets. In `mocap-core`, the request and the answer are ignorable by an
older peer, an unused request costs no bytes, and an older daemon cannot decode a `Subscribe`
naming the stream.

**What this does not establish.** The Blender addon now asks for alignment — its Mode panel
has the control, since `ADD-2` — but no client in this repository subscribes to `Assist`. And
the per-frame figures on `Kinematic` are a stand-in's (D9).

## The Physical Body, as a stream (`ADD-2`)

**A subscriber of `StreamKind::Body` on a session that aligns is sent the body the simulation
holds.** After each frame, each aligned track's body goes out as `Event::Body`: every link of
`mocap-physics`' body as the shape it is, posed in world space, with its contact pads and the
contacts the simulator reported for that frame. `align::track_body` builds it from the
aligner's own backend — `state(0)` posed through `BodyState::world`, a capsule from the
joint's head along its bone, a box or a sphere at the link's centre of mass, `contacts(0)` —
so a client draws what was simulated and holds no copy of the body. `AlignedMapper` captures
one only when asked: `Mapper::capture_bodies` is set from whether the session has a subscriber
of the stream, each frame, so a session nobody watches builds nothing, and
`Mapper::drain_bodies` hands them to the session. A body follows its frame's pose and its
assist. `stages::PostMapper` forwards both methods.

**A session that does not align refuses the subscription, by name.** The body exists only
while alignment refines a reference (`DEC-41`), so there is nothing to stream, and
`Session::subscribe` — which now returns a `Result` — answers a `Subscribe` naming `Body` with
`session N does not align, so it has no Physical Body to stream: …` and leaves the
connection's previous subscription as it was, so the refusal does not cost the poses. `Assist`
on such a session stays what it was, a subscription that never fires: changing that would
break clients that subscribe to everything.

**The refusal is an `Err` on the request, not a `RefusalKind`.** `ServerMessage::Refused` and
its `RefusalKind` are the connection's refusals — a handshake that failed, a message that
would not decode — and carry no request id; a command the daemon understood and declined has
always been answered `Response { result: Err(String) }` against its id, which is what lets a
client tell *which* request was refused. A `Subscribe` naming `Body` is such a command. A
client that needs to recognise this refusal recognises it by the request it answers.

**The gate.** `body_stream` is advertised (`server::CAPABILITIES`), unconditionally: every
build has the kinematic stand-in, so every build can have a session with a body. An older
daemon cannot decode the stream's name and an older client is never sent the event.

**What is asserted.** Over a socket: a subscriber receives one body per frame for its track,
after the frame's pose, with every link of the canonical body at that link's own dimensions,
standing on the ground on the frame that starts it and following the reference up when the
reference floats (`a_subscriber_is_sent_the_body_alignment_simulates`); a body standing still
reports contacts, each on a link it has and at the ground
(`a_standing_body_reports_its_ground_contacts`); a session that does not align refuses the
stream naming the reason and keeps the subscription it had
(`a_session_that_does_not_align_refuses_the_body_stream_by_name`); a session that aligns
sends no body to a client that did not ask
(`a_session_that_aligns_sends_no_body_to_a_client_that_did_not_ask`); and, with the `rapier`
feature, the contacts the stream carries on the solver are the ones the assist figure counted
(`on_a_solver_the_body_stream_carries_the_solvers_contacts`). One body is **3,218 bytes** of
CBOR, **3,246** as its `ServerMessage`, for the canonical body at rest with no contacts
(`encoding_cost_of_a_body_frame_is_recorded`).

**What this does not establish.** That the body is *right*: on `Kinematic` it is the reference
re-posed, which cannot fall, and what a solver's body shows is `mocap-physics`' to measure.
The cost is recorded, not bounded — a contact adds to it and nothing caps how many a frame
has. And the body is the canonical one in the session's world frame; it is not retargeted onto
the session's character, so a client drawing it over a character of other proportions sees
the two differ.

## Driving an output character
`stages::stages_retargeting_onto(target)` is a `StageFactory`: `default_stages` with
`RetargetStage` where the identity retarget was, and `DaemonConfig::retarget_onto(target)` is the
one place a daemon is told which character its sessions drive (`DMN-8`). The retarget profile
comes from the *session's* mode, so the same daemon gives a Live session the causal analytic IK
and a Transfer session the converging solve, which is what [modes](../../docs/modes.md) asks of
"both modes through the same retargeting engine".

**What was missing was never the stage.** `RetargetStage` has existed and been tested since
`DMN-7`; what no session had was any way to be *told* which character it drives. The default
stays `Identity`, because the Canonical Rig retargeted onto itself is a no-op and a daemon nobody
gave a character to should not pay for an IK pass that changes nothing — and that default is
asserted, not assumed.

### A session names its own character (`CORE-10`, `DMN-12`)

The target used to be a property of the **daemon**: `SessionOptions` carried no character and the
stage factory is an in-process Rust hook rather than protocol, so every session a
target-configured daemon created drove the same one. It is now a property of the **session**.
`SessionOptions::target` carries a `TargetCharacter` — mocap-core's diff against the Canonical
Rig (`CORE-10`), the same description `mocap bake --target` reads from a file — or, since
`CORE-13`, a whole armature inline (*A session drives an inline armature* below), and
`stages::stages_for` resolves either:

1. **the session's own** character, built with `stages::target_rig`: a description goes to
   `mocap_retarget::target::build` (the builder `CORE-10` moved out of `mocap-cli`, since
   mocap-core may name no workspace crate), an armature to `stages::armature_target`;
2. else **the daemon's** factory, which is `DaemonConfig::stages` — the character
   `retarget_onto` installed, if any;
3. else **`Identity`**, which is what that factory is by default: the Canonical Rig retargeted
   onto itself is a no-op, and a daemon nobody gave a character to should not pay for an IK pass
   that changes nothing.

The order is the point: a daemon can now drive one character *per session* rather than one in
total, and a daemon-wide character remains the way to point a deployment at a character no client
has to describe.

**A character that cannot be driven is refused, and the refusal is the conformance report.**
`RetargetError::NotConformant`'s message *is* `mocap-retarget`'s report (the pattern `CLI-3`
established; this daemon does not paraphrase it), the resolution happens **before** the session is
built or inserted, so a refusal leaves nothing half-configured, and `SessionInfo::target` names the
character a session really has — which is also how a client tells a daemon that understood its
description from one that, predating the field, ignored it.

`CORE-8`'s `Command::DescribeRig` is not this message: it is the daemon *describing* its rig to a
client, the opposite direction — see *The session's rig, described* below.

**Why the stage is `IkRetarget` and not `mocap_retarget::Pipeline`** — the question `CLI-3` raised
when it chose not to use `RetargetStage` because it is "`IkRetarget` without `post`". It is a
choice, and the reason is not the one the phrasing suggests: `post` is a **Canonical-Rig** pass
that belongs *before* retarget-out and after physics alignment, so it is mapper-side work rather
than part of retargeting onto a character. The pass is now wired in on that side —
`stages::PostMapper`, fed the session's per-frame `s` (*The post-processing pass* below) — so the
`post`-shaped gap was real and it was never this stage's. What survives here is that the retarget
stage adds **no style of its own**, which is still asserted, with the post-processed unstyled path
as the baseline. `CLI-3` was therefore right not to use `RetargetStage` — a bake wants the whole
`Pipeline` — and wrong only in reading the omission as a defect in the stage.

### A session drives an inline armature (`CORE-13`, `DMN-19`)

`SessionOptions::target` now carries either the `CORE-10` diff or a whole `TargetArmature`
inline, and `stages::target_rig` resolves both into the same `TargetRig`. The armature half is
`stages::armature_target`, and it is **this crate's join**: `mocap-core` declares the armature's
shape and may name no workspace crate, so it cannot name a `Rig` — the same split `CORE-8` made
for `JointGroup` and `CORE-12` for `RestBone`.

**The join is six fields and nothing else.** `mocap_core::protocol::ArmatureBone` →
`mocap_rig::rig::ArmatureBone`, field for field: `name`, `parent`, `rest_head`, `rest_rotation`,
`length`, `like`. Nothing is derived on the way through, deliberately — the protocol type carries
the bone's *frame* rather than its tail precisely so this function never has to invent a roll —
and nothing is judged here either:

- the **schema** is refused first and refused whole (`armature schema 2 is not supported`), the
  way `mocap_retarget::target::build` refuses a description's, so an armature this build cannot
  read is not half-imported;
- the **structural** refusals are `Rig::from_armature`'s and reach the client as themselves: an
  empty armature, a second root, a bone before its parent, two bones with one name, a non-finite
  frame, a bone with no length, a `like` naming a bone the Canonical Rig does not have;
- the verdict on whether the character can be **driven** is the conformance report's, through
  `TargetRig::automapped` — which is the same `RetargetError::NotConformant` a description is
  refused with, so **an imported armature gets no easier a ride than a described one**.

**It is the route `mocap bake --target` already takes, one step in.** The CLI parses a `.bvh`
with `mocap_io::bvh::armature`, then `Rig::from_armature`, then `TargetRig::automapped`; a
session starts from an armature that arrived on the wire instead of off a disk the daemon may not
share, and everything after the parse is the same code. That is why a character that bakes also
streams, and it is why nothing about the retarget, the post pass or the causality gate changes
for an imported character — it is a foreign `Rig` like any other.

`stages::session_rig` resolves the armature the same way, so `Command::DescribeRig` with
`session: Some(..)` answers with the **armature's own** joints, names, groups and rest geometry.
That matters more here than for a described character: a client that sent an armature named every
bone itself, and `CORE-11`'s session argument is the only way it can learn the order its poses
arrive in.

**Advertised and implemented in the same change.** `capability::SESSION_ARMATURE` is in
`CAPABILITIES`, which is now **12** names, and
`the_additive_commands_are_advertised_exactly_when_they_are_implemented` holds it to the same
two-way contract as `describe_rig` and `bake_reduce`. It is the first name there that gates a
*payload* rather than a command, and the argument is the same one: a daemon predating the form
cannot decode a `CreateSession` carrying an armature at all — `TargetCharacter` is
`deny_unknown_fields`, so `source` and `bones` make the whole message `Undecodable` (`DMN-16`) —
so advertising it unimplemented would make a client send a message nothing reads.

**What is asserted, over a real socket** (`tests/protocol.rs`), on the hierarchy `mocap-cli`
bakes: a canonical BVH export with every joint Mixamo-renamed (`mixamorig:Hips`, and
`vendor_<canonical>` for the three Mixamo has no name for), imported with `mocap_io::bvh::armature`
and handed to the daemon as the protocol type.

- `a_client_can_create_a_session_that_names_an_inline_armature`: the handshake advertises
  `session_armature` **before** the form is used; all **55** bones arrive; the listing names the
  character; `DescribeRig` on the session answers 55 joints under the armature's own names, with
  no `pelvis` anywhere and `CORE-12`'s rest geometry present on every one; and the session's poses
  carry `skeleton_id = "foreign_rig"` with 55 rotations. Nothing in the test builds a `Rig` or a
  `TargetRig` — the armature travels as the message.
- `a_session_naming_a_non_conformant_armature_is_refused_with_the_report`: the left forearm
  deleted (children reparented, indices renumbered, so the armature is structurally valid and
  simply undrivable), refused with `not conformant` and `forearm_l` in the message, and no session
  left behind. **Renaming the bone is not enough to make it missing** — an armature whose forearm
  is called `unmatchable_segment` still conforms, because `automap` places that chain structurally
  rather than by spelling — which is worth knowing and is recorded in the test.
- `an_armature_the_daemon_cannot_build_is_refused_naming_what_is_wrong`: an unread schema, a
  second root and an empty armature, each refused naming its own fault, each leaving no session.
- `encoding_cost_of_an_inline_armature_is_recorded`: **6 709 bytes** of CBOR for the armature,
  **6 800** for the `CreateSession` that carries it — the measurement `CORE-13`'s "inline, not a
  path" decision rests on, asserted as a byte count because that is a property of the encoding
  and the fixture alone.

#### What this does not establish
**No client has sent an armature.** The armature on the wire is assembled by a test from
`mocap-io`'s BVH importer, which is the same importer `mocap bake --target` uses — so what is
proved is that the protocol carries a *real imported hierarchy* and that the daemon drives it,
not that a DCC can hand one over. The Blender addon has no armature client half at all: it sends
the `CORE-10` diff a proportion fit produces, and its capability mirror does not yet list
`session_armature`. That is an addon item, not a daemon one.

**The fixture is a renamed canonical skeleton, not a vendor rig.** It is foreign in every way the
retarget cares about — different names, a frame per bone derived from offsets rather than from a
rest pose, proportions the importer measured — but it was exported from `Rig::canonical()`, so a
character with a genuinely different chain count or a deformation layer of its own is still
unasserted. An imported rig carries **no deformation channels** by construction
(`Rig::from_armature`), so every canonical channel reads as unsupported for such a session, which
is not a conformance fault and is also not a tested feature.

### What this does not establish
**No character from a DCC tool has ever been driven.** The *described* targets in the tests are
the Canonical Rig's own bone list at different proportions under a different name — foreign enough
that the effector re-solve does real work and the identity case is excluded, which is asserted.
Since `CORE-13`/`DMN-19` an **imported** armature reaches a session too, so "an imported character
has been driven by a session" is now true; what it was imported *from* is a BVH export of
`Rig::canonical()` with every joint renamed, produced by a test. So there is still no rigged
character authored in a DCC tool anywhere in this evidence, no client has sent an armature, and
no engine or DCC has consumed a retargeted session (*The streamed feed*'s own disclaimer applies
unchanged). The retarget profiles are Live versus Transfer *option sets*: that they differ is
asserted, that the Live one is good enough for a game character is not.

A session driving a character — however it was named — now gets the post-processing pass as well,
on the Canonical Rig before the retarget. What it does **not** get is a physically aligned pose
for that pass to run on, which *The post-processing pass* states rather than works around.

## The style stage's camera
`mocap-style`'s `stage` operator is camera-referenced: it needs a position, a target and a lens
(`STY-1`, [mocap-style](../mocap-style/SPEC.md)). `protocol::Style` selects a camera by **name**
and carries no geometry, so the daemon resolves that name itself.

**Where the geometry comes from.** `calibration::Calibration` — the session's named cameras,
pushed by the client as `ClientMessage::PushCalibration` or read from a Take header, already held
by `Session` and already keyed by `camera_id`. `camera::CameraTable` is that table converted to
staging geometry, rebuilt whole whenever a calibration arrives (`Mapper::set_calibration`, called
in input order with the frames, so a frame is staged against the cameras known when it arrived).
This was chosen over widening the protocol because it needs no change to
[mocap-core](../mocap-core/README.md) at all, and because the session had a client-populated camera
table already; what it does **not** reach is a camera that exists only in the client's scene, which
is the remainder recorded as `DMN-6` below.

The conversion keeps the position, the view direction (the calibration's +Z, its camera-forward)
and the horizontal field of view, re-expressed as a 36 mm-sensor focal length because `Lens` is
read only through `horizontal_fov`. It drops the camera's roll and its Y-down axis convention:
`Camera` carries no up vector and `mocap-style`'s `View` rebuilds an upright basis from world up,
so a rolled camera is staged for as if it were upright.

### The geometry on the message wins (`DMN-14`)

`Style` carries a camera two ways since `CORE-6`: the **name**, resolved as above, and the
**geometry** in `Style::view` — position, look-at target, focal length and sensor width, in this
crate's conventions. `StyledMapper` is the converting caller, because `STY-6` established that the
operators read `OperatorContext::camera` **and nothing else**, and it **prefers the geometry**:
it is the more specific answer, and it is the only one a client's own scene camera has, since no
capture calibration holds one. `camera` then remains the name to show a user.

That is what makes camera-referenced staging reachable for the client it was meant for. `DMN-6`
resolved names against the capture rig and nothing read `Style::view`, so a Blender scene camera
was abstained on however well informed the abstention was; a session that pushed **no calibration
at all** now stages on geometry alone.

`camera::stage_view` is the conversion, and it abstains for the same reason the calibration path
does: a view whose position and target coincide has no direction (`Camera::forward` would answer
`+Z`), a non-positive focal length or sensor width is no field of view
(`CameraView::horizontal_fov` says so once, for every consumer), and a non-finite number is not
geometry. The roll and up-vector note above applies unchanged — `CameraView` carries neither.

**Abstention, never a default.** `OperatorContext::camera` is `None` — and the operator then does
nothing — when the style names no camera and describes none, when it names one the session's
calibration does not hold, when the calibration holds that camera with extrinsics but **no
projection** (the metric reads the pose through a field of view, and the daemon will not pick
one), or when the geometry it carries is not a view. A fabricated default camera would silently
stage the shot against a view nobody asked for.

### What this does not establish
**The Blender addon now asks for this, and the shipped client is one of the two that can stage.**
`ADD-11` converts the scene camera's position, look-at and lens and sends them as `Style::view`,
so the daemon's preference for geometry (`DMN-14`) is reachable from the shipped addon rather
than only from a hand-written client.
`test_a_session_staged_by_the_scene_camera_differs_from_one_staged_by_the_calibration` drives
three sessions through a real `mocap serve` with the same eight pushed frames and asserts all
three differ: geometry against calibration by **0.3465** rad per component at worst, geometry
against unstaged by 0.1870, calibration against unstaged by 0.3034 — the third arm proving the
calibration route was live, so the comparison is between two staged sessions and not against a
dead one. A calibration camera name still wins and travels alone, because sending both would
stage for the scene camera instead of the camera the user picked. The addon still has no UI for
`PushCalibration` (`ADD-5`), so it cannot populate the camera table itself.

**No camera-staged output has been looked at by anyone.** What is asserted is that the operator
fires, abstains when it should, and leaves `s = 0` alone. `mocap-style`'s silhouette metric is a
**proxy** for "reads clearly", measured on synthetic poses; an improvement in it is not a judgement
that the staged motion reads better, and no artist has reviewed a staged take.

## The session's rig, described

`Command::DescribeRig { skeleton_id, session }` is answered with `Reply::Rig(RigDescription)`
from the session's rig, or from `DaemonConfig::rig` when it names no session (`DMN-13`, `CORE-8`,
`CORE-11`): the rig's joints in **topology order**, so index `i` is
`pose.rotations[i]` and `Curve::Bone(i)`, each with its group mapped onto `protocol::JointGroup`,
plus the rig's face set. This is the copy a client no longer has to keep: the Blender addon
carries the Canonical Rig's grouping in `clip.py` to partition a bake into layers, and two copies
of a partition are two things that disagree after a rig change.

**mocap-core cannot name `mocap_rig::rig::Group`** — it depends on no workspace crate — so the
protocol declares `JointGroup` with the same snake-case spelling the rig description files use and
says the answering side converts. `server::joint_group` is that conversion, exhaustive on purpose:
a group added to the rig fails to compile here rather than silently describing a joint as
`JointGroup::Other`, which is the one group a client cannot place in a layer. The inverse
conversion lives in `mocap-retarget` (the builder of `CORE-10` needs it), and the two are asserted
to be each other's inverse here, because this is the crate that depends on both.

**Advertised and implemented in the same change.** `capability::DESCRIBE_RIG` is in
`CAPABILITIES` now. The pairing is a contract in both directions — a capability may not be
advertised while the command behind it is unimplemented, and an implemented command may not go
unadvertised, since a correctly written client would never send it — and
`the_additive_commands_are_advertised_exactly_when_they_are_implemented` holds both. Since
`ADD-3`, `bake_reduce` is advertised too, since `CORE-13` so is `session_armature` — the
first to gate a *payload* rather than a command — since `DMN-21` `session_align`, with
`align_rapier` in a build with the solver, and since `ADD-2` `body_stream`; the same test
holds each of them to the same
contract (*Reduced keys on a bake* and *A session drives an inline armature*
below).

**The command names a session (`CORE-11`).** `Command::DescribeRig` carries
`session: Option<SessionId>`; with `Some`, the skeleton described is that session's own character
(`crate::stages::session_rig`), and with `None` — which is what a client predating the field
sends — it is the daemon's rig, as before. A client that supplied a character through
`SessionOptions::target` could otherwise not read its layout back at all: its character is a
`skeleton_id` this daemon does not hold, and the refusal was honest and useless. An unknown
session is refused with `no session {id}`, the same way every other session command refuses one.

The session's rig is **rebuilt from the description** rather than held beside the stages:
`mocap_retarget::target::build` is a deterministic function of `SessionOptions::target`, which
the session keeps, so a describe needs no new per-session state and nothing that can fall out of
step with the stage actually driving the character. A describe is a rare command; a second copy
of a derivable rig would be permanent. What this does **not** reach is the daemon-wide character
(`DaemonConfig::retarget_onto`): that one is installed as a stage factory and the `TargetRig`
behind it is not recoverable from the config, so a daemon pointed at a character still describes
its canonical rig. Naming the session is what a client can act on, and it is what landed.

**No capability for the field.** `describe_rig` already gates the command, and an additive
*field* is ignorable: an older daemon skips the session and answers about `skeleton_id`, which is
why the id still travels and is still echoed — a client asking an older daemon about its
character names a skeleton that daemon does not hold and is refused rather than handed the
canonical rig under its character's name. `capability::ADDITIVE` is unchanged, so the pairing
test is unchanged.

**The rest geometry is joined here (`CORE-12`).** `RigJoint::rest` is
`{ head, tail, parent }` — rig space, metres — and the daemon fills it for the same reason it
converts the group: `mocap-core` names no workspace crate, so it declares the shape and cannot
reach `mocap_rig::rig::Joint`'s rest pose. `head` is the rig's `rest_head`, `tail` is
`rest_head + rest_rotation * (0, length, 0)` — **the one place that derivation is written for the
protocol**, and it matches `mocap_rig::kinematics::WorldPose::tail` rather than restating it
differently — and `parent` is the rig's own index, which already indexes the joint list being
described. A profile's absent bone is therefore not a hole in the answer: `Rig::with_profile`
reparents its children to the nearest kept ancestor before a describe ever sees the rig, so 53
joints carry 53 valid parents and nothing points past the end.

Why it had to come from here at all: a client cannot ship a copy of the rest pose, because a
session's character may be 53 joints or its own (`CORE-10`, `RIG-5`) and a shipped 55-joint rest
would be wrong for exactly the characters a fit exists for. `describe_rig_is_advertised_and_answered_over_the_socket`
checks all 55 joints' heads, parents and lengths against the rig the daemon holds;
`a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else` describes the daemon's rig
and a character whose leg group is `1.25` with both leg bones renamed, and recovers `1.25` from
the two descriptions' summed leg chains — a proportion fit computed over the socket from the
reply alone, which is the measurement `ADD-2` could not take.

**Two spellings name the rig and both answer.** `PoseFrame.skeleton_id` carries the *topology* id
(`topology::CANONICAL_BODY`), which is what a client reads off a pose; the rig's own `name` is what
a rig description file calls it. The reply echoes the id that was asked for, so a client can key
what it gets by what it sent. **The length is not a constant**: `RIG-5`'s toe-less profile drops
`toe_l`/`toe_r`, so the same `skeleton_id` describes as 55 joints or 53, and nothing in the answer
names a count.

### What this does not establish
**A client has read a rig description, and this is no longer the gap it was.** `ADD-8` changed
the addon to ask, deleting its mirror of the Canonical Rig's grouping, and asserted it against
the real `mocap serve` — including the 53-joint toe-less answer reached through the protocol
rather than simulated; `ADD-9` then made bone matching follow a described rig's joints. What is
still unconsumed is narrower: the addon's own UI maps bones against the canonical name list, so
a connected session's rig is not yet what the panel, the applier or the bake writer index by. A
session can now be given an *imported* armature as well as a diff (`CORE-13`, *A session drives
an inline armature* above), and such a session describes as the armature's own joints — but the
armature in that evidence is assembled by a test, so "a client reads back the layout of the
character it configured" still does not mean a **client** has configured an imported one.
`a_client_that_supplied_a_character_reads_back_its_joints_and_groups`
is the assertion, over a real socket, including the 53-joint toe-less case and its rest
geometry; a daemon-wide character (`DaemonConfig::retarget_onto`) still describes as the
canonical rig. **A fit has now been computed in Blender as well as over a socket.** The
proportion test above measures two descriptions this daemon produced, which is the protocol half
of `CORE-12`; `ADD-2`'s half landed with it, and the addon's
`test_a_fit_the_addon_computed_is_applied_by_the_real_daemon` fits a real Mixamo armature, sends
it as `SessionOptions::target` and recovers 1.25x legs from this daemon's second description with
the arms unchanged. What a fit still does **not** carry is the root's rest offset, which is the
one quantity only `TargetProportions::scale` holds and which that fit deliberately leaves at the
identity.

### What the 2026-12-07 changes leave untrue

`CORE-10`, `CORE-11`, `CORE-12`, `DMN-11`, `DMN-12`, `DMN-13` and `DMN-14` are protocol surface
and daemon behaviour, each tested. None of them moves the things this spec has been saying all along, and
they are worth restating plainly rather than letting six landed items read as progress towards
them:

- **No *imported* character has ever been driven** (`IO-6`). Nothing in the workspace imports an
  armature, so every character in this evidence — daemon-configured or session-named — is the
  Canonical Rig's own bone list renamed and reproportioned.
- **The post-processing pass is partial, and runs on a pose nothing has physically aligned**
  (`DMN-11`, which has since landed): the Live path now has the temporal cleanup and the
  deformation channels; it does **not** have the IK re-application or the contact locking, which
  are off by default — available per session since `DMN-15` for a source at or below 30 Hz, and
  off pending `DEC-11` rather than for the 415 ms debug figure that originally excluded them —
  and by default there is no physics alignment for any of it to follow — `DMN-20` made one
  available per daemon, off by default (*Physics alignment*).
- **No client's UI follows the rig it has read.** The reading itself landed (`ADD-8`, `ADD-9`,
  above), session-named included; what is left is that the addon's Character setup still matches
  bones against the canonical name list, which is honest while nothing is connected and stale
  once something is.
- **No engine has consumed the feed.** No engine has been chosen, there is no engine-side plugin,
  and nothing outside this repository has read the stream or a recorded clip.
- **No real device has ever been probed**: the GPU probe is the null one, so every GPU figure is
  *unmeasured* rather than zero.
- **The Live verdict stays *undecided*.** There is no device figure to measure the budget
  against, and nothing here changes that — `DMN-11` added per-frame work to a budget that has
  nothing to be checked against. The one per-frame figure it does carry is now a release
  measurement (`DMN-15`: 4.52 ms p50, 18.0 ms p95 for the step it excluded) rather than the debug
  415 ms, but a CPU figure on this machine is still not a budget verdict while the GPU side is
  unmeasured. `DMN-15` has since made that step an option and left it **off**, for exactly this
  reason: the option is a measurement this crate can defend, the default is a verdict it cannot.

## Reduced keys on a bake (`ADD-3`)

`Command::Bake`'s `reduce: Option<ReduceOptions>` is honoured. `None` — and every client that
predates the field — is the dense stream this daemon has always sent. `Some` makes the job send
one `Event::BakeKeys { job, keys }` **before its first `Event::Pose`**, carrying the frames each
curve has to be keyed on, and then stream the poses exactly as before.

**The algorithm is not here.** `jobs::keys` calls `mocap_retarget::clip::reduce` and translates
its answer into the protocol's numbering; that is all it does. `reduce` is a fixed point, so a
second implementation — in this crate, or in a client — would be a second answer to a question
that has one. `mocap-daemon` already depends on `mocap-retarget`, so this took **no new
dependency** (`tools/check_deps.py` is unchanged and passes).

Two decisions worth stating, because both could have gone the other way:

- **The key set is computed over the frames the bake will deliver**, range and step already
  applied, not over the whole take. A key naming a frame the client is never sent is a key it
  cannot place; and reducing over undelivered frames would measure motion the client cannot see,
  so the keys it *did* get would not reconstruct what it was given.
- **The indices are the take's own `frame_index`**, not the clip's `0..n`. That is the only
  numbering both sides can name a frame in — it is what `PoseFrame` carries — and it is why
  `a_reduced_bake_sends_the_key_set_the_retargeter_resolved_before_its_poses` bakes the range
  `4..20`: the two numberings are then disjoint, so a missing translation cannot pass.

**The poses stay dense**, which is what makes the capability additive in the only sense that
matters: advertising it adds an answer and withdraws none. A client that ignores
`Event::BakeKeys` receives the same correct take it would have received before, and the key set
is an instruction about *keys*, not a decimation of the stream. That is also why the
cancellation check runs before the reduction and not only per pose: the reduction is
`O(frames × curves)` work between the last progress report and the first pose, and a client that
cancelled during the solve would otherwise wait it out.

Measured, so the item's premise is on the record rather than assumed:

| Fixture | Frames | Keys | Dense keys | Where |
| --- | --- | --- | --- | --- |
| One pose held, 24 frames, range `4..20` | 16 | 112 (2 per curve) | 896 | `jobs.rs` |
| One joint turning at a constant rate (`write_take`) | 30 | 168 | 1680 | `tests/protocol.rs` |
| `mocap rollout --clip walk`, through a real `mocap serve` | 70 | **1338 (34.1%)** | 3920 | `addons/blender/tests/test_daemon_launch.py` |

The first two are constructions whose reduction is known in advance — a constant curve and a
constant-rate rotation are exactly what a chord reproduces, so `reduce` has to answer two keys —
and they are there to tell a working reduction from a dropped field, which random per-frame
poses cannot: at a 1 mrad tolerance a reduction of noise drops nothing, so the dense and the
reduced answer would be the same. The third is the only figure with real motion behind it, and it is the one to
quote. `a_lossless_reduction_keys_every_delivered_frame` is the other end: at
`ReduceOptions::lossless` every delivered frame is a key, so the tolerance is honoured rather
than a key count being aimed at.

## Tests that cannot flake on the scheduler (`DMN-18`)
The worker-thread tests used to report a thread that had not been scheduled in the same words as
a job that had really stopped. Reproduced deliberately, by pinning 20 CPU spinners and the test
binary to one core (`--test-threads=1`, **load average 22–42 on 12 cores**): at HEAD **4 of the
6** `src/jobs.rs` tests failed in **123.45 s** —
`a_bake_job_streams_the_requested_range_and_completes`,
`a_retarget_job_writes_a_clip`, `a_zero_step_is_clamped` and `transfer_jobs_are_reproducible`,
every one as `job N went silent without reporting an outcome` or bare `silent`. Starving them
harder (the same spinners plus `nice -n 19`, load 53–61) took it to **5 of 6 in 400.30 s**, and
the threads told the rest of the story: `job-3`, `job-5`, `job-7` and `job-9` were all still
running when the tests that started them had panicked and moved on. The jobs were not silent,
they were starved, and the suite said the one thing that would also be said of a deadlock.

**The fixtures are synchronous now.** That is the strongest of the three routes the item offered,
and it was reachable: `Job::start` owns a thread, but the job *body* never did — `jobs::run`
already took `send` and `cancel` as parameters, so the only thing in the way was the four lines
of outcome mapping inside the spawned closure. Those are now `jobs::report`, which `Job::start`
calls on its thread and the tests call on their own. A test that waits on no other thread has no
deadline to expire and nothing to misreport; a job that really hangs hangs inside the solve, in
the test's own backtrace. Cancellation went the same way: the cancel flag is set from inside the
first progress callback, so the next callback is the one that refuses to continue — the old
version arranged that with a one-slot outbox that parked the worker until the test drained it,
a thread-timing trick for a decision that is not about timing. One test keeps the thread,
`a_started_job_runs_on_its_own_thread_and_is_joinable`, and waits for it with `Job::join`, which
has no deadline at all: it drains the outbox only after the join and only through a closed queue,
so no pop can wait either. Under the same one-core harness that failed 4 of 6 at HEAD, all
**7 pass in 714.97 s** — the suite now finishes the work the timeouts used to abandon, and under
the `nice -n 19` variant it was still progressing through its first test 47 minutes in: slow,
never misreported.

Over the socket there is no such seam — the daemon's threads are the product — so there the rule
is that **a budget bounds silence, never the work**, and a wait that could be legitimately silent
is given something to watch. `take_replay_is_recorded_identically` had nothing to watch: it
subscribes to no stream, so between `StartCapture` and the `Finished` it waits for there is no
event at all, and a 10 s budget on silence was a 10 s budget on the whole replay. Its liveness
signal is the session's own counters instead — `wait_until_accounted` polls `ListSessions` and
fails only when `frames_in` and `frames_out + dropped` stop moving, naming the count and state
it stopped at. That also makes the
test's own assertion exact rather than lucky: all 40 frames are through the pipeline and in the
writer before the recording is stopped, instead of relying on `Session::stop_recording`'s own 5 s
drain to catch up (which remains a wall-clock bound in the *daemon*, and a separate defect).

The counters alone were not enough, and the measurement says why: under the harsher one-core
harness (20 spinners plus `nice -n 19`) the rewritten test still failed, with **10 frames in and
0 of 40 out** after 10 s — a session thread on a sliver of one core had not finished a single
canonical solve, and no deadline can tell that from a stall. So the work came out of the fixture rather than the deadline going up: what this test
asserts is the *recording* path, which sits upstream of the mapper, so it now runs with a mapper
that produces no poses (`Slow(Duration::ZERO)`), a frame costs microseconds, and the 10 s stall
budget bounds stalling by orders of magnitude rather than by a guess. The default stages are
exercised where poses are actually asserted — `pushed_frames_become_poses_and_engine_output`,
`a_live_session_records_an_engine_clip` and `tests/causality.rs`. The test takes **0.25 s**
unstarved and **passes in 243.63 s** under that same harsher harness.

`wait_for` says which silence it found — nothing at all, or *n* events and then a stop — and the
three remaining clock-bounded waits are bounded by observed progress rather than by elapsed time:
the back-pressure helper fails only when the session's counters stop moving and names the count
it stopped at, the Live pose wait asks the session whether the missing poses were *dropped*
before blaming the pipeline, and the governor wait is bounded by **2000 pushed frames** rather
than by 10 s. The `Shutdown` test no longer polls a flag for 5 s: it joins the listener threads
with `Daemon::wait`, which is both deadline-free and the stronger assertion.

## Verification
- **Causality gate** (`causality` module, `tests/causality.rs`): the check [modes](../../docs/modes.md) requires of every Live model — perturb frame *t + k* and the output at *t* must not change for *k >* the declared lookahead. It is a reusable harness over `pipeline::Stages`, not a test of one model: a future Live model is covered by pointing `DaemonConfig::stages` at its factory. Outputs are matched by the frame they claim to describe, so added latency is not mistaken for lookahead, and the default tolerance is exactly zero because causality implies identical output, not merely close output. Today's Live path — the default stages, which are `PostMapper` over `StyledMapper` over `CanonicalMapper` over `LiveSolver` — holds at tolerance zero, with one and with several tracks per frame, at `s = 0` and at `s = 1` with squash/stretch, and with a camera named. The post-processing pass (`DMN-11`) is inside every one of those configurations — it is part of `default_stages`, and `camera_staged`, the one hand-built factory in the matrix, carries it too so the matrix gates the shipped path rather than a post-free copy of it — and `src/stages.rs` adds a run over a clip that **plants contacts**, so the contact locks and the IK re-solve are gated rather than left inert (`tests/causality.rs`'s random poses never touch the ground and produce no contacts at all). Every configuration compares a non-zero number of outputs (126 comparisons at lookahead 0 and 110 at lookahead 2, over 30 outputs each, for each of the **four** factories — default, camera-staged, retargeting onto a daemon-configured character, and retargeting onto the character the *session itself* named (`DMN-12`) — at each of the three styles: **twelve** configurations per lookahead, a count the test now asserts so that a factory or a style dropped from the matrix fails rather than quietly narrowing the gate), which the gate asserts rather than trusts. The engine feed is **inside** the harness rather than beside it: the resampler is a stage, so the same run checks its samples. The factory that switches the IK re-apply on (`DMN-15`) is gated separately rather than added to that matrix, because the matrix also asserts that every factory in it is bitwise `default_stages`' mapper and this one deliberately is not: `the_ik_re_apply_at_thirty_hertz_is_causal` gives it the same tolerance-zero gate at `s = 0` and at `s = 1` with squash/stretch, at both lookaheads, over a clip that **plants contacts** so the solve and the locks are inside the gate — four configurations, a count that test asserts too, and a check that the step changes the poses at all so the gate cannot pass on an inert step.
- **Determinism**: a Take through a Transfer job twice gives bit-identical poses, the same poses resample to bit-identical engine samples twice over, and at `s = 0` the mapper's style step is exactly the unstyled path — which since `DMN-11` is the plain solve plus the rig's channel clamp **post-processed at `s = 0`**, with no deformation channel written at all (asserted exactly, not nearly). `s = 0` is physical realism, so the style step must be a no-op rather than a small perturbation; the post pass is not a style step, which is why it is in the baseline on both sides.
- **Back-pressure**: both policies are asserted at the queue level, including the boundary where the queue is exactly full (Live drops exactly one and stays at capacity; Transfer blocks, preserves order and never drops), and again at the session level through the mode.
- **Budget governor**: the quality ladder's floor and ceiling, recovery requiring sustained
  headroom, the evaluation interval as a rate limit, VRAM-only pressure, tier reservation at the
  exact cap, and that a ladder step reaches the extraction stage and the frame metadata.
  A new governor is asserted to start on the named hysteresis constants, including the window
  depth, so a value changed in one place and not the other fails. The null
  probe reports unmeasured and *not* zero, and an unmeasured figure is asserted never to read as a
  satisfied cap — no GPU numbers in the status, no `over_budget`, no tier refused against an
  unknown total — which is the daemon-side half of the *undecided* Live verdict.
- **Budget governor under load** (`governor::ScriptedGpu`): a scripted profile — idle, a sustained
  climb into pressure, then sustained headroom — driven at the daemon's own one-second interval,
  with the whole trace of ladder changes compared tick by tick so a reaction at the wrong time
  fails rather than merely ending in the right place. Over it: the ladder steps down one rung per
  interval under pressure; `over_budget` is asserted on **every** evaluation against a cap check
  computed from `LiveBudget` rather than from the governor, so a cap is never exceeded silently
  and never claimed when it is not; recovery takes five seconds of continuous headroom and then
  another five per further rung, because a step up clears the clock. Separately: pressure arriving
  a hundred times faster than the interval buys one rung per interval and not one per evaluation,
  while pressure that *lasts* still reaches the floor; and VRAM pressure with the GPU idle steps
  the ladder on its own signal.
- **The hysteresis, each part pinned by a test** (`DMN-10`, over the measurements `DMN-5` made):
  the ratchet — twenty seconds of a load oscillating across the cap end at the floor with zero
  rungs given back, and with `reset_recovery_on_pressure` off the *same* load climbs back
  through the oscillation, so the chosen policy is pinned against the one it rejects; the down
  direction — one over-cap sample is a rung at the default hold of zero, while a three-second
  hold makes the same pressure wait three seconds and makes the oscillating load step not at all;
  `recover_after` — with the hold at zero the oscillating load changes rung on all twenty
  evaluations, nineteen direction changes, which is what five seconds buys said as a number;
  `RECOVERY_FRACTION` as a dead band — a load above the margin but under the cap holds its rung
  for thirty evaluations and climbs only once it is under the margin; and the frame-time window —
  after 200 frames at 100 ms on a 33 ms deadline, `FRAME_TIME_RECOVERY_SAMPLES` frames at 5 ms are
  needed before there is headroom, asserted against the *derivation* (window depth minus the six
  samples a p99 tolerates) rather than against the observed number, with
  `frame_time_window_duration(30.0)` = 19.8 s ≈ 4 × `DEFAULT_RECOVER_AFTER` as the duration that
  implies.
- **VRAM in both directions** (`DMN-9`): a session at exactly its VRAM cap, and one at nine
  tenths of it, hold their rung however long the other signals stay quiet; under the margin the
  rung comes back on the ordinary hold. Unmeasured VRAM, and a used figure with no total, do not
  block recovery — the probe seam's abstention, asserted on the recovery side too.
- **Driving a character** (`DMN-8`): a session given a target produces poses carrying that
  character's skeleton id, end to end through `Session` and a subscriber, and different poses from
  the default stages — which are asserted to stay canonical, so the comparison cannot pass
  vacuously. `DaemonConfig::retarget_onto` is tested through the factory it installs. At `s = 0`
  the retargeting session is **bitwise** the unstyled path retargeted — the canonical solve
  post-processed at `s = 0` since `DMN-11` — which is what pins that the stage adds no style of
  its own; the same frames onto the same character twice are bit-identical,
  warm start and all; and the causality gate covers the factory at tolerance zero, both in
  `src/stages.rs` and as the third factory in `tests/causality.rs`, with a companion test pinning
  that the factory really retargets — otherwise the gate would pass for a factory that stayed
  canonical.
- **The post-processing pass** (`DMN-11`): the per-frame style first — one `PostMapper` whose `s`
  alternates frame by frame writes channels on the hot frames and *exactly* zero on the cold
  ones, which a construction-time temperature could not do; `mocap-retarget` asserts the same at
  the pass's own boundary, re-asserts that the contact lock takes the same residual out at
  `s = 0` as at `s = 1`, and pins that a `Pipeline`'s temperature still defaults to 1.0 so no
  bake moved. Then the pass itself: at `s = 0` the shipped Live path is **bitwise** the canonical
  solve post-processed at `s = 0` with no style stack — at mapper level and through a real
  session — with every channel asserted exactly zero, and a companion test showing that path is
  *not* the bare solve, so neither can pass for a pass that does nothing. Above zero the channels
  are written. The residual is measured rather than claimed (*The post-processing pass* above has
  the figures). The two exclusions are asserted rather than asserted-away: the shipped profile is
  pinned to have the IK re-apply and the checks off, to run **no** solve and to pass the solver's
  contacts through untouched while still reporting the skate, and the same profile with the
  re-apply switched **on** is asserted to reduce that skate — so the exclusion rests on cost and
  not on the step failing. The checks are asserted to cost the output nothing when switched off, per-track state is asserted not to couple two performers in one frame, and
  the gate runs at tolerance zero over a clip that plants contacts as well as over the whole
  factory matrix — with a companion test pinning that every factory in that matrix really carries
  the pass, otherwise the gate would pass for the post-free path `DMN-11` found.
- **The character a session names** (`CORE-10`, `DMN-12`): over a real socket, a client creates a
  session carrying a *description* — nothing in the test builds a `TargetRig` — the session
  listing names that character and the poses carry its skeleton id. The resolution order is
  asserted in one test on all three rungs (the session's own character over a daemon that was
  given a different one, the daemon's when the session names none, canonical when neither does),
  and a session-supplied character is **bitwise** the daemon-supplied one for the same
  description, which is what "one description, one character" means. A non-conformant description
  is refused with the conformance report as the message — both through the dispatch and over the
  socket — with the session table asserted empty afterwards, and a schema this build does not read
  is refused before any of it. The gate covers the session-supplied factory at tolerance zero,
  both in `src/stages.rs` and as the fourth factory in `tests/causality.rs`, with a companion test
  pinning that the description really reaches the retarget (and that the same factory stays
  canonical when the session names nothing, so it cannot pass for a factory that retargets
  whatever it is handed).
- **Engine output**: the feed comes out at a fixed rate on the session clock whatever the arrival rate is; the late case emits its backlog at exact grid times and the early case is decimated; a stale pose is dropped; **no system bone reaches the feed** — asserted against `Rig::system_bone` and against contacts, with the poses stream's own effector names checked first so the assertion is not vacuous; the feed is Y-up metres and explicitly not Blender's Z-up. A recorded session produces a `.glb` `mocap_io::gltf::read_glb` accepts with a keyframe per recorded sample, and a stop mid-capture leaves that clip complete while the session keeps running. The causality harness runs over the feed too, comparing both the samples' poses and their grid timestamps, and catches an engine output that interpolates towards a pose it has not seen (`harness_catches_an_engine_feed_that_looks_ahead`).
- **The style stage's camera**: a resolved camera makes the `stage` operator **live** — the styled
  mapper's own output at `s = 1` differs from its output with no camera, both sides styled, so the
  assertion cannot be met by exaggeration alone — and end to end, a calibration pushed into a
  session changes that session's poses. An absent name, an unknown name and a camera without a
  projection each reproduce the no-camera output exactly, which is the abstention asserted rather
  than described. With a camera resolved, `s = 0` is still bitwise the unstyled path (the search
  runs and writes nothing), the same frames stage identically twice, and a later calibration
  replaces the cameras rather than adding to them. The causality gate runs the styled stages with
  a resolved camera as a second `tests/causality.rs` factory, at tolerance zero and at both
  declared lookaheads, with a companion test pinning that this factory really stages — otherwise
  the gate would pass for an operator that never fires, which is the state `DMN-6` found.
- **The geometry on the message** (`DMN-14`): a session with **no calibration at all** stages
  because the style carried a camera, which is the case `DMN-6` left inert; with both a name and
  geometry the geometry is what is staged for, asserted against a calibration that really resolves
  that name to a *different* camera (and against the name-only output, so the baseline is not
  vacuous); geometry that is not a view — zero focal length, zero sensor width, a target
  coinciding with the position, a non-finite coordinate — reproduces the no-camera output exactly;
  `s = 0` is still bitwise the unstyled path with a described camera; and the stage is causal at
  tolerance zero with one.
- **The default stages style**: a *default-configured session* — built from `pipeline::default_stages`, which is what `DaemonConfig::stages` is — produces different poses at `s = 1` from a session built on a plain `CanonicalMapper`, and bitwise identical poses at `s = 0`
  (`a_default_configured_session_styles_at_s_above_zero`). The comparison is against a hand-built
  unstyled pipeline rather than against the default factory, so a default that reverted to an
  unstyled mapper fails it instead of passing vacuously; the same restructuring is why the
  mapper-level `s = 0` assertion compares `default_stages` with `CanonicalMapper` and not with
  itself. `DMN-6`'s end-to-end calibration test now runs over the default stages too, so the
  staging operator is exercised on the path a client gets.
- **The rig described** (`DMN-13`): the answer is the rig's own joints in topology order with
  every joint carrying a group other than `Other` (so a client can place all of them in a layer),
  the face set, and both spellings of the id; the toe-less profile describes as 53 joints and the
  canonical one as 55 under the *same* id, so nothing assumes a count; an unknown `skeleton_id` is
  an `Err` naming it rather than the canonical rig under another name; the capability is asserted
  present in a real handshake and the command answered over the socket; and the two group
  conversions are each other's inverse for every group the rig has.
- **The reduced bake** (`ADD-3`): off the socket, in `src/jobs.rs`, the key set arrives before
  the first pose (asserted on the event *sequence*, not by timing anything), its indices are the
  take's numbering over a range chosen so the clip's own numbering is disjoint from it, the pose
  stream is still dense, a bake that asked for no reduction sends no key set at all, and a
  lossless tolerance keys every delivered frame. Over the socket,
  `a_reduced_bake_sends_its_key_set_over_the_socket` asserts the capability in a real handshake
  and the ordering as the client *reads* it — a pose before the key set fails — plus that every
  key names a frame that was actually delivered. The end-to-end figure, with the addon as the
  consumer and a take the `mocap` binary wrote itself, is
  `test_the_real_daemon_reduces_a_bake_and_sends_the_key_set_before_the_poses` in
  `addons/blender/tests/test_daemon_launch.py`.
- **Protocol**: `tests/protocol.rs` over real sockets; the handshake, version negotiation in both directions and the request/event interleaving also have unit coverage against a scripted peer.
- **Refusals**: all three refusal paths — an incompatible protocol major, a first message that is
  not `Hello`, and a message that does not decode — are exercised over a real socket and asserted
  on the `RefusalKind`, never on the wording. Coverage is enforced two ways: `ServerMessage::Refused` makes `kind` a mandatory field,
  so a refusal without one does not compile, and `every_refusal_site_in_the_server_names_a_cause`
  reads `src/server.rs`, requires each construction to name a cause other than `Other`, and pins
  the resulting list — so a new refusal site fails the suite until it has a cause of its own and
  the clients have been taught about it. `Client` surfaces the kind on `ClientError::Refused`, so a
  Rust client branches on the same thing the addon does.
- **The worker-thread fixtures do not depend on the scheduler** (`DMN-18`): the job tests in
  `src/jobs.rs` run the job on the test's own thread through `jobs::report`, so there is no
  deadline in them to expire; `tests/protocol.rs`'s waits are bounded by *silence* and are given
  something to watch, and its three remaining clock-bounded waits are bounded by observed
  progress instead — see *Tests that cannot flake on the scheduler* above.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `DMN-15` | **Whether Live takes the IK re-apply *by default*, which is a claim about a machine — and [DEC-11](../../docs/adr/dec-11-reference-machine.md) has now answered it as far as it can be answered.** The step itself has landed as an option — `session_post_options_with` carries it at or below `MAX_REAPPLY_IK_SOURCE_HZ` (30 Hz), a faster source is refused by name, the bitwise and causality assertions hold on the step-on path too, and the 60 Hz **18.0 ms p95** against a 16.667 ms budget is recorded as the stated limit (*The IK re-apply is available per session* above). What is **not** decided is the default, and it cannot be decided here: every figure holding it off — 4.52 ms p50, 35.7 mm → 4.0 mm of skate, back-pressure unchanged at 30 Hz — was measured in release on this development box, and the GPU side of the same budget is still *unmeasured*. **Settled as far as this workspace can settle it**: DEC-11 ruled that no reference machine is confirmed and that a Live verdict stays *undecided*, so the step stays an **option, off by default**, and that is now a consequence of a taken decision rather than a pending question. This row reopens only if DEC-11 is **superseded** by a record naming a machine, at which point every figure here is re-measured there and `session_post_options` either turns the step on by default for a 30 Hz source or records that machine's own reason not to. | [DEC-11](../../docs/adr/dec-11-reference-machine.md), superseded | P4 |
| — | **Remote daemon support** and its security implications. | Out of scope; non-loopback addresses stay refused, and [`DEC-36`](../../docs/adr/dec-36-remote-daemon.md) records it as a decision rather than a deferral — following [vision](../../docs/vision.md)'s non-goal, "Cloud service or multi-user product; this is a local, personal toolchain". The protocol staying unauthenticated is sound **because of** that ruling; any future remote support is a security design task first. | [`DEC-36`](../../docs/adr/dec-36-remote-daemon.md) | P4 |

## Open questions
- ~~`protocol::Style` names a camera and describes none~~ — answered: the geometry is on the
  message (`CORE-6`) and this daemon prefers it (`DMN-14`, *The geometry on the message wins*). A
  client whose camera is not a capture camera can ask for staging; the shipped addon still does
  not (`ADD-2`, `DMN-6`).
- ~~Single process vs separate extraction and mapper processes~~ and ~~async runtime (tokio) vs
  threads and channels~~ — **both decided** ([DEC-9](../../docs/adr/dec-09-process-model-and-runtime.md),
  `DMN-3`): one process, threads plus bounded channels, no async runtime, which is what landed.
  The split stays *available* — the Perception Stream allows it
  ([DEC-22](../../docs/adr/dec-22-extraction-mapper-separation.md)) — it is the **default** that is
  decided. Reopened only by the shared GPU submission queue, which is a measurement nothing here
  can take.
- Remote daemon support and its security implications — **settled** by [`DEC-36`](../../docs/adr/dec-36-remote-daemon.md): out of scope, non-loopback refused.
