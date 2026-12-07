# 07 Blender Addon

Status: Python layer implemented, UI and packaging exercised in a headless Blender, the rig asked for rather than mirrored · Owner: freya · Last revised: 2026-12-07

## Principle
A **thin, pure-Python addon** with no native code. All computation lives in `mocap-daemon`; the addon only manages UI, scene data and a socket connection. This keeps GPU contexts and long-running work out of Blender's process.

## Connection
- Local socket (Unix domain socket / named pipe; TCP loopback fallback) to the daemon.
- Handshake: protocol/schema versions (mocap-core), daemon build info, capability list (supported backends, models, features). Incompatible major versions produce a clear error with instructions.
- The addon can **launch** the daemon as a subprocess (path configured in addon preferences) or attach to a running one; see "Launching the daemon" for the bounded waits and the failure messages.
- Messages: the Perception Stream / Body State / Character pose messages from mocap-core and mocap-retarget, plus a small control API: create session, select camera sources, start/stop capture, start/stop recording, load take, set style (`s`, text, camera), request retarget, request bake, shutdown. Encoding follows the daemon protocol decision; the addon needs a pure-Python decoder (a reason to prefer a simple encoding; see mocap-core).

## Threading
- Socket I/O on a worker thread feeding a thread-safe queue.
- A modal operator with a timer drains the queue on the main thread and applies updates to bpy data (bpy is not thread-safe).
- No blocking calls on the main thread; every long operation reports progress and is cancellable.

## Features
| Feature | Description |
| --- | --- |
| Connection panel | Launch/stop a daemon the addon started (path in the addon preferences), connection status, the daemon's capability list, the last error |
| Camera setup | Push the external capture system's calibration to the session, and show which of its cameras can stage. The source is still a plain text field and there are no thumbnails: that needs the capture system's listing (`ADD-5`) |
| Mode | Choose **Transfer** or **Live** per session |
| Live capture | Live mode: stream to a target armature in the viewport, with latency, quality tier and GPU/CPU/VRAM use indicators |
| Transfer | Transfer mode: process a Take with progress and cancel, then bake; Live takes can be re-processed in Transfer mode |
| Takes | Record, list, load, replay Takes; store as Blender Actions |
| Import | Import external mocap (BVH) as a Take to drive the mapper |
| Character setup | Choose target armature; name matching maps what it can and the bone-mapping UI (the Conformance panel) is where the rest is filled in, with a conformance report that warns on twist/helper bones, which are never driven; face blendshape mapping. See "Character setup, measured" -- *proportion fit* is still absent (`ADD-2`) |
| Style | Temperature slider `s`, text prompt field, camera selector, toggle squash/stretch. The camera is a *name*: only one from the pushed calibration resolves on the daemon, and a scene camera needs `CORE-6` -- see "The camera the addon can honestly offer" |
| Bake | Bake result to keyframes/Actions (including deformation channels as bone scale / shape keys) with range, step and interpolation options. Implemented as one Action per layer on its own NLA track, plus a confidence channel; see "The bake". Bone scale as a channel target waits on the deformation-channel declaration character setup still does not collect (`ADD-2`), reduced keys on `ADD-3`. |
| Debug | Toggles for the Physical Body, the fused skeleton and the confidence overlay. The toggles exist and are drawn; **no overlay is drawn from them** -- a viewport overlay needs a GPU draw handler nothing headless can exercise (`ADD-2`) |

## Data mapping
- Coordinate conversion Y-up ↔ Z-up and unit handling in one place in the addon.
- Rotations applied in the armature's rotation mode (quaternion preferred).
- Deformation channels mapped to custom properties / shape keys declared during character setup.

## Packaging and install
`tools/build_extension.py` builds the extension zip: plain CPython and the standard library, the
package's own files at the root of the archive (the layout `blender --command extension build`
produces), `__pycache__` and `*.pyc` left out, entries written sorted and with a fixed timestamp
so two builds of the same tree are byte-identical.

**The version tie is a build-time refusal.** The manifest's `version` is
`<protocol major>.<protocol minor>.<addon revision>`, so `PROTOCOL_VERSION == (0, 2)` demands
`0.2.z` and the shipped manifest says `0.2.0`. `check_version_tie` refuses anything else and
`build` calls it before writing a byte, so a protocol bump cannot ship as an extension claiming
the old protocol -- which matters because the handshake's compatibility rule is the protocol
major alone. `tests/test_packaging.py` pins both directions, and raising
`protocol.PROTOCOL_VERSION` to `(1, 0)` was tried: the build exits 1 with the version it wanted.

The daemon binary is distributed separately; the addon preferences hold a path to it and nothing
is fetched or checksummed (there is no binary to fetch yet -- see "Launching the daemon").

Install is asserted, not assumed: `tests/test_packaging.py` builds the archive, has Blender
validate it, installs it with `blender --command extension install-file -r user_default
--enable` into a throwaway `BLENDER_USER_RESOURCES` directory, and then starts Blender again to
check that the extension came up **enabled**, with `bpy.ops.mocap.*` registered, `Scene.mocap`
present with its property defaults, and its `AddonPreferences` reachable -- which is the only
place the preference path can be checked, since a checkout registered by calling `register()`
has no entry in `context.preferences.addons`. Supported Blender: `blender_version_min = "5.2.2"`
(DEC-10 below); the Blender every test here has run on is 5.2.3 LTS.

## Testing
- Protocol tests with a mock daemon in Python.
- The launch path and the handshake against the **real** `mocap serve` binary, outside Blender
  (`tests/test_daemon_launch.py`); it skips with a printed reason where the binary is not built
  or `MOCAP_BIN=skip`.
- Headless Blender run (`blender -b`) executing a scripted session against a daemon replaying a recorded Take, asserting resulting keyframes (`tests/test_headless_blender.py`).
- A second headless run for the UI: every operator and every panel's `draw` (`tests/test_headless_ui.py`).
- The built extension zip installed into a throwaway Blender configuration (`tests/test_packaging.py`).
- All of them skip with a printed reason where Blender is absent or `MOCAP_BLENDER=skip`.

## Faceit integration
Characters set up with [Faceit](https://faceit-doc.readthedocs.io/en/latest/) are the reference face target. Character setup detects Faceit/ARKit-named shape keys and maps them automatically; the addon writes the weights to shape keys (or the Faceit control rig) when baking. The addon matches Faceit's shape-key naming rather than depending on the Faceit addon being installed. Faceit's mocap/recording import is a fallback path, not required.

## Open question: which bones are keyed
Rigify-generated rigs have control bones on top of deform bones. Whether the bake writes to the meta-rig bones, the FK controls of the generated rig, or both (so animators can refine through the usual controls) is undecided (`ADD-6`). Until it is decided, the bake keys whatever bone the applier wrote: the pose bone at the joint's index by default, or the bone the character setup's map names when `use_bone_map` is on (see "Character setup, measured"). The map answers "which bone of *this* rig is this joint", which is a different question from "which bone of a Rigify rig should mocap drive", and that second one is still open.

## Rig baseline and deformation
Baseline is the Rigify human meta-rig as loaded by **Blender 5.2.2 LTS** (see the decision
below; `crates/mocap-rig/SPEC.md` and `canonical_rig.toml` still say 5.2.3 and are `RIG-7`'s to
correct). On bake, the Canonical Rig's effectors map to the IK controls of a Rigify-generated rig; deformation layer channels are written as bone scale, shape keys (including the deformation shapes) and, in Blender only, optional lattice/curve drivers. Of those targets the bake writes **shape keys** today, falling back to a `mocap_<name>` custom property; bone scale and the drivers need the channel declaration `ADD-2` collects. Animators can refine all of it with the usual Rigify tools.

## Role per mode
**Transfer** is the primary Blender workflow: results arrive as animation priors (layered Actions; *keyframe-reduced* is the part still outstanding -- see "The bake"). **Live** output targets a game engine; Blender can attach as a preview client but is not the delivery target.

## What has landed
The pure-Python layer of the addon is implemented; see [README.md](README.md) for the layout and
the test command. The `bpy`-free half is separated from the UI so it can be tested outside
Blender, and that is where everything verified lives.

| Module | State |
| --- | --- |
| `cbor.py` | Minimal RFC 8949 codec: ints, floats (16/32/64-bit on decode, 64-bit on encode), byte/text strings, definite-length arrays and maps, `true`/`false`/`null`. Tags, indefinite lengths, `undefined` and other simple values are rejected with a message rather than guessed at. |
| `wire.py` | The 4-byte little-endian length framing of `mocap-core/src/wire.rs`, with a `FrameReader` that reassembles frames across arbitrary `recv` boundaries and refuses a length over `MAX_MESSAGE_BYTES` before allocating. |
| `protocol.py` | `PROTOCOL_VERSION = (0, 2)`, the major-only compatibility rule, one builder per `Command` / `ClientMessage` variant in serde's externally tagged shapes, and `REFUSAL_KINDS` mirroring `RefusalKind::NAMES`. |
| `client.py` | Unix socket with TCP-loopback fallback, the `Hello`/`Welcome` handshake with version negotiation, socket I/O on a worker thread, a thread-safe queue drained on the main thread, queued sends, and a `CancelToken` on every blocking wait. |
| `convert.py` | The single home of the Y-up/Z-up and unit conversion, mirroring `mocap_core::math::blender`, plus the `[x, y, z, w]` / `mathutils` `(w, x, y, z)` adapters. |
| `faceit.py` | The canonical 52 in `mocap_core::topology::ARKIT52_NAMES` order, and case-, separator- and side-spelling-tolerant matching with a conformance report. |
| `clip.py` | The Python mirror of `mocap-retarget`'s `clip.rs`: `Clip::curves`' order, `clip::layer_of`'s rule and the Canonical Rig's 55 joint groups, so the bake writer can place a curve in a layer. `tests/test_clip.py` compares the joint list with `crates/mocap-rig/data/canonical_rig.toml` bone by bone. |
| `rigmap.py` | Canonical-joint name matching for an arbitrary armature, with the conformance report the UI edits: tolerant of case, separators, side spelling, zero padding and a small explicit synonym table, and refusing to guess a numbered spine segment. See "Character setup, measured". |
| `calibration.py` | Reads the capture system's calibration file into the `Calibration` `PushCalibration` carries, validates its shape field by field, and reports which cameras can actually stage. It never estimates anything. |
| `daemon.py` | Launching the daemon as a subprocess: bounded waits, readiness as the *socket* rather than the process, and every failure a message. See "Launching the daemon". |
| `runtime.py` | The process-wide connection state and the event dispatch the modal timer drives: the bake writer handed over when `Event::JobFinished` arrives, the session and job ids adopted from `Reply::SessionCreated`/`JobStarted`, the daemon's `Err` kept verbatim, and the handle of a daemon the addon itself started. |
| `ui/` | The eleven panels of the feature table plus the Conformance child panel, their nineteen operators, the scene properties and the addon preferences. Declarative; `bpy` is imported only from `register()`. |
| `ui/bake.py` | The bake writer: one Action per layer on its own NLA track, Faceit shape-key keyframes, deformation channels and the confidence channel. See "The bake" below. |

### Classifying a refusal
The handshake branches on `Refused`'s `RefusalKind`, not on its wording: an `IncompatibleVersion`
is a `VersionMismatch`, every other cause a `HandshakeError`. The substring match on
"incompatible" that used to decide this is **gone**, with no fallback to it — the whole point is
that a reworded reason must not change the classification, and a reason containing "incompatible"
for unrelated reasons must not read as a version mismatch. Both are tested, as is the version
skew in each direction: a cause this addon does not know, and a daemon that sends no `kind` at
all, both read as a plain refusal with the reason intact rather than breaking the handshake, so no
string match is needed to cover an older daemon either. `tests/test_protocol.py` reads
`RefusalKind::NAMES` out of `crates/mocap-core/src/protocol.rs`, so a cause added there fails the
suite until `protocol.REFUSAL_KINDS` knows it, and the `refused*` golden byte vectors come from
`ciborium` encoding the real type. `Undecodable` arrived that way: the daemon gained it in
`DMN-16` for a message it could not decode, this suite failed, and `REFUSAL_KINDS` learnt it.
It is the one cause that can also arrive *after* the handshake, because a framed message the
daemon cannot decode is answered and skipped rather than closing the connection, and it carries
no request id — the id is inside the bytes that failed — so it is reportable but never
correlatable with a pending request.

### The headless session, and the Blender it runs on
`tests/test_headless_blender.py` runs in `blender -b` on the installed Blender and passes. What
it proves, exactly: the addon's classes register in a real Blender; `mocap.connect` reaches a
daemon over a real Unix socket and completes the handshake; `mocap.create_session` sends a
`CreateSession` whose mode and take path arrive intact on the other side; replayed `Event::Pose`
frames drained on the main thread land on a real Rigify human meta-rig as pose-bone rotations and
a root location in Blender's axes, which Blender's depsgraph then evaluates; ARKit-named shape
keys receive their weights; and `mocap.check_character` reports rather than raising. Expected
values are computed in the test from the SPEC's conversion rule, not by calling `convert`.

It also runs `mocap.bake` twice and asserts what the writer put in Blender; see "The bake"
below for what that covers.

What it does **not** prove: anything about a real `.take`, or about the real daemon *from inside
Blender* -- including the daemon's own bake job, which is a different thing from the addon's
writer; the real `mocap serve` is covered outside Blender (`ADD-7`, "Launching the daemon"), and
it cannot replace the mock here because there is no recorded take for it to replay -- and **anything
about any Blender other than the one it ran on**: every session here has run on **5.2.3 LTS**,
so it says nothing about the pinned 5.2.2, which produced the baseline data and has never
hosted the addon. What `ui/` draws is `tests/test_headless_ui.py`'s, below. It skips with a
message where Blender is absent or `MOCAP_BLENDER=skip`, so CI without Blender stays green; the
conventions are `crates/mocap-io/tests/blender_gltf.rs`'s.

One bug in the session itself was found while `ADD-2` was being written and is fixed: it waited
for *messages drained* rather than *poses applied*, and the queue also carries the
`CreateSession` response and the `SessionState` event, so the loop could finish one pose early
and assert against a stale scene. It counts applied poses now.

### The bake
`ui/bake.py`'s `BakeWriter` is handed one `PoseFrame` per arriving `Event::Pose`, *after* the
pose applier has written that frame onto the scene, and keys the values back off bpy -- so
`convert` is still the single home of the Y-up/Z-up and unit conversion, as "Data mapping"
requires. Per kept frame it writes:

- the root bone's `location` (3 f-curves) and one `rotation_quaternion` per joint (4 each);
- one `value` curve per ARKit/Faceit shape key the character actually has, matched by `faceit`;
- every deformation channel the frame carries -- on a shape key of the same name where the
  character has one (the SPEC's "deformation shapes"), and on a `mocap_<name>` custom property of
  the armature otherwise. Channel-to-**bone-scale** mapping is deliberately absent: it needs the
  channel declaration character setup does not collect yet, which is `ADD-2`'s;
- and the confidence channel, below.

**The layer representation: one Action per layer, each on its own NLA track** `mocap:<layer>`, in
`Layer::ALL` order, named `mocap-<take>-<layer>`. The reasoning: Blender has no other construct
that lets an animator mute, replace or reorder one layer without touching the others, which is
the only thing `Clip::layers` being a *partition* is for; and because it is a partition, the
tracks compose back to the dense pose exactly -- an NLA strip in `REPLACE` blending replaces only
the channels its Action animates, so no two mocap tracks ever contend for one channel. The
writer leaves no active Action assigned, so the NLA stack *is* the result.

The `face` and `deformation` layers each animate two datablocks: the armature (jaw and eye bones;
the custom properties) and the mesh's `Key` (shape-key weights). That is not two layers -- a
Blender 4.4+ **slotted** Action holds one slot per animated datablock, so the layer stays one
Action and each datablock's own NLA stack gets a `mocap:<layer>` track pointing at it. There is
no legacy path to keep: from the pinned Blender on, `Action.fcurves` does not exist and
`action.layers[0].strips[0].channelbag(slot)` is the only way in.

The partition itself is **not re-derived**. `mocap-retarget`'s `Clip::layers` owns it, and
`clip.py` mirrors `Clip::curves`' order and `clip::layer_of`'s rule (root and non-hand, non-face
bones to `body`; hand and finger bones to `hands`; face bones and face weights to `face`;
deformation channels to `deformation`), together with the Canonical Rig's 55 joint groups.
`tests/test_clip.py` compares that joint list with `crates/mocap-rig/data/canonical_rig.toml`
bone by bone, so the mirror cannot drift silently.

**Keyframe reduction: the addon bakes dense, and the protocol is why.** `mocap-retarget`'s
`reduce` is the owner of the algorithm and a fixed point (`Reduced::again` returns its own
output unchanged), so re-implementing it here would be a second, divergent answer. The addon
therefore does not reduce -- and the daemon cannot hand it a reduction either, because
`Command::Bake` answers with a dense `Event::Pose` stream and nothing in `protocol.rs` carries a
key set. **Consequence:** a baked Action has one key per received frame on every curve, so a
600-frame take with a full face lands roughly 90 000 keys; animators get editable but dense
curves, and `docs/modes.md`'s "keys reduced to editable density" is not yet met by this path.
`step` is the only thinning available and it is a *decimation* in Blender's sense -- fewer keys,
unchanged timing -- not a reduction measured against reconstruction error. The two protocol
fields that would close this are named under "Protocol gaps the bake found".

**The confidence channel** is a `mocap_confidence` custom property, keyframed: one curve on the
armature object carrying the frame's *minimum* over joints (the worst-tracked joint), and one per
pose bone carrying that joint's own value. It is deliberately **not** one of the four layers --
`Clip::curves` has no confidence curve, and folding it into `body` would make the addon's
partition differ from `mocap-retarget`'s -- so it gets a fifth Action and a fifth track,
`mocap:confidence`. What a user sees: select the armature, and the Dope Sheet / Graph Editor
shows a `mocap_confidence` channel whose dips mark the low-confidence passages, with a per-bone
channel naming the joint responsible; scrubbing the timeline reads the value out in Object
Properties > Custom Properties. `PoseFrame.confidence` empty means "all 1", and an empty list
keys nothing rather than drawing a flat 1.0 curve the daemon never measured.

**Range, step and interpolation** are the Bake panel's `bake_start`, `bake_end` (exclusive; 0
means "to the end"), `bake_step`, `bake_interpolation` and `bake_confidence`. They go to the
daemon on `Command::Bake` *and* are applied again by the writer, so a daemon that ignores them
still produces the Action that was asked for. A kept frame lands on Blender frame
`1 + frame_index - start`.

What the session asserts, in real Blender: five Actions and five NLA tracks after a bake, each
layer's f-curve set *exactly* the curves the partition puts there (computed in the test straight
out of `canonical_rig.toml`, not by calling `clip.py`), every curve keyed on every frame of the
take with the interpolation asked for, the baked root location and bone rotations and `jawOpen`
weight and both deformation channels carrying the right values, the confidence minimum and the
dipping joint's own curve, the evaluated scene reading those values back after a `frame_set`, and
a second bake with `start=1, end=6, step=2` writing three frames on 1, 3 and 5 instead of seven
on 1..7. The expected numbers were mutated one at a time and the Blender run exits 1 for each.

What the bake coverage does **not** prove: the daemon's bake job. The poses come from
`tests/mock_daemon.py`, which replays the test's own fixture and deliberately ignores the range
and step it is sent, so this is evidence that the addon writes correct Blender data from correct
protocol messages -- nothing end to end.

### The UI, and what a headless run cannot see
`tests/test_headless_ui.py` is the other half of the headless coverage: it registers the addon in
`blender -b` and, against the same in-process mock daemon, runs **every operator** and calls
**every panel's `draw`**.

Every operator, both ways round. Each one is run with nothing connected and has to refuse with a
message -- Blender turns an operator's `{'ERROR'}` report into a `RuntimeError` when it is called
from Python, so a refusal is visible as that message and not as a silent `CANCELLED` -- and then
again on its success path, where the assertion is the command that *reached the daemon*:
`CreateSession`'s mode, tier and engine rate; `StartRecording`'s path; `LoadTake`'s path;
`SetStyle`'s `s`, text and camera name; `Retarget`'s output; the BVH source of the second
`CreateSession`; `PushCalibration`'s payload compared with the file on disk; `Bake`'s writer and
its bone map. `mocap.cancel` and `mocap.disconnect` are the two that need neither a connection
nor a session, and they are run as well.

Every panel's `draw`, with a recording layout. A panel's `draw(self, context)` is called with the
real `context` and a stand-in for `self.layout` that records what was asked for, and the recording
is then checked against **real RNA**: every `prop`/`prop_search` must name a property the data
actually has, every `operator` must be registered, every `icon` must be one of Blender's icon enum
values, and the branch-specific text must appear when the state that produces it is set -- the
governor's figures and its over-budget error, the progress line, the bake summary, the capability
list, the calibration summary, the daemon's refusal, the scene-camera caveat. Each panel is drawn
in four states (fresh, with a launched daemon, in a live session with every indicator populated,
and after disconnecting), and every registered operator is asserted to be drawn by some panel in
some state, so no operator is UI nobody can reach.

**What is unexercisable, with the reason.**

| What | Why | Where it is covered instead |
| --- | --- | --- |
| `MOCAP_OT_stream`'s `RUNNING_MODAL` path and `modal` | A modal operator needs `window_manager.event_timer_add(window=...)` and a window to deliver events; `blender -b` has neither. Its `invoke` refusal and its `cancel` *are* called directly. | The timer body is `runtime.drain(apply_pose=...)`, which both headless sessions drive on the main thread exactly as the timer would. |
| Blender's layout engine | Laying out a region needs a window and a GPU. The recording layout above flattens `row`/`column`/`box`. | Nothing. What a `draw` asks for is asserted; whether Blender arranges it legibly is not. |
| The debug overlays | A viewport overlay is a GPU draw handler. The toggles are drawn; nothing draws from them. | Nothing -- they are not implemented (`ADD-2`). |
| The addon preferences | `context.preferences.addons` has no entry for a checkout registered by calling `register()`. | `tests/test_packaging.py`, which installs the built zip and reads the preference through the real addon entry. |

Two defects in `runtime.py` were found by running the operators and are fixed. `Reply::SessionCreated`
and `Reply::JobStarted` were **never adopted**, so `runtime.session` and `runtime.job` stayed
`None` and every session-scoped operator (`StartCapture`, `SetStyle`, `PushCalibration`, ...)
would have refused with "no session" forever; and a `Response` carrying `Err(String)` -- the
daemon's refusal of a command -- was dropped on the floor, so no panel could have shown it. Both
are now part of the response handling, and the UI session asserts the daemon's own words reach
the Conformance panel verbatim.

### Character setup, measured
The SPEC says baseline characters "map automatically". By name, they do not -- and the number is
worth stating: of the Canonical Rig's 55 joints, the **Rigify human meta-rig's own names match
50**, and the five it cannot reach (`pelvis`, `chest`, `upper_chest`, `neck`, `head`) are its
numbered spine chain `spine.001`..`spine.006` plus its `pelvis.L`/`pelvis.R`, which are hip-fan
bones rather than the root. A Mixamo rig also matches 50, missing `chest`, `upper_chest`, `jaw`
and both eyes.

A numbered spine segment is a *position in a chain*, not a name, and the two rigs number it
differently, so `rigmap` rewrites neither: those joints are reported **unmapped** and the
Conformance panel is where a user picks the bone, with `prop_search` over the armature's own
bones. The alternative -- guessing that `Spine1` is the chest -- would mis-map Rigify silently,
and a silently mis-mapped spine is worse than a visible gap. Helper bones (`DEF-`, `MCH-`,
`ORG-`, `VIS-`, `WGT-`, and names containing `twist`, `roll`, `ik`, `pole`, `target`, `end`,
`tip`) are listed as *never driven* rather than counted as unmapped, which is the SPEC's warning.

The map is not a judgement. An incomplete map is still sent, and the only refusal the panel shows
is the daemon's own message.

**What the map changes, and what it deliberately does not.** With `use_bone_map` on, the applier
writes each joint's rotation to the bone the map names and the root to the mapped root bone, and
the bake writer is handed the same list so its keys land on the bones the poses were written to.
Off -- the default -- both zip onto pose bones by index, exactly as before, because which bones a
Rigify rig should be driven through is still `ADD-6`'s open question and this item is not the
place to answer it. The UI session asserts the difference: with the map on, a rotation lands on
`mixamorig:LeftArm` by name while the bone at that joint's *index* stays at rest.

Still absent: **proportion fit**. It needs the Canonical Rig's rest *measurements*: the joint
names and groups are askable now (`ADD-8`, "Asking the daemon for the rig"), but
`RigDescription` carries no geometry, so there is still nothing to fit against; and the
**deformation-channel declaration**
that would let a channel drive bone scale rather than a shape key or a custom property.

### Launching the daemon
The addon can start a daemon itself: the executable's path lives in the **addon preferences**
(`MocapPreferences.daemon_path`), with a per-scene override, and `mocap.launch_daemon` starts it
and waits for it to be *listening* -- `Popen` returning is not readiness, because the daemon binds
after start-up -- then `mocap.stop_daemon` terminates it. A daemon the addon merely attached to is
never represented by that handle, so stopping can only ever stop one the addon started, and
`unregister()` stops it so it cannot outlive the addon.

**The rule is that a daemon which does not start comes back as a message, not as a hang.**
Blender's UI is single-threaded, so every wait is bounded and every failure carries a reason:
no path configured; a path that will not execute; the process exited before the socket appeared
(the exit code *and* the tail of its stderr, which goes to a file rather than a pipe so reading
it cannot deadlock); or the socket never appeared inside the timeout, in which case the process
is terminated so a wedged daemon is not left behind. `tests/test_daemon_launch.py` drives all
four against stand-in executables, and the UI session asserts the operator reports the failure
and returns promptly rather than waiting.

**The launch path now runs against the real daemon** (`ADD-7`). `CLI-5` landed `mocap serve`, so
`daemon_path` is the **`mocap` binary** and `daemon_args` is `serve`; the addon appends
`--socket <path>` after them and the command is `mocap serve --socket <path>`.
`tests/test_daemon_launch.py`'s `RealDaemon` launches that binary, hands it to the addon's own
`DaemonClient`, and runs a session through it; it **skips with a reason** when the binary is not
built (`blender_env.mocap_binary`: the target directory, `CARGO_TARGET_DIR` honoured, `MOCAP_BIN`
to name one, `MOCAP_BIN=skip` to disable — the Blender tests' conventions), and it never builds
one, because a test suite that shells out to `cargo build` is a test suite that hangs on a cold
cache. The four failure modes keep their stand-in executables: a real binary cannot be asked to
exit with a message, to never bind, or to not exist, so losing them to the real happy path would
lose the only coverage the rule above has.

**What the real daemon does that the mock did not.** Five differences, all now asserted:
- **It advertised one capability more.** `describe_rig` (`DMN-13`) was in the real
  `CAPABILITIES` and not in `tests/mock_daemon.py`'s list, so no client test had ever seen it,
  and the addon read capabilities but had **no `Commands` constructor for `DescribeRig`**: the
  only thing the real handshake offered that the mock did not was a command the addon could not
  send. `ADD-8` added both, so the two lists are now asserted **equal** in both directions and a
  capability added on either side fails until the other follows.
- **A command it cannot decode closes the connection**, rather than answering `Err`. The mock
  decodes with this package's own CBOR codec and accepts anything the addon can encode; the real
  daemon decodes into a Rust enum, and a `StreamKind` in the wrong case drops the connection
  mid-request. The daemon itself survives; only that connection dies.
- **A failing job fails late.** `LoadTake` on a missing file is answered `Err` synchronously, but
  `Bake` on the same path is answered **`JobStarted`** and only then an `Event::JobFinished`
  carrying `Failed`. The request succeeding is not the job succeeding, and the mock chose both
  shapes itself. `CreateSession` with a Take source that is not there succeeds too.
- **It serves more than one connection at once**; the mock serves exactly one.
- **The stop path is worse than `CLI-7` says, for this module.** `serve` handles no signals, so
  the addon's SIGTERM leaves the socket file behind (exit `-SIGTERM`, file present — asserted).
  The consequence is the new part: readiness here is *the socket file exists*, which the stale
  file already satisfies, so **the next launch is reported ready before that daemon has bound**
  and a connect straight afterwards is refused. The CLI spec's mitigation does hold — the second
  daemon binds over the stale file and serves — but only on a retry. A connect-based readiness
  check for Unix sockets, as `tcp_ready` already does for TCP, is the addon-side fix; signal
  handling in `serve` is the other side's, and needs a dependency decision.

By contrast, the handshake itself matched: protocol `0.2`, `server` = `mocap-daemon 0.1.0`, and a
create/subscribe/capture/list/stop/close session runs through with the daemon's own session table
reporting `live`, `Capturing` and **zero frames in, out and dropped** — camera capture is external
to this workspace, so an idle Push session is the truth rather than a gap in the test. The
protocol's own `Shutdown` exits 0 and removes the socket, which is what makes the signal path a
defect rather than a fact of life.

### Asking the daemon for the rig
`ADD-8`. The addon does not carry the rig any more. `Command::DescribeRig` -> `Reply::Rig`
(`CORE-8`, `CORE-11`) is the question `protocol.Commands.describe_rig` asks and
`protocol.rig_description` decodes, and the joint **groups** the four-layer bake partition reads
are that answer: `runtime.rig` holds the description, `runtime.groups` is what the Bake operator
hands the writer, and `clip.layer_of` takes them as an argument. What `clip.py` kept is the
*rule* that maps a group to a layer, which is `mocap-retarget`'s and is not rig data.

**What was deleted**: `clip.CANONICAL_JOINTS` (55 `(name, group)` pairs copied from
`crates/mocap-rig/data/canonical_rig.toml`), `clip.CANONICAL_GROUPS` and
`clip.CANONICAL_SKELETON`, with `test_clip.py`'s bone-by-bone cross-check against that file.
`tests/test_clip.py` now feeds the partition a rig *fixture* through `protocol.rig_description`,
exactly as a reply would arrive.

**What was deliberately kept, and why.** `rigmap.CANONICAL_NAMES` -- the joint *names*, which
moved from `clip` into `rigmap`, where the one consumer is. Bone matching is Character setup: a
user maps an armature on a scene with **no daemon connection**, and the Conformance panel draws
its report before anything has been launched or connected, so there is no handshake to ask. A
name list can still be held to a cross-check, so `tests/test_rigmap.py` compares it with
`canonical_rig.toml` bone by bone. Matching against a *described* rig (a 53-joint character, so
the map's indices are that rig's) is a change to `rigmap` rather than a parameter it has, and is
`ADD-9`.

**How the capability is respected.** `describe_rig` is an additive *command*, so a daemon that
predates it cannot decode the variant and **drops the connection** (`DMN-16`) instead of
refusing the request -- a blind send costs the connection. So `DaemonClient.supports` reads the
handshake's own `capabilities`, `request_describe_rig` returns `None` without sending when the
name is absent, and `describe_rig` raises `client.Unsupported` without sending. Against such a
daemon the addon still works: no groups, and `clip.layer_of` answers `body` for every bone --
which is what Rust answers for a joint its rig does not have -- so the bake lands as one body
layer with no hands/face split. That loss is said out loud rather than noticed afterwards: the
Bake panel draws `runtime.rig_line`, and `mocap.bake` reports it as a `WARNING`.

**When it is asked.** From the main-thread pump, once per session value, because the handshake
lands on the worker thread and the capability is only known once it has: on connect for the
daemon's own rig (`session: None`), and again naming each new session, because a session may
drive a character of its own whose skeleton is not the daemon's (`CORE-11`). The answer is
adopted out of the drained `Response` the way `SessionCreated` is, so nothing blocks Blender's
UI on a socket. While an answer is in flight `mocap.bake` **refuses** with "waiting for the
daemon's rig description" rather than baking one body layer for that one bake -- the two honest
states (not described *yet* and cannot be described *at all*) are told apart instead of averaged.

**Measured against the real daemon**, not the mock (`test_daemon_launch.py`'s `RealDaemon`,
since `ADD-7` exists because a mock concealed differences): `mocap serve` answers the daemon's
own rig as 55 joints in topology order with `face_set` `arkit52`, matching `canonical_rig.toml`
name for name; an unknown `skeleton_id` is refused *without* dropping the connection; an unknown
session is refused with `no session 999`; and **omitting `session` and sending an explicit null
are the same question** -- `#[serde(default)] Option<SessionId>` -- asserted by running both
against the real decoder. The addon sends the null, which is what every other optional field in
`protocol.py` does. The **53-joint toe-less case** is reached through the protocol rather than
simulated: a session created with `SessionOptions::target` dropping `toe_l`/`toe_r` is described
as 53 joints, and the layer partition over it is asserted. (The target is a literal in the test:
the addon has no `TargetCharacter` builder, because character setup does not collect one --
`ADD-2`.) There is no ciborium golden byte vector for the command; the real daemon decoding it
into the real `Command` enum and answering is what stands in, which is the consumer rather than
a recording of it.

**One thing found doing it, and the answer is the daemon's stated design, not a defect.**
`DescribeRig { skeleton_id: "canonical55", session: <a session driving a 53-joint character> }`
is **answered**, with 53 joints, echoing `canonical55` back -- a name whose own topology is 55
joints (`topology(CANONICAL_BODY).unwrap().len() == 55`) describing a rig that is not it. This
was first written up here as a daemon defect; it is not. `mocap_daemon::server::describe_rig`'s
own doc comment says so in as many words: the `session` resolves *whose* skeleton and the id
matches only *which spelling* of it, deliberately separable, and "**the length is not a
constant** ... this answers 55 joints or 53 for the same `skeleton_id`; `rig.joints` is the
answer and nothing here names a count". `mocap-core` states the purpose of the echo too -- "so a
client can key what it gets by what it sent" -- which is a *request* key, not a rig identity.
`describe_rig_does_not_assume_a_bone_count` has asserted both lengths for one id since `DMN-13`.

What is real is the client-side hazard, and it is this addon's to carry: **the echoed
`skeleton_id` identifies the question, not the rig that answered it**, so nothing here may key
identity or a joint count off it. `runtime` keys a description by the request it answers, and
`len(rig)` is the only honest joint count. Asserted by
`test_the_echoed_skeleton_id_does_not_identify_the_rig_that_answered`, which is worth keeping
precisely because the hazard is by design and will not be removed.

### The camera the addon can honestly offer
`PushCalibration` now has a UI: the Camera setup panel takes the file the **external capture
system** wrote, `calibration.py` validates its shape field by field, and the session gets it
verbatim -- in mocap-core's conventions (Y-up, metres), unconverted, because that is the frame it
was written in. The addon never estimates calibration; that system owns it.

Why it matters: `DMN-6` resolves `Style::camera` -- a *name* -- against the session's
`Calibration`, so a pushed calibration is what makes camera-referenced staging reachable at all.
Two honest limits are in the UI rather than implied:

- only a camera the capture system reported a **pinhole** for resolves, because
  `mocap_daemon::camera` abstains rather than inventing a view, so the panel lists the stageable
  cameras and says how many cannot stage;
- a Blender **scene camera is not a capture camera** (`CORE-6`). It has no `camera_id` in any
  calibration and no frames behind it. The Style panel therefore offers a *calibration camera
  name*, which wins, and keeps the scene-camera pointer with the caveat drawn next to it: its
  name is sent, the daemon will not resolve it, and nothing is invented for it. When `CORE-6`
  carries geometry alongside the name, the scene camera becomes sendable; until then this is the
  whole of what the UI can offer.

Camera *sources* are still a plain text field, and there are no preview thumbnails: both need the
capture system's listing, which is not defined yet (`ADD-5`).

### Protocol gaps the bake found
Two fields `mocap-core` did not have, proposed rather than invented here. One of the two has
since landed; it is kept here because they were proposed together and the other is still open:

- **A reduction on the bake job.** `Command::Bake` has `take`, `start`, `end` and `step` and no
  tolerance, and no message carries the resulting key set. The smallest honest shape is
  `Command::Bake { reduce: Option<ReduceOptions> }` (the `position`/`rotation`/`weight`
  tolerances) plus one event sent before the pose stream -- `Event::BakeKeys { job: JobId, keys:
  Vec<(Curve, Vec<u64>)> }` -- which needs `Curve` and `ReduceOptions` to move from
  `mocap-retarget` into `mocap-core`, since the protocol cannot depend on the retargeter.
  Without it the addon cannot bake reduced keys without re-implementing `reduce`.
- **A rig description. Landed, on both sides** -- `CORE-8`/`CORE-11` in the protocol,
  `DMN-13` in the daemon, `ADD-8` here. What the addon does with it is "Asking the daemon for
  the rig", above.

`tests/test_rig_baseline.py` is the measurement the version pin rests on. It re-runs
`tools/extract_rigify_rest.py` against the installed Blender in a throwaway copy of its input
tree and compares the result with the shipped `crates/mocap-rig/data/` files number by number.

The protocol encoding was cross-checked against `ciborium` itself: the golden byte vectors in
`tests/test_protocol.py` come from a throwaway Rust program built on the `protocol.rs` type
definitions, and `ciborium` was confirmed to accept this client's output (64-bit floats where a
field is `f32`, and explicit CBOR nulls for `Option` fields).

## Deferred
- **The daemon in every *Blender* test is the Python mock.** `tests/mock_daemon.py` runs
  in-process and frames and encodes with the addon's own `wire`/`cbor`, which is why the golden
  vectors tie those bytes to `ciborium`. The real binary is now in the loop outside Blender
  (`ADD-7`, "Launching the daemon"): `test_daemon_launch.py` launches `mocap serve` and runs the
  handshake and a session through it. What is still missing is the *replay*, and the reason is
  the fixture, not the daemon: **no recorded `.take` file exists in this workspace**, so the
  take the headless session replays is a seven-frame fixture in the test, the "take" the UI
  session names is a text file no operator reads, and a real `mocap serve` handed that path
  creates the session and then fails the job on the missing file. So nothing covers the daemon's
  own replay or its own bake job; that remainder is `ADD-1`'s.
- **`MOCAP_OT_stream`'s modal path cannot be covered headlessly**, and is not faked: a modal
  operator needs a window for its timer and its events, and `blender -b` has none. Its `invoke`
  refusal and its `cancel` are exercised; its timer body is `runtime.drain`, which both headless
  sessions drive on the main thread. Blender's layout engine is in the same position -- a
  `draw`'s *decisions* are asserted against real RNA, its arrangement is not drawn anywhere.
- The **debug overlays** do not exist: the Debug panel's three toggles are drawn and read by
  nothing. An overlay is a GPU draw handler, which no headless test could exercise either.
- **Proportion fit** is absent, and so is the **deformation-channel declaration** that would let
  a channel drive bone scale instead of a shape key or a custom property. `DescribeRig` has
  landed (`ADD-8`, "Asking the daemon for the rig"), so the joint names and groups are now
  askable -- but a proportion fit needs the Canonical Rig's rest *measurements*, which
  `RigDescription` does not carry, so what it still has nothing to fit against is the geometry.
  That remainder is `ADD-2`'s.
- Which bones a bake keys is still `ADD-6`'s question. The bone map makes a non-baseline rig
  drivable *by name*, but it is off by default and the applier's index zip is still the baseline
  path, because this item is not the place to decide that.
- **Camera sources** are a plain text field and there are no preview thumbnails, until the
  external capture system's listing is defined.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `ADD-1` | **The headless session's remaining reach.** It runs and asserts applied poses *and* baked keyframes (see "What has landed"), but the SPEC's "Testing" line asks for a *daemon* replaying a *recorded Take*. `ADD-7` put the real `mocap serve` under the launch path and the handshake, so what is left is the **take**: no recorded `.take` file exists here, so the session still replays a fixture through the in-process mock and nothing covers the daemon's own replay or its bake job. | The session drives `mocap serve` replaying a recorded `.take` and asserts the baked keyframes. | a recorded `.take` fixture | P2 |
| `ADD-2` | **What is left of the UI.** Every operator runs and every panel's `draw` is asserted against real RNA (see "The UI, and what a headless run cannot see"), and a non-baseline rig is mapped through the UI with its conformance report. What is *not* there: **proportion fit**, the **deformation-channel declaration** bone scale needs, and the **debug overlays** (the toggles are drawn and drive nothing). `MOCAP_OT_stream`'s modal path and Blender's layout engine stay unexercisable for want of a window and a GPU. | Proportion fit fits the Canonical Rig to the character and is asserted on a non-baseline rig; a declared channel drives bone scale; the overlays draw. | `DescribeRig` (proportion fit) | P3 |
| `ADD-3` | **Reduced keys on the bake.** The bake path is implemented and asserted -- layered Actions matching `Clip::layers`, Faceit shape keys, deformation channels, a confidence channel, range/step/interpolation (see "The bake") -- but it bakes **dense**, because `Command::Bake` answers with a dense `Event::Pose` stream and no message carries a key set, and `reduce` is `mocap-retarget`'s to own. | `mocap-core` gains `Command::Bake { reduce }` and an event carrying `Reduced`'s key set (see "Protocol gaps the bake found"), the daemon sends them, and the session asserts the baked keys are `reduce`'s own output rather than one key per frame. | `mocap-core` protocol item, daemon bake job | P2 |
| `ADD-6` | **Which bones are keyed** — Rigify control bones, the underlying deform bones, or both. The applier and the bake writer now agree on a bone *list*, which the character setup's map can supply by name, but the default is still the meta-rig bone at the joint's index and nothing decides which bones of a Rigify rig mocap *should* drive. | Decided (recommendation: deform bones as the contract, with an optional pass onto the FK controls so animators can refine) and asserted in the bake test. | decision | P2 |
| `ADD-9` | **Bone matching still knows only the 55-joint canonical name list.** `ADD-8` deleted the addon's copy of the joint *groups* in favour of `Reply::Rig`, but `rigmap.CANONICAL_NAMES` stayed, for a stated reason: bone matching is Character setup, which runs on a scene with **no daemon connection**, so there is no handshake to ask. The consequence is that a session whose target character is not the Canonical Rig -- 53 joints rather than 55 -- is mapped against the wrong joint list and the wrong indices. | `rigmap` matches against a described rig's joints when one is in hand (`match_name`'s rewrite tables and `CANONICAL_INDEX` are keyed by canonical name, so this is a change to the module, not a parameter), with the name list as the no-connection fallback; asserted on the toe-less 53-joint description `test_daemon_launch.py` already obtains. | `ADD-8`, `ADD-2` | P4 |
| `ADD-5` | **Camera sources.** Launching a daemon and pushing a calibration have landed (see "Launching the daemon" and "The camera the addon can honestly offer"), but the *source* list is still a plain text field with no thumbnails, because the external capture system has no listing to read. A scene camera also still cannot stage, which is `CORE-6`. | Camera sources are listed and previewed from the capture system's own enumeration. | capture system, `CORE-6` | P4 |

## Decided: the minimum Blender version (DEC-10)
`blender_version_min = "5.2.2"`, on this measurement (re-run 2026-12-07; the Blender at
`/run/current-system/sw/bin/blender` reports **5.2.3 LTS**, and `tests/test_rig_baseline.py`
prints the version it measured on every run):

- `tools/extract_rigify_rest.py` was re-run against that Blender and both outputs compared with
  the shipped `crates/mocap-rig/data/` files. **Worst deviation: 0.0** -- the regenerated
  `rest_pose.toml` (55 bones, 2 markers) and `rigify_human_metarig.json` (159 meta-rig bones plus
  the generated rig's bone names) are byte-identical to the shipped ones. The tolerance that
  would have been allowed is the extraction tool's own rounding quantum: 1e-6 m on positions,
  1e-7 per quaternion component, 1e-6 on the unrounded fixture floats.
- The reason the deviation is zero although the measurement ran on 5.2.3 is that **the shipped
  baseline was extracted from 5.2.2**: `rest_pose.toml` records `blender = "5.2.2 LTS"` and the
  fixture records `"blender_version": "5.2.2 LTS"`. So the Rigify meta-rig is identical across
  5.2.2 -> 5.2.3, which is a stronger result than the equality alone. (An earlier revision of
  this section said the measurement was made on 5.2.2 and that "5.2.3 has never been measured
  here"; both were wrong -- the installed binary is 5.2.3 and it is what the test re-measures
  on. `blender_manifest.toml`'s comment has the corrected version of this.)

So the pin stays at the version the baseline data actually came from: a user on 5.2.2 must not
be told to upgrade for a baseline their own Blender produced. The other direction is the caveat
to state rather than imply: **5.2.2 produced the data and has never hosted this addon** --
every headless session, UI session and install check here has run on 5.2.3. `tests/test_rig_baseline.py` keeps it honest in both directions: it
re-measures on whatever Blender is installed, and it fails if the manifest's minimum excludes
the version the rest pose records. Raising the pin means re-extracting on the newer Blender and
showing the deviation, not editing a version string. `crates/mocap-rig/SPEC.md`, `canonical_rig.toml`
and `crates/mocap-retarget/SPEC.md` still say 5.2.3; correcting them is `RIG-7`'s.

## Open questions
- Distribution of the daemon binary (bundled vs download vs user-built)?
- Should live capture require a modal operator, or can Blender's app timers suffice for update rates?
- Remote daemon (another machine with a GPU) in scope? It affects security and latency.
