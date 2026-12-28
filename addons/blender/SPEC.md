# 07 Blender Addon

Status: Python layer implemented, UI and packaging exercised in a headless Blender, the rig asked for rather than mirrored, deformation channels declared, the overlays drawn, the character's proportions fitted, the scene camera staged and the character's own armature streamable · Owner: freya · Last revised: 2026-12-28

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
| Character setup | Choose target armature; name matching maps what it can and the bone-mapping UI (the Conformance panel) is where the rest is filled in, with a conformance report that warns on twist/helper bones, which are never driven; face blendshape mapping, the **deformation-channel declaration** that says what each channel drives, and two ways to say what the session drives: the **proportion fit** -- one ratio per bone group, measured against the rest geometry the daemon describes -- and the **whole armature, inline**, bone frames and all, for a character the fit's diff cannot express. One field carries one of them (`SessionOptions::target`). See "Character setup, measured", "The proportion fit" and "The armature the addon stands on" |
| Style | Temperature slider `s`, text prompt field, camera selector, toggle squash/stretch. **Two kinds of camera, and the message carries one of them.** A camera from the pushed calibration is a *name* and wins, because it is the only name the daemon can resolve (`DMN-6`); a **scene camera** travels as geometry -- position, look-at and lens as `Style::view` (`CORE-6`, `DMN-14`, `ADD-11`) -- and a session staged by it really does differ from one staged by the calibration. See "The camera the addon can honestly offer" |
| Bake | Bake result to keyframes/Actions (including deformation channels as bone scale / shape keys) with range, step and interpolation options. Implemented as one Action per layer on its own NLA track, plus a confidence channel; see "The bake". Keys are **reduced** when the daemon advertises `bake_reduce`: the addon asks for a reduction and keys the key set the daemon's `reduce` resolved to, with confidence left dense. **Bone scale now lands**: a channel declared onto a bone keys that bone's three `scale` components, with the value `mocap-rig`'s own `bone_scales` defines -- see "The deformation-channel declaration". |
| Debug | Toggles for the Physical Body, the fused skeleton and the confidence overlay. **All three draw** (`ui/overlay.py`): the fused skeleton from `Event::Frame`'s own joints, the confidence from the pose stream's per-joint values, and the **Physical Body** from `Event::Body`, as a wireframe of the collision shapes the session's physics alignment simulates. The body exists only while a session aligns ([DEC-41](../../docs/adr/dec-41-physics-refines-motion.md)), so on any other session the daemon refuses the stream and the panel shows its words (`ADD-2`) |

## Data mapping
- Coordinate conversion Y-up ↔ Z-up and unit handling in one place in the addon.
- Rotations applied in the armature's rotation mode (quaternion preferred).
- **A delta conjugates, a frame multiplies on the left**, and the two are different conversions
  of the same axis map. A pose rotation is a rotation *away from a rest pose*, read in the same
  local frame on both sides, so its local axes are relabelled too and the map appears twice:
  `c q c*` (`convert.rotation_from_blender`). A rest **frame** -- `ArmatureBone.rest_rotation`,
  whose columns are the bone's own axes in a convention both sides already share, local +Y along
  the bone -- relabels nothing, so each axis is simply re-expressed and `(c R) e = c (R e)` is
  one multiplication (`convert.frame_from_blender`). Measured, because the wrong one is silent:
  conjugating the Rigify metarig's bone matrices puts its worst described tail 0.55 m from where
  Blender has it (`thigh.R`), while left-multiplying lands within 1.9e-07 m of every one. See
  "The armature the addon stands on".
- Deformation channels mapped to bone scale, shape keys or custom properties, **declared during
  character setup** (the Deformation channels panel). The rows are the channels the stream has
  carried, not a list held here; see "The deformation-channel declaration".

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

**This describes what ships today, and [DEC-31](../../docs/adr/dec-31-daemon-distribution.md) rules against it** — per-platform binaries are to ship inside the extension so that DEC-18's no-build-step promise holds end to end, with `daemon_path` kept as an override. That is filed as `ADD-13` and is not done; until it lands, what follows is accurate.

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
Rigify-generated rigs have control bones on top of deform bones. Whether the bake writes to the meta-rig bones, the FK controls of the generated rig, or both (so animators can refine through the usual controls) was `ADD-6`'s question, and [DEC-13](../../docs/adr/dec-13-driven-bones.md) decided it: the **deform** bones are the contract, with an optional pass onto the FK controls. That pass is not wired yet, so the bake keys whatever bone the applier wrote: the pose bone at the joint's index by default, or the bone the character setup's map names when `use_bone_map` is on (see "Character setup, measured"). The map answers "which bone of *this* rig is this joint", which is a different question from "which bone of a Rigify rig should mocap drive", and [DEC-13](../../docs/adr/dec-13-driven-bones.md) answered the second one with the deform bones.

## Rig baseline and deformation
Baseline is the Rigify human meta-rig as loaded by **Blender 5.2.2 LTS** (see the decision
below; `crates/mocap-rig/SPEC.md` and `canonical_rig.toml` still say 5.2.3 and are `RIG-7`'s to
correct). On bake, the Canonical Rig's effectors map to the IK controls of a Rigify-generated rig; deformation layer channels are written as bone scale, shape keys (including the deformation shapes) and, in Blender only, optional lattice/curve drivers. Of those targets the bake writes **shape keys**, a `mocap_<name>` custom property, and now **bone scale** -- whichever the channel declaration names (see "The deformation-channel declaration"). The lattice/curve drivers are still not written, and the custom property is the hook a user drives one from. Animators can refine all of it with the usual Rigify tools.

## Role per mode
**Transfer** is the primary Blender workflow: results arrive as animation priors -- layered Actions, keyframe-reduced against the daemon's own `reduce` where the daemon offers one (`ADD-3`; the confidence channel stays dense, for the reason in "The bake"). **Live** output targets a game engine; Blender can attach as a preview client but is not the delivery target.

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
| `convert.py` | The single home of the Y-up/Z-up and unit conversion, mirroring `mocap_core::math::blender`, plus the `[x, y, z, w]` / `mathutils` `(w, x, y, z)` adapters, and the two camera conventions that cross the same boundary: a world matrix to a position and a look-at point, and Blender's `sensor_fit` to `CameraView`'s horizontal fit (`ADD-11`). A rest **frame** has its own conversion, `frame_from_blender`, which left-multiplies where a pose delta conjugates (`ADD-12`), plus `basis_quaternion` for reading one off a `matrix_local` without `mathutils`. |
| `faceit.py` | The canonical 52 in `mocap_core::topology::ARKIT52_NAMES` order, and case-, separator- and side-spelling-tolerant matching with a conformance report. |
| `clip.py` | The Python mirror of the curve vocabulary: `Clip::curves`' order and `clip::layer_of`'s rule, so the bake writer can place a curve in a layer, plus `ReduceOptions`' tolerances and `Curve`'s wire spelling (`reduce_options`, `curve_from_wire`, `bake_keys`) so a bake can ask for a reduction and read the answer. The joint *groups* are not here: they come from `Reply::Rig` (`ADD-8`). The reduction *algorithm* is not here either and will not be -- see "The bake". |
| `proportions.py` | The **proportion fit** (`ADD-2`): a group ratio per bone group, the character's summed bone lengths over the rig's own `RigJoint.rest` spans, with `TargetProportions` and a `TargetCharacter` carrying nothing but those ratios. Declines rather than guesses -- no geometry, a partly measured group and a zero-length chain each get no ratio. No `bpy`: it takes the character's bones as anything with a `name` and a `length`. See "The proportion fit". |
| `armature.py` | The character's **own armature**, read onto `SessionOptions::target` as `CORE-13`'s `TargetArmature` (`ADD-12`): every bone's head, rest **frame including roll**, length and parent index, root first and every parent before its children, with a canonical `like` hint from `rigmap`'s name match. No `bpy`: it takes the bones as anything with `name`, `parent`, `matrix_local` and `length`. Judges nothing structural -- "one root" is `Rig::from_armature`'s rule and its refusal to make. See "The armature the addon stands on". |
| `rigmap.py` | Canonical-joint name matching for an arbitrary armature, with the conformance report the UI edits: tolerant of case, separators, side spelling, zero padding and a small explicit synonym table, and refusing to guess a numbered spine segment. See "Character setup, measured". |
| `calibration.py` | Reads the capture system's calibration file into the `Calibration` `PushCalibration` carries, validates its shape field by field, and reports which cameras can actually stage. It never estimates anything. |
| `daemon.py` | Launching the daemon as a subprocess: bounded waits, readiness as the *socket* rather than the process, and every failure a message. See "Launching the daemon". |
| `runtime.py` | The process-wide connection state and the event dispatch the modal timer drives: the bake writer handed over when `Event::JobFinished` arrives, `Event::BakeKeys` handed to the bake in flight when it names this job, the session and job ids adopted from `Reply::SessionCreated`/`JobStarted`, the daemon's `Err` kept verbatim, the last `Event::Frame`, the last frame's `confidence` and the newest frame's `Event::Body` per track for the overlays, the daemon's refusal of the body stream and the re-`Subscribe` that follows it, the `on_session` hook the UI re-asks for the overlays' streams from, which deformation channels have been seen, and the handle of a daemon the addon itself started. `ClientLike` is the client surface it uses, as a structural `Protocol`, so a test's stand-in client is a `Runtime.client` a type checker accepts. |
| `ui/` | The eleven panels of the feature table plus the Conformance, Proportions and Deformation channels child panels, their twenty operators, the scene properties and the addon preferences. Declarative; `bpy` is imported only from `register()`. |
| `ui/bake.py` | The bake writer: one Action per layer on its own NLA track, Faceit shape-key keyframes, deformation channels -- shape key, custom property or bone scale, as declared -- and the confidence channel. See "The bake" below. |
| `ui/overlay.py` | The three debug overlays: the fused skeleton from `Event::Frame` and the confidence from the pose stream, as points, and the Physical Body from `Event::Body`, as the wireframe of its collision shapes. Also the one `Subscribe` the toggles share. The geometry is plain Python and the GPU is touched only inside the draw handler. See "The debug overlays". |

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
  the armature otherwise. Channel-to-**bone-scale** mapping is no longer absent and this sentence
  used to say it was: the declaration it needed is collected in character setup now, and a
  declared channel keys the bone's three `scale` components -- see "The deformation-channel
  declaration";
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

**Keyframe reduction: the addon asks, it does not reduce (`ADD-3`).** `mocap-retarget`'s
`reduce` owns the algorithm and is a fixed point (`Reduced::again` returns its own output
unchanged), so a second implementation here would be a second, divergent answer. So the addon
does the two things a client can honestly do: it **asks** -- `Command::Bake`'s
`reduce: Option<ReduceOptions>`, sent when the handshake advertised `bake_reduce` -- and it
**honours the answer**: `Event::BakeKeys`, which arrives before the job's first `Event::Pose`,
carries the frames each `Curve` has to be keyed on, and `BakeWriter.wants` consults it per curve
and frame. The poses still arrive dense, so the applier writes every frame onto the scene as
before; it is the *keys* that are fewer.

Three cases, told apart on purpose:

- **No key set at all** -- no reduction was asked for, or the daemon does not advertise
  `bake_reduce`, or it advertised one and sent none: every curve is keyed on every delivered
  frame, which is the dense bake this path used to be. A client that *assumed* the key set were
  coming would key nothing at all, which is why the default is dense rather than empty.
- **A curve the key set does not mention** -- `Event::BakeKeys` defines that as "not reduced", so
  that curve is keyed on every frame. Read as "no keys", it would be a silently dropped curve,
  which is the one failure mode a reduction must not have.
- **A curve with an entry** -- keyed on exactly those frames, in the take's own `frame_index`
  numbering, which is what `PoseFrame` carries and so the only numbering both sides can name a
  frame in.

**Confidence stays dense**, and that is a decision rather than an omission: `Clip::curves` has no
confidence curve, so no key set covers it, and inventing one here -- a local reduction, or the
union of the other curves' keys -- would be exactly the second answer this writer refuses to
give. It is also the channel an animator reads to find the passages *not* to trust, where a
dropped key is a dip that disappears. The cost is stated rather than hidden: it leaves
`joints + 1` dense curves, which on the seven-frame session fixture is **392 of the reduced
bake's 1186 keys** -- a third of them, against 2331 for the same bake dense.

`step` is still available and is still a *decimation* in Blender's sense -- fewer keys, unchanged
timing, decided locally by frame index -- not a reduction measured against reconstruction error.
The two compose: `step` chooses which frames are delivered, the key set chooses which of those
each curve is keyed on.

**No tolerance in the panel.** The bake asks at `ReduceOptions::default()` -- 1 mm of root
translation, 1 mrad of bone rotation, 1/1000 of a weight's range, mirrored in
`clip.REDUCE_POSITION`/`_ROTATION`/`_WEIGHT` and asserted against the Rust default. A slider was
rejected: the house default is the one figure with a measurement behind it, and a tolerance
control with none is a number an animator has to guess at. The measured effect on real motion is
the daemon's to report (`crates/mocap-daemon/SPEC.md`, *Reduced keys on a bake*: **1338 keys
against 3920** on a 70-frame `mocap rollout --clip walk`, 34.1%).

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

**And a third bake, reduced.** The mock answers its `reduce` with an `Event::BakeKeys` before the
poses, and the session asserts, in real Blender: the command carried the house tolerance; the
root is keyed on 1 and 7 only, a reduced bone on 1, 4 and 7, a face weight on 1 and 7, both
deformation channels on 1, 3, 5 and 7; the one joint the key set deliberately carries **no entry**
for is keyed on all seven; confidence is keyed on all seven; the kept keys carry the same values
the dense bake gave them (a reduction drops keys, it does not resample); every frame was still
offered and applied; and the total is **1186 keys against the dense bake's 2331**, asserted
exactly, because every term of it is a decision. The first two bakes are made dense by taking
`bake_reduce` out of the `Welcome`'s capability list -- the Bake operator consults nothing else --
so their "every curve on every frame" expectations stay honest. Both halves of the writer's rule
were mutated and the Blender run exits 1 for each: keying densely despite the key set, and
reading a curve with no entry as a curve with no keys.

What the bake coverage does **not** prove: the daemon's bake job. The poses come from
`tests/mock_daemon.py`, which replays the test's own fixture and deliberately ignores the range
and step it is sent, so this is evidence that the addon writes correct Blender data from correct
protocol messages -- nothing end to end. **That extends to the reduction**: the key set the
session honours is the test's own fixture, not `reduce`'s output, because the mock has no
retargeter and the addon must not have one. That the *daemon's* key set is `mocap-retarget`'s own
answer, arrives before the poses over a real socket, and is a reduction on real motion is
asserted outside Blender, against the real binary, in `test_daemon_launch.py`'s
`test_the_real_daemon_reduces_a_bake_and_sends_the_key_set_before_the_poses`: `mocap rollout
--clip walk` into `mocap serve`, **1338 keys against 3920 dense over 70 frames**, every key
naming a frame that actually arrived. The two halves meet in the message shape and nowhere else;
joining them needs a real daemon inside the Blender session, which is `ADD-1`'s remainder.

### The UI, and what a headless run cannot see
`tests/test_headless_ui.py` is the other half of the headless coverage: it registers the addon in
`blender -b` and, against the same in-process mock daemon, runs **every operator** and calls
**every panel's `draw`**. It also drives the parts of `ADD-2` -- the deformation-channel
declaration, the three overlays and the proportion fit -- each in its own section, and it is
where `ADD-10` is asserted: the mock describes a character rig whose joint order is **not** the
canonical one, and the bone map, the applier, the bake writer and the fit are all held to that
description ("The bone map follows the session's rig").

One thing about the session itself: it had stopped running. Its stand-in for a launched daemon
was a shell script that created a *file* at the socket path, and since `DEC-25` readiness is a
connect that succeeds, so the launch timed out and nothing after it ran -- reproduced on the
commit this work started from, before any change. The stand-in now binds the socket.

Every operator, both ways round. Each one is run with nothing connected and has to refuse with a
message -- Blender turns an operator's `{'ERROR'}` report into a `RuntimeError` when it is called
from Python, so a refusal is visible as that message and not as a silent `CANCELLED` -- and then
again on its success path, where the assertion is the command that *reached the daemon*:
`CreateSession`'s mode, tier and engine rate; `StartRecording`'s path; `LoadTake`'s path;
`SetStyle`'s `s`, text, camera name and the scene camera's converted `view`;
`CreateSession`'s fitted `target`; `Retarget`'s output; the BVH source of the second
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
| `GPUBatch.draw` for the three overlays | A draw needs a region and a view matrix. The handlers, the shader and the batches -- a `POINTS` one and the body's `LINES` one -- *are* built here, after the session's own `gpu.init()`; this one call is not made. | Everything above it: see "The debug overlays". |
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
Off -- the default -- both zip onto pose bones by index, which is right only for an armature whose
own bone order is the rig's. Which bones a Rigify rig should be driven through was `ADD-6`'s
question, decided by [DEC-13](../../docs/adr/dec-13-driven-bones.md) (the deform bones), and
which *joint list* the map is built against is the next section. The default itself is left
alone: turning the map on for every scene changes what existing scenes do, and that is the
owner's switch to flip, not a side effect of wiring.

### The bone map follows the session's rig
`ADD-10`. The map used to be built against `rigmap.CANONICAL_NAMES` everywhere in the UI, whatever
rig the session had described. It is now built against **the session's own rig** --
`properties.session_joints()`, which is `runtime.rig` as `Reply::Rig` described it and the
canonical list only while nothing is described -- by every caller that turns a joint into a bone:
the Map bones operator, the Conformance panel, `properties.bone_names` (so the applier, the bake
writer and the confidence overlay, which all take their bones from it) and the proportion fit.
[DEC-13](../../docs/adr/dec-13-driven-bones.md) is the ruling: what the daemon describes is the
contract.

**Why it matters is an index.** `PoseFrame.pose.rotations` is in the described rig's order. A
session driving the toe-less character has 53 joints, its `thigh_r` is rotation 50, and the
canonical list calls index 50 `toe_l`. A canonical-indexed map sends the right thigh's rotation
to the left toe and every later joint to its neighbour, with nothing raised.

**Asserted in the UI session, on a fixture rebuilt for it.** The mock's described rig was four
diagnostic joints; it is now the Canonical Rig's own joints and rest geometry, read from
`crates/mocap-rig/data` at test time, **without the two toes** and with one joint appended in a
group the addon has never heard of -- 54 joints whose order parts from the canonical one at
index 50. (It is not `Rig::toeless()`: that profile also folds the toe into the foot, and the
fixture keeps the foot's own rest bone.) Against it, on the Mixamo armature:

- Map bones writes **54 rows in the described order**, and reports `48/54 joints mapped, 6
  unmapped, 2 helper bone(s), never driven, 4 unused bone(s)` -- the two toe bones are bones this
  rig has no joint for. Every automatic match is checked against a pairing written out by hand
  in the test. With `chest` and `upper_chest` then picked by hand it is `50/54`.
- The applier is given a rotation at index 50 and it lands on `mixamorig:RightUpLeg`; the left
  toe, which the canonical list has at 50, and the right shin, which this rig has at the
  canonical `thigh_r`'s 51, both stay at rest.
- The bake writer's bone list is 54 long and has `mixamorig:RightUpLeg` at 50.
- Map bones **refuses while a description is in flight**, as Bake does and for its reason: the
  rows would be written against the fallback for that one press.

**A session driving the armature's own bones gets the identity map.** For such a session
(`ADD-12`) the described joints *are* the armature's bone names. The tolerant name match alone is
wrong for that in two ways -- a bone the rig has under a helper's name would be set aside as
*never driven* although the daemon drives it, and two bones that reduce to one stem would both
claim one joint -- so `rigmap.map_bones` now takes **an exact spelling first**: a bone spelled
exactly as this rig spells a joint is that joint, before the helper rule or the stem match is
asked, and a tolerant match never takes a joint an exact one has. Both cases are in
`tests/test_rigmap.py`, and the UI session has the mock describe the Mixamo armature's 54 bones
and asserts the map is the identity, `mixamorig:LeftToe_End` included. On the **real** daemon's
description of the 159-bone metarig the map is the identity too -- and the measurement there is
that the tolerant match alone already gives it (0 helper-named bones, 0 contested stems), so
that run shows the wiring and is not evidence for the rule.

**Rows outlive the session they were mapped in**, because they are scene data. Rows naming
joints the current rig does not have are skipped rather than applied to another index, and the
Conformance panel says `these rows were mapped against another rig; run Map bones again`
whenever the rows' joints are not the described rig's. Asserted across an armature session and
back.

**What this does not do.** `use_bone_map` and `send_proportions` still default to off. The `like`
hints and `scene_armature` stay against the canonical list on purpose (see "The armature the
addon stands on"). Inside the window between a session being created and its description arriving, a
pose is mapped by the canonical fallback -- the operators that *record* something refuse, the
applier does not. And no headless run shows a mapped character moving correctly in a viewport:
what is asserted is which bone each index writes to.

**The proportion fit was blocked and is now written**, and the thing that unblocked it is the
reply: `CORE-12` put `RigJoint.rest` on `RigDescription`, so the rig's rest measurements arrive
instead of having to be invented. The fit is the next section. What was written here before --
that the character's side was measurable (`armature.data.bones` carries every bone's head, tail
and length) and the rig's side was not available at all -- is kept only as the reason the fit
could not simply be written earlier, and one part of it is worth keeping as a **decision that
still holds**: shipping a copy of `rest_pose.toml` in the extension was considered and rejected,
because a session may drive a character of its own (`CORE-10`) and the Canonical Rig itself
describes as 55 joints *or* 53 (`RIG-5`), so a shipped 55-joint rest pose would be wrong for
exactly the characters a proportion fit exists for, and it would re-create the mirror `ADD-8`
removed. The addon still ships **no rig data**: `tools/build_extension.py` packages
`mocap_blender/*.py` and the manifest and nothing else, and the fit works anyway.

What was also absent and is not is the **deformation-channel declaration**; it is the section
after next.

### The proportion fit
`ADD-2`, unblocked by `CORE-12`. `mocap_blender/proportions.py` is the comparison, and it is a
comparison of two *measurements* rather than a model of a body: per bone group, **the
character's summed bone lengths over the rig's**. The rig's side is `RigJoint.rest`, head to
tail per bone; the character's is `armature.data.bones[...].length`, in scene units, which
`proportions.measure` turns into metres. One ratio per group is exactly the shape
`TargetProportions.group` carries, so nothing is reshaped on the way to the wire.

**Measured, on the UI session's non-baseline rig.** The Mixamo armature is built with each
mapped bone a known factor times the described joint's rest length, a different factor per
group, and the fit has to recover all seven: `torso 1.25000000178664`, `head
1.0000000234854396`, `arm 1.0999999912246652`, `hand 2.000000075518603`, `finger
0.8999999909325536`, `leg 1.2000000378936344`, `foot 0.7999999799162901`, against factors of
1.25, 1.0, 1.1, 2.0, 0.9, 1.2 and 0.8 -- the trailing digits are Blender's `Bone.length` being
computed in `f32`, which is worth seeing rather than rounding away. They are deliberately
**different numbers**: a fit that collapsed to one would pass a test built on a uniformly
scaled character and be wrong on every real one. `face` is declined, `0/3`: Mixamo has no jaw
and no eyes. The torso is fitted only because `chest` and `upper_chest` were mapped by hand
first -- with one of its four joints unmeasured a group is declined, not averaged -- and the
feet are complete because the described rig has no toes, which is the fit following the
description rather than the canonical list.

**Lengths, not positions, and the axis map does not enter.** `Rig::with_proportions` multiplies a
joint's *length* by its group's factor, so a ratio of lengths is the quantity the daemon will
apply. It is also the quantity that needs no conversion: the Blender/mocap-core map is a rotation
and a rotation preserves lengths, so only `convert`'s unit scale crosses the boundary here. One
consequence worth stating: a centimetre scene fits identically to a metre scene, because both
sides of every ratio move together.

**Head and tail, and nothing inferred from a neighbour.** A bone's length is `|tail - head|` for
that bone. `CORE-12` measured why -- pelvis to thigh is 12 cm while the thigh is 45 cm long -- and
the rig the daemon ships is where that number comes from, so
`test_the_real_daemon_describes_rest_geometry_a_fit_can_use` reads both out of a real
`DescribeRig`: the knee is one point (tail meets head, under 1e-5 m), the step above the thigh is
not, and the two are asserted to be different numbers.

**What it declines, and why each is a decline rather than a guess.**

- **No geometry, no fit.** `RigDescription.has_rest_geometry()` is the question -- a non-empty
  joint list, every joint of which has a `RestBone` -- and a daemon predating `CORE-12` answers
  no. `proportions.fit` then returns `None` and the Proportions panel says so. The alternative is
  a fit against zero-length bones, which is a division rather than a measurement. A `rest` that
  arrives missing `head` or `tail` is read as *no geometry* for the same reason: zeros are a
  position.
- **A partly measured group gets no ratio.** A ratio of two sums is a ratio of sizes only when
  both sums cover the same joints, so one unmapped joint declines the whole group, with the count
  shown (`face: not fitted, 0/1 joints measured`). Measured cost of not doing this: the UI
  session's `face` group would have come out `0.625x` off one mapped thigh in the unit test's
  case -- a character declared to have legs a third shorter than it has. It is also why a group
  holding *two* chains (two legs, ten fingers) is still correct: both sides sum the same set, and
  a ratio does not care how many chains it is spread over.
- **A zero-length rig chain gets no ratio**, because `1 / 0` is not an answer to "how much
  bigger".
- **`JointGroup.OTHER` is not a proportion group.** `mocap_retarget::target::proportions` looks
  every key up in `mocap_rig::rig::Group`, which has eight variants and no catch-all, so a ratio
  keyed by `other` is a **refused session** rather than a weaker fit --
  `test_a_proportion_group_the_rig_does_not_have_is_refused_rather_than_ignored` has the daemon's
  own message for it. `protocol.JointGroup.PROPORTION` is the bound, and it is the protocol's
  rather than this client's preference.

**`scale` stays at the identity, and that is a decision with a named cost.**
`Proportions::factor(g)` is `scale * group[g]`, so a non-unit `scale` multiplies *every* group,
including the ones the fit declined to measure -- "declined" would stop meaning "unchanged" --
and each measured ratio would then have to be divided by it: one number defined twice, which is
how two sides come to disagree. So the groups carry the whole answer. The cost: the one quantity
only `scale` carries is the **root's rest offset**, so a character fitted group by group keeps the
rig's root height. Fitting that is a second measurement ("how tall", which `CORE-12` points at one
joint's `head[1]` for) and it is not made here. A uniformly larger character is therefore fitted as
eight equal group ratios, which differs from a `scale` fit in exactly that one quantity.

**The joint-to-bone answer is the bone map's, against the described rig** (`ADD-10`).
`properties.proportion_fit` hands `rigmap.map_bones` the session's own joint list, the one the
applier and the bake writer index by, so the bones a group's ratio is measured on are the bones
that group's joints drive. It used to be the canonical map with each described joint's name
looked up in it, which fitted nothing for a character that **renamed** its joints (`CORE-10`).
Against the described rig those names are matched as that rig spells them, by the same tolerant
rule, and a group whose bones still cannot be told is declined as before. A renamed character
is not in any test here, so that it now fits is the code's reading and not a measurement.

**The answer has a route, and it is opt-in.** `protocol.session_options` gained `target` and
`protocol.target_character` builds a `TargetCharacter` -- every field spelled, including the
empty ones, because the Rust struct is `#[serde(deny_unknown_fields)]` and a key got wrong is a
refused session rather than a character quietly missing a difference. `send_proportions` is
**off by default**: a session driving a fitted character describes a rig of its own, which the
bone map now follows (`ADD-10`), and whether a fit should be sent without being asked is the
owner's default to set. What the target carries is **proportions only**: no `names` and no
`mapping`, because a fit measures lengths and must not also claim which bone drives which joint.

**Asserted at both ends.** `tests/test_proportions.py` is the arithmetic and every decline, in
plain CPython; the UI session is the fit on a real armature through real `bpy`, with the panel's
own lines and the `CreateSession` that carried the target; and
`test_a_fit_the_addon_computed_is_applied_by_the_real_daemon` is the loop closed against
`mocap serve` -- describe, fit, send, describe again -- recovering `1.25x` legs from the second
description's own geometry with the arms asserted unchanged, and `SessionInfo.target` naming the
character the daemon understood. That test is the Python counterpart of
`crates/mocap-daemon/tests/protocol.rs::a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else`,
and like it the character renames every bone so the fit can never be reading a canonical
spelling.

**What `RestBone.parent` is for, and why the fit does not walk it.** A group's span is the sum of
its own bones' lengths, and a sum needs no chain order, so the fit reads `head` and `tail` and
never a parent. The index is decoded all the same (`RestBone.parent`, `None` meaning root rather
than unknown) and asserted against the real daemon, because it is the only thing that makes the
chains recoverable at all -- names cannot give them once a character has renamed them. The Rust
reference test's parent walk is a proof that they *are* recoverable, not a step of a fit.

### The armature the addon stands on
`ADD-12`, on `CORE-13`'s second form of `SessionOptions::target`. The fit above states
*differences* from the Canonical Rig, which is the wrong shape for a character whose differences
the diff cannot express: that character could be **baked** by `mocap bake --target` and not
**streamed** from the scene it lives in. `mocap_blender/armature.py` is the read that closes it --
`armature.data.bones` to `protocol.target_armature` -- and `properties.scene_armature` is the
scene half, behind the **Send the whole armature** toggle in Character setup.

**What leaves Blender, per bone**: the head, the bone's **frame including roll**, the length, the
parent's index and a canonical `like` hint. The frame is why this is worth sending rather than
describing. `tail - head` fixes a bone's direction and says nothing about its roll, which is why
`ArmatureBone` carries `rest_rotation` and a `length` instead of a tail, and `IO-6` measured what
a client without `bpy` loses to that: a BVH hierarchy states no roll at all, so 5 of the 55 bone
frames of the Mixamo rig it imports are `Quat::between`'s minimal-twist guess. `bpy` has the roll
the file format does not, which makes this addon the one client that can send a *complete*
armature.

**Head and frame come off one matrix.** `bone.matrix_local`: its translation is the head and its
three columns are the bone's axes. Blender states the head a second time as `bone.head_local`, and
reading it there would be the same number from two places -- so the session holds the two equal
(to 1e-06 m over all 159 bones) rather than this module choosing between them.

**The axis map multiplies on the left, and that was a bug before it was a rule.** The first
version converted the frame with `convert.rotation_from_blender`, the conjugation every pose in
this addon goes through. It is right for a pose *delta* and wrong for a frame, because it
relabels the local axes as well, so the frame's +Y becomes the image of the bone's local Z.
Measured through a real `DescribeRig`: the metarig's worst described tail then lands **0.55 m**
from where Blender has it (`thigh.R` -- most of a thigh), and nothing else in the addon notices,
because no other path converts a rest frame. `convert.frame_from_blender` is the
left-multiplication; left-multiplied, every described tail is Blender's own to **1.9e-07 m**.
Rejected: converting at the call site with a comment. The distinction is one line of arithmetic
and a paragraph of argument, and the paragraph belongs where the Y-up/Z-up rule already lives.

**The order is produced, not relied on.** `TargetArmature.bones` must be root first with every
parent before its children, because a bone's `parent` is an index into that list.
`armature.data.bones` makes no such promise -- it is the armature's own order, which a user who
reparents a chain changes without renaming anything -- so `armature.order` is a stable
depth-first walk from the roots. Measured: for the Rigify metarig the two orders happen to agree
in **all 159 positions**, which is exactly the reason not to depend on it; that is a property of
how that rig was built, not a guarantee.

**The whole armature, and no opinion about which bones matter.** Every bone is sent, helpers
included. Which bones of a Rigify rig mocap should *drive* is the deform set ([DEC-13](../../docs/adr/dec-13-driven-bones.md)), but
that is a statement about driving, not describing, and sending a subset would conflate them: an armature is a statement of what the character
has, the mapping is `automap`'s and the verdict is the conformance report's.

**The `like` hint, and what it does not claim.** `like` names the canonical bone a bone takes its
per-bone parameters from -- group, joint limits, rotation order, optionality -- because an
armature file carries none of those. It is a hint and not an identity claim (`IO-6`), kept one by
where it comes from: `rigmap`'s name match, the same source `mocap_io::bvh::armature` uses, taken
against `rigmap.CANONICAL` and never against a described rig. The field has to name a bone
`Rig::canonical()` has (anything else is `RigError::UnknownBone`), so this is the one caller
`ADD-10` deliberately left on the canonical list: `runtime.rig` may be a character's own rig,
whose joint names are not canonical bones. Measured on the metarig: **50 of 159**
bones carry a hint -- the 50 of 55 canonical joints `rigmap` matches on that rig, a number
`tests/test_rigmap.py` owns -- and the hint is not cosmetic: the session's description comes back
spread over **seven** joint groups -- `torso`, `face`, `arm`, `hand`, `finger`, `leg`, `foot`
(the metarig's neck and head bones are its numbered spine chain, which `rigmap` refuses to
guess at, so they inherit `torso`) -- where a rig built from an armature with no hints at all
inherits every bone's parameters from the canonical root and answers with one group for
everything.

**What it costs on the wire**, recorded rather than bounded, the way `CORE-13` recorded its own:
the 159-bone metarig is **22,119 bytes** of CBOR as a `TargetArmature`, against that item's
6,709 for the 55-bone Mixamo import. Per bone those two are not comparable -- 139 bytes here
against 122 there is this package's encoder always writing 64-bit floats where `ciborium` writes
the narrowest lossless width, not a difference between the characters. The comparison that
matters is with the 10,399-byte reference frame in `mocap-core`'s README: **2.1 frames**, sent
once per session rather than sixty times a second. No cap is declared here, for `CORE-13`'s
reason -- the per-subject latent budget exists because a latent rides in every frame, and an
armature is session setup.

**The capability gate.** `session_armature` is the first name in `capability::ADDITIVE` to gate a
*payload* rather than a command, and it needs one for the same reason a command does: an older
daemon's `target` is a `TargetCharacter` with `deny_unknown_fields`, so an armature's keys do not
make a quietly canonical session, they make the whole `CreateSession` undecodable.
`properties.session_target` raises `client.Unsupported` and **nothing is sent** -- not the
armature, and not a canonical session either, because a user who asked to stream their own
character must not silently get somebody else's. The same reasoning fixes two more cases: a
missing armature is a refusal from the operator rather than a fallback to the fit, and with both
toggles on the **armature wins**, since one field carries one character (`CORE-13`) and of the
two forms the armature is the character while the fit is a diff against a rig it has already been
said not to be.

**What it judges: nothing structural.** An empty armature, a second root and a bone before its
parent are `Rig::from_armature`'s refusals and reach the client as themselves (`IO-6`), and a
non-conformant character is refused with `mocap-retarget`'s report. A client that re-decided any
of those would be a second copy of the rule that can disagree with the daemon. What the panel
does is *say* what will be sent -- `159 bone(s), 50 hinted`, and the root count where it is not
one -- which is checkable against the armature the user is looking at. The two client-side
refusals that remain are not judgements about rigs but about the bone list being one: a repeated
name, and a parent outside the set, both of which would make the parent indices mean something
other than the hierarchy on screen, and neither of which `bpy` can produce.

**Asserted against a real `mocap serve`, in a real Blender**
(`tests/test_headless_blender.py::RealArmatureSession`). A Rigify metarig has **every** bone
rolled, by a different angle each, and Blender itself says what a roll is: no head, no tail and
no length moves (to 1e-06 m) and every frame does -- the same statement
`crates/mocap-core/tests/protocol.rs::an_armature_bone_carries_a_frame_a_tail_cannot_express`
makes on the Rust side. The session is then created by the operator an animator presses, and
`DescribeRig { session }` answers the **armature's own 159 joints**, in the order sent, under its
own names. Every described head and tail, converted back with the SPEC's rule restated in
`tests/blender_space.py`, lands on the bone Blender has; the **tail** is the frame arriving, since
the daemon is sent no tail and rebuilds one from `rest_rotation` and `length`. The payload's own
byte count is recorded there too, on the character a user actually has.

The roll itself cannot appear in a description -- that is what "a tail cannot carry it" means --
so it is measured where it does appear: two further sessions whose payloads are identical bone
for bone **except** `rest_rotation` (asserted field by field before either is sent) answer the
same pushed frame with poses **0.671** apart. The pair is the metarig with its face chain
deleted, 67 bones, and the reason is cost rather than taste: the retarget's per-frame work grows
with the bone count (10.2 s for 159 bones against 1.7 s for 67, debug build), while the
description the criterion rests on costs 0.2 s at either size. Whole session: **3.9 s**.

**What it did not do, and what does now.** It says which character the *daemon* drives. Which
of the armature's bones the *addon* keys when those poses come back is `ADD-10`'s: with the bone
map on, the applier and the bake writer index by the session's described rig, and for this
session that is the armature's own bones, each mapped to itself -- asserted on this session's
real description (159 joints, the identity). With the map off they zip by index, which for an
armature session is the same answer, since the description is in the armature's own order.

### The deformation-channel declaration
The "Data mapping" line above puts the mapping of deformation channels onto shape keys and
custom properties in **character setup**, and `ADD-2` asked for the one target
that mapping could not reach: **bone scale**. The Deformation channels panel (a child of
Character setup, like Conformance) is it, and the shape of it follows from what the addon knows:

- **The rows are the channels that have arrived.** `mocap.declare_channels` fills one row per
  name in `runtime.channels_seen`, which the dispatch accumulates from `PoseFrame.pose.channels`.
  There is no list of channels held here, because the canonical list *is* rig data
  (`canonical_rig.toml`'s `[[channel]]` tables) and `Reply::Rig` does not carry it -- so the
  operator **refuses** with "no deformation channel has arrived yet" rather than offering rows
  for channels this daemon may never send. Running it twice adds only what is new: a declaration
  is work, and a second take must not undo it.
- **`auto` is the default, and it is the old behaviour named.** A row starts at `auto`, which
  resolves exactly as it did before the declaration existed -- a shape key of the channel's own
  name where the character has one (the SPEC's "deformation shapes"), a `mocap_<name>` custom
  property on the armature otherwise. `properties.channel_targets` leaves `auto` rows out, so a
  character that declares nothing behaves exactly as it did before this panel existed. A *half-filled* row (a bone scale with no
  bone, a mode this build does not know) is read as incomplete and falls back the same way,
  which is one rule in `bake.resolve_channel` rather than two filters.
- **The scale is `mocap-rig`'s, not a new one.** `bake.channel_scale` mirrors
  `mocap_rig::deformation::bone_scales`' two scaling kinds: `axial` is `1 + v` along the bone and
  `1 / sqrt(1 + v)` across it, so `sx * sy * sz == 1` exactly, and `limb` is `1 + v` along the
  bone and nothing across it. The other two `ChannelKind`s are not scales there either --
  `SpineCurve` folds into rotations before a pose leaves the daemon, `Shape` is a morph target --
  so the declaration offers the two that are. Two channels on one bone **multiply**, as that
  function's per-joint accumulator does, and a bone whose channels are all absent is written back
  to `(1, 1, 1)`, because `bone_scales` starts each frame from rest and a squash that froze on a
  character would be worse than none.
- **No roll convention was needed, and that is why.** Both kinds are isotropic across the bone,
  so which of the daemon's cross-section axes is Blender's X never arises; a channel that scaled
  X and Z differently would need one, and `mocap-rig` defines none.
- **The clamp is not mirrored.** `bone_scales` clamps a value to the channel's own `min`/`max`
  from the rig file, which is rig data the addon does not carry. The one bound it applies itself
  is that a bone is not collapsed or mirrored: a value at or below -1 leaves the bone at rest
  rather than writing an infinite or negative scale.
- **The bake keys what the declaration named.** A declared scale keys the bone's three `scale`
  components in the `deformation` layer, read back off bpy like every other curve, so the
  conversion still has one home. The reduced key set names *channels*, so a bone driven by two
  channels is keyed on the frames **any** of them is keyed on -- the union, because the
  alternative drops a key a channel asked for. A declared channel that never arrives gets no
  curve at all: a flat 1.0 curve would claim a measurement nobody made.

**What this is not.** It is the *local* declaration: what a channel drives on **this**
character. Declaring channel **support** to the daemon -- a target's channel list and ranges,
which `mocap_rig::deformation::ChannelSupport` compares and `mocap-retarget`'s conformance
report reads -- is a different thing and is still impossible here, because channels and
proportions travel on `SessionOptions::target` (`CORE-10`) and `protocol.session_options` has no
`target` field. `crates/mocap-rig/SPEC.md` and `crates/mocap-retarget/SPEC.md` say "the addon
cannot declare channel support at all (`ADD-2`)", and that sentence is still true; this section
is not it.

Measured in the headless UI session, on the Mixamo rig: two channels arrive (`squash`, which the
character has a shape key for, and `stretch_torso`, which it does not), `declare_channels`
produces two `auto` rows, `stretch_torso` is pointed at `mixamorig:Spine` as `axial`, and the
applied frame scales that bone to `bone_scales`' own value with `sx * sy * sz = 1` while the
`mocap_stretch_torso` custom property it used to land on is **not** written -- the property is
deleted first, so "it went to the bone instead" is a measurement. The bake then leaves three
`pose.bones["mixamorig:Spine"].scale` curves and the `squash` shape key's, and no
`["mocap_stretch_torso"]` curve.

### The debug overlays
Three toggles, and **all three draw**, each from a stream of its own:

| Toggle | What it draws | Where the data comes from |
| --- | --- | --- |
| Fused skeleton | The Perception Stream's own fused joints, as world-space points | `Event::Frame` -> `subjects[].body.joints`, which the dispatch keeps as `runtime.frame`. It was being dropped on the floor: nothing handled `Event::Frame` at all. |
| Confidence | The driven bones' heads, coloured along a red-to-green ramp | `PoseFrame.confidence`, kept as `runtime.confidence`. It reached the applier and nowhere else. |
| Physical Body | The body the session's physics alignment simulates, as a wireframe: each link's collision shape, the contact pads, and each ground contact as its normal | `Event::Body` on `StreamKind::Body` (`body_stream`), kept per track as `runtime.bodies`. |

**The Physical Body used to draw nothing, because nothing carried one.** `StreamKind` was
`Frames`, `Poses`, `Engine` and `Governor`, and the toggle stayed with the reason drawn beside
it, since drawing the solved character and calling it the Physical Body would have been an
invention. The stream now exists (`crates/mocap-core/README.md`, *the Physical Body, as a
stream*) and what is drawn is the daemon's own body: a capsule arrives as its two ends and a
radius, a box as its centre, frame and half extents, a sphere as its centre and radius, all
already posed in world space, so the addon holds no copy of `mocap-physics`' body and infers
nothing. A capsule is drawn as a ring at each end, four lines down its side and two half
circles over each cap; a box as its twelve edges; a sphere as three great circles; a pad as a
sphere in a second colour; a contact as its normal at a fixed 0.1 m in a third -- fixed, because
a length scaled by the force would need a scale nobody has chosen, on a figure the kinematic
stand-in does not measure. The wireframe is built in the stream's own Y-up frame and each
vertex crosses into Blender once, through `convert`.

**The body exists only while the session aligns**
([DEC-41](../../docs/adr/dec-41-physics-refines-motion.md)), and the addon can now ask for
that: the Mode panel has **Physics alignment** (the daemon's default, `Kinematic` or `Rapier`),
sent as `SessionOptions::align`. Left at the default it sends no `align` key at all, so the
message is the one every session sent before. A request is gated on `session_align` although
the field is ignorable, because an older daemon would skip it and create the session unaligned
without a word, and the overlay would then sit empty with nothing to say why.

**A session with no body says so, in the daemon's words.** Subscribing to `Body` on a session
that does not align is refused -- `session N does not align, so it has no Physical Body to
stream: ...` -- and the Debug panel shows that sentence. The daemon refuses the whole
`Subscribe` and leaves the connection's previous one in place, so `Runtime` asks again for the
streams named beside the body, and does not name the body to that session a second time. The
panel tells the other empty cases apart as well: not connected, a daemon that does not
advertise `body_stream` (to which the name is never sent, since it could not decode the
message), no session, and a session that has sent no body yet. A link in a shape the addon
cannot read is counted and reported, never drawn as some other shape.

**What it is a picture of.** The body *the simulation holds*, in the session's world frame: the
canonical body, not the session's character. The pose stream goes on through post-processing
and retarget-out; the body does not. On a character of other proportions the two will not
coincide, and on `Kinematic` the body is the reference re-posed, which cannot fall -- so what
the overlay shows there is that alignment is running and where it has the body, not a
measurement of the motion.

**Points for two, lines for the third.** A skeleton is lines only if something says which joint
is whose parent, and nothing the addon receives does: `RigDescription` carries names and groups,
a perception observation carries a `skeleton_id` whose topology lives in `mocap_core::topology`,
and the addon mirrors neither (`ADD-8`). The confidence overlay *does* have the armature's
hierarchy and still draws points, so that the two are read the same way. The body is the case
where the data states its own geometry, and its wireframe is those shapes and nothing between
them: no link is joined to another, because the stream carries no hierarchy either.

**An image-space observation is counted, not projected.** `Space::Image` positions are
`[u, v, depth]` in a camera's pixels, which is not viewport geometry; projecting one needs
intrinsics, and this addon estimates nothing about cameras. The Debug panel reports the count, so
an overlay that draws nothing because every observation was 2D says why.

**Two of the three have to be asked for**, and that is the one place a toggle sends a message:
`Event::Frame` and `Event::Body` reach a subscriber only. `Session::subscribe` **replaces** the
connection's subscriber rather than adding to it, so there is **one** `Subscribe` for all the
toggles (`overlay.streams`): `Poses` always, because asking for anything else alone would stop
the poses the character is driven from, `Frames` while the fused skeleton is on, `Body` while
the Physical Body is on and can be answered. Nothing is unsubscribed when an overlay goes off,
for the same reason. A subscription does not carry over to a new session, so the UI registers
`runtime.on_session` and asks again when one is created: a toggle left on draws on the next
session without being touched, and a session with no toggle on is sent no `Subscribe` it did
not get before.

**What is covered, measured on the pinned Blender (5.2.3 LTS, `blender -b`).** The split between
what a headless run can see and what it cannot is sharper here than the old "an overlay is a GPU
draw handler, which no headless test could exercise" suggested:

- `bpy.types.SpaceView3D.draw_handler_add` / `draw_handler_remove` **work with no window**, so
  which handler each toggle installs, that switching one off leaves the others, and that
  `unregister()` leaves none behind are asserted against the real `SpaceView3D`;
- `gpu.shader.from_builtin` and `gpu_extras.batch.batch_for_shader` **work after `gpu.init()`**
  (without it: `SystemError: GPU functions for drawing requires the gpu module to be
  initialized`), so the session compiles the shader and builds both batches too -- `POINTS` for
  the fused skeleton and `LINES` for a body of one capsule, one box, one sphere, a pad and a
  contact, which is 137 segments and 274 vertices. The addon never
  calls `gpu.init()` -- a Blender with a window has one already -- so that call is the test's,
  and a Blender that cannot give a GPU context prints `OVERLAY-GPU-SKIPPED <reason>` instead of
  failing;
- `GPUBatch.draw` is the uncovered remainder, and it is **one call**: it needs a region and a view
  matrix. The two guards above it (overlay off, nothing to draw) are called in the session.

**The Physical Body, end to end.** Three layers, and which is which matters:

- `tests/test_overlay.py`, plain CPython: the wireframe's geometry by its properties -- every
  vertex of a capsule one radius from its axis, including along each world axis; a box's twelve
  edges along its own rotated axes; the colours; the conversion; which streams the toggles ask
  for and the reason shown for each empty case. `tests/test_protocol.py` and
  `tests/test_runtime.py` are the decode and the dispatch.
- `tests/test_headless_ui.py`, real Blender, **mock** daemon: the toggle installs the handler;
  an unaligned session's refusal reaches the panel verbatim, the other streams are re-asked
  and the body is not asked for twice; `Physics alignment` puts `{"simulator": "Kinematic"}`
  in `CreateSession`; the new session is subscribed by the hook with the toggles untouched; a
  body sent by hand becomes the geometry, the panel line and the `LINES` batch; and a daemon
  without `session_align` is refused in the client with nothing sent. The mock simulates
  nothing -- the body there is a fixture.
- `tests/test_daemon_launch.py`, **real** `mocap serve`, no Blender: an aligned Push session is
  sent three frames of the rig's own rest pose and `Runtime` ends up holding the daemon's body
  -- 52 links (46 capsules, 5 boxes, 1 sphere) and 2 pads, every one in a shape the addon
  reads, with its wireframe standing between the floor and a head's height -- while the pose
  stream keeps flowing; and an unaligned session's refusal is the daemon's own sentence, after
  which a pushed frame's pose still arrives on the re-asked subscription. That body is the
  **kinematic** stand-in's: this suite's daemon is built without the solver.

What no layer has: a real body drawn in a real viewport. The real daemon's body is decoded
outside Blender, and the body drawn inside Blender is a fixture; `GPUBatch.draw` is not called
for either. Nothing here measures the stream's cost to a session's frame rate.

**One gap, stated rather than hidden**: the handlers are synced from the toggles' own `update`
callback and from nothing else, so a toggle saved *on* in a .blend installs no handler until it
is touched. The fix is a `bpy.app.handlers.load_post` handler, and it is not taken here because
asserting it needs a file load inside the headless session, which would destroy the scene that
session builds.

The geometry is therefore kept out of the GPU path on purpose -- `fused_points`,
`confidence_colour`, `point_geometry` and the body's `shape_segments`, `body_segments` and
`body_lines` are plain functions over plain data, asserted in `tests/test_overlay.py` outside
Blender -- and the bones the confidence overlay colours come from
`properties.bone_names`, the same answer the applier and the bake writer use, so the overlay
cannot disagree with them about which bone a joint is.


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
  capability added on either side fails until the other follows. That is what happened next:
  `ADD-3` added `bake_reduce` to the daemon, and this test failed until the mock advertised it
  *and* answered it -- the mechanism working rather than a nuisance.
- **A command it cannot decode used to close the connection**, rather than answering `Err`. The
  mock decodes with this package's own CBOR codec and accepts anything the addon can encode; the
  real daemon decodes into a Rust enum, and a `StreamKind` in the wrong case failed inside the
  decoder. Finding it here is what filed `DMN-16`, which has since **fixed** it: the daemon now
  answers such a message with `Refused` carrying `RefusalKind::Undecodable` and skips it, so the
  connection survives and the next request on the same socket is answered. The test that
  asserted the old behaviour asserts the new one, including that the refusal carries **no
  request id** -- the id is inside the bytes that failed to decode -- so it is reportable but
  never correlatable with the pending `call`, which waits out its own timeout while the refusal
  surfaces as an event.
- **A failing job fails late.** `LoadTake` on a missing file is answered `Err` synchronously, but
  `Bake` on the same path is answered **`JobStarted`** and only then an `Event::JobFinished`
  carrying `Failed`. The request succeeding is not the job succeeding, and the mock chose both
  shapes itself. `CreateSession` with a Take source that is not there succeeds too.
- **It serves more than one connection at once**; the mock serves exactly one.
- **The stop path was worse than `CLI-7` said, for this module — and is now fixed.** `serve`
  handles no signals, so the addon's SIGTERM left the socket file behind (exit `-SIGTERM`, file
  present). The consequence was the worse part: readiness here was *the socket file exists*,
  which the stale file already satisfies, so **the next launch was reported ready before that
  daemon had bound** and a connect straight afterwards was refused — the CLI spec's mitigation
  held, but only on a retry. [DEC-25](../../docs/adr/dec-25-daemon-shutdown.md) fixed both
  halves on this side: `stop` sends the protocol's `Shutdown` before falling back to the signal,
  so a daemon this addon stops exits **0** and removes its own socket; and `socket_ready` is a
  real connect, as `tcp_ready` always was. Signals in `serve` stay unhandled by that decision,
  which is why the connect probe still earns its place — SIGKILL is the fallback and a crashed
  daemon leaves the file behind regardless.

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
`canonical_rig.toml` bone by bone. Matching against a *described* rig is what `rigmap` now does
(`ADD-9`): a map is built against a `JointList` -- the described rig's joints when one is in hand,
the canonical name list when none is -- so a 53-joint character's map has 53 entries at that rig's
indices and the bones it has no joint for are reported unused rather than mapped onto the joints
that moved up. The matching stays keyed by joint *name* throughout (the rewrite tables, the stem
table); only the final index comes from the joint list, which is why this was a change to the
module and not a parameter threaded through it. The count is read from `len(RigDescription.names)`
and **never** from `skeleton_id`, because the echo identifies the question and not the rig. Two
smaller calls, both deliberate: the no-rewrite stem guard is the *matched* rig's spellings, so a
rig that calls a joint `arm_l` keeps it instead of having the `arm` synonym fire; and a description
carrying zero joints is read as no description, since a `0/0 joints mapped` map would quietly drive
nothing. What is still the name list is the **UI** -- Character setup maps with no `rig`, which is
honest while nothing is connected and stale once something is, and is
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
name for name; every joint carries its **rest geometry** (`CORE-12`), which
`test_the_real_daemon_describes_rest_geometry_a_fit_can_use` reads head, tail and parent out of --
see "The proportion fit"; an unknown `skeleton_id` is refused *without* dropping the connection;
an unknown session is refused with `no session 999`; and **omitting `session` and sending an explicit null
are the same question** -- `#[serde(default)] Option<SessionId>` -- asserted by running both
against the real decoder. The addon sends the null, which is what every other optional field in
`protocol.py` does. The **53-joint toe-less case** is reached through the protocol rather than
simulated: a session created with `SessionOptions::target` dropping `toe_l`/`toe_r` is described
as 53 joints, and the layer partition over it is asserted. (The target is built by
`protocol.target_character`, which `ADD-2` added along with the fit that fills its
`proportions`.) There is no ciborium golden byte vector for the command; the real daemon decoding it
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
  calibration and no frames behind it, so its *name* resolves to nothing. That is why its
  **geometry** travels instead, which is the next paragraph.

**The scene camera now stages, as `Style::view` (`ADD-11`).** `CORE-6` put
`Option<CameraView { position, target, focal_length_mm, sensor_width_mm }>` on `Style` and
`DMN-14` made the daemon prefer the message's geometry over the calibration lookup;
`crates/mocap-daemon/SPEC.md`'s `DMN-6` row assigned the client half here, and
`operators.scene_camera_view` is it. What travels, and what each part cost:

- **Position and look-at**, through `convert` -- this addon's one home for the Y-up/Z-up and unit
  rule. The look-at is a *point*, one metre along the camera's own -Z, which is where a Blender
  camera looks; `convert.LOOK_AT_DISTANCE_M` is that constant and it is deliberately the same 1 m
  `mocap_daemon::camera::TARGET_DISTANCE_M` places a calibrated camera's target at, so a
  difference between two staged sessions is never this number. Only `target - position` is ever
  read, so the distance is arbitrary and only has to be clear of the degenerate case where the
  two coincide. The direction is read off the world matrix's third column **normalised**, so a
  camera object the user scaled still aims by a unit direction.
- **The lens**, and here the two sides genuinely disagree about a name.
  `CameraView.sensor_width_mm` is the *horizontal* fit, which is what
  `CameraView::horizontal_fov` reads; Blender's `Camera.sensor_width` is only the horizontal fit
  when `sensor_fit` says so. `convert.horizontal_sensor_mm` is the translation: `HORIZONTAL`
  passes `sensor_width` through, `VERTICAL` is `sensor_height * aspect`, and `AUTO` fits the
  larger image dimension, so it is `sensor_width` for a landscape or square render and
  `sensor_width * aspect` for a portrait. Sending `sensor_width` unconditionally would have been
  wrong for exactly the cameras whose fit is not the default, and silently.
- **Nothing, for a camera that is not one.** A non-perspective camera has no focal length that
  means a field of view -- `horizontal_fov` reads a non-positive one as none -- so no view is
  sent and the panel says why, rather than passing `ortho_scale` off as millimetres. An object
  that is not a camera at all is the same abstention, because the pointer property cannot rule
  one out.
- **One camera per message.** A calibration camera name **wins and travels alone**: the daemon
  prefers geometry (`DMN-14`), so sending both would silently stage for the scene camera instead
  of the camera the user picked. The scene camera's *name* still travels beside its geometry,
  because that is what `Style::camera` is once geometry is present -- the name to show a user.

**Measured against the real daemon, on poses it produced.**
`test_a_session_staged_by_the_scene_camera_differs_from_one_staged_by_the_calibration` drives
three sessions through `mocap serve` with the same eight pushed frames and three styles -- the
scene camera's geometry, a name resolved against a pushed calibration, and neither -- and all
three answers differ. That is three facts: the geometry stages with no calibration anywhere (the
case `DMN-6` left inert), the calibration route still stages (so the comparison is between two
staged sessions rather than against a dead route), and the two differ. The frames are pushed one
at a time and each one waited for, because the style stack keeps a per-track history window: a
dropped frame would style a different window and would read as a staging difference, which is the
one way that test could lie. The wait is `tests/waiting.py`, so what is bounded is silence and
not the work (`DMN-18`).

Camera *sources* are still a plain text field, and there are no preview thumbnails: both need the
capture system's listing, which is not defined yet (`ADD-5`).

### Protocol gaps the bake found
Two fields `mocap-core` did not have, proposed rather than invented here. **Both have since
landed, in the shape proposed**; they are kept here because the shape is the record of why the
protocol looks like this:

- **A reduction on the bake job. Landed on all three sides** -- `CORE-7` in the protocol,
  `ADD-3` in the daemon and here. The proposal was
  `Command::Bake { reduce: Option<ReduceOptions> }` (the `position`/`rotation`/`weight`
  tolerances) plus one event before the pose stream,
  `Event::BakeKeys { job: JobId, keys: Vec<(Curve, Vec<u64>)> }`, which needed `Curve` and
  `ReduceOptions` to move out of `mocap-retarget` into `mocap-core` because the protocol cannot
  depend on the retargeter. That is what shipped, field for field, and the move is why
  `clip.py` mirrors `mocap-core`'s `clip.rs` for the vocabulary and nothing for the algorithm.
  A *capability* was needed for the field even though an additive field is normally ignorable:
  not to protect the daemon, which skips an unknown key, but because a client that assumed the
  key set were coming would key nothing -- see "The bake".
- **A rig description. Landed, on both sides** -- `CORE-8`/`CORE-11` in the protocol,
  `DMN-13` in the daemon, `ADD-8` here. What the addon does with it is "Asking the daemon for
  the rig", above.

`tests/test_rig_baseline.py` is the measurement the version pin rests on. It re-runs
`tools/extract_rigify_rest.py` against the installed Blender in a throwaway copy of its input
tree and compares the result with the shipped `crates/mocap-rig/data/` files number by number.

The protocol encoding was cross-checked against `ciborium` itself: the golden byte vectors in
`tests/test_protocol.py` come from a throwaway Rust program built on the `protocol.rs` type
definitions, and `ciborium` was confirmed to accept this client's output (64-bit floats where a
field is `f32`, and explicit CBOR nulls for `Option` fields). `ADD-3`'s two `Bake` vectors -- with
`reduce` null and with tolerances -- were produced the same way, from a throwaway test in
`crates/mocap-daemon/tests/protocol.rs` that printed `wire::encode`'s bytes and was then deleted.
They also recorded something worth knowing: `ciborium` writes a float at the **narrowest lossless
width**, so `0.5` is two bytes, and the house tolerance of `1e-3` is *not* representable as an
`f32` -- a golden carrying it would decode to `0.0010000000474974513` and could not be compared
with what the builder was handed. So that vector uses powers of two, and the default is asserted
against the Rust default separately in `tests/test_clip.py`.

## Deferred
- **The daemon in every *Blender* test is the Python mock.** `tests/mock_daemon.py` runs
  in-process and frames and encodes with the addon's own `wire`/`cbor`, which is why the golden
  vectors tie those bytes to `ciborium`. The real binary is now in the loop outside Blender
  (`ADD-7`, "Launching the daemon"): `test_daemon_launch.py` launches `mocap serve` and runs the
  handshake and a session through it. What is still missing is the *replay inside Blender*: the
  take the headless session replays is a seven-frame fixture in the test, the "take" the UI
  session names is a text file no operator reads, and a real `mocap serve` handed that path
  creates the session and then fails the job on the missing file. The daemon's own **bake job**
  is no longer uncovered, though, and the reason is worth recording: `mocap rollout --clip walk`
  writes a real `.take` (71 frames, ~370 KB, ~1.8 s), so `test_daemon_launch.py` bakes one
  through a real `mocap serve` and asserts the reduction end to end (`ADD-3`). It is a
  *procedural* take and not a recorded one -- nothing here records from cameras, which are
  external -- so it does not settle `ADD-1`, which asks for a recorded take replayed into
  Blender. It does narrow it: the blocker is the Blender session's fixture and expectations,
  not the absence of any take at all.
- **`MOCAP_OT_stream`'s modal path cannot be covered headlessly**, and is not faked: a modal
  operator needs a window for its timer and its events, and `blender -b` has none. Its `invoke`
  refusal and its `cancel` are exercised; its timer body is `runtime.drain`, which both headless
  sessions drive on the main thread. Blender's layout engine is in the same position -- a
  `draw`'s *decisions* are asserted against real RNA, its arrangement is not drawn anywhere.
- The **Physical Body overlay** draws the body a session's alignment simulates, and has not
  been *seen* drawing it: `GPUBatch.draw` needs a region, the real daemon's body is decoded
  outside Blender and the one drawn inside is a fixture (see "The debug overlays"). It is the
  canonical body in the session's world frame, not retargeted onto the character.
- The **proportion fit** has landed and the **root's rest height** is the one measurement it does
  not make: `TargetProportions.scale` carries that and the fit leaves it at the identity, because
  a non-unit `scale` would also stretch the groups the fit declined to measure. The reason and the
  cost are in "The proportion fit"; fitting it is a second measurement with its own criterion, not
  a gap in this one.
- A **character that renamed its joints** is matched against its own described names since
  `ADD-10`, and no test here has one, so whether it then fits is unmeasured.
- Which bones a bake keys is decided ([DEC-13](../../docs/adr/dec-13-driven-bones.md): the
  deform bones) and the bone map follows the session's described rig (`ADD-10`). The map is
  still **off by default**, so the applier's index zip remains the path a scene gets until
  `use_bone_map` is switched on; changing that default is the owner's call.
- **Camera sources** are a plain text field and there are no preview thumbnails, until the
  external capture system's listing is defined. The *staging* camera is no longer in that
  position: a scene camera stages today (`ADD-11`, "The camera the addon can honestly offer").

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `ADD-1` | **A *recorded* take, as opposed to a generated one.** The session's reach is otherwise closed: a real `mocap serve` runs inside `blender -b`, solves and reduces a real `mocap rollout` take, and real f-curves carry exactly `reduce`'s key set (see "What has landed"). What the original *Testing* line asked for was a daemon replaying a **recorded** Take, and a rollout take is procedural -- the controller is the zero action, the reference is a procedural clip. Nothing in this repository can produce a recorded one, because camera capture is a separate system; that is the same dependency `ADD-5` waits on, not a gap in the addon. What a recorded take would add over a generated one is motion no part of this workspace authored, so a bake of it could disagree with the solver in ways a procedural reference cannot show. | The session replays a take recorded from real capture and asserts the baked keyframes against it. | capture system | P4 |
| `ADD-2` | **One of the three things this row carried is left, and it is not effort.** The **deformation-channel declaration** landed, the **overlays** draw, and the **proportion fit** has now landed too: `CORE-12` put `RigJoint.rest` on the description, `proportions.fit` compares it group by group with the character's own `armature.data.bones`, the Proportions panel shows each ratio and each decline, and `protocol.target_character` sends it on `SessionOptions::target`. Asserted on a non-baseline rig (the UI session's Mixamo armature: `torso 1.2500000186264504`, `hand 2.000000029802323`, `face` declined for want of a jaw bone) and closed against the real daemon, which applies the fit and describes it back as `1.25x` legs -- see "The proportion fit". What remains is the **Physical Body overlay**, and it cannot draw for a reason no work here changes: no stream carries a simulated body (`StreamKind` is `Frames|Poses|Engine|Governor`), so the toggle stays and the panel draws the reason. The one ordinary remainder is `GPUBatch.draw` itself -- a single call needing a region and a view matrix -- with both guards above it exercised. | A stream carries a simulated body and the third overlay draws it. | a body-state stream | P4 |
| `ADD-10` | **The bone map follows the canonical name list in the UI.** `ADD-9` landed the module half: `rigmap.map_bones(names, rig=...)` matches against whichever joint list it is handed, so a 53-joint session's map has 53 entries at that rig's indices and the armature's toe bones are reported *unused* rather than mapped onto the joints that moved up. What did **not** change is the UI: the Map bones operator, the Conformance panel and `_bone_names` all call `map_bones` with no `rig`, so a connected session's own rig is still not what the panel, the applier or the bake writer index by. The blocker is a **fixture**, and it was measured rather than guessed: the wiring was written, run and reverted, because `tests/test_headless_ui.py` describes a deliberately artificial **4-joint** rig and the one long Blender session connects to it *before* character setup, so the wiring correctly produced `2/4 joints mapped` and failed the session's `len(rows) == len(rigmap.CANONICAL_NAMES)`. Making it pass means rewriting that session around a plausible character rig -- which would also have to re-express `ADD-2`'s non-baseline-rig conformance coverage and the proof that the applier follows the map rather than an index zip, and which decides what the bake writer indexes by. That last part is `ADD-6`'s question, so this waits on a decision rather than on effort. The coverage it would have to re-express now exists -- `ADD-2`'s channel declaration, conformance and proportion-fit assertions have all landed -- so this no longer waits on `ADD-2`. The fit is deliberately *not* what unblocks it either: `properties.proportion_fit` looks a described joint's name up in a map built against the canonical list, so it needed no `rig=` argument anywhere and decided nothing here. | The UI passes `runtime.rig` when a session has described one, with the headless session's described rig a plausible character rig rather than 4 diagnostic joints, and the applier and bake assertions expressed in that rig's indices. **`ADD-6` is now decided** ([DEC-13](../../docs/adr/dec-13-driven-bones.md): the deform bones are the contract), so what is left here is effort and a **Blender run**, not a ruling. Two things the fixture rewrite has to get right, found by reading it rather than running it: the session's named-joint assertions (`upper_arm_l`, `thumb_2_r`, `chest`, `jaw`) and its `50/55 joints mapped` report only survive if `DESCRIBED_RIG` becomes the canonical 55 **in canonical order**, so that the described index and `CANONICAL_INDEX` agree; and `ADD-2`'s proportion-fit figures are exact literals (0.1/0.08 = 1.25 torso, 0.1/0.05 = 2.0 hand) chosen for a 4-joint rig, so over 50 mapped bones they become group **averages** and must be recomputed rather than carried over. | a Blender run | P4 |
| `ADD-5` | **Camera sources.** Launching a daemon and pushing a calibration have landed (see "Launching the daemon" and "The camera the addon can honestly offer"), but the *source* list is still a plain text field with no thumbnails, because the external capture system has no listing to read. A scene camera *can* stage now -- `ADD-11` sends its geometry as `Style::view` -- so what is left in this row is only the source list. | Camera sources are listed and previewed from the capture system's own enumeration. | capture system | P4 |
| `ADD-13` | **No daemon binary ships with the extension.** [DEC-31](../../docs/adr/dec-31-daemon-distribution.md) ruled that per-platform binaries ship inside it; what ships is the `daemon_path` preference and nothing else, which is the option that decision rejected. The paragraph under "Launching the daemon" -- the binary "is distributed separately" and "nothing is fetched or checksummed" -- correctly describes what ships today and becomes wrong when this lands. No release pipeline exists for any platform, and none has ever been run. | An installed extension starts a session on a machine with no Rust toolchain and no separately installed binary, on each supported platform; `daemon_path` still overrides a bundled binary, and `tests/test_daemon_launch.py` still passes against a developer build. **Unverifiable here**: no Blender in this environment or in CI (only a `blender-5.2.3.drv` derivation, never built), and no binary is produced. | [DEC-31](../../docs/adr/dec-31-daemon-distribution.md), a release pipeline | P4 |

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
- ~~Remote daemon (another machine with a GPU) in scope?~~ — **decided, out of scope**: [DEC-36](../../docs/adr/dec-36-remote-daemon.md) keeps non-loopback addresses refused, following [vision](../../docs/vision.md)'s non-goal of a cloud or multi-user product. The protocol staying unauthenticated is sound *because of* that ruling, so reopening it is a security design task before it is a transport one. The case most likely to reopen it is multi-camera capture, where the cameras and the GPU may not want to be in the same place.
