# 02 Interchange Format: the Perception Stream

Status: implemented · Owner: freya · Last revised: 2026-12-16

## Purpose
The only contract between extraction and the mapper. It MUST be sufficient for the mapper to work without ever seeing an image, and MUST be producible by non-camera sources (recorded mocap files, other trackers, synthetic generators used to train the policy).

## Conventions
- Right-handed, Y-up, metres, seconds. Conversions to other conventions happen at the edges (Blender is Z-up; the addon/retargeter converts).
- Rotations: unit quaternion `[x, y, z, w]`; optional dual-quaternion form for rigid transforms (roadmap item "double-quaternion, 6DoF").
- Every observed quantity is a **Measurement**: `{ value, confidence ∈ [0,1], covariance? }`. Absent data is explicit (`None`), never zero-filled.

## Frame structure (logical)
```
Frame {
  session_id, frame_index,
  timestamp: f64,                  // seconds, session clock
  subjects: [Subject],             // 0..N tracked people, stable track ids
  sources: [SourceInfo],           // which cameras/feeds contributed (provenance)
  metadata: map<string, Value>     // free-form (scene tags, fps, user labels)
}

Subject {
  track_id,
  body:   Option<BodyObservation>,
  face:   Option<FaceObservation>,
  hands:  { left: Option<HandObservation>, right: Option<HandObservation> },
  latents: [LatentVector],         // e.g. VAE codes: { name, dim, values, model_id }
  classes: [ClassDistribution],    // e.g. expression: { name, labels, probs }
  root:   Option<Measurement<Transform>>  // global position/orientation if known
}

BodyObservation  { joints: [JointMeasurement], skeleton_id }   // 3D if fused, else 2D + camera ref
FaceObservation  { landmarks, blendshapes?, head_pose?, gaze? }
HandObservation  { joints: [JointMeasurement] }
JointMeasurement { joint_id, position?, rotation?, confidence, covariance? }
```
### Latents ride inline, within a budget

**Decided: latents travel inline in the frame**, in `Subject::latents`, not in a side channel
keyed by track id. This resolves `CORE-4`.

The slot has been in the frame since the founding and nothing has wanted it elsewhere. Inline
keeps the frame the single unit of time: a latent in a side channel would have to be rejoined to
its frame by `(frame_index, track_id)`, which means a second ordering, a second drop policy and a
second thing to validate — and a latent that arrives for a frame already consumed is worse than
one that arrives late with it. It also keeps a Take file self-contained, which is the property
the whole "source video is referenced, not embedded" rule depends on for everything else.

The cost of that is that a wide code inflates **every** frame, so the decision carries a cap:
`stream::MAX_LATENT_VALUES_PER_SUBJECT` = **256** `f32` values, summed over one subject's
`LatentVector`s (`Subject::latent_values`).

- **The cap is per subject, not per frame.** Three people legitimately carry three times the
  latents; the answer to a crowded frame is not a narrower code.
- **256 is eight times the 32-wide latent the VQVAE prior defaults to** — room for a body, a
  face and a per-hand code each at that width, with headroom — and costs about 1.3 KB of CBOR,
  under an eighth of the 10 399-byte reference frame above. Something wanting more than that is
  the side-channel case this decision rejected, and should reopen it rather than grow quietly.
  (The width is `mocap-nn`'s `DEFAULT_LATENT`, which is `mocap_style::LATENT_DIMS`; this crate
  depends on neither and does not import the number.)
- **Over the cap the frame is refused**: `validate_frame` returns
  `ValidationError::LatentBudget { what, values, cap }`. Not truncated — a silently shortened
  latent decodes into a vector of the wrong width, which is a wrong answer rather than a smaller
  one — and not passed silently.

Enforced by `tests/validate.rs`: accepted exactly at the cap, refused one value over, the budget
read as the sum over a subject's vectors rather than per vector, three subjects each at the cap
accepted, and the latent widths a prior actually emits asserted to be well inside it.

### Fixed topologies for this project
The body topology is the Canonical Rig's bone set, defined in [mocap-rig](../mocap-rig/SPEC.md).
- **Body**: humanoid skeleton including both hands.
- **Hand**: five digits per hand, 21 joints (wrist plus 4 per finger: thumb CMC/MCP/IP/tip, other fingers MCP/PIP/DIP/tip), MediaPipe-compatible ordering.
- **Face**: the canonical representation is **blendshape weights** in the Faceit expression set: the 52 ARKit shapes as the required baseline, with Faceit's extended sets (tongue, visemes, FACS) as additive topologies. `FaceObservation` carries `blendshapes` (named, with confidence), `head_pose`, `gaze`; landmarks are optional intermediate data.

`skeleton_id` / landmark-set ids name a topology defined in `mocap-core` (e.g. COCO-17, COCO-WholeBody, MediaPipe-like, a 52-blendshape set). New topologies are additive. The left/right **flip maps** of those topologies live here too (see [Keypoint flip maps](#keypoint-flip-maps)), because they are a function of the name lists and of nothing else.

## Provenance and 2D vs 3D
Single-camera extraction emits 2D keypoints with the originating camera's id and optionally depth hints; fused multi-camera output emits 3D. Consumers MUST handle both, or declare in their capabilities that they only accept 3D.

### Calibration is referenced, not embedded

**Decided: a frame references cameras by name and carries no calibration payload.** This
resolves `CORE-5`.

The external capture system owns the extrinsics and applies the intrinsics itself (see
`calibration.rs`), so a frame has nothing to add and every reason not to repeat it: extrinsics
are per session, a frame is per 1/60 s, and a copy in every frame is a copy that can disagree
with the session's. The reference is the **`camera_id`** already in the frame — in
`Space::Image { camera_id, .. }` and in `SourceInfo::camera_id`, collected by
`Frame::camera_ids()`. There is no separate calibration-id field, because `Calibration::camera`
is keyed on exactly that string; adding a second identifier would be a second thing to keep in
step.

Resolution is out of band: the session's `Calibration` arrives as
`ClientMessage::PushCalibration` or from a Take header, and the daemon resolves names against it
(`mocap-daemon`'s `CameraTable`, `DMN-6`). A name the session does not hold resolves to `None`
and the consumer abstains; it is not an error in the frame, which is complete — just not
interpretable in metres without the push.

`tests/stream.rs::no_calibration_payload_rides_in_a_frame` asserts this against the real types
rather than restating the rule: it reads the field sets of `Calibration`, `CameraCalibration` and
`Pinhole` off serialized values, walks every object in a `Frame` — and in a `PushFrame` and an
`Event::Frame`, the two ways a frame goes over the wire — and asserts none of them has a
calibration's **shape**. Shape, not key names, because `camera_id` legitimately appears in a
frame (it *is* the reference) and `position`/`rotation` are `Transform`'s keys on both sides; a
field added to `Pinhole` later is covered without touching the test. A positive control asserts
the same walk does find those shapes in a `PushCalibration`, so a pass is an absence rather than
a blind spot.

## Noise model
Producers fill `confidence` from the model's calibrated output. Producers SHOULD provide covariance when fusion computes it. Consumers MUST NOT assume Gaussian noise; covariance is a hint. A frame-level `quality` summary (0..1) is included for quick gating.

## Wire and file formats
- **Socket**: length-prefixed binary messages over the daemon socket — a 4-byte little-endian length, then a CBOR body. The schema is defined once in `mocap-core` and derived from there.
- **Takes on disk**: container with a header (schema version, topology ids, session info), a chunked frame list, and an optional index for random access. Source video is referenced, not embedded.
- **Interop importers**: BVH (and later FBX/other) → Perception Stream with confidence = 1, so the mapper can be developed against clean data first.

### The encoding is CBOR

**Decided: CBOR (RFC 8949) via `ciborium` and serde** (`wire::encode`/`decode`), not a zero-copy
schema. This resolves `CORE-2`; the candidate list it replaces was capnp/FlatBuffers against
`postcard`/`bincode`.

The reason is the client list, not the benchmark. **A pure-Python client is a first-class
consumer**: the Blender addon decodes the protocol in `mocap_blender/protocol.py` with a
hand-written codec and no build step, no generated bindings and no native extension in Blender's
interpreter — and `CORE-1` regenerated its golden vectors from these types, so the two codecs are
cross-checked rather than merely believed. A zero-copy schema would discard that working decoder,
and the gain it would buy was never measured. CBOR is also self-describing, which is what makes
the minor-version rule below cheap: a reader skips a field it does not know without a schema
negotiation.

What it costs, measured so that reopening the decision is a measurement and not an opinion
(`tests/wire.rs::encoding_cost_of_the_reference_frame_is_recorded`). The reference frame is one
subject at the expensive realistic end — a full `canonical55` body with a position and a rotation
per joint, both `hand21` hands, the 52 ARKit weights with head pose and gaze, a 32-wide latent,
and a Live session's metadata:

| Reference frame (97 joints, 52 blendshapes, 32-wide latent) | |
| --- | --- |
| CBOR body | **10 399 bytes** (10 403 framed) |
| Encode | ~39 µs release, ~182 µs debug |
| Decode | ~59 µs release, ~220 µs debug |

At 60 fps that is about 0.6 MB/s on the socket and roughly 0.6 % of one core for encode and
decode together in a release build — which is why the zero-copy gain is not worth a hand-written
decoder. **The test asserts the byte count, not the timings**: a duration assertion tests the
machine it runs on, so the times are printed (`-- --nocapture`) and the size, a property of the
encoding and the fixture alone, is what fails if the schema moves.

## Versioning
`schema_version: major.minor`. Minor = additive fields (must be ignorable). Major = breaking. The daemon handshake (see addons/blender/SPEC.md) exchanges versions and refuses incompatible majors.

### Refusal kinds
`ServerMessage::Refused` carries a `RefusalKind` beside `reason`: the kind is what a client
branches on, `reason` is free text a human reads and the daemon may reword without that being a
protocol change. The kinds are the refusals the daemon can actually emit, not a taxonomy invented
ahead of them — `IncompatibleVersion` (the client's protocol major disagrees), `ExpectedHello`
(the first message was not `Hello`) and `Undecodable` (the message did not decode, so the daemon
never saw what was asked; `DMN-16`) — plus `Other`, which is the catch-all no daemon emits
deliberately. `Refused` carries no request id, and `Undecodable` is why that is the right shape
rather than an omission: the id is inside the bytes that failed to decode, so there is none to
report, and an invented 0 is a legal id a client would mis-correlate. `RefusalKind::NAMES` publishes the wire names; a client that mirrors them
(`protocol.REFUSAL_KINDS` in the Blender addon) is checked against that list by a test rather than
by eye.

Forward compatibility is the reason `Other` is also the `Default`: a `kind` missing entirely (a
daemon predating the field) and a kind a client has never heard of both decode as `Other` with the
reason intact. The first comes from `#[serde(default)]` on the field; the second needs a
hand-written `Deserialize`, because a derived one rejects an unknown variant and serde's
`#[serde(other)]` covers only internally tagged enums. So every cause is and stays a unit variant:
one carrying a payload could not be skipped by a client that does not know it, and would be a
major bump rather than an added variant.

Adding a cause is therefore a **minor** change by the rule above: an older client ignores it the
way it ignores an additive field, and keeps working. What it is *not* is a free lunch for the
client — a cause it reads as `Other` is one it cannot act on specifically, which is the price of
the version skew, not a defect.

## Protocol additions three consumers could not work without

Three additive items, each found by a consumer that could not do its job without it, and each a
**minor** bump under the rule above. The reason is stated per item rather than assumed, because
"additive" is not by itself the test: an additive *field* is ignorable, and an additive *variant*
is not, so the two carry different arguments.

**None of these is a working feature.** Each is a protocol surface with nothing on either end of
it yet — see "What still does not happen" below.

### `CORE-6`: geometry beside the camera name

`Style` gains `view: Option<CameraView>` — `{ position, target, focal_length_mm,
sensor_width_mm }` in this crate's conventions (right-handed, Y-up, metres), with
`#[serde(default)]`. `CameraView::horizontal_fov()` derives `2 * atan(sensor / 2f)` once, here,
because every consumer wants that angle and two derivations of it are two chances to disagree; a
non-positive focal length or sensor width is not a field of view and reads as `None`.

`Style::camera` names a camera and nothing could describe one. `DMN-6` resolves the name against
the session's `Calibration`, which works for a capture camera and **cannot work for a Blender
scene camera** — which is exactly what the addon sends, so camera-referenced staging is inert in
the product. `camera` stays, as the name to resolve and the name to show a user; `view` is the
geometry for a camera no calibration holds. A consumer with both prefers the geometry, which is
the more specific answer.

**One optional field rather than a registry command**, deliberately: a registry would be daemon
state with a lifetime rule, and the style pass would stop being a pure function of the message it
is handed — which is the property the daemon's causality gate rests on.

No up vector and no roll. `mocap-style`'s view rebuilds an upright basis from world up, so a
rolled camera is staged for as if it were upright; carrying the roll would promise something no
consumer honours, which is also what `DMN-6` records about the calibration path.

**Version impact: minor.** It is an additive field with `#[serde(default)]`, and ignorability is
tested in both directions rather than claimed: a peer whose `Style` has no `view` decodes a
message carrying one and keeps every other field (`a_style_carrying_camera_geometry_is_ignorable_by_a_peer_that_does_not_know_it`,
inside `Command::SetStyle` as well as bare), and a peer that
predates the field sends no `view`, which decodes as "no geometry" rather than as a fabricated
default.

### `CORE-7`: a bake can ask for reduced keys

`Command::Bake` gains `reduce: Option<ReduceOptions>` (`#[serde(default)]`), and `Event::BakeKeys
{ job, keys: Vec<(Curve, Vec<u64>)> }` carries the resulting key set — one entry per curve, frame
indices ascending in the take's own numbering, sent **once per job before that job's first
`Event::Pose`** so a client can allocate its curves before the first pose arrives. The poses
themselves stay dense: the key set says which of them a curve has to be keyed on, so a client
that ignores it still receives a correct take, merely a dense one.

`None` — and an older client, which cannot send the field at all — means the dense stream. That
is not the same as a tolerance of zero, and a test pins the difference.

**The structural cost, paid: `Curve` and `ReduceOptions` moved here** (`clip.rs`), because the
protocol has to name them and may not depend on the retargeter (`tools/check_deps.py`: this crate
names no workspace crate). `mocap_retarget::clip` re-exports both, so `Clip::curves`,
`Clip::layers`, `reduce` and `mocap-cli`'s call site read exactly as before. Only the vocabulary
moved; the algorithm — `reduce`, `settle`, `Reduced`, the layer partition — stayed, because
assigning a curve to a layer needs the rig's joint groups and sampling a curve needs a `Pose`,
neither of which belongs here.

The two properties the move could have broken are **re-asserted in `mocap-retarget` after it**:

- **`reduce` is a fixed point** — `Reduced::again` returns its own output unchanged — now
  asserted on the re-exported options *and* on `mocap_core::clip::ReduceOptions` by its full
  name, so a second definition would be a compile error rather than a silent divergence.
- **`clip::angle` accumulates in `f64`**, and the reduction still measures rotations with it
  rather than `Quat::angle_to`. Measured, not recalled: `angle_to` reads a true separation of
  1e-4 rad as **exactly 0** and quantises in ~9.8e-4 rad steps where the 1 mrad house tolerance
  lives, so a reduction measured through it would call a frame a millirad out "exact" and drop
  it. The test also drives the consequence through `reduce_curve`: at zero tolerance a middle
  frame a tenth of a millirad off its chord is kept.

**Version impact: minor, with the variant argument spelled out.** The field is additive and
ignorable both ways (`the_bake_reduction_is_ignorable_in_both_directions`: an older daemon reads
a reduced bake as the dense bake it knows how to run). `Event::BakeKeys` is an added *variant*,
which `#[serde(default)]` does not cover — an older peer's `Event` has no arm for it and that one
message does not decode. What keeps the addition minor is two things, both asserted: the socket
is **length-prefixed**, so an unknown message is skipped by its length and the stream stays in
sync (`an_unknown_event_is_skipped_without_desyncing_an_older_clients_stream` reads a stream of
three, skips exactly the one it does not know and does not misread the next); and the event is
only ever sent in answer to a `Bake` carrying `reduce`, which an older client cannot send.

### `CORE-8`: the session's rig, described

`Command::DescribeRig { skeleton_id }` is answered with `Reply::Rig(RigDescription)`:
`{ skeleton_id, joints: Vec<RigJoint { name, group: JointGroup }>, face_set: Option<String> }`.
Joints are in topology order, so index `i` is `pose.rotations[i]` and `Curve::Bone(i)`.
(`RigJoint` has since gained `rest` — `CORE-12` below — so this is the shape as of this item, not
the current one.)

A client gets `PoseFrame.skeleton_id` and no joint groups, so any client needing the layer
partition — which the addon's bake does — carries its own copy of the Canonical Rig's grouping
(`addons/blender/mocap_blender/clip.py`, kept honest by a test reading `canonical_rig.toml`).
This removes the copy, and with it the risk that the addon's partition and the daemon's disagree
after a rig change.

**The message carries the description; whoever answers it supplies the data.** This crate depends
on no workspace crate and so cannot name `mocap_rig::rig::Group`, which is why `JointGroup` is
declared here with the same snake-case wire spelling the rig description files use, and why the
daemon converts. **What the daemon would have to do**: hold the session's `Rig` (it already
does — `Session` builds one for the mapper), look up `skeleton_id` against it, and emit
`rig.joints` in order with each `joint.group` mapped onto `JointGroup`; a `skeleton_id` the
session does not hold is a `Response` carrying `Err`, as any other unknown argument is.

**The length is not a constant and the reply must not assume one.** `RIG-5` added a toe-less
`Profile`, which drops `toe_l`/`toe_r`, so the Canonical Rig describes as **55 joints or 53**
depending on the profile, and a client that hard-codes either is wrong for the other. `joints` is
the answer; nothing in the type names a count, and
`a_rig_description_does_not_assume_a_bone_count` round-trips both lengths. A rig with no face is
`face_set: None`, which is a description rather than an error.

`JointGroup::Other` is the catch-all and the `Default`, for the same reason `RefusalKind::Other`
is, with the same hand-written `Deserialize`: a group added to the rig later must be skippable by
a client that has never heard of it, so one reads as `Other` with the joint's name intact rather
than failing the whole description. A client that reads a joint as `Other` cannot place it in a
layer and should say so rather than guess.

**Version impact: minor.** `Reply::Rig` and `Command::DescribeRig` are added variants, and the
same argument as `CORE-7`'s applies with one addition: an added *command* is the one direction a
client must not send blind, because an older daemon's `Command` cannot decode it at all. So
`protocol::capability` publishes the handshake names a client gates on — `bake_reduce` and
`describe_rig` — which the daemon advertises in `Welcome::capabilities` (the mechanism is
already there, and the Blender client already reads it as `Welcome.has_capability`).
`describe_rig_is_gated_on_a_capability_because_an_older_daemon_cannot_read_it` asserts both the
failing decode and the published names, so the gate is recorded as the reason rather than
implied. **The daemon now advertises `describe_rig` and not `bake_reduce`** (`DMN-13`); until it
advertises the second, a correctly written client does not send a reduction it would not honour,
which is the forward-compatible behaviour.

## `CORE-10`: a session names its own output character

`SessionOptions` gains `target: Option<TargetCharacter>` (`#[serde(default)]`), and `SessionInfo`
gains `target: Option<String>` — the character a session drives, by name, which is how a client
finds out whether the description it sent was understood at all.

`TargetCharacter` is the **diff against the Canonical Rig** `mocap-cli`'s `target::TargetDesc`
already defined and `mocap bake --target` reads — `schema: u32`, `name`, `drop`, `insert
{name, above}`, `proportions {scale, group}`, `names`, `mapping` — moved here so a client over
the socket and the CLI on the command line send **one shape** rather than two definitions of one
shape. It is a *description* and not an armature, which was originally because nothing could
import one. `IO-6` has changed that half: `Rig::from_armature` builds a rig from a BVH hierarchy
and `mocap bake --target` accepts it. What has **not** changed is this field — carrying an
armature over the socket, by path or inline, is a protocol addition nobody has made — so a
session is still handed a diff against the Canonical Rig, and that bound is stated rather than
hidden.

Why it was needed: `DMN-8` made a daemon able to drive a character, but through
`DaemonConfig::retarget_onto` — an in-process Rust hook, **per daemon**, so every session a
target-configured daemon created drove the same character. `CORE-8`'s `DescribeRig` is the
opposite direction and was not this.

- **`proportions.group` is keyed by `JointGroup`**, the group vocabulary this crate already
  publishes for `RigDescription`, in the snake-case spelling the rig description files use — one
  vocabulary for both messages rather than a second one for this. `JointGroup::Other` is what an
  unknown group decodes to and is *not* a proportion group; the builder refuses it by name rather
  than scaling nothing, which is where a misspelled group surfaces.
- **The field set is versioned by `schema`, not by the minor rule**: the type is
  `deny_unknown_fields`, so an unknown key is a mistake rather than something to skip, and a
  schema this build does not read is refused whole instead of half-applied. Growing the
  description is a schema bump.
- **The builder is not here.** Description → `TargetRig` needs `Rig`, and this crate may name no
  workspace crate, so it lives in `mocap_retarget::target::build` (moved there from `mocap-cli`,
  which keeps the file-reading half and re-exports the rest).

**Version impact: minor.** Both fields are additive and `#[serde(default)]`, and ignorability is
tested in both directions rather than claimed: a daemon whose `SessionOptions` has no `target`
decodes a message carrying one and keeps every other option
(`a_session_carrying_a_target_character_is_ignorable_by_a_peer_that_does_not_know_it`, inside
`Command::CreateSession` as well as bare), and a client that predates the field sends none, which
decodes as "no character" rather than a fabricated one. The price of that is real and is why
`SessionInfo::target` is part of the same change: such a daemon creates the session **without**
the character, and a client that cares reads the listing back instead of assuming.

## `CORE-11`: `DescribeRig` names a session, not only a skeleton

`Command::DescribeRig` gains `session: Option<SessionId>` (`#[serde(default)]`): which session's
skeleton to describe, with `None` meaning the daemon's own rig — what the command always meant.

Why it was needed: `CORE-8` named a *skeleton* and `DMN-13` answered it from the daemon's rig, so
a client that supplied its own character through `SessionOptions::target` (`CORE-10`) asked about
a `skeleton_id` the daemon does not hold and was **refused**. That is the client that most needs
the answer — it is the one that configured a character the daemon had never seen, and it has no
other way to learn the joint order its poses arrive in. The Blender addon mirrors the Canonical
Rig's grouping in `clip.py` for want of this reply, and a mirror cannot be made to cover a
character the client described at runtime at all.

**A field on the existing command, not a new command and not a reply on session creation.** The
two alternatives were considered and this one is cheaper in the only currency that matters here,
compatibility:

- A field is **ignorable**, so it needs no capability of its own: `describe_rig` already gates the
  command, and an added *command* would have needed a second name advertised and a second thing
  for a client to check. An added *variant* is the one thing the minor rule does not cover.
- Putting the description in `Reply::SessionCreated` would answer only at creation, and only for
  the client that created the session. A pull answers a client that attached later, a client that
  asks twice, and a session created by someone else — the same reasons `ListSessions` exists.

**Being ignored is not the same as being answered**, which is why `skeleton_id` still travels and
the reply still echoes it. A client that asks an *older* daemon about its session's character
names a skeleton that daemon does not hold, so it is refused rather than handed the canonical rig
under its character's name — the failure mode a silently-dropped field would otherwise have. The
daemon side resolves the session first and then matches the id against that rig, so *whose*
skeleton and *which spelling of it* stay separate questions (`DMN-13`).

**Version impact: minor.** An additive, `#[serde(default)]` field on a command that already
exists, and ignorability is tested in both directions rather than claimed:
`a_describe_rig_naming_a_session_is_ignorable_by_a_peer_that_does_not_know_it` decodes the
message into a daemon's earlier `DescribeRig` (the session skipped, the skeleton still read), and
`describe_rig_from_a_peer_predating_the_session_decodes_with_none` decodes an earlier client's
message as "the daemon's rig" rather than session zero. No new capability: `capability::ADDITIVE`
is unchanged at `bake_reduce` and `describe_rig`.

**The length is still not a constant**, and the toe-less case is the one carried through: a
character that drops `toe_l`/`toe_r` describes as **53** joints from the same rig that is
otherwise 55 (`RIG-5`), asserted over a real socket in `mocap-daemon` as the character a client
supplied rather than as a profile the daemon happened to hold.

## `CORE-12`: the described rig carries its rest geometry

`RigJoint` gains `rest: Option<RestBone>` (`#[serde(default)]`), where `RestBone` is
`{ head: Vec3, tail: Vec3, parent: Option<usize> }` — rig space, right-handed, Y-up, metres, this
crate's conventions — and `RestBone::length()` derives the scalar once, here.
`RigDescription::has_rest_geometry()` is the one question a client asks before fitting: a
non-empty joint list, every joint of which carries geometry.

Why it was needed: `ADD-2`'s proportion fit had nothing to fit *to*. The addon can measure the
character (`armature.data.bones` carries head, tail and length) and `Reply::Rig` answered with
names and groups, so the one side of the comparison the client cannot measure for itself was
missing. Shipping a copy of `rest_pose.toml` in the extension was rejected in writing: a
session's character may be 53 joints or its own (`CORE-10`, `RIG-5`), so a shipped 55-joint rest
is wrong for exactly the characters a fit exists for, and it would re-create the mirror `ADD-8`
deleted. **The geometry has to travel**, because only the describing side knows which rig it is
describing.

**What "a position" is, decided rather than left to the reader.** A fit compares *lengths* and
*spans*, so three things travel per joint and the field set is the answer to "what does a
proportion fit actually need", not "what does a rig have":

- **`head` and `tail`, not head and length.** They are the same information plus the bone's
  direction, and they are exactly what the fitting side already has — Blender's `bones[i].head`,
  `.tail`, `.length` in the armature's own space — so the client compares like with like and
  reconstructs nothing. Head alone would *not* do: a bone's tail is not its child's head wherever
  the chain has a gap, so a length read off neighbouring heads is wrong precisely where the rig
  is interesting (`a_rest_bone_derives_its_length_and_a_gap_in_the_chain_is_not_a_length` pins
  the pelvis-to-thigh case, where the two heads are 12 cm apart and the thigh is 45 cm long). The
  length is derived here for the same reason `CameraView::horizontal_fov` is: every consumer
  wants the same scalar and two derivations are two chances to disagree.
- **`parent`, as an index into the same `joints` list.** A fit is per chain and per group, and a
  client cannot recover the chains from names: `CORE-10` lets a character rename every bone and
  `RIG-5`'s profiles renumber what is left. `None` is the root, not "unknown". The index being
  *this list's* is the whole point — a client reading one never has to know a canonical numbering
  — and it is what makes the toe-less case ordinary rather than special: the rig reparents an
  absent bone's children to the nearest kept ancestor before the description is built, so 53
  joints are 53 valid parents and nothing points past the end.
- **No rest rotation, and no absolute scale beside the geometry.** A quaternion per joint is the
  input to a *retarget*, not to a fit; the bone direction `tail - head` already carries what a
  fit reads, and a field nobody consumes is the field this item refuses to add. If a consumer
  ever needs the full rest frame, that is another additive field with its own reason. Likewise no
  separate height or scale number: it is `head[1]` of whichever joint the consumer calls the hip,
  and publishing a second definition of "how tall" is how two sides come to disagree.

**Parent-relative offsets were rejected.** A span is a difference of two absolute positions, so a
client handed offsets would have to run FK over the rest rotations to recover one — which means
shipping the rotations too, to answer a question absolute heads answer directly.

**Rig space, not world and not the character's own units.** The rig's rest pose is its object
space with the root where the rest pose puts it, in metres, which is what `mocap-rig` holds and
what the conventions above require of every other position in this crate. A client whose scene is
Z-up converts at the edge, the way the addon already converts poses.

**Per joint rather than one geometry array beside `joints`.** The description's invariant stays
structural — a joint carries its own geometry or does not — where a parallel `Vec` would add a
length that can disagree with `joints` and a new failure mode to go with it. The all-or-nothing
promise lives in `has_rest_geometry()` instead of in a shape nobody can violate, and is what the
describing side actually does: it reads a rig, so it has every joint's geometry or it predates the
field and has none.

**The join is the daemon's, because this crate names no workspace crate.** `tools/check_deps.py`
keeps `mocap-core` NEUTRAL, so it declares `RestBone`'s shape and cannot reach
`mocap_rig::rig::Joint` — exactly the split `CORE-8` made for `JointGroup`. `describe_rig` in
`mocap-daemon` fills it: `head` is the rig's `rest_head`, `tail` is
`rest_head + rest_rotation * (0, length, 0)` (the one place that derivation is written for the
protocol, matching `WorldPose::tail`), and `parent` is the rig's own index.

**Version impact: minor, and no new capability.** An additive `#[serde(default)]` field on a reply
that already exists, tested in both directions rather than claimed:
`rest_geometry_is_ignorable_by_a_peer_that_does_not_know_it` decodes a geometry-carrying
description into a client's earlier `{name, group}` joints — bare and inside `Reply::Rig` — and
`a_rig_description_from_a_peer_predating_the_rest_geometry_decodes_with_none` decodes an older
daemon's answer as "no geometry" rather than as a rig at the origin, with `has_rest_geometry()`
false so a client declines to fit instead of fitting to zeros. `capability::ADDITIVE` is
unchanged at `bake_reduce` and `describe_rig`: a field needs no gate, and `describe_rig` already
gates the command.

**The length is still not a constant**, and the geometry is asserted on both profiles over a real
socket in `mocap-daemon`, not simulated: `describe_rig_is_advertised_and_answered_over_the_socket`
checks all **55** joints' heads, parents and lengths against the rig the daemon holds, and
`a_client_that_supplied_a_character_reads_back_its_joints_and_groups` checks the **53**-joint
toe-less character a client supplied — every parent index inside the 53, the root naming none.

**A fit is now computable, and is computed.**
`a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else` describes the daemon's rig
and a character whose leg group is `1.25` with both leg bones renamed, and recovers `1.25` from
the summed leg-chain lengths of the two descriptions — reading no name it knew in advance and
holding no copy of the rig. It also walks thigh → shin by `parent` and checks the knee is one
point (head meets tail within 1e-5 m), which is why a chain length is a sum. That is the
measurement `ADD-2` could not take; what remains for `ADD-2` is doing it against a real armature
in Blender, and it is filed there.

## `CORE-13`: a session can be handed a whole armature

`SessionOptions::target` is now an `Option<TargetSpec>`: either the `TargetCharacter` diff it
always carried, or a `TargetArmature` — the character's own bone list, hierarchy and rest pose,
**inline in the message**. `ArmatureBone` is `{ name, parent, rest_head, rest_rotation, length,
like }`, this crate's conventions (right-handed, Y-up, metres, `[x, y, z, w]`), versioned by
`ARMATURE_SCHEMA` the way the description is versioned by `TARGET_SCHEMA`.

Why it was needed: `IO-6` made an armature importable — `mocap_rig::Rig::from_armature` builds a
rig from a BVH hierarchy and `mocap bake --target` drives one, 55 of 55 bones on a
Mixamo-renamed hierarchy — and nothing carried one over the socket, so a character whose
differences the diff cannot express could be **baked but not streamed**. The limit was this
field's, not the importer's.

### Inline, not a path — and this one is decided without the owner's ruling

The row's own open question was whether an armature travels as a path or inline. **It travels
inline.** The reason is the one the row states: a path assumes the daemon shares a filesystem
with the client, and **no other part of this protocol assumes that**. Frames are pushed, a
`Calibration` arrives as `ClientMessage::PushCalibration` rather than as a file name (`CORE-5`),
a style carries its camera's *geometry* rather than a scene reference (`CORE-6`) — the wire is
self-contained everywhere else, and a daemon on another machine is a configuration the daemon
already supports (`DaemonConfig::tcp`). A path would also be a refusal with no report: "the
daemon cannot see that file" is not a conformance verdict and is unactionable by a client that
can see the file perfectly well.

**This is recorded as a decision taken without the owner's ruling**, because the row filed the
question and nobody answered it. What would reopen it is a measurement, and the measurement is
taken below rather than left to opinion.

**The cost, measured.** The imported 55-bone Mixamo hierarchy is **6 709 bytes** of CBOR, **6 800
bytes** as the whole `CreateSession` request that carries it
(`mocap-daemon`'s `tests/protocol.rs::encoding_cost_of_an_inline_armature_is_recorded`; the
measurement lives there because that is where the genuinely imported armature exists). Against
the 10 399-byte reference frame recorded above that is **0.65 of one frame** — and it is sent
**once per session**, where a frame is sent 60 times a second.

**`CORE-4` is the nearest precedent for inlining a payload, and an armature falls outside its
reasoning rather than inside it.** That decision caps latents at
`stream::MAX_LATENT_VALUES_PER_SUBJECT` = 256 values *because a latent rides in every frame*: a
wide code is a sustained bandwidth cost, 1.3 KB × 60 × the number of subjects, and the cap is
per subject because the frame rate and the subject count are what multiply it. None of those
multipliers exists here. An armature is **session setup**, the same class as the `Calibration`
`PushCalibration` carries — which has no cap either, for the same reason — and at 6.7 KB once
per session it is below the cost of two frames of the stream it configures. So **no cap is
declared**, and declaring one was rejected rather than forgotten: the bound on an armature is
the character, a humanoid is tens of bones, and a per-bone ceiling would be a number this crate
cannot justify. What would change that answer is an armature in a *per-frame* message, which is
not what this field is.

### One field with two forms, not two fields

A session drives exactly one character, and that is held **structurally** rather than by a rule.
Two optional fields (`target` beside `armature`) would have made "both at once" expressible and
then needed a precedence rule to resolve it — a rule that can silently disagree with what the
client meant, about *which character the session drives*. `TargetSpec` makes the case
unreachable instead, which is the same preference `CORE-12` applied to `RigJoint::rest`
(per-joint geometry rather than a parallel array that can disagree with `joints`).

A second, sibling field would also not have been free of a cost that has nothing to do with the
protocol: `SessionOptions` is constructed by exhaustive struct literal in four places in
`mocap-cli`, so adding a field is a change to that crate while retyping `target` is not
(`target: None` compiles against any `Option<T>`). That is a Rust fact rather than a wire fact
and it is **not** why the design is this way — it agreed with the argument above rather than
making it — but it is recorded so that nobody re-derives the shape and wonders.

It **serialises untagged**, so neither form's bytes move: a `TargetSpec::Character` encodes
exactly as a bare `TargetCharacter` always did — which is what keeps `ADD-2`'s proportion fit, a
real client sending this map today, working byte for byte — and a `TargetSpec::Armature` encodes
as the armature alone. Both identities are asserted
(`a_described_character_and_an_inline_armature_are_one_field_and_do_not_overlap`), along with the
property that neither form decodes as the other.

Untagged *serialisation* is the whole of what is derived. **The `Deserialize` is hand-written**,
because the derive would have cost the error text: untagged decoding tries each variant and,
having failed both, reports neither's reason. Measured, by deriving it and reading the refusal:
a description with `names` typed as `nmes` is refused as

```
data did not match any variant of untagged enum TargetSpec
```

which is the one thing `TargetCharacter`'s `deny_unknown_fields` exists to avoid — the key is a
mistake, and a refusal that cannot say *which* key gives a client nothing to act on. That is the
same argument `RefusalKind` hand-writes its `Deserialize` for, in the same file, and it takes the
same remedy.

**The hand-written decoder chooses the form by its keys and returns that form's own error
verbatim.** `bones` and `source` are required fields of an armature and unknown keys to a
description, and both types are `deny_unknown_fields`, so **the discrimination is exact for any
legal input**: no legal description can carry either key, and no legal armature can be missing
both. `source` is consulted as well as `bones` so that an armature which forgot its bones is
refused as an armature rather than as a description with two unknown keys. Anything else — a map
with neither key, or a value that is not a map — is read as the description, the form that
predates the other.

That makes the two key sets disjoint **by requirement rather than by accident**, which is a
constraint on growing either type and is asserted rather than remembered: the same test reads
both field sets off serialized values and holds their intersection to `schema` and `name`, so a
description that ever gained a `source` key fails here instead of being discovered by a client
whose character decoded as the wrong form.

The refusals that buys, measured rather than predicted
(`a_malformed_target_is_refused_with_its_own_forms_reason`, printed under `--nocapture`):

| What is wrong | The refusal |
| --- | --- |
| `names` typed as `nmes` | ``unknown field `nmes`, expected one of `schema`, `name`, `drop`, `insert`, `proportions`, `names`, `mapping` `` |
| an armature with no `bones` | ``missing field `bones` `` |
| a bone carrying `rest_tail` | ``unknown field `rest_tail`, expected one of `name`, `parent`, `rest_head`, `rest_rotation`, `length`, `like` `` |
| a `length` that is a string | `invalid type: string "long", expected f64` |
| a target that is not a map | `invalid type: sequence, expected map` |

**What it costs is one buffered value, and one word of fidelity.** The input is read into a
`ciborium::value::Value` before the form is chosen, because the keys have to be seen first and
serde's own buffering type is private. That is a measured cost on a message already sized here —
6 800 bytes, once per session — and the per-frame path never reaches this type. The fidelity cost
is in the table above: a wrong-typed number reads as `expected f64` rather than `expected f32`,
because the buffer holds CBOR's number model rather than the field's width. The offending value
and the key are both named, which is what a client acts on. Like untagged, it needs a
self-describing format, which CBOR is.

The alternatives that would have moved the described form's bytes stay rejected: an externally
tagged enum breaks a working client, and an internally tagged one needs a `kind` key the existing
form never carried.

### The frame travels, not the tail — and that is the one difference from `RestBone`

`CORE-12`'s `RestBone` carries `head`, `tail` and `parent`, and explicitly refused a rest
rotation as "the input to a *retarget*, not to a fit". An armature is the other direction and
the other question: a fit reads lengths and spans, while **building a rig** needs the bone's
*frame*. `tail - head` fixes the bone's direction and says nothing about its roll, so a receiver
handed head and tail would have to invent one — which is exactly what `mocap_rig::ArmatureBone`
refuses to make it do ("an importer states the frame rather than a direction and this type never
has to guess a roll"). So an armature bone carries `rest_rotation` with `length` beside it:
`an_armature_bone_carries_a_frame_a_tail_cannot_express` rolls a bone about its own Y and
asserts the head, the tail *and* the length are all unchanged, so the two bones differ in
exactly the quantity a tail cannot report.

`parent` is an index into this armature's own `bones`, root first, every parent before its
children — the same reading `RestBone::parent` has, and `None` is the root rather than
"unknown". `like` names the canonical bone whose **per-bone parameters** a bone takes (group,
limits, rotation order, optionality) and is a *hint*, not an identity claim and not a mapping:
an armature file carries no limits at all, and a character whose limits are either wide open or
closed shut is one no cleanup stage can clamp. Both of those are `#[serde(default)]`, so a
sender that omits the keys and one that sends explicit nulls mean the same thing.

### The join is the daemon's, because this crate names no workspace crate

`tools/check_deps.py` keeps `mocap-core` NEUTRAL, so it declares the armature's shape and cannot
reach `mocap_rig::rig::Armature` — exactly the split `CORE-8` made for `JointGroup` and `CORE-12`
for `RestBone`. `mocap-daemon`'s `stages::armature_target` joins the two field for field, then
`Rig::from_armature`, then `TargetRig::automapped`: the same code `mocap bake --target` runs
after the parse, which is why a character that bakes also streams. Nothing is derived on the way
through, and nothing is judged there either — the structural refusals are `from_armature`'s and
the verdict on whether the character can be *driven* is the conformance report's.

### Version impact: minor, and it is the first addition that needs a capability for a *field*

The field is additive and `#[serde(default)]`, and the **described** form is ignorable exactly as
`CORE-10` left it: a daemon whose options have no `target` skips it and keeps the rest. The
**armature** form is not ignorable, and that is stated rather than glossed: an older daemon's
`target` is an `Option<TargetCharacter>` with `deny_unknown_fields`, so `source` and `bones` do
not decode and the whole `CreateSession` is refused as `Undecodable` rather than quietly
creating a canonical session.

That is the same obligation an added *command* carries, so it takes the same remedy:
`capability::SESSION_ARMATURE` = `session_armature`, which `capability::ADDITIVE` now publishes
and which the daemon advertises (`DMN-19`). A client looks for it in the handshake before sending
an armature; one that does not see it sends a description, or nothing.
`an_inline_armature_is_gated_on_a_capability_because_an_older_daemon_cannot_read_it` asserts both
halves — the described form still decodes into an older daemon's options, the armature does not —
and `a_client_can_create_a_session_that_names_an_inline_armature` asserts the daemon advertises
the name over a real socket before it uses the form.

**Being refused loudly is better here than being ignored quietly, and that is the one place this
differs from `CORE-10`.** An ignored description leaves a canonical session a client can detect
from `SessionInfo::target`; an armature is sent by a client that has a character and no other way
to name it, and reading back "no character" after a session has already started is a worse answer
than not getting the session. `ADDITIVE`'s doc now says so: it lists additive commands **and**
the one additive payload that cannot be skipped.

**`SessionInfo::target` is `TargetSpec::name()`**, whichever form arrived. A client that asked for
a character wants to know it got *that* one, not which form it travelled in.

## `DMN-21`: a session asks for physics alignment and reads its figures

`SessionOptions::align: Option<AlignRequest>` asks for physics alignment on a simulator
(`AlignSimulator::Kinematic` or `Rapier`); `SessionInfo::align: Option<AlignSimulator>` reports
what the session aligns on; `Event::Assist { session, assist: TrackAssist }` on
`StreamKind::Assist` carries one track's per-frame figures — the residual wrench as fractions of
body weight, root and joint error, contacts, and the restart and divergence flags. The daemon
half is `mocap-daemon`'s SPEC, *Asking for alignment*.

### Version impact: minor, with a capability for the stream

Both fields are additive, `#[serde(default)]`, and **not written when `None`**, so a client that
does not use them sends exactly the bytes it sent before
(`an_alignment_request_is_ignorable_by_a_peer_that_does_not_know_it` compares them). An older
daemon skips the request and creates the session unaligned; that is visible rather than silent,
because its listing has no `align` and decodes as none. The new `StreamKind` variant is not
ignorable — an older daemon cannot decode a `Subscribe` that names it — so
`capability::SESSION_ALIGN` = `session_align` gates it, and `capability::ALIGN_RAPIER` =
`align_rapier` says the daemon can align on the solver at all
(`the_assist_stream_is_gated_on_its_capability`). One assist is **169 bytes** of CBOR.

## `ADD-2`: the Physical Body, as a stream

`Event::Body { session, body: TrackBody }` on `StreamKind::Body` carries the body a session's
physics alignment simulates, one track per event, after each frame: `links: Vec<BodyShape>`,
`pads: Vec<BodyPad>` and `contacts: Vec<BodyContact>`. It exists so a client can *draw* the
body — the Blender addon's Physical Body overlay had nothing to draw, because nothing on the
wire was a body.

**The shapes are already posed.** A `BodyShape` is `Capsule { a, b, radius }`,
`Box { centre, rotation, half }` or `Sphere { centre, radius }`, in world space, right-handed,
Y-up, metres. The alternative was to send a `BodyState` and let the client pose the links, and
it was not taken: a client would then need `mocap-physics`' body — which link is a capsule
along its bone and which a box on its centre of mass, the dimensions, the pads — and a second
copy of that in another language is the drift `ADD-8` removed for the rig. A pad carries its
link, centre and radius; a contact its link, position, normal, force and depth, as the
simulator reported them.

**What the type does not say.** It is the body *the simulation holds*, not the pose the session
publishes: the pose goes on through post-processing and retarget-out onto the session's
character, and the body stays the canonical body where the simulator left it. And nothing in
the type says a body exists — per `DEC-41` it does only while alignment refines a reference,
and what a daemon does about a session with none is `mocap-daemon`'s (*The Physical Body, as a
stream*).

### Version impact: minor, with a capability

A new `StreamKind` variant and a new `Event` variant, neither ignorable: an older daemon cannot
decode a `Subscribe` naming `Body`, and an older client cannot decode the event. So
`capability::BODY_STREAM` = `body_stream` gates the stream, and the event goes only to that
stream's subscribers, so a client that never asks never receives it
(`the_body_stream_is_gated_on_its_capability_and_moves_no_existing_bytes`, which also holds
every earlier stream name and event to the bytes it had). `pads` and `contacts` are
`#[serde(default)]` (`a_body_with_no_pads_and_no_contacts_decodes_from_its_links_alone`). A
shape variant is **not** ignorable — `a_body_shape_is_named_and_an_unknown_one_is_refused` —
so a fourth shape would need a capability of its own.

**Cost, measured and not bounded.** The canonical body at rest with no contacts is 52 links (46
capsules, 5 boxes, 1 sphere) and 2 pads: **3,218 bytes** of CBOR, **3,246** as the
`ServerMessage` that carries it (`mocap-daemon`'s
`encoding_cost_of_a_body_frame_is_recorded`) — about 31% of the 10,399-byte reference frame,
per track per frame, and more with contacts. That is a debug stream's cost, paid only by a
connection that subscribes; nothing here caps it.

## What still does not happen

Each of these is a type and a test; the work that makes it *do* something is in another crate,
and for two of them the daemon half has now landed while the client half has not:

- **`CORE-6`**: the daemon now prefers the message's geometry over the calibration (`DMN-14`), so
  a client that sends geometry is staged for. The Blender addon still does not send any — its
  style panel sends a scene camera's *name* only, converting nothing (`ADD-2`) — so in the
  product a scene camera still stages nothing.
- **`CORE-7`** is consumed end to end as of `ADD-3`: the daemon's bake job resolves the delivered
  frames into a `Clip`, computes the key set with `mocap-retarget`'s `reduce`, sends it once
  before the first pose, and advertises `bake_reduce`; the addon asks for a reduction when the
  handshake offers it and keys only that set. On a real `mocap serve` baking a real take, 70
  frames key **1338 of 3920** — 34.1% — so `docs/modes.md`'s "keys reduced to editable density"
  is met by this path. The confidence channel stays dense by decision, because `Clip::curves`
  has no confidence curve and inventing a key set for one would be the second reduction this
  item refuses.
- **`CORE-8`/`CORE-11`**: the daemon answers `DescribeRig` from its rig and advertises the
  capability (`DMN-13`), and a client that supplied a character can now name its session and read
  that character's joints and groups back. **A client has now read one**: `ADD-8` deleted
  `clip.py`'s mirror of the Canonical Rig's grouping in favour of `Reply::Rig`, proved against
  the real `mocap serve` rather than a mock, and `ADD-9` made the addon's bone matching follow a
  described rig's joints instead of its own name list. The description now also carries the rest
  **geometry** (`CORE-12`), so a proportion fit is computable from the reply alone and is
  computed over a socket here — and `ADD-2`'s half has since landed too: the addon fits a real
  Mixamo armature to a described rig, sends the result as `SessionOptions::target`, and
  `test_a_fit_the_addon_computed_is_applied_by_the_real_daemon` recovers **1.25x legs** from the
  daemon's *second* description, on a character that renamed every bone. The addon's *UI* still
  maps bones against the canonical list rather than the session's rig (`ADD-10`), which is why a
  session whose character renamed its joints reports those groups **not fitted** rather than
  fitted against the wrong bones.
- **`CORE-10`/`CORE-13`**: a session can be given a character and its poses are that
  character's (`DMN-12`), and as of `CORE-13` an **imported** character too: the 55-bone
  Mixamo-renamed hierarchy `mocap bake --target` bakes is handed to a session inline and driven,
  over a real socket, with its own 55 joints read back from `DescribeRig` (`DMN-19`). Since
  `ADD-12` the Blender addon sends the armature it stands on, gated on `session_armature` (the
  integration plan's `ADD-12` row has its measurements); no engine has consumed the result.
- **`DMN-21`**: a session can ask for alignment and a client receives the figures, asserted over
  a real socket by the in-repo Rust client. No DCC client asks: the addon mirrors the names and
  the stream kind and nothing more.

No camera-staged or reduced output has been looked at by anyone, and no rig-described output has
been consumed by a client.

## Validation
A `validate(frame)` function in `mocap-core` checks ranges (confidence in [0,1], unit quaternions, monotonic timestamps, known ids). It runs in debug builds and on file load.

## Modes
Frames record the mode and model tier that produced them in `metadata` (`mode: transfer|live`, `tier`) and the measured per-frame `latency` (Live). Transfer output may contain bidirectionally smoothed values; Live output is causal. Consumers MUST NOT assume the difference, only that the contract is the same. See [modes](../../docs/modes.md).

## Contact hysteresis

When a foot is planted is **one hysteresis band, owned here**, not a threshold per mode:
`pose::CONTACT_ENTER_HEIGHT` = 0.03 m (a foot not in contact enters at or below it) and
`pose::CONTACT_RELEASE_HEIGHT` = 0.06 m (a foot in contact releases only strictly above it).
`pose::contact_state_for(height, was_in_contact)` applies the band to one height; inside the
band — 4 cm, say — the previous state is returned unchanged from either direction. The helper is
the height term only; a caller that also gates on speed applies that term itself.

This is the resolution of D5 ([DEC-5](../../docs/adr/dec-05-contact-hysteresis-band.md)): Transfer entered contact at 6 cm while the Live detector
used 3 cm, so the same clip was planted for different intervals in the two modes and the Live-gap
metric carried a term that had nothing to do with the model tier. Two thresholds were never two
policies; they were the two edges of one band read as if they were independent.

The defect is **decided, not yet fixed**. This crate now has the single definition and tests it
(entering at exactly 3 cm and not above it, releasing only above 6 cm, state held inside the band
from both directions, and the band asserted non-inverted). Nothing reads it yet: the consumers
are separate items — `RIG-3` (`CanonicalOptions` stops owning `contact_height` and
`release_height`) and the daemon's contact detector. Until both are wired, the two modes still
disagree in exactly the way D5 describes, and no Live-gap number is quotable.

## Keypoint flip maps

`topology::*` name lists and `flip::*` are one surface: a horizontal flip is two operations, and
only one of them is here. Reflecting the **coordinates** (`x -> width - 1 - x`) depends on the
image and belongs to whoever flips it; relabelling the **points** (a left wrist in a mirrored
image is a right wrist) depends only on the point ordering, which is exactly what a topology is.
So there is **one map per topology, not one per dataset**: if two datasets really are `coco17`
their points are in the same order by definition, and a dataset that needed a different map is a
dataset whose point order is not the topology it claims.

That is also the limit of the guarantee. **A flip map is only correct for a dataset if that
dataset's keypoint order really is the topology it claims** — which is what
[mocap-data](../mocap-data/SPEC.md)'s `DATA-2` layout guards check on arrival. A flip map and a
layout guard are the two halves of one claim; neither validates a reader alone.

The maps live in this crate rather than in `mocap-vision`, where `VIS-5` first wrote them,
because `mocap-data` is where `DATA-3`'s keypoint-aware preprocessing consumes them, `mocap-data`
is neutral, and `tools/check_deps.py` forbids a neutral crate from depending on an extraction
crate. **`DATA-3` is the consumer and is not implemented here**: what it will need is
`flip::flip_map(id)`, `FlipMap::permute` for the index half of the flip, and its own coordinate
reflection plus — for a single-hand or single-side sample — its own handedness/attribute flip,
which is outside an index map by construction. `mocap_vision::flip` re-exports this module and
keeps only `flip_map_for(OutputSet)`, which is the extraction side's own declaration.

### Derived, not typed
Every map that can be derived is derived from the topology's own name list, by mirroring the side
token in each name and looking the result up (`flip::mirror_name`); a name with no side token
maps to itself. A hand-typed 133-entry permutation is exactly the table that is silently wrong in
one place forever, so none is typed. Four side conventions are declared
(`flip::SideConvention`), because the name lists are other people's published orders and are not
ours to rename: `left_`/`right_` prefix (COCO, MPII, COCO-WholeBody), `_l`/`_r` suffix (the
Canonical Rig), `Left`/`Right` camel suffix (ARKit), and a bare `left`/`right` prefix (CelebA).
More than one may match a name; a test asserts that no name in any topology makes two of them
*disagree*, since that is the case where the module would be guessing.

| Topology | Points | How the map is derived | Side-free points |
| --- | --- | --- | --- |
| `canonical55` | 55 | `_l`/`_r` suffix | 7 (pelvis, spine, chest, upper_chest, neck, head, jaw) |
| `coco17` | 17 | `left_`/`right_` prefix | 1 (nose) |
| `coco_wholebody133` | 133 | By name, then the `face68` map spliced in at the index of `face_0` | the 10 `face68` midline points |
| `hand21` | 21 | Nothing carries a side: the identity, and that is the answer | all 21 |
| `arkit52` | 52 | `Left`/`Right` camel suffix (weights, not points: nothing is reflected) | 12 |
| `face68` | 68 | **Exception**: declared block table `FACE68_BLOCKS` | 10 |
| `wflw98` | 98 | **Exception**: declared block table `WFLW98_BLOCKS` | 10 |
| `mpii16` | 16 | `left_`/`right_` prefix | 4 (pelvis, thorax, upper_neck, head_top) |
| `celeba5` | 5 | bare `left`/`right` prefix | 1 (nose) |

`wflw98`, `mpii16` and `celeba5` are **not registered topologies** here: they are emitted by
readers (`mocap_data::wflw`, `::mpii`, `::celeba`) and only their flip maps are wanted, so their
ids, lengths and name lists are declared in `flip` (`MPII16_NAMES`, `CELEBA5_NAMES`,
`WFLW_98_POINTS`, reachable via `flip::declared_names`) and left out of `topology::ids()`.
Registering them as topologies is a separate, additive change.

Those declared lists are copies of what a reader publishes, and a copy can drift. This crate
depends on no other workspace crate and so cannot name `mocap-data` at all, which is why the
cross-check (`MPII16_NAMES` against `mocap_data::mpii::JOINT_NAMES`, `CELEBA5_NAMES` against
`::celeba::LANDMARK_NAMES`, `WFLW_98_POINTS` against `::wflw::LANDMARKS`) is asserted from
`mocap_vision::flip`'s tests, which may depend on both. It is relocated, not dropped: without it
a declared list could drift from the reader that consumes it. Its natural final home is
`mocap-data` itself, once `DATA-3` consumes the maps.

### The asserted properties
Four properties, asserted for **every** map by tests that iterate the registry rather than a
sample, so a map added later is covered without touching the tests:

1. **Involution** — applying it twice is the identity, for every index.
2. **Permutation** — a bijection on `0..len`: the image has `len` distinct elements and none leaves the index set.
3. **A point with no side maps to itself** — checked from the names, for every name the conventions do not match.
4. **Every named left maps to the correspondingly named right** — for all 184 sided names across the named topologies, with a floor on that count so that a bug which made the name lookup return nothing would fail rather than pass vacuously.

### The refusals
Construction refuses what it cannot check, each refusal naming the topology and the offending
index: a sided name whose partner is absent (`FlipError::Unpaired`, naming both names), and a
block table that claims an index twice (`BlockConflict`), leaves one uncovered (`Uncovered`) or
reaches past the end (`OutOfRange`). This is what makes a silently-wrong permutation unreachable
rather than merely tested for: a table with a hole or a contradiction does not build at all.

### The block-table vocabulary, and the declared exceptions
`face68` and `wflw98` carry no side in their names — the 68 iBUG landmarks are `face_0..face_67`
and WFLW's 98 are bare contour positions, so the index *is* the name. Deriving from such names
does not fail loudly, it yields the **identity**, which is silently wrong for 60 of face68's 68
points; a test asserts exactly that, so the reason the exception exists is itself pinned.

What is declared instead is not a list of pairs but a **block table** over the published contour
layout, in a four-variant vocabulary (`flip::Block`) that states *why* each index moves:

- `Midline { start, len }` — points on the centre line, each its own mirror (a nose bridge, a chin).
- `Palindrome { start, len }` — one run traced across the midline, mirroring onto itself reversed (a jaw line, a lip); an odd `len` leaves its centre on the midline.
- `Mirrored { left, right, len }` — two runs traced the same way round, which exchange *reversed*, because mirroring reverses the direction of travel (an eyebrow onto an eyebrow, an eye onto an eye).
- `Paired { left, right, len }` — index for index, for runs whose order is not a direction of travel (the two pupils).

Semantic anchors are spot-checked per block kind on top of the properties above (face68 jaw
`0 <-> 16`, chin `8 -> 8`, eye corners `36 <-> 45` and `39 <-> 42`; wflw98 contour `0 <-> 32`,
chin `16 -> 16`, pupils `96 <-> 97`).

`coco_wholebody133` is a mixed case: its body, foot and hand names carry sides and derive
correctly, while its points 23..91 are the `face68` block under `face_*` names and do not. The
map is derived by name and then has the `face68` map spliced in at the index of `face_0` —
looked up, not written as `23`, so a reordering of the concatenation cannot silently misplace 68
points. A test asserts the splice matches `face68` point for point, that the found offset is 23,
and that no index outside the block maps into it or the reverse.

`hand21`'s map is the **identity**, and that is the answer rather than a gap
(`flip::HAND21_IS_IDENTITY`). Its names are anatomical and side-free because the topology
describes *a* hand: a mirrored left hand is a right hand with the same joints in the same order,
so the flip changes only the coordinates — and the sample's own handedness label, which no index
map can express and which is therefore the caller's job. A flipped left-hand crop is a right-hand
crop and must be labelled as one. Swapping a whole body's two hands is the *other* operation and
is a different map on a different topology: in `coco_wholebody133` both hands are present as
`left_hand_*`/`right_hand_*`, the flip really exchanges two 21-point blocks, that falls out of
the name derivation, and a test asserts it is not the identity.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is
done when its acceptance criterion is asserted by a test, not when the code exists.

**This file was a `README.md` for part of one day, and the round trip is the convention working
rather than churn.** A crate documents itself in exactly one file: `SPEC.md` while work is
outstanding, `README.md` once the registry empties, because at that point the document stops
being a contract about work still to do. This crate's registry did empty when `CORE-11` landed
the `DescribeRig` addition that the daemon half of `CORE-8` turned up, and the spec became a
README the same day. `ADD-2` then went looking for a proportion fit and found that
`RigDescription` carries **no geometry** — so there is outstanding work here again, and the name
follows the state back. If that round trip ever becomes frequent rather than notable, the rule to
change is the one in `tools/check_docs.py`, not the name of this file.

**An empty registry here never meant the protocol does everything it describes.** `CORE-6`,
`CORE-7`, `CORE-8`, `CORE-10`, `CORE-11`, `CORE-12` and now `CORE-13` are each a type and a test
in this crate, and for several of them the work that makes the field *do* something lives in
another crate — see "What still does not happen" above, which is the honest list. Those remainders are
filed in the registries of the crates that owe them, not here, because this crate has done its
part: the field exists, it travels, and a consumer that ignores it is the one in deficit.
`CORE-12` was the one item of a different kind — a field this crate did **not** have — and it has
it now, so the distinction has closed rather than been argued away.

**The registry is empty: nothing is outstanding in this crate.** `CORE-13` landed as
`SessionOptions::target: Option<TargetSpec>` with the imported 55-bone Mixamo hierarchy driven by
a session over a real socket, its joints read back from `DescribeRig`, and the conformance
refusal still carrying its report (see "`CORE-13`: a session can be handed a whole armature").
Its client half, the Blender addon sending one, was filed in
[the addon's spec](../../addons/blender/SPEC.md) as `ADD-12` — exactly as `CORE-12`'s client half
was filed there as `ADD-2` — and both have since landed.

**This file crossed the SPEC/README boundary four times in two days, and the rule changed rather
than the name.** `CORE-11` emptied the registry and the spec became a `README.md` the same day;
`ADD-2` filed `CORE-12` and the name followed the state back to `SPEC.md`; `CORE-12` landed;
`IO-6` filed `CORE-13`; `CORE-13` landed. Each crossing is a repository-wide edit, because every
inbound link names the file — `tools/check_docs.py` caught all 26 of them one of those times,
which is what it is for, but catching an edit is not the same as the edit being worth making.

So the transform is now **one-way**, and `tools/check_docs.py` says why in its own docstring: a
`README.md` may carry a registry, and the name means "this crate has been complete at least
once" — a fact that cannot be undone — rather than "this crate has nothing outstanding", which
flips. That is also the more faithful reading of the instruction this convention came from, which
asked that a fully-implemented spec *become* a README and said nothing about becoming a spec
again; the back-transform was invented here, and it was the part that did not work.

The registry below therefore stays in this file, empty today, and a future `CORE-14` goes into it
without renaming anything.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| — | Nothing is outstanding in this crate. | — | — | — |

## Open questions
None. The three that stood here since the founding are answered in the body above: the wire
encoding is CBOR (`CORE-2`, "The encoding is CBOR"), latents ride inline within a per-subject cap
(`CORE-4`, "Latents ride inline, within a budget"), and a frame references a calibration rather
than carrying one (`CORE-5`, "Calibration is referenced, not embedded").

`CORE-13`'s own question — a path or an inline armature — is answered in the body as **inline**,
and that answer is flagged where it is made: it is a decision taken **without the owner's
ruling**, on the argument the row itself gave and on a measurement it did not have (6 709 bytes,
once per session, against a 10 399-byte frame sent 60 times a second). What would reopen it is a
bigger measurement, not a preference.
