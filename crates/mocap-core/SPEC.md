# 02 Interchange Format: the Perception Stream

Status: implemented · Owner: freya · Last revised: 2026-12-07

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
shape. It is a *description* and not an armature because nothing in the workspace imports an
armature (`IO-6`): `Rig::from_toml` accepts only the canonical bone list, in order. That bounds
what a session can be handed today, and it is stated rather than hidden.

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

### What still does not happen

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
  described rig's joints instead of its own name list. What the description still does not carry
  is geometry — it is names and groups — so proportion fit remains blocked for want of rest
  measurements, and the addon's *UI* still maps bones against the canonical list rather than the
  session's rig.
- **`CORE-10`**: a session can be given a character and its poses are that character's
  (`DMN-12`), but no **imported** character has ever been driven — the characters are the
  canonical bone list renamed and reproportioned, because nothing imports an armature (`IO-6`) —
  and no engine or DCC has consumed the result.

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

This is the resolution of D5 (DEC-5): Transfer entered contact at 6 cm while the Live detector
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
`CORE-7`, `CORE-8`, `CORE-10` and `CORE-11` are each a type and a test in this crate, and for
several of them the work that makes the field *do* something lives in another crate — see "What
still does not happen" above, which is the honest list. Those remainders are filed in the
registries of the crates that owe them, not here, because this crate has done its part: the field
exists, it travels, and a consumer that ignores it is the one in deficit. `CORE-12` is different:
it is a field this crate does **not** have.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `CORE-12` | **`Reply::Rig` carries no geometry, so no client can fit anything to the rig it describes.** `RigDescription` is `skeleton_id`, a `{name, group}` per joint and `face_set`; `RigJoint` has no position, no length and no parent index. Found by `ADD-2`, whose proportion fit needs the Canonical Rig's rest measurements and cannot get them: the Blender addon can measure the *character* (`armature.data.bones` carries head, tail and length) but has nothing to fit it *to*, and the alternative of shipping a copy of `rest_pose.toml` in the extension was rejected because a session's character may be 53 joints or its own (`CORE-10`, `RIG-5`), so a shipped 55-joint rest would be wrong for exactly the characters a fit exists for — and it would re-create the mirror `ADD-8` deleted. The same absence blocks anything else that needs to reason about the described rig's shape rather than its names. | A position per `RigJoint`, additive and `#[serde(default)]` so an older client ignores it and an older daemon's answer still decodes, asserted over the wire on both the 55-joint and the 53-joint toe-less profile; and a client fits a character to it (`ADD-2`). | — | P3 |

## Open questions
None. The three that stood here since the founding are answered in the body above: the wire
encoding is CBOR (`CORE-2`, "The encoding is CBOR"), latents ride inline within a per-subject cap
(`CORE-4`, "Latents ride inline, within a budget"), and a frame references a calibration rather
than carrying one (`CORE-5`, "Calibration is referenced, not embedded").
