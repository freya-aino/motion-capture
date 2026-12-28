//! Daemon socket protocol: messages between `mocap-daemon` and its clients (Blender addon, CLI,
//! engine plugins). Defined here so every client shares one schema; encoded with [`crate::wire`].
//!
//! Flow: the client sends [`ClientMessage::Hello`], the daemon answers [`ServerMessage::Welcome`]
//! or [`ServerMessage::Refused`], which carries both a [`RefusalKind`] to branch on and
//! human-readable text. After that the client sends
//! requests and the daemon answers each with a response carrying the same id, interleaved with
//! asynchronous [`Event`]s for the streams the client subscribed to.

use crate::calibration::Calibration;
use crate::clip::{Curve, ReduceOptions};
use crate::math::{Quat, Vec3};
use crate::mode::Mode;
use crate::pose::PoseFrame;
use crate::stream::Frame;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The protocol is versioned together with the stream schema.
pub const PROTOCOL_VERSION: (u16, u16) = crate::stream::SCHEMA_VERSION;

/// Handshake capability names for the additive commands a client must not send blind.
///
/// An additive *field* is ignorable by an older peer, so no capability is needed for one; an
/// additive *command* is not, because an older daemon's `Command` cannot decode a variant it has
/// never heard of (README.md, "Versioning"). A client therefore looks for the name in
/// [`ServerMessage::Welcome`]'s `capabilities` before sending the command, and the names are
/// published here so the two sides spell them identically.
///
/// An additive *payload* on a command that already exists belongs here for the same reason a
/// command does, and [`SESSION_ARMATURE`] is the first of those: an older daemon's
/// [`super::TargetSpec`] has only the described variant, so an inline armature does not decode
/// at all and must not be sent blind (`CORE-13`).
pub mod capability {
    /// The daemon honours [`super::Command::Bake`]'s `reduce` and sends
    /// [`super::Event::BakeKeys`] before the pose stream.
    pub const BAKE_REDUCE: &str = "bake_reduce";
    /// The daemon answers [`super::Command::DescribeRig`].
    pub const DESCRIBE_RIG: &str = "describe_rig";
    /// The daemon reads [`super::TargetSpec::Armature`] in [`super::SessionOptions::target`]:
    /// a session can be handed a whole armature inline rather than a diff (`CORE-13`).
    pub const SESSION_ARMATURE: &str = "session_armature";
    /// The daemon reads [`super::SessionOptions::align`], reports it back in
    /// [`super::SessionInfo::align`], and sends [`super::Event::Assist`] to a subscriber of
    /// [`super::StreamKind::Assist`] (`DMN-21`). A client checks for it before subscribing to
    /// that stream, which an older daemon cannot decode; the option itself an older daemon
    /// ignores, and `SessionInfo::align` is how a client sees that it did.
    pub const SESSION_ALIGN: &str = "session_align";
    /// The daemon was built with a solver and can honour [`super::AlignSimulator::Rapier`].
    /// Without it, a session asking for Rapier is refused when it is created, by name.
    pub const ALIGN_RAPIER: &str = "align_rapier";
    /// The daemon sends [`super::Event::Body`] to a subscriber of [`super::StreamKind::Body`]:
    /// the Physical Body a session's alignment simulates, one per track per frame (`ADD-2`). A
    /// client checks for it before subscribing to that stream, which an older daemon cannot
    /// decode. It says the daemon *can* send the stream, not that a given session has a body:
    /// one exists only while alignment refines a reference (`DEC-41`), so a `Subscribe` naming
    /// the stream on a session that does not align is refused, by name.
    pub const BODY_STREAM: &str = "body_stream";

    /// Every capability this module names, for a client that mirrors the list.
    pub const ADDITIVE: &[&str] = &[
        BAKE_REDUCE,
        DESCRIBE_RIG,
        SESSION_ARMATURE,
        SESSION_ALIGN,
        ALIGN_RAPIER,
        BODY_STREAM,
    ];
}

pub type SessionId = u64;
pub type JobId = u64;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClientMessage {
    Hello {
        protocol: (u16, u16),
        client: String,
    },
    Request {
        id: u64,
        command: Command,
    },
    /// A frame for a session whose source is [`SourceSpec::Push`].
    PushFrame {
        session: SessionId,
        frame: Frame,
    },
    /// Extrinsics (and pinhole model, if known) from the external capture system.
    PushCalibration {
        session: SessionId,
        calibration: Calibration,
    },
}

/// Why a message was refused, so a client can react without parsing `reason`.
///
/// `reason` stays the human-readable text; this is the part clients may branch on. A cause this
/// client does not know, and a message from a daemon that predates the field, both decode as
/// [`RefusalKind::Other`] — so adding a cause here is not a breaking change.
///
/// Every cause is a unit variant, and stays one: that is what lets an older client skip one it
/// has never heard of. A cause needing a payload would be a major bump, not an added variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum RefusalKind {
    /// The client's protocol major version is incompatible with the daemon's.
    IncompatibleVersion,
    /// The first message was not `Hello`.
    ExpectedHello,
    /// A message could not be decoded at all, so the daemon never saw what was asked. The
    /// framing makes the bad bytes skippable, so this refusal is the answer to one message and
    /// not the end of the connection; `reason` carries the decoder's own error, which is what a
    /// hand-written codec needs to find a misspelled variant.
    ///
    /// This is the one refusal that cannot name a request id: the id is *inside* the message
    /// that failed to decode. [`ServerMessage::Refused`] carries no id, which is why it is the
    /// right shape for this — see its documentation.
    Undecodable,
    #[default]
    Other,
}

impl RefusalKind {
    /// Variant names as they go over the wire (externally tagged, so the bare name).
    pub const NAMES: &'static [&'static str] = &[
        "IncompatibleVersion",
        "ExpectedHello",
        "Undecodable",
        "Other",
    ];
}

/// Hand-written so an unknown cause becomes [`RefusalKind::Other`] instead of a decode error:
/// serde's `#[serde(other)]` covers only internally tagged enums, and a derived impl rejects any
/// variant it does not know — which would make every later cause a breaking change for older
/// clients, the opposite of what the minor-version rule promises (README.md, "Versioning").
impl<'de> Deserialize<'de> for RefusalKind {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Kind;

        impl<'de> serde::de::Visitor<'de> for Kind {
            type Value = RefusalKind;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a refusal kind")
            }

            fn visit_enum<A: serde::de::EnumAccess<'de>>(
                self,
                data: A,
            ) -> Result<RefusalKind, A::Error> {
                use serde::de::VariantAccess;

                let (name, body) = data.variant::<String>()?;
                body.unit_variant()?;
                Ok(match name.as_str() {
                    "IncompatibleVersion" => RefusalKind::IncompatibleVersion,
                    "ExpectedHello" => RefusalKind::ExpectedHello,
                    "Undecodable" => RefusalKind::Undecodable,
                    _ => RefusalKind::Other,
                })
            }
        }

        d.deserialize_enum("RefusalKind", RefusalKind::NAMES, Kind)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ServerMessage {
    Welcome {
        protocol: (u16, u16),
        server: String,
        capabilities: Vec<String>,
    },
    /// A message the daemon would not act on, with no request id — deliberately.
    ///
    /// A refusal answers a *message*, not a request: the handshake refusals come before any id
    /// exists, and [`RefusalKind::Undecodable`] comes from a message whose id could not be read,
    /// because the id is inside the bytes that failed to decode. Carrying an invented id (0, say)
    /// would be worse than carrying none: 0 is a legal request id, so a client correlating
    /// replies by id would match the refusal to an unrelated request and report the wrong
    /// command as having failed. A client therefore treats a `Refused` arriving mid-stream as
    /// "the daemon could not read my last message", leaves its pending ids pending, and reads
    /// `reason` to find out which message that was.
    Refused {
        /// Machine-readable cause. `#[serde(default)]` so a message from a daemon predating
        /// this field still decodes, as [`RefusalKind::Other`].
        #[serde(default)]
        kind: RefusalKind,
        reason: String,
    },
    Response {
        id: u64,
        result: Result<Reply, String>,
    },
    Event(Event),
}

/// Where a session's Perception Stream comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SourceSpec {
    /// Frames are pushed by a client (an adaptor for the external capture system, another tracker).
    Push,
    /// Replay a Take file; `realtime` paces frames by their timestamps.
    Take {
        path: String,
        realtime: bool,
        looped: bool,
    },
    /// Import a BVH file (retarget-in to the Canonical Rig).
    Bvh { path: String, realtime: bool },
}

/// Which streams a session sends to subscribers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamKind {
    /// Perception Stream frames after extraction.
    Frames,
    /// Poses after the mapper and retargeting (Body State / Character pose).
    Poses,
    /// Engine output: poses resampled at the session's fixed engine rate.
    Engine,
    /// Budget governor reports (Live).
    Governor,
    /// Physics alignment's per-frame figures, one [`Event::Assist`] per track per frame, for a
    /// session that aligns (`DMN-21`). Gated on [`capability::SESSION_ALIGN`]: a daemon that
    /// predates the variant cannot decode a `Subscribe` naming it.
    Assist,
    /// The Physical Body physics alignment simulates, one [`Event::Body`] per track per frame
    /// (`ADD-2`). Gated on [`capability::BODY_STREAM`] for the reason [`StreamKind::Assist`] is
    /// gated, and refused for a session that does not align: there is no body to send.
    Body,
}

/// The simulator a session's physics alignment runs on (`DMN-21`).
///
/// Alignment plays the styled solve on the physical body and reports how much help the body
/// needed to follow it (`mocap-physics`' `align`, `DEC-41`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignSimulator {
    /// The dependency-free kinematic backend. A stand-in: its body cannot fall, so its assist
    /// figures are not measurements of the reference.
    Kinematic,
    /// The Rapier multibody solver; a daemon has it only if it advertises
    /// [`capability::ALIGN_RAPIER`].
    Rapier,
}

/// What a session asks of physics alignment (`DMN-21`). A struct rather than the bare simulator
/// so that alignment's own options can join it additively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignRequest {
    pub simulator: AlignSimulator,
}

/// One track's alignment figures for one frame: [`Event::Assist`]'s payload, and what
/// `mocap-physics`' `AlignReport` measured, plus the frame it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackAssist {
    pub track_id: u64,
    /// The frame this belongs to, as [`crate::pose::PoseFrame`] numbers it, so a client can
    /// pair it with the pose it was aligned into.
    pub frame_index: u64,
    pub timestamp: f64,
    /// Mean magnitude of the residual force holding the pelvis on the reference this frame, as
    /// a **fraction of body weight**: how far the reference is from something the body could do
    /// unaided. A floating reference reads 1.
    pub assist_force: f32,
    /// Mean magnitude of the residual torque, N m.
    pub assist_torque: f32,
    /// Distance from the aligned pelvis to the reference's, metres.
    pub root_error: f32,
    /// Largest angle between an aligned joint and the reference's, radians.
    pub joint_error: f32,
    /// Contact points with the ground after the frame.
    pub contacts: u32,
    /// The body was started on the reference this frame: a track's first frame, a gap, a
    /// clock that did not advance, or a divergence.
    pub reset: bool,
    /// The body left the reference and was restarted on it; the figures are the ones that
    /// diverged.
    pub diverged: bool,
}

/// One link's collision shape, **posed in world space**: this crate's conventions, right-handed,
/// Y-up, metres (`ADD-2`).
///
/// Posed rather than described once and transformed per frame, because a client that draws the
/// body should need nothing but this message: the link frames, the rule that a capsule spans its
/// bone and a box sits on its centre of mass, and the body's own rig are all `mocap-physics`'
/// and a client that mirrored them would be a second copy that can disagree. So whoever sends
/// the stream resolves them, and each shape arrives as the points and the frame it occupies.
///
/// **Adding a shape is not additive.** A derived enum refuses a variant it has never heard of,
/// and a body drawn with one link silently missing would be worse than a refusal, so a new shape
/// needs a capability of its own rather than a quiet extra variant.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BodyShape {
    /// A cylinder from `a` to `b` capped with spheres of `radius`.
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
    /// A box at `centre`, its axes `rotation`'s, with half extents `half` along them.
    Box {
        centre: Vec3,
        rotation: Quat,
        half: [f32; 3],
    },
    Sphere {
        centre: Vec3,
        radius: f32,
    },
}

/// A contact pad: a contact sphere a link carries beside its shape — the heel of a foot
/// (`PHY-11`) — posed in world space like the shape it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyPad {
    /// Index into [`TrackBody::links`] of the link that carries it.
    pub link: u32,
    pub centre: Vec3,
    pub radius: f32,
}

/// One contact between the body and the ground, as of the frame's last simulation step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyContact {
    /// Index into [`TrackBody::links`] of the link in contact.
    pub link: u32,
    /// World position of the contact, metres.
    pub position: Vec3,
    /// Contact normal, as the simulator reports it.
    pub normal: Vec3,
    /// Normal force, newtons.
    pub force: f32,
    /// Penetration depth, metres.
    pub depth: f32,
}

/// One track's Physical Body after one frame of alignment: [`Event::Body`]'s payload (`ADD-2`).
///
/// It is the body **the simulation holds**, not the pose the session publishes: the pose goes on
/// through post-processing and retarget-out onto the session's character, while this stays the
/// canonical body at the subject's height, where the solver left it. On a frame that diverged
/// that is the restart on the reference, the same state the frame's pose was read from.
///
/// The whole body every frame, shapes included, rather than a description once and transforms
/// after: a subscriber may join mid-session, [`Command::Subscribe`] has no reply to carry a
/// description, and the stream is a debug overlay's — its cost is recorded in README.md rather
/// than bounded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackBody {
    pub track_id: u64,
    /// The frame this belongs to, as [`crate::pose::PoseFrame`] numbers it.
    pub frame_index: u64,
    pub timestamp: f64,
    /// One shape per rigid link of the body, in the body's own link order.
    pub links: Vec<BodyShape>,
    /// The contact pads, if the body has any.
    #[serde(default)]
    pub pads: Vec<BodyPad>,
    /// Ground contacts after the frame. Empty on a frame that (re)started the body: nothing
    /// has been stepped yet.
    #[serde(default)]
    pub contacts: Vec<BodyContact>,
}

/// Schema version of a [`TargetCharacter`] description.
///
/// The description is versioned by this number rather than by the protocol's minor rule: its
/// field set is fixed per schema, so a description this build does not understand is refused
/// whole instead of half-applied. Growing the description is a schema bump; what the *protocol*
/// minor rule covers is [`SessionOptions::target`] itself, which an older peer ignores.
pub const TARGET_SCHEMA: u32 = 1;

/// The output character a session drives, as a **diff against the Canonical Rig**.
///
/// A character described this way is the Canonical Rig with differences applied: the bones it
/// does not have, the extra ones it has, its proportions and its names. That is a real bound on
/// what the *description* can say — a character whose differences it cannot express cannot be
/// described — and the bound is no longer a session's, because [`TargetSpec`] also carries a
/// whole [`TargetArmature`] inline (`CORE-13`). The description stays the form a client reaches
/// for when it *is* a diff: a reproportioned, renamed canonical character is a few hundred bytes
/// here and five kilobytes as an armature, and a client that only measured a scale factor should
/// not have to synthesise a rest pose to say so.
///
/// The same shape is what `mocap bake --target` reads from a TOML file, so a client over the
/// socket and the CLI on the command line send one description and get one character; the
/// builder that turns it into a rig is `mocap_retarget::target::build`, because this crate
/// depends on no workspace crate and cannot name `Rig`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetCharacter {
    /// Must be [`TARGET_SCHEMA`]; anything else is refused rather than half-understood.
    pub schema: u32,
    /// The character's name, which becomes the skeleton id of its poses.
    pub name: String,
    /// Canonical bones the character does not have, with their children reparented. Dropping a
    /// bone the retarget requires is not an error here: it makes the character non-conformant,
    /// which is answered with the conformance report rather than second-guessed.
    #[serde(default)]
    pub drop: Vec<String>,
    /// Extra segments the character has and the Canonical Rig does not.
    #[serde(default)]
    pub insert: Vec<TargetInsert>,
    #[serde(default)]
    pub proportions: TargetProportions,
    /// Target bone name per bone, keyed by the name the bone has after `drop` and `insert` (a
    /// canonical name, or an inserted bone's own). Bones with no entry keep their name.
    #[serde(default)]
    pub names: BTreeMap<String, String>,
    /// Explicit canonical-to-target mapping. Empty means the builder automaps the character,
    /// which is the normal case.
    #[serde(default)]
    pub mapping: BTreeMap<String, String>,
}

impl TargetCharacter {
    /// The character `name` with no differences from the Canonical Rig yet: the starting point
    /// a client fills in, at this build's schema.
    pub fn new(name: impl Into<String>) -> TargetCharacter {
        TargetCharacter {
            schema: TARGET_SCHEMA,
            name: name.into(),
            drop: vec![],
            insert: vec![],
            proportions: TargetProportions::default(),
            names: BTreeMap::new(),
            mapping: BTreeMap::new(),
        }
    }
}

/// An extra, undriven bone: inserted at `above`'s head, taking half its length, with `above`
/// hanging off it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetInsert {
    pub name: String,
    pub above: String,
}

/// Segment proportions, as ratios against the Canonical Rig (1 = unchanged).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetProportions {
    #[serde(default = "unit")]
    pub scale: f32,
    /// Per-group ratios. Keyed by [`JointGroup`] — the group vocabulary this crate already
    /// publishes for [`RigDescription`], in the same snake-case spelling the rig description
    /// files use, so a client reads one vocabulary and not two. [`JointGroup::Other`] is not a
    /// proportion group and the builder refuses it, which is also what an unknown group name
    /// decodes to.
    #[serde(default)]
    pub group: BTreeMap<JointGroup, f32>,
}

impl Default for TargetProportions {
    fn default() -> TargetProportions {
        TargetProportions {
            scale: 1.0,
            group: BTreeMap::new(),
        }
    }
}

fn unit() -> f32 {
    1.0
}

/// Schema version of a [`TargetArmature`], read the way [`TARGET_SCHEMA`] is: the field set is
/// fixed per schema, so an armature this build does not understand is refused whole rather than
/// half-imported.
pub const ARMATURE_SCHEMA: u32 = 1;

/// One bone of an armature a client sends **inline** (`CORE-13`).
///
/// The structure and the rest pose only, which is what a BVH hierarchy or a glTF skin actually
/// carries; limits, rotation order, bone group and optionality are not in any armature file and
/// come from [`ArmatureBone::like`] on the joining side instead of being invented here.
///
/// The field set is deliberately **not** [`RestBone`]'s, and the two are the same rig measured
/// for two different questions. `RestBone` travels outward in a [`RigDescription`] for a
/// *proportion fit*, which reads lengths and spans, so head and tail are enough and `CORE-12`
/// refused to add a rotation nobody consumed. An armature travels inward to **build a rig**,
/// and a rig needs the bone's *frame*: `tail - head` fixes the bone's direction but says nothing
/// about its roll, so a receiver handed head and tail would have to invent one. Hence
/// `rest_rotation` with `length` beside it rather than a tail — the frame is stated, never
/// guessed — in this crate's conventions (right-handed, Y-up, metres, `[x, y, z, w]`), already
/// converted by whoever read the file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmatureBone {
    pub name: String,
    /// Parent bone, as an index into [`TargetArmature::bones`], which must come **before** this
    /// one. `None` is the single root, not "unknown" — the same reading [`RestBone::parent`] has.
    #[serde(default)]
    pub parent: Option<usize>,
    /// Head position at rest, rig space, metres.
    pub rest_head: Vec3,
    /// Bone frame at rest, local Y along the bone.
    pub rest_rotation: Quat,
    /// Rest length, head to tail. Positive: a zero-length bone has no direction.
    pub length: f32,
    /// The canonical bone whose **per-bone parameters** this bone takes — group, joint limits,
    /// rotation order and optionality — or `None` to inherit them from the nearest templated
    /// ancestor.
    ///
    /// A *hint from whoever imported the file*, not an identity claim and not a mapping: the
    /// mapping is the retargeter's and the verdict on it is the conformance report's. It is here
    /// because an armature file carries no limits at all, and a character whose limits are
    /// either wide open or closed shut is one no cleanup stage can clamp meaningfully.
    #[serde(default)]
    pub like: Option<String>,
}

/// A whole armature, inline in the message (`CORE-13`): the character's own bone list, hierarchy
/// and rest pose, rather than a diff against the Canonical Rig.
///
/// **Inline and not a path**, which is the open question the row named, decided here: a path
/// would assume the daemon shares a filesystem with the client, and **nothing else in this
/// protocol assumes that**. A `Take` is pushed frame by frame, a `Calibration` arrives as
/// `ClientMessage::PushCalibration`, a style carries its camera's geometry rather than a scene
/// file (`CORE-6`) — the wire is self-contained everywhere else, and a daemon on another machine
/// is a configuration this protocol already supports (`Daemon::tcp`). A path would also be a
/// second refusal with no report: "the daemon cannot see that file" is not a conformance verdict
/// and is not actionable by a client that can see it perfectly well.
///
/// The cost is the message size, measured rather than asserted. The measurement is in
/// `mocap-daemon`, because that is where the genuinely imported hierarchy exists
/// (`tests/protocol.rs::encoding_cost_of_an_inline_armature_is_recorded`): the 55-bone
/// Mixamo-renamed armature `mocap-cli` bakes costs **6 709 bytes** of CBOR (6 800 as the whole
/// `CreateSession`) — 0.65 of the 10 399-byte reference frame in README.md, and paid **once per
/// session** rather than 60 times a second. That is why
/// `CORE-4`'s per-subject latent budget does not extend to it and no cap is declared here: that
/// budget exists because a latent rides in *every frame*, so a wide code is a sustained
/// bandwidth cost, while an armature is session setup — the same class as the `Calibration`
/// `PushCalibration` carries, which has no cap either. An armature is bounded by the character:
/// a humanoid is tens of bones, and a per-bone cap would be a number this crate cannot justify.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetArmature {
    /// Must be [`ARMATURE_SCHEMA`]; anything else is refused rather than half-understood.
    pub schema: u32,
    /// The character's name, which becomes the skeleton id of its poses.
    pub name: String,
    /// Where the rest pose came from — a file name and a format, for the receiver's provenance.
    /// An imported rest pose is the character's, not the Canonical Rig's.
    pub source: String,
    /// Root first, every parent before its children.
    pub bones: Vec<ArmatureBone>,
}

impl TargetArmature {
    /// The armature `name` from `source` with no bones yet, at this build's schema.
    pub fn new(name: impl Into<String>, source: impl Into<String>) -> TargetArmature {
        TargetArmature {
            schema: ARMATURE_SCHEMA,
            name: name.into(),
            source: source.into(),
            bones: vec![],
        }
    }
}

/// The output character a session drives: a diff against the Canonical Rig, or a whole armature
/// (`CORE-13`).
///
/// **One field with two forms, rather than two fields.** A session drives exactly one character,
/// and that is an invariant this type holds structurally: two optional fields would have made
/// "both at once" expressible and then needed a precedence rule to resolve it, which is a rule
/// that can disagree with the client's intent silently. There is nothing to resolve here.
///
/// **Untagged, because the described form's bytes must not move.** A diff encodes exactly as
/// [`TargetCharacter`] always did — the Blender addon's proportion fit sends that map today
/// (`ADD-2`) and keeps working byte for byte — so the tag would have been a key the existing
/// form never carried. The two forms are told apart by their keys, which cannot overlap: both
/// are `deny_unknown_fields`, `bones` and `source` are required and unknown to a description,
/// and `drop`/`insert`/`proportions`/`names`/`mapping` are unknown to an armature.
///
/// **Serialized untagged, deserialized by hand**, and the hand-written half is the reason the
/// refusals still name the key that is wrong. `#[serde(untagged)]` would have cost the error
/// text: it tries each variant in turn and, having failed both, reports neither's reason, so a
/// description with a misspelled key is refused as "data did not match any variant" instead of
/// "unknown field `nmes`". That is the same class of problem [`RefusalKind`] hand-writes its
/// `Deserialize` for, and it takes the same remedy — see [`TargetSpec`]'s `Deserialize` below
/// for the discrimination and what it costs.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum TargetSpec {
    /// A diff against the Canonical Rig (`CORE-10`).
    Character(TargetCharacter),
    /// The character's own armature, inline (`CORE-13`).
    Armature(TargetArmature),
}

/// Chooses the form by its **keys** and then returns that form's own error verbatim.
///
/// The derive would be `#[serde(untagged)]`, which encodes identically and decodes by trying
/// each variant until one succeeds. What that costs is the refusal: serde reports "data did not
/// match any variant" rather than the reason either attempt failed, so `deny_unknown_fields` on
/// [`TargetCharacter`] — which exists precisely so a misspelled key is a mistake and not
/// something to skip — would stop being able to say *which* key. This is the same argument
/// [`RefusalKind`] hand-writes its `Deserialize` for, in the same file, and it takes the same
/// remedy.
///
/// **The discrimination is exact for any legal input**, which is what makes this a dispatch and
/// not a guess: `bones` and `source` are required fields of an armature and unknown keys to a
/// description, and both types are `deny_unknown_fields`, so no legal description can carry
/// either key and no legal armature can be missing both. Either key is enough to choose, and
/// `source` is consulted as well as `bones` so that an armature which forgot its bones is
/// refused as an armature ("missing field `bones`") rather than as a description with two
/// unknown keys. Anything else — including a map with neither key, and a value that is not a map
/// at all — is read as a description, which is the form that predates this one, and refused with
/// *its* reason.
///
/// **That makes the two key sets disjoint by requirement, not by accident**, which is a
/// constraint on growing either type: a description that ever gained a `source` or `bones` key
/// would decode as an armature. It is asserted rather than remembered —
/// `a_described_character_and_an_inline_armature_are_one_field_and_do_not_overlap` reads both
/// field sets off serialized values and holds their intersection to `schema` and `name`.
///
/// **What it costs is one buffered value.** The input is read into a `ciborium::value::Value`
/// first, because the keys have to be seen before the form is chosen and serde's own buffering
/// type is private. That is a measured cost on a message this crate has already sized: a session
/// is created once and the whole `CreateSession` carrying the largest form is 6 800 bytes
/// (README.md, `CORE-13`), where the per-frame path — the one that must not allocate twice — never
/// reaches this type. Like `#[serde(untagged)]`, it needs a self-describing format, which CBOR
/// is.
impl<'de> Deserialize<'de> for TargetSpec {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<TargetSpec, D::Error> {
        use ciborium::value::Value;
        use serde::de::Error;

        let buffered = Value::deserialize(d)?;
        let armature = match &buffered {
            Value::Map(entries) => entries
                .iter()
                .any(|(k, _)| matches!(k, Value::Text(key) if key == "bones" || key == "source")),
            _ => false,
        };
        // `ciborium::value::Error` prints as its own `Debug`, so the message is unwrapped rather
        // than formatted: the client reads the reason, not the wrapper around it.
        let verbatim = |e: ciborium::value::Error| match e {
            ciborium::value::Error::Custom(why) => D::Error::custom(why),
        };
        if armature {
            buffered
                .deserialized::<TargetArmature>()
                .map(TargetSpec::Armature)
                .map_err(verbatim)
        } else {
            buffered
                .deserialized::<TargetCharacter>()
                .map(TargetSpec::Character)
                .map_err(verbatim)
        }
    }
}

impl TargetSpec {
    /// The character's name, whichever form named it: what [`SessionInfo::target`] reports and
    /// what the session's poses carry as their skeleton id.
    pub fn name(&self) -> &str {
        match self {
            TargetSpec::Character(c) => &c.name,
            TargetSpec::Armature(a) => &a.name,
        }
    }
}

impl From<TargetCharacter> for TargetSpec {
    fn from(c: TargetCharacter) -> TargetSpec {
        TargetSpec::Character(c)
    }
}

impl From<TargetArmature> for TargetSpec {
    fn from(a: TargetArmature) -> TargetSpec {
        TargetSpec::Armature(a)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionOptions {
    pub mode: Mode,
    /// Model tier for Live sessions; `None` lets the governor pick the largest that fits.
    #[serde(default)]
    pub tier: Option<String>,
    pub source: SourceSpec,
    /// Fixed output rate for the engine stream (Live); defaults to the simulation tick.
    #[serde(default)]
    pub engine_rate_hz: Option<f32>,
    /// The output character this session drives: a diff against the Canonical Rig, or the
    /// character's own armature inline (`CORE-10`, `CORE-13`).
    ///
    /// `None` — and a client that predates the field, which cannot send it at all — means the
    /// session's own poses stay canonical unless the *daemon* was configured with a character.
    /// A character that does not conform is refused when the session is created, with the
    /// conformance report as the reason, so nothing half-configured is left behind — and that
    /// holds for both forms: an imported armature gets no easier a ride than a description.
    ///
    /// An older daemon ignores the field entirely, which is what makes it additive, and
    /// [`SessionInfo::target`] is how a client finds out that it did. An older daemon handed an
    /// [`TargetSpec::Armature`] does something different: it cannot decode the message at all,
    /// so the armature form is gated on [`capability::SESSION_ARMATURE`].
    #[serde(default)]
    pub target: Option<TargetSpec>,
    /// Physics alignment for this session (`DMN-21`): `None` takes the daemon's default, which
    /// is no alignment unless the daemon was started with one.
    ///
    /// An older daemon ignores the field — `SessionOptions` refuses no unknown field — and
    /// [`SessionInfo::align`] is how a client sees that it did. A daemon that cannot honour the
    /// request (a simulator it was not built with, a rig its body cannot be built for) refuses
    /// the session when it is created rather than running it unaligned.
    ///
    /// Not written at all when `None`, so a client that does not use it sends exactly the bytes
    /// it sent before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<AlignRequest>,
}

/// Geometry of the camera a style is staged for, in **this crate's conventions**: right-handed,
/// Y-up, metres (README.md, "Conventions"). A client whose scene is Z-up converts before sending,
/// the way the Blender addon's `convert` already converts poses.
///
/// Why the geometry travels with the style rather than in a camera registry: a registry would be
/// daemon state with a lifetime rule, and the style pass would stop being a pure function of the
/// message it is given — which is the property the daemon's causality gate rests on. One optional
/// field costs neither.
///
/// `target` is a look-at point, not a direction, because that is what a client reads off a scene
/// camera; the view direction is `target - position` and is undefined when the two coincide. No
/// up vector and no roll: `mocap-style`'s view rebuilds an upright basis from world up, so a
/// rolled camera would be staged for as if it were upright and carrying the roll would promise
/// something no consumer honours.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraView {
    /// Camera position in world space, metres.
    pub position: Vec3,
    /// The point the camera looks at, world space, metres.
    pub target: Vec3,
    /// Lens focal length, millimetres.
    pub focal_length_mm: f32,
    /// Sensor width, millimetres — the horizontal fit, which is what `horizontal_fov` reads.
    pub sensor_width_mm: f32,
}

impl CameraView {
    /// Horizontal field of view in radians: `2 * atan(sensor / 2f)`.
    ///
    /// Derived here rather than in each consumer, because every consumer of this message wants
    /// the same angle and two derivations of it would be two chances to disagree. Zero (and any
    /// non-positive focal length) is not a field of view, and reads as `None` rather than as a
    /// fabricated default.
    pub fn horizontal_fov(&self) -> Option<f32> {
        if self.focal_length_mm > 0.0 && self.sensor_width_mm > 0.0 {
            Some(2.0 * (self.sensor_width_mm / (2.0 * self.focal_length_mm)).atan())
        } else {
            None
        }
    }
}

/// Style controls (mocap-style). `s = 0` is physical realism.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub s: f32,
    #[serde(default)]
    pub text: Option<String>,
    /// Camera used for camera-referenced staging, by name. Resolved against the session's
    /// [`Calibration`], so only a camera the capture system reported can be named this way.
    #[serde(default)]
    pub camera: Option<String>,
    /// The staging camera's geometry, for a camera that is *not* in any calibration — a client's
    /// own scene camera. Additive and `#[serde(default)]`: a peer that predates it sends nothing
    /// and a peer that does not know it skips it, which is why carrying it is a minor bump.
    ///
    /// When both are present the geometry is the more specific answer and a consumer prefers it;
    /// `camera` then remains the name to show a user. Neither present means no camera-referenced
    /// staging, and a consumer abstains rather than inventing a view.
    #[serde(default)]
    pub view: Option<CameraView>,
    #[serde(default)]
    pub squash_stretch: bool,
}

impl Default for Style {
    fn default() -> Self {
        Style {
            s: 0.0,
            text: None,
            camera: None,
            view: None,
            squash_stretch: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Command {
    Status,
    ListSessions,
    CreateSession(SessionOptions),
    CloseSession {
        session: SessionId,
    },
    StartCapture {
        session: SessionId,
    },
    StopCapture {
        session: SessionId,
    },
    StartRecording {
        session: SessionId,
        path: String,
    },
    StopRecording {
        session: SessionId,
    },
    Subscribe {
        session: SessionId,
        streams: Vec<StreamKind>,
    },
    Unsubscribe {
        session: SessionId,
    },
    SetStyle {
        session: SessionId,
        style: Style,
    },
    /// Read a Take's header.
    LoadTake {
        path: String,
    },
    /// Transfer job: process a Take and write the result as a glTF clip at `output`.
    Retarget {
        take: String,
        output: String,
        #[serde(default)]
        track_id: Option<u64>,
    },
    /// Transfer job: process a Take and stream the resulting poses to this client as
    /// [`Event::Pose`] (for baking), from frame `start` to `end` (exclusive) every `step` frames.
    Bake {
        take: String,
        #[serde(default)]
        start: Option<u64>,
        #[serde(default)]
        end: Option<u64>,
        #[serde(default = "one")]
        step: u64,
        /// Keyframe tolerances for the bake. `None` — and an older client, which cannot send the
        /// field at all — means the dense stream: one key per delivered frame on every curve.
        ///
        /// `Some` asks the daemon to reduce (`mocap_retarget::clip::reduce`, which owns the
        /// algorithm) and to send the resulting key set as [`Event::BakeKeys`] *before* the pose
        /// stream, so a client can allocate its curves before the first pose arrives. The poses
        /// themselves stay dense: the key set says which of them a curve has to be keyed on, so
        /// a client that ignores it still receives a correct, dense take.
        #[serde(default)]
        reduce: Option<ReduceOptions>,
    },
    /// Describe the joints of a skeleton, so a client needing the layer partition or the joint
    /// names mirrors nothing. Answered with [`Reply::Rig`].
    ///
    /// Gated on [`capability::DESCRIBE_RIG`]: an additive command is not ignorable by a daemon
    /// that predates it, so a client checks the handshake first.
    DescribeRig {
        skeleton_id: String,
        /// Which session's skeleton to describe, or `None` for the daemon's own rig.
        ///
        /// A session may drive a character of its own ([`SessionOptions::target`], `CORE-10`),
        /// and that character's skeleton is *not* the daemon's: without this field the client
        /// that just configured it asks about a skeleton the daemon does not hold and is
        /// refused, which is the one client that most needs the answer (`CORE-11`).
        ///
        /// Additive and `#[serde(default)]`, so it is ignorable in both directions: a daemon
        /// that predates it skips the field and answers from its own rig, and a client that
        /// predates it sends nothing and gets what it always got. Being ignored is not the
        /// same as being answered, so `skeleton_id` is still sent and still echoed: a client
        /// asking an older daemon about its character names a skeleton that daemon does not
        /// hold and gets a refusal, not the wrong rig.
        #[serde(default)]
        session: Option<SessionId>,
    },
    CancelJob {
        job: JobId,
    },
    Shutdown,
}

fn one() -> u64 {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Reply {
    Ok,
    Status(DaemonStatus),
    Sessions(Vec<SessionInfo>),
    SessionCreated {
        session: SessionId,
    },
    Take(TakeSummary),
    JobStarted {
        job: JobId,
    },
    Recorded {
        path: String,
        frames: u64,
    },
    /// Answer to [`Command::DescribeRig`].
    Rig(RigDescription),
}

/// Which part of a skeleton a joint belongs to — the grouping a client needs to partition a
/// bake into layers.
///
/// The names are the ones `mocap-rig`'s own rig description spells (snake case), so a client
/// that reads both sees one vocabulary. This crate depends on no workspace crate and so cannot
/// name `mocap_rig::rig::Group`; whoever answers [`Command::DescribeRig`] converts.
///
/// [`JointGroup::Other`] is the catch-all, and it is the [`Default`] for the same reason
/// [`RefusalKind::Other`] is: a group added to the rig later must be *skippable* by a client
/// that has never heard of it, which is what makes adding one a minor bump. A client that reads
/// a joint as `Other` cannot place it in a layer and should say so rather than guess.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JointGroup {
    Torso,
    Head,
    Face,
    Arm,
    Hand,
    Finger,
    Leg,
    Foot,
    #[default]
    Other,
}

impl JointGroup {
    /// Variant names as they go over the wire.
    pub const NAMES: &'static [&'static str] = &[
        "torso", "head", "face", "arm", "hand", "finger", "leg", "foot", "other",
    ];
}

/// Hand-written for the same reason [`RefusalKind`]'s is: a derived impl rejects a variant it
/// does not know, which would make every group added later a breaking change.
impl<'de> Deserialize<'de> for JointGroup {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct G;

        impl<'de> serde::de::Visitor<'de> for G {
            type Value = JointGroup;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a joint group")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<JointGroup, E> {
                Ok(match v {
                    "torso" => JointGroup::Torso,
                    "head" => JointGroup::Head,
                    "face" => JointGroup::Face,
                    "arm" => JointGroup::Arm,
                    "hand" => JointGroup::Hand,
                    "finger" => JointGroup::Finger,
                    "leg" => JointGroup::Leg,
                    "foot" => JointGroup::Foot,
                    _ => JointGroup::Other,
                })
            }
        }

        d.deserialize_str(G)
    }
}

/// Where one bone sits in the described rig's **rest** pose, in this crate's conventions:
/// right-handed, Y-up, metres, rig space — the skeleton's own object space, with the root
/// wherever the rig's rest pose puts it (`CORE-12`).
///
/// **Head *and* tail, not head and length.** They are the same information plus the bone's
/// direction, and they are exactly what the fitting side already measures: a Blender
/// `armature.data.bones[i]` carries `head`, `tail` and `length` in the armature's own space, so
/// a client compares like with like and reconstructs nothing. [`RestBone::length`] derives the
/// scalar once, here, for the same reason [`CameraView::horizontal_fov`] is derived here: every
/// consumer wants it and two derivations are two chances to disagree. Head alone would not do —
/// a bone's tail is *not* its child's head wherever the chain has a gap (the pelvis-to-thigh
/// step, a detached finger root), so a length read off neighbouring heads is wrong exactly where
/// the rig is interesting.
///
/// **`parent` is an index into the same `joints` list**, not a name and not an index into some
/// canonical 55. A client cannot recover the chains from names: `CORE-10` lets a session's
/// character rename every bone, and `RIG-5`'s profiles renumber what is left. So the index is
/// the describing side's answer about its own list, and `None` is the root rather than "unknown".
///
/// **No rest rotation.** A proportion fit needs spans and lengths, which `head`/`tail` give; an
/// orientation would be the input to a *retarget* rather than a fit, and carrying a quaternion
/// nobody reads is the field this item refuses to add. If a consumer ever needs the rest frame,
/// that is another additive field with its own reason.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RestBone {
    /// The bone's head (its origin) in rig space at rest, metres.
    pub head: Vec3,
    /// The bone's tail (its far end) in rig space at rest, metres.
    pub tail: Vec3,
    /// Index into [`RigDescription::joints`] of this bone's parent, or `None` for the root.
    pub parent: Option<usize>,
}

impl RestBone {
    /// Bone length in metres: the distance from [`RestBone::head`] to [`RestBone::tail`].
    pub fn length(&self) -> f32 {
        crate::math::length(crate::math::sub(self.tail, self.head))
    }
}

/// One joint of a described skeleton.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigJoint {
    /// The bone's name on that skeleton.
    pub name: String,
    /// Which part of the body it belongs to.
    pub group: JointGroup,
    /// Where the bone sits in the rig's rest pose, or `None` from a daemon that predates the
    /// field (`CORE-12`). Additive and `#[serde(default)]`, so an older client skips it and an
    /// older daemon's answer still decodes.
    ///
    /// A daemon either describes the geometry of every joint or of none — see
    /// [`RigDescription::has_rest_geometry`], which is the one question a client needing a fit
    /// asks before trying.
    #[serde(default)]
    pub rest: Option<RestBone>,
}

/// The session's skeleton: the joint names in `PoseFrame.pose.rotations` order, each joint's
/// group, and the face set its weights are ordered by.
///
/// **The length is not a constant.** A rig *profile* omits optional bones — `RIG-5`'s toe-less
/// profile drops `toe_l`/`toe_r`, so the Canonical Rig describes as 55 joints or 53 — and a
/// client that hard-codes either number is wrong for the other. `joints` is the answer; its
/// length is whatever the session's rig carries.
///
/// Each joint also carries its rest geometry where the describing side has it
/// ([`RigJoint::rest`], `CORE-12`), which is what makes a proportion fit possible without a
/// client shipping a copy of the rig it is being told about.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RigDescription {
    /// The skeleton this describes, as `PoseFrame.skeleton_id` spells it.
    pub skeleton_id: String,
    /// Joints in topology order: index `i` is `pose.rotations[i]` and `Curve::Bone(i)`.
    pub joints: Vec<RigJoint>,
    /// The face set `pose.face` is ordered by (e.g. `arkit52`), or `None` for a rig with no face.
    #[serde(default)]
    pub face_set: Option<String>,
}

impl RigDescription {
    /// Whether this description carries rest geometry a fit can use: a non-empty joint list,
    /// every joint of which has a [`RigJoint::rest`].
    ///
    /// Asked once, here, rather than in each consumer, because "can I fit a character to this?"
    /// is the same question for all of them and a per-joint `Option` invites each to answer it
    /// differently. An all-or-nothing answer is also what the describing side promises: a daemon
    /// reads its rest pose from the rig it is describing, so it has every joint's geometry or it
    /// predates the field and has none.
    pub fn has_rest_geometry(&self) -> bool {
        !self.joints.is_empty() && self.joints.iter().all(|j| j.rest.is_some())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub server: String,
    pub protocol: (u16, u16),
    pub sessions: usize,
    pub jobs: usize,
    pub uptime_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionState {
    Idle,
    Capturing,
    /// Source exhausted (end of Take).
    Finished,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session: SessionId,
    pub mode: Mode,
    pub tier: String,
    pub state: SessionState,
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    pub recording: Option<String>,
    /// The output character this session drives, by name — the skeleton id its poses carry —
    /// or `None` for a session whose poses are canonical.
    ///
    /// This is how a client learns whether the target it sent was understood: a daemon that
    /// predates [`SessionOptions::target`] ignores the field (which is what makes it additive)
    /// and reports no character, so "I asked for one and the session has none" is readable
    /// rather than silent. It is [`TargetSpec::name`] either way — a described character and an
    /// inline armature are one character under one name here, because a client that asked for a
    /// character wants to know it got *that* one, not which form it travelled in.
    #[serde(default)]
    pub target: Option<String>,
    /// The simulator this session's poses are aligned on, or `None` for a session that does not
    /// align (`DMN-21`). It is read off the stages the session runs, not off the request, so a
    /// daemon that predates the field — which ignores the request and reports nothing — reads
    /// as "I asked for alignment and the session has none". Not written when `None`, for the
    /// same reason as [`SessionOptions::align`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<AlignSimulator>,
}

/// Summary of a Take header.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeSummary {
    pub path: String,
    pub schema: (u16, u16),
    pub session_id: String,
    pub frames: u64,
    pub duration_s: f64,
    pub topologies: Vec<String>,
    pub source_video: Vec<String>,
}

/// Live budget report (docs/modes.md). GPU figures are `None` when no probe is available.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GovernorStatus {
    pub tier: String,
    /// 0 = full quality; each step is one rung down the quality ladder.
    pub ladder_step: u32,
    pub ladder_label: String,
    pub cpu_util: Option<f32>,
    pub gpu_util: Option<f32>,
    pub vram_bytes: Option<u64>,
    pub frame_time_p50_ms: f32,
    pub frame_time_p99_ms: f32,
    pub latency_p50_ms: f32,
    pub over_budget: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JobOutcome {
    Completed { frames: u64, output: Option<String> },
    Cancelled,
    Failed { error: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Frame {
        session: SessionId,
        frame: Frame,
    },
    Pose {
        /// The session, or the job for [`Command::Bake`].
        source: u64,
        frame: PoseFrame,
    },
    Engine {
        session: SessionId,
        frame: PoseFrame,
    },
    Governor {
        session: SessionId,
        status: GovernorStatus,
    },
    SessionState {
        session: SessionId,
        state: SessionState,
    },
    /// The key set a reduced bake resolved to, sent once per job **before** its first
    /// [`Event::Pose`], in answer to a [`Command::Bake`] that carried `reduce`.
    ///
    /// One entry per curve, each with the frame indices — in the take's own numbering, as
    /// `PoseFrame.frame_index` spells them — that curve has to be keyed on, ascending. A curve
    /// with no entry was not reduced and is keyed on every delivered frame.
    BakeKeys {
        job: JobId,
        keys: Vec<(Curve, Vec<u64>)>,
    },
    Progress {
        job: JobId,
        done: u64,
        total: u64,
    },
    JobFinished {
        job: JobId,
        outcome: JobOutcome,
    },
    /// Physics alignment's figures for one track and one frame (`DMN-21`), sent only to a
    /// subscriber of [`StreamKind::Assist`] — so a client that predates the variant, which
    /// cannot subscribe to that stream, never receives one.
    Assist {
        session: SessionId,
        assist: TrackAssist,
    },
    /// The Physical Body of one track after one frame of alignment (`ADD-2`), sent only to a
    /// subscriber of [`StreamKind::Body`] — so, like [`Event::Assist`], never to a client that
    /// predates the variant.
    Body {
        session: SessionId,
        body: TrackBody,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{decode, encode};

    #[test]
    fn messages_round_trip() {
        let msgs = vec![
            ClientMessage::Hello {
                protocol: PROTOCOL_VERSION,
                client: "test".into(),
            },
            ClientMessage::Request {
                id: 1,
                command: Command::CreateSession(SessionOptions {
                    mode: Mode::Live,
                    tier: None,
                    source: SourceSpec::Take {
                        path: "a.take".into(),
                        realtime: true,
                        looped: false,
                    },
                    engine_rate_hz: Some(60.0),
                    target: Some(
                        TargetCharacter {
                            drop: vec!["upper_chest".into()],
                            proportions: TargetProportions {
                                scale: 1.1,
                                group: [(JointGroup::Arm, 0.9)].into_iter().collect(),
                            },
                            ..TargetCharacter::new("foreign")
                        }
                        .into(),
                    ),
                    align: None,
                }),
            },
            ClientMessage::Request {
                id: 2,
                command: Command::Bake {
                    take: "a".into(),
                    start: None,
                    end: Some(10),
                    step: 2,
                    reduce: Some(ReduceOptions::default()),
                },
            },
        ];
        for m in msgs {
            let back: ClientMessage = decode(&encode(&m).unwrap()).unwrap();
            assert_eq!(back, m);
        }
        let s = ServerMessage::Response {
            id: 3,
            result: Err("nope".into()),
        };
        assert_eq!(decode::<ServerMessage>(&encode(&s).unwrap()).unwrap(), s);
    }
}
