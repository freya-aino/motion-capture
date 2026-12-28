"""The daemon message vocabulary, mirroring `crates/mocap-core/src/protocol.rs`.

Everything here is plain data: dicts and lists shaped exactly the way serde encodes the Rust
types, so `wire.encode_message(hello("x"))` produces bytes `ciborium` deserialises into
`ClientMessage::Hello`.

Serde encoding rules this module encodes by hand
-----------------------------------------------
Rust enums are **externally tagged** (no `#[serde(tag = ...)]` anywhere in `protocol.rs`):

* a unit variant is the bare variant name as a text string -- ``Command::Status`` -> ``"Status"``
* a newtype variant is a one-entry map -- ``Command::CreateSession(o)`` -> ``{"CreateSession": o}``
* a struct variant is a one-entry map whose value is the field map --
  ``Command::CloseSession { session }`` -> ``{"CloseSession": {"session": 1}}``

`Mode` and `Space` carry ``#[serde(rename_all = "snake_case")]``, so their variants are
``"transfer"`` / ``"live"`` and ``"world"`` / ``{"image": {...}}``. No other protocol enum is
renamed, so the rest keep their Rust PascalCase spelling.

``Result<Reply, String>`` is serde's own externally-tagged enum: ``{"Ok": <reply>}`` or
``{"Err": "message"}``. Note that ``Reply::Ok`` is itself the string ``"Ok"``, so a successful
empty reply arrives as ``{"Ok": "Ok"}``.

A ``(u16, u16)`` tuple is a two-element CBOR array, and `Quat` is ``#[serde(transparent)]`` over
``[f32; 4]``, so a rotation is a bare four-element array ``[x, y, z, w]``.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = [
    "PROTOCOL_VERSION",
    "DEFAULT_TCP_PORT",
    "CAPABILITY_BAKE_REDUCE",
    "CAPABILITY_DESCRIBE_RIG",
    "CAPABILITY_SESSION_ARMATURE",
    "CAPABILITY_SESSION_ALIGN",
    "CAPABILITY_ALIGN_RAPIER",
    "CAPABILITY_BODY_STREAM",
    "ADDITIVE_CAPABILITIES",
    "CANONICAL_SKELETON",
    "JointGroup",
    "joint_group",
    "RestBone",
    "rest_bone",
    "RigDescription",
    "rig_description",
    "refusal_kind",
    "CLIENT_NAME",
    "compatible",
    "hello",
    "request",
    "push_frame",
    "push_calibration",
    "variant",
    "variant_name",
    "variant_payload",
    "server_message_kind",
    "Commands",
    "StreamKind",
    "AlignSimulator",
    "align_request",
    "BodyShape",
    "body_shape",
    "TrackBody",
    "track_body",
    "Mode",
    "SessionState",
    "style",
    "camera_view",
    "session_options",
    "TARGET_SCHEMA",
    "target_proportions",
    "target_character",
    "ARMATURE_SCHEMA",
    "armature_bone",
    "target_armature",
    "source_push",
    "source_take",
    "source_bvh",
]

#: `mocap_core::protocol::PROTOCOL_VERSION` == `mocap_core::stream::SCHEMA_VERSION`.
PROTOCOL_VERSION = (0, 2)

#: Loopback port the daemon listens on when asked for TCP, mirroring
#: `mocap_daemon::DEFAULT_TCP_PORT`. The daemon publishes this so the addon does not have to
#: guess; keep the two in step.
DEFAULT_TCP_PORT = 9510

#: Handshake capability names for the additive *commands*, mirroring
#: `mocap_core::protocol::capability`. An additive field is ignorable by an older peer and needs
#: no capability; an additive command is not, because a daemon predating it cannot decode the
#: variant at all -- it drops the connection (`DMN-16`) rather than refusing the request. So a
#: client looks for the name in `Welcome.capabilities` *before* sending the command.
CAPABILITY_BAKE_REDUCE = "bake_reduce"
CAPABILITY_DESCRIBE_RIG = "describe_rig"
#: `CORE-13`: `SessionOptions::target` may carry an inline armature instead of a diff against
#: the Canonical Rig. The **first name here gating a payload rather than a command**, and it
#: needs one for the same reason a command does: an older daemon's `target` is a
#: `TargetCharacter` with `deny_unknown_fields`, so an armature's keys make the whole
#: `CreateSession` undecodable rather than quietly creating a canonical session.
CAPABILITY_SESSION_ARMATURE = "session_armature"
#: `DMN-21`: `SessionOptions::align` asks for physics alignment, `SessionInfo::align` reports
#: what a session aligns on, and `StreamKind.ASSIST` carries each frame's figures. Gates the
#: stream: an older daemon cannot decode a `Subscribe` that names it. The request field itself
#: is ignorable, so read `SessionInfo.align` back rather than assuming it was honoured.
CAPABILITY_SESSION_ALIGN = "session_align"
#: The daemon was built with a solver and aligns on `"Rapier"`; without it that is refused.
CAPABILITY_ALIGN_RAPIER = "align_rapier"
#: `ADD-2`: the daemon sends `Event::Body` to a subscriber of `StreamKind.BODY` -- the Physical
#: Body a session's alignment simulates. Gates the stream, for the reason `session_align` gates
#: `Assist`: an older daemon cannot decode a `Subscribe` that names it. It says the daemon *can*
#: send a body, not that a session has one: a session that does not align is refused when it
#: subscribes, in the daemon's own words (`Runtime.body_refusal`).
CAPABILITY_BODY_STREAM = "body_stream"

#: `capability::ADDITIVE`, for a client that mirrors the list.
ADDITIVE_CAPABILITIES = (
    CAPABILITY_BAKE_REDUCE,
    CAPABILITY_DESCRIBE_RIG,
    CAPABILITY_SESSION_ARMATURE,
    CAPABILITY_SESSION_ALIGN,
    CAPABILITY_ALIGN_RAPIER,
    CAPABILITY_BODY_STREAM,
)

#: `mocap_core::topology::CANONICAL_BODY`: the topology id `PoseFrame.skeleton_id` carries for
#: canonical poses, and so the id a client asks `DescribeRig` about when it has read no pose yet.
#:
#: It is a *topology* id, not a joint count to rely on: the daemon answers it with whichever rig
#: the question resolved to, so a session driving a 53-joint character answers this id with 53
#: joints (measured -- see `addons/blender/SPEC.md`, "Asking the daemon for the rig"). Read
#: `len(RigDescription.names)`, never this name.
CANONICAL_SKELETON = "canonical55"

#: Machine-readable handshake refusal causes, mirroring `mocap_core::protocol::RefusalKind`.
#: Unit variants arrive externally tagged, i.e. as the bare variant name. A cause this addon
#: does not know, and a daemon predating the field, both read as "Other".
REFUSAL_INCOMPATIBLE_VERSION = "IncompatibleVersion"
REFUSAL_EXPECTED_HELLO = "ExpectedHello"
#: A message the daemon could not decode. It is the one refusal that carries no request id --
#: the id is inside the bytes that failed to decode -- so it cannot be correlated with a
#: pending request, only reported (`DMN-16`).
REFUSAL_UNDECODABLE = "Undecodable"
REFUSAL_OTHER = "Other"

#: Every cause this addon knows, mirroring `RefusalKind::NAMES`.
REFUSAL_KINDS = (
    REFUSAL_INCOMPATIBLE_VERSION,
    REFUSAL_EXPECTED_HELLO,
    REFUSAL_UNDECODABLE,
    REFUSAL_OTHER,
)


def refusal_kind(payload: Any) -> str:
    """The refusal's cause, defaulting to ``Other`` for an older daemon or an unknown cause."""
    kind = payload.get("kind", REFUSAL_OTHER)
    return kind if isinstance(kind, str) else REFUSAL_OTHER

#: Identifies this client in the handshake and in daemon logs.
CLIENT_NAME = "mocap-blender"


def compatible(ours: tuple[int, int], theirs: tuple[int, int]) -> bool:
    """`mocap_core::stream::compatible`: only the major version has to agree."""
    return ours[0] == theirs[0]


# --------------------------------------------------------------------------------------
# Externally tagged enum helpers
# --------------------------------------------------------------------------------------


def variant(name: str, payload: Any = None) -> Any:
    """Build an externally tagged enum value; `None` means a unit variant."""
    if payload is None:
        return name
    return {name: payload}


def variant_name(value: Any) -> str:
    """Name of an externally tagged enum value, whether unit or not."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value))
    raise ValueError(f"not an externally tagged enum value: {value!r}")


def variant_payload(value: Any) -> Any:
    """Payload of an externally tagged enum value; `None` for a unit variant."""
    if isinstance(value, str):
        return None
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value.values()))
    raise ValueError(f"not an externally tagged enum value: {value!r}")


def server_message_kind(message: Any) -> str:
    """`Welcome` / `Refused` / `Response` / `Event` for a decoded `ServerMessage`."""
    return variant_name(message)


# --------------------------------------------------------------------------------------
# Client messages
# --------------------------------------------------------------------------------------


def hello(client: str = CLIENT_NAME, protocol: tuple[int, int] = PROTOCOL_VERSION) -> Any:
    return {"Hello": {"protocol": [protocol[0], protocol[1]], "client": client}}


def request(request_id: int, command: Any) -> Any:
    return {"Request": {"id": request_id, "command": command}}


def push_frame(session: int, frame: Any) -> Any:
    return {"PushFrame": {"session": session, "frame": frame}}


def push_calibration(session: int, calibration: Any) -> Any:
    return {"PushCalibration": {"session": session, "calibration": calibration}}


# --------------------------------------------------------------------------------------
# Enum name constants (spelled as serde emits them)
# --------------------------------------------------------------------------------------


class StreamKind:
    FRAMES = "Frames"
    POSES = "Poses"
    ENGINE = "Engine"
    GOVERNOR = "Governor"
    #: Gated on `CAPABILITY_SESSION_ALIGN` (`DMN-21`).
    ASSIST = "Assist"
    #: Gated on `CAPABILITY_BODY_STREAM` (`ADD-2`), and refused by a session that does not align.
    BODY = "Body"
    ALL = (FRAMES, POSES, ENGINE, GOVERNOR, ASSIST, BODY)


class AlignSimulator:
    """`protocol::AlignSimulator`: what a session's physics alignment runs on (`DMN-21`).

    Not renamed by serde, so the variants keep their Rust spelling. `KINEMATIC` is the
    dependency-free stand-in every daemon has -- its body cannot fall, so what it shows is the
    body following the reference rather than a measurement of it -- and `RAPIER` is the solver,
    which a daemon has only if it advertises `CAPABILITY_ALIGN_RAPIER` and refuses by name
    otherwise.
    """

    KINEMATIC = "Kinematic"
    RAPIER = "Rapier"
    ALL = (KINEMATIC, RAPIER)


def align_request(simulator: str) -> Any:
    """`protocol::AlignRequest`, for `session_options(align=...)`."""
    return {"simulator": simulator}


class Mode:
    TRANSFER = "transfer"
    LIVE = "live"


class SessionState:
    IDLE = "Idle"
    CAPTURING = "Capturing"
    FINISHED = "Finished"


class JointGroup:
    """`protocol::JointGroup`, which is `#[serde(rename_all = "snake_case")]`.

    The vocabulary `mocap-rig`'s own rig description files spell, so a client that reads both
    sees one set of names. `OTHER` is the catch-all *and* the `Default`, for the same reason
    `RefusalKind::Other` is: a group added to the rig later has to be skippable by a client that
    has never heard of it. A joint that reads as `OTHER` is one this client cannot place in a
    layer, so it says so rather than guessing (`RigDescription.unplaceable`).
    """

    TORSO = "torso"
    HEAD = "head"
    FACE = "face"
    ARM = "arm"
    HAND = "hand"
    FINGER = "finger"
    LEG = "leg"
    FOOT = "foot"
    OTHER = "other"

    #: `JointGroup::NAMES`, in the Rust enum's order.
    ALL = (TORSO, HEAD, FACE, ARM, HAND, FINGER, LEG, FOOT, OTHER)

    #: The groups a `TargetProportions.group` ratio may be keyed by: `ALL` without `OTHER`.
    #:
    #: It is the protocol's own bound, not this client's preference:
    #: `mocap_retarget::target::proportions` looks every key up in `mocap_rig::rig::Group`,
    #: which has the same eight variants and no catch-all, and refuses a key it cannot find
    #: with "proportions.group: 'other' is not a bone group of this rig". So a fit that keyed a
    #: ratio by `OTHER` would not be a weaker fit, it would be a refused session.
    PROPORTION = (TORSO, HEAD, FACE, ARM, HAND, FINGER, LEG, FOOT)


def joint_group(name: Any) -> str:
    """A wire group name, with anything unknown read as `other`.

    This is `JointGroup`'s hand-written `Deserialize` on the Rust side, which answers its
    catch-all rather than failing, and the reason it is hand-written there is the reason this
    normalises here: a group added to the rig must stay a minor version bump.
    """
    return name if name in JointGroup.ALL else JointGroup.OTHER


class RestBone:
    """A decoded `protocol::RestBone` (`CORE-12`): one joint's rest geometry.

    `head` and `tail` are in **rig space -- right-handed, Y-up, metres** (mocap-core's
    conventions), so a Blender caller converts with `convert` before comparing a position with
    one of these. A *length* needs no conversion: the axis map is a rotation and a rotation
    preserves lengths, so only `convert`'s unit scale enters a length comparison.

    `parent` is an index into the same `RigDescription.joints` list -- not a name, and not an
    index into some canonical 55 -- and `None` is the **root**, not "unknown". A description
    that carries no geometry at all carries `rest = None` per joint instead, which is the
    question `RigDescription.has_rest_geometry` answers once.
    """

    __slots__ = ("head", "tail", "parent")

    def __init__(self, head, tail, parent: int | None = None) -> None:
        self.head: tuple[float, float, float] = tuple(float(c) for c in head)  # type: ignore[assignment]
        self.tail: tuple[float, float, float] = tuple(float(c) for c in tail)  # type: ignore[assignment]
        self.parent = None if parent is None else int(parent)

    def length(self) -> float:
        """`RestBone::length`: the distance from `head` to `tail`, in metres.

        Derived here, once, for the reason the Rust side derives it there: every consumer wants
        the same scalar and two derivations are two chances to disagree. It is **not** the
        distance to a child's head -- a bone's tail is not its child's head wherever the chain
        has a gap, so a length read off neighbouring heads is wrong exactly where a rig is
        interesting.
        """
        return math.sqrt(sum((t - h) ** 2 for h, t in zip(self.head, self.tail)))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, RestBone):
            return NotImplemented
        return (self.head, self.tail, self.parent) == (other.head, other.tail, other.parent)

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"RestBone(head={self.head}, tail={self.tail}, parent={self.parent})"


def rest_bone(payload: Any) -> RestBone | None:
    """Decode a `RigJoint.rest` value: a `RestBone`, or `None` from a daemon predating it.

    A payload missing `head` or `tail` is read as **no geometry** rather than as a bone at the
    origin: zeros are a position, and a fit to them would silently be a fit to nothing.
    """
    if not isinstance(payload, dict):
        return None
    head, tail = payload.get("head"), payload.get("tail")
    if head is None or tail is None:
        return None
    return RestBone(head, tail, payload.get("parent"))


class RigDescription:
    """A decoded `Reply::Rig` -- `protocol::RigDescription` (`CORE-8`, `CORE-11`, `CORE-12`).

    The answer to "which joints does this session's skeleton have, in which order, and which
    part of the body is each one in". It is what lets a client partition a bake into layers
    without mirroring the rig.

    **The length is not a constant.** A rig profile omits optional bones -- `RIG-5`'s toe-less
    profile drops `toe_l`/`toe_r`, and a session's own target character may drop more -- so
    `names` is the answer and nothing here derives a count from `skeleton_id`.

    Each joint may also carry its **rest geometry** (`rest`, `CORE-12`), which is what makes a
    proportion fit possible without the addon shipping a copy of the rig it is told about; see
    `proportions`. `has_rest_geometry` is the one question a fit asks first.
    """

    __slots__ = ("skeleton_id", "names", "groups", "rest", "face_set")

    def __init__(self, skeleton_id: str, joints, face_set: str | None = None) -> None:
        rows = tuple(
            (str(joint[0]), joint_group(joint[1]), joint[2] if len(joint) > 2 else None)
            for joint in joints
        )
        self.skeleton_id = skeleton_id
        #: Joint names in `PoseFrame.pose.rotations` order: index `i` is `Curve::Bone(i)`.
        self.names: tuple[str, ...] = tuple(name for name, _g, _r in rows)
        #: `JointGroup` per joint index, which is all the layer partition needs.
        self.groups: tuple[str, ...] = tuple(group for _n, group, _r in rows)
        #: `RestBone` per joint index, or `None` for a joint with no geometry -- which a daemon
        #: predating `CORE-12` answers for every joint. Never a `RestBone` of zeros: see
        #: `rest_bone`.
        self.rest: tuple[RestBone | None, ...] = tuple(bone for _n, _g, bone in rows)
        #: The face set `pose.face` is ordered by (e.g. `arkit52`), or `None` for a faceless rig.
        self.face_set = face_set

    def __len__(self) -> int:
        return len(self.names)

    @property
    def joints(self) -> tuple[tuple[str, str], ...]:
        """`(name, group)` per joint index."""
        return tuple(zip(self.names, self.groups))

    def has_rest_geometry(self) -> bool:
        """`RigDescription::has_rest_geometry`: can anything be fitted to this description?

        A non-empty joint list, every joint of which carries a `RestBone`. Asked once, here,
        rather than per joint in each consumer, because "can I fit a character to this?" is the
        same question for all of them and a per-joint `None` invites each to answer it
        differently. It is also what the describing side promises: a daemon reads its rest pose
        from the rig it is describing, so it has every joint's geometry or it predates the field
        and has none. An addon that cannot answer *yes* **declines to fit** rather than fitting
        to zeros.
        """
        return bool(self.rest) and all(bone is not None for bone in self.rest)

    def bone(self, index: int) -> RestBone:
        """The `RestBone` at `index`, which `has_rest_geometry` is the promise of.

        It exists so a consumer asks "can I fit?" once and then reads geometry without an
        `Option` at every joint. A joint with none raises, because a caller that asked the
        question first cannot reach this and one that did not has a bug rather than a rig
        without that bone.
        """
        rest = self.rest[index]
        if rest is None:
            raise ValueError(
                f"joint {index} ({self.names[index]!r}) of {self.skeleton_id!r} has no rest "
                f"geometry; ask has_rest_geometry() first"
            )
        return rest

    def parent_name(self, index: int) -> str | None:
        """The name of `index`'s parent joint, or `None` for the root.

        The lookup is here because `RestBone.parent` indexes *this* description's `joints`, so
        resolving it anywhere else means carrying the list along with the index.
        """
        parent = self.bone(index).parent
        return None if parent is None else self.names[parent]

    @property
    def unplaceable(self) -> tuple[int, ...]:
        """Indices whose group this client does not know, so cannot place in a layer."""
        return tuple(i for i, g in enumerate(self.groups) if g == JointGroup.OTHER)

    def summary(self) -> str:
        """One line for the Bake panel."""
        face = self.face_set or "no face"
        line = f"{self.skeleton_id}: {len(self.names)} joints, {face}"
        unplaceable = self.unplaceable
        if unplaceable:
            line += f", {len(unplaceable)} joint(s) in a group this addon does not know"
        if not self.has_rest_geometry():
            line += ", no rest geometry"
        return line

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"RigDescription({self.skeleton_id!r}, {len(self.names)} joints)"


def rig_description(payload: Any) -> RigDescription:
    """Decode `Reply::Rig`'s payload (the `RigDescription` struct) into `RigDescription`."""
    joints = payload.get("joints") or ()
    return RigDescription(
        str(payload.get("skeleton_id", "")),
        [(j.get("name", ""), j.get("group"), rest_bone(j.get("rest"))) for j in joints],
        payload.get("face_set"),
    )


class BodyShape:
    """One link's collision shape, as `protocol::BodyShape` poses it in world space (`ADD-2`).

    **mocap-core's conventions -- right-handed, Y-up, metres** -- so a Blender caller converts
    with `convert` before drawing; `ui/overlay.py` is the caller that does.

    `kind` is the variant's own name and decides which fields mean something:

    * `CAPSULE` -- a cylinder from `a` to `b` capped with spheres of `radius`;
    * `BOX` -- at `centre`, its axes the columns of `rotation` (`[x, y, z, w]`), with half
      extents `half` along them;
    * `SPHERE` -- at `centre`, of `radius`.

    Everything is already resolved by the daemon: nothing here knows that a capsule spans a
    bone or that a box sits on a link's centre of mass, which are `mocap-physics`' rules and
    would be a second copy of them (`ADD-8`'s lesson, applied to the body).
    """

    CAPSULE = "Capsule"
    BOX = "Box"
    SPHERE = "Sphere"
    KINDS = (CAPSULE, BOX, SPHERE)

    __slots__ = ("kind", "a", "b", "centre", "rotation", "half", "radius")

    def __init__(
        self,
        kind: str,
        a=None,
        b=None,
        centre=None,
        rotation=None,
        half=None,
        radius: float = 0.0,
    ) -> None:
        def floats(value):
            return None if value is None else tuple(float(c) for c in value)

        self.kind = kind
        self.a = floats(a)
        self.b = floats(b)
        self.centre = floats(centre)
        self.rotation = floats(rotation)
        self.half = floats(half)
        self.radius = float(radius)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, BodyShape):
            return NotImplemented
        return all(getattr(self, f) == getattr(other, f) for f in self.__slots__)

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        fields = ", ".join(
            f"{f}={getattr(self, f)}"
            for f in self.__slots__[1:]
            if getattr(self, f) not in (None, 0.0)
        )
        return f"BodyShape({self.kind}, {fields})"


def _vector(value: Any, length: int) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == length


def body_shape(payload: Any) -> BodyShape | None:
    """Decode one `protocol::BodyShape`, or `None` for one this addon cannot read.

    `None` -- for a variant this addon has never heard of, or one missing a field it needs --
    is **counted by the caller, never drawn as something else**: `TrackBody.unreadable` is that
    count and the Debug panel reports it, because a body drawn with a link silently missing
    reads as a body that has no such link. The Rust side refuses an unknown shape outright
    (which is why adding one needs a capability); this is the same refusal, made per link so
    the links that *were* read are still drawn.
    """
    if not isinstance(payload, dict) or len(payload) != 1:
        return None
    kind, body = next(iter(payload.items()))
    if not isinstance(body, dict):
        return None
    radius = body.get("radius")
    if kind == BodyShape.CAPSULE:
        a, b = body.get("a"), body.get("b")
        if _vector(a, 3) and _vector(b, 3) and radius is not None:
            return BodyShape(kind, a=a, b=b, radius=radius)
    elif kind == BodyShape.BOX:
        centre, rotation, half = body.get("centre"), body.get("rotation"), body.get("half")
        if _vector(centre, 3) and _vector(rotation, 4) and _vector(half, 3):
            return BodyShape(kind, centre=centre, rotation=rotation, half=half)
    elif kind == BodyShape.SPHERE:
        centre = body.get("centre")
        if _vector(centre, 3) and radius is not None:
            return BodyShape(kind, centre=centre, radius=radius)
    return None


class TrackBody:
    """A decoded `protocol::TrackBody`: one track's Physical Body after one frame (`ADD-2`).

    The body **the simulation holds**, which is not the pose the session publishes: the pose
    goes on through post-processing and retarget-out onto the session's character, while this
    stays the canonical body where the solver left it. So it is drawn in the session's world
    frame and is not expected to sit exactly on the character.

    * `links` -- one `BodyShape` per rigid link that could be read, in the body's own order;
    * `pads` -- `(centre, radius)` per contact pad (the heel of a foot), world space;
    * `contacts` -- `(position, normal, force)` per ground contact after the frame;
    * `unreadable` -- how many links arrived in a shape this addon cannot read.
    """

    __slots__ = (
        "track_id",
        "frame_index",
        "timestamp",
        "links",
        "pads",
        "contacts",
        "unreadable",
    )

    def __init__(
        self,
        track_id: int,
        frame_index: int,
        timestamp: float,
        links=(),
        pads=(),
        contacts=(),
        unreadable: int = 0,
    ) -> None:
        self.track_id = int(track_id)
        self.frame_index = int(frame_index)
        self.timestamp = float(timestamp)
        self.links: tuple[BodyShape, ...] = tuple(links)
        self.pads: tuple[tuple, ...] = tuple(pads)
        self.contacts: tuple[tuple, ...] = tuple(contacts)
        self.unreadable = int(unreadable)

    def summary(self) -> str:
        """One line for the Debug panel: what this body is made of."""
        line = f"track {self.track_id}: {len(self.links)} link(s)"
        if self.pads:
            line += f", {len(self.pads)} pad(s)"
        line += f", {len(self.contacts)} contact(s)"
        if self.unreadable:
            line += f", {self.unreadable} link(s) in a shape this addon cannot read"
        return line

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"TrackBody({self.summary()}, frame {self.frame_index})"


def track_body(payload: Any) -> TrackBody | None:
    """Decode `Event::Body`'s `body` (the `TrackBody` struct), or `None` if it is not one.

    Converts nothing: the positions stay in mocap-core's axes and metres, exactly as
    `rig_description` leaves a `RestBone`. A pad or a contact missing its position is dropped
    rather than placed at the origin -- zeros are a position.
    """
    if not isinstance(payload, dict) or "links" not in payload:
        return None
    links = []
    unreadable = 0
    for raw in payload.get("links") or ():
        shape = body_shape(raw)
        if shape is None:
            unreadable += 1
        else:
            links.append(shape)
    pads = [
        (tuple(float(c) for c in pad["centre"]), float(pad.get("radius", 0.0)))
        for pad in payload.get("pads") or ()
        if isinstance(pad, dict) and _vector(pad.get("centre"), 3)
    ]
    contacts = [
        (
            tuple(float(c) for c in contact["position"]),
            tuple(float(c) for c in contact["normal"]),
            float(contact.get("force", 0.0)),
        )
        for contact in payload.get("contacts") or ()
        if isinstance(contact, dict)
        and _vector(contact.get("position"), 3)
        and _vector(contact.get("normal"), 3)
    ]
    return TrackBody(
        payload.get("track_id", 0),
        payload.get("frame_index", 0),
        payload.get("timestamp", 0.0),
        links,
        pads,
        contacts,
        unreadable,
    )


# --------------------------------------------------------------------------------------
# Payload builders
# --------------------------------------------------------------------------------------


def source_push() -> Any:
    return "Push"


def source_take(path: str, realtime: bool = False, looped: bool = False) -> Any:
    return {"Take": {"path": path, "realtime": realtime, "looped": looped}}


def source_bvh(path: str, realtime: bool = False) -> Any:
    return {"Bvh": {"path": path, "realtime": realtime}}


def session_options(
    mode: str,
    source: Any,
    tier: str | None = None,
    engine_rate_hz: float | None = None,
    target: Any = None,
    align: Any = None,
) -> Any:
    """`protocol::SessionOptions`. `target` is `target_character(...)` or `None` (`CORE-10`).

    `None` means the session's poses stay canonical, which is also what a daemon predating the
    field does with it: `#[serde(default)] Option<TargetCharacter>`, so the key is ignorable and
    carrying it is a minor bump.

    `align` is `align_request(...)` or `None` (`DMN-21`): physics alignment for this session,
    which is what gives it a Physical Body to stream (`ADD-2`). **The key is left out when there
    is no request**, unlike every other optional field here, because that is what the Rust type
    does -- `#[serde(skip_serializing_if = "Option::is_none")]` -- so a session that asks for no
    alignment is byte for byte the message it was before the field existed, which the golden
    vectors in `tests/test_protocol.py` hold.
    """
    options = {
        "mode": mode,
        "tier": tier,
        "source": source,
        "engine_rate_hz": engine_rate_hz,
        "target": target,
    }
    if align is not None:
        options["align"] = align
    return options


#: `protocol::TARGET_SCHEMA`: the schema a `target_character` description is at.
#:
#: The description is versioned by this number rather than by the protocol's minor rule, so a
#: description a build does not understand is refused whole instead of half-applied. Sending the
#: wrong one is therefore a refusal and not a silent partial character.
TARGET_SCHEMA = 1


def target_proportions(scale: float = 1.0, group=None) -> Any:
    """`protocol::TargetProportions`: segment ratios against the Canonical Rig, 1 = unchanged.

    `group` is `{JointGroup: ratio}` and may only name a group out of
    `JointGroup.PROPORTION` -- see that constant for why `other` is a refusal rather than a
    weaker fit. `proportions.fit` is what computes the ratios; this only spells them.
    """
    return {"scale": float(scale), "group": {g: float(v) for g, v in (group or {}).items()}}


def target_character(
    name: str,
    proportions: Any = None,
    drop=(),
    insert=(),
    names=None,
    mapping=None,
) -> Any:
    """`protocol::TargetCharacter`: the session's output character as a diff against canonical.

    `name` becomes the skeleton id of the session's poses. Every other field is a difference
    from the Canonical Rig and defaults to "no difference".

    **Every field is spelled, including the empty ones**, because `TargetCharacter` is
    `#[serde(deny_unknown_fields)]` on the Rust side: a description is refused whole rather
    than half-applied, so a key this builder gets wrong is a refused session with a reason
    rather than a character silently missing a difference. That same attribute is why the field
    set here is exactly the Rust struct's seven and not one more.
    """
    return {
        "schema": TARGET_SCHEMA,
        "name": name,
        "drop": list(drop),
        "insert": list(insert),
        "proportions": target_proportions() if proportions is None else proportions,
        "names": dict(names or {}),
        "mapping": dict(mapping or {}),
    }


#: `protocol::ARMATURE_SCHEMA`: the schema a `target_armature` payload is at (`CORE-13`).
#:
#: Read the way `TARGET_SCHEMA` is and kept separate from it, because they version two field
#: sets: an armature a build cannot read is refused whole rather than half-imported. The two
#: happen to be 1 at the same time and nothing may assume they move together.
ARMATURE_SCHEMA = 1


def armature_bone(
    name: str,
    rest_head,
    rest_rotation,
    length: float,
    parent: int | None = None,
    like: str | None = None,
) -> Any:
    """`protocol::ArmatureBone`: one bone of an armature sent inline (`CORE-13`).

    **In mocap-core's conventions** -- right-handed, Y-up, metres, `[x, y, z, w]` -- so a
    Blender caller converts first; `armature.read` is the caller that does, and this builder
    converts nothing, exactly as `camera_view` and `target_character` do not.

    `rest_rotation` is the bone's **frame**, local +Y along the bone, and the field exists
    because `tail - head` cannot express roll (`CORE-13`); `length` is beside it rather than a
    tail for that reason. `parent` is an index into the same bone list and must come *before*
    this bone; `None` is the single root, not "unknown".

    `like` names the **canonical** bone this one takes its per-bone parameters from -- group,
    limits, rotation order, optionality -- and is a hint from whoever read the armature, not an
    identity claim and not a mapping (`IO-6`). `None` inherits them from the nearest templated
    ancestor.

    **Every field is spelled, including the empty ones**, for the reason `target_character`
    spells its seven: `ArmatureBone` is `#[serde(deny_unknown_fields)]`, so a key this builder
    gets wrong is a refused session naming that key rather than a bone silently missing a
    difference.
    """
    return {
        "name": str(name),
        "parent": None if parent is None else int(parent),
        "rest_head": [float(c) for c in rest_head],
        "rest_rotation": [float(c) for c in rest_rotation],
        "length": float(length),
        "like": None if like is None else str(like),
    }


def target_armature(name: str, source: str, bones=()) -> Any:
    """`protocol::TargetArmature`: the session's output character as a whole armature.

    The second form `SessionOptions::target` takes (`CORE-13`), and the one a character the
    Canonical Rig diff cannot express needs: `target_character` states differences, this states
    the bones. `name` becomes the skeleton id of the session's poses either way.

    `source` is provenance for the receiver -- a file name and a format -- not a path the daemon
    opens: the armature travels inline precisely because nothing else in this protocol assumes
    a shared filesystem.

    `bones` is `armature_bone(...)` values, **root first, every parent before its children**.
    The ordering is the wire's requirement, not this builder's taste, and `armature.order` is
    where it is produced; nothing is sorted here, so a caller that hands over a scrambled list
    is refused by the daemon rather than silently reordered into a different hierarchy.

    **Gated on `CAPABILITY_SESSION_ARMATURE`.** An older daemon's `target` is a
    `TargetCharacter` with `deny_unknown_fields`, so `bones` and `source` do not make it a
    canonical session, they make the whole `CreateSession` undecodable. Ask `supports()` first.
    """
    return {
        "schema": ARMATURE_SCHEMA,
        "name": str(name),
        "source": str(source),
        "bones": list(bones),
    }


def camera_view(
    position,
    target,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> Any:
    """`protocol::CameraView` (`CORE-6`): the staging camera's own geometry.

    **In mocap-core's conventions** -- right-handed, Y-up, metres -- so a Blender caller
    converts with `convert` first; this builder converts nothing, exactly as `calibration` does
    not, because a value already in the daemon's frame must not be converted twice.

    `target` is a look-at *point*, not a direction: the view direction is `target - position`
    and is undefined when the two coincide. `sensor_width_mm` is the **horizontal** fit, which
    is what `CameraView::horizontal_fov` reads -- a vertically fitted camera's horizontal
    dimension, not whatever Blender calls `sensor_width`.
    """
    return {
        "position": [float(c) for c in position],
        "target": [float(c) for c in target],
        "focal_length_mm": float(focal_length_mm),
        "sensor_width_mm": float(sensor_width_mm),
    }


def style(
    s: float = 0.0,
    text: str | None = None,
    camera: str | None = None,
    squash_stretch: bool = False,
    view: Any = None,
) -> Any:
    """`protocol::Style`. `s = 0` is physical realism; the daemon validates the range.

    `camera` is a *name*, resolved against the session's pushed `Calibration` (`DMN-6`), and
    `view` is `camera_view(...)` -- geometry for a camera that is in no calibration, which is
    what a client's own scene camera is (`CORE-6`, `ADD-11`). The daemon **prefers the
    geometry** when both arrive (`DMN-14`), so a caller that means the named camera sends no
    view; `camera` then stays the name to show a user.
    """
    return {
        "s": float(s),
        "text": text,
        "camera": camera,
        "view": view,
        "squash_stretch": bool(squash_stretch),
    }


class Commands:
    """Constructors for `protocol::Command`, one per Rust variant."""

    @staticmethod
    def status() -> Any:
        return "Status"

    @staticmethod
    def list_sessions() -> Any:
        return "ListSessions"

    @staticmethod
    def create_session(options: Any) -> Any:
        return {"CreateSession": options}

    @staticmethod
    def close_session(session: int) -> Any:
        return {"CloseSession": {"session": session}}

    @staticmethod
    def start_capture(session: int) -> Any:
        return {"StartCapture": {"session": session}}

    @staticmethod
    def stop_capture(session: int) -> Any:
        return {"StopCapture": {"session": session}}

    @staticmethod
    def start_recording(session: int, path: str) -> Any:
        return {"StartRecording": {"session": session, "path": path}}

    @staticmethod
    def stop_recording(session: int) -> Any:
        return {"StopRecording": {"session": session}}

    @staticmethod
    def subscribe(session: int, streams: list[str]) -> Any:
        return {"Subscribe": {"session": session, "streams": list(streams)}}

    @staticmethod
    def unsubscribe(session: int) -> Any:
        return {"Unsubscribe": {"session": session}}

    @staticmethod
    def set_style(session: int, style_value: Any) -> Any:
        return {"SetStyle": {"session": session, "style": style_value}}

    @staticmethod
    def load_take(path: str) -> Any:
        return {"LoadTake": {"path": path}}

    @staticmethod
    def retarget(take: str, output: str, track_id: int | None = None) -> Any:
        return {"Retarget": {"take": take, "output": output, "track_id": track_id}}

    @staticmethod
    def bake(
        take: str,
        start: int | None = None,
        end: int | None = None,
        step: int = 1,
        reduce: Any = None,
    ) -> Any:
        """`Command::Bake`. `reduce` is `clip.reduce_options()` or `None` (`ADD-3`).

        **Gated on `CAPABILITY_BAKE_REDUCE`** -- but only in the sense that asking a daemon
        which does not advertise it buys nothing: `reduce` is an additive *field*, not a
        command, so a daemon that predates it decodes the rest of the message and ignores the
        key (serde skips unknown fields), and one that has the field but not the capability
        bakes dense. Either way the poses arrive dense and the bake is correct; what a client
        must not do is *assume* the key set is coming, because then it keys nothing. So the
        field is only sent when the handshake advertised the name, and the writer treats a
        missing key set as "key every frame" rather than as an error.

        The key is sent as null when there is no reduction, like every other optional field
        here -- `test_protocol.py`'s golden vectors carry both spellings, from `ciborium`.
        """
        return {
            "Bake": {
                "take": take,
                "start": start,
                "end": end,
                "step": int(step),
                "reduce": reduce,
            }
        }

    @staticmethod
    def describe_rig(skeleton_id: str, session: int | None = None) -> Any:
        """`Command::DescribeRig` -- answered with `Reply::Rig` (`CORE-8`, `CORE-11`).

        **Gated on `CAPABILITY_DESCRIBE_RIG`**: this is an additive *command*, so a daemon that
        predates it cannot decode the variant and drops the connection (`DMN-16`) rather than
        refusing the request. Ask only a daemon whose `Welcome` advertised it --
        `DaemonClient.describe_rig` is the gated path.

        `session` names whose skeleton to describe: `None` is the daemon's own rig, an id is
        that session's own target character, which is the case `CORE-11` exists for. The field
        is `#[serde(default)] Option<SessionId>` on the Rust side, so **omitting the key and
        sending an explicit null are the same thing on the wire** -- both decode to `None`, and
        serde ignores the key for a daemon that has `DescribeRig` but not the field. The null is
        sent rather than the key dropped, because that is what every other optional field in
        this module does (`style`, `session_options`, `bake`) and what the golden vectors in
        `tests/test_protocol.py` tie to `ciborium`; `tests/test_daemon_launch.py` asserts the
        real daemon answers both spellings identically.

        `skeleton_id` travels even when `session` does, and is echoed in the reply: a client
        asking an *older* daemon about its character names a skeleton that daemon does not hold
        and is refused, rather than handed the canonical rig under its character's name.
        """
        return {"DescribeRig": {"skeleton_id": skeleton_id, "session": session}}

    @staticmethod
    def cancel_job(job: int) -> Any:
        return {"CancelJob": {"job": job}}

    @staticmethod
    def shutdown() -> Any:
        return "Shutdown"
