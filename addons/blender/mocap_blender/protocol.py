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

from typing import Any

__all__ = [
    "PROTOCOL_VERSION",
    "DEFAULT_TCP_PORT",
    "CAPABILITY_BAKE_REDUCE",
    "CAPABILITY_DESCRIBE_RIG",
    "ADDITIVE_CAPABILITIES",
    "CANONICAL_SKELETON",
    "JointGroup",
    "joint_group",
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
    "Mode",
    "SessionState",
    "style",
    "session_options",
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

#: `capability::ADDITIVE`, for a client that mirrors the list.
ADDITIVE_CAPABILITIES = (CAPABILITY_BAKE_REDUCE, CAPABILITY_DESCRIBE_RIG)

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
    ALL = (FRAMES, POSES, ENGINE, GOVERNOR)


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


def joint_group(name: Any) -> str:
    """A wire group name, with anything unknown read as `other`.

    This is `JointGroup`'s hand-written `Deserialize` on the Rust side, which answers its
    catch-all rather than failing, and the reason it is hand-written there is the reason this
    normalises here: a group added to the rig must stay a minor version bump.
    """
    return name if name in JointGroup.ALL else JointGroup.OTHER


class RigDescription:
    """A decoded `Reply::Rig` -- `protocol::RigDescription` (`CORE-8`, `CORE-11`).

    The answer to "which joints does this session's skeleton have, in which order, and which
    part of the body is each one in". It is what lets a client partition a bake into layers
    without mirroring the rig.

    **The length is not a constant.** A rig profile omits optional bones -- `RIG-5`'s toe-less
    profile drops `toe_l`/`toe_r`, and a session's own target character may drop more -- so
    `names` is the answer and nothing here derives a count from `skeleton_id`.
    """

    __slots__ = ("skeleton_id", "names", "groups", "face_set")

    def __init__(self, skeleton_id: str, joints, face_set: str | None = None) -> None:
        pairs = tuple((str(name), joint_group(group)) for name, group in joints)
        self.skeleton_id = skeleton_id
        #: Joint names in `PoseFrame.pose.rotations` order: index `i` is `Curve::Bone(i)`.
        self.names: tuple[str, ...] = tuple(name for name, _ in pairs)
        #: `JointGroup` per joint index, which is all the layer partition needs.
        self.groups: tuple[str, ...] = tuple(group for _, group in pairs)
        #: The face set `pose.face` is ordered by (e.g. `arkit52`), or `None` for a faceless rig.
        self.face_set = face_set

    def __len__(self) -> int:
        return len(self.names)

    @property
    def joints(self) -> tuple[tuple[str, str], ...]:
        """`(name, group)` per joint index."""
        return tuple(zip(self.names, self.groups))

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
        return line

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"RigDescription({self.skeleton_id!r}, {len(self.names)} joints)"


def rig_description(payload: Any) -> RigDescription:
    """Decode `Reply::Rig`'s payload (the `RigDescription` struct) into `RigDescription`."""
    joints = payload.get("joints") or ()
    return RigDescription(
        str(payload.get("skeleton_id", "")),
        [(j.get("name", ""), j.get("group")) for j in joints],
        payload.get("face_set"),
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
) -> Any:
    return {
        "mode": mode,
        "tier": tier,
        "source": source,
        "engine_rate_hz": engine_rate_hz,
    }


def style(
    s: float = 0.0,
    text: str | None = None,
    camera: str | None = None,
    squash_stretch: bool = False,
) -> Any:
    """`protocol::Style`. `s = 0` is physical realism; the daemon validates the range."""
    return {
        "s": float(s),
        "text": text,
        "camera": camera,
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
