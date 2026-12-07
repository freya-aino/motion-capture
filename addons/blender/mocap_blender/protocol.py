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

#: Machine-readable handshake refusal causes, mirroring `mocap_core::protocol::RefusalKind`.
#: Unit variants arrive externally tagged, i.e. as the bare variant name. A cause this addon
#: does not know, and a daemon predating the field, both read as "Other".
REFUSAL_INCOMPATIBLE_VERSION = "IncompatibleVersion"
REFUSAL_EXPECTED_HELLO = "ExpectedHello"
REFUSAL_OTHER = "Other"

#: Every cause this addon knows, mirroring `RefusalKind::NAMES`.
REFUSAL_KINDS = (REFUSAL_INCOMPATIBLE_VERSION, REFUSAL_EXPECTED_HELLO, REFUSAL_OTHER)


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
    ) -> Any:
        return {"Bake": {"take": take, "start": start, "end": end, "step": int(step)}}

    @staticmethod
    def cancel_job(job: int) -> Any:
        return {"CancelJob": {"job": job}}

    @staticmethod
    def shutdown() -> Any:
        return "Shutdown"
