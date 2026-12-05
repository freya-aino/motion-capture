"""Length-prefixed CBOR framing, matching `crates/mocap-core/src/wire.rs`.

Layout of one message: a 4-byte **little-endian** unsigned length, then exactly that many bytes
of CBOR. A length above `MAX_MESSAGE_BYTES` is refused without allocating (same rule as the Rust
`read_raw`), so a corrupt prefix cannot be turned into a huge buffer.

`FrameReader` is the piece that matters for a socket client: TCP and Unix streams hand back
arbitrary chunk boundaries, so bytes are fed in as they arrive and whole frames are popped out.
"""

from __future__ import annotations

import struct
from typing import Any, Iterator

from . import cbor

__all__ = [
    "MAX_MESSAGE_BYTES",
    "WireError",
    "FrameReader",
    "encode_body",
    "decode_body",
    "frame",
    "encode_message",
    "decode_message",
]

#: Must stay equal to `mocap_core::wire::MAX_MESSAGE_BYTES`.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024

_PREFIX = struct.Struct("<I")


class WireError(Exception):
    """Framing or codec failure: a bad length, a truncated frame, or undecodable CBOR."""


def encode_body(message: Any) -> bytes:
    """CBOR-encode one message body (no length prefix)."""
    try:
        return cbor.dumps(message)
    except cbor.CborError as exc:
        raise WireError(f"encode: {exc}") from exc


def decode_body(body: bytes) -> Any:
    """Decode one CBOR message body (no length prefix)."""
    try:
        return cbor.loads(body)
    except cbor.CborError as exc:
        raise WireError(f"decode: {exc}") from exc


def frame(body: bytes) -> bytes:
    """Prefix an already-encoded body with its little-endian length."""
    if len(body) > MAX_MESSAGE_BYTES:
        raise WireError(
            f"message of {len(body)} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit"
        )
    return _PREFIX.pack(len(body)) + body


def encode_message(message: Any) -> bytes:
    """Encode and frame one protocol message, ready to write to the socket."""
    return frame(encode_body(message))


def decode_message(data: bytes) -> Any:
    """Decode exactly one framed message from `data` (which must hold precisely one)."""
    reader = FrameReader()
    reader.feed(data)
    bodies = list(reader.frames())
    if len(bodies) != 1:
        raise WireError(f"expected exactly one framed message, found {len(bodies)}")
    if reader.pending_bytes:
        raise WireError(f"{reader.pending_bytes} trailing byte(s) after the message")
    return decode_body(bodies[0])


class FrameReader:
    """Reassembles length-prefixed frames from arbitrarily chunked stream reads.

    Feed whatever `recv()` returned, then drain complete frames. Incomplete tails are retained
    until the rest arrives, so a frame split across any number of chunks comes back whole.
    """

    __slots__ = ("_buf", "_need")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._need: int | None = None  # body length once the prefix has been read

    @property
    def pending_bytes(self) -> int:
        """Bytes buffered that do not yet form a complete frame."""
        return len(self._buf)

    def feed(self, chunk: bytes) -> None:
        if chunk:
            self._buf += chunk

    def frames(self) -> Iterator[bytes]:
        """Yield every complete message body currently buffered."""
        while True:
            body = self.next_frame()
            if body is None:
                return
            yield body

    def next_frame(self) -> bytes | None:
        """Pop one complete message body, or `None` if more bytes are needed."""
        if self._need is None:
            if len(self._buf) < 4:
                return None
            (length,) = _PREFIX.unpack_from(self._buf, 0)
            if length > MAX_MESSAGE_BYTES:
                # Refuse before reserving anything, and do not try to resynchronise: the stream
                # position is unknowable after a bad prefix.
                raise WireError(
                    f"message of {length} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit"
                )
            del self._buf[:4]
            self._need = length
        if len(self._buf) < self._need:
            return None
        body = bytes(self._buf[: self._need])
        del self._buf[: self._need]
        self._need = None
        return body

    def finish(self) -> None:
        """Assert a clean end of stream: raise if a partial frame is still buffered."""
        if self._need is not None or self._buf:
            have = len(self._buf)
            want = "a length prefix" if self._need is None else f"{self._need} body byte(s)"
            raise WireError(
                f"stream ended mid-message: {have} byte(s) buffered, still waiting for {want}"
            )
