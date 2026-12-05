"""Minimal CBOR (RFC 8949) codec for the daemon protocol subset.

The daemon encodes with `ciborium` through serde (see `crates/mocap-core/src/wire.rs`), which
picked CBOR precisely so this addon can decode it without a native extension. Python's standard
library has no CBOR module, so this is a deliberately small one.

Supported major types
---------------------
* 0 unsigned integer, 1 negative integer  -> ``int``
* 2 byte string (definite length)         -> ``bytes``
* 3 text string (definite length)         -> ``str`` (UTF-8)
* 4 array (definite length)               -> ``list``
* 5 map (definite length)                 -> ``dict``
* 7 simple/float: ``false``/``true``/``null`` and the 16/32/64-bit floats

Deliberately rejected (the protocol never produces them, and guessing would corrupt data):
indefinite-length strings/arrays/maps, tags (major type 6), the ``undefined`` simple value,
any other simple value, and break stops outside an indefinite item.

Encoding choices
----------------
* Integers use the shortest head that fits (RFC 8949 section 4.2.1 "preferred serialization").
* Floats are always written as 64-bit (``0xfb``). Shortening to 16/32 bits is permitted but not
  required; ciborium/serde accepts a wider float for an ``f32`` field, so we keep the encoder
  simple and lossless. Decoding handles all three widths.
* Map keys are written in insertion order. The protocol's readers are serde structs and
  ``BTreeMap``, neither of which depends on key order, so no canonical key sort is applied.
"""

from __future__ import annotations

import math
import struct
from typing import Any

__all__ = ["CborError", "dumps", "loads", "loads_with_tail"]


class CborError(ValueError):
    """Any malformed, truncated or unsupported CBOR input or unencodable value."""


# --------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------


def _head(out: bytearray, major: int, value: int) -> None:
    """Append the shortest initial byte (plus argument) for `major` carrying `value`."""
    base = major << 5
    if value < 0:
        raise CborError(f"internal: negative head argument {value}")
    if value < 24:
        out.append(base | value)
    elif value < 0x100:
        out.append(base | 24)
        out.append(value)
    elif value < 0x10000:
        out.append(base | 25)
        out += struct.pack(">H", value)
    elif value < 0x100000000:
        out.append(base | 26)
        out += struct.pack(">I", value)
    elif value < 0x10000000000000000:
        out.append(base | 27)
        out += struct.pack(">Q", value)
    else:
        raise CborError("integer too large for CBOR (bignums are not supported)")


def _encode(value: Any, out: bytearray, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise CborError(f"nesting deeper than {_MAX_DEPTH} levels")
    # bool before int: bool is a subclass of int.
    if value is None:
        out.append(0xF6)
    elif value is True:
        out.append(0xF5)
    elif value is False:
        out.append(0xF4)
    elif isinstance(value, int):
        if value >= 0:
            _head(out, 0, value)
        else:
            _head(out, 1, -value - 1)
    elif isinstance(value, float):
        out.append(0xFB)
        out += struct.pack(">d", value)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        _head(out, 2, len(raw))
        out += raw
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        _head(out, 3, len(raw))
        out += raw
    elif isinstance(value, (list, tuple)):
        _head(out, 4, len(value))
        for item in value:
            _encode(item, out, depth + 1)
    elif isinstance(value, dict):
        _head(out, 5, len(value))
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise CborError(f"unsupported map key type {type(key).__name__}")
            _encode(key, out, depth + 1)
            _encode(item, out, depth + 1)
    else:
        raise CborError(f"cannot encode {type(value).__name__} as CBOR")


def dumps(value: Any) -> bytes:
    """Encode `value` as a single CBOR data item."""
    out = bytearray()
    _encode(value, out, 0)
    return bytes(out)


# --------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------

_MAX_DEPTH = 128

_MAJOR_NAMES = {
    0: "unsigned integer",
    1: "negative integer",
    2: "byte string",
    3: "text string",
    4: "array",
    5: "map",
    6: "tag",
    7: "simple value or float",
}


class _Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise CborError(
                f"truncated CBOR: wanted {n} byte(s) at offset {self.pos}, "
                f"only {len(self.buf) - self.pos} left"
            )
        chunk = self.buf[self.pos : end]
        self.pos = end
        return chunk

    def byte(self) -> int:
        return self.take(1)[0]


def _argument(r: _Reader, info: int) -> int:
    """Read the head argument for additional-information `info`."""
    if info < 24:
        return info
    if info == 24:
        return r.byte()
    if info == 25:
        return struct.unpack(">H", r.take(2))[0]
    if info == 26:
        return struct.unpack(">I", r.take(4))[0]
    if info == 27:
        return struct.unpack(">Q", r.take(8))[0]
    if info == 31:
        raise CborError("indefinite-length items are not supported")
    raise CborError(f"reserved additional information {info}")


def _float16(bits: int) -> float:
    exp = (bits >> 10) & 0x1F
    mant = bits & 0x3FF
    sign = -1.0 if bits & 0x8000 else 1.0
    if exp == 0:
        value = math.ldexp(mant, -24)
    elif exp == 31:
        value = math.inf if mant == 0 else math.nan
    else:
        value = math.ldexp(mant + 1024, exp - 25)
    return sign * value


def _decode(r: _Reader, depth: int) -> Any:
    if depth > _MAX_DEPTH:
        raise CborError(f"nesting deeper than {_MAX_DEPTH} levels")
    initial = r.byte()
    major, info = initial >> 5, initial & 0x1F

    if major == 0:
        return _argument(r, info)
    if major == 1:
        return -1 - _argument(r, info)
    if major == 2:
        return r.take(_argument(r, info))
    if major == 3:
        raw = r.take(_argument(r, info))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CborError(f"invalid UTF-8 in text string: {exc}") from exc
    if major == 4:
        n = _argument(r, info)
        _check_room(r, n, "array")
        return [_decode(r, depth + 1) for _ in range(n)]
    if major == 5:
        n = _argument(r, info)
        _check_room(r, n * 2, "map")
        out: dict[Any, Any] = {}
        for _ in range(n):
            key = _decode(r, depth + 1)
            if isinstance(key, (bytes, list, dict)):
                raise CborError(f"unsupported map key type {type(key).__name__}")
            out[key] = _decode(r, depth + 1)
        return out
    if major == 6:
        raise CborError("CBOR tags (major type 6) are not supported")

    # major == 7
    if info == 20:
        return False
    if info == 21:
        return True
    if info == 22:
        return None
    if info == 23:
        raise CborError("the CBOR `undefined` value is not supported")
    if info == 25:
        return _float16(struct.unpack(">H", r.take(2))[0])
    if info == 26:
        return struct.unpack(">f", r.take(4))[0]
    if info == 27:
        return struct.unpack(">d", r.take(8))[0]
    if info == 31:
        raise CborError("unexpected CBOR break stop code")
    raise CborError(f"unsupported {_MAJOR_NAMES[7]} with additional information {info}")


def _check_room(r: _Reader, items: int, what: str) -> None:
    """Reject a length that cannot possibly be satisfied, before building a list that big."""
    if items > len(r.buf) - r.pos:
        raise CborError(
            f"truncated CBOR: {what} declares {items} item(s) but only "
            f"{len(r.buf) - r.pos} byte(s) remain"
        )


def loads(data: bytes) -> Any:
    """Decode exactly one CBOR data item, which must span all of `data`."""
    value, tail = loads_with_tail(data)
    if tail:
        raise CborError(f"{len(tail)} trailing byte(s) after the CBOR item")
    return value


def loads_with_tail(data: bytes) -> tuple[Any, bytes]:
    """Decode one CBOR data item and return it with whatever bytes follow it."""
    r = _Reader(bytes(data))
    value = _decode(r, 0)
    return value, r.buf[r.pos :]
