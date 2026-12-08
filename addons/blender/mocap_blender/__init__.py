"""Thin Blender addon for the mocap daemon (see addons/blender/SPEC.md).

Pure Python, standard library only, no native code. All computation lives in `mocap-daemon`;
this package manages UI, scene data and the socket connection.

Layout
------
`bpy`-free (and therefore testable under plain CPython):

* `cbor`     -- minimal RFC 8949 codec for the protocol's subset
* `wire`     -- the 4-byte little-endian length framing from `mocap-core/src/wire.rs`
* `protocol` -- the message vocabulary from `mocap-core/src/protocol.rs`
* `client`   -- socket transport, handshake, worker thread and queue
* `convert`  -- the single home of the Y-up/Z-up and unit conversion
* `faceit`   -- ARKit-52 / Faceit shape-key name matching
* `clip`     -- the clip curve set and the four-layer partition, mirroring `mocap-retarget`
* `rigmap`   -- Canonical Rig joint / armature bone name matching, and the conformance report
* `proportions` -- the proportion fit: a character's bones against a described rig's geometry
* `armature` -- the character's own armature, read onto `SessionOptions::target` (`ADD-12`)
* `calibration` -- the capture system's calibration file, as `PushCalibration` carries it
* `daemon`   -- launching the daemon as a subprocess, with bounded waits
* `runtime`  -- the process-wide connection state the UI reads

`bpy`-dependent: the `ui` subpackage, imported lazily from `register()` so the modules above can
be imported and tested without Blender.
"""

from __future__ import annotations

__all__ = ["PROTOCOL_VERSION", "register", "unregister"]

from .protocol import PROTOCOL_VERSION

_registered = None


def register() -> None:
    """Register the UI. Imports `bpy` (through `.ui`) only at this point."""
    global _registered
    from . import ui

    ui.register()
    _registered = ui


def unregister() -> None:
    global _registered
    ui = _registered
    if ui is None:
        from . import ui  # noqa: PLC0415 - unregister may run in a fresh interpreter state
    ui.unregister()
    _registered = None
    from .runtime import runtime

    # A daemon this addon started must not outlive it; `stop_daemon` disconnects first, and
    # does nothing when the connection was to a daemon somebody else started.
    runtime.stop_daemon()
    runtime.disconnect()
