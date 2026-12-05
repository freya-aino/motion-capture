"""Scene-level settings for the addon's panels.

Declarative only: every field here is read by a panel and written by the user. `bpy` is imported
at module level on purpose -- the whole `ui` package is only imported from `register()`.
"""

from __future__ import annotations

import bpy

from .. import client as client_mod
from .. import protocol

__all__ = ["MocapSettings", "CLASSES"]


class MocapSettings(bpy.types.PropertyGroup):
    """Stored on `Scene.mocap`."""

    # Connection
    socket_path: bpy.props.StringProperty(
        name="Socket",
        description="Unix domain socket of the daemon; empty uses the default path",
        default=client_mod.default_socket_path(),
        subtype="FILE_PATH",
    )
    use_tcp_fallback: bpy.props.BoolProperty(
        name="TCP fallback",
        description="Fall back to TCP loopback when the socket is unavailable",
        default=True,
    )
    tcp_host: bpy.props.StringProperty(name="Host", default="127.0.0.1")
    tcp_port: bpy.props.IntProperty(
        name="Port", default=protocol.DEFAULT_TCP_PORT, min=1, max=65535
    )
    daemon_path: bpy.props.StringProperty(
        name="Daemon",
        description="Daemon executable to launch; empty attaches to a running daemon",
        default="",
        subtype="FILE_PATH",
    )

    # Camera setup (sources are listed by the external capture system)
    camera_source: bpy.props.StringProperty(name="Source", default="")

    # Mode
    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("transfer", "Transfer", "Offline, non-causal; the primary Blender workflow"),
            ("live", "Live", "Real time, budgeted; Blender attaches as a preview client"),
        ],
        default="transfer",
    )
    tier: bpy.props.StringProperty(
        name="Tier",
        description="Model tier for Live; empty lets the budget governor choose",
        default="",
    )
    engine_rate_hz: bpy.props.FloatProperty(name="Engine rate", default=60.0, min=1.0)

    # Takes / import
    take_path: bpy.props.StringProperty(name="Take", default="", subtype="FILE_PATH")
    record_path: bpy.props.StringProperty(name="Record to", default="", subtype="FILE_PATH")
    bvh_path: bpy.props.StringProperty(name="BVH", default="", subtype="FILE_PATH")
    realtime_replay: bpy.props.BoolProperty(name="Realtime", default=False)
    looped_replay: bpy.props.BoolProperty(name="Loop", default=False)

    # Character setup
    target_armature: bpy.props.PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        description="Armature the result is written to",
    )
    face_mesh: bpy.props.PointerProperty(
        name="Face mesh",
        type=bpy.types.Object,
        description="Mesh carrying the ARKit/Faceit shape keys",
    )

    # Style
    style_s: bpy.props.FloatProperty(
        name="s",
        description="Style temperature; 0 is physical realism",
        default=0.0,
        min=0.0,
        max=1.0,
    )
    style_text: bpy.props.StringProperty(name="Prompt", default="")
    style_camera: bpy.props.PointerProperty(
        name="Camera",
        type=bpy.types.Object,
        description="Camera used for camera-referenced staging; defaults to the scene camera",
    )
    squash_stretch: bpy.props.BoolProperty(name="Squash and stretch", default=False)

    # Bake
    bake_start: bpy.props.IntProperty(name="Start", default=0, min=0)
    bake_end: bpy.props.IntProperty(name="End", default=0, min=0)
    bake_step: bpy.props.IntProperty(name="Step", default=1, min=1)
    bake_interpolation: bpy.props.EnumProperty(
        name="Interpolation",
        items=[
            ("BEZIER", "Bezier", ""),
            ("LINEAR", "Linear", ""),
            ("CONSTANT", "Constant", ""),
        ],
        default="BEZIER",
    )

    # Debug overlays
    show_physical_body: bpy.props.BoolProperty(name="Physical Body", default=False)
    show_fused_skeleton: bpy.props.BoolProperty(name="Fused skeleton", default=False)
    show_confidence: bpy.props.BoolProperty(name="Confidence", default=False)


CLASSES = (MocapSettings,)


def register_properties() -> None:
    bpy.types.Scene.mocap = bpy.props.PointerProperty(type=MocapSettings)


def unregister_properties() -> None:
    if hasattr(bpy.types.Scene, "mocap"):
        del bpy.types.Scene.mocap
