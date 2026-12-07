"""Scene-level settings for the addon's panels, and the addon preferences.

Declarative only: every field here is read by a panel and written by the user. `bpy` is imported
at module level on purpose -- the whole `ui` package is only imported from `register()`.

Two homes, because the SPEC asks for two
----------------------------------------
Everything that belongs to a *scene* -- the target armature, the take, the bake range -- is on
`Scene.mocap`. The **daemon executable** belongs to the installation rather than to the file, so
`addons/blender/SPEC.md` ("Connection") puts it in the addon preferences, and
`MocapPreferences.daemon_path` is it. `daemon_path(context)` resolves the two: the scene field
wins when it is set, so one .blend can point at a build of its own, and the preference is the
default for every other scene.
"""

from __future__ import annotations

import bpy

from .. import client as client_mod
from .. import daemon as daemon_mod
from .. import protocol
from .. import rigmap

__all__ = [
    "MocapBoneMapEntry",
    "MocapSettings",
    "MocapPreferences",
    "ADDON_PACKAGE",
    "preferences",
    "daemon_path",
    "bone_overrides",
    "CLASSES",
]

#: The package the addon is registered under: `mocap_blender` from a checkout on `sys.path`,
#: `bl_ext.<repo>.mocap_blender` once installed as an extension. `AddonPreferences.bl_idname`
#: has to be exactly that, so it is derived rather than spelled.
ADDON_PACKAGE = __package__.rpartition(".")[0]


class MocapBoneMapEntry(bpy.types.PropertyGroup):
    """One row of the bone mapping: a Canonical Rig joint and the bone that drives it.

    Written by `mocap.map_bones` from the automatic match and then edited by the user in the
    conformance panel, which is what makes a non-baseline rig mappable (`rigmap`).
    """

    joint: bpy.props.StringProperty(name="Joint")
    bone: bpy.props.StringProperty(name="Bone")
    #: `auto`, `manual`, `ambiguous` or `missing`, as `rigmap.BoneMap.rows` reports it.
    state: bpy.props.StringProperty(name="State", default="missing")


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
        description=(
            "Daemon executable to launch for this scene; empty uses the addon preference, and "
            "an empty preference means attaching to a daemon started elsewhere"
        ),
        default="",
        subtype="FILE_PATH",
    )
    daemon_args: bpy.props.StringProperty(
        name="Arguments",
        description=(
            "Extra arguments for the launched daemon, split on spaces. The socket path is "
            "always appended as --socket <path>"
        ),
        default="",
    )
    daemon_timeout: bpy.props.FloatProperty(
        name="Start timeout",
        description="How long to wait for the launched daemon to start listening",
        default=daemon_mod.DEFAULT_TIMEOUT,
        min=0.5,
        max=120.0,
    )

    # Camera setup (sources are listed by the external capture system)
    camera_source: bpy.props.StringProperty(name="Source", default="")
    calibration_path: bpy.props.StringProperty(
        name="Calibration",
        description=(
            "Camera calibration written by the external capture system, in mocap-core's "
            "conventions; the addon forwards it with PushCalibration and never estimates it"
        ),
        default="",
        subtype="FILE_PATH",
    )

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
    bone_map: bpy.props.CollectionProperty(type=MocapBoneMapEntry)
    use_bone_map: bpy.props.BoolProperty(
        name="Use the bone map",
        description=(
            "Drive the bones named in the map instead of zipping poses onto pose bones by "
            "index. Off keeps the baseline behaviour, which ADD-6 has yet to decide"
        ),
        default=False,
    )
    show_mapped_joints: bpy.props.BoolProperty(
        name="Show mapped joints",
        description="List every joint in the conformance report, not only the unmapped ones",
        default=False,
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
        name="Scene camera",
        type=bpy.types.Object,
        description=(
            "Scene camera the SPEC wants staging referenced to. The daemon resolves a camera "
            "*name* against the session calibration, so a scene camera does not resolve there "
            "until CORE-6 carries the geometry; its name is sent, and nothing is invented"
        ),
    )
    style_camera_name: bpy.props.StringProperty(
        name="Calibration camera",
        description=(
            "Name of a camera in the pushed calibration. This is the only camera the daemon "
            "can resolve today (DMN-6), and it wins over the scene camera when both are set"
        ),
        default="",
    )
    squash_stretch: bpy.props.BoolProperty(name="Squash and stretch", default=False)

    # Bake
    bake_start: bpy.props.IntProperty(name="Start", default=0, min=0)
    bake_end: bpy.props.IntProperty(name="End", default=0, min=0)
    bake_step: bpy.props.IntProperty(name="Step", default=1, min=1)
    bake_confidence: bpy.props.BoolProperty(
        name="Confidence channel",
        description=(
            "Key the daemon's per-joint confidence as a mocap_confidence custom property on the "
            "armature and its bones, so low-confidence passages are visible in the timeline"
        ),
        default=True,
    )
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


class MocapPreferences(bpy.types.AddonPreferences):
    """Installation-wide settings. `bl_idname` must be the addon's package (`ADDON_PACKAGE`)."""

    bl_idname = ADDON_PACKAGE

    daemon_path: bpy.props.StringProperty(
        name="Daemon executable",
        description=(
            "mocap-daemon binary the addon launches. The daemon is distributed separately, so "
            "this is a path the user points at a build"
        ),
        default="",
        subtype="FILE_PATH",
    )

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, "daemon_path")
        layout.label(text="The daemon is distributed separately from the addon")


def preferences(context):
    """This addon's preferences, or `None` when it is not registered as an addon.

    A checkout registered by calling `register()` -- which is how the headless tests run it --
    has no entry in `context.preferences.addons`, so every caller has to cope with `None`
    rather than assume the preference exists.
    """
    addons = getattr(getattr(context, "preferences", None), "addons", None)
    entry = addons.get(ADDON_PACKAGE) if addons is not None else None
    return getattr(entry, "preferences", None) if entry is not None else None


def daemon_path(context) -> str:
    """The daemon executable to launch: the scene's override, else the addon preference."""
    scene = context.scene.mocap.daemon_path
    if scene:
        return scene
    prefs = preferences(context)
    return getattr(prefs, "daemon_path", "") or ""


def bone_overrides(settings) -> dict:
    """`{joint: bone}` from the editable bone map, skipping the rows nothing was picked for."""
    return {
        entry.joint: entry.bone
        for entry in settings.bone_map
        if entry.bone and entry.joint in rigmap.CANONICAL_INDEX
    }


CLASSES = (MocapBoneMapEntry, MocapSettings, MocapPreferences)


def register_properties() -> None:
    bpy.types.Scene.mocap = bpy.props.PointerProperty(type=MocapSettings)


def unregister_properties() -> None:
    if hasattr(bpy.types.Scene, "mocap"):
        del bpy.types.Scene.mocap
