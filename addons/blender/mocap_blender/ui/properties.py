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

from .. import armature as armature_mod
from .. import client as client_mod
from .. import daemon as daemon_mod
from .. import proportions as proportions_mod
from .. import protocol
from .. import rigmap
from ..runtime import runtime
from . import bake

__all__ = [
    "MocapBoneMapEntry",
    "MocapDeformChannel",
    "MocapSettings",
    "MocapPreferences",
    "ADDON_PACKAGE",
    "preferences",
    "daemon_path",
    "bone_overrides",
    "bone_names",
    "channel_targets",
    "proportion_fit",
    "scene_armature",
    "session_target",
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


class MocapDeformChannel(bpy.types.PropertyGroup):
    """One row of the **deformation-channel declaration** (`ADD-2`).

    `addons/blender/SPEC.md`, "Data mapping", puts this in character setup: a deformation
    channel is mapped onto a shape key, a custom property or **bone scale**, and bone scale is
    the one that cannot be guessed -- it names a bone of *this* armature, which only the user
    knows. So the declaration is a collection the user fills, one row per channel the stream
    has actually carried (`mocap.declare_channels`), and `target` defaults to `auto`: exactly
    what the bake did before the declaration existed, named rather than implied.
    """

    #: The channel's name as `PoseFrame.pose.channels` spells it (`stretch_torso`, ...).
    channel: bpy.props.StringProperty(name="Channel")
    target: bpy.props.EnumProperty(
        name="Target",
        description="What this channel drives on the character",
        items=[
            (
                "auto",
                "Automatic",
                (
                    "A shape key of the channel's own name where the character has one, else "
                    "a mocap_<channel> custom property on the armature"
                ),
            ),
            (bake.KIND_KEY, "Shape key", "A shape key on the face mesh, named below"),
            (
                bake.KIND_PROP,
                "Custom property",
                "A mocap_<channel> custom property on the armature, for a driver to read",
            ),
            (
                bake.KIND_SCALE,
                "Bone scale",
                "The scale of a pose bone, as mocap-rig's deformation layer defines it",
            ),
        ],
        default="auto",
    )
    #: The shape key `target == "key"` writes to; empty means the channel's own name.
    shape_key: bpy.props.StringProperty(name="Shape key")
    #: The pose bone `target == "scale"` scales. A row with none is incomplete and behaves as
    #: `auto` rather than silently scaling nothing.
    bone: bpy.props.StringProperty(name="Bone")
    mode: bpy.props.EnumProperty(
        name="Mode",
        description=(
            "How the value scales the bone, mirroring mocap-rig's ChannelKind: axial preserves "
            "volume (1+v along the bone, 1/sqrt(1+v) across it), limb stretches only along it"
        ),
        items=[
            (bake.MODE_AXIAL, "Axial", "Volume-preserving squash and stretch"),
            (bake.MODE_LIMB, "Limb", "Stretch along the bone only"),
        ],
        default=bake.MODE_AXIAL,
    )


def _sync_overlays(_self, context) -> None:
    """Add or remove the viewport draw handlers when a Debug toggle changes.

    Imported here rather than at module level because `overlay` reads these settings: the
    update callback is the one direction that would close the cycle. Called from the property
    rather than from a panel's `draw`, because a `draw` decides nothing (`panels`).
    """
    from . import overlay

    settings = context.scene.mocap if context.scene is not None else None
    overlay.sync(settings)
    # The fused skeleton is the one overlay whose data has to be *asked* for: `Event::Frame` is
    # the Perception Stream, which a session sends only to a subscriber.
    if settings is not None and settings.show_fused_skeleton:
        overlay.request_streams()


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
    send_proportions: bpy.props.BoolProperty(
        name="Send fitted proportions",
        description=(
            "Create the session with a target character carrying the proportion fit "
            "(SessionOptions::target). Off by default for the same reason the bone map is: a "
            "session driving a fitted character describes a rig of its own, and which bones of "
            "a Rigify rig mocap should drive is still undecided (ADD-6)"
        ),
        default=False,
    )
    send_armature: bpy.props.BoolProperty(
        name="Send the whole armature",
        description=(
            "Create the session with this armature inline (SessionOptions::target as a "
            "TargetArmature) instead of a diff against the Canonical Rig, so a character the "
            "diff cannot express can be streamed and not only baked (ADD-12). Needs a daemon "
            "advertising session_armature; it wins over the fitted proportions, which describe "
            "a rig this character is not"
        ),
        default=False,
    )
    deform_channels: bpy.props.CollectionProperty(type=MocapDeformChannel)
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

    # Debug overlays. Two draw (`ui/overlay.py`); the Physical Body has no stream to draw
    # from, which the Debug panel says rather than leaving a dead toggle (`ADD-2`).
    show_physical_body: bpy.props.BoolProperty(
        name="Physical Body",
        description=(
            "Nothing is drawn: no protocol stream carries the simulated body. StreamKind is "
            "Frames, Poses, Engine and Governor, and none of them is a BodyState"
        ),
        default=False,
    )
    show_fused_skeleton: bpy.props.BoolProperty(
        name="Fused skeleton",
        description="Draw the Perception Stream's own fused joints (Event::Frame) in the viewport",
        default=False,
        update=_sync_overlays,
    )
    show_confidence: bpy.props.BoolProperty(
        name="Confidence",
        description="Colour the driven bones by the last pose frame's per-joint confidence",
        default=False,
        update=_sync_overlays,
    )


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


def bone_names(settings):
    """Pose-bone name per joint index, or `None` to zip poses onto pose bones by index.

    `None` is the baseline behaviour and the default: which bones a Rigify rig should be driven
    through is still `ADD-6`'s question, so turning the map on is the user's choice. The applier,
    the bake writer and the confidence overlay all resolve bones through this one answer, so
    they cannot disagree about which bone a joint is.
    """
    armature = settings.target_armature
    if not settings.use_bone_map or armature is None or armature.type != "ARMATURE":
        return None
    mapping = rigmap.map_bones(list(armature.data.bones.keys()), bone_overrides(settings))
    return [name or "" for name in mapping.by_index]


def proportion_fit(context):
    """The proportion fit for this scene's character, or `None` with nothing to fit (`ADD-2`).

    Both measurements, in one place. The **rig's** side is `runtime.rig` -- the description the
    daemon answered, whose `RigJoint.rest` is `CORE-12`'s rest geometry -- and the
    **character's** side is `armature.data.bones`, whose own head, tail and length this scene
    carries. `proportions.fit` is the comparison and this function is only the two arguments.

    `None` is returned for each of the honest absences, and they are different absences: no
    armature, an object that is not one, no description yet, or a description with no geometry
    (a daemon predating `CORE-12`). `proportions.fit` makes the last call itself, so there is
    one place that decides "can I fit?" rather than two.

    **The joint-to-bone answer is the bone map's, keyed by name.** `map_bones` is called with no
    `rig`, exactly as every other caller in this package does, so the map is against
    `rigmap.CANONICAL_NAMES`; the fit then looks each *described* joint's name up in it. That
    works because the map is keyed by joint name throughout, and it is why a fit needs no change
    to the UI's bone matching -- threading `runtime.rig` into `map_bones` is `ADD-10` and is not
    decided here. Named consequence: a session whose character **renamed** its joints
    (`CORE-10`) has joint names the canonical map has no entry for, so its groups are reported
    *not fitted* rather than fitted against the wrong bones. The fit a user makes is against the
    daemon's own rig, which the addon describes on connect and which spells the canonical names.
    """
    settings = context.scene.mocap
    armature = settings.target_armature
    if armature is None or armature.type != "ARMATURE":
        return None
    bones = list(armature.data.bones)
    mapping = rigmap.map_bones([bone.name for bone in bones], bone_overrides(settings))
    return proportions_mod.fit(
        runtime.rig,
        mapping.matched,
        proportions_mod.measure(bones, context.scene.unit_settings.scale_length),
        character=armature.name,
    )


def scene_armature(context):
    """The target armature read for the wire (`armature.Armature`), or `None` (`ADD-12`).

    `None` for the two honest absences -- no armature, or an object that is not one. Everything
    else is read: every bone, with the `like` hints `rigmap`'s name match supports, in metres.

    This needs no daemon and asks for none. An armature is a statement about the character,
    not a difference from something the daemon described, which is exactly what makes it the
    form for a character the `CORE-10` diff cannot express -- so unlike `proportion_fit` it is
    available in Character setup with nothing connected.
    """
    settings = context.scene.mocap
    armature = settings.target_armature
    if armature is None or armature.type != "ARMATURE":
        return None
    bones = list(armature.data.bones)
    return armature_mod.read(
        bones,
        unit_scale=context.scene.unit_settings.scale_length,
        name=armature.name,
        source=f"{armature_mod.SOURCE} '{armature.name}'",
        like=armature_mod.like_hints([bone.name for bone in bones], bone_overrides(settings)),
    )


def session_target(context, supports=None):
    """`SessionOptions::target` for a new session: the armature, the fit, or `None`.

    `None` -- the default -- means the session's poses stay canonical, which is what every
    session before this one asked for.

    **The armature wins over the fit**, and the precedence is a decision rather than an
    ordering: the two forms are one field because a session drives exactly one character
    (`CORE-13`), and of the two the armature is the character itself while the fit is a diff
    against a rig this character has already been said not to be. A user with both toggles on
    has asked for their own armature and a scaling of someone else's; sending the armature is
    the one of those two that cannot be a surprise. The panel says so on the toggle.

    A target is only built from a fit when `send_proportions` is on *and* the fit measured at
    least one group, because a `TargetCharacter` whose proportions are all 1.0 renames the
    session's skeleton for no change: the poses would arrive under the armature's name claiming
    a character nothing was measured for. An armature carries no such emptiness -- it is the
    bones -- so `send_armature` needs only an armature to read.

    `supports` is the handshake test, `DaemonClient.supports`, and the armature form is
    **gated** on it: an older daemon's `target` is a `TargetCharacter` with
    `deny_unknown_fields`, so an armature's keys make the whole `CreateSession` undecodable
    rather than quietly canonical (`CORE-8`'s rule, `CAPABILITY_SESSION_ARMATURE`). So a caller
    that would send is refused with `client.Unsupported` and **nothing is sent** -- not the
    armature, and not a canonical session either, because a user who asked to stream their own
    character must not silently get somebody else's. `None` means no handshake is in hand (a
    panel preview, a test of the builder), which is not a licence to skip the check: the
    operator that sends always passes the client's own.

    An armature asked for where the scene has none is `None` here and a refusal in the
    operator, which is where a missing scene object is reported (`mocap.bake` says "no target
    armature" the same way). It is deliberately *not* the fit: the toggle said which form, and
    answering a missing armature with a diff against the Canonical Rig would be the silent
    substitution the gate above exists to prevent.
    """
    settings = context.scene.mocap
    if settings.send_armature:
        if supports is not None and not supports(protocol.CAPABILITY_SESSION_ARMATURE):
            raise client_mod.Unsupported(
                "this daemon does not advertise 'session_armature', so a session cannot be "
                "handed this armature; its target would be read as a character description "
                "and the whole CreateSession refused. Update the daemon, or turn off "
                "\"Send the whole armature\""
            )
        read = scene_armature(context)
        if read is not None:
            return read.payload()
        return None
    if not settings.send_proportions:
        return None
    fit = proportion_fit(context)
    return fit.target() if fit is not None and fit.fitted else None


def channel_targets(settings) -> dict:
    """`{channel: bake.ChannelTarget}` from the declaration, skipping the `auto` rows.

    An `auto` row is not a declaration -- it is the default spelled out -- so it is left out
    and `bake.resolve_channel` answers for it as it always did. A row whose target needs a name
    it does not have (a scale with no bone) is left in deliberately: `resolve_channel` reads it
    as incomplete and falls back, which is one rule in one place rather than two filters.
    """
    out = {}
    for entry in settings.deform_channels:
        if not entry.channel or entry.target == "auto":
            continue
        if entry.target == bake.KIND_KEY:
            out[entry.channel] = bake.ChannelTarget(
                bake.KIND_KEY, entry.shape_key or entry.channel
            )
        elif entry.target == bake.KIND_PROP:
            out[entry.channel] = bake.ChannelTarget(
                bake.KIND_PROP, bake.CHANNEL_PREFIX + entry.channel
            )
        elif entry.target == bake.KIND_SCALE:
            out[entry.channel] = bake.ChannelTarget(
                bake.KIND_SCALE, entry.bone, entry.mode
            )
    return out


CLASSES = (MocapBoneMapEntry, MocapDeformChannel, MocapSettings, MocapPreferences)


def register_properties() -> None:
    bpy.types.Scene.mocap = bpy.props.PointerProperty(type=MocapSettings)


def unregister_properties() -> None:
    if hasattr(bpy.types.Scene, "mocap"):
        del bpy.types.Scene.mocap
