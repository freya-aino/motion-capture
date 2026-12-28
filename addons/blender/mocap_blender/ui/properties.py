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
    "session_joints",
    "bone_overrides",
    "bone_names",
    "session_align",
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
    # Two overlays draw data that has to be *asked* for: `Event::Frame` is the Perception
    # Stream and `Event::Body` the Physical Body, and a session sends either only to a
    # subscriber. One `Subscribe` names both, because a `Subscribe` replaces.
    overlay.request_streams(settings)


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
            "index. The map is against the session's own rig as the daemon described it "
            "(DEC-13), or the Canonical Rig's joints while nothing is connected. Off zips "
            "by index, which is right only for an armature in the rig's own bone order"
        ),
        default=False,
    )
    send_proportions: bpy.props.BoolProperty(
        name="Send fitted proportions",
        description=(
            "Create the session with a target character carrying the proportion fit "
            "(SessionOptions::target). Off by default: a session driving a fitted character "
            "describes a rig of its own, which the bone map then follows (ADD-10)"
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

    # Physics alignment (`DMN-21`), which is what gives a session a Physical Body at all.
    physics_align: bpy.props.EnumProperty(
        name="Physics alignment",
        description=(
            "Ask the daemon to play the solved motion on the Physical Body and refine it "
            "(SessionOptions::align). A session that aligns is the only kind with a body for "
            "the Debug panel's Physical Body overlay to draw"
        ),
        items=[
            ("none", "Daemon default", "Ask for nothing; the daemon aligns only if it was started to"),
            (
                protocol.AlignSimulator.KINEMATIC,
                "Kinematic",
                "The dependency-free stand-in: the body follows the reference and cannot fall",
            ),
            (
                protocol.AlignSimulator.RAPIER,
                "Rapier",
                "The multibody solver, on a daemon that advertises align_rapier",
            ),
        ],
        default="none",
    )

    # Debug overlays (`ui/overlay.py`). All three draw, each from a stream of its own.
    show_physical_body: bpy.props.BoolProperty(
        name="Physical Body",
        description=(
            "Draw the body the session's physics alignment simulates (Event::Body) as a "
            "wireframe of its collision shapes. It exists only while the session aligns"
        ),
        default=False,
        update=_sync_overlays,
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


def session_joints() -> rigmap.JointList:
    """The joints the bone map is built against: the session's own, as the daemon described them.

    `ADD-10`, on [DEC-13]'s ruling that what the daemon describes is the contract. While a
    description is in hand it is `runtime.rig` -- the answer to `DescribeRig` for the active
    session, which is that session's character when it drives one of its own (`CORE-11`) and
    the daemon's rig otherwise -- and its joint *order* is `PoseFrame.pose.rotations`' order,
    which is the whole reason this matters: a 53-joint session's `thigh_r` is rotation 50, and
    the canonical list hands index 50 to a toe.

    With nothing described -- not connected, a daemon without `describe_rig`, or **an
    answer still in flight** -- it is `rigmap.CANONICAL`, the fallback Character setup has
    always worked against. The in-flight case is a window, not a state: a new session's
    description is asked for the moment the session exists, and the operators that would
    *record* something against the wrong list (Map bones, Bake) refuse while
    `runtime.rig_pending`. A pose applied inside that window is mapped by the fallback. The one
    function, so the panel, the operator, the applier, the bake writer, the confidence overlay
    and the proportion fit cannot index by two different lists.
    """
    return rigmap.joint_list(runtime.rig)


def bone_overrides(settings, joints=None) -> dict:
    """`{joint: bone}` from the editable bone map, skipping the rows nothing was picked for.

    `joints` is the `rigmap.JointList` the rows are read against: the session's by default
    (`session_joints`). A row naming a joint that list does not have is skipped, which is how
    a map edited against one rig degrades against another instead of driving a wrong index.
    """
    index = (session_joints() if joints is None else joints).index
    return {
        entry.joint: entry.bone
        for entry in settings.bone_map
        if entry.bone and entry.joint in index
    }


def bone_names(settings):
    """Pose-bone name per joint index, or `None` to zip poses onto pose bones by index.

    The index is the **session's rig's** (`session_joints`), so entry `i` is the bone
    `pose.rotations[i]` drives whatever rig the session described (`ADD-10`). The applier, the
    bake writer and the confidence overlay all resolve bones through this one answer, so they
    cannot disagree about which bone a joint is.

    `None` -- `use_bone_map` off, the default -- is the index zip, which is right only where
    the armature's own bone order is the rig's.
    """
    armature = settings.target_armature
    if not settings.use_bone_map or armature is None or armature.type != "ARMATURE":
        return None
    joints = session_joints()
    mapping = rigmap.map_bones(
        list(armature.data.bones.keys()), bone_overrides(settings, joints), rig=joints
    )
    return [name or "" for name in mapping.by_index]


def session_align(settings, supports=None):
    """`SessionOptions::align` for a new session: `protocol.align_request(...)`, or `None`.

    `None` -- the default -- asks for nothing, so the daemon's own default decides and the
    message is byte for byte what it was before the field existed.

    A request is **gated on `session_align`** although the field is ignorable, and the reason
    is the one `session_target` gives for the armature: an older daemon would skip the key and
    create the session *unaligned*, and a user who asked for alignment must not silently get a
    session without it -- the Physical Body overlay would then stay empty with no refusal to
    show. So a caller that would send is refused with `client.Unsupported` and nothing is
    sent. `supports=None` means no handshake is in hand (a preview), which is not a licence to
    skip the check: the operator that sends always passes the client's own.

    Which *simulator* the daemon has is not judged here. A daemon without the solver refuses
    `Rapier` when the session is created, by name, and those are the words a user should read.
    """
    if settings.physics_align == "none":
        return None
    if supports is not None and not supports(protocol.CAPABILITY_SESSION_ALIGN):
        raise client_mod.Unsupported(
            "this daemon does not advertise 'session_align', so it would create the session "
            "without physics alignment and say nothing. Update the daemon, or set Physics "
            "alignment back to the daemon's default"
        )
    return protocol.align_request(settings.physics_align)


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

    **The joint-to-bone answer is the bone map's, against the described rig** (`ADD-10`):
    `map_bones` is handed `session_joints()`, the same joint list the applier and the bake
    writer index by, so the bones a group's ratio is measured on are the bones that group's
    joints drive. It used to be the canonical map, with each described joint's name looked up
    in it -- which fitted nothing for a session whose character **renamed** its joints
    (`CORE-10`), because the canonical list had no entry for those names. Against the described
    rig the names are matched as that rig spells them, by the same tolerant rule, so a renamed
    character is fitted wherever its armature's bones can be told to be its joints, and
    declined group by group where they cannot.
    """
    settings = context.scene.mocap
    armature = settings.target_armature
    if armature is None or armature.type != "ARMATURE":
        return None
    bones = list(armature.data.bones)
    joints = session_joints()
    mapping = rigmap.map_bones(
        [bone.name for bone in bones], bone_overrides(settings, joints), rig=joints
    )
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
        # Against the canonical list, never the session's: `like` has to name a bone
        # `Rig::canonical()` has, whatever rig the session describes.
        like=armature_mod.like_hints(
            [bone.name for bone in bones], bone_overrides(settings, rigmap.CANONICAL)
        ),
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
