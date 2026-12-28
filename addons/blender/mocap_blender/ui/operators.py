"""Operators: one per control in the panel list, each a thin shell over `runtime`.

Every operator either queues a message (never blocking) or runs the modal timer that drains the
client queue on the main thread. Long operations are cancellable: `MOCAP_OT_cancel` trips the
`CancelToken` and sends `Command::CancelJob`.
"""

from __future__ import annotations

import os

import bpy

from .. import calibration as calibration_mod
from .. import client as client_mod
from .. import clip, convert, faceit, protocol, rigmap
from .. import daemon as daemon_mod
from ..runtime import runtime
from . import bake, properties

__all__ = ["CLASSES"]


def _settings(context):
    return context.scene.mocap


def _tcp(settings):
    if not settings.use_tcp_fallback:
        return None
    return (settings.tcp_host, settings.tcp_port)


def scene_camera_view(camera, scene):
    """`protocol::CameraView` for a Blender scene camera, or `None` for one that is not a view.

    This is `ADD-11`: the scene camera staged nothing while `protocol.style` had no `view`
    argument, and `CORE-6` plus `DMN-14` had already made the geometry sendable. What travels is
    the camera's **position, look-at point and lens**, converted once -- positions through
    `convert`, which is this addon's one home for the Y-up/Z-up and unit rule, and the sensor
    through `convert.horizontal_sensor_mm`, because Blender's `sensor_fit` and the protocol's
    "horizontal fit" are two conventions and not one.

    The look-at point is one metre (`convert.LOOK_AT_DISTANCE_M`) along the camera's own -Z,
    which is where a Blender camera looks; `convert.camera_position_and_look_at` is that step,
    and it is in `convert` because it is the axis and unit rule applied to two points.

    `None` -- **abstain rather than invent** -- for:

    * an object that is not a camera, which the pointer property cannot rule out;
    * a camera that is not ``PERSP``. An orthographic or panoramic camera has no focal length
      that means a field of view, and `CameraView::horizontal_fov` reads a non-positive focal
      length as "no field of view"; sending `ortho_scale` as millimetres would be a number the
      daemon would believe.

    The daemon then has no geometry for that camera and falls back to the name, which is the
    same abstention `mocap_daemon::camera` makes for a camera with no projection.
    """
    if camera is None or getattr(camera, "type", None) != "CAMERA":
        return None
    data = getattr(camera, "data", None)
    if data is None or getattr(data, "type", "PERSP") != "PERSP":
        return None
    unit_scale = scene.unit_settings.scale_length
    position, look_at = convert.camera_position_and_look_at(camera.matrix_world, unit_scale)
    render = scene.render
    return protocol.camera_view(
        position=position,
        target=look_at,
        focal_length_mm=data.lens,
        sensor_width_mm=convert.horizontal_sensor_mm(
            data.sensor_fit,
            data.sensor_width,
            data.sensor_height,
            render.resolution_x * render.pixel_aspect_x,
            render.resolution_y * render.pixel_aspect_y,
        ),
    )


def _style(context):
    """`protocol::Style` from the Style panel.

    Two kinds of camera, and the message carries whichever one the user chose rather than both.

    * A **calibration camera** is a *name*, resolved against the session's pushed `Calibration`
      (`DMN-6`), and it wins: it is the user's explicit choice and the only camera with frames
      behind it. **No `view` goes with it**, because the daemon prefers geometry over a name
      (`DMN-14`), so sending both would silently stage for the scene camera instead of the
      camera that was picked.
    * A **scene camera** has no `camera_id` in any calibration, so its name resolves to nothing
      -- which is why `ADD-11` sends its geometry as `Style::view`. The name still travels, as
      the name to show a user, which is what `Style::camera` is for once geometry is present.

    Neither set means no camera-referenced staging, and the daemon abstains rather than inventing
    a view.
    """
    settings = _settings(context)
    name = settings.style_camera_name or None
    view = None
    if name is None and settings.style_camera:
        name = settings.style_camera.name
        view = scene_camera_view(settings.style_camera, context.scene)
    return protocol.style(
        s=settings.style_s,
        text=settings.style_text or None,
        camera=name,
        squash_stretch=settings.squash_stretch,
        view=view,
    )


#: Pose-bone name per joint index, or `None` for the index zip. It lives in `properties` now,
#: because the confidence overlay resolves bones through the same answer as the applier and the
#: bake writer; this name is kept because it is what the headless UI session calls.
_bone_names = properties.bone_names


class MOCAP_OT_connect(bpy.types.Operator):
    bl_idname = "mocap.connect"
    bl_label = "Connect"
    bl_description = "Connect to the local mocap daemon (socket, TCP loopback fallback)"

    def execute(self, context):
        settings = _settings(context)
        runtime.connect(socket_path=settings.socket_path or None, tcp=_tcp(settings))
        self.report({"INFO"}, "connecting to the daemon")
        return {"FINISHED"}


class MOCAP_OT_disconnect(bpy.types.Operator):
    bl_idname = "mocap.disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        runtime.disconnect()
        return {"FINISHED"}


class MOCAP_OT_launch_daemon(bpy.types.Operator):
    bl_idname = "mocap.launch_daemon"
    bl_label = "Launch daemon"
    bl_description = (
        "Start the daemon executable from the addon preferences as a subprocess and wait, "
        "bounded, until it is listening"
    )

    def execute(self, context):
        settings = _settings(context)
        path = properties.daemon_path(context)
        socket_path = settings.socket_path or None
        ready = None
        if socket_path is None and settings.use_tcp_fallback:
            # Nothing to watch on the filesystem, so readiness is a loopback connect.
            ready = daemon_mod.tcp_ready(settings.tcp_host, settings.tcp_port)
        try:
            process = runtime.launch_daemon(
                path,
                socket_path=socket_path,
                args=settings.daemon_args.split(),
                ready=ready,
                timeout=settings.daemon_timeout,
            )
        except daemon_mod.LaunchError as exc:
            # A failure to start is a message, never a wait: `daemon` bounds every wait.
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"daemon running (pid {process.pid})")
        return {"FINISHED"}


class MOCAP_OT_stop_daemon(bpy.types.Operator):
    bl_idname = "mocap.stop_daemon"
    bl_label = "Stop daemon"
    bl_description = "Disconnect and stop the daemon this addon started"

    def execute(self, _context):
        if runtime.daemon is None:
            self.report({"ERROR"}, "this addon did not start a daemon")
            return {"CANCELLED"}
        code = runtime.stop_daemon()
        self.report({"INFO"}, f"daemon stopped (exit {code})")
        return {"FINISHED"}


class MOCAP_OT_cancel(bpy.types.Operator):
    bl_idname = "mocap.cancel"
    bl_label = "Cancel"
    bl_description = "Cancel the running operation, locally and on the daemon"

    def execute(self, context):
        runtime.cancel_current()
        return {"FINISHED"}


class MOCAP_OT_create_session(bpy.types.Operator):
    bl_idname = "mocap.create_session"
    bl_label = "Create session"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        if settings.take_path:
            source = protocol.source_take(
                settings.take_path, settings.realtime_replay, settings.looped_replay
            )
        else:
            source = protocol.source_push()
        # The session's character: this armature inline (`ADD-12`), the proportion fit
        # (`ADD-2`), or `None` -- which is every session before those two: canonical poses.
        # `session_target` holds the precedence and the capability gate; what belongs here is
        # the refusal a user reads, because a session that was not created has to say why.
        if settings.send_armature and properties.scene_armature(context) is None:
            self.report({"ERROR"}, "no target armature to send; pick one in Character setup")
            return {"CANCELLED"}
        try:
            target = properties.session_target(context, runtime.client.supports)
            # Physics alignment (`DMN-21`), which is what gives the session a Physical Body
            # for the overlay to draw (`ADD-2`). Gated for the same reason, in the same place.
            align = properties.session_align(settings, runtime.client.supports)
        except client_mod.Unsupported as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        runtime.client.request(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=settings.mode,
                    source=source,
                    tier=settings.tier or None,
                    engine_rate_hz=(
                        settings.engine_rate_hz if settings.mode == protocol.Mode.LIVE else None
                    ),
                    target=target,
                    align=align,
                )
            )
        )
        return {"FINISHED"}


class MOCAP_OT_start_capture(bpy.types.Operator):
    bl_idname = "mocap.start_capture"
    bl_label = "Start"

    def execute(self, context):
        return _send(self, protocol.Commands.start_capture)


class MOCAP_OT_stop_capture(bpy.types.Operator):
    bl_idname = "mocap.stop_capture"
    bl_label = "Stop"

    def execute(self, context):
        return _send(self, protocol.Commands.stop_capture)


class MOCAP_OT_start_recording(bpy.types.Operator):
    bl_idname = "mocap.start_recording"
    bl_label = "Record"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None or runtime.session is None:
            self.report({"ERROR"}, "no session")
            return {"CANCELLED"}
        runtime.client.request(
            protocol.Commands.start_recording(runtime.session, settings.record_path)
        )
        return {"FINISHED"}


class MOCAP_OT_stop_recording(bpy.types.Operator):
    bl_idname = "mocap.stop_recording"
    bl_label = "Stop recording"

    def execute(self, context):
        return _send(self, protocol.Commands.stop_recording)


class MOCAP_OT_load_take(bpy.types.Operator):
    bl_idname = "mocap.load_take"
    bl_label = "Load take"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        runtime.client.request(protocol.Commands.load_take(settings.take_path))
        return {"FINISHED"}


class MOCAP_OT_import_bvh(bpy.types.Operator):
    bl_idname = "mocap.import_bvh"
    bl_label = "Import BVH as a take"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        runtime.client.request(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=protocol.Mode.TRANSFER,
                    source=protocol.source_bvh(settings.bvh_path, settings.realtime_replay),
                )
            )
        )
        return {"FINISHED"}


class MOCAP_OT_set_style(bpy.types.Operator):
    bl_idname = "mocap.set_style"
    bl_label = "Apply style"

    def execute(self, context):
        if runtime.client is None or runtime.session is None:
            self.report({"ERROR"}, "no session")
            return {"CANCELLED"}
        runtime.client.request(
            protocol.Commands.set_style(runtime.session, _style(context))
        )
        return {"FINISHED"}


class MOCAP_OT_retarget(bpy.types.Operator):
    bl_idname = "mocap.retarget"
    bl_label = "Transfer"
    bl_description = "Process the take on the daemon and write a glTF clip"

    output: bpy.props.StringProperty(name="Output", default="", subtype="FILE_PATH")

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        runtime.client.request(protocol.Commands.retarget(settings.take_path, self.output))
        return {"FINISHED"}


def _bake_name(settings) -> str:
    """Action name base: the take's file stem, so a bake is recognisable in the Action list."""
    stem = os.path.splitext(os.path.basename(settings.take_path or ""))[0]
    return f"mocap-{stem}" if stem else "mocap"


class MOCAP_OT_bake(bpy.types.Operator):
    bl_idname = "mocap.bake"
    bl_label = "Bake"
    bl_description = "Stream poses from the daemon and key them on the target armature"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        if settings.target_armature is None:
            self.report({"ERROR"}, "no target armature")
            return {"CANCELLED"}
        # The joint groups the layer partition needs are the daemon's answer, not a copy
        # (`ADD-8`), and the two honest states are told apart rather than averaged:
        #   * a description was asked for and has not landed -- refuse, because baking now
        #     would silently collapse hands and face into `body` for this one bake;
        #   * this daemon cannot describe its rig at all -- bake, and say what is lost.
        if runtime.rig_pending:
            self.report({"ERROR"}, "waiting for the daemon's rig description; try again")
            return {"CANCELLED"}
        if not runtime.rig_described:
            self.report(
                {"WARNING"},
                "this daemon does not describe its rig, so the bake is one body layer",
            )
        # The range and step go to the daemon as well, so a cooperative daemon sends less; the
        # writer applies them again locally, so one that ignores them still bakes what was asked.
        runtime.bake = bake.BakeWriter(
            settings.target_armature,
            settings.face_mesh,
            name=_bake_name(settings),
            start=settings.bake_start,
            end=settings.bake_end,
            step=settings.bake_step,
            interpolation=settings.bake_interpolation,
            confidence=settings.bake_confidence,
            bones=_bone_names(settings),
            # The deformation-channel declaration (`ADD-2`): the writer keys a declared channel
            # on whatever it was pointed at, bone scale included.
            channels=properties.channel_targets(settings),
            # The layer partition's joint groups, from the daemon's own description of this
            # session's rig (`ADD-8`). Empty only when the daemon cannot describe it, which
            # the refusal above has already ruled out for the case where one is coming.
            groups=runtime.groups,
        )
        # Reduced keys when the daemon can answer for them, and only then (`ADD-3`): `reduce`
        # is `mocap-retarget`'s algorithm and a fixed point, so the addon asks for the key set
        # rather than computing a second one. A daemon that does not advertise `bake_reduce`
        # is asked for nothing -- it would bake dense anyway, and a client that *assumed* the
        # key set were coming would key nothing at all. No tolerance is offered in the panel:
        # the house default (`clip.reduce_options`, 1 mm / 1 mrad / 1e-3 of a weight) is the
        # one measured figure there is, and a slider with no measurement behind it is a
        # setting an animator has to guess at.
        reduce = (
            clip.reduce_options()
            if runtime.client.supports(protocol.CAPABILITY_BAKE_REDUCE)
            else None
        )
        runtime.client.request(
            protocol.Commands.bake(
                settings.take_path,
                start=settings.bake_start or None,
                end=settings.bake_end or None,
                step=settings.bake_step,
                reduce=reduce,
            )
        )
        return {"FINISHED"}


class MOCAP_OT_check_character(bpy.types.Operator):
    bl_idname = "mocap.check_character"
    bl_label = "Check character"
    bl_description = "Match the face mesh's shape keys against ARKit-52 / Faceit naming"

    def execute(self, context):
        settings = _settings(context)
        mesh = settings.face_mesh
        keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
        if keys is None:
            self.report({"ERROR"}, "the selected object has no shape keys")
            return {"CANCELLED"}
        mapping = faceit.map_shape_keys(list(keys.key_blocks.keys()))
        self.report({"INFO"}, mapping.report())
        return {"FINISHED"}


class MOCAP_OT_push_calibration(bpy.types.Operator):
    bl_idname = "mocap.push_calibration"
    bl_label = "Push calibration"
    bl_description = (
        "Send the external capture system's camera calibration to the session, which is what "
        "lets the daemon resolve a camera-referenced style (DMN-6)"
    )

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None or runtime.session is None:
            self.report({"ERROR"}, "no session")
            return {"CANCELLED"}
        try:
            calibration = calibration_mod.load(settings.calibration_path)
        except calibration_mod.CalibrationError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        runtime.client.send(protocol.push_calibration(runtime.session, calibration))
        runtime.calibration = calibration
        self.report({"INFO"}, calibration_mod.summary(calibration))
        return {"FINISHED"}


class MOCAP_OT_declare_channels(bpy.types.Operator):
    bl_idname = "mocap.declare_channels"
    bl_label = "Declare channels"
    bl_description = (
        "Fill the deformation-channel declaration with one row per channel the daemon has "
        "actually sent, so each can be pointed at a shape key, a custom property or bone scale"
    )

    def execute(self, context):
        settings = _settings(context)
        seen = runtime.channels_seen
        if not seen:
            # The addon holds no channel list of its own: the canonical one is rig data, and
            # `Reply::Rig` carries names and groups rather than channels (`ADD-8`). So the only
            # honest list is the one the stream has carried, and saying so beats offering rows
            # for channels this daemon may never send.
            self.report(
                {"ERROR"},
                "no deformation channel has arrived yet; run a take and declare them then",
            )
            return {"CANCELLED"}
        # Rows the user has already filled in are kept: a declaration is work, and a second
        # take must not undo it. Only the channels that are new are added.
        declared = {entry.channel for entry in settings.deform_channels}
        added = 0
        for name in seen:
            if name in declared:
                continue
            entry = settings.deform_channels.add()
            entry.channel = name
            added += 1
        self.report(
            {"INFO"},
            f"{len(seen)} channel(s) seen, {added} new; pick a target for each",
        )
        return {"FINISHED"}


class MOCAP_OT_map_bones(bpy.types.Operator):
    bl_idname = "mocap.map_bones"
    bl_label = "Map bones"
    bl_description = (
        "Match the target armature's bone names to the joints of the session's rig, as the "
        "daemon described it, or to the Canonical Rig's while nothing is connected, and fill "
        "the conformance report; the rows are then editable by hand"
    )

    def execute(self, context):
        settings = _settings(context)
        armature = settings.target_armature
        if armature is None or armature.type != "ARMATURE":
            self.report({"ERROR"}, "no target armature")
            return {"CANCELLED"}
        # The rows are written against the session's rig, so a description that was asked
        # for and has not landed is waited for -- the Bake operator's rule, for its reason:
        # mapping now would fill the rows against the Canonical Rig for this one press, and
        # they would be about another rig the moment the answer arrived.
        if runtime.rig_pending:
            self.report({"ERROR"}, "waiting for the daemon's rig description; try again")
            return {"CANCELLED"}
        names = list(armature.data.bones.keys())
        # Against the session's own rig (`ADD-10`): one row per joint *it* has, at its indices.
        joints = properties.session_joints()
        mapping = rigmap.map_bones(
            names, properties.bone_overrides(settings, joints), rig=joints
        )
        settings.bone_map.clear()
        for joint, bone, state in mapping.rows():
            entry = settings.bone_map.add()
            entry.joint = joint
            entry.bone = bone
            entry.state = state
        # A report, not a refusal: an incomplete map is still sent, and the refusal -- if there
        # is one -- is the daemon's message (`addons/blender/SPEC.md`, "Classifying a refusal").
        self.report({"INFO"}, mapping.report())
        return {"FINISHED"}


class MOCAP_OT_stream(bpy.types.Operator):
    bl_idname = "mocap.stream"
    bl_label = "Stream"
    bl_description = "Drain the daemon queue on the main thread and apply poses to the armature"

    _timer = None

    def invoke(self, context, event):
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 60.0, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in ("ESC",) or runtime.client is None:
            return self.cancel(context)
        if event.type == "TIMER":
            runtime.drain(apply_pose=_make_pose_applier(context))
        return {"PASS_THROUGH"}

    def cancel(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        return {"CANCELLED"}


def _make_pose_applier(context):
    """Return the one callback that writes daemon poses onto bpy data.

    All coordinate and unit handling goes through `convert`, per the SPEC. When a bake is in
    flight (`runtime.bake`), the frame is keyed after it is applied -- the writer reads the
    values back off bpy, so the conversion still happens in exactly one place.
    """
    settings = _settings(context)
    armature = settings.target_armature
    unit_scale = context.scene.unit_settings.scale_length
    # Resolved once per drain, not per frame: the map is a name match over the whole armature.
    bone_names = _bone_names(settings)
    # Resolved once per drain for the same reason: the declaration is scene data, not per-frame.
    declared = properties.channel_targets(settings)
    cache: dict[tuple, faceit.ShapeKeyMap] = {}

    def driven(bones):
        """The pose bone per joint index: the bone map's, or the index zip's."""
        if bone_names is None:
            return list(bones)
        return [bones.get(name) if name else None for name in bone_names]

    def mapping(keys):
        """The ARKit/Faceit mapping, recomputed only when the mesh's key names change."""
        names = tuple(keys.key_blocks.keys())
        if names not in cache:
            cache.clear()
            cache[names] = faceit.map_shape_keys(list(names))
        return cache[names]

    def apply_pose(_source, pose_frame):
        if armature is None or pose_frame is None:
            return
        pose = pose_frame.get("pose", {})
        bones = driven(armature.pose.bones)
        root = pose.get("root_position")
        if root is not None and bones and bones[0] is not None:
            bones[0].location = convert.position_to_blender(tuple(root), unit_scale)
        for bone, rotation in zip(bones, pose.get("rotations", ())):
            if bone is None:
                continue
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = convert.rotation_to_blender_wxyz(tuple(rotation))
        weights = pose.get("face", ())
        mesh = settings.face_mesh
        keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
        if keys is not None and weights:
            for index, key_name in enumerate(mapping(keys).by_index):
                if key_name is not None and index < len(weights):
                    keys.key_blocks[key_name].value = weights[index]
        bake.apply_channels(armature, mesh, pose.get("channels"), declared)
        writer = runtime.bake
        if writer is not None:
            writer.key(pose_frame)

    return apply_pose


def _send(operator, command_factory):
    if runtime.client is None or runtime.session is None:
        operator.report({"ERROR"}, "no session")
        return {"CANCELLED"}
    runtime.client.request(command_factory(runtime.session))
    return {"FINISHED"}


CLASSES = (
    MOCAP_OT_connect,
    MOCAP_OT_disconnect,
    MOCAP_OT_launch_daemon,
    MOCAP_OT_stop_daemon,
    MOCAP_OT_cancel,
    MOCAP_OT_create_session,
    MOCAP_OT_start_capture,
    MOCAP_OT_stop_capture,
    MOCAP_OT_start_recording,
    MOCAP_OT_stop_recording,
    MOCAP_OT_load_take,
    MOCAP_OT_import_bvh,
    MOCAP_OT_set_style,
    MOCAP_OT_retarget,
    MOCAP_OT_bake,
    MOCAP_OT_check_character,
    MOCAP_OT_push_calibration,
    MOCAP_OT_map_bones,
    MOCAP_OT_declare_channels,
    MOCAP_OT_stream,
)
