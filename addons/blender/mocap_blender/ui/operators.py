"""Operators: one per control in the panel list, each a thin shell over `runtime`.

Every operator either queues a message (never blocking) or runs the modal timer that drains the
client queue on the main thread. Long operations are cancellable: `MOCAP_OT_cancel` trips the
`CancelToken` and sends `Command::CancelJob`.
"""

from __future__ import annotations

import bpy

from .. import convert, faceit, protocol
from ..runtime import runtime

__all__ = ["CLASSES"]


def _settings(context):
    return context.scene.mocap


def _tcp(settings):
    if not settings.use_tcp_fallback:
        return None
    return (settings.tcp_host, settings.tcp_port)


def _style(settings):
    camera = settings.style_camera.name if settings.style_camera else None
    return protocol.style(
        s=settings.style_s,
        text=settings.style_text or None,
        camera=camera,
        squash_stretch=settings.squash_stretch,
    )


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
        runtime.client.request(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=settings.mode,
                    source=source,
                    tier=settings.tier or None,
                    engine_rate_hz=(
                        settings.engine_rate_hz if settings.mode == protocol.Mode.LIVE else None
                    ),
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
            protocol.Commands.set_style(runtime.session, _style(_settings(context)))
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


class MOCAP_OT_bake(bpy.types.Operator):
    bl_idname = "mocap.bake"
    bl_label = "Bake"
    bl_description = "Stream poses from the daemon and key them on the target armature"

    def execute(self, context):
        settings = _settings(context)
        if runtime.client is None:
            self.report({"ERROR"}, "not connected")
            return {"CANCELLED"}
        runtime.client.request(
            protocol.Commands.bake(
                settings.take_path,
                start=settings.bake_start or None,
                end=settings.bake_end or None,
                step=settings.bake_step,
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

    All coordinate and unit handling goes through `convert`, per the SPEC.
    """
    settings = _settings(context)
    armature = settings.target_armature
    unit_scale = context.scene.unit_settings.scale_length

    def apply_pose(_source, pose_frame):
        if armature is None or pose_frame is None:
            return
        pose = pose_frame.get("pose", {})
        bones = armature.pose.bones
        root = pose.get("root_position")
        if root is not None and len(bones) > 0:
            bones[0].location = convert.position_to_blender(tuple(root), unit_scale)
        for bone, rotation in zip(bones, pose.get("rotations", ())):
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = convert.rotation_to_blender_wxyz(tuple(rotation))
        weights = pose.get("face", ())
        mesh = settings.face_mesh
        keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
        if keys is not None and weights:
            mapping = faceit.map_shape_keys(list(keys.key_blocks.keys()))
            for index, key_name in enumerate(mapping.by_index):
                if key_name is not None and index < len(weights):
                    keys.key_blocks[key_name].value = weights[index]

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
    MOCAP_OT_stream,
)
