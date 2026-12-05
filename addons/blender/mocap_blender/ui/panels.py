"""The eleven panels from `addons/blender/SPEC.md`, "Features".

Purely declarative: every panel draws settings and operator buttons, nothing else. The panel
list is the SPEC's table, one `Panel` subclass per row, all under one sidebar category.
"""

from __future__ import annotations

import bpy

from ..runtime import runtime

__all__ = ["CLASSES"]

CATEGORY = "Mocap"


class _Base(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY

    @classmethod
    def poll(cls, context):
        return context.scene is not None


class MOCAP_PT_connection(_Base):
    bl_idname = "MOCAP_PT_connection"
    bl_label = "Connection"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.label(text=runtime.status_line)
        row = layout.row(align=True)
        row.operator("mocap.connect")
        row.operator("mocap.disconnect")
        layout.prop(s, "socket_path")
        layout.prop(s, "use_tcp_fallback")
        if s.use_tcp_fallback:
            row = layout.row(align=True)
            row.prop(s, "tcp_host")
            row.prop(s, "tcp_port")
        layout.prop(s, "daemon_path")
        welcome = runtime.client.welcome if runtime.client is not None else None
        if welcome is not None:
            layout.label(text=f"protocol {welcome.protocol[0]}.{welcome.protocol[1]}")
            for capability in welcome.capabilities:
                layout.label(text=capability, icon="DOT")
        if runtime.last_error:
            layout.label(text=runtime.last_error, icon="ERROR")


class MOCAP_PT_cameras(_Base):
    bl_idname = "MOCAP_PT_cameras"
    bl_label = "Camera setup"
    bl_parent_id = "MOCAP_PT_connection"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Sources come from the external capture system")
        layout.prop(context.scene.mocap, "camera_source")


class MOCAP_PT_mode(_Base):
    bl_idname = "MOCAP_PT_mode"
    bl_label = "Mode"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "mode", expand=True)
        if s.mode == "live":
            layout.prop(s, "tier")
            layout.prop(s, "engine_rate_hz")
        layout.operator("mocap.create_session")


class MOCAP_PT_live(_Base):
    bl_idname = "MOCAP_PT_live"
    bl_label = "Live capture"

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator("mocap.start_capture")
        row.operator("mocap.stop_capture")
        layout.operator("mocap.stream")
        status = runtime.governor
        if status:
            layout.label(text=f"tier {status.get('tier')} step {status.get('ladder_step')}")
            layout.label(text=f"latency p50 {status.get('latency_p50_ms')} ms")
            layout.label(text=f"frame p99 {status.get('frame_time_p99_ms')} ms")
            if status.get("over_budget"):
                layout.label(text="over budget", icon="ERROR")


class MOCAP_PT_transfer(_Base):
    bl_idname = "MOCAP_PT_transfer"
    bl_label = "Transfer"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene.mocap, "take_path")
        layout.operator("mocap.retarget")
        if runtime.progress is not None:
            done, total = runtime.progress
            layout.label(text=f"{done}/{total}")
            layout.operator("mocap.cancel")


class MOCAP_PT_takes(_Base):
    bl_idname = "MOCAP_PT_takes"
    bl_label = "Takes"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "record_path")
        row = layout.row(align=True)
        row.operator("mocap.start_recording")
        row.operator("mocap.stop_recording")
        layout.prop(s, "take_path")
        row = layout.row(align=True)
        row.prop(s, "realtime_replay")
        row.prop(s, "looped_replay")
        layout.operator("mocap.load_take")


class MOCAP_PT_import(_Base):
    bl_idname = "MOCAP_PT_import"
    bl_label = "Import"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene.mocap, "bvh_path")
        layout.operator("mocap.import_bvh")


class MOCAP_PT_character(_Base):
    bl_idname = "MOCAP_PT_character"
    bl_label = "Character setup"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "target_armature")
        layout.prop(s, "face_mesh")
        layout.operator("mocap.check_character")


class MOCAP_PT_style(_Base):
    bl_idname = "MOCAP_PT_style"
    bl_label = "Style"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "style_s", slider=True)
        layout.prop(s, "style_text")
        layout.prop(s, "style_camera")
        layout.prop(s, "squash_stretch")
        layout.operator("mocap.set_style")


class MOCAP_PT_bake(_Base):
    bl_idname = "MOCAP_PT_bake"
    bl_label = "Bake"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        row = layout.row(align=True)
        row.prop(s, "bake_start")
        row.prop(s, "bake_end")
        row.prop(s, "bake_step")
        layout.prop(s, "bake_interpolation")
        layout.operator("mocap.bake")


class MOCAP_PT_debug(_Base):
    bl_idname = "MOCAP_PT_debug"
    bl_label = "Debug"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "show_physical_body")
        layout.prop(s, "show_fused_skeleton")
        layout.prop(s, "show_confidence")
        layout.label(text=f"{runtime.messages_seen} message(s) drained")


#: The SPEC's panel list, in its order.
CLASSES = (
    MOCAP_PT_connection,
    MOCAP_PT_cameras,
    MOCAP_PT_mode,
    MOCAP_PT_live,
    MOCAP_PT_transfer,
    MOCAP_PT_takes,
    MOCAP_PT_import,
    MOCAP_PT_character,
    MOCAP_PT_style,
    MOCAP_PT_bake,
    MOCAP_PT_debug,
)
