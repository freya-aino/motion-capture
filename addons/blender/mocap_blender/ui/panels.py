"""The panels from `addons/blender/SPEC.md`, "Features", plus the conformance report.

Purely declarative: every panel draws settings and operator buttons, nothing else. The panel
list is the SPEC's table, one `Panel` subclass per row, all under one sidebar category, and one
child panel the table folds into "Character setup": the bone-mapping conformance report, which
needs a row per joint and so cannot share that panel.

What a `draw` is allowed to decide
----------------------------------
Nothing. A panel shows settings, operator buttons and whatever `runtime` last saw; it never
judges a character or a session. In particular the conformance panel shows the **daemon's**
refusal verbatim (`runtime.last_error`) and the local name match as a *report*, never as a
refusal of its own -- see `addons/blender/SPEC.md`, "Classifying a refusal".

`tests/test_headless_ui.py` calls every `draw` here in a real Blender with a recording layout,
so a property or operator that does not exist fails the suite. What no test can cover is the
layout engine itself: Blender draws a region only with a window and a GPU, and `blender -b` has
neither.
"""

from __future__ import annotations

import bpy

from .. import calibration as calibration_mod
from .. import protocol
from .. import rigmap
from ..runtime import runtime
from . import bake as bake_mod
from . import operators
from . import overlay as overlay_mod
from . import properties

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
        row = layout.row(align=True)
        row.operator("mocap.launch_daemon")
        row.operator("mocap.stop_daemon")
        layout.label(text=runtime.daemon_line)
        if not properties.daemon_path(context):
            layout.label(text="No daemon executable set; Connect attaches to a running one")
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
        s = context.scene.mocap
        layout = self.layout
        layout.label(text="Sources come from the external capture system")
        layout.prop(s, "camera_source")
        layout.prop(s, "calibration_path")
        layout.operator("mocap.push_calibration")
        pushed = runtime.calibration
        if pushed is not None:
            layout.label(text=calibration_mod.summary(pushed))
            for name in calibration_mod.stageable(pushed):
                layout.label(text=name, icon="OUTLINER_OB_CAMERA")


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
        layout.prop(s, "physics_align")
        # Said only where it is a fact, as the armature toggle's warning is: with a handshake
        # in hand and a request the daemon would silently drop.
        if (
            s.physics_align != "none"
            and runtime.client is not None
            and runtime.client.connected
            and not runtime.client.supports(protocol.CAPABILITY_SESSION_ALIGN)
        ):
            layout.label(text="this daemon does not advertise session_align", icon="ERROR")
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
        layout.operator("mocap.map_bones")
        layout.prop(s, "use_bone_map")
        # `ADD-12`: the whole armature as the session's character, for a character the
        # Canonical Rig diff cannot express. The summary is what will be sent -- bone count,
        # how many carry a `like` hint, and the root count the daemon wants to be one -- and
        # it is drawn whether the toggle is on or not, because "what would be sent" is the
        # question a user answers the toggle with.
        read = properties.scene_armature(context)
        if read is not None:
            layout.label(text=read.summary())
            if len(read.roots) != 1:
                layout.label(
                    text=(
                        "an armature with one root is what a rig is built from; the daemon "
                        "will refuse this one"
                    ),
                    icon="ERROR",
                )
        layout.prop(s, "send_armature")
        # Said only where it is a fact: before a handshake there is no capability list to
        # read, and a panel that warned anyway would warn about every unconnected scene.
        if (
            s.send_armature
            and runtime.client is not None
            and runtime.client.connected
            and not runtime.client.supports(protocol.CAPABILITY_SESSION_ARMATURE)
        ):
            layout.label(
                text="this daemon does not advertise session_armature", icon="ERROR"
            )


class MOCAP_PT_conformance(_Base):
    """The conformance report: what the name match found, and what the daemon said about it."""

    bl_idname = "MOCAP_PT_conformance"
    bl_label = "Conformance"
    bl_parent_id = "MOCAP_PT_character"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        armature = s.target_armature
        if armature is None or armature.type != "ARMATURE":
            layout.label(text="Select a target armature")
            return
        if not s.bone_map:
            layout.label(text="Run Map bones for the conformance report")
            return
        # Against the session's own rig (`ADD-10`), which is what the rows were mapped
        # against if Map bones ran in this session -- and may not be, if it ran before.
        joints = properties.session_joints()
        mapping = rigmap.map_bones(
            list(armature.data.bones.keys()), properties.bone_overrides(s, joints), rig=joints
        )
        layout.label(text=mapping.report())
        if {entry.joint for entry in s.bone_map} != set(joints.names):
            # The rows are scene data and outlive the session they were mapped in. Rows for
            # joints this rig does not have are ignored, and its other joints have no row to
            # edit, so say so instead of showing a report the rows below do not add up to.
            layout.label(
                text="these rows were mapped against another rig; run Map bones again",
                icon="ERROR",
            )
        layout.prop(s, "show_mapped_joints")
        for entry in s.bone_map:
            if entry.state == "auto" and not s.show_mapped_joints:
                continue
            row = layout.row(align=True)
            row.prop_search(entry, "bone", armature.data, "bones", text=entry.joint)
            if entry.state == "ambiguous":
                row.label(text="", icon="ERROR")
        for name in mapping.helpers:
            layout.label(text=f"{name}: helper bone, never driven", icon="INFO")
        if runtime.last_error:
            # The daemon's own words, not a second judgement formed here.
            layout.label(text=runtime.last_error, icon="ERROR")


class MOCAP_PT_proportions(_Base):
    """The proportion fit (`ADD-2`), which is character setup's third measurement.

    One line per bone group: the ratio the character's own bones make against the rest geometry
    the daemon described (`CORE-12`). A group that could not be measured is listed with the
    count rather than given a ratio, and a description with no geometry says so -- the two
    absences are different and are told apart instead of averaged.
    """

    bl_idname = "MOCAP_PT_proportions"
    bl_label = "Proportions"
    bl_parent_id = "MOCAP_PT_character"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        armature = s.target_armature
        if armature is None or armature.type != "ARMATURE":
            layout.label(text="Select a target armature")
            return
        if runtime.rig is None:
            layout.label(text=runtime.rig_line, icon="INFO")
            return
        if not runtime.rig.has_rest_geometry():
            # A daemon predating `CORE-12`. Declining is the answer, not a fit to zeros.
            layout.label(
                text="this daemon describes no rest geometry, so nothing can be fitted to it",
                icon="INFO",
            )
            return
        fit = properties.proportion_fit(context)
        if fit is None:
            layout.label(text="nothing to fit", icon="INFO")
            return
        for span in fit.spans:
            ratio = span.ratio
            if ratio is None:
                layout.label(
                    text=(
                        f"{span.group}: not fitted, {span.measured}/{span.joints} joints "
                        f"measured"
                    ),
                    icon="INFO",
                )
            else:
                layout.label(
                    text=(
                        f"{span.group}: {ratio:.3f}x ({span.character:.3f} m against "
                        f"{span.rig:.3f} m)"
                    )
                )
        layout.prop(s, "send_proportions")


class MOCAP_PT_channels(_Base):
    """The deformation-channel declaration (`ADD-2`), which is character setup's.

    One row per channel the stream has carried, each pointed at a shape key, a custom property
    or a bone's scale. The rows come from `mocap.declare_channels` rather than from a list held
    here: the canonical channel list is rig data and `Reply::Rig` does not carry it (`ADD-8`).
    """

    bl_idname = "MOCAP_PT_channels"
    bl_label = "Deformation channels"
    bl_parent_id = "MOCAP_PT_character"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.operator("mocap.declare_channels")
        if not s.deform_channels:
            if runtime.channels_seen:
                layout.label(text="Run Declare channels for the channels seen so far")
            else:
                layout.label(text="No deformation channel has arrived yet")
            return
        armature = s.target_armature
        keys = getattr(getattr(s.face_mesh, "data", None), "shape_keys", None)
        for entry in s.deform_channels:
            row = layout.row(align=True)
            row.label(text=entry.channel)
            row.prop(entry, "target", text="")
            if entry.target == bake_mod.KIND_KEY and keys is not None:
                row.prop_search(entry, "shape_key", keys, "key_blocks", text="")
            elif entry.target == bake_mod.KIND_SCALE:
                if armature is not None and armature.type == "ARMATURE":
                    row.prop_search(entry, "bone", armature.data, "bones", text="")
                else:
                    row.label(text="", icon="ERROR")
                row.prop(entry, "mode", text="")


class MOCAP_PT_style(_Base):
    bl_idname = "MOCAP_PT_style"
    bl_label = "Style"

    def draw(self, context):
        s = context.scene.mocap
        layout = self.layout
        layout.prop(s, "style_s", slider=True)
        layout.prop(s, "style_text")
        layout.prop(s, "style_camera_name")
        layout.prop(s, "style_camera")
        if s.style_camera is not None and not s.style_camera_name:
            # `ADD-11`: the geometry travels now, so what the panel says is what is sent --
            # and the two cases it cannot send for are named rather than left to be noticed.
            view = operators.scene_camera_view(s.style_camera, context.scene)
            if view is None:
                layout.label(
                    text=(
                        "This object stages nothing: only a perspective camera has a lens the "
                        "daemon can read"
                    ),
                    icon="INFO",
                )
            else:
                layout.label(
                    text=(
                        f"Staging for this camera: {view['focal_length_mm']:.1f} mm on a "
                        f"{view['sensor_width_mm']:.1f} mm sensor"
                    ),
                    icon="OUTLINER_OB_CAMERA",
                )
        elif s.style_camera is not None:
            layout.label(
                text="The calibration camera wins; the scene camera's geometry is not sent",
                icon="INFO",
            )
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
        layout.prop(s, "bake_confidence")
        # Where the layer partition's joint groups come from, and so where their absence has
        # to be visible rather than noticed in the result (`ADD-8`).
        layout.label(text=runtime.rig_line)
        layout.operator("mocap.bake")
        if runtime.last_bake is not None:
            layout.label(text=runtime.last_bake.summary())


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
        # What each toggle is drawing, and what it cannot: the Physical Body exists only
        # while the session aligns (`ui/overlay.py`), an image-space observation is not
        # viewport geometry, and an overlay with no frame yet says so instead of looking
        # broken.
        for line in overlay_mod.status_lines(s):
            layout.label(text=line, icon="INFO")
        layout.label(text=f"{runtime.messages_seen} message(s) drained")


#: The SPEC's panel list, in its order, with the conformance report under Character setup.
CLASSES = (
    MOCAP_PT_connection,
    MOCAP_PT_cameras,
    MOCAP_PT_mode,
    MOCAP_PT_live,
    MOCAP_PT_transfer,
    MOCAP_PT_takes,
    MOCAP_PT_import,
    MOCAP_PT_character,
    MOCAP_PT_conformance,
    MOCAP_PT_proportions,
    MOCAP_PT_channels,
    MOCAP_PT_style,
    MOCAP_PT_bake,
    MOCAP_PT_debug,
)
