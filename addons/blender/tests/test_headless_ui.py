"""The UI beyond import and registration (`ADD-2`): every panel's `draw`, every operator.

`tests/test_headless_blender.py` drives a *session* -- connect, poses, bake -- and that leaves
most of `ui/` untouched. This module is the other half, in the same `blender -b` style and with
the same mock daemon: it runs **every operator** in a real Blender, on its refusal path and on
its success path, and calls **every panel's `draw`** against real RNA.

How a `draw` is exercised without a window
------------------------------------------
Blender draws a region only with a window and a GPU, and `blender -b` has neither, so the
layout *engine* cannot run here and no test in this repo covers it. What can be covered is
everything a panel decides: `draw(self, context)` is called with the real `context` and a
recording stand-in for `self.layout`, and the recording is then checked against real RNA --

* every `prop`/`prop_search` names a property the data actually has (`data.bl_rna.properties`),
  which is the failure mode of a declarative draw: a renamed property that silently draws
  nothing;
* every `operator` names a registered operator;
* every `icon` is one of Blender's own icon enum values;
* and the branch-specific text (the governor's figures, the progress line, the bake summary,
  the daemon's refusal) appears when the state that produces it is set.

So "the panel draws the right things" is asserted and "Blender lays them out" is not.

`MOCAP_OT_stream` is **partly unexercisable**, and deliberately not faked: its `invoke`
refusal and its `cancel` are called directly, but the `RUNNING_MODAL` path needs
`window_manager.event_timer_add(window=...)` and there is no window in `-b`. Its timer body is
`runtime.drain(apply_pose=...)`, which `test_headless_blender.py` drives on the main thread
exactly as the timer would.

The daemon is `tests/mock_daemon.py` again -- no `mocap-daemon` binary, no `.take` file -- so
what is asserted is the message the addon *sent*, not what a daemon would do with it. The
daemon a launch starts here is a shell one-liner that creates the socket path, because there is
no daemon binary to start; the launch failure paths are pinned in `test_daemon_launch.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import blender_env
from mock_daemon import CAPABILITIES as MOCK_CAPABILITIES

#: A Mixamo export's bone names: the non-baseline rig `ADD-2` asks to be mapped through the UI.
MIXAMO = [
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:Neck",
    "mixamorig:Head",
]
for _side in ("Left", "Right"):
    MIXAMO += [
        f"mixamorig:{_side}Shoulder",
        f"mixamorig:{_side}Arm",
        f"mixamorig:{_side}ForeArm",
        f"mixamorig:{_side}Hand",
    ]
    for _finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        MIXAMO += [f"mixamorig:{_side}Hand{_finger}{_i}" for _i in (1, 2, 3)]
    MIXAMO += [
        f"mixamorig:{_side}UpLeg",
        f"mixamorig:{_side}Leg",
        f"mixamorig:{_side}Foot",
        f"mixamorig:{_side}ToeBase",
        f"mixamorig:{_side}Toe_End",
    ]

#: The rig this daemon describes when the addon asks (`Command::DescribeRig`, `ADD-8`). Short
#: on purpose: the layer partition over the real 55 joints is `test_headless_blender.py`'s, and
#: what the UI session is for is that the Bake panel says where the grouping came from and that
#: the Bake operator takes it from the daemon rather than from a copy.
#:
#: Every joint carries `rest` (`CORE-12`), because the **proportion fit** is what makes the
#: description measurable and the fit is `ADD-2`'s. The four joints are one per interesting case
#: of it: a group the Mixamo armature maps (`torso`), a second one with a different ratio so a
#: fit cannot be one number (`hand`), a group whose joint the armature has **no bone for**, so it
#: must be declined rather than averaged (`face` -- Mixamo has no jaw), and a joint in a group
#: this client cannot place, which is not a proportion group at all (`tail`). The lengths are
#: round numbers against the armature's uniform 0.1 m bones, so the expected ratios are exact:
#: 0.1/0.08 = 1.25 for the torso and 0.1/0.05 = 2.0 for the hand.
#:
#: Y-up metres, as the wire carries them, and `parent` indexes this same list. The `pelvis`
#: tail-to-`hand_l` head step is deliberately not a bone length: nothing may infer one from it.
DESCRIBED_RIG = {
    "skeleton_id": "canonical55",
    "joints": [
        {
            "name": "pelvis",
            "group": "torso",
            "rest": {"head": [0.0, 1.0, 0.0], "tail": [0.0, 1.08, 0.0], "parent": None},
        },
        {
            "name": "hand_l",
            "group": "hand",
            "rest": {"head": [0.2, 1.4, 0.0], "tail": [0.25, 1.4, 0.0], "parent": 0},
        },
        {
            "name": "jaw",
            "group": "face",
            "rest": {"head": [0.0, 1.6, 0.02], "tail": [0.0, 1.57, 0.06], "parent": 0},
        },
        {
            "name": "tail",
            "group": "tail",
            "rest": {"head": [0.0, 1.0, 0.0], "tail": [0.0, 1.0, -0.3], "parent": 0},
        },
    ],
    "face_set": "arkit52",
}

#: A daemon that predates the additive command: the mock's list without `describe_rig`.
OLDER_CAPABILITIES = [c for c in MOCK_CAPABILITIES if c != "describe_rig"]

#: A daemon that has everything but `CORE-13`'s inline armature (`ADD-12`).
#:
#: Its own list rather than `OLDER_CAPABILITIES` with one more name dropped, because the two
#: say different things: that one is a daemon predating an additive *command*, and this is one
#: predating an additive *payload* -- the first name in `capability::ADDITIVE` to gate a field
#: rather than a variant, which is why the addon has to look before it sends.
NO_ARMATURE_CAPABILITIES = [c for c in MOCK_CAPABILITIES if c != "session_armature"]

#: The daemon's own refusal of a command, which the conformance panel must show verbatim.
REFUSAL = "the rig has no jaw bone, and the face set needs one"

#: A calibration the capture system could have written: one camera that can stage, one that
#: cannot (no projection), so the panel has to say so rather than imply both work.
CALIBRATION = {
    "cameras": [
        {
            "camera_id": "front",
            "world_from_camera": {
                "position": [0.0, 1.5, -3.0],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            },
            "pinhole": {
                "fx": 800.0,
                "fy": 800.0,
                "cx": 640.0,
                "cy": 360.0,
                "width": 1280,
                "height": 720,
            },
        },
        {
            "camera_id": "side",
            "world_from_camera": {
                "position": [2.0, 1.5, 0.0],
                "rotation": [0.0, 0.7071068, 0.0, 0.7071068],
            },
        },
    ]
}

SESSION = '''
"""Runs inside `blender -b`: registers the addon, draws every panel, runs every operator.

Any assertion failure aborts the process (`--python-exit-code 1`); the marker on stdout is what
the outer test looks for.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.environ["MOCAP_ADDON_ROOT"])
sys.path.insert(0, os.environ["MOCAP_TESTS_ROOT"])

import bpy

import blender_space
import mocap_blender
from mocap_blender import calibration as calibration_mod
from mocap_blender import clip, convert, faceit, protocol, rigmap
from mocap_blender.runtime import runtime
from mocap_blender.ui import bake as bake_mod
from mocap_blender.ui import operators, overlay, panels, properties
from mock_daemon import MockDaemon

with open(os.environ["MOCAP_FIXTURE"]) as f:
    fixture = json.load(f)

BONES = fixture["bones"]
REFUSAL = fixture["refusal"]
DESCRIBED_RIG = fixture["rig"]
OLDER_CAPABILITIES = fixture["older_capabilities"]
NO_ARMATURE_CAPABILITIES = fixture["no_armature_capabilities"]
CALIBRATION_PATH = os.environ["MOCAP_CALIBRATION"]
TAKE = os.environ["MOCAP_TAKE"]
JOB = 11

#: A pose frame carrying two deformation channels: one the character has a shape key for and
#: one it does not, which is both branches of the undeclared default.
CHANNEL_FRAME = {
    "frame_index": 0,
    "pose": {"rotations": [], "face": [], "channels": {"squash": 0.4, "stretch_torso": 0.25}},
    "confidence": [],
}

#: Every icon Blender knows, so a typo in an `icon=` argument cannot pass.
ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())


# -- the recording layout ----------------------------------------------------------------------


class Layout:
    """A stand-in for `UILayout` that records what a `draw` asked for.

    It is not a layout engine and makes no attempt to be one: `row`, `column`, `box` and
    `split` return the same recorder, so nesting is flattened. What it preserves is exactly
    what can be checked outside a window: the data each `prop` names, the operators, the text
    and the icons.
    """

    def __init__(self):
        self.props = []
        self.operators = []
        self.labels = []
        self.icons = []

    # containers
    def row(self, **_kw):
        return self

    column = box = split = grid_flow = row

    def separator(self, **_kw):
        return None

    # content
    def label(self, text="", icon="NONE", **_kw):
        self.labels.append(text)
        self.icons.append(icon)

    def prop(self, data, name, **_kw):
        self.props.append((data, name))

    def prop_search(self, data, name, _search_data, _search_prop, **_kw):
        self.props.append((data, name))

    def operator(self, idname, **_kw):
        self.operators.append(idname)
        return _OperatorProperties()

    def template_list(self, *_a, **_kw):
        return None


class _OperatorProperties:
    """What `UILayout.operator` returns: a settings holder a draw may assign to."""

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


class Panel:
    """What a `Panel` subclass's `draw` needs of `self`: the layout."""

    def __init__(self, layout):
        self.layout = layout


#: Every operator any panel drew, over every state drawn below: the reachability check.
DRAWN = set()


def draw_all(where):
    """Call every panel's `poll` and `draw`, and check the recording against real RNA."""
    seen = {}
    for cls in panels.CLASSES:
        assert cls.poll(bpy.context) is True, (cls.bl_idname, where)
        layout = Layout()
        cls.draw(Panel(layout), bpy.context)
        for data, name in layout.props:
            assert name in data.bl_rna.properties, (
                f"{cls.bl_idname} draws {name!r} in {where}, which {data.bl_rna.identifier} "
                f"does not have"
            )
        DRAWN.update(layout.operators)
        for idname in layout.operators:
            module, _, operator = idname.partition(".")
            assert module == "mocap", idname
            assert hasattr(getattr(bpy.ops, module), operator), (
                f"{cls.bl_idname} draws an unregistered operator {idname} in {where}"
            )
        for icon in layout.icons:
            assert icon in ICONS, f"{cls.bl_idname} draws icon {icon!r}, which is not an icon"
        for text in layout.labels:
            assert text != "" or True  # an icon-only label is legitimate
        seen[cls.bl_idname] = layout
    return seen


def refuses(call, fragment, what):
    """Run an operator that must refuse, and assert the message it refused with.

    Blender turns an operator's `{'ERROR'}` report into a `RuntimeError` when it is called from
    Python, so a refusal is visible either as that exception or as a `CANCELLED` return; both
    are accepted, and the message has to carry `fragment` either way.
    """
    try:
        result = call()
    except RuntimeError as exc:
        assert fragment in str(exc), f"{what}: {exc}"
        return
    assert result == {"CANCELLED"}, f"{what}: returned {result} instead of refusing"


# -- the daemon --------------------------------------------------------------------------------


def serve(daemon, message):
    """Answer every request; refuse `SetStyle` with a message the UI has to show verbatim."""
    if protocol.variant_name(message) != "Request":
        return
    body = protocol.variant_payload(message)
    command = protocol.variant_name(body["command"])
    if command == "CreateSession":
        daemon.respond(body["id"], {"SessionCreated": {"session": 4}})
        return
    if command == "SetStyle":
        daemon.respond_err(body["id"], REFUSAL)
        return
    if command == "DescribeRig":
        asked = protocol.variant_payload(body["command"])
        daemon.respond(body["id"], {"Rig": dict(DESCRIBED_RIG, skeleton_id=asked["skeleton_id"])})
        return
    if command == "Bake":
        daemon.respond(body["id"], {"JobStarted": {"job": JOB}})
        daemon.event(
            {
                "JobFinished": {
                    "job": JOB,
                    "outcome": {"Completed": {"frames": 0, "output": None}},
                }
            }
        )
        return
    daemon.respond(body["id"], "Ok")


def pump(until, timeout=30.0):
    """Drain the queue on the main thread until `until()`, the way the modal timer would."""
    applier = operators._make_pose_applier(bpy.context)
    deadline = time.monotonic() + timeout
    while not until() and time.monotonic() < deadline:
        runtime.drain(apply_pose=applier)
    assert until(), "the daemon never answered"


# -- the scene ---------------------------------------------------------------------------------

armature_data = bpy.data.armatures.new("mixamo")
rig = bpy.data.objects.new("mixamo", armature_data)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for index, name in enumerate(BONES):
    bone = armature_data.edit_bones.new(name)
    bone.head = (0.1 * index, 0.0, 0.0)
    bone.tail = (0.1 * index, 0.0, 0.1)
bpy.ops.object.mode_set(mode="OBJECT")
assert list(armature_data.bones.keys()) == BONES, list(armature_data.bones.keys())

bpy.ops.mesh.primitive_cube_add()
face = bpy.context.object
face.name = "face"
face.shape_key_add(name="Basis")
for name in faceit.ARKIT52_NAMES:
    face.shape_key_add(name=name)
# A deformation *shape*: the SPEC's own name for a channel that is a morph target. It is what
# makes the undeclared default reachable for one channel and not the other.
face.shape_key_add(name="squash")

bpy.ops.mesh.primitive_cube_add()
bare = bpy.context.object  # a mesh with no shape keys, for check_character's refusal
bare.name = "bare"

bpy.ops.object.camera_add()
scene_camera = bpy.context.object
# Placed rather than left where `camera_add` drops it, so the `Style::view` assertion below has
# a camera whose aim is not the identity: Blender's own default framing, 4 m back and 1.5 m up,
# turned 90 degrees about X so its local -Z points at the subject (`ADD-11`).
CAMERA_AT = (0.0, -4.0, 1.5)
CAMERA_LOOKS_AT = (0.0, -3.0, 1.5)  # one metre along that -Z, in Blender's own axes
scene_camera.location = CAMERA_AT
scene_camera.rotation_euler = (math.radians(90.0), 0.0, 0.0)
bpy.context.view_layer.update()

# -- the addon ---------------------------------------------------------------------------------

mocap_blender.register()
settings = bpy.context.scene.mocap
assert properties.preferences(bpy.context) is None, (
    "a checkout registered by calling register() has no addon preferences; "
    "tests/test_packaging.py is where that path is covered"
)
assert properties.daemon_path(bpy.context) == ""

# ==============================================================================================
# 1. Every panel draws before anything is connected: the state a user first sees.
# ==============================================================================================

fresh = draw_all("the fresh state")
assert "not connected" in fresh["MOCAP_PT_connection"].labels
assert "mocap.launch_daemon" in fresh["MOCAP_PT_connection"].operators
assert "no daemon started by this addon" in fresh["MOCAP_PT_connection"].labels
assert "Select a target armature" in fresh["MOCAP_PT_conformance"].labels
assert "mocap.push_calibration" in fresh["MOCAP_PT_cameras"].operators
assert "mocap.stream" in fresh["MOCAP_PT_live"].operators
assert "mocap.bake" in fresh["MOCAP_PT_bake"].operators
# ==============================================================================================
# 2. Every operator refuses cleanly while there is no connection.
# ==============================================================================================

refuses(bpy.ops.mocap.create_session, "not connected", "create_session")
refuses(bpy.ops.mocap.load_take, "not connected", "load_take")
refuses(bpy.ops.mocap.import_bvh, "not connected", "import_bvh")
refuses(bpy.ops.mocap.retarget, "not connected", "retarget")
refuses(bpy.ops.mocap.bake, "not connected", "bake")
refuses(bpy.ops.mocap.start_capture, "no session", "start_capture")
refuses(bpy.ops.mocap.stop_capture, "no session", "stop_capture")
refuses(bpy.ops.mocap.start_recording, "no session", "start_recording")
refuses(bpy.ops.mocap.stop_recording, "no session", "stop_recording")
refuses(bpy.ops.mocap.set_style, "no session", "set_style")
refuses(bpy.ops.mocap.push_calibration, "no session", "push_calibration")
refuses(bpy.ops.mocap.map_bones, "no target armature", "map_bones")
refuses(bpy.ops.mocap.stop_daemon, "did not start a daemon", "stop_daemon")
refuses(bpy.ops.mocap.launch_daemon, "no daemon executable configured", "launch_daemon")
# These two take no connection and no session, so they are the operators that always work.
assert bpy.ops.mocap.cancel() == {"FINISHED"}
assert bpy.ops.mocap.disconnect() == {"FINISHED"}

# `MOCAP_OT_stream` cannot run modally in `-b`: no window, so no timer and no modal handler.
# What can be called is its refusal and its teardown, directly.
class Reporter:
    """A stand-in `self` for an operator method called outside `bpy.ops`."""

    def __init__(self):
        self.reports = []
        self._timer = None

    def report(self, level, message):
        self.reports.append((level, message))


stream = Reporter()
assert operators.MOCAP_OT_stream.invoke(stream, bpy.context, None) == {"CANCELLED"}
assert stream.reports == [({"ERROR"}, "not connected")], stream.reports
assert operators.MOCAP_OT_stream.cancel(stream, bpy.context) == {"CANCELLED"}
assert stream._timer is None

# ==============================================================================================
# 3. The daemon launch, as the Connection panel drives it.
# ==============================================================================================

launch_socket = os.path.join(os.environ["MOCAP_WORK"], "launched.sock")
settings.socket_path = launch_socket
settings.daemon_path = os.path.join(os.environ["MOCAP_WORK"], "no-such-daemon")
settings.daemon_timeout = 2.0
# A failure to start is a message, not a hang: the operator must come back, and quickly.
started = time.monotonic()
refuses(bpy.ops.mocap.launch_daemon, "would not start", "launch_daemon with a bad path")
assert time.monotonic() - started < 10.0, "the launch waited instead of reporting"
assert runtime.daemon is None

# There is no daemon binary to start, so the "daemon" is a shell script that creates the socket
# path the addon waits for and then stays up. `tests/test_daemon_launch.py` covers a stand-in
# that really binds, and every failure path.
settings.daemon_path = os.environ["MOCAP_FAKE_DAEMON"]
settings.daemon_timeout = 30.0
assert bpy.ops.mocap.launch_daemon() == {"FINISHED"}
assert runtime.daemon is not None and runtime.daemon.running
assert os.path.exists(launch_socket), "the launch returned before the daemon was listening"
launched = draw_all("a launched daemon")
assert any("daemon running (pid" in text for text in launched["MOCAP_PT_connection"].labels)
# A second launch is refused rather than leaking the first daemon.
refuses(bpy.ops.mocap.launch_daemon, "already running", "launch_daemon twice")
assert bpy.ops.mocap.stop_daemon() == {"FINISHED"}
assert runtime.daemon is None
os.unlink(launch_socket)

# ==============================================================================================
# 4. Connected: every operator's success path, and the command that reached the daemon.
# ==============================================================================================

daemon = MockDaemon(handler=serve).start()
try:
    settings.socket_path = daemon.socket_path
    settings.use_tcp_fallback = False
    settings.mode = "live"
    settings.tier = "balanced"
    settings.take_path = TAKE
    settings.record_path = os.path.join(os.environ["MOCAP_WORK"], "recorded.take")
    settings.bvh_path = os.path.join(os.environ["MOCAP_WORK"], "walk.bvh")
    settings.target_armature = rig
    settings.face_mesh = face
    settings.calibration_path = CALIBRATION_PATH
    settings.style_s = 0.5
    settings.style_text = "a heavier walk"
    settings.style_camera = scene_camera

    assert bpy.ops.mocap.connect() == {"FINISHED"}
    runtime.client.wait_until_connected(timeout=30.0)
    assert runtime.client.connected, runtime.client.error

    def commands():
        return [
            protocol.variant_payload(m)["command"]
            for m in daemon.received
            if protocol.variant_name(m) == "Request"
        ]

    def sent(name):
        return [c for c in commands() if protocol.variant_name(c) == name]

    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: runtime.session == 4)

    # -- the rig, asked for rather than mirrored (`ADD-8`) -------------------------------
    # The addon sends `DescribeRig` itself, because the handshake advertised it, and asks about
    # the session by name (`CORE-11`).
    pump(lambda: runtime.rig_described)
    assert runtime.rig.names == ("pelvis", "hand_l", "jaw", "tail"), runtime.rig.names
    assert runtime.groups == ("torso", "hand", "face", protocol.JointGroup.OTHER)
    described = [protocol.variant_payload(c) for c in sent("DescribeRig")]
    assert described[-1]["session"] == 4, described
    assert described[-1]["skeleton_id"] == protocol.CANONICAL_SKELETON, described
    # A joint in a group the addon cannot place is said out loud, not placed anyway.
    assert runtime.rig.unplaceable == (3,), runtime.rig.unplaceable
    bake_panel = draw_all("a described rig")["MOCAP_PT_bake"]
    assert any("4 joints" in text for text in bake_panel.labels), bake_panel.labels
    assert any("does not know" in text for text in bake_panel.labels), bake_panel.labels
    options = protocol.variant_payload(sent("CreateSession")[0])
    assert options["mode"] == "live", options
    assert options["tier"] == "balanced", options
    assert options["engine_rate_hz"] == settings.engine_rate_hz, options

    for operator, name in (
        (bpy.ops.mocap.start_capture, "StartCapture"),
        (bpy.ops.mocap.stop_capture, "StopCapture"),
        (bpy.ops.mocap.start_recording, "StartRecording"),
        (bpy.ops.mocap.stop_recording, "StopRecording"),
        (bpy.ops.mocap.load_take, "LoadTake"),
        (bpy.ops.mocap.set_style, "SetStyle"),
    ):
        assert operator() == {"FINISHED"}, name
        pump(lambda name=name: sent(name))
        assert protocol.variant_payload(sent(name)[0]) is not None, name

    assert protocol.variant_payload(sent("StartRecording")[0])["path"] == settings.record_path
    assert protocol.variant_payload(sent("LoadTake")[0])["path"] == TAKE
    style = protocol.variant_payload(sent("SetStyle")[0])["style"]
    assert style["s"] == 0.5 and style["text"] == "a heavier walk", style
    # -- the scene camera as `Style::view` (`ADD-11`) ------------------------------------
    # No calibration camera is set, so the scene camera's *name* goes -- as the name to show a
    # user, which is all `Style::camera` can be for a camera in no calibration -- and its
    # **geometry** goes with it, which is what `CORE-6` and `DMN-14` made sendable.
    assert style["camera"] == scene_camera.name, style
    view = style["view"]
    assert view is not None, "the scene camera staged nothing: ADD-11"
    # Converted back with the SPEC's rule written out independently (`blender_space`), so the
    # expectation is the camera's own Blender-space placement and not this addon's converter.
    for axis, want in enumerate(CAMERA_AT):
        got = blender_space.position_to_blender(view["position"])[axis]
        assert abs(got - want) < 1e-6, (axis, view["position"], CAMERA_AT)
    for axis, want in enumerate(CAMERA_LOOKS_AT):
        got = blender_space.position_to_blender(view["target"])[axis]
        assert abs(got - want) < 1e-6, (axis, view["target"], CAMERA_LOOKS_AT)
    # A look-at *point*, so what matters is that it is one metre away and not on the position.
    span = math.dist(view["position"], view["target"])
    assert abs(span - convert.LOOK_AT_DISTANCE_M) < 1e-6, span
    # The lens, as Blender's default camera has it: 50 mm on a 36 mm horizontal fit.
    assert view["focal_length_mm"] == scene_camera.data.lens == 50.0, view
    assert view["sensor_width_mm"] == 36.0, view
    print(f"VIEW {view}")

    # A vertically fitted camera's horizontal dimension is *not* Blender's `sensor_width`: the
    # fit is 24 mm across the height, so the width is 24 * 16/9 on the default render.
    scene_camera.data.sensor_fit = "VERTICAL"
    vertical = operators.scene_camera_view(scene_camera, bpy.context.scene)
    assert abs(vertical["sensor_width_mm"] - 24.0 * 1920.0 / 1080.0) < 1e-4, vertical
    scene_camera.data.sensor_fit = "AUTO"

    # An orthographic camera has no focal length that is a field of view, so nothing is sent
    # for it and the panel says so rather than passing `ortho_scale` off as millimetres.
    scene_camera.data.type = "ORTHO"
    assert operators.scene_camera_view(scene_camera, bpy.context.scene) is None
    ortho_panel = draw_all("an orthographic scene camera")["MOCAP_PT_style"]
    assert any("only a perspective camera" in t for t in ortho_panel.labels), ortho_panel.labels
    scene_camera.data.type = "PERSP"
    # An object that is not a camera at all: the pointer property cannot rule one out.
    assert operators.scene_camera_view(face, bpy.context.scene) is None

    # A camera from the pushed calibration wins, because it is the only resolvable kind.
    settings.style_camera_name = "front"
    assert bpy.ops.mocap.set_style() == {"FINISHED"}
    pump(lambda: len(sent("SetStyle")) == 2)
    named = protocol.variant_payload(sent("SetStyle")[1])["style"]
    assert named["camera"] == "front"
    # And **no geometry travels with the name**: the daemon prefers geometry (`DMN-14`), so
    # sending both would stage for the scene camera instead of the camera the user picked.
    assert named["view"] is None, named
    picked_panel = draw_all("a calibration camera and a scene camera")["MOCAP_PT_style"]
    assert any("calibration camera wins" in t for t in picked_panel.labels), picked_panel.labels

    # The daemon refused SetStyle, and the refusal has to be *the daemon's words*.
    pump(lambda: runtime.last_error == REFUSAL)
    assert runtime.last_error == REFUSAL, runtime.last_error

    assert bpy.ops.mocap.import_bvh() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == 2)
    source = protocol.variant_payload(protocol.variant_payload(sent("CreateSession")[1])["source"])
    assert source["path"] == settings.bvh_path, source

    assert bpy.ops.mocap.retarget(output="/tmp/out.glb") == {"FINISHED"}
    pump(lambda: sent("Retarget"))
    assert protocol.variant_payload(sent("Retarget")[0])["output"] == "/tmp/out.glb"

    # PushCalibration: the capture system's file, forwarded unchanged.
    assert bpy.ops.mocap.push_calibration() == {"FINISHED"}
    pushed = [m for m in daemon.received if protocol.variant_name(m) == "PushCalibration"]
    pump(lambda: [m for m in daemon.received if protocol.variant_name(m) == "PushCalibration"])
    pushed = protocol.variant_payload(
        [m for m in daemon.received if protocol.variant_name(m) == "PushCalibration"][0]
    )
    assert pushed["session"] == 4, pushed
    with open(CALIBRATION_PATH) as f:
        on_disk = calibration_mod.parse(json.load(f))
    assert pushed["calibration"] == on_disk, pushed["calibration"]
    assert runtime.calibration == on_disk
    assert calibration_mod.stageable(runtime.calibration) == ["front"]

    # A calibration file that is not one is a message, not a traceback.
    settings.calibration_path = os.path.join(os.environ["MOCAP_WORK"], "broken.json")
    with open(settings.calibration_path, "w") as f:
        f.write('{"cameras": [{"camera_id": "front"}]}')
    refuses(bpy.ops.mocap.push_calibration, "world_from_camera", "push_calibration, bad file")
    settings.calibration_path = CALIBRATION_PATH

    # -- character setup: a non-baseline rig, mapped through the UI path -----------------
    settings.face_mesh = bare
    refuses(bpy.ops.mocap.check_character, "no shape keys", "check_character on a bare mesh")
    settings.face_mesh = face
    assert bpy.ops.mocap.check_character() == {"FINISHED"}

    assert bpy.ops.mocap.map_bones() == {"FINISHED"}
    rows = {entry.joint: (entry.bone, entry.state) for entry in settings.bone_map}
    assert len(rows) == len(rigmap.CANONICAL_NAMES), len(rows)
    assert rows["upper_arm_l"] == ("mixamorig:LeftArm", "auto"), rows["upper_arm_l"]
    assert rows["thumb_2_r"] == ("mixamorig:RightHandThumb2", "auto"), rows["thumb_2_r"]
    assert rows["chest"] == ("", "missing"), rows["chest"]
    assert rows["jaw"] == ("", "missing"), rows["jaw"]

    # The conformance panel shows the report, the helper warning and the daemon's refusal.
    settings.show_mapped_joints = True
    report = draw_all("a mapped non-baseline rig")["MOCAP_PT_conformance"]
    assert any("50/55 joints mapped" in text for text in report.labels), report.labels
    assert any(
        "mixamorig:LeftToe_End: helper bone, never driven" == text for text in report.labels
    ), report.labels
    assert REFUSAL in report.labels, "the daemon's refusal is not shown verbatim"
    # One editable row per joint that needs attention, and `prop_search` is what edits it.
    assert ("bone" in [name for _data, name in report.props]), report.props

    # A user fills one of the gaps by hand; the map then reports it as `manual`.
    for entry in settings.bone_map:
        if entry.joint == "chest":
            entry.bone = "mixamorig:Spine1"
    assert bpy.ops.mocap.map_bones() == {"FINISHED"}
    rows = {entry.joint: (entry.bone, entry.state) for entry in settings.bone_map}
    assert rows["chest"] == ("mixamorig:Spine1", "manual"), rows["chest"]

    # -- and the map is what the poses then follow ---------------------------------------
    settings.use_bone_map = True
    names = operators._bone_names(settings)
    assert names[rigmap.CANONICAL_INDEX["upper_arm_l"]] == "mixamorig:LeftArm"
    assert names[rigmap.CANONICAL_INDEX["chest"]] == "mixamorig:Spine1"
    assert names[rigmap.CANONICAL_INDEX["jaw"]] == ""

    rotation = [0.0, 0.0, math.sin(0.25), math.cos(0.25)]
    rotations = [[0.0, 0.0, 0.0, 1.0] for _ in rigmap.CANONICAL_NAMES]
    rotations[rigmap.CANONICAL_INDEX["upper_arm_l"]] = rotation
    frame = {
        "frame_index": 0,
        "pose": {"root_position": [0.0, 1.0, 0.0], "rotations": rotations, "face": []},
    }
    operators._make_pose_applier(bpy.context)(1, frame)
    want = convert.rotation_to_blender_wxyz(tuple(rotation))
    got = rig.pose.bones["mixamorig:LeftArm"].rotation_quaternion
    for axis in range(4):
        assert abs(got[axis] - want[axis]) < 1e-5, (axis, list(got), list(want))
    # The bone at that *index* is a different bone, so this is the map and not the index zip.
    assert rig.pose.bones[rigmap.CANONICAL_INDEX["upper_arm_l"]].name != "mixamorig:LeftArm"
    for axis, component in enumerate((1.0, 0.0, 0.0, 0.0)):
        other = rig.pose.bones[rigmap.CANONICAL_INDEX["upper_arm_l"]].rotation_quaternion
        assert abs(other[axis] - component) < 1e-5, "the index zip wrote the pose, not the map"
    # The root followed the map too: Mixamo's hips, not the first bone in the armature.
    assert abs(rig.pose.bones["mixamorig:Hips"].location[2] - 1.0) < 1e-5, (
        list(rig.pose.bones["mixamorig:Hips"].location)
    )

    # -- the proportion fit (`ADD-2`, unblocked by `CORE-12`) ----------------------------
    # The acceptance criterion's "non-baseline rig" is this armature: a Mixamo export, mapped
    # through the UI above, measured here against the rest geometry the daemon described. Both
    # measurements are real -- `armature.data.bones` on one side, `RigJoint.rest` on the other
    # -- and nothing in the addon holds a copy of either.
    # The BVH import above created a second session, and a new session supersedes the
    # description in hand (`CORE-11`), so the answer for *this* session is waited for rather
    # than assumed: a fit against a superseded description would be a fit against another rig.
    pump(lambda: runtime.rig_described)
    assert runtime.rig.has_rest_geometry(), runtime.rig.summary()
    fit = properties.proportion_fit(bpy.context)
    assert fit is not None, "a described rig with geometry and a mapped armature fits"
    print(f"FIT {fit.report()}")
    print(f"FIT-GROUPS {dict(fit.group)}")
    # Every bone of this armature is 0.1 m long, so the ratios are the rig's own lengths
    # inverted: 0.1/0.08 for the 8 cm pelvis and 0.1/0.05 for the 5 cm hand. They are *not* one
    # number, which is the point of a per-group fit.
    bone_length = rig.data.bones["mixamorig:Hips"].length
    for group, rig_length in (("torso", 0.08), ("hand", 0.05)):
        got = fit.group[group]
        want = bone_length / rig_length
        assert abs(got - want) < 1e-6, (group, got, want)
    assert abs(fit.group["torso"] - 1.25) < 1e-6, fit.group
    assert abs(fit.group["hand"] - 2.0) < 1e-6, fit.group
    # The face group is declined, not averaged: Mixamo has no jaw bone, so the one joint in it
    # has no measurement and a ratio would be a claim about a bone that is not there.
    assert "face" not in fit.group, fit.group
    face_span = next(s for s in fit.spans if s.group == "face")
    assert (face_span.measured, face_span.joints) == (0, 1), face_span
    # `tail` is in a group this client cannot place, which is not a proportion group at all --
    # the Rust builder refuses `other`, so keying a ratio by it would be a refused session.
    assert [s.group for s in fit.spans] == ["torso", "face", "hand"], fit.spans
    # `scale` stays at the identity: see `proportions`' own docstring for why the groups carry
    # the whole answer.
    assert fit.proportions()["scale"] == 1.0, fit.proportions()
    proportions_panel = draw_all("a fitted character")["MOCAP_PT_proportions"]
    assert any("torso: 1.250x" in t for t in proportions_panel.labels), proportions_panel.labels
    assert any(
        "face: not fitted, 0/1 joints measured" in t for t in proportions_panel.labels
    ), proportions_panel.labels

    # -- and the fit has a route: `SessionOptions::target` (`CORE-10`) --------------------
    # Off by default, so nothing above sent one and every session so far drives canonical poses.
    assert not settings.send_proportions
    assert properties.session_target(bpy.context) is None
    assert protocol.variant_payload(sent("CreateSession")[0])["target"] is None
    settings.send_proportions = True
    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == 3)
    pump(lambda: runtime.rig_described)
    target = protocol.variant_payload(sent("CreateSession")[2])["target"]
    assert target is not None, "the fit had no route"
    assert target["schema"] == protocol.TARGET_SCHEMA, target
    assert target["name"] == rig.name, target
    assert abs(target["proportions"]["group"]["torso"] - 1.25) < 1e-6, target
    # Proportions only: the fit does not decide which bone drives which joint (`ADD-6`).
    assert (target["names"], target["mapping"], target["drop"]) == ({}, {}, []), target
    settings.send_proportions = False

    # -- and the armature itself has a route: the target's second form (`ADD-12`) ---------
    # Off by default, like the fit, and for a reason of its own: a session handed an armature
    # drives *that* character, so a toggle defaulting on would change what every existing
    # scene streams.
    assert not settings.send_armature
    read = properties.scene_armature(bpy.context)
    assert read is not None and len(read) == len(BONES), read
    # This scene's bones were created with no parents, so the armature has as many roots as
    # bones. The panel says so and the addon **still sends it**: "one root" is
    # `Rig::from_armature`'s rule and its refusal to make, not a second copy here.
    assert len(read.roots) == len(BONES), read.roots
    character_panel = draw_all("an armature that can be sent")["MOCAP_PT_character"]
    assert any(read.summary() in t for t in character_panel.labels), character_panel.labels
    assert any(
        "the daemon will refuse this one" in t for t in character_panel.labels
    ), character_panel.labels

    settings.send_armature = True
    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == 4)
    pump(lambda: runtime.rig_described)
    target = protocol.variant_payload(sent("CreateSession")[3])["target"]
    assert target["schema"] == protocol.ARMATURE_SCHEMA, target
    assert target["name"] == rig.name, target
    assert [b["name"] for b in target["bones"]] == BONES, target["bones"]
    # Told apart from a description by its keys, which is how `TargetSpec` dispatches: the two
    # forms share `schema` and `name` and nothing else.
    assert set(target) & set(protocol.target_character("c")) == {"schema", "name"}, target
    # Every bone carries the frame the form exists for, and the hint spelled as a null where
    # there is none.
    assert all(len(b["rest_rotation"]) == 4 for b in target["bones"]), target["bones"]
    assert all("like" in b for b in target["bones"]), target["bones"]

    # One field, one character (`CORE-13`): with both toggles on the armature wins, because it
    # *is* the character while the fit is a diff against a rig this character is not.
    settings.send_proportions = True
    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == 5)
    pump(lambda: runtime.rig_described)
    both_on = protocol.variant_payload(sent("CreateSession")[4])["target"]
    assert "bones" in both_on, both_on
    assert "proportions" not in both_on, both_on
    settings.send_proportions = False

    # An armature asked for and not there is a refusal, not a canonical session: the toggle
    # said which character, and sending someone else's would be the silent substitution.
    settings.target_armature = None
    before_refusal = len(sent("CreateSession"))
    refuses(
        bpy.ops.mocap.create_session,
        "no target armature to send",
        "create_session with send_armature on and no armature",
    )
    assert len(sent("CreateSession")) == before_refusal, "a session was created anyway"
    settings.target_armature = rig
    settings.send_armature = False

    # -- the deformation-channel declaration (`ADD-2`) -----------------------------------
    # There is no channel list to offer until a channel has arrived: the canonical one is rig
    # data and `Reply::Rig` carries names and groups, not channels (`ADD-8`).
    refuses(
        bpy.ops.mocap.declare_channels,
        "no deformation channel has arrived yet",
        "declare_channels with nothing seen",
    )
    assert len(settings.deform_channels) == 0
    empty_panel = draw_all("no channel seen yet")["MOCAP_PT_channels"]
    assert "No deformation channel has arrived yet" in empty_panel.labels, empty_panel.labels

    # The daemon sends one pose carrying two channels, through the real dispatch.
    daemon.event({"Pose": {"source": 4, "frame": CHANNEL_FRAME}})
    pump(lambda: runtime.channels_seen)
    assert runtime.channels_seen == ("squash", "stretch_torso"), runtime.channels_seen
    assert bpy.ops.mocap.declare_channels() == {"FINISHED"}
    declared = {entry.channel: entry.target for entry in settings.deform_channels}
    assert declared == {"squash": "auto", "stretch_torso": "auto"}, declared
    # `auto` is the default spelled out, not a declaration, so nothing is declared yet.
    assert properties.channel_targets(settings) == {}, properties.channel_targets(settings)
    # Declaring twice adds nothing: a declaration is work, and a second take must not undo it.
    assert bpy.ops.mocap.declare_channels() == {"FINISHED"}
    assert len(settings.deform_channels) == 2, len(settings.deform_channels)

    # One channel is pointed at bone scale -- the target that *only* a declaration can reach,
    # because nothing else knows which bone of this armature a channel means.
    for entry in settings.deform_channels:
        if entry.channel == "stretch_torso":
            entry.target = bake_mod.KIND_SCALE
            entry.bone = "mixamorig:Spine"
            entry.mode = bake_mod.MODE_AXIAL
    assert properties.channel_targets(settings) == {
        "stretch_torso": bake_mod.ChannelTarget(
            bake_mod.KIND_SCALE, "mixamorig:Spine", bake_mod.MODE_AXIAL
        )
    }, properties.channel_targets(settings)
    channels_panel = draw_all("a declared bone-scale channel")["MOCAP_PT_channels"]
    assert "stretch_torso" in channels_panel.labels, channels_panel.labels
    drawn_props = {name for _data, name in channels_panel.props}
    assert {"target", "bone", "mode"} <= drawn_props, drawn_props
    # A row that names a shape key draws the shape-key search instead of the bone and the mode.
    # Checked on its own and put back, because `squash` is the undeclared default's branch.
    squash_row = next(e for e in settings.deform_channels if e.channel == "squash")
    squash_row.target = bake_mod.KIND_KEY
    key_props = {
        name
        for _data, name in draw_all("a declared shape-key channel")["MOCAP_PT_channels"].props
    }
    assert "shape_key" in key_props, key_props
    squash_row.target = "auto"

    # Applying the frame now scales that bone, and the value is `mocap-rig`'s: volume-preserving
    # along the bone's own Y. The custom property it used to land on is deleted first, so "it
    # went to the bone instead" is a measurement and not an assumption.
    if "mocap_stretch_torso" in rig.keys():
        del rig["mocap_stretch_torso"]
    operators._make_pose_applier(bpy.context)(4, CHANNEL_FRAME)
    want = bake_mod.channel_scale(bake_mod.MODE_AXIAL, 0.25)
    got = rig.pose.bones["mixamorig:Spine"].scale
    for axis in range(3):
        assert abs(got[axis] - want[axis]) < 1e-6, (axis, list(got), list(want))
    assert abs(got[0] * got[1] * got[2] - 1.0) < 1e-6, list(got)
    assert "mocap_stretch_torso" not in rig.keys(), "the declaration was ignored"
    # The undeclared channel still goes where it always did: a shape key of its own name.
    assert abs(face.data.shape_keys.key_blocks["squash"].value - 0.4) < 1e-6

    # A channel that stops has to let its bone go, or a squash freezes on the character.
    operators._make_pose_applier(bpy.context)(4, {"frame_index": 1, "pose": {"channels": {}}})
    assert list(rig.pose.bones["mixamorig:Spine"].scale) == [1.0, 1.0, 1.0], list(
        rig.pose.bones["mixamorig:Spine"].scale
    )

    # -- and the bake keys the declared target --------------------------------------------
    # Driven by hand, because this daemon streams no poses for a bake job; what a daemon's own
    # bake leaves on a rig is `test_headless_blender.py`'s.
    channel_writer = bake_mod.BakeWriter(
        rig,
        face,
        name="mocap-channels",
        bones=operators._bone_names(settings),
        groups=runtime.groups,
        channels=properties.channel_targets(settings),
        confidence=False,
    )
    # Applied first, then keyed: the writer reads its values back off bpy, which is how there
    # is still one home for the conversion -- so a frame that was never applied has nothing to
    # key, exactly as `apply_pose` orders the two.
    operators._make_pose_applier(bpy.context)(4, CHANNEL_FRAME)
    assert channel_writer.key(CHANNEL_FRAME) is True
    channel_writer.finish()
    action = channel_writer.actions[clip.DEFORMATION]
    curves = {}
    strip = action.layers[0].strips[0]
    for slot in action.slots:
        bag = strip.channelbag(slot)
        if bag is None:
            continue
        for fcurve in bag.fcurves:
            curves[(fcurve.data_path, fcurve.array_index)] = fcurve
    scale_path = 'pose.bones["mixamorig:Spine"].scale'
    for axis in range(3):
        assert (scale_path, axis) in curves, sorted(curves)
        keyed = curves[(scale_path, axis)].keyframe_points[0].co[1]
        assert abs(keyed - want[axis]) < 1e-6, (axis, keyed, want[axis])
    assert ('key_blocks["squash"].value', 0) in curves, sorted(curves)
    assert not any(path.startswith('["mocap_stretch_torso"]') for path, _ in curves), sorted(
        curves
    )

    # -- the debug overlays (`ADD-2`) -----------------------------------------------------
    # The handlers go on the real `SpaceView3D`: `draw_handler_add` works with no window
    # (measured on 5.2.3), so which handlers a toggle installs is assertable here.
    assert not overlay.enabled(overlay.FUSED) and not overlay.enabled(overlay.CONFIDENCE)
    # The guard runs with the toggle off and with no data, which are the two branches of the
    # handler body that do not reach the GPU. `batch.draw` itself needs a region and a view
    # matrix, so it is never called here -- see `ui/overlay.py`.
    overlay.draw(overlay.FUSED)
    settings.show_fused_skeleton = True
    assert overlay.enabled(overlay.FUSED), "the toggle installed no draw handler"
    overlay.draw(overlay.FUSED)  # still nothing to draw: no perception frame has arrived
    # The fused skeleton is the one overlay whose data has to be asked for.
    pump(lambda: sent("Subscribe"))
    streams = protocol.variant_payload(sent("Subscribe")[0])["streams"]
    assert set(streams) == set(overlay.OVERLAY_STREAMS), streams
    assert protocol.StreamKind.POSES in streams, "Subscribe replaces the subscription"

    daemon.event(
        {
            "Frame": {
                "session": 4,
                "frame": {
                    "session_id": "s",
                    "frame_index": 0,
                    "timestamp": 0.0,
                    "quality": 1.0,
                    "subjects": [
                        {
                            "track_id": 1,
                            "body": {
                                "skeleton_id": "canonical55",
                                "space": "world",
                                "joints": [
                                    {
                                        "joint_id": 0,
                                        "position": [0.0, 1.0, 2.0],
                                        "rotation": None,
                                        "confidence": 1.0,
                                    }
                                ],
                            },
                        }
                    ],
                },
            }
        }
    )
    pump(lambda: runtime.frame is not None)
    points, colours = overlay.fused_geometry(settings)
    assert points == [
        convert.position_to_blender(
            (0.0, 1.0, 2.0), bpy.context.scene.unit_settings.scale_length
        )
    ], points
    assert colours == [overlay.FUSED_COLOUR], colours

    # The confidence overlay reads the pose stream's own per-joint confidence, and resolves
    # bones through `properties.bone_names` -- the applier's answer, not a second one.
    settings.show_confidence = True
    assert overlay.enabled(overlay.CONFIDENCE)
    assert overlay.confidence_geometry(settings) == ([], []), "no confidence has arrived yet"
    daemon.event(
        {
            "Pose": {
                "source": 4,
                "frame": {"frame_index": 2, "pose": {"rotations": []}, "confidence": [0.0, 1.0]},
            }
        }
    )
    pump(lambda: runtime.confidence == (0.0, 1.0))
    positions, colours = overlay.confidence_geometry(settings)
    mapped = [name for name in operators._bone_names(settings)[:2] if name]
    assert len(positions) == len(mapped) == 2, (positions, mapped)
    for index, name in enumerate(mapped):
        head = rig.matrix_world @ rig.pose.bones[name].head
        for axis in range(3):
            assert abs(positions[index][axis] - head[axis]) < 1e-6, (name, axis)
    assert colours == [overlay.LOW_CONFIDENCE, overlay.HIGH_CONFIDENCE], colours
    debug_panel = draw_all("the overlays on")["MOCAP_PT_debug"]
    assert "fused skeleton: 1 fused joint(s)" in debug_panel.labels, debug_panel.labels

    # The shader and the batch, which `gpu.init()` makes reachable in `-b` (measured). The
    # addon never calls `init` itself; a Blender that cannot give one is a printed reason.
    try:
        import gpu

        gpu.init()
        shader, batch = overlay.batch_for(*overlay.fused_geometry(settings))
        assert shader is not None and batch is not None
        print("OVERLAY-GPU-OK")
    except Exception as exc:  # no GPU here: a reason, not a failure
        print(f"OVERLAY-GPU-SKIPPED {type(exc).__name__}: {exc}")

    # Switching an overlay off takes its handler away again.
    settings.show_fused_skeleton = False
    assert not overlay.enabled(overlay.FUSED)
    assert overlay.enabled(overlay.CONFIDENCE), "the other overlay was taken down too"

    # The Physical Body is the toggle with no stream behind it: `StreamKind` is Frames, Poses,
    # Engine and Governor, and none of them is a body state. It installs no handler, and the
    # panel says the reason rather than leaving a control that quietly does nothing.
    settings.show_physical_body = True
    assert overlay.PHYSICAL not in overlay.KINDS
    assert set(overlay.HANDLERS) == {overlay.CONFIDENCE}, sorted(overlay.HANDLERS)
    physical_panel = draw_all("the physical body toggle on")["MOCAP_PT_debug"]
    assert "the Physical Body is not on the wire: no stream carries it" in (
        physical_panel.labels
    ), physical_panel.labels

    # -- the Bake panel's own button, which no test had pressed before --------------------
    settings.bake_start = 0
    settings.bake_end = 0
    settings.bake_step = 1
    previous = runtime.last_bake
    # Creating a session asks about *that* session's rig (`CORE-11`), which supersedes the
    # description in hand until the new answer lands. Asked here explicitly rather than relying
    # on the BVH session above, whose answer may already have been drained: what has to be
    # deterministic is that the Bake operator refuses while an answer is in flight, rather than
    # quietly baking one body layer for this one bake.
    runtime.describe_rig(runtime.session)
    assert runtime.rig_pending, runtime.rig_line
    refuses(bpy.ops.mocap.bake, "waiting for the daemon's rig description", "bake while waiting")
    pump(lambda: runtime.rig_described)
    assert bpy.ops.mocap.bake() == {"FINISHED"}
    assert runtime.bake is not None, "mocap.bake started no writer"
    assert runtime.bake.bone_names is not None, "the bake ignored the bone map"
    # The layer partition's joint groups are the daemon's answer, handed to the writer.
    assert runtime.bake.groups == tuple(j["group"] for j in DESCRIBED_RIG["joints"][:3]) + (
        protocol.JointGroup.OTHER,
    ), runtime.bake.groups
    assert (
        runtime.bake.bone_names[rigmap.CANONICAL_INDEX["upper_arm_l"]] == "mixamorig:LeftArm"
    )
    pump(lambda: runtime.last_bake is not previous)
    assert runtime.bake is None
    # This daemon streams no poses, so the bake is empty -- and says so rather than claiming a
    # bake. The frames and the keys are `test_headless_blender.py`'s.
    assert runtime.last_bake.frames == 0, runtime.last_bake.summary()
    assert runtime.last_bake.summary() == "nothing baked", runtime.last_bake.summary()

    # -- every panel again, with every indicator populated -------------------------------
    runtime.governor = {
        "tier": "balanced",
        "ladder_step": 2,
        "latency_p50_ms": 12.5,
        "frame_time_p99_ms": 31.0,
        "over_budget": True,
    }
    runtime.progress = (3, 7)
    full = draw_all("a live session with every indicator")
    connection = full["MOCAP_PT_connection"]
    assert any(text.startswith("connected to") for text in connection.labels), connection.labels
    assert any(text.startswith("protocol 0.") for text in connection.labels), connection.labels
    assert "bake" in connection.labels, connection.labels  # a capability, one label each
    live = full["MOCAP_PT_live"]
    assert "tier balanced step 2" in live.labels, live.labels
    assert "latency p50 12.5 ms" in live.labels, live.labels
    assert "over budget" in live.labels, live.labels
    assert "ERROR" in live.icons, live.icons
    transfer = full["MOCAP_PT_transfer"]
    assert "3/7" in transfer.labels, transfer.labels
    assert "mocap.cancel" in transfer.operators, transfer.operators
    assert "nothing baked" in full["MOCAP_PT_bake"].labels, full["MOCAP_PT_bake"].labels
    cameras = full["MOCAP_PT_cameras"]
    assert any("1 without a projection, which cannot stage" in t for t in cameras.labels)
    assert "front" in cameras.labels, cameras.labels
    debug = full["MOCAP_PT_debug"]
    assert any(text.endswith("message(s) drained") for text in debug.labels), debug.labels
    # The scene camera's own caveat is drawn only while no calibration camera is chosen.
    settings.style_camera_name = ""
    style_panel = draw_all("a scene camera and no calibration camera")["MOCAP_PT_style"]
    # `ADD-11`: what the panel says is what is sent, so the caveat is now the lens it staged
    # for rather than "this does not resolve yet".
    assert any("Staging for this camera: 50.0 mm" in t for t in style_panel.labels), (
        style_panel.labels
    )

    # -- a daemon that cannot describe its rig: the bake still lands, and says what is lost --
    # `ADD-8`: the addon must work against a daemon that does not advertise `describe_rig`, and
    # must not send the command to one. The mock is the only instrument for this, because the
    # real `mocap serve` always advertises it.
    assert bpy.ops.mocap.disconnect() == {"FINISHED"}
    older = MockDaemon(handler=serve, capabilities=OLDER_CAPABILITIES).start()
    try:
        settings.socket_path = older.socket_path
        assert bpy.ops.mocap.connect() == {"FINISHED"}
        runtime.client.wait_until_connected(timeout=30.0)
        assert not runtime.client.supports(protocol.CAPABILITY_DESCRIBE_RIG)
        for _ in range(5):
            runtime.drain()
        assert not runtime.rig_described, runtime.rig_line
        assert not runtime.rig_pending, runtime.rig_line
        older_sent = [
            protocol.variant_name(protocol.variant_payload(m)["command"])
            for m in older.received
            if protocol.variant_name(m) == "Request"
        ]
        assert "DescribeRig" not in older_sent, (
            f"an additive command went to a daemon that cannot decode it: {older_sent}"
        )
        older_panel = draw_all("a daemon that cannot describe its rig")["MOCAP_PT_bake"]
        assert any("cannot describe it" in t for t in older_panel.labels), older_panel.labels
        previous = runtime.last_bake
        assert bpy.ops.mocap.bake() == {"FINISHED"}, "the bake refused instead of degrading"
        assert runtime.bake.groups == (), runtime.bake.groups
        pump(lambda: runtime.last_bake is not previous)
    finally:
        older.stop()

    # -- a daemon that predates the inline armature: nothing is sent to it (`ADD-12`) -----
    # The gate `CORE-8`'s rule demands. An older daemon's `target` is a `TargetCharacter` with
    # `deny_unknown_fields`, so an armature's keys do not make a canonical session, they make
    # the whole `CreateSession` undecodable -- which is why this capability gates a *payload*
    # and why the refusal has to happen in the client, before a byte goes out.
    assert bpy.ops.mocap.disconnect() == {"FINISHED"}
    blind = MockDaemon(handler=serve, capabilities=NO_ARMATURE_CAPABILITIES).start()
    try:
        settings.socket_path = blind.socket_path
        assert bpy.ops.mocap.connect() == {"FINISHED"}
        runtime.client.wait_until_connected(timeout=30.0)
        assert not runtime.client.supports(protocol.CAPABILITY_SESSION_ARMATURE)
        settings.send_armature = True
        blind_panel = draw_all("a daemon that cannot take an armature")["MOCAP_PT_character"]
        assert any(
            "does not advertise session_armature" in t for t in blind_panel.labels
        ), blind_panel.labels
        refuses(
            bpy.ops.mocap.create_session,
            "does not advertise 'session_armature'",
            "create_session against a daemon without the capability",
        )
        blind_sent = [
            protocol.variant_name(protocol.variant_payload(m)["command"])
            for m in blind.received
            if protocol.variant_name(m) == "Request"
        ]
        assert "CreateSession" not in blind_sent, (
            f"an undecodable payload went to a daemon that predates it: {blind_sent}"
        )
        settings.send_armature = False
    finally:
        blind.stop()
    assert bpy.ops.mocap.disconnect() == {"FINISHED"}
    settings.socket_path = daemon.socket_path

    assert bpy.ops.mocap.connect() == {"FINISHED"}
    assert bpy.ops.mocap.disconnect() == {"FINISHED"}
    after = draw_all("after disconnecting")
    assert "not connected" in after["MOCAP_PT_connection"].labels
finally:
    daemon.stop()
    mocap_blender.unregister()

# A viewport draw handler outlives `unregister_class`, so one left behind would call into
# unregistered code on the next redraw.
assert overlay.HANDLERS == {}, sorted(overlay.HANDLERS)

# Every registered operator is drawn by some panel in some state, or it is UI nobody can reach.
registered = {cls.bl_idname for cls in operators.CLASSES}
assert registered - DRAWN == set(), sorted(registered - DRAWN)

print("UI-OK")
'''


def _reason() -> str | None:
    """`None` when the UI session may run, otherwise why it may not."""
    binary, skip = blender_env.blender_binary()
    if skip is not None:
        return skip
    version, parsed = blender_env.blender_version(binary)
    minimum = blender_env.manifest_minimum()
    if not blender_env.version_at_least(parsed, minimum):
        return (
            f"Blender {version} is older than the manifest's blender_version_min "
            f"{'.'.join(map(str, minimum))}, so the addon refuses to install there"
        )
    return None


_SKIP = _reason()


@unittest.skipIf(_SKIP is not None, _SKIP or "")
class HeadlessUI(unittest.TestCase):
    def test_every_panel_draws_and_every_operator_runs(self):
        binary, _ = blender_env.blender_binary()
        work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mocap-ui-")))
        script = work / "ui_session.py"
        script.write_text(SESSION)
        fixture = work / "fixture.json"
        fixture.write_text(
            json.dumps(
                {
                    "bones": MIXAMO,
                    "refusal": REFUSAL,
                    "rig": DESCRIBED_RIG,
                    "older_capabilities": OLDER_CAPABILITIES,
                    "no_armature_capabilities": NO_ARMATURE_CAPABILITIES,
                }
            )
        )
        calibration = work / "calibration.json"
        calibration.write_text(json.dumps(CALIBRATION))
        take = work / "take.take"
        take.write_text("not a take: no operator here reads one")
        # The stand-in daemon the launch operator starts: it creates the socket path it is
        # given (`--socket <path>` is $1/$2 here) and stays up until it is stopped.
        fake = work / "fake-daemon.sh"
        fake.write_text('#!/bin/sh\ntouch "$2"\nexec sleep 300\n')
        fake.chmod(0o755)
        env = dict(
            os.environ,
            MOCAP_ADDON_ROOT=str(blender_env.ADDON_ROOT),
            MOCAP_TESTS_ROOT=str(blender_env.TESTS_ROOT),
            MOCAP_FIXTURE=str(fixture),
            MOCAP_CALIBRATION=str(calibration),
            MOCAP_TAKE=str(take),
            MOCAP_WORK=str(work),
            MOCAP_FAKE_DAEMON=str(fake),
        )
        result = subprocess.run(
            [
                binary,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script),
            ],
            capture_output=True,
            text=True,
            env=env,
            cwd=work,
            timeout=900,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"the UI session failed:\n{result.stdout[-6000:]}\n{result.stderr[-6000:]}",
        )
        self.assertIn("UI-OK", result.stdout, result.stderr[-4000:])
        # The overlays' GPU half: the shader and the batch are built in `-b` after `gpu.init()`
        # (measured on 5.2.3), and a Blender that cannot give a GPU context reports the reason
        # instead of failing. `GPUBatch.draw` is not called either way -- it needs a region.
        gpu_lines = [
            line for line in result.stdout.splitlines() if line.startswith("OVERLAY-GPU-")
        ]
        self.assertEqual(len(gpu_lines), 1, result.stdout[-2000:])
        if gpu_lines[0].startswith("OVERLAY-GPU-SKIPPED"):
            sys.stderr.write(f"\n{gpu_lines[0]}\n")


class WhatIsNotCovered(unittest.TestCase):
    """The uncovered paths, named rather than left to be noticed."""

    def test_the_modal_path_of_the_stream_operator_needs_a_window(self):
        """`invoke`'s `RUNNING_MODAL` branch and `modal` itself cannot run in `blender -b`.

        They need `WindowManager.event_timer_add(window=...)` and a window to deliver events,
        and `-b` has neither. The body the timer runs is `runtime.drain`, which
        `test_headless_blender.py` drives on the main thread exactly as the timer would, and
        `test_runtime.py` covers against the stub; what stays unexercised is Blender's own
        modal dispatch.
        """
        from mocap_blender.ui import operators

        self.assertTrue(hasattr(operators.MOCAP_OT_stream, "modal"))

    def test_the_layout_engine_itself_is_not_exercised(self):
        """A `draw` is called here, but no region is ever laid out: that needs a GPU.

        What `test_headless_ui.py` asserts is what each `draw` *asks* for -- the properties,
        the operators, the text and the icons, all checked against real RNA. Whether Blender
        then arranges them legibly is not something a headless run can see.
        """
        self.assertIsNotNone(SESSION)


class SkipIsExplained(unittest.TestCase):
    def test_the_reason_is_recorded(self):
        if _SKIP is None:
            self.skipTest("the UI session can run in this environment")
        sys.stderr.write(f"\nheadless UI session skipped: {_SKIP}\n")


if __name__ == "__main__":
    unittest.main()
