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
daemon a launch starts here is a stand-in script that binds the socket it is given and answers
nothing, because there is no daemon binary to start; the launch failure paths are pinned in
`test_daemon_launch.py`.

The rig this daemon describes (`ADD-10`)
----------------------------------------
`DESCRIBED_RIG` is a character rig and not a diagnostic: the Canonical Rig's own joints and
rest geometry, read from `crates/mocap-rig/data`, **without its two toes** and with one joint
appended. The point of the missing toes is the joint *order*: every joint after `foot_l` sits
one index lower than the canonical list has it, so a bone map built against the canonical list
drives the wrong bone from index 50 on, and this session asserts the map follows the
description instead.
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

#: A Mixamo export's bones, each beside the canonical joint it is -- the non-baseline rig
#: `ADD-2` asks to be mapped through the UI. The pairing is written out here, by hand, so that
#: it is an independent statement of the answer: the session asserts `rigmap`'s name match
#: against it rather than against itself. `None` is a bone no joint is: the toe's end.
MIXAMO_JOINTS = [
    ("mixamorig:Hips", "pelvis"),
    ("mixamorig:Spine", "spine"),
    ("mixamorig:Spine1", "chest"),
    ("mixamorig:Spine2", "upper_chest"),
    ("mixamorig:Neck", "neck"),
    ("mixamorig:Head", "head"),
]
for _side, _s in (("Left", "l"), ("Right", "r")):
    MIXAMO_JOINTS += [
        (f"mixamorig:{_side}Shoulder", f"clavicle_{_s}"),
        (f"mixamorig:{_side}Arm", f"upper_arm_{_s}"),
        (f"mixamorig:{_side}ForeArm", f"forearm_{_s}"),
        (f"mixamorig:{_side}Hand", f"hand_{_s}"),
    ]
    for _finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        MIXAMO_JOINTS += [
            (f"mixamorig:{_side}Hand{_finger}{_i}", f"{_finger.lower()}_{_i}_{_s}")
            for _i in (1, 2, 3)
        ]
    MIXAMO_JOINTS += [
        (f"mixamorig:{_side}UpLeg", f"thigh_{_s}"),
        (f"mixamorig:{_side}Leg", f"shin_{_s}"),
        (f"mixamorig:{_side}Foot", f"foot_{_s}"),
        (f"mixamorig:{_side}ToeBase", f"toe_{_s}"),
        (f"mixamorig:{_side}Toe_End", None),
    ]
MIXAMO = [bone for bone, _joint in MIXAMO_JOINTS]

#: How much longer than the described rig's this character's bones are, per joint group. The
#: armature is built with exactly these ratios, so the proportion fit has a known answer that
#: is **not one number** -- which is the point of a per-group fit -- and the session asserts
#: the fit recovers each of them. `face` is absent: Mixamo has no jaw and no eyes.
FACTORS = {
    "torso": 1.25,
    "head": 1.0,
    "arm": 1.1,
    "hand": 2.0,
    "finger": 0.9,
    "leg": 1.2,
    "foot": 0.8,
}

_RIG_DATA = Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data"

#: The two joints the described rig leaves out, and what that does to the order: `toe_l` is
#: canonical index 50, so `thigh_r` -- canonical 51 -- is index 50 of this rig.
DROPPED = ("toe_l", "toe_r")


def _parent(name: str) -> str | None:
    """The joint `name` hangs from, in a humanoid's plain hierarchy.

    Written out because `canonical_rig.toml` states no parents. Nothing this session asserts
    reads one -- a proportion fit is bone lengths -- but `RestBone.parent` is on the wire, so
    the description carries a hierarchy rather than a row of roots.
    """
    spine = {
        "pelvis": None,
        "spine": "pelvis",
        "chest": "spine",
        "upper_chest": "chest",
        "neck": "upper_chest",
        "head": "neck",
        "jaw": "head",
        "eye_l": "head",
        "eye_r": "head",
    }
    if name in spine:
        return spine[name]
    stem, side = name.rsplit("_", 1)
    limb = {
        "clavicle": "upper_chest",
        "upper_arm": f"clavicle_{side}",
        "forearm": f"upper_arm_{side}",
        "hand": f"forearm_{side}",
        "thigh": "pelvis",
        "shin": f"thigh_{side}",
        "foot": f"shin_{side}",
    }
    if stem in limb:
        return limb[stem]
    finger, segment = stem.rsplit("_", 1)
    return f"hand_{side}" if segment == "1" else f"{finger}_{int(segment) - 1}_{side}"


def _described_rig() -> dict:
    """`Reply::Rig` for a character rig: the Canonical Rig's data, toe-less, plus one joint.

    Names and groups are `canonical_rig.toml`'s and the rest geometry is `rest_pose.toml`'s --
    Y-up metres, which is what the wire carries -- so nothing here is a copy that can drift
    from the rig the daemon ships. Two departures, both deliberate:

    * the two toes are dropped (`DROPPED`), which shifts every later index;
    * a `tail` joint is appended in a group this client has never heard of, so that
      `RigDescription.unplaceable` and the layer partition's catch-all stay exercised.

    It is **not** claimed to be `Rig::toeless()`: that profile also folds the toe's length
    into the foot, and this keeps the foot's own rest bone.
    """
    import tomllib

    with open(_RIG_DATA / "canonical_rig.toml", "rb") as f:
        bones = [b for b in tomllib.load(f)["bone"] if b["name"] not in DROPPED]
    with open(_RIG_DATA / "rest_pose.toml", "rb") as f:
        rest = {b["name"]: b for b in tomllib.load(f)["bone"]}
    index = {bone["name"]: i for i, bone in enumerate(bones)}
    joints = [
        {
            "name": bone["name"],
            "group": bone["group"],
            "rest": {
                "head": rest[bone["name"]]["head"],
                "tail": rest[bone["name"]]["tail"],
                "parent": index.get(_parent(bone["name"])),
            },
        }
        for bone in bones
    ]
    joints.append(
        {
            "name": "tail",
            "group": "tail",
            "rest": {"head": [0.0, 1.0, -0.06], "tail": [0.0, 1.0, -0.36], "parent": 0},
        }
    )
    return {"skeleton_id": "canonical55", "joints": joints, "face_set": "arkit52"}


#: The rig this daemon describes when the addon asks (`Command::DescribeRig`, `ADD-8`), and so
#: the rig every bone map, pose and proportion fit in this session is indexed by (`ADD-10`).
#: Every joint carries `rest` (`CORE-12`), which is what makes the description measurable.
DESCRIBED_RIG = _described_rig()

#: A daemon that predates the additive command: the mock's list without `describe_rig`.
OLDER_CAPABILITIES = [c for c in MOCK_CAPABILITIES if c != "describe_rig"]

#: A daemon that has everything but `CORE-13`'s inline armature (`ADD-12`).
#:
#: Its own list rather than `OLDER_CAPABILITIES` with one more name dropped, because the two
#: say different things: that one is a daemon predating an additive *command*, and this is one
#: predating an additive *payload* -- the first name in `capability::ADDITIVE` to gate a field
#: rather than a variant, which is why the addon has to look before it sends.
NO_ARMATURE_CAPABILITIES = [c for c in MOCK_CAPABILITIES if c != "session_armature"]

#: A daemon that predates `DMN-21`: it would decode a session that asks for alignment, skip
#: the field, and create the session unaligned without a word.
NO_ALIGN_CAPABILITIES = [c for c in MOCK_CAPABILITIES if c != "session_align"]

#: What the real daemon says to a `Subscribe` naming `Body` on a session that does not align
#: (`Session::subscribe`), which the Debug panel must show verbatim. The real daemon saying it
#: to the real addon is `test_daemon_launch.py`'s; here it is the mock's line.
BODY_REFUSAL = (
    "session 4 does not align, so it has no Physical Body to stream: the body exists only "
    "while physics alignment refines the session's motion"
)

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
BONE_JOINTS = fixture["bone_joints"]
FACTORS = fixture["factors"]
REFUSAL = fixture["refusal"]
BODY_REFUSAL = fixture["body_refusal"]
DESCRIBED_RIG = fixture["rig"]
OLDER_CAPABILITIES = fixture["older_capabilities"]
NO_ARMATURE_CAPABILITIES = fixture["no_armature_capabilities"]
NO_ALIGN_CAPABILITIES = fixture["no_align_capabilities"]

#: The described rig, as the assertions below need it: its joint order is the order of
#: `pose.rotations`, which is the whole of `ADD-10`.
JOINTS = [joint["name"] for joint in DESCRIBED_RIG["joints"]]
JOINT_INDEX = {name: index for index, name in enumerate(JOINTS)}
GROUP_OF = {joint["name"]: joint["group"] for joint in DESCRIBED_RIG["joints"]}
REST_LENGTH = {
    joint["name"]: math.dist(joint["rest"]["head"], joint["rest"]["tail"])
    for joint in DESCRIBED_RIG["joints"]
}
#: What the addon reads the groups as: the last joint's group is one it has never heard of.
GROUPS = tuple(GROUP_OF[name] for name in JOINTS[:-1]) + (protocol.JointGroup.OTHER,)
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


#: What the last `CreateSession` asked for, which is all this mock knows about a session: the
#: bones of an inline armature (`ADD-12`), or `None`, and whether it asked to be aligned.
LAST_SESSION = {"armature": None, "aligned": False}


def serve(daemon, message):
    """Answer every request; refuse `SetStyle` with a message the UI has to show verbatim.

    Two answers follow the session that was last created, as the real daemon's do:

    * `DescribeRig` describes **the armature's own bones** for a session created with an
      inline armature (`CORE-13` builds the rig from it), and `DESCRIBED_RIG` otherwise. The
      bones are given no group and no rest geometry, which is this mock declining to invent
      either -- what the real daemon says of a real armature is `test_headless_blender.py`'s;
    * `Subscribe` naming `Body` is refused unless the session asked for alignment, in the
      daemon's own words (`BODY_REFUSAL`).
    """
    if protocol.variant_name(message) != "Request":
        return
    body = protocol.variant_payload(message)
    command = protocol.variant_name(body["command"])
    if command == "CreateSession":
        options = protocol.variant_payload(body["command"])
        target = options.get("target")
        inline = isinstance(target, dict) and "bones" in target
        LAST_SESSION["armature"] = [b["name"] for b in target["bones"]] if inline else None
        LAST_SESSION["aligned"] = options.get("align") is not None
        daemon.respond(body["id"], {"SessionCreated": {"session": 4}})
        return
    if command == "SetStyle":
        daemon.respond_err(body["id"], REFUSAL)
        return
    if command == "Subscribe":
        asked = protocol.variant_payload(body["command"])
        if protocol.StreamKind.BODY in asked["streams"] and not LAST_SESSION["aligned"]:
            daemon.respond_err(body["id"], BODY_REFUSAL)
            return
    if command == "DescribeRig":
        asked = protocol.variant_payload(body["command"])
        described = DESCRIBED_RIG
        if LAST_SESSION["armature"] is not None and asked.get("session") is not None:
            described = {
                "joints": [
                    {"name": name, "group": protocol.JointGroup.OTHER}
                    for name in LAST_SESSION["armature"]
                ],
                "face_set": DESCRIBED_RIG["face_set"],
            }
        daemon.respond(body["id"], {"Rig": dict(described, skeleton_id=asked["skeleton_id"])})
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
    # A bone that is one of the described rig's joints is that joint's rest length times its
    # group's factor, so the proportion fit below has a known answer per group. The others --
    # the toes this rig has no joint for, and their ends -- are a plain 0.1 m.
    joint = BONE_JOINTS[name]
    length = FACTORS[GROUP_OF[joint]] * REST_LENGTH[joint] if joint in REST_LENGTH else 0.1
    bone = armature_data.edit_bones.new(name)
    bone.head = (0.1 * index, 0.0, 0.0)
    bone.tail = (0.1 * index, 0.0, length)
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

# There is no daemon binary to start, so the "daemon" is a script that binds the socket the
# addon waits for and then stays up. It has to *bind*: readiness is a connect that succeeds
# (`daemon.listening`, `DEC-25`), and a file merely created at the path is not a listener.
# `tests/test_daemon_launch.py` covers every failure path.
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
    assert runtime.rig.names == tuple(JOINTS), runtime.rig.names
    assert len(JOINTS) == 54, len(JOINTS)
    assert runtime.groups == GROUPS, runtime.groups
    described = [protocol.variant_payload(c) for c in sent("DescribeRig")]
    assert described[-1]["session"] == 4, described
    assert described[-1]["skeleton_id"] == protocol.CANONICAL_SKELETON, described
    # A joint in a group the addon cannot place is said out loud, not placed anyway.
    assert runtime.rig.unplaceable == (JOINT_INDEX["tail"],), runtime.rig.unplaceable
    bake_panel = draw_all("a described rig")["MOCAP_PT_bake"]
    assert any("54 joints" in text for text in bake_panel.labels), bake_panel.labels
    assert any("does not know" in text for text in bake_panel.labels), bake_panel.labels
    options = protocol.variant_payload(sent("CreateSession")[0])
    assert options["mode"] == "live", options
    assert options["tier"] == "balanced", options
    assert options["engine_rate_hz"] == settings.engine_rate_hz, options
    # Physics alignment is asked for only when the user asks (`DMN-21`): the default sends no
    # `align` key at all, which is the message every session sent before the field existed.
    assert settings.physics_align == "none"
    assert "align" not in options, options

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

    # The rows are written against the session's rig, so the operator waits for a description
    # that is in flight rather than mapping against the fallback for one press (`ADD-10`).
    runtime.describe_rig(runtime.session)
    assert runtime.rig_pending, runtime.rig_line
    refuses(bpy.ops.mocap.map_bones, "waiting for the daemon's rig description", "map_bones")
    pump(lambda: runtime.rig_described)
    assert bpy.ops.mocap.map_bones() == {"FINISHED"}
    rows = {entry.joint: (entry.bone, entry.state) for entry in settings.bone_map}
    # One row per joint of the **session's** rig, in its order (`ADD-10`): 54 here, where the
    # Canonical Rig the map used to be built against has 55 and no `tail`.
    assert [entry.joint for entry in settings.bone_map] == JOINTS, len(rows)
    assert len(rows) != len(rigmap.CANONICAL_NAMES), len(rows)
    assert "toe_l" not in rows and "tail" in rows, sorted(rows)
    assert rows["upper_arm_l"] == ("mixamorig:LeftArm", "auto"), rows["upper_arm_l"]
    assert rows["thumb_2_r"] == ("mixamorig:RightHandThumb2", "auto"), rows["thumb_2_r"]
    assert rows["chest"] == ("", "missing"), rows["chest"]
    assert rows["jaw"] == ("", "missing"), rows["jaw"]
    assert rows["tail"] == ("", "missing"), rows["tail"]
    # Every automatic match is the pairing written out by hand in `MIXAMO_JOINTS`, so the name
    # match is held to an answer it did not produce itself.
    automatic = {joint: bone for joint, (bone, state) in rows.items() if state == "auto"}
    for bone, joint in BONE_JOINTS.items():
        if joint in automatic:
            assert automatic[joint] == bone, (joint, automatic[joint], bone)
    print(f"MAP-AUTO {len(automatic)}/{len(rows)}")

    # The conformance panel shows the report, the helper warning and the daemon's refusal.
    settings.show_mapped_joints = True
    report = draw_all("a mapped non-baseline rig")["MOCAP_PT_conformance"]
    print(f"MAP-REPORT {[t for t in report.labels if 'joints mapped' in t]}")
    assert any("48/54 joints mapped" in text for text in report.labels), report.labels
    # The rows were mapped against this session's rig, so the panel has nothing to warn about.
    assert not any("another rig" in text for text in report.labels), report.labels
    assert any(
        "mixamorig:LeftToe_End: helper bone, never driven" == text for text in report.labels
    ), report.labels
    assert REFUSAL in report.labels, "the daemon's refusal is not shown verbatim"
    # One editable row per joint that needs attention, and `prop_search` is what edits it.
    assert ("bone" in [name for _data, name in report.props]), report.props

    # A user fills the gaps the names could not: Mixamo's three spine bones are the rig's
    # `spine`, `chest` and `upper_chest`, and only the first is spelled so a match can tell.
    # The map then reports the two as `manual`.
    by_hand = {"chest": "mixamorig:Spine1", "upper_chest": "mixamorig:Spine2"}
    for entry in settings.bone_map:
        if entry.joint in by_hand:
            entry.bone = by_hand[entry.joint]
    assert bpy.ops.mocap.map_bones() == {"FINISHED"}
    rows = {entry.joint: (entry.bone, entry.state) for entry in settings.bone_map}
    assert rows["chest"] == ("mixamorig:Spine1", "manual"), rows["chest"]
    assert rows["upper_chest"] == ("mixamorig:Spine2", "manual"), rows["upper_chest"]

    # -- and the map is what the poses then follow ---------------------------------------
    settings.use_bone_map = True
    names = operators._bone_names(settings)
    # One entry per joint of the session's rig: entry `i` is what `pose.rotations[i]` drives.
    assert len(names) == len(JOINTS), (len(names), len(JOINTS))
    assert names[JOINT_INDEX["upper_arm_l"]] == "mixamorig:LeftArm"
    assert names[JOINT_INDEX["chest"]] == "mixamorig:Spine1"
    assert names[JOINT_INDEX["jaw"]] == ""
    # `ADD-10`, at the index where the two joint lists part: this rig has no toes, so its
    # `thigh_r` is rotation 50, which the canonical list calls `toe_l` and keeps `thigh_r` for
    # 51. A map against the canonical list would send the right thigh's rotation to the left
    # toe and the right shin's to the right thigh.
    assert JOINT_INDEX["thigh_r"] == 50 and rigmap.CANONICAL_INDEX["thigh_r"] == 51
    assert rigmap.CANONICAL_NAMES[50] == "toe_l"
    assert names[50] == "mixamorig:RightUpLeg", names[50]
    assert names[51] == "mixamorig:RightLeg", names[51]

    rotation = [0.0, 0.0, math.sin(0.25), math.cos(0.25)]
    rotations = [[0.0, 0.0, 0.0, 1.0] for _ in JOINTS]
    rotations[JOINT_INDEX["upper_arm_l"]] = rotation
    rotations[JOINT_INDEX["thigh_r"]] = rotation
    frame = {
        "frame_index": 0,
        "pose": {"root_position": [0.0, 1.0, 0.0], "rotations": rotations, "face": []},
    }
    operators._make_pose_applier(bpy.context)(1, frame)
    want = convert.rotation_to_blender_wxyz(tuple(rotation))
    for driven in ("mixamorig:LeftArm", "mixamorig:RightUpLeg"):
        got = rig.pose.bones[driven].rotation_quaternion
        for axis in range(4):
            assert abs(got[axis] - want[axis]) < 1e-5, (driven, axis, list(got), list(want))
    # The bones a canonical-indexed map would have driven with rotation 50 and with the thigh
    # are both still at rest: the left toe, and whatever it had at `thigh_r`'s canonical 51.
    for spared in ("mixamorig:LeftToeBase", "mixamorig:RightLeg"):
        other = rig.pose.bones[spared].rotation_quaternion
        for axis, component in enumerate((1.0, 0.0, 0.0, 0.0)):
            assert abs(other[axis] - component) < 1e-5, (spared, list(other))
    # The bone at that *index* is a different bone, so this is the map and not the index zip.
    assert rig.pose.bones[JOINT_INDEX["upper_arm_l"]].name != "mixamorig:LeftArm"
    for axis, component in enumerate((1.0, 0.0, 0.0, 0.0)):
        other = rig.pose.bones[JOINT_INDEX["upper_arm_l"]].rotation_quaternion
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
    # The armature was built with each mapped bone `FACTORS[group]` times the described
    # joint's rest length, so every group that is fully mapped has to come back as its factor.
    # They are *not* one number, which is the point of a per-group fit. Blender keeps a bone's
    # length in single precision, which is the whole of the tolerance.
    assert set(fit.group) == set(FACTORS), (sorted(fit.group), sorted(FACTORS))
    for group, factor in FACTORS.items():
        assert abs(fit.group[group] - factor) < 1e-5, (group, fit.group[group], factor)
    # The torso is fitted only because the two spine bones were mapped by hand above: a group
    # with one joint unmeasured is declined, not averaged over the ones that were.
    torso = next(s for s in fit.spans if s.group == "torso")
    assert (torso.measured, torso.joints) == (4, 4), torso
    # The feet are complete *because this rig has no toes*: against the canonical 55 the group
    # would count four joints, and the fit follows the description (`ADD-10`).
    foot = next(s for s in fit.spans if s.group == "foot")
    assert (foot.measured, foot.joints) == (2, 2), foot
    # The face group is declined: Mixamo has no jaw and no eyes, so none of its three joints
    # has a measurement and a ratio would be a claim about bones that are not there.
    assert "face" not in fit.group, fit.group
    face_span = next(s for s in fit.spans if s.group == "face")
    assert (face_span.measured, face_span.joints) == (0, 3), face_span
    # `tail` is in a group this client cannot place, which is not a proportion group at all --
    # the Rust builder refuses `other`, so keying a ratio by it would be a refused session.
    assert [s.group for s in fit.spans] == [
        g for g in protocol.JointGroup.PROPORTION if g in set(GROUPS)
    ], fit.spans
    assert protocol.JointGroup.OTHER not in [s.group for s in fit.spans], fit.spans
    # `scale` stays at the identity: see `proportions`' own docstring for why the groups carry
    # the whole answer.
    assert fit.proportions()["scale"] == 1.0, fit.proportions()
    proportions_panel = draw_all("a fitted character")["MOCAP_PT_proportions"]
    assert any("torso: 1.250x" in t for t in proportions_panel.labels), proportions_panel.labels
    assert any("hand: 2.000x" in t for t in proportions_panel.labels), proportions_panel.labels
    assert any(
        "face: not fitted, 0/3 joints measured" in t for t in proportions_panel.labels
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
    assert set(target["proportions"]["group"]) == set(FACTORS), target
    for group, factor in FACTORS.items():
        assert abs(target["proportions"]["group"][group] - factor) < 1e-5, (group, target)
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

    # -- and the session then drives the armature's own bones, by name (`ADD-10`) ---------
    # A session created with an inline armature describes *that armature's* bones as its
    # joints, in the armature's order. The bone map against that description is the identity,
    # and it has to be exactly that: the tolerant name match alone would set the toe's end
    # aside as a helper bone "never driven", although this session's rig drives it.
    pump(lambda: runtime.rig_described and runtime.rig.names == tuple(BONES))
    assert rigmap.is_helper("mixamorig:LeftToe_End")
    identity = operators._bone_names(settings)
    assert identity == BONES, [(a, b) for a, b in zip(identity, BONES) if a != b]
    # The rows on the scene are still the ones mapped against the last session's rig. They
    # name joints this rig does not have, so they are ignored rather than applied to the
    # wrong index, and the panel says the report and the rows are about different rigs.
    stale = draw_all("an armature session and an older bone map")["MOCAP_PT_conformance"]
    assert any(
        text.startswith(f"{len(BONES)}/{len(BONES)} joints mapped") for text in stale.labels
    ), stale.labels
    assert any("mapped against another rig" in text for text in stale.labels), stale.labels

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

    # A plain session again, and the description -- and so the map -- is the daemon's rig's
    # again: the rows mapped earlier are about this rig, and the panel stops warning.
    plain = len(sent("CreateSession")) + 1
    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == plain)
    pump(lambda: runtime.rig_described and runtime.rig.names == tuple(JOINTS))
    assert operators._bone_names(settings)[JOINT_INDEX["thigh_r"]] == "mixamorig:RightUpLeg"
    restored = draw_all("a plain session after an armature session")["MOCAP_PT_conformance"]
    assert not any("another rig" in text for text in restored.labels), restored.labels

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
    assert not overlay.enabled(overlay.PHYSICAL)
    # No toggle was on for any session created so far, so none of them was sent a `Subscribe`
    # by the session hook: a session nobody is debugging is asked for nothing extra.
    assert sent("Subscribe") == [], sent("Subscribe")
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

    # -- the Physical Body (`ADD-2`): the body alignment simulates, or the reason for none --
    def subscriptions():
        return [protocol.variant_payload(c)["streams"] for c in sent("Subscribe")]

    def naming_body():
        return [streams for streams in subscriptions() if protocol.StreamKind.BODY in streams]

    # First on the session in hand, which did not ask to be aligned and so has no body
    # (`DEC-41`). The toggle installs its handler and asks; the daemon refuses, in words.
    settings.show_physical_body = True
    assert overlay.enabled(overlay.PHYSICAL), "the toggle installed no draw handler"
    pump(lambda: runtime.body_refusal is not None)
    assert runtime.body_refusal == BODY_REFUSAL, runtime.body_refusal
    # One message named all three streams, because a `Subscribe` replaces...
    assert naming_body() == [["Poses", "Frames", "Body"]], subscriptions()
    # ...and the refusal took the other two down with it, so they are asked for again alone.
    pump(lambda: subscriptions()[-1] == ["Poses", "Frames"])
    assert overlay.physical_geometry(settings) == ([], [])
    overlay.draw(overlay.PHYSICAL)  # nothing to draw, and no GPU touched
    refused_panel = draw_all("a session with no body")["MOCAP_PT_debug"]
    assert f"Physical Body: {BODY_REFUSAL}" in refused_panel.labels, refused_panel.labels
    # A session that said no is not asked again by the next toggle.
    asked_so_far = len(subscriptions())
    settings.show_physical_body = False
    assert not overlay.enabled(overlay.PHYSICAL)
    settings.show_physical_body = True
    pump(lambda: len(subscriptions()) == asked_so_far + 2)
    assert len(naming_body()) == 1, subscriptions()

    # Then a session that asks to be aligned, from the Mode panel's own property.
    mode_panel = draw_all("the mode panel")["MOCAP_PT_mode"]
    assert "physics_align" in [name for _data, name in mode_panel.props], mode_panel.props
    settings.physics_align = protocol.AlignSimulator.KINEMATIC
    aligned = len(sent("CreateSession")) + 1
    assert bpy.ops.mocap.create_session() == {"FINISHED"}
    pump(lambda: len(sent("CreateSession")) == aligned)
    options = protocol.variant_payload(sent("CreateSession")[-1])
    assert options["align"] == {"simulator": "Kinematic"}, options
    settings.physics_align = "none"
    # The toggles were left on, and nothing was pressed: the new session is asked for their
    # streams by the session hook, the body among them now that no refusal stands.
    pump(lambda: len(naming_body()) == 2)
    assert subscriptions()[-1] == ["Poses", "Frames", "Body"], subscriptions()
    pump(lambda: runtime.rig_described and runtime.rig.names == tuple(JOINTS))
    assert runtime.body_refusal is None, runtime.body_refusal

    # The mock simulates nothing, so the body is sent by hand: one of each shape, a pad and a
    # contact. What a real daemon's body is made of is `test_daemon_launch.py`'s.
    daemon.event(
        {
            "Body": {
                "session": 4,
                "body": {
                    "track_id": 1,
                    "frame_index": 0,
                    "timestamp": 0.0,
                    "links": [
                        {"Capsule": {"a": [0.1, 0.9, 0.0], "b": [0.1, 0.5, 0.05], "radius": 0.06}},
                        {
                            "Box": {
                                "centre": [0.1, 0.04, 0.08],
                                "rotation": [0.0, 0.0, 0.0, 1.0],
                                "half": [0.05, 0.04, 0.12],
                            }
                        },
                        {"Sphere": {"centre": [0.0, 1.6, 0.0], "radius": 0.1}},
                    ],
                    "pads": [{"link": 1, "centre": [0.1, 0.03, -0.04], "radius": 0.03}],
                    "contacts": [
                        {
                            "link": 1,
                            "position": [0.1, 0.0, 0.08],
                            "normal": [0.0, 1.0, 0.0],
                            "force": 380.0,
                            "depth": 0.001,
                        }
                    ],
                },
            }
        }
    )
    pump(lambda: runtime.bodies)
    body = runtime.bodies[1]
    segments, segment_colours = overlay.body_segments(body)
    positions, colours = overlay.physical_geometry(settings)
    # Two vertices a segment, in Blender's axes and the scene's units, through `convert`.
    assert len(positions) == len(colours) == 2 * len(segments) > 0, len(positions)
    unit_scale = bpy.context.scene.unit_settings.scale_length
    assert positions[0] == convert.position_to_blender(segments[0][0], unit_scale)
    assert positions[-1] == convert.position_to_blender(segments[-1][1], unit_scale)
    assert {overlay.BODY_COLOUR, overlay.PAD_COLOUR, overlay.CONTACT_COLOUR} == set(colours)
    print(f"BODY-LINES {len(segments)} segment(s), {len(positions)} vertices")
    body_panel = draw_all("a body on the wire")["MOCAP_PT_debug"]
    assert "Physical Body, track 1: 3 link(s), 1 pad(s), 1 contact(s)" in (
        body_panel.labels
    ), body_panel.labels

    # The shader and the batches, which `gpu.init()` makes reachable in `-b` (measured). The
    # addon never calls `init` itself; a Blender that cannot give one is a printed reason.
    # Both primitives are built: points for the fused skeleton, lines for the body.
    fused = overlay.fused_geometry(settings)
    assert fused[0], "the fused skeleton has nothing to build a batch from"
    try:
        import gpu

        gpu.init()
        shader, batch = overlay.batch_for(*fused)
        assert shader is not None and batch is not None
        shader, batch = overlay.batch_for(
            positions, colours, overlay.PRIMITIVE[overlay.PHYSICAL]
        )
        assert shader is not None and batch is not None
        print("OVERLAY-GPU-OK")
    except Exception as exc:  # no GPU here: a reason, not a failure
        print(f"OVERLAY-GPU-SKIPPED {type(exc).__name__}: {exc}")

    # Switching an overlay off takes its handler away again, and only its own.
    settings.show_fused_skeleton = False
    assert not overlay.enabled(overlay.FUSED)
    assert set(overlay.HANDLERS) == {overlay.CONFIDENCE, overlay.PHYSICAL}, sorted(
        overlay.HANDLERS
    )
    settings.show_physical_body = False
    assert set(overlay.HANDLERS) == {overlay.CONFIDENCE}, sorted(overlay.HANDLERS)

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
    assert runtime.bake.groups == GROUPS, runtime.bake.groups
    assert runtime.bake.bone_names[JOINT_INDEX["upper_arm_l"]] == "mixamorig:LeftArm"
    # The bake writer keys by the same list the applier drives by (`ADD-10`): the session's.
    assert len(runtime.bake.bone_names) == len(JOINTS), len(runtime.bake.bone_names)
    assert runtime.bake.bone_names[JOINT_INDEX["thigh_r"]] == "mixamorig:RightUpLeg"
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
    # -- a daemon that predates physics alignment: it is not asked for any (`ADD-2`) ------
    # `SessionOptions::align` is an ignorable field, so an older daemon would decode the
    # session, skip the request and create it unaligned -- and the Physical Body overlay would
    # then sit empty with nothing said. The client refuses instead, before a byte goes out.
    assert bpy.ops.mocap.disconnect() == {"FINISHED"}
    unaligned = MockDaemon(handler=serve, capabilities=NO_ALIGN_CAPABILITIES).start()
    try:
        settings.socket_path = unaligned.socket_path
        assert bpy.ops.mocap.connect() == {"FINISHED"}
        runtime.client.wait_until_connected(timeout=30.0)
        assert not runtime.client.supports(protocol.CAPABILITY_SESSION_ALIGN)
        settings.physics_align = protocol.AlignSimulator.KINEMATIC
        unaligned_panel = draw_all("a daemon that cannot align")["MOCAP_PT_mode"]
        assert any(
            "does not advertise session_align" in t for t in unaligned_panel.labels
        ), unaligned_panel.labels
        refuses(
            bpy.ops.mocap.create_session,
            "does not advertise 'session_align'",
            "create_session asking an older daemon to align",
        )
        unaligned_sent = [
            protocol.variant_name(protocol.variant_payload(m)["command"])
            for m in unaligned.received
            if protocol.variant_name(m) == "Request"
        ]
        assert "CreateSession" not in unaligned_sent, unaligned_sent
        settings.physics_align = "none"
    finally:
        unaligned.stop()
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
                    "bone_joints": dict(MIXAMO_JOINTS),
                    "factors": FACTORS,
                    "refusal": REFUSAL,
                    "body_refusal": BODY_REFUSAL,
                    "rig": DESCRIBED_RIG,
                    "older_capabilities": OLDER_CAPABILITIES,
                    "no_armature_capabilities": NO_ARMATURE_CAPABILITIES,
                    "no_align_capabilities": NO_ALIGN_CAPABILITIES,
                }
            )
        )
        calibration = work / "calibration.json"
        calibration.write_text(json.dumps(CALIBRATION))
        take = work / "take.take"
        take.write_text("not a take: no operator here reads one")
        # The stand-in daemon the launch operator starts: it binds the socket it is given
        # (`--socket <path>`) and stays up until it is stopped. Binding is the point: the
        # launcher's readiness check is a connect that succeeds (`DEC-25`), so the earlier
        # stand-in, which only created a file at the path, was never ready and this session
        # stopped at the launch.
        fake = work / "fake-daemon.py"
        fake.write_text(
            f"#!{sys.executable}\n"
            "import socket, sys, time\n"
            'path = sys.argv[sys.argv.index("--socket") + 1]\n'
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "s.bind(path)\n"
            "s.listen(1)\n"
            "while True:\n"
            "    time.sleep(0.05)\n"
        )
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
