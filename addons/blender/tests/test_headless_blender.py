"""The headless Blender session from the SPEC's "Testing" section.

`blender -b` registers the addon for real -- every operator, panel and property class through
`bpy.utils.register_class` -- connects it to a daemon replaying a recorded take, pumps the
queue the way the modal operator does, and asserts what landed on a real Rigify human meta-rig
and a real mesh with ARKit-named shape keys. It is the addon's only coverage with a real `bpy`
behind it; everything else here runs against `tests/stubs/bpy.py`.

Skipping
--------
It skips with a message when Blender is absent, when `MOCAP_BLENDER=skip`, or when the
installed Blender is older than the manifest's `blender_version_min` -- see `blender_env` for
the conventions, which are `crates/mocap-io/tests/blender_gltf.rs`'s.

What is real here and what is not
---------------------------------
The daemon is `tests/mock_daemon.py`, running inside the Blender process. That is not a
shortcut around the protocol: the mock frames and encodes with this package's own `wire` and
`cbor`, byte-for-byte as `mocap-core/src/wire.rs` does, and the golden vectors in
`test_protocol.py` are what tie those bytes to `ciborium`. What it is *not* is the real daemon,
and it stays the mock on purpose even though `CLI-5` landed one (`ADD-7`): the session's whole
subject is a take replayed frame by frame with **known expected values**, and the only take this
workspace can produce is a `mocap rollout` one, whose poses are a procedural clip through the
solver and so are not values this module could state expectations for. (It can be baked: the
daemon's own bake job, and its reduction, are asserted against it in `test_daemon_launch.py`,
outside Blender.) The real daemon's handshake, capability list and session flow are covered
there too. So nothing *here* covers the daemon's own replay, its bake job or its reduction: the
take is the fixture below, replayed as `Event::Pose`, and what the session proves is that the
addon writes correct Blender data from correct protocol messages -- nothing end to end.

`MOCAP_OT_stream` cannot be exercised: it is a modal operator and `blender -b` has no window,
so the test calls `runtime.drain` with the same applier the operator uses. Panel `draw` methods
are registered but never drawn.

The bake
--------
`mocap.bake` is run three times against the same replay, and the mock deliberately streams
**every** frame every time, ignoring the range and step it was sent: that is the honest case (a
daemon need not honour them) and it makes the addon's own range and step the thing under test.
The expected layer partition is computed in this module straight out of
`crates/mocap-rig/data/canonical_rig.toml` by `clip.rs`'s rule, not by calling
`mocap_blender.clip`, so the session is not checked against the module it is checking.

The third bake is the reduced one (`ADD-3`): the mock answers `Command::Bake`'s `reduce` with an
`Event::BakeKeys` before the poses, and the session asserts the f-curves carry **only** those
keys. The key set is this module's fixture, not a reduction of these frames -- `reduce` is
`mocap-retarget`'s, it is a fixed point, and the addon neither has it nor may have it. That the
*daemon's* key set is `reduce`'s own output, and is sparser than dense on real motion, is
`test_daemon_launch.py`'s `test_the_real_daemon_reduces_a_bake_and_sends_the_key_set_before_the_poses`
(measured there: 1338 keys against 3920 on a 70-frame rollout). The split is deliberate: the
daemon side needs a real daemon and no Blender, this side needs real Blender and no daemon.

The first two bakes ask for no reduction, and are made to by narrowing the `Welcome`'s
capability list rather than by changing the daemon: the Bake operator consults nothing else, so
that is both the smallest lie and the real case -- a daemon that predates `bake_reduce`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import blender_env

#: Joints the fixture rotates, by index into `pose.rotations`, which `apply_pose` zips with the
#: armature's pose bones in order. Index-based because bone *mapping* is `ADD-2`; this asserts
#: the hook that exists, not a mapping that does not. One per layer that has bones: spine and
#: upper_chest (body), jaw (face), hand_l and middle_2_l (hands).
ROTATED = (1, 3, 6, 12, 20)

#: Which ARKit-52 weight the fixture drives, and the shape key it must reach.
FACE_INDEX = 17
FACE_KEY = "jawOpen"

#: Frames in the fixture take.
FRAMES = 7

#: The deformation channels the fixture carries. `squash` has a shape key of its own name on the
#: face mesh, so it must land there; `spine_curve` has none, so it must land on a custom property.
CHANNEL_KEY = "squash"
CHANNEL_PROP = "spine_curve"

#: The joint whose confidence dips, and the frame it dips on.
DIP_JOINT = 12
DIP_FRAME = 3
DIP_VALUE = 0.2

#: Interpolation the bake is asked for, so the default (BEZIER) cannot pass by accident.
INTERPOLATION = "LINEAR"

#: The reduced key set the third bake is answered with (`ADD-3`), as `frame_index` values into
#: the seven-frame fixture: a different answer per curve kind, so a writer that applied one
#: curve's keys to another would fail rather than pass by symmetry. The ends are keys, as
#: `reduce`'s always are.
ROOT_KEYS = [0, 6]
BONE_KEYS = [0, 3, 6]
WEIGHT_KEYS = [0, 6]
CHANNEL_KEYS = [0, 2, 4, 6]

#: The one joint the key set deliberately carries no entry for. `Event::BakeKeys` defines that
#: as "this curve was not reduced", so it must come back keyed on every frame -- the case that
#: tells a writer which reads a missing entry as "no keys" from one that reads it correctly,
#: and the only one where the difference is a silently dropped curve rather than extra keys.
UNREDUCED_JOINT = 2

#: The second bake's range and step: frame indices 1, 3, 5 of the seven.
STEPPED = {"start": 1, "end": 6, "step": 2}

TOLERANCE = 1e-5

#: The Canonical Rig's own description: the joint groups the layer partition reads.
CANONICAL_RIG = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data" / "canonical_rig.toml"
)

LAYERS = ("body", "hands", "face", "deformation")


def canonical_joints() -> list[dict]:
    """`{name, group}` per joint from `canonical_rig.toml`, in file order (= topology order).

    This is the `Reply::Rig` the daemon side of the session answers with: the addon carries no
    copy of the rig any more (`ADD-8`), so the mock has to describe one for the layer partition
    to exist at all.
    """
    with open(CANONICAL_RIG, "rb") as f:
        return [{"name": b["name"], "group": b["group"]} for b in tomllib.load(f)["bone"]]


def canonical_groups() -> list[str]:
    """`group` per joint, in topology order."""
    return [joint["group"] for joint in canonical_joints()]


def layer_of(kind: str, key, groups: list[str]) -> str:
    """`mocap-retarget`'s `clip::layer_of`, restated here rather than imported."""
    if kind == "root":
        return "body"
    if kind == "bone":
        group = groups[key] if 0 <= key < len(groups) else None
        if group in ("hand", "finger"):
            return "hands"
        if group == "face":
            return "face"
        return "body"
    if kind == "weight":
        return "face"
    return "deformation"


def partition(groups: list[str], face_len: int, channels) -> dict[str, list]:
    """`Clip::layers`: `Clip::curves`' order, each curve placed in exactly one layer."""
    curves = [("root", None)]
    curves += [("bone", i) for i in range(len(groups))]
    curves += [("weight", k) for k in range(face_len)]
    curves += [("channel", name) for name in sorted(channels)]
    out: dict[str, list] = {name: [] for name in LAYERS}
    for kind, key in curves:
        out[layer_of(kind, key, groups)].append([kind, key])
    return out


def reduced_key_set(joints: int, face_len: int, channels) -> list:
    """`Event::BakeKeys`' `keys`, over every curve the fixture carries but one.

    Wire shape: a list of `(Curve, [frame_index, ...])` pairs, `Curve` externally tagged, which
    is what serde makes of `Vec<(Curve, Vec<u64>)>`. Built here rather than by calling
    `mocap_blender.clip`, like every other expectation in this module.
    """
    entries: list = [["Root", list(ROOT_KEYS)]]
    entries += [
        [{"Bone": i}, list(BONE_KEYS)] for i in range(joints) if i != UNREDUCED_JOINT
    ]
    entries += [[{"Face": k}, list(WEIGHT_KEYS)] for k in range(face_len)]
    entries += [[{"Channel": name}, list(CHANNEL_KEYS)] for name in sorted(channels)]
    return entries


def reduced_expectations(joints: int, face_len: int, channels) -> dict:
    """What the reduced bake must leave in Blender: frames per curve, and the total.

    `frame_of(i) = 1 + i` for a bake starting at 0, so every key set above shifts by one. The
    total is stated exactly, because every term of it is a decision: a reduced curve's keys
    times its component count, the unmentioned joint's dense four, and confidence, which is not
    a `Clip::curves` curve and so is dense by definition rather than by omission.
    """
    frames = [i + 1 for i in range(FRAMES)]
    shift = lambda keys: [i + 1 for i in keys]  # noqa: E731
    return {
        "keys": reduced_key_set(joints, face_len, channels),
        # `(kind, key, frames)`; "confidence" is the fifth Action, keyed on every frame.
        "expect": [
            ["root", None, shift(ROOT_KEYS)],
            ["bone", ROTATED[0], shift(BONE_KEYS)],
            ["bone", DIP_JOINT, shift(BONE_KEYS)],
            ["bone", UNREDUCED_JOINT, frames],
            ["weight", FACE_INDEX, shift(WEIGHT_KEYS)],
            ["channel", CHANNEL_KEY, shift(CHANNEL_KEYS)],
            ["channel", CHANNEL_PROP, shift(CHANNEL_KEYS)],
            ["confidence", None, frames],
        ],
        "keyframes": (
            3 * len(ROOT_KEYS)
            + 4 * (len(BONE_KEYS) * (joints - 1) + FRAMES)
            + len(WEIGHT_KEYS) * face_len
            + len(CHANNEL_KEYS) * len(channels)
            + (joints + 1) * FRAMES
        ),
    }


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _expected_rotation_wxyz(q):
    """The Blender-space `(w, x, y, z)` a wire rotation must arrive as.

    Computed here from the SPEC's rule -- conjugation by -90 degrees about X, `c* q c` -- rather
    than by calling `convert`, so the session is not checked against the module it is checking.
    """
    h = math.sqrt(2.0) / 2.0
    c = (-h, 0.0, 0.0, h)
    x, y, z, w = _quat_mul(_quat_mul((-c[0], -c[1], -c[2], c[3]), q), c)
    return (w, x, y, z)


def _confidence(frame_index: int, joints: int) -> list[float]:
    """Per-joint confidence: a gentle gradient, with one joint dipping on one frame."""
    values = [round(1.0 - 0.001 * j, 3) for j in range(joints)]
    if frame_index == DIP_FRAME:
        values[DIP_JOINT] = DIP_VALUE
    return values


def take_fixture() -> dict:
    """A recorded take: seven pose frames, with the Blender-space values they must produce.

    The expectations travel with the frames so the in-Blender script asserts against numbers
    this module computed, not against whatever the addon converted them to. Amplitudes stay
    under 1.0 because a shape key's value is clamped to its slider range, which is 0..1.
    """
    groups = canonical_groups()
    joints = len(groups)
    frames = []
    for i in range(FRAMES):
        a = 0.1 * (i + 1)
        rotations = [[0.0, 0.0, 0.0, 1.0] for _ in range(joints)]
        for n, index in enumerate(ROTATED):
            half = a / 2 if n % 2 == 0 else -a / 2
            axis = n % 3
            q = [0.0, 0.0, 0.0, math.cos(half)]
            q[axis] = math.sin(half)
            rotations[index] = q
        face = [0.0] * 52
        face[FACE_INDEX] = a
        frames.append(
            {
                "track_id": 1,
                "frame_index": i,
                "timestamp": i / 30.0,
                "skeleton_id": f"canonical{joints}",
                "face_set": "arkit52",
                "pose": {
                    "root_position": [0.1 * a, 1.0 + 0.02 * a, 0.3 * a],
                    "rotations": rotations,
                    "face": face,
                    "channels": {CHANNEL_KEY: a, CHANNEL_PROP: -a},
                },
                "confidence": _confidence(i, joints),
                "contacts": [],
            }
        )

    def blender_root(frame):
        x, y, z = frame["pose"]["root_position"]
        # position_to_blender: (x, y, z) -> (x, -z, y), unit_scale 1.0.
        return [x, -z, y]

    kept = [f for f in frames if STEPPED["start"] <= f["frame_index"] < STEPPED["end"]]
    kept = [f for f in kept if (f["frame_index"] - STEPPED["start"]) % STEPPED["step"] == 0]
    last = frames[-1]["pose"]

    full = {
        # frame_of(i) = 1 + i - start, so a full bake lands on Blender frames 1..FRAMES.
        "frames": [1 + f["frame_index"] for f in frames],
        "root": [blender_root(f) for f in frames],
        "rotations": {
            str(i): [list(_expected_rotation_wxyz(f["pose"]["rotations"][i])) for f in frames]
            for i in ROTATED
        },
        "face": [f["pose"]["face"][FACE_INDEX] for f in frames],
        "channels": {
            CHANNEL_KEY: [f["pose"]["channels"][CHANNEL_KEY] for f in frames],
            CHANNEL_PROP: [f["pose"]["channels"][CHANNEL_PROP] for f in frames],
        },
        "confidence_min": [min(f["confidence"]) for f in frames],
        "confidence_joint": [f["confidence"][DIP_JOINT] for f in frames],
    }
    return {
        "frames": frames,
        # The rig the mock describes when the addon asks (`Command::DescribeRig`), which is
        # where the layer partition's joint groups come from.
        "rig": {"skeleton_id": f"canonical{joints}", "joints": canonical_joints(),
                "face_set": "arkit52"},
        "expect": {
            "root_location": blender_root(frames[-1]),
            "rotations": {
                str(i): list(_expected_rotation_wxyz(last["rotations"][i])) for i in ROTATED
            },
            "identity_rotation": [1.0, 0.0, 0.0, 0.0],
            "face_index": FACE_INDEX,
            "face_key": FACE_KEY,
            "face_value": last["face"][FACE_INDEX],
            "frame_count": len(frames),
            "tolerance": TOLERANCE,
            "bake": {
                "joints": joints,
                "face_len": 52,
                "interpolation": INTERPOLATION,
                "layers": partition(groups, 52, (CHANNEL_KEY, CHANNEL_PROP)),
                # Where each deformation channel has to land, stated independently of the addon.
                "channel_targets": {
                    CHANNEL_KEY: ["KEY", f'key_blocks["{CHANNEL_KEY}"].value'],
                    CHANNEL_PROP: ["OBJECT", f'["mocap_{CHANNEL_PROP}"]'],
                },
                "confidence_prop": "mocap_confidence",
                "dip_joint": DIP_JOINT,
                "full": full,
                # frame_of(i) = 1 + i - start, so the stepped bake lands on 1, 3, 5.
                "stepped": dict(
                    STEPPED,
                    frames=[1 + f["frame_index"] - STEPPED["start"] for f in kept],
                ),
                # `ADD-3`: the key set the third bake is answered with, and what it must leave.
                "reduced": reduced_expectations(joints, 52, (CHANNEL_KEY, CHANNEL_PROP)),
            },
        },
    }


SESSION = '''
"""Runs inside `blender -b`: registers the addon, replays a take, asserts what landed.

Any assertion failure aborts the process (`--python-exit-code 1`); the final marker on stdout
is what the outer test looks for.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.environ["MOCAP_ADDON_ROOT"])
sys.path.insert(0, os.environ["MOCAP_TESTS_ROOT"])

import addon_utils
import bpy

import mocap_blender
from mocap_blender import faceit, protocol
from mocap_blender.runtime import runtime
from mocap_blender.ui import operators
from mock_daemon import MockDaemon

with open(os.environ["MOCAP_TAKE"]) as f:
    take = json.load(f)
frames, expect, described_rig = take["frames"], take["expect"], take["rig"]
tolerance = expect["tolerance"]
baked = expect["bake"]

JOB = 7


def close(a, b, what):
    assert abs(float(a) - float(b)) <= tolerance, f"{what}: {a} != {b}"


def replay(daemon, message):
    """The daemon side: answer every request, replay on CreateSession, stream on Bake."""
    if protocol.variant_name(message) != "Request":
        return
    body = protocol.variant_payload(message)
    command = protocol.variant_name(body["command"])
    if command == "CreateSession":
        daemon.respond(body["id"], {"SessionCreated": {"session": 1}})
        for frame in frames:
            daemon.event({"Pose": {"source": 1, "frame": frame}})
        daemon.event({"SessionState": {"session": 1, "state": "Finished"}})
        return
    if command == "DescribeRig":
        # `DMN-13`'s answer, which the addon has to ask for rather than mirror (`ADD-8`). The
        # `skeleton_id` is echoed, exactly as the real daemon echoes the id it was asked with.
        asked = protocol.variant_payload(body["command"])
        daemon.respond(
            body["id"],
            {"Rig": dict(described_rig, skeleton_id=asked["skeleton_id"])},
        )
        return
    if command == "Bake":
        asked = protocol.variant_payload(body["command"])
        daemon.respond(body["id"], {"JobStarted": {"job": JOB}})
        # `ADD-3`: a bake that asked for a reduction is answered with the key set *before* the
        # poses, which is where the protocol puts it -- a client allocates its curves from it.
        # The tolerances are echoed back in the assertions rather than used: reducing is
        # `mocap-retarget`'s, and this mock has no retargeter.
        if asked.get("reduce") is not None:
            daemon.event({"BakeKeys": {"job": JOB, "keys": baked["reduced"]["keys"]}})
        # Every frame, whatever range and step were asked for: the range and step the addon
        # honours locally are what this test is about. Dense even for a reduced bake, because
        # the key set says which frames to *key*, not which to send.
        for frame in frames:
            daemon.event({"Pose": {"source": JOB, "frame": frame}})
        daemon.event(
            {
                "JobFinished": {
                    "job": JOB,
                    "outcome": {"Completed": {"frames": len(frames), "output": None}},
                }
            }
        )
        return
    daemon.respond(body["id"], "Ok")


# -- the scene the addon writes to: the real baseline rig and a real ARKit-named mesh --------

addon_utils.enable("rigify", default_set=True)
bpy.ops.object.armature_human_metarig_add()
rig = bpy.context.object
rig.name = "rig"

bpy.ops.mesh.primitive_cube_add()
face = bpy.context.object
face.name = "face"
face.shape_key_add(name="Basis")
# The whole ARKit-52 set, so the baked face layer is the partition's face layer and not a
# subset of it, plus one deformation shape the channel of the same name has to find.
for name in faceit.ARKIT52_NAMES:
    face.shape_key_add(name=name)
for _name, (_id_type, _path) in baked["channel_targets"].items():
    if _id_type == "KEY":
        face.shape_key_add(name=_name)
        assert _name in face.data.shape_keys.key_blocks

# -- the addon, registered for real ----------------------------------------------------------

mocap_blender.register()
assert hasattr(bpy.context.scene, "mocap"), "register() did not add Scene.mocap"
for idname in ("connect", "create_session", "bake", "check_character", "stream"):
    assert hasattr(bpy.ops.mocap, idname), f"mocap.{idname} is not registered"

daemon = MockDaemon(handler=replay).start()
try:
    settings = bpy.context.scene.mocap
    settings.socket_path = daemon.socket_path
    settings.use_tcp_fallback = False
    settings.mode = "transfer"
    settings.take_path = os.environ["MOCAP_TAKE"]
    settings.target_armature = rig
    settings.face_mesh = face

    assert bpy.ops.mocap.connect() == {"FINISHED"}
    runtime.client.wait_until_connected(timeout=30.0)
    assert runtime.client.connected, runtime.client.error
    assert runtime.client.welcome.protocol[0] == protocol.PROTOCOL_VERSION[0]

    assert bpy.ops.mocap.create_session() == {"FINISHED"}

    # What the modal operator's timer does, on the main thread. No window in `-b`, so the
    # operator itself cannot run; the applier is the operator's own.
    applier = operators._make_pose_applier(bpy.context)
    # Counted by *applied poses*, not by messages drained: the queue also carries the
    # CreateSession response and the SessionState event, so a message count would let the loop
    # finish one pose early and read a stale scene.
    applied = []

    def counting(source, frame):
        applied.append(frame)
        applier(source, frame)

    deadline = time.monotonic() + 30.0
    while len(applied) < expect["frame_count"] and time.monotonic() < deadline:
        runtime.drain(apply_pose=counting)
    assert len(applied) >= expect["frame_count"], f"only {len(applied)} poses arrived"
    assert runtime.bake is None, "no bake was asked for, yet one is in flight"

    # -- the rig, asked for rather than mirrored (`ADD-8`) -------------------------------
    # Nothing above sends `DescribeRig`: the addon does, because the handshake advertised
    # `describe_rig`, and until the answer lands there are no joint groups and a bake would be
    # a single body layer. So the session waits for it, which is also what the Bake operator
    # refuses to do without.
    deadline = time.monotonic() + 30.0
    while not runtime.rig_described and time.monotonic() < deadline:
        runtime.drain(apply_pose=counting)
    assert runtime.rig_described, f"the rig was never described: {runtime.rig_line}"
    assert not runtime.rig_pending, runtime.rig_line
    assert runtime.rig.names == tuple(j["name"] for j in described_rig["joints"]), (
        runtime.rig.names[:6]
    )
    assert runtime.groups == tuple(j["group"] for j in described_rig["joints"])
    assert runtime.rig.face_set == "arkit52", runtime.rig.face_set
    assert runtime.rig.unplaceable == (), runtime.rig.unplaceable

    # -- what the daemon received --------------------------------------------------------
    sent = [protocol.variant_payload(m)["command"] for m in daemon.received]
    created = [c for c in sent if protocol.variant_name(c) == "CreateSession"]
    assert created, f"the addon sent no CreateSession: {sent}"
    # The rig was asked about *by session* (`CORE-11`): a session may drive a character of its
    # own, whose skeleton is not the daemon's.
    describes = [protocol.variant_payload(c) for c in sent
                 if protocol.variant_name(c) == "DescribeRig"]
    assert describes, f"the addon never asked for the rig: {[protocol.variant_name(c) for c in sent]}"
    assert describes[-1]["session"] == 1, describes
    assert describes[-1]["skeleton_id"] == protocol.CANONICAL_SKELETON, describes
    options = protocol.variant_payload(created[0])
    assert options["mode"] == "transfer", options
    source = protocol.variant_payload(options["source"])
    assert source["path"] == os.environ["MOCAP_TAKE"], source

    # -- what landed on the rig ----------------------------------------------------------
    bones = rig.pose.bones
    for axis, want in enumerate(expect["root_location"]):
        close(bones[0].location[axis], want, f"root_position axis {axis}")
    for index, want in expect["rotations"].items():
        bone = bones[int(index)]
        assert bone.rotation_mode == "QUATERNION", bone.rotation_mode
        for axis, component in enumerate(want):
            close(bone.rotation_quaternion[axis], component, f"{bone.name} wxyz[{axis}]")
    untouched = [i for i in range(len(expect["rotations"]) + 6) if str(i) not in expect["rotations"]]
    for index in untouched[:4]:
        for axis, component in enumerate(expect["identity_rotation"]):
            close(bones[index].rotation_quaternion[axis], component, f"bone {index} identity")

    # Blender itself has to accept the writes: evaluate the depsgraph and read the pose back.
    bpy.context.view_layer.update()
    evaluated = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    for index in expect["rotations"]:
        bone = evaluated.pose.bones[int(index)]
        assert bone.matrix_basis.to_quaternion().angle > tolerance, (
            f"{bone.name} evaluated to the rest pose, so nothing was applied"
        )

    # -- what landed on the face ---------------------------------------------------------
    close(
        face.data.shape_keys.key_blocks[expect["face_key"]].value,
        expect["face_value"],
        expect["face_key"],
    )

    # -- an operator that reports rather than writes --------------------------------------
    assert bpy.ops.mocap.check_character() == {"FINISHED"}

    # ====================================================================================
    # The bake
    # ====================================================================================

    keys = face.data.shape_keys

    def curve_handle(kind, key):
        """The `(id_type, data_path, components)` one clip curve has to become."""
        if kind == "root":
            return ("OBJECT", 'pose.bones["%s"].location' % bones[0].name, 3)
        if kind == "bone":
            return ("OBJECT", 'pose.bones["%s"].rotation_quaternion' % bones[key].name, 4)
        if kind == "weight":
            return ("KEY", 'key_blocks["%s"].value' % faceit.ARKIT52_NAMES[key], 1)
        if kind == "channel":
            id_type, path = baked["channel_targets"][key]
            return (id_type, path, 1)
        raise AssertionError("unknown curve kind " + kind)

    def action_curves(action):
        """`(id_type, data_path)` -> its f-curves, over every slot of a slotted Action."""
        out = {}
        strip = action.layers[0].strips[0]
        for slot in action.slots:
            bag = strip.channelbag(slot)
            if bag is None:
                continue
            for fcurve in bag.fcurves:
                out.setdefault((slot.target_id_type, fcurve.data_path), []).append(fcurve)
        return out

    def only(curves, handle, index=0):
        """The one f-curve for `handle` at array index `index`."""
        for fcurve in curves[handle]:
            if fcurve.array_index == index:
                return fcurve
        raise AssertionError(f"no f-curve {handle} index {index}")

    def values_at(fcurve, want_frames):
        got = [round(point.co[0], 3) for point in fcurve.keyframe_points]
        assert got == [float(f) for f in want_frames], f"{fcurve.data_path}: {got}"
        return [point.co[1] for point in fcurve.keyframe_points]

    # The first two bakes are a daemon with no reduction to offer, which is what makes their
    # dense expectations honest: the Bake operator consults the `Welcome`'s capability list and
    # nothing else, so the name is taken out of it rather than the mock being changed. Put back
    # for the third bake below.
    welcome = runtime.client.welcome
    advertised = welcome.capabilities
    assert protocol.CAPABILITY_BAKE_REDUCE in advertised, advertised
    welcome.capabilities = tuple(
        c for c in advertised if c != protocol.CAPABILITY_BAKE_REDUCE
    )

    def run_bake(start, end, step):
        previous = runtime.last_bake
        settings.bake_start = start
        settings.bake_end = end
        settings.bake_step = step
        settings.bake_interpolation = baked["interpolation"]
        settings.bake_confidence = True
        assert bpy.ops.mocap.bake() == {"FINISHED"}
        assert runtime.bake is not None, "mocap.bake started no writer"
        pump = operators._make_pose_applier(bpy.context)
        limit = time.monotonic() + 60.0
        while runtime.last_bake is previous and time.monotonic() < limit:
            runtime.drain(apply_pose=pump)
        assert runtime.last_bake is not previous, "the bake never finished"
        assert runtime.bake is None, "the writer was not handed over"
        return runtime.last_bake

    # -- a full bake ---------------------------------------------------------------------
    writer = run_bake(0, 0, 1)
    full = baked["full"]
    want_frames = full["frames"]
    assert writer.frames == len(want_frames), writer.summary()

    # The Bake command carried the range and step, whether or not this daemon honours them.
    bakes = [c for c in [protocol.variant_payload(m)["command"] for m in daemon.received]
             if protocol.variant_name(c) == "Bake"]
    assert len(bakes) == 1, bakes
    assert protocol.variant_payload(bakes[0])["step"] == 1, bakes[0]

    # The layer partition is `Clip::layers`': four layers, and exactly the right curves in each.
    assert sorted(k for k in writer.actions if k != "confidence") == sorted(baked["layers"]), (
        sorted(writer.actions)
    )
    seen = set()
    for layer_name, curves in baked["layers"].items():
        action = writer.actions[layer_name]
        got = action_curves(action)
        want = {}
        for kind, key in curves:
            id_type, path, components = curve_handle(kind, key)
            want[(id_type, path)] = components
        assert set(got) == set(want), (
            f"{layer_name}: {sorted(set(got) ^ set(want))[:6]}"
        )
        for handle, components in want.items():
            assert len(got[handle]) == components, f"{layer_name} {handle}"
            assert handle not in seen, f"{handle} is in two layers"
            seen.add(handle)
        # Every curve keyed on every frame of the take, with the interpolation asked for.
        for fcurves in got.values():
            for fcurve in fcurves:
                values_at(fcurve, want_frames)
                for point in fcurve.keyframe_points:
                    assert point.interpolation == baked["interpolation"], point.interpolation

    # -- the values the keys carry -------------------------------------------------------
    body = action_curves(writer.actions["body"])
    root = ("OBJECT", 'pose.bones["%s"].location' % bones[0].name)
    for axis in range(3):
        got = values_at(only(body, root, axis), want_frames)
        for i, value in enumerate(got):
            close(value, full["root"][i][axis], f"baked root axis {axis} frame {i}")

    hands = action_curves(writer.actions["hands"])
    handle = ("OBJECT", 'pose.bones["%s"].rotation_quaternion' % bones[baked["dip_joint"]].name)
    for axis in range(4):
        got = values_at(only(hands, handle, axis), want_frames)
        for i, value in enumerate(got):
            close(value, full["rotations"][str(baked["dip_joint"])][i][axis],
                  f"baked hand rotation wxyz[{axis}] frame {i}")

    face_curves = action_curves(writer.actions["face"])
    got = values_at(only(face_curves, ("KEY", 'key_blocks["%s"].value' % expect["face_key"])),
                    want_frames)
    for i, value in enumerate(got):
        close(value, full["face"][i], f"baked {expect['face_key']} frame {i}")

    deformation = action_curves(writer.actions["deformation"])
    for name, (id_type, path) in baked["channel_targets"].items():
        got = values_at(only(deformation, (id_type, path)), want_frames)
        for i, value in enumerate(got):
            close(value, full["channels"][name][i], f"baked channel {name} frame {i}")

    # -- confidence, on its own Action because `Clip::curves` has no confidence curve -----
    assert "confidence" in writer.actions, sorted(writer.actions)
    conf = action_curves(writer.actions["confidence"])
    prop = baked["confidence_prop"]
    got = values_at(only(conf, ("OBJECT", '["%s"]' % prop)), want_frames)
    for i, value in enumerate(got):
        close(value, full["confidence_min"][i], f"confidence minimum frame {i}")
    joint = ('OBJECT', 'pose.bones["%s"]["%s"]' % (bones[baked["dip_joint"]].name, prop))
    got = values_at(only(conf, joint), want_frames)
    for i, value in enumerate(got):
        close(value, full["confidence_joint"][i], f"joint confidence frame {i}")
    assert len(conf) == baked["joints"] + 1, f"{len(conf)} confidence curves"

    # -- one NLA track per layer, on every datablock the layer animates -------------------
    tracks = {t.strips[0].action.name: t.name for t in rig.animation_data.nla_tracks}
    for layer_name in list(baked["layers"]) + ["confidence"]:
        action = writer.actions[layer_name]
        assert tracks.get(action.name) == "mocap:" + layer_name, (layer_name, tracks)
        for track in rig.animation_data.nla_tracks:
            if track.strips[0].action.name == action.name:
                assert track.strips[0].blend_type == "REPLACE", track.strips[0].blend_type
    key_tracks = {t.strips[0].action.name: t.name for t in keys.animation_data.nla_tracks}
    for layer_name in ("face", "deformation"):
        action = writer.actions[layer_name]
        assert key_tracks.get(action.name) == "mocap:" + layer_name, (layer_name, key_tracks)
    assert rig.animation_data.action is None, "an active Action would stack on the NLA result"
    assert keys.animation_data.action is None

    # Blender has to accept the result: scrub to a baked frame and read the evaluated scene.
    bpy.context.scene.frame_set(want_frames[-1])
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    close(
        face.evaluated_get(graph).data.shape_keys.key_blocks[expect["face_key"]].value,
        full["face"][-1],
        "evaluated jawOpen on the last baked frame",
    )
    close(
        rig.evaluated_get(graph)[prop],
        full["confidence_min"][-1],
        "evaluated confidence on the last baked frame",
    )

    # -- a second bake, with a range and a step ------------------------------------------
    stepped = baked["stepped"]
    writer2 = run_bake(stepped["start"], stepped["end"], stepped["step"])
    assert writer2 is not writer
    assert writer2.frames == len(stepped["frames"]), writer2.summary()
    assert writer2.frames < writer.frames, "the range and step changed nothing"
    for layer_name in list(baked["layers"]) + ["confidence"]:
        for fcurves in action_curves(writer2.actions[layer_name]).values():
            for fcurve in fcurves:
                values_at(fcurve, stepped["frames"])
    assert writer2.keyframes * len(want_frames) == writer.keyframes * len(stepped["frames"]), (
        writer.summary(), writer2.summary()
    )
    sent_bakes = [c for c in [protocol.variant_payload(m)["command"] for m in daemon.received]
                  if protocol.variant_name(c) == "Bake"]
    assert len(sent_bakes) == 2, sent_bakes
    options = protocol.variant_payload(sent_bakes[1])
    assert options["start"] == stepped["start"], options
    assert options["end"] == stepped["end"], options
    assert options["step"] == stepped["step"], options
    # Neither of those two asked for a reduction, because this daemon did not advertise one.
    for sent in sent_bakes:
        assert protocol.variant_payload(sent)["reduce"] is None, sent
    for w in (writer, writer2):
        assert not w.reduced, w.summary()

    # -- a third bake, with the daemon's reduced key set (`ADD-3`) ------------------------
    welcome.capabilities = advertised
    reduced = baked["reduced"]
    # The take's own frame numbering for the root's keys, which `full[...]` is indexed by.
    root_keys = [f - 1 for f in reduced["expect"][0][2]]
    writer3 = run_bake(0, 0, 1)
    # Asked for, because the handshake advertised it, and asked for at the house tolerance --
    # there is no panel setting, so this is the figure an animator gets.
    sent = protocol.variant_payload([c for c in
                                     [protocol.variant_payload(m)["command"]
                                      for m in daemon.received]
                                     if protocol.variant_name(c) == "Bake"][-1])
    assert sent["reduce"] == {"position": 1e-3, "rotation": 1e-3, "weight": 1e-3}, sent
    assert writer3.reduced, writer3.summary()
    # Every frame still arrived and was applied to the scene: it is the keys that are fewer.
    assert writer3.frames == len(want_frames), writer3.summary()
    assert writer3.offered == len(frames), writer3.summary()

    # One handle may be in one layer only, so a flat view over every layer is unambiguous --
    # the partition itself was asserted on the first bake.
    reduced_curves = {}
    for action in writer3.actions.values():
        for handle, fcurves in action_curves(action).items():
            assert handle not in reduced_curves, handle
            reduced_curves[handle] = fcurves

    def reduced_handle(kind, key):
        if kind == "confidence":
            return ("OBJECT", '["%s"]' % baked["confidence_prop"], 1)
        return curve_handle(kind, key)

    for kind, key, want in reduced["expect"]:
        id_type, path, components = reduced_handle(kind, key)
        fcurves = reduced_curves[(id_type, path)]
        assert len(fcurves) == components, (kind, key, len(fcurves))
        for fcurve in fcurves:
            # `values_at` asserts the exact frames the curve is keyed on, which is the whole
            # claim: only the key set's frames, and all of them.
            values_at(fcurve, want)

    # Keyed from the same arriving poses, so a kept key carries the value a dense bake gave it:
    # a reduction drops keys, it does not resample.
    root_handle = reduced_handle("root", None)[:2]
    for axis in range(3):
        values = values_at(only(reduced_curves, root_handle, axis), reduced["expect"][0][2])
        for n, index in enumerate(root_keys):
            close(values[n], full["root"][index][axis],
                  "reduced root axis %d frame %d" % (axis, index))

    assert writer3.keyframes == reduced["keyframes"], (
        writer3.keyframes, reduced["keyframes"], writer3.summary()
    )
    assert writer3.keyframes < writer.keyframes, (writer3.summary(), writer.summary())
    assert "reduced keys" in writer3.summary(), writer3.summary()
    assert "dense keys" in writer.summary(), writer.summary()
finally:
    daemon.stop()
    mocap_blender.unregister()

print("HEADLESS-OK")
'''


def _reason() -> str | None:
    """`None` when the session may run, otherwise why it may not."""
    binary, skip = blender_env.blender_binary()
    if skip is not None:
        return skip
    version, parsed = blender_env.blender_version(binary)
    minimum = blender_env.manifest_minimum()
    if not blender_env.version_at_least(parsed, minimum):
        return (
            f"Blender {version} is older than the manifest's blender_version_min "
            f"{'.'.join(map(str, minimum))}, which the baseline rest pose was extracted from "
            f"(tests/test_rig_baseline.py); the addon refuses to install there"
        )
    return None


_SKIP = _reason()


@unittest.skipIf(_SKIP is not None, _SKIP or "")
class HeadlessSession(unittest.TestCase):
    def test_a_scripted_session_applies_and_bakes_a_replayed_take(self):
        binary, _ = blender_env.blender_binary()
        work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mocap-session-")))
        script = work / "session.py"
        script.write_text(SESSION)
        take = work / "take.json"
        take.write_text(json.dumps(take_fixture()))
        env = dict(
            os.environ,
            MOCAP_ADDON_ROOT=str(blender_env.ADDON_ROOT),
            MOCAP_TESTS_ROOT=str(blender_env.TESTS_ROOT),
            MOCAP_TAKE=str(take),
        )
        result = subprocess.run(
            [binary, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
            capture_output=True,
            text=True,
            env=env,
            cwd=work,
            timeout=900,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"the headless session failed:\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}",
        )
        self.assertIn("HEADLESS-OK", result.stdout, result.stderr[-4000:])


class TakeFixture(unittest.TestCase):
    """The fixture is checked where it is cheap to check: outside Blender."""

    def test_the_expectations_are_derived_from_the_frames(self):
        take = take_fixture()
        self.assertEqual(len(take["frames"]), FRAMES)
        last = take["frames"][-1]["pose"]
        x, y, z = last["root_position"]
        self.assertEqual(take["expect"]["root_location"], [x, -z, y])
        self.assertEqual(sorted(take["expect"]["rotations"]), sorted(str(i) for i in ROTATED))

    def test_identity_converts_to_identity(self):
        for got, want in zip(_expected_rotation_wxyz((0.0, 0.0, 0.0, 1.0)), (1.0, 0.0, 0.0, 0.0)):
            self.assertAlmostEqual(got, want, places=12)

    def test_the_expected_rotation_matches_the_addons_own_converter(self):
        """The independent expectation and `convert` must agree, or one of them is wrong."""
        from mocap_blender import convert

        q = (0.1, -0.2, 0.3, math.sqrt(1.0 - 0.14))
        want = convert.rotation_to_blender_wxyz(q)
        for got, expected in zip(_expected_rotation_wxyz(q), want):
            self.assertAlmostEqual(got, expected, places=9)

    def test_every_weight_stays_inside_a_shape_keys_slider_range(self):
        """A weight over 1.0 would be clamped by Blender, and the bake would read it back."""
        for frame in take_fixture()["frames"]:
            for value in frame["pose"]["face"]:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertLessEqual(frame["pose"]["channels"][CHANNEL_KEY], 1.0)

    def test_the_stepped_bake_keeps_fewer_frames_than_the_full_one(self):
        bake = take_fixture()["expect"]["bake"]
        self.assertEqual(bake["full"]["frames"], list(range(1, FRAMES + 1)))
        self.assertEqual(bake["stepped"]["frames"], [1, 3, 5])

    def test_the_partition_covers_every_curve_exactly_once(self):
        bake = take_fixture()["expect"]["bake"]
        placed = [tuple(c) for layer in bake["layers"].values() for c in layer]
        self.assertEqual(len(placed), len(set(placed)))
        self.assertEqual(len(placed), 1 + bake["joints"] + bake["face_len"] + 2)
        self.assertEqual(sorted(bake["layers"]), sorted(LAYERS))


class SkipIsExplained(unittest.TestCase):
    """The skip must be visible and reasoned, not silent."""

    def test_the_reason_is_recorded(self):
        if _SKIP is None:
            self.skipTest("the headless session can run in this environment")
        sys.stderr.write(f"\nheadless Blender session skipped: {_SKIP}\n")


if __name__ == "__main__":
    unittest.main()
