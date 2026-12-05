"""Import a `.glb` written by `mocap_io::gltf` into Blender and dump what survived.

Run by `tests/blender_gltf.rs`:

    blender -b --factory-startup --python blender_gltf.py -- <clip.glb> <out.json> <fps> <frames>

Everything this prints is for a human reading a failing test; the Rust side reads only
`out.json`. Blender is Z-up and the project is Y-up, so no conversion happens here: the
matrices are dumped in Blender's own axes and `mocap_core::math::blender` maps them.
"""

import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out_path, fps, frames = argv[0], argv[1], int(argv[2]), int(argv[3])

# An empty scene, so nothing from a startup file is mistaken for imported data.
# `use_empty` does not always clear the default objects, so delete whatever is left.
bpy.ops.wm.read_factory_settings(use_empty=True)
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
# The importer turns glTF times (seconds) into frames at the scene's rate, so set the
# clip's rate first and every keyframe lands on an integer frame.
bpy.context.scene.render.fps = fps
bpy.ops.import_scene.gltf(filepath=glb)


def fcurves(action):
    """Action.fcurves (<= 4.3) or the slotted layers/strips/channelbags of 4.4+."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


# Only what is in the scene: `bpy.data` keeps orphaned datablocks from the startup file
# even after an empty factory read.
scene = list(bpy.context.scene.objects)
report = {
    "objects": sorted((o.name, o.type) for o in scene),
    "actions": sorted(a.name for a in bpy.data.actions),
}

arms = [o for o in scene if o.type == "ARMATURE"]
report["armature_count"] = len(arms)
if arms:
    arm = arms[0]
    report["bones"] = [
        {"name": b.name, "parent": b.parent.name if b.parent else None}
        for b in arm.data.bones
    ]
    # Flat across every action and slot: Blender 4.4+ may keep the bone channels and the
    # shape-key channels in one slotted action, older versions split them in two.
    channels, keys = {}, {}
    total = 0
    for action in bpy.data.actions:
        for fc in fcurves(action):
            total += 1
            channels.setdefault(fc.data_path, []).append(fc.array_index)
            keys[fc.data_path] = len(fc.keyframe_points)
    report["channels"] = {k: sorted(v) for k, v in channels.items()}
    report["keyframes"] = keys
    report["fcurve_count"] = total

    samples = []
    for f in range(frames):
        bpy.context.scene.frame_set(f)
        bones = {}
        for pb in arm.pose.bones:
            m = arm.matrix_world @ pb.matrix
            q = m.to_quaternion()
            bones[pb.name] = {
                "head": list(m.translation),
                # Blender order is (w, x, y, z); the project's is [x, y, z, w].
                "quat": [q.x, q.y, q.z, q.w],
                "tail": list(arm.matrix_world @ pb.tail),
            }
        samples.append({"frame": f, "bones": bones})
    report["samples"] = samples

report["shape_keys"] = {
    o.name: list(o.data.shape_keys.key_blocks.keys()) if o.data.shape_keys else None
    for o in scene
    if o.type == "MESH"
}

with open(out_path, "w") as fh:
    json.dump(report, fh)
print("blender_gltf.py: wrote", out_path)
