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
    meshes = [o for o in scene if o.type == "MESH"]
    for f in range(frames):
        bpy.context.scene.frame_set(f)
        # Where the skin actually put the vertices: the evaluated object has the armature
        # modifier applied, so these are deformed positions, in world space.
        dg = bpy.context.evaluated_depsgraph_get()
        deformed = {}
        for o in meshes:
            ev = o.evaluated_get(dg)
            m = ev.matrix_world
            deformed[o.name] = [list(m @ v.co) for v in ev.data.vertices]
        bones = {}
        for pb in arm.pose.bones:
            m = arm.matrix_world @ pb.matrix
            q = m.to_quaternion()
            bones[pb.name] = {
                "head": list(m.translation),
                # Blender order is (w, x, y, z); the project's is [x, y, z, w].
                "quat": [q.x, q.y, q.z, q.w],
            }
        samples.append({"frame": f, "bones": bones, "deformed": deformed})
    report["samples"] = samples

report["shape_keys"] = {
    o.name: list(o.data.shape_keys.key_blocks.keys()) if o.data.shape_keys else None
    for o in scene
    if o.type == "MESH"
}

# How Blender bound the skin: an armature modifier plus a vertex group per joint is what an
# imported glTF skin becomes. `parent` is the object parent the importer sets, not the
# deform relationship, so both are reported.
report["meshes"] = {
    o.name: {
        "parent": o.parent.name if o.parent else None,
        "armature_modifiers": [
            m.object.name if m.object else None
            for m in o.modifiers
            if m.type == "ARMATURE"
        ],
        "vertex_groups": sorted(g.name for g in o.vertex_groups),
        "vertices": len(o.data.vertices),
        # Metres, so a placeholder that a human would see shows up here.
        "dimensions": list(o.dimensions),
    }
    for o in scene
    if o.type == "MESH"
}
# The importer adds a bone display shape (an icosphere) to a hidden collection for every
# armature it creates, and it lands in the scene. It is Blender's own object, not ours.
report["not_exported"] = sorted(
    o.name
    for c in bpy.data.collections
    if c.name == "glTF_not_exported"
    for o in c.objects
)

with open(out_path, "w") as fh:
    json.dump(report, fh)
print("blender_gltf.py: wrote", out_path)
