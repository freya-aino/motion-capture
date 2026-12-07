"""Import a `.glb` written by `mocap bake` into Blender and dump what survived.

Run by the Blender test in `src/bake.rs`:

    blender -b --factory-startup --python bake_blender.py -- <bake.glb> <report.txt>

The report is `<key>=<value>` lines rather than JSON, because the CLI crate has no JSON
reader of its own and a bake is not a reason to give it one. Keys:

    armatures=<n>        armature objects in the scene
    bone=<name>          one line per bone, in Blender's order
    action=<name>        one line per action the import created
    frames=<n>           the most keyframes any imported curve carries

Everything printed is for a human reading a failing test; the Rust side reads only the
report. This checks that a real consumer accepts the file and rebuilds the *target*
character; it says nothing about the motion -- `mocap-io`'s `tests/blender_gltf.py` is
where the exported geometry is checked bone by bone.
"""

import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out_path = argv[0], argv[1]

# An empty scene, so nothing from a startup file is mistaken for imported data.
# `use_empty` does not always clear the default objects, so delete whatever is left.
bpy.ops.wm.read_factory_settings(use_empty=True)
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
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


scene = list(bpy.context.scene.objects)
arms = [o for o in scene if o.type == "ARMATURE"]
lines = ["armatures=%d" % len(arms)]
if arms:
    for bone in arms[0].data.bones:
        lines.append("bone=%s" % bone.name)
keys = 0
for action in bpy.data.actions:
    lines.append("action=%s" % action.name)
    for curve in fcurves(action):
        keys = max(keys, len(curve.keyframe_points))
lines.append("frames=%d" % keys)

report = "\n".join(lines) + "\n"
print(report)
with open(out_path, "w") as f:
    f.write(report)
