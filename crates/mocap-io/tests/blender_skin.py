"""Author an armature in Blender, export it as a glTF skin, and say what it should read as.

Run by `tests/blender_skin.rs`:

    blender -b --factory-startup --python blender_skin.py -- <out.glb> <out.json>

This is the *producer* half of the glTF reader's independent check: the skeleton here is
Blender's, the `.glb` is Blender's exporter's, and nothing this crate writes is involved, so
`mocap_io::gltf::skin_armature` reading it back cannot be a round trip through our own
mistakes. The rolls are deliberate and awkward: a minimal-twist frame -- all a BVH hierarchy
can state -- would have none, so a reader that quietly dropped the roll would fail here.

Blender is Z-up and the project is Y-up; the bone rest matrices are dumped in Blender's own
axes and `mocap_core::math::blender` maps them on the Rust side.
"""

import json
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out_glb, out_json = argv[0], argv[1]

# name, head, tail, roll (rad), parent
SPEC = [
    ("upper_arm_l", (0.0, 0.0, 1.0), (0.30, 0.0, 1.00), 0.4, None),
    ("forearm_l", (0.30, 0.0, 1.00), (0.55, 0.0, 1.05), -0.7, "upper_arm_l"),
    ("hand_l", (0.55, 0.0, 1.05), (0.62, 0.03, 1.08), 1.1, "forearm_l"),
]

bpy.ops.wm.read_factory_settings(use_empty=True)
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

armature = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", armature)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, head, tail, roll, parent in SPEC:
    bone = armature.edit_bones.new(name)
    bone.head, bone.tail, bone.roll = Vector(head), Vector(tail), roll
    if parent is not None:
        bone.parent = armature.edit_bones[parent]
        bone.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")

# A skinned mesh, because a glTF skin is only reachable from the node that uses it -- and
# because Blender's exporter writes no skin without one.
mesh = bpy.data.meshes.new("body")
mesh.from_pydata([head for _, head, _, _, _ in SPEC], [], [(0, 1, 2)])
mesh.update()
body = bpy.data.objects.new("body", mesh)
bpy.context.scene.collection.objects.link(body)
body.parent = rig
body.modifiers.new("Armature", "ARMATURE").object = rig
for i, (name, _, _, _, _) in enumerate(SPEC):
    body.vertex_groups.new(name=name).add([i], 1.0, "REPLACE")

bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=False)

# What the file should read back as, in Blender's axes: each bone's rest matrix (Y along the
# bone, so the roll is in it) and its length, which is the number glTF cannot carry.
report = {"bones": []}
for name, _, _, _, parent in SPEC:
    bone = armature.bones[name]
    m = bone.matrix_local
    q = m.to_quaternion()
    report["bones"].append(
        {
            "name": name,
            "parent": parent,
            "head": list(m.translation),
            "quat": [q.x, q.y, q.z, q.w],
            "length": bone.length,
        }
    )
with open(out_json, "w") as f:
    json.dump(report, f, indent=1)
print(json.dumps(report, indent=1))
