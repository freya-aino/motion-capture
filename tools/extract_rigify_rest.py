"""Extract the Canonical Rig baseline from Blender's Rigify human meta-rig (crates/mocap-rig/SPEC.md).

Run with the pinned Blender version:

    blender -b --factory-startup --python tools/extract_rigify_rest.py

Writes two files next to the rig description (crates/mocap-rig/data/):
- rigify_human_metarig.json: every meta-rig bone (Blender coordinates, Z-up) and the bone names
  of a Rigify-generated rig, used by the name-map test.
- rest_pose.toml: rest transforms of the 55 canonical bones and the rig markers, converted to
  this project's conventions (Y-up, character facing +Z, `[x, y, z, w]` quaternions), using the
  `baseline` name map in canonical_rig.toml.
"""

import json
import math
import os
import sys
import tomllib

import addon_utils
import bpy
from mathutils import Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "crates", "mocap-rig", "data")

# Blender (x, y, z) -> ours (x, z, -y): a -90 degree rotation about X.
TO_Y_UP = Quaternion((1.0, 0.0, 0.0), -math.pi / 2)


def y_up(v):
    return [round(v.x, 6), round(v.z, 6), round(-v.y, 6)]


def quat_xyzw(q):
    q = q.normalized()
    if q.w < 0:
        q = -q
    return [round(q.x, 7), round(q.y, 7), round(q.z, 7), round(q.w, 7)]


def fmt(v):
    return "[" + ", ".join(repr(float(c)) for c in v) + "]"


def main():
    with open(os.path.join(DATA, "canonical_rig.toml"), "rb") as f:
        rig_desc = tomllib.load(f)

    # The version-bump procedure (crates/mocap-rig/SPEC.md, "Baseline version bumps"): this
    # tool is the only thing that writes the extracted data, so it is where a mismatch between
    # the pinned baseline and the Blender actually running is named. It is a notice, not an
    # error -- re-extracting on a new Blender is exactly how a bump is *measured*.
    pinned = rig_desc["baseline"]["blender"]
    running = bpy.app.version_string
    if running != pinned:
        print(
            f"NOTE: canonical_rig.toml pins Blender {pinned!r}, this is {running!r}.\n"
            "      Diff the two output files against the committed ones. No diff means the\n"
            "      meta-rig is stable across the bump and `[baseline] blender` may be moved\n"
            "      to this version; a diff means the baseline changed and every joint limit\n"
            "      and rest offset defined against it has to be re-checked first.",
            file=sys.stderr,
        )

    addon_utils.enable("rigify", default_set=True)
    bpy.ops.object.armature_human_metarig_add()
    meta = bpy.context.object
    bones = meta.data.bones

    fixture = {
        "blender_version": bpy.app.version_string,
        "meta": [
            {
                "name": b.name,
                "parent": b.parent.name if b.parent else None,
                "head": list(b.head_local),
                "tail": list(b.tail_local),
                "rotation_wxyz": list(b.matrix_local.to_quaternion()),
            }
            for b in bones
        ],
    }

    bpy.ops.pose.rigify_generate()
    generated = bpy.context.view_layer.objects.active
    fixture["generated"] = [b.name for b in generated.data.bones]

    with open(os.path.join(DATA, "rigify_human_metarig.json"), "w") as f:
        json.dump(fixture, f, indent=1)
        f.write("\n")

    out = [
        "# Rest transforms of the Canonical Rig, extracted from the Rigify human meta-rig of",
        f"# Blender {bpy.app.version_string} by tools/extract_rigify_rest.py. Do not edit by hand.",
        "# Y-up, metres, character facing +Z; rotation = bone frame in world, local Y along the bone.",
        "",
        f'blender = "{bpy.app.version_string}"',
        "",
    ]
    for desc in rig_desc["bone"]:
        chain = [bones[n] for n in desc["baseline"]]
        first, last = chain[0], chain[-1]
        head, tail = first.head_local, last.tail_local
        q = first.matrix_local.to_quaternion()
        if len(chain) > 1:
            y_axis = q @ Vector((0.0, 1.0, 0.0))
            q = y_axis.rotation_difference((tail - head).normalized()) @ q
        out += [
            "[[bone]]",
            f'name = "{desc["name"]}"',
            f"head = {fmt(y_up(head))}",
            f"tail = {fmt(y_up(tail))}",
            f"rotation = {fmt(quat_xyzw(TO_Y_UP @ q))}",
            "",
        ]
    for side, s in (("L", "l"), ("R", "r")):
        heel = bones[f"heel.02.{side}"]
        out += [
            "[[marker]]",
            f'name = "heel_{s}"',
            f'parent = "foot_{s}"',
            f"position = {fmt(y_up((heel.head_local + heel.tail_local) / 2))}",
            "",
        ]
    with open(os.path.join(DATA, "rest_pose.toml"), "w") as f:
        f.write("\n".join(out))
    print("wrote rigify_human_metarig.json and rest_pose.toml", file=sys.stderr)


main()
