"""The SPEC's Y-up/Z-up rule, restated for the tests rather than imported from the addon.

`addons/blender/SPEC.md`'s "Data mapping" states the conversion once and `mocap_blender.convert`
implements it. Every expectation about what landed in Blender has to come from somewhere *other*
than that implementation, or a test is checking a module against itself -- so this is the rule
written out a second time, from the SPEC, and `test_headless_blender.py` holds the two equal
(`test_the_expected_rotation_matches_the_addons_own_converter`).

It lives here rather than inside one test module because both Blender sessions need it: the
mock one computes its expectations outside Blender and ships them in as JSON, and the
real-daemon one cannot -- the poses are a solver's output, so the only expectation it can state
is the rule itself, applied inside the session to the values that actually arrived.

Stdlib only, and no `bpy`: it is imported in plain CPython and inside `blender -b` both.
"""

from __future__ import annotations

import math

__all__ = ["quat_mul", "rotation_to_blender_wxyz", "position_to_blender"]

#: The conversion quaternion: -90 degrees about X, as `[x, y, z, w]`.
_H = math.sqrt(2.0) / 2.0
_C = (-_H, 0.0, 0.0, _H)


def quat_mul(a, b):
    """Hamilton product of two `[x, y, z, w]` quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rotation_to_blender_wxyz(q):
    """The Blender-space `(w, x, y, z)` a wire `[x, y, z, w]` rotation must arrive as.

    Conjugation by the conversion quaternion, `c* q c`, then `mathutils`' component order.
    """
    x, y, z, w = quat_mul(quat_mul((-_C[0], -_C[1], -_C[2], _C[3]), q), _C)
    return (w, x, y, z)


def position_to_blender(p, unit_scale: float = 1.0):
    """`(x, y, z)` metres -> `(x, -z, y)` scene units: the same rotation, applied to a position.

    `unit_scale` is metres per scene unit, so it divides -- the SPEC's spelling, and the
    default 1.0 is the only value the sessions use.
    """
    x, y, z = p
    return (x / unit_scale, -z / unit_scale, y / unit_scale)
