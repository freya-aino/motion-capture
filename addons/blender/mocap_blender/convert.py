"""The one place where coordinates and units cross the Blender boundary.

`addons/blender/SPEC.md` ("Data mapping") requires a single home for the Y-up <-> Z-up and unit
conversion. This module is the Python mirror of `mocap_core::math::blender`:

* Blender is Z-up with characters facing -Y; the daemon is Y-up with characters facing +Z.
* The position map is ``(x, y, z)_blender -> (x, z, -y)``, and back ``(x, y, z) -> (x, -z, y)``.
* `axis_rotation` is -90 degrees about X: as ``[x, y, z, w]`` that is
  ``[-sqrt(2)/2, 0, 0, sqrt(2)/2]``.
* An orientation converts by conjugation -- ``c * q * c*`` into our frame, ``c* * q * c`` back --
  with the Hamilton product and `rhs` applied first, matching `impl Mul for Quat`.

Quaternion order
----------------
The wire format and this module's core functions use ``[x, y, z, w]`` (`mocap_core::math::Quat`
is ``#[serde(transparent)]`` over ``[f32; 4]`` in that order). Blender's `mathutils.Quaternion`
uses ``(w, x, y, z)``, so the ``*_wxyz`` helpers exist for the UI layer; mixing the two up is the
classic way to get a silently wrong rig.

Units
-----
The daemon works in metres. A Blender scene's length in metres is
``value * scene.unit_settings.scale_length``, so `unit_scale` is that `scale_length`: positions
coming from Blender are multiplied by it, positions going back are divided by it. Rotations are
unit-free.
"""

from __future__ import annotations

import math

__all__ = [
    "AXIS_ROTATION",
    "axis_rotation",
    "position_from_blender",
    "position_to_blender",
    "rotation_from_blender",
    "rotation_to_blender",
    "quat_mul",
    "quat_conjugate",
    "quat_rotate",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
    "rotation_from_blender_wxyz",
    "rotation_to_blender_wxyz",
]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # [x, y, z, w]

_HALF_SQRT2 = math.sqrt(2.0) / 2.0

#: `mocap_core::math::blender::axis_rotation()`: -90 degrees about X, as [x, y, z, w].
AXIS_ROTATION: Quat = (-_HALF_SQRT2, 0.0, 0.0, _HALF_SQRT2)


def axis_rotation() -> Quat:
    """The rotation taking Blender axes onto the daemon's."""
    return AXIS_ROTATION


# --------------------------------------------------------------------------------------
# Quaternion primitives (xyzw), matching crates/mocap-core/src/math.rs
# --------------------------------------------------------------------------------------


def quat_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a * b`` -- `b` applied first, then `a`."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_conjugate(q: Quat) -> Quat:
    x, y, z, w = q
    return (-x, -y, -z, w)


def quat_rotate(q: Quat, v: Vec3) -> Vec3:
    """Apply `q` to `v`: ``v + 2w(q x v) + 2 q x (q x v)``."""
    qx, qy, qz, w = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


# --------------------------------------------------------------------------------------
# Positions
# --------------------------------------------------------------------------------------


def position_from_blender(p: Vec3, unit_scale: float = 1.0) -> Vec3:
    """Blender Z-up scene units -> daemon Y-up metres."""
    x, y, z = p
    return (x * unit_scale, z * unit_scale, -y * unit_scale)


def position_to_blender(p: Vec3, unit_scale: float = 1.0) -> Vec3:
    """Daemon Y-up metres -> Blender Z-up scene units."""
    if unit_scale == 0.0:
        raise ValueError("unit_scale must not be zero")
    x, y, z = p
    return (x / unit_scale, -z / unit_scale, y / unit_scale)


# --------------------------------------------------------------------------------------
# Orientations
# --------------------------------------------------------------------------------------


def rotation_from_blender(q: Quat) -> Quat:
    """A world orientation given in Blender axes, re-expressed in the daemon's."""
    c = AXIS_ROTATION
    return quat_mul(quat_mul(c, q), quat_conjugate(c))


def rotation_to_blender(q: Quat) -> Quat:
    """A world orientation given in the daemon's axes, re-expressed in Blender's."""
    c = AXIS_ROTATION
    return quat_mul(quat_mul(quat_conjugate(c), q), c)


# --------------------------------------------------------------------------------------
# mathutils interop
# --------------------------------------------------------------------------------------


def wxyz_to_xyzw(q) -> Quat:
    """`mathutils.Quaternion`-style ``(w, x, y, z)`` -> wire ``[x, y, z, w]``."""
    w, x, y, z = q
    return (float(x), float(y), float(z), float(w))


def xyzw_to_wxyz(q: Quat) -> Quat:
    """Wire ``[x, y, z, w]`` -> `mathutils.Quaternion`-style ``(w, x, y, z)``."""
    x, y, z, w = q
    return (float(w), float(x), float(y), float(z))


def rotation_from_blender_wxyz(q) -> Quat:
    """Take a `mathutils`-ordered Blender rotation straight to a wire rotation."""
    return rotation_from_blender(wxyz_to_xyzw(q))


def rotation_to_blender_wxyz(q: Quat) -> Quat:
    """Take a wire rotation straight to a `mathutils`-ordered Blender rotation."""
    return xyzw_to_wxyz(rotation_to_blender(q))
