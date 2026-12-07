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
    "LOOK_AT_DISTANCE_M",
    "camera_position_and_look_at",
    "horizontal_sensor_mm",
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


# --------------------------------------------------------------------------------------
# The staging camera (`CORE-6`, `ADD-11`)
# --------------------------------------------------------------------------------------

#: How far along the view axis a scene camera's `CameraView.target` is placed, in **metres**.
#:
#: `CameraView.target` is a look-at *point* and every consumer reads only `target - position`
#: and normalises it, so the distance is arbitrary and only has to be clear of the degenerate
#: case where the two coincide and the direction is undefined. One metre is the same constant
#: `mocap_daemon::camera::TARGET_DISTANCE_M` places a calibrated camera's target at, so a scene
#: camera and a calibration camera describe their aim at the same distance and a difference
#: between two staged sessions is never this number.
LOOK_AT_DISTANCE_M = 1.0


def camera_position_and_look_at(
    matrix, unit_scale: float = 1.0, distance: float = LOOK_AT_DISTANCE_M
) -> tuple[Vec3, Vec3]:
    """`(position, look_at)` in the daemon's frame, metres, for a Blender camera's world matrix.

    `matrix` is anything indexable as ``matrix[row][col]`` -- a `mathutils.Matrix` is, and so is
    a list of rows, which is what keeps this function testable without Blender. Column 3 is the
    translation and column 2 is the camera's local +Z in world space; a Blender camera looks down
    its **-Z**, so the view direction is that column negated.

    The column is normalised, so a camera object the user *scaled* still aims by a unit direction
    rather than by a scaled one, and `distance` then means metres along the view axis rather than
    metres times whatever the object's scale happens to be. A degenerate basis (a zero column,
    which a fully flattened object has) leaves the look-at point one metre along the daemon's +Z
    rather than on top of the position: coincident points are the one pair that makes the
    direction undefined.
    """
    if unit_scale == 0.0:
        # The same refusal `position_to_blender` makes, and for the same reason: a scene unit
        # worth no metres is not a scale, and `distance` is in metres.
        raise ValueError("unit_scale must not be zero")
    position = (matrix[0][3], matrix[1][3], matrix[2][3])
    forward = (-matrix[0][2], -matrix[1][2], -matrix[2][2])
    norm = math.sqrt(sum(c * c for c in forward))
    forward = (0.0, 0.0, 1.0) if norm == 0.0 else tuple(c / norm for c in forward)
    here = position_from_blender(position, unit_scale)
    if norm == 0.0:
        return here, (here[0], here[1], here[2] + distance)
    ahead = tuple(p + f * (distance / unit_scale) for p, f in zip(position, forward))
    return here, position_from_blender(ahead, unit_scale)  # type: ignore[arg-type]


def horizontal_sensor_mm(
    sensor_fit: str,
    sensor_width: float,
    sensor_height: float,
    resolution_x: float = 1.0,
    resolution_y: float = 1.0,
) -> float:
    """Blender's sensor-fit convention -> `CameraView.sensor_width_mm`, the **horizontal** fit.

    `CameraView.sensor_width_mm` is the dimension `CameraView::horizontal_fov` reads, i.e. the
    sensor dimension across the image's width. Blender's `Camera.sensor_fit` says which of
    `sensor_width`/`sensor_height` the lens is fitted to, so the two names do not simply
    correspond and sending `sensor_width` unconditionally is wrong for exactly the cameras where
    the setting is not the default:

    * ``HORIZONTAL`` -- `sensor_width` is the horizontal fit, and this is Blender's default.
    * ``VERTICAL`` -- `sensor_height` is the fit, and it is the *vertical* one; the horizontal
      dimension is then `sensor_height * resolution_x / resolution_y`.
    * ``AUTO`` -- Blender fits `sensor_width` to the **larger** image dimension, so it is the
      horizontal fit for a landscape or square render and the vertical one for a portrait, where
      the horizontal dimension is `sensor_width * resolution_x / resolution_y`.

    `resolution_x` and `resolution_y` are the render's pixel dimensions **already multiplied by
    their pixel aspect** (`render.resolution_x * render.pixel_aspect_x`), because it is the
    image's shape and not its pixel count that decides the fit. They default to a square, which
    makes ``AUTO`` the horizontal fit -- the answer for a caller that has no render to read.

    A non-positive dimension is returned as-is rather than repaired: `CameraView::horizontal_fov`
    reads a non-positive sensor as "no field of view" and abstains, which is the honest answer to
    a camera whose sensor is not a size.
    """
    if resolution_x <= 0.0 or resolution_y <= 0.0:
        return float(sensor_width)
    aspect = resolution_x / resolution_y
    fit = (sensor_fit or "AUTO").upper()
    if fit == "VERTICAL":
        return float(sensor_height) * aspect
    if fit == "AUTO" and aspect < 1.0:
        return float(sensor_width) * aspect
    return float(sensor_width)
