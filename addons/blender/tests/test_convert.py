"""Tests for the coordinate and unit conversion, against `mocap_core::math::blender`."""

from __future__ import annotations

import math
import unittest

from mocap_blender import convert


def quat_from_axis_angle(axis, angle):
    """`Quat::from_axis_angle`, for hand-building expectations."""
    length = math.sqrt(sum(c * c for c in axis))
    s, c = math.sin(angle * 0.5), math.cos(angle * 0.5)
    return (axis[0] / length * s, axis[1] / length * s, axis[2] / length * s, c)


class Positions(unittest.TestCase):
    def assertVecAlmostEqual(self, a, b, places=6):
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=places)

    def test_documented_mapping(self):
        """The SPEC's map: `(x, y, z)_blender -> (x, z, -y)`."""
        self.assertVecAlmostEqual(convert.position_from_blender((1.0, 2.0, 3.0)), (1.0, 3.0, -2.0))
        self.assertVecAlmostEqual(convert.position_to_blender((1.0, 3.0, -2.0)), (1.0, 2.0, 3.0))

    def test_up_axis_maps_in_both_directions(self):
        # Blender up (+Z) is our up (+Y).
        self.assertVecAlmostEqual(convert.position_from_blender((0.0, 0.0, 1.0)), (0.0, 1.0, 0.0))
        self.assertVecAlmostEqual(convert.position_to_blender((0.0, 1.0, 0.0)), (0.0, 0.0, 1.0))
        # A character faces -Y in Blender and +Z here.
        self.assertVecAlmostEqual(convert.position_from_blender((0.0, -1.0, 0.0)), (0.0, 0.0, 1.0))
        self.assertVecAlmostEqual(convert.position_to_blender((0.0, 0.0, 1.0)), (0.0, -1.0, 0.0))
        # +X is shared.
        self.assertVecAlmostEqual(convert.position_from_blender((1.0, 0.0, 0.0)), (1.0, 0.0, 0.0))

    def test_round_trip(self):
        for p in [(0.0, 0.0, 0.0), (1.0, -2.0, 3.5), (-0.1, 1e3, 2e-4)]:
            back = convert.position_to_blender(convert.position_from_blender(p))
            self.assertVecAlmostEqual(back, p)
            forward = convert.position_from_blender(convert.position_to_blender(p))
            self.assertVecAlmostEqual(forward, p)

    def test_unit_scale(self):
        # A scene in centimetres (scale_length = 0.01): 100 units is 1 metre.
        self.assertVecAlmostEqual(
            convert.position_from_blender((100.0, 0.0, 200.0), 0.01), (1.0, 2.0, 0.0)
        )
        self.assertVecAlmostEqual(
            convert.position_to_blender((1.0, 2.0, 0.0), 0.01), (100.0, 0.0, 200.0)
        )

    def test_unit_scale_round_trip(self):
        for scale in (0.001, 0.01, 1.0, 2.54, 1000.0):
            p = (1.25, -3.5, 7.0)
            back = convert.position_to_blender(convert.position_from_blender(p, scale), scale)
            self.assertVecAlmostEqual(back, p)

    def test_zero_unit_scale_is_refused(self):
        with self.assertRaises(ValueError):
            convert.position_to_blender((1.0, 0.0, 0.0), 0.0)


class AxisRotation(unittest.TestCase):
    def test_matches_minus_ninety_degrees_about_x(self):
        expected = quat_from_axis_angle((1.0, 0.0, 0.0), -math.pi / 2)
        for got, want in zip(convert.axis_rotation(), expected):
            self.assertAlmostEqual(got, want, places=7)

    def test_hand_computed_components(self):
        half = math.sqrt(2.0) / 2.0
        self.assertAlmostEqual(convert.AXIS_ROTATION[0], -half, places=7)
        self.assertEqual(convert.AXIS_ROTATION[1:3], (0.0, 0.0))
        self.assertAlmostEqual(convert.AXIS_ROTATION[3], half, places=7)

    def test_the_axis_rotation_carries_blender_axes_onto_ours(self):
        """Applying `axis_rotation` to a vector must equal the position map."""
        for v in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, -2.0, 3.0)]:
            rotated = convert.quat_rotate(convert.AXIS_ROTATION, v)
            mapped = convert.position_from_blender(v)
            for a, b in zip(rotated, mapped):
                self.assertAlmostEqual(a, b, places=6)


class Rotations(unittest.TestCase):
    def assertQuatAlmostEqual(self, a, b, places=6):
        # q and -q are the same rotation.
        if sum(x * y for x, y in zip(a, b)) < 0:
            b = tuple(-y for y in b)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=places)

    def test_hamilton_product_matches_rust(self):
        a = quat_from_axis_angle((0.0, 0.0, 1.0), math.pi / 2)
        b = quat_from_axis_angle((1.0, 0.0, 0.0), math.pi / 2)
        # `a * b` applies b first: x -> x (by b), then x -> y (by a).
        got = convert.quat_rotate(convert.quat_mul(a, b), (1.0, 0.0, 0.0))
        for x, y in zip(got, (0.0, 1.0, 0.0)):
            self.assertAlmostEqual(x, y, places=6)

    def test_conjugation_formula(self):
        """`rotation_from_blender` is `c * q * c*` with `c = axis_rotation()`."""
        q = quat_from_axis_angle((0.3, 0.8, -0.2), 1.1)
        c = convert.AXIS_ROTATION
        expected = convert.quat_mul(convert.quat_mul(c, q), convert.quat_conjugate(c))
        self.assertQuatAlmostEqual(convert.rotation_from_blender(q), expected)
        expected_back = convert.quat_mul(
            convert.quat_mul(convert.quat_conjugate(c), q), c
        )
        self.assertQuatAlmostEqual(convert.rotation_to_blender(q), expected_back)

    def test_round_trip(self):
        for q in [
            (0.0, 0.0, 0.0, 1.0),
            quat_from_axis_angle((1.0, 0.0, 0.0), 0.3),
            quat_from_axis_angle((0.0, 1.0, 0.0), -2.0),
            quat_from_axis_angle((1.0, 1.0, 1.0), math.pi),
        ]:
            self.assertQuatAlmostEqual(
                convert.rotation_to_blender(convert.rotation_from_blender(q)), q
            )
            self.assertQuatAlmostEqual(
                convert.rotation_from_blender(convert.rotation_to_blender(q)), q
            )

    def test_identity_is_fixed(self):
        self.assertQuatAlmostEqual(
            convert.rotation_from_blender((0.0, 0.0, 0.0, 1.0)), (0.0, 0.0, 0.0, 1.0)
        )

    def test_a_blender_rotation_about_z_becomes_a_rotation_about_our_y(self):
        """Hand-computed: Blender's up axis is Z, ours is Y, so a yaw maps to a yaw."""
        blender_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), 0.4)
        expected = quat_from_axis_angle((0.0, 1.0, 0.0), 0.4)
        self.assertQuatAlmostEqual(convert.rotation_from_blender(blender_yaw), expected)

    def test_a_blender_rotation_about_y_becomes_a_rotation_about_our_minus_z(self):
        blender = quat_from_axis_angle((0.0, 1.0, 0.0), 0.4)
        expected = quat_from_axis_angle((0.0, 0.0, -1.0), 0.4)
        self.assertQuatAlmostEqual(convert.rotation_from_blender(blender), expected)

    def test_rotating_a_point_commutes_with_the_axis_change(self):
        """Converting then rotating must equal rotating then converting."""
        q = quat_from_axis_angle((0.2, -0.7, 0.5), 0.9)
        v = (1.0, -2.0, 0.5)
        a = convert.quat_rotate(convert.rotation_from_blender(q), convert.position_from_blender(v))
        b = convert.position_from_blender(convert.quat_rotate(q, v))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=6)


class MathutilsOrder(unittest.TestCase):
    def test_wxyz_conversions(self):
        self.assertEqual(convert.wxyz_to_xyzw((1.0, 2.0, 3.0, 4.0)), (2.0, 3.0, 4.0, 1.0))
        self.assertEqual(convert.xyzw_to_wxyz((2.0, 3.0, 4.0, 1.0)), (1.0, 2.0, 3.0, 4.0))

    def test_round_trip_through_mathutils_order(self):
        q = quat_from_axis_angle((0.1, 0.2, 0.3), 1.0)
        there = convert.rotation_to_blender_wxyz(q)
        back = convert.rotation_from_blender_wxyz(there)
        for x, y in zip(back, q):
            self.assertAlmostEqual(x, y, places=6)


def world_matrix(position, basis):
    """A 4x4 world matrix as `mathutils.Matrix` indexes one: `m[row][col]`.

    `basis` is the three local axes as *columns*, which is what a rotation matrix is, so column
    2 is the camera's local +Z in world space.
    """
    return [
        [basis[0][0], basis[1][0], basis[2][0], position[0]],
        [basis[0][1], basis[1][1], basis[2][1], position[1]],
        [basis[0][2], basis[1][2], basis[2][2], position[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


class TheStagingCamera(unittest.TestCase):
    """`ADD-11`: the scene camera's geometry, converted once (`CORE-6`'s `CameraView`)."""

    def test_an_unrotated_camera_looks_along_the_daemons_minus_y(self):
        """A Blender camera looks down its local -Z, which is the daemon's -Y when unrotated.

        So a camera dropped into a scene and not turned is looking at the floor, and the
        look-at point has to be *below* it rather than in front of it: that is the whole content
        of the axis rule for this field, and getting it backwards is the silent failure.
        """
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        position, look_at = convert.camera_position_and_look_at(
            world_matrix((0.0, 0.0, 2.0), identity)
        )
        self.assertEqual(position, (0.0, 2.0, 0.0))
        self.assertEqual(look_at, (0.0, 1.0, 0.0))

    def test_a_camera_turned_to_face_the_origin_aims_at_it(self):
        """Blender's own default: at (0, -4, 1.5), rotated 90 degrees about X, so -Z is +Y."""
        basis = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
        position, look_at = convert.camera_position_and_look_at(
            world_matrix((0.0, -4.0, 1.5), basis)
        )
        self.assertEqual(position, (0.0, 1.5, 4.0))
        # One metre nearer the subject along +Y Blender, which is the daemon's -Z.
        self.assertEqual(look_at, (0.0, 1.5, 3.0))
        self.assertAlmostEqual(
            sum((a - b) ** 2 for a, b in zip(position, look_at)) ** 0.5,
            convert.LOOK_AT_DISTANCE_M,
            places=9,
        )

    def test_a_scaled_camera_object_still_aims_one_metre_away(self):
        """`distance` means metres along the view axis, not metres times the object's scale."""
        basis = ((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0))
        position, look_at = convert.camera_position_and_look_at(
            world_matrix((0.0, 0.0, 2.0), basis)
        )
        self.assertAlmostEqual(
            sum((a - b) ** 2 for a, b in zip(position, look_at)) ** 0.5, 1.0, places=9
        )

    def test_the_unit_scale_applies_to_the_look_at_distance_too(self):
        """A centimetre scene: the look-at point is still one *metre* along the view axis."""
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        position, look_at = convert.camera_position_and_look_at(
            world_matrix((0.0, 0.0, 200.0), identity), 0.01
        )
        self.assertAlmostEqual(position[1], 2.0, places=9)
        self.assertAlmostEqual(look_at[1], 1.0, places=9)

    def test_a_degenerate_basis_still_gives_two_distinct_points(self):
        """Coincident points are the one pair that leaves the view direction undefined."""
        flat = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        position, look_at = convert.camera_position_and_look_at(
            world_matrix((1.0, 2.0, 3.0), flat)
        )
        self.assertNotEqual(position, look_at)

    def test_the_sensor_is_the_horizontal_fit_and_not_blenders_sensor_width(self):
        """Blender's default is a 36 mm horizontal fit, and the other two cases are not."""
        self.assertEqual(convert.horizontal_sensor_mm("HORIZONTAL", 36.0, 24.0, 1920, 1080), 36.0)
        self.assertEqual(convert.horizontal_sensor_mm("AUTO", 36.0, 24.0, 1920, 1080), 36.0)
        # A vertical fit: 24 mm across the height, so 24 * 16/9 across the width.
        self.assertAlmostEqual(
            convert.horizontal_sensor_mm("VERTICAL", 36.0, 24.0, 1920, 1080),
            24.0 * 1920 / 1080,
            places=9,
        )
        # `AUTO` fits the larger dimension, so a portrait render fits the sensor vertically.
        self.assertAlmostEqual(
            convert.horizontal_sensor_mm("AUTO", 36.0, 24.0, 1080, 1920),
            36.0 * 1080 / 1920,
            places=9,
        )
        # A square render: `AUTO` is the horizontal fit, which is also the no-render default.
        self.assertEqual(convert.horizontal_sensor_mm("AUTO", 36.0, 24.0, 512, 512), 36.0)
        self.assertEqual(convert.horizontal_sensor_mm("AUTO", 36.0, 24.0), 36.0)

    def test_a_render_with_no_size_falls_back_to_the_sensor_width(self):
        """Not an error: a non-positive dimension is no aspect ratio, and 36 mm is the value
        Blender would have used for the default fit."""
        self.assertEqual(convert.horizontal_sensor_mm("AUTO", 36.0, 24.0, 0, 1080), 36.0)


if __name__ == "__main__":
    unittest.main()
