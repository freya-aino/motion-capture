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


if __name__ == "__main__":
    unittest.main()
