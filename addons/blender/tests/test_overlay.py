"""The debug overlays' geometry, outside Blender (`ADD-2`).

What is here is everything the overlays decide before a GPU is involved: the confidence ramp,
the fused joints read out of an `Event::Frame` and the attribute dict handed to the shader. All
of it is plain Python over plain dicts, so it is asserted here rather than inside Blender.

What is **not** here, and why, is in `mocap_blender/ui/overlay.py`'s docstring: installing the
draw handlers needs the real `SpaceView3D` (`tests/test_headless_ui.py`), compiling the shader
and building the batch need `gpu.init()` in a real Blender (same place), and `GPUBatch.draw`
needs a region and a view matrix, which no headless run has.
"""

from __future__ import annotations

import unittest

from mocap_blender import convert, protocol
from mocap_blender.runtime import runtime
from mocap_blender.ui import overlay


def frame(subjects) -> dict:
    """An `Event::Frame` payload: the event body, as `runtime.frame` keeps it."""
    return {"session": 1, "frame": {"frame_index": 0, "subjects": subjects}}


def world_body(positions, space: object = "world") -> dict:
    return {
        "body": {
            "skeleton_id": "canonical55",
            "space": space,
            "joints": [
                {"joint_id": i, "position": p, "rotation": None, "confidence": 1.0}
                for i, p in enumerate(positions)
            ],
        }
    }


class ConfidenceRamp(unittest.TestCase):
    def test_the_ends_are_the_declared_colours(self):
        self.assertEqual(overlay.confidence_colour(0.0), overlay.LOW_CONFIDENCE)
        self.assertEqual(overlay.confidence_colour(1.0), overlay.HIGH_CONFIDENCE)

    def test_it_is_linear_between_them(self):
        middle = overlay.confidence_colour(0.5)
        for component, (low, high) in zip(middle, zip(overlay.LOW_CONFIDENCE, overlay.HIGH_CONFIDENCE)):
            self.assertAlmostEqual(component, (low + high) / 2.0, places=12)

    def test_a_value_outside_the_range_is_clamped_rather_than_extrapolated(self):
        """`mocap-core` validates confidence into `[0, 1]`; a colour outside it is not a colour."""
        self.assertEqual(overlay.confidence_colour(-5.0), overlay.LOW_CONFIDENCE)
        self.assertEqual(overlay.confidence_colour(12.0), overlay.HIGH_CONFIDENCE)


class FusedJoints(unittest.TestCase):
    def test_world_space_joints_are_converted_through_convert(self):
        """The one home for the Y-up/Z-up conversion is `convert`, overlay included."""
        positions = [[0.0, 1.0, 2.0], [-1.0, 0.5, 0.25]]
        points, skipped = overlay.fused_points(frame([world_body(positions)]))
        self.assertEqual(skipped, 0)
        self.assertEqual(
            points, [convert.position_to_blender((p[0], p[1], p[2])) for p in positions]
        )

    def test_the_scene_unit_scale_is_honoured(self):
        points, _ = overlay.fused_points(frame([world_body([[0.0, 2.0, 0.0]])]), 2.0)
        self.assertEqual(points, [convert.position_to_blender((0.0, 2.0, 0.0), 2.0)])

    def test_a_joint_with_no_position_is_not_a_measurement(self):
        body = world_body([[0.0, 1.0, 0.0]])
        body["body"]["joints"].append(
            {"joint_id": 9, "position": None, "rotation": None, "confidence": 0.0}
        )
        points, _ = overlay.fused_points(frame([body]))
        self.assertEqual(len(points), 1)

    def test_an_image_space_observation_is_counted_and_not_projected(self):
        """`Space::Image` is `[u, v, depth]` in pixels: not viewport geometry, and the addon
        estimates nothing about cameras, so it is reported rather than guessed at."""
        image = {"image": {"camera_id": "front", "depth_hint": False}}
        points, skipped = overlay.fused_points(
            frame([world_body([[0.0, 1.0, 0.0]]), world_body([[10.0, 20.0, 0.0]], image)])
        )
        self.assertEqual(len(points), 1)
        self.assertEqual(skipped, 1)

    def test_a_subject_with_no_body_observation_is_skipped_silently(self):
        points, skipped = overlay.fused_points(frame([{"body": None, "face": {}}]))
        self.assertEqual((points, skipped), ([], 0))

    def test_a_bare_frame_and_an_event_body_are_the_same_question(self):
        body = world_body([[0.0, 1.0, 0.0]])
        event = frame([body])
        self.assertEqual(
            overlay.fused_points(event), overlay.fused_points(event["frame"])
        )

    def test_no_frame_at_all_draws_nothing(self):
        self.assertEqual(overlay.fused_points(None), ([], 0))


class Geometry(unittest.TestCase):
    def test_the_attribute_dict_is_what_the_shader_wants(self):
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        colours = [overlay.FUSED_COLOUR, overlay.FUSED_COLOUR]
        self.assertEqual(
            overlay.point_geometry(points, colours), {"pos": points, "color": colours}
        )


class Subscription(unittest.TestCase):
    def test_the_overlay_asks_for_the_pose_stream_as_well(self):
        """`Subscribe` replaces the connection's subscription rather than adding to it
        (`Session::subscribe` drops the previous `Subscriber`), so asking for `Frames` alone
        would stop the poses the character is driven from."""
        self.assertIn(protocol.StreamKind.FRAMES, overlay.OVERLAY_STREAMS)
        self.assertIn(protocol.StreamKind.POSES, overlay.OVERLAY_STREAMS)

    def test_with_no_session_there_is_nothing_to_ask(self):
        self.assertIsNone(overlay.request_streams())


class _Settings:
    """Just the toggles `status_lines` reads."""

    def __init__(self, **kwargs):
        self.show_fused_skeleton = False
        self.show_confidence = False
        self.show_physical_body = False
        self.__dict__.update(kwargs)


class StatusLines(unittest.TestCase):
    def setUp(self):
        self.frame = runtime.frame
        self.confidence = runtime.confidence
        runtime.frame = None
        runtime.confidence = ()

    def tearDown(self):
        runtime.frame = self.frame
        runtime.confidence = self.confidence

    def test_nothing_is_said_about_an_overlay_that_is_off(self):
        self.assertEqual(overlay.status_lines(_Settings()), [])

    def test_an_overlay_with_no_data_says_so_rather_than_looking_broken(self):
        lines = overlay.status_lines(_Settings(show_fused_skeleton=True, show_confidence=True))
        self.assertIn("fused skeleton: no perception frame has arrived", lines)
        self.assertIn("confidence: no pose frame has carried one", lines)

    def test_the_fused_count_is_the_points_it_would_draw(self):
        runtime.frame = frame([world_body([[0.0, 1.0, 0.0], [0.0, 1.2, 0.0]])])
        lines = overlay.status_lines(_Settings(show_fused_skeleton=True))
        self.assertIn("fused skeleton: 2 fused joint(s)", lines)

    def test_the_physical_body_has_no_stream_and_the_panel_says_it(self):
        """No `StreamKind` carries a simulated body, so the toggle draws nothing; the reason is
        drawn instead of leaving a control that quietly does nothing (`ADD-2`)."""
        lines = overlay.status_lines(_Settings(show_physical_body=True))
        self.assertEqual(lines, ["the Physical Body is not on the wire: no stream carries it"])
        self.assertNotIn(overlay.PHYSICAL, overlay.KINDS)


if __name__ == "__main__":
    unittest.main()
