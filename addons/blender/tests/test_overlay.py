"""The debug overlays' geometry, outside Blender (`ADD-2`).

What is here is everything the overlays decide before a GPU is involved: the confidence ramp,
the fused joints read out of an `Event::Frame`, the Physical Body's wireframe built out of an
`Event::Body`, which streams the toggles ask for, and the attribute dict handed to the shader.
All of it is plain Python over plain data, so it is asserted here rather than inside Blender.

What is **not** here, and why, is in `mocap_blender/ui/overlay.py`'s docstring: installing the
draw handlers needs the real `SpaceView3D` (`tests/test_headless_ui.py`), compiling the shader
and building the batch need `gpu.init()` in a real Blender (same place), and `GPUBatch.draw`
needs a region and a view matrix, which no headless run has.
"""

from __future__ import annotations

import math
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


def capsule(a, b, radius) -> dict:
    return {"Capsule": {"a": list(a), "b": list(b), "radius": radius}}


def sphere(centre, radius) -> dict:
    return {"Sphere": {"centre": list(centre), "radius": radius}}


def box(centre, rotation, half) -> dict:
    return {"Box": {"centre": list(centre), "rotation": list(rotation), "half": list(half)}}


def body_payload(links, pads=(), contacts=(), track=1, frame_index=0) -> dict:
    """A `TrackBody` as the wire carries it."""
    return {
        "track_id": track,
        "frame_index": frame_index,
        "timestamp": frame_index / 30.0,
        "links": list(links),
        "pads": list(pads),
        "contacts": list(contacts),
    }


def distance(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def distance_to_segment(point, a, b) -> float:
    span = [y - x for x, y in zip(a, b)]
    length2 = sum(c * c for c in span)
    t = sum((p - x) * c for p, x, c in zip(point, a, span)) / length2
    t = min(1.0, max(0.0, t))
    return distance(point, [x + t * c for x, c in zip(a, span)])


class PhysicalBodyWireframe(unittest.TestCase):
    """The Physical Body's geometry (`ADD-2`): each shape drawn as what the wire says it is.

    Every assertion is a property of the shape -- every vertex of a sphere's wireframe is one
    radius from its centre -- rather than a list of expected vertices, so the tessellation can
    change without the test having to be told.
    """

    def test_every_vertex_of_a_sphere_is_one_radius_from_its_centre(self):
        shape = protocol.body_shape(sphere((1.0, 2.0, 3.0), 0.25))
        segments = overlay.shape_segments(shape)
        self.assertEqual(len(segments), 3 * overlay.RING_SEGMENTS)
        for start, end in segments:
            for vertex in (start, end):
                self.assertAlmostEqual(distance(vertex, (1.0, 2.0, 3.0)), 0.25, places=12)

    def test_every_vertex_of_a_capsule_is_one_radius_from_its_axis(self):
        """The defining property of a capsule, and it holds for an axis that is not a world
        axis -- which is every limb that is not hanging straight down."""
        a, b = (0.1, 0.9, 0.0), (0.3, 0.5, 0.2)
        shape = protocol.body_shape(capsule(a, b, 0.07))
        segments = overlay.shape_segments(shape)
        self.assertTrue(segments)
        for start, end in segments:
            for vertex in (start, end):
                self.assertAlmostEqual(distance_to_segment(vertex, a, b), 0.07, places=12)
        # And it reaches both ends of what it claims to span: the caps go a radius past them.
        along = [y - x for x, y in zip(a, b)]
        length = math.sqrt(sum(c * c for c in along))
        reach = [
            sum((v - x) * c for v, x, c in zip(vertex, a, along)) / length
            for segment in segments
            for vertex in segment
        ]
        self.assertAlmostEqual(min(reach), -0.07, places=12)
        self.assertAlmostEqual(max(reach), length + 0.07, places=12)

    def test_a_capsule_along_each_world_axis_does_not_degenerate(self):
        for b in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)):
            with self.subTest(b=b):
                shape = protocol.body_shape(capsule((0.0, 0.0, 0.0), b, 0.1))
                for start, end in overlay.shape_segments(shape):
                    for vertex in (start, end):
                        self.assertAlmostEqual(
                            distance_to_segment(vertex, (0.0, 0.0, 0.0), b), 0.1, places=12
                        )

    def test_a_capsule_with_no_length_is_the_sphere_it_then_is(self):
        point = (0.0, 1.0, 0.0)
        degenerate = protocol.body_shape(capsule(point, point, 0.1))
        self.assertEqual(
            overlay.shape_segments(degenerate),
            overlay.shape_segments(protocol.body_shape(sphere(point, 0.1))),
        )

    def test_a_box_is_its_twelve_edges_along_its_own_axes(self):
        """Half a turn about Y is not the identity: X and Z change sign, so a box whose frame
        were ignored would have its corners elsewhere. A quarter turn is used so the half
        extents along X and Z visibly swap."""
        quarter = math.sqrt(0.5)
        centre, half = (0.0, 1.0, 0.0), (0.3, 0.1, 0.2)
        shape = protocol.body_shape(box(centre, (0.0, quarter, 0.0, quarter), half))
        segments = overlay.shape_segments(shape)
        self.assertEqual(len(segments), 12)
        corners = {tuple(round(c, 9) for c in vertex) for segment in segments for vertex in segment}
        self.assertEqual(len(corners), 8)
        # A quarter turn about +Y takes +X to -Z and +Z to +X: the 0.3 extent lies along Z.
        self.assertEqual({abs(c[0]) for c in corners}, {0.2})
        self.assertEqual({round(abs(c[1] - 1.0), 9) for c in corners}, {0.1})
        self.assertEqual({abs(c[2]) for c in corners}, {0.3})
        lengths = sorted(round(distance(a, b), 9) for a, b in segments)
        self.assertEqual(lengths, [0.2] * 4 + [0.4] * 4 + [0.6] * 4)

    def test_a_body_is_its_links_its_pads_and_its_contacts_each_in_its_own_colour(self):
        body = protocol.track_body(
            body_payload(
                [sphere((0.0, 1.0, 0.0), 0.1), capsule((0.0, 0.5, 0.0), (0.0, 0.1, 0.0), 0.05)],
                pads=[{"link": 1, "centre": [0.0, 0.03, -0.05], "radius": 0.03}],
                contacts=[
                    {
                        "link": 1,
                        "position": [0.0, 0.0, -0.05],
                        "normal": [0.0, 2.0, 0.0],
                        "force": 400.0,
                        "depth": 0.001,
                    }
                ],
            )
        )
        segments, colours = overlay.body_segments(body)
        self.assertEqual(len(segments), len(colours))
        by_colour = {c: colours.count(c) for c in set(colours)}
        links = sum(len(overlay.shape_segments(shape)) for shape in body.links)
        self.assertEqual(by_colour[overlay.BODY_COLOUR], links)
        self.assertEqual(by_colour[overlay.PAD_COLOUR], 3 * overlay.RING_SEGMENTS)
        self.assertEqual(by_colour[overlay.CONTACT_COLOUR], 1)
        # The contact is its normal at a fixed length: not the force, and not the normal's own.
        start, end = segments[colours.index(overlay.CONTACT_COLOUR)]
        self.assertEqual(start, (0.0, 0.0, -0.05))
        self.assertAlmostEqual(distance(start, end), overlay.CONTACT_LENGTH_M, places=12)
        self.assertAlmostEqual(end[1], overlay.CONTACT_LENGTH_M, places=12)

    def test_the_lines_cross_into_blender_through_convert_and_come_in_pairs(self):
        body = protocol.track_body(body_payload([capsule((0.0, 1.0, 0.0), (0.0, 0.5, 0.25), 0.1)]))
        segments, _ = overlay.body_segments(body)
        for unit_scale in (1.0, 0.01):
            with self.subTest(unit_scale=unit_scale):
                positions, colours = overlay.body_lines([body], unit_scale)
                self.assertEqual(len(positions), 2 * len(segments))
                self.assertEqual(len(colours), len(positions))
                want = [
                    convert.position_to_blender(vertex, unit_scale)
                    for segment in segments
                    for vertex in segment
                ]
                self.assertEqual(positions, want)

    def test_no_body_draws_nothing(self):
        self.assertEqual(overlay.body_lines([]), ([], []))

    def test_the_body_is_drawn_as_lines_and_the_other_two_as_points(self):
        self.assertEqual(overlay.PRIMITIVE[overlay.PHYSICAL], "LINES")
        self.assertEqual(overlay.PRIMITIVE[overlay.FUSED], "POINTS")
        self.assertEqual(overlay.PRIMITIVE[overlay.CONFIDENCE], "POINTS")
        self.assertEqual(set(overlay.PRIMITIVE), set(overlay.KINDS))
        self.assertEqual(set(overlay.GEOMETRY), set(overlay.KINDS))


class _Settings:
    """Just the toggles `streams` and `status_lines` read."""

    def __init__(self, **kwargs):
        self.show_fused_skeleton = False
        self.show_confidence = False
        self.show_physical_body = False
        self.__dict__.update(kwargs)


class _Client:
    """The surface `overlay.streams` and `Runtime.subscribe` use of a client."""

    connected = True

    def __init__(self, capabilities=(protocol.CAPABILITY_BODY_STREAM,)):
        self.capabilities = set(capabilities)
        self.requests = []

    def supports(self, capability):
        return capability in self.capabilities

    def request(self, command):
        self.requests.append(command)
        return len(self.requests)


class _RuntimeState(unittest.TestCase):
    """Borrows the module's `runtime` singleton and puts it back."""

    FIELDS = ("frame", "confidence", "client", "session", "bodies", "body_refusal")

    def setUp(self):
        self.saved = {field: getattr(runtime, field) for field in self.FIELDS}
        runtime.frame = None
        runtime.confidence = ()
        runtime.client = None
        runtime.session = None
        runtime.bodies = {}
        runtime.body_refusal = None

    def tearDown(self):
        for field, value in self.saved.items():
            setattr(runtime, field, value)


class Subscription(_RuntimeState):
    def test_the_overlay_asks_for_the_pose_stream_as_well(self):
        """`Subscribe` replaces the connection's subscription rather than adding to it
        (`Session::subscribe` drops the previous `Subscriber`), so asking for `Frames` alone
        would stop the poses the character is driven from."""
        self.assertIn(protocol.StreamKind.FRAMES, overlay.OVERLAY_STREAMS)
        self.assertIn(protocol.StreamKind.POSES, overlay.OVERLAY_STREAMS)
        self.assertEqual(
            overlay.streams(_Settings(show_fused_skeleton=True)), overlay.OVERLAY_STREAMS
        )

    def test_with_no_session_there_is_nothing_to_ask(self):
        self.assertIsNone(overlay.request_streams(_Settings(show_fused_skeleton=True)))

    def test_an_overlay_that_needs_no_stream_asks_for_none(self):
        """The confidence overlay reads the pose stream, which is not this module's to ask
        for: a `Subscribe` naming `Poses` alone would only replace whatever is subscribed."""
        runtime.client, runtime.session = _Client(), 3
        self.assertEqual(overlay.streams(_Settings(show_confidence=True)), ())
        self.assertIsNone(overlay.request_streams(_Settings(show_confidence=True)))
        self.assertEqual(runtime.client.requests, [])
        self.assertEqual(overlay.streams(None), ())

    def test_both_overlays_travel_in_one_subscribe(self):
        """Two toggles, one message: the second `Subscribe` would otherwise cancel the first."""
        runtime.client, runtime.session = _Client(), 3
        settings = _Settings(show_fused_skeleton=True, show_physical_body=True)
        self.assertIsNotNone(overlay.request_streams(settings))
        self.assertEqual(
            runtime.client.requests,
            [protocol.Commands.subscribe(3, ["Poses", "Frames", "Body"])],
        )

    def test_the_body_stream_is_not_named_to_a_daemon_that_cannot_decode_it(self):
        """An older daemon cannot *decode* `Body`, so the whole `Subscribe` would be lost with
        it -- including the `Frames` the other overlay asked for."""
        runtime.client, runtime.session = _Client(capabilities=()), 3
        settings = _Settings(show_fused_skeleton=True, show_physical_body=True)
        self.assertEqual(overlay.streams(settings), overlay.OVERLAY_STREAMS)
        self.assertEqual(overlay.streams(_Settings(show_physical_body=True)), ())

    def test_a_session_that_refused_the_body_is_not_asked_again(self):
        runtime.client, runtime.session = _Client(), 3
        runtime.body_refusal = "session 3 does not align"
        settings = _Settings(show_fused_skeleton=True, show_physical_body=True)
        self.assertEqual(overlay.streams(settings), overlay.OVERLAY_STREAMS)


class StatusLines(_RuntimeState):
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

    def test_the_physical_body_is_an_overlay_like_the_others(self):
        """It used to be the toggle with no stream behind it; `StreamKind::Body` is one."""
        self.assertIn(overlay.PHYSICAL, overlay.KINDS)

    def test_an_absent_body_gives_the_most_specific_reason_there_is(self):
        """Nothing drawn is four different situations, and the panel tells them apart."""
        settings = _Settings(show_physical_body=True)
        self.assertEqual(overlay.status_lines(settings), ["Physical Body: not connected"])
        runtime.client = _Client(capabilities=())
        self.assertEqual(
            overlay.status_lines(settings),
            ["Physical Body: this daemon does not advertise body_stream, so it sends none"],
        )
        runtime.client = _Client()
        self.assertEqual(
            overlay.status_lines(settings), ["Physical Body: no session to ask for one"]
        )
        runtime.session = 3
        self.assertEqual(
            overlay.status_lines(settings),
            ["Physical Body: no body has arrived; it exists only while the session aligns"],
        )

    def test_the_daemons_refusal_is_shown_in_its_own_words(self):
        runtime.client, runtime.session = _Client(), 3
        runtime.body_refusal = "session 3 does not align, so it has no Physical Body to stream"
        self.assertEqual(
            overlay.status_lines(_Settings(show_physical_body=True)),
            ["Physical Body: session 3 does not align, so it has no Physical Body to stream"],
        )

    def test_a_body_that_has_arrived_is_described_track_by_track(self):
        runtime.client, runtime.session = _Client(), 3
        for track in (2, 1):
            runtime.bodies[track] = protocol.track_body(
                body_payload([sphere((0.0, 1.0, 0.0), 0.1)] * track, track=track)
            )
        self.assertEqual(
            overlay.status_lines(_Settings(show_physical_body=True)),
            [
                "Physical Body, track 1: 1 link(s), 0 contact(s)",
                "Physical Body, track 2: 2 link(s), 0 contact(s)",
            ],
        )


if __name__ == "__main__":
    unittest.main()
