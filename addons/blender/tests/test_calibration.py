"""Reading the capture system's calibration, and what it may and may not promise.

The shape under test is `mocap_core::calibration::Calibration` as serde encodes it. The
`Calibration` struct's own Rust definition is the reference; this file asserts that a file the
capture system writes survives the trip unchanged, and that anything else is a *message* rather
than a traceback out of an operator.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from mocap_blender import calibration, protocol

FRONT = {
    "camera_id": "front",
    "world_from_camera": {"position": [0.0, 1.5, -3.0], "rotation": [0.0, 0.1, 0.0, 0.995]},
    "pinhole": {"fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0, "width": 1280, "height": 720},
}

#: Extrinsics without a projection: a valid calibration the daemon cannot stage against.
SIDE = {
    "camera_id": "side",
    "world_from_camera": {"position": [2.0, 1.5, 0.0], "rotation": [0.0, 0.7, 0.0, 0.7]},
}


def written(body) -> str:
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".json", prefix="mocap-calib-", delete=False
    )
    with handle as f:
        json.dump(body, f)
    return handle.name


class Parsing(unittest.TestCase):
    def test_a_capture_systems_file_passes_through_unchanged(self):
        """The file is already in mocap-core's conventions, so nothing is converted here."""
        parsed = calibration.parse({"cameras": [FRONT]})
        self.assertEqual(parsed["cameras"][0]["camera_id"], "front")
        self.assertEqual(
            parsed["cameras"][0]["world_from_camera"]["position"], [0.0, 1.5, -3.0]
        )
        self.assertEqual(
            parsed["cameras"][0]["world_from_camera"]["rotation"], [0.0, 0.1, 0.0, 0.995]
        )
        self.assertEqual(parsed["cameras"][0]["pinhole"]["width"], 1280)

    def test_a_missing_pinhole_becomes_an_explicit_null(self):
        """`pinhole` is `#[serde(default)]`, and ciborium wants the field spelled as null."""
        parsed = calibration.parse({"cameras": [SIDE]})
        self.assertIsNone(parsed["cameras"][0]["pinhole"])

    def test_it_is_the_payload_pushcalibration_carries(self):
        parsed = calibration.parse({"cameras": [FRONT]})
        message = protocol.push_calibration(3, parsed)
        self.assertEqual(protocol.variant_name(message), "PushCalibration")
        body = protocol.variant_payload(message)
        self.assertEqual(body["session"], 3)
        self.assertEqual(body["calibration"], parsed)

    def test_ints_are_widened_to_floats(self):
        parsed = calibration.parse(
            {
                "cameras": [
                    {
                        "camera_id": "a",
                        "world_from_camera": {"position": [0, 1, 2], "rotation": [0, 0, 0, 1]},
                    }
                ]
            }
        )
        for value in parsed["cameras"][0]["world_from_camera"]["position"]:
            self.assertIsInstance(value, float)


class Refusals(unittest.TestCase):
    """Every rejection names the field, because an operator reports the message as-is."""

    def bad(self, body, fragment):
        with self.assertRaises(calibration.CalibrationError) as caught:
            calibration.parse(body)
        self.assertIn(fragment, str(caught.exception))

    def test_not_a_calibration_at_all(self):
        self.bad([], "cameras")
        self.bad({}, "cameras")
        self.bad({"cameras": {}}, "cameras")

    def test_an_empty_camera_list(self):
        self.bad({"cameras": []}, "names no cameras")

    def test_a_nameless_camera(self):
        self.bad({"cameras": [{"world_from_camera": {}}]}, "cameras[0].camera_id")

    def test_a_duplicate_camera_id(self):
        # `Calibration::camera` would silently use the first of the two.
        self.bad({"cameras": [FRONT, dict(FRONT)]}, "appears twice")

    def test_a_wrong_length_vector(self):
        camera = {"camera_id": "a", "world_from_camera": {"position": [0, 1], "rotation": [0] * 4}}
        self.bad({"cameras": [camera]}, "expected 3 numbers")

    def test_a_non_numeric_component(self):
        camera = {
            "camera_id": "a",
            "world_from_camera": {"position": [0, 1, "x"], "rotation": [0, 0, 0, 1]},
        }
        self.bad({"cameras": [camera]}, "is not a number")

    def test_a_boolean_is_not_a_number(self):
        camera = {
            "camera_id": "a",
            "world_from_camera": {"position": [0, 1, True], "rotation": [0, 0, 0, 1]},
        }
        self.bad({"cameras": [camera]}, "is not a number")

    def test_an_incomplete_pinhole(self):
        camera = dict(FRONT, pinhole={"fx": 800.0, "fy": 800.0})
        self.bad({"cameras": [camera]}, "no cx")

    def test_a_fractional_resolution(self):
        camera = dict(FRONT, pinhole=dict(FRONT["pinhole"], width=1280.5))
        self.bad({"cameras": [camera]}, "positive integer")


class Files(unittest.TestCase):
    def test_a_file_the_capture_system_wrote(self):
        path = written({"cameras": [FRONT, SIDE]})
        self.addCleanup(os.unlink, path)
        parsed = calibration.load(path)
        self.assertEqual(calibration.camera_ids(parsed), ["front", "side"])

    def test_no_file_selected_is_a_message(self):
        with self.assertRaises(calibration.CalibrationError) as caught:
            calibration.load("")
        self.assertIn("no calibration file", str(caught.exception))

    def test_a_missing_file_is_a_message(self):
        with self.assertRaises(calibration.CalibrationError) as caught:
            calibration.load(os.path.join(tempfile.gettempdir(), "mocap-no-such-calib.json"))
        self.assertIn("mocap-no-such-calib.json", str(caught.exception))

    def test_a_file_that_is_not_json_is_a_message(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        with handle as f:
            f.write("{not json")
        self.addCleanup(os.unlink, handle.name)
        with self.assertRaises(calibration.CalibrationError) as caught:
            calibration.load(handle.name)
        self.assertIn("not JSON", str(caught.exception))


class WhatItCanOffer(unittest.TestCase):
    """The honest part: only a camera with a projection can stage (`DMN-6`)."""

    def test_only_a_camera_with_a_pinhole_is_stageable(self):
        parsed = calibration.parse({"cameras": [FRONT, SIDE]})
        self.assertEqual(calibration.camera_ids(parsed), ["front", "side"])
        self.assertEqual(calibration.stageable(parsed), ["front"])

    def test_the_summary_says_so_rather_than_implying_every_camera_works(self):
        parsed = calibration.parse({"cameras": [FRONT, SIDE]})
        summary = calibration.summary(parsed)
        self.assertIn("2 camera(s): front, side", summary)
        self.assertIn("1 without a projection, which cannot stage", summary)

    def test_a_fully_projected_calibration_says_nothing_extra(self):
        parsed = calibration.parse({"cameras": [FRONT]})
        self.assertEqual(calibration.summary(parsed), "1 camera(s): front")


if __name__ == "__main__":
    unittest.main()
