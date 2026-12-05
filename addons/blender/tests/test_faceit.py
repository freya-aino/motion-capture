"""Tests for ARKit-52 / Faceit shape-key matching."""

from __future__ import annotations

import unittest

from mocap_blender import faceit


class CanonicalList(unittest.TestCase):
    def test_all_fifty_two_present(self):
        self.assertEqual(len(faceit.ARKIT52_NAMES), 52)
        self.assertEqual(len(set(faceit.ARKIT52_NAMES)), 52)

    def test_order_matches_the_rust_constant(self):
        """`mocap_core::topology::ARKIT52_NAMES`, verbatim: the order is the wire contract."""
        self.assertEqual(
            list(faceit.ARKIT52_NAMES),
            [
                "eyeBlinkLeft",
                "eyeLookDownLeft",
                "eyeLookInLeft",
                "eyeLookOutLeft",
                "eyeLookUpLeft",
                "eyeSquintLeft",
                "eyeWideLeft",
                "eyeBlinkRight",
                "eyeLookDownRight",
                "eyeLookInRight",
                "eyeLookOutRight",
                "eyeLookUpRight",
                "eyeSquintRight",
                "eyeWideRight",
                "jawForward",
                "jawLeft",
                "jawRight",
                "jawOpen",
                "mouthClose",
                "mouthFunnel",
                "mouthPucker",
                "mouthLeft",
                "mouthRight",
                "mouthSmileLeft",
                "mouthSmileRight",
                "mouthFrownLeft",
                "mouthFrownRight",
                "mouthDimpleLeft",
                "mouthDimpleRight",
                "mouthStretchLeft",
                "mouthStretchRight",
                "mouthRollLower",
                "mouthRollUpper",
                "mouthShrugLower",
                "mouthShrugUpper",
                "mouthPressLeft",
                "mouthPressRight",
                "mouthLowerDownLeft",
                "mouthLowerDownRight",
                "mouthUpperUpLeft",
                "mouthUpperUpRight",
                "browDownLeft",
                "browDownRight",
                "browInnerUp",
                "browOuterUpLeft",
                "browOuterUpRight",
                "cheekPuff",
                "cheekSquintLeft",
                "cheekSquintRight",
                "noseSneerLeft",
                "noseSneerRight",
                "tongueOut",
            ],
        )

    def test_index_is_the_face_weight_order(self):
        self.assertEqual(faceit.ARKIT52_INDEX["eyeBlinkLeft"], 0)
        self.assertEqual(faceit.ARKIT52_INDEX["tongueOut"], 51)
        self.assertEqual(len(faceit.ARKIT52_INDEX), 52)

    def test_face_set_id(self):
        self.assertEqual(faceit.FACE_SET, "arkit52")

    def test_fingerprints_do_not_collide(self):
        prints = {faceit.fingerprint(n) for n in faceit.ARKIT52_NAMES}
        self.assertEqual(len(prints), 52)

    def test_canonical_names_match_themselves(self):
        for name in faceit.ARKIT52_NAMES:
            self.assertEqual(faceit.match_name(name), name)


class Tolerance(unittest.TestCase):
    def test_case_insensitive(self):
        for spelling in ("eyeblinkleft", "EYEBLINKLEFT", "EyeBlinkLeft", "eYeBlInKlEfT"):
            self.assertEqual(faceit.match_name(spelling), "eyeBlinkLeft")

    def test_separator_insensitive(self):
        for spelling in (
            "eye_blink_left",
            "eye-blink-left",
            "eye blink left",
            "eye.blink.left",
            "eye/blink/left",
            "eye__blink--left",
            "  eyeBlinkLeft  ",
        ):
            self.assertEqual(faceit.match_name(spelling), "eyeBlinkLeft")

    def test_short_side_suffixes(self):
        self.assertEqual(faceit.match_name("eyeBlink_L"), "eyeBlinkLeft")
        self.assertEqual(faceit.match_name("eyeBlink_R"), "eyeBlinkRight")
        self.assertEqual(faceit.match_name("mouthSmile.lt"), "mouthSmileLeft")
        self.assertEqual(faceit.match_name("mouthSmile.rt"), "mouthSmileRight")
        self.assertEqual(faceit.match_name("browOuterUp_lf"), "browOuterUpLeft")

    def test_namespace_prefix_stripped_when_separated(self):
        for spelling in (
            "ARKit_eyeBlink_L",
            "arkit52.eyeBlinkLeft",
            "bs_eyeBlinkLeft",
            "sk-eyeBlinkLeft",
            "blendshape eyeBlinkLeft",
        ):
            self.assertEqual(faceit.match_name(spelling), "eyeBlinkLeft")

    def test_namespace_is_not_stripped_from_a_camel_run(self):
        """Documented limit: without a separator a prefix cannot be told from a real word."""
        self.assertIsNone(faceit.match_name("ARKitEyeBlinkLeft"))

    def test_non_arkit_names_are_not_guessed_at(self):
        for name in (
            "Basis",
            "",
            "eyeBlink",
            "eyeBlinkMiddle",
            "mouthSmileLeftCorrective",
            "viseme_AA",
            "jawOpenWide",
            "browDown",
        ):
            with self.subTest(name=name):
                self.assertIsNone(faceit.match_name(name))

    def test_a_trailing_side_word_is_not_invented(self):
        self.assertIsNone(faceit.match_name("cheekPuff_L"))


class Mapping(unittest.TestCase):
    def test_complete_faceit_character(self):
        mapping = faceit.map_shape_keys(["Basis"] + list(faceit.ARKIT52_NAMES))
        self.assertTrue(mapping.complete)
        self.assertEqual(len(mapping), 52)
        self.assertEqual(mapping.missing, [])
        self.assertEqual(mapping.unmatched, ["Basis"])
        self.assertEqual(mapping.by_index[0], "eyeBlinkLeft")
        self.assertIn("52/52", mapping.report())

    def test_partial_character_reports_what_is_missing_in_canonical_order(self):
        mapping = faceit.map_shape_keys(["jawOpen", "eyeBlink_R", "tongue_out"])
        self.assertEqual(len(mapping), 3)
        self.assertEqual(mapping.matched["eyeBlinkRight"], "eyeBlink_R")
        self.assertEqual(mapping.by_index[faceit.ARKIT52_INDEX["jawOpen"]], "jawOpen")
        self.assertEqual(mapping.missing[0], "eyeBlinkLeft")
        self.assertEqual(len(mapping.missing), 49)
        self.assertFalse(mapping.complete)

    def test_ambiguous_keys_are_reported_and_never_used(self):
        mapping = faceit.map_shape_keys(["jawOpen", "jaw_open", "cheekPuff"])
        self.assertIn("jawOpen", mapping.ambiguous)
        self.assertEqual(mapping.ambiguous["jawOpen"], ["jawOpen", "jaw_open"])
        self.assertIsNone(mapping.by_index[faceit.ARKIT52_INDEX["jawOpen"]])
        self.assertEqual(mapping.matched, {"cheekPuff": "cheekPuff"})
        self.assertFalse(mapping.complete)
        self.assertIn("ambiguous", mapping.report())

    def test_empty_mesh(self):
        mapping = faceit.map_shape_keys([])
        self.assertEqual(len(mapping), 0)
        self.assertEqual(len(mapping.missing), 52)
        self.assertEqual(mapping.unmatched, [])

    def test_by_index_length_is_the_face_weight_length(self):
        mapping = faceit.map_shape_keys(["jawOpen"])
        self.assertEqual(len(mapping.by_index), 52)


if __name__ == "__main__":
    unittest.main()
