"""`clip.py` against the Rust it mirrors.

`mocap-retarget`'s `clip.rs` owns the curve enumeration and the layer partition, and
`crates/mocap-rig/data/canonical_rig.toml` owns the joint groups the partition reads. This
module checks the Python copy against both, so the copy cannot drift silently: the joint
test reads the TOML itself, and the partition tests restate `layer_of`'s rule rather than
calling the function they are checking.
"""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

from mocap_blender import clip

CANONICAL_RIG = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data" / "canonical_rig.toml"
)


def _rig_bones():
    with open(CANONICAL_RIG, "rb") as f:
        return tomllib.load(f)["bone"]


class TheJointMirror(unittest.TestCase):
    """`CANONICAL_JOINTS` is `canonical_rig.toml`'s `[[bone]]` list, in file order."""

    def test_the_names_and_groups_match_the_rust_data(self):
        bones = _rig_bones()
        self.assertEqual(len(bones), len(clip.CANONICAL_JOINTS))
        for index, bone in enumerate(bones):
            name, group = clip.CANONICAL_JOINTS[index]
            self.assertEqual((name, group), (bone["name"], bone["group"]), f"joint {index}")

    def test_the_skeleton_id_counts_the_joints(self):
        self.assertEqual(clip.CANONICAL_SKELETON, f"canonical{len(clip.CANONICAL_JOINTS)}")

    def test_every_group_the_rig_uses_is_one_layer_of_knows(self):
        """A group this module has never seen would silently fall into `body`."""
        known = {"torso", "head", "face", "arm", "hand", "finger", "leg", "foot"}
        self.assertEqual({group for _, group in clip.CANONICAL_JOINTS}, known)


class TheCurveOrder(unittest.TestCase):
    """`Clip::curves`: root, bones, face weights, channels, in that order."""

    def test_the_order_is_the_rust_order(self):
        got = clip.curves(2, face_len=2, channel_names=("stretch", "squash"))
        self.assertEqual(
            got,
            [
                (clip.ROOT,),
                (clip.BONE, 0),
                (clip.BONE, 1),
                (clip.WEIGHT, 0),
                (clip.WEIGHT, 1),
                (clip.CHANNEL, "squash"),
                (clip.CHANNEL, "stretch"),
            ],
        )

    def test_channels_are_sorted_like_the_btreeset_they_come_from(self):
        got = clip.curves(0, channel_names=("z", "a", "m"))
        self.assertEqual([c[1] for c in got[1:]], ["a", "m", "z"])


class ThePartition(unittest.TestCase):
    def setUp(self):
        self.joints = len(clip.CANONICAL_JOINTS)
        self.layers = clip.layers(
            self.joints, face_len=52, channel_names=("squash", "stretch")
        )

    def test_every_layer_is_present(self):
        self.assertEqual(sorted(self.layers), sorted(clip.LAYERS))

    def test_it_is_a_partition_of_the_curve_set(self):
        expected = clip.curves(self.joints, 52, ("squash", "stretch"))
        placed = [c for name in clip.LAYERS for c in self.layers[name]]
        self.assertEqual(sorted(placed), sorted(expected), "a curve was dropped or duplicated")
        self.assertEqual(len(placed), len(set(placed)), "a curve is in two layers")

    def test_the_rule_is_clip_rs_rule(self):
        """Restated from `layer_of`: hands take hand and finger bones, face takes face bones."""
        for index, (name, group) in enumerate(clip.CANONICAL_JOINTS):
            if group in ("hand", "finger"):
                want = clip.HANDS
            elif group == "face":
                want = clip.FACE
            else:
                want = clip.BODY
            self.assertEqual(clip.layer_of((clip.BONE, index)), want, name)
        self.assertEqual(clip.layer_of((clip.ROOT,)), clip.BODY)
        self.assertEqual(clip.layer_of((clip.WEIGHT, 7)), clip.FACE)
        self.assertEqual(clip.layer_of((clip.CHANNEL, "squash")), clip.DEFORMATION)

    def test_a_bone_past_the_end_of_the_rig_reads_as_body(self):
        """Rust's `_ => Layer::Body` for a joint index the rig does not have."""
        self.assertEqual(clip.layer_of((clip.BONE, 10_000)), clip.BODY)

    def test_the_canonical_counts(self):
        """The numbers the bake test asserts against, from the rig's own group counts."""
        self.assertEqual(len(self.layers[clip.HANDS]), 32)  # 2 hands + 30 fingers
        self.assertEqual(len(self.layers[clip.BODY]), 21)  # root + 20 non-hand, non-face bones
        self.assertEqual(len(self.layers[clip.FACE]), 55)  # 3 face bones + 52 weights
        self.assertEqual(len(self.layers[clip.DEFORMATION]), 2)

    def test_components_per_curve(self):
        self.assertEqual(clip.components((clip.ROOT,)), 3)
        self.assertEqual(clip.components((clip.BONE, 0)), 4)
        self.assertEqual(clip.components((clip.WEIGHT, 0)), 1)
        self.assertEqual(clip.components((clip.CHANNEL, "squash")), 1)

    def test_an_unknown_curve_kind_is_refused_rather_than_placed(self):
        with self.assertRaises(ValueError):
            clip.layer_of(("contacts", 0))


if __name__ == "__main__":
    unittest.main()
