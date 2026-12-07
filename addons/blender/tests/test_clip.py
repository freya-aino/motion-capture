"""`clip.py` against the Rust it mirrors.

`mocap-retarget`'s `clip.rs` owns the curve enumeration and the layer partition, and this module
checks the Python copy of *that rule* against it: the partition tests restate `layer_of`'s rule
rather than calling the function they are checking.

Where the joint groups come from (`ADD-8`)
------------------------------------------
Not from `clip`. The addon has no copy of the rig any more: `layer_of` is given the groups of
the rig the daemon described (`Command::DescribeRig` -> `Reply::Rig`). So the rig in these tests
is a *fixture*, built out of `crates/mocap-rig/data/canonical_rig.toml` and fed through
`protocol.rig_description` exactly as a reply would be -- which also puts the decode path in
front of the partition. That the real daemon answers this description is
`test_daemon_launch.py`'s `RealDaemon`; that the layer split a Blender bake writes comes from it
is `test_headless_blender.py`'s.
"""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

from mocap_blender import clip, protocol

CANONICAL_RIG = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data" / "canonical_rig.toml"
)


def _rig_bones():
    with open(CANONICAL_RIG, "rb") as f:
        return tomllib.load(f)["bone"]


def described_rig(bones=None) -> protocol.RigDescription:
    """The Canonical Rig as a `Reply::Rig` payload would describe it, decoded."""
    bones = _rig_bones() if bones is None else bones
    return protocol.rig_description(
        {
            "skeleton_id": protocol.CANONICAL_SKELETON,
            "joints": [{"name": b["name"], "group": b["group"]} for b in bones],
            "face_set": "arkit52",
        }
    )


class TheGroupVocabulary(unittest.TestCase):
    def test_every_group_the_rig_uses_is_one_the_layer_rule_knows(self):
        """A group the addon has never seen falls into `body`, so an unknown one must be loud.

        The rig's groups are checked against the protocol's `JointGroup` vocabulary rather than
        against a list in `clip`: the two are the same vocabulary on purpose (`CORE-8`).
        """
        used = {bone["group"] for bone in _rig_bones()}
        self.assertEqual(used, set(protocol.JointGroup.ALL) - {protocol.JointGroup.OTHER})

    def test_clip_names_no_rig_data_of_its_own(self):
        """The mirror `ADD-8` deleted: no joint names, no groups, no joint count in this module."""
        for gone in ("CANONICAL_JOINTS", "CANONICAL_GROUPS", "CANONICAL_SKELETON"):
            self.assertFalse(hasattr(clip, gone), f"clip.{gone} is a rig mirror again")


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
        self.rig = described_rig()
        self.joints = len(self.rig)
        self.layers = clip.layers(
            self.joints, face_len=52, channel_names=("squash", "stretch"), groups=self.rig.groups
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
        for index, (name, group) in enumerate(self.rig.joints):
            if group in ("hand", "finger"):
                want = clip.HANDS
            elif group == "face":
                want = clip.FACE
            else:
                want = clip.BODY
            self.assertEqual(clip.layer_of((clip.BONE, index), self.rig.groups), want, name)
        self.assertEqual(clip.layer_of((clip.ROOT,)), clip.BODY)
        self.assertEqual(clip.layer_of((clip.WEIGHT, 7)), clip.FACE)
        self.assertEqual(clip.layer_of((clip.CHANNEL, "squash")), clip.DEFORMATION)

    def test_a_bone_past_the_end_of_the_rig_reads_as_body(self):
        """Rust's `_ => Layer::Body` for a joint index the rig does not have."""
        self.assertEqual(clip.layer_of((clip.BONE, 10_000), self.rig.groups), clip.BODY)

    def test_an_undescribed_rig_is_one_body_layer_rather_than_a_guessed_split(self):
        """A daemon that does not advertise `describe_rig`: no groups, so no split (`ADD-8`).

        Every bone reads as `body` -- the same answer Rust gives a joint index its rig does not
        have -- so the partition stays total and the bake still lands.
        """
        layers = clip.layers(self.joints, face_len=52, channel_names=("squash",))
        self.assertEqual(len(layers[clip.BODY]), 1 + self.joints)
        self.assertEqual(layers[clip.HANDS], [])
        # The face *weights* are still the face layer: they are not rig data.
        self.assertEqual(len(layers[clip.FACE]), 52)
        self.assertEqual(len(layers[clip.DEFORMATION]), 1)

    def test_a_group_the_addon_cannot_place_falls_into_body_and_is_reported(self):
        bones = [{"name": "pelvis", "group": "torso"}, {"name": "tail", "group": "tail"}]
        rig = described_rig(bones)
        self.assertEqual(clip.layer_of((clip.BONE, 1), rig.groups), clip.BODY)
        self.assertEqual(rig.unplaceable, (1,))

    def test_a_shorter_rig_partitions_by_its_own_joints(self):
        """The toe-less case: 53 joints, and nothing reads 55 off the skeleton id."""
        bones = [b for b in _rig_bones() if b["name"] not in ("toe_l", "toe_r")]
        rig = described_rig(bones)
        self.assertEqual(len(rig), 53)
        layers = clip.layers(len(rig), face_len=52, groups=rig.groups)
        self.assertEqual(len(layers[clip.HANDS]), 32)
        self.assertEqual(len(layers[clip.BODY]), 19)  # root + 20 - 2 toes
        self.assertEqual(sum(len(v) for v in layers.values()), 1 + 53 + 52)

    def test_the_canonical_counts(self):
        """The numbers the bake test asserts against, from the described rig's group counts."""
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


class ReducedKeys(unittest.TestCase):
    """`ReduceOptions` and `Curve` off the wire (`ADD-3`).

    The *algorithm* is not here and is not mirrored: these are the two ends of asking for it --
    the tolerances a `Command::Bake` carries and the key set `Event::BakeKeys` answers with.
    """

    def test_the_default_tolerance_is_the_rust_default(self):
        """`ReduceOptions::default()`: 1 mm, 1 mrad, 1/1000 of a weight (`mocap-core`'s
        `clip.rs`). Spelled out here because it is the figure an animator actually gets -- the
        Bake panel offers no tolerance of its own."""
        self.assertEqual(
            clip.reduce_options(),
            {"position": 1e-3, "rotation": 1e-3, "weight": 1e-3},
        )
        self.assertEqual(
            (clip.REDUCE_POSITION, clip.REDUCE_ROTATION, clip.REDUCE_WEIGHT),
            (1e-3, 1e-3, 1e-3),
        )
        # Floats on the wire, whatever they are given: `ReduceOptions`' fields are `f32`, and
        # an int would decode as one on the Rust side and refuse the message.
        for value in clip.reduce_options(1, 2, 3).values():
            self.assertIsInstance(value, float)

    def test_every_curve_variant_decodes_into_the_tuple_the_partition_uses(self):
        """Externally tagged, as every other protocol enum is: `Curve::Root` is the bare name.

        `Curve::Face` becomes `WEIGHT`, which is the one rename in this module, so the decode
        has to perform it or a face weight would land in a layer named after it by accident.
        """
        self.assertEqual(clip.curve_from_wire("Root"), (clip.ROOT,))
        self.assertEqual(clip.curve_from_wire({"Bone": 3}), (clip.BONE, 3))
        self.assertEqual(clip.curve_from_wire({"Face": 17}), (clip.WEIGHT, 17))
        self.assertEqual(
            clip.curve_from_wire({"Channel": "squash"}), (clip.CHANNEL, "squash")
        )
        # And each decoded curve is one the partition can place, which is the point of sharing
        # the vocabulary rather than keeping a second one for the wire.
        groups = described_rig().groups
        for value in ("Root", {"Bone": 3}, {"Face": 17}, {"Channel": "squash"}):
            self.assertIn(clip.layer_of(clip.curve_from_wire(value), groups), clip.LAYERS)

    def test_a_curve_this_addon_cannot_place_is_refused_rather_than_read_as_dense(self):
        """A kind added to `Curve` in a later minor version would arrive here. Refusing is the
        honest answer: read as "no entry", it would be keyed on every frame while the bake
        reported itself reduced."""
        for value in ({"Contact": 0}, "Contacts", 7, {"Bone": 1, "Face": 2}):
            with self.assertRaises((ValueError, TypeError)):
                clip.curve_from_wire(value)

    def test_a_key_set_decodes_to_the_frames_each_curve_is_keyed_on(self):
        """`Vec<(Curve, Vec<u64>)>` is a list of two-element arrays, not a map: `Curve` is not a
        string, and CBOR map keys here would have to be."""
        keys = clip.bake_keys(
            {
                "job": 7,
                "keys": [
                    ["Root", [4, 19]],
                    [{"Bone": 1}, [4, 9, 19]],
                    [{"Face": 17}, []],
                ],
            }
        )
        self.assertEqual(keys[(clip.ROOT,)], frozenset({4, 19}))
        self.assertEqual(keys[(clip.BONE, 1)], frozenset({4, 9, 19}))
        # An entry with no frames is not the same as no entry: this curve is keyed nowhere,
        # which is what a daemon says for a curve the delivered range did not contain.
        self.assertEqual(keys[(clip.WEIGHT, 17)], frozenset())
        self.assertNotIn((clip.BONE, 2), keys)
        # The frames are the take's own `frame_index`, so they are whatever the daemon sent and
        # not a range starting at zero: nothing here renumbers them.
        self.assertEqual(min(keys[(clip.ROOT,)]), 4)

    def test_an_absent_key_set_is_not_an_empty_one(self):
        self.assertEqual(clip.bake_keys({"job": 7}), {})
        self.assertEqual(clip.bake_keys({"job": 7, "keys": []}), {})


if __name__ == "__main__":
    unittest.main()
