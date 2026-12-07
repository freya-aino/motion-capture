"""The bake writer's *decisions*, outside Blender: which frames each curve is keyed on.

What this module can and cannot say
----------------------------------
`BakeWriter` writes real Blender data -- Actions, slots, channelbags, f-curves -- and none of
that exists in `tests/stubs/bpy.py`, which is a stand-in for importing and registering the addon
and not an emulator. So the keys a bake actually leaves on a rig are asserted in
`test_headless_blender.py`, inside `blender -b`, against a real Rigify meta-rig.

What *is* testable here is the question the writer asks before every key, and it is the whole of
`ADD-3` on the addon side: given the key set the daemon's reduction resolved to
(`Event::BakeKeys`), is this curve keyed on this frame? That is `wants`, it touches no `bpy`, and
getting it wrong is how a reduced bake loses a curve -- so it is worth asserting where it is
cheap, in every case the protocol distinguishes.
"""

from __future__ import annotations

import unittest

from mocap_blender import clip
from mocap_blender.ui import bake


def writer(**kwargs) -> bake.BakeWriter:
    """A writer with no armature: enough for every decision, no `bpy` data touched."""
    return bake.BakeWriter(None, **kwargs)


class KeySetSelection(unittest.TestCase):
    def test_without_a_key_set_every_curve_is_keyed_on_every_frame(self):
        """The dense bake, which is what a daemon that does not advertise `bake_reduce` gives
        and what a bake that asked for no reduction gets."""
        w = writer()
        self.assertFalse(w.reduced)
        for curve in ((clip.ROOT,), (clip.BONE, 3), (clip.WEIGHT, 17), (clip.CHANNEL, "squash")):
            for index in (0, 1, 500):
                self.assertTrue(w.wants(curve, index))

    def test_a_key_set_keys_each_curve_on_its_own_frames(self):
        w = writer()
        w.adopt_keys(
            clip.bake_keys({"keys": [["Root", [4, 19]], [{"Bone": 1}, [4, 9, 19]]]})
        )
        self.assertTrue(w.reduced)
        self.assertEqual(
            [i for i in range(20) if w.wants((clip.ROOT,), i)], [4, 19]
        )
        self.assertEqual(
            [i for i in range(20) if w.wants((clip.BONE, 1), i)], [4, 9, 19]
        )

    def test_a_curve_the_key_set_does_not_mention_stays_dense(self):
        """`Event::BakeKeys`' own rule: "a curve with no entry was not reduced". Reading it as
        "no keys" would drop the curve silently, which is the one failure a reduction must not
        be able to produce."""
        w = writer()
        w.adopt_keys(clip.bake_keys({"keys": [["Root", [0, 9]]]}))
        self.assertFalse(w.wants((clip.ROOT,), 5))
        for index in (0, 5, 9):
            self.assertTrue(w.wants((clip.BONE, 1), index))
            self.assertTrue(w.wants((clip.CHANNEL, "squash"), index))

    def test_an_entry_with_no_frames_keys_nothing_for_that_curve(self):
        """Which is not the same as a curve with no entry, and the difference is the only
        reason the key set is a list of pairs rather than a set of frames."""
        w = writer()
        w.adopt_keys(clip.bake_keys({"keys": [[{"Face": 17}, []]]}))
        self.assertFalse(w.wants((clip.WEIGHT, 17), 0))

    def test_the_key_set_is_in_the_takes_numbering_not_blenders(self):
        """A bake starting at frame 4 lands it on Blender frame 1 (`frame_of`), and the key set
        names 4. Asserted together, because a writer that compared the wrong one would key the
        right number of frames in the wrong places."""
        w = writer(start=4)
        w.adopt_keys(clip.bake_keys({"keys": [["Root", [4, 19]]]}))
        self.assertEqual(w.frame_of(4), 1)
        self.assertTrue(w.wants((clip.ROOT,), 4))
        self.assertFalse(w.wants((clip.ROOT,), 1), "that is the Blender frame, not the take's")

    def test_a_key_set_arriving_after_the_first_key_is_ignored(self):
        """`Event::BakeKeys` is defined to arrive before the job's first `Event::Pose`. One that
        does not would disagree with the frames already written, so the bake stays dense rather
        than becoming half-reduced. `frames` standing in for "a frame has been keyed" is what
        the writer itself counts."""
        w = writer()
        w.frames = 1
        w.adopt_keys(clip.bake_keys({"keys": [["Root", [4]]]}))
        self.assertFalse(w.reduced)
        self.assertTrue(w.wants((clip.ROOT,), 7))

    def test_a_finished_writer_adopts_nothing(self):
        w = writer()
        w.finish()
        w.adopt_keys(clip.bake_keys({"keys": [["Root", [4]]]}))
        self.assertFalse(w.reduced)


class Summary(unittest.TestCase):
    def test_an_empty_bake_says_so_either_way(self):
        self.assertEqual(writer().summary(), "nothing baked")
        w = writer()
        w.adopt_keys(clip.bake_keys({"keys": [["Root", [0]]]}))
        self.assertEqual(w.summary(), "nothing baked")


class _Key:
    def __init__(self, name):
        self.name = name
        self.value = 0.0


class _Keys:
    """A `Key` datablock's `key_blocks`, which is all `resolve_channel` looks at."""

    def __init__(self, names):
        self.name = "Key"
        self.key_blocks = {n: _Key(n) for n in names}


class _Mesh:
    def __init__(self, names):
        self.data = type("Data", (), {"shape_keys": _Keys(names)})()


class ChannelScale(unittest.TestCase):
    """`channel_scale` against `mocap_rig::deformation::bone_scales`, which defines it.

    The Rust cannot be called from here, so what is asserted is the two properties that
    identify the formulas rather than a copy of their arithmetic: axial preserves volume and
    limb does not scale across the bone at all.
    """

    def test_axial_preserves_volume_exactly(self):
        for value in (-0.3, -0.05, 0.0, 0.4, 2.0):
            sx, sy, sz = bake.channel_scale(bake.MODE_AXIAL, value)
            self.assertAlmostEqual(sx * sy * sz, 1.0, places=12, msg=value)
            self.assertAlmostEqual(sy, 1.0 + value, places=12)
            self.assertEqual(sx, sz, "the cross-section is isotropic, so no roll convention")

    def test_limb_stretches_only_along_the_bone(self):
        self.assertEqual(bake.channel_scale(bake.MODE_LIMB, 0.3), (1.0, 1.3, 1.0))

    def test_a_channel_at_rest_is_the_identity(self):
        """`s = 0` writes no deformation channel at all (`DMN-11`), and a zero that does arrive
        must leave the bone exactly where it was."""
        for mode in bake.SCALE_MODES:
            self.assertEqual(bake.channel_scale(mode, 0.0), (1.0, 1.0, 1.0))

    def test_a_value_that_would_invert_the_bone_leaves_it_at_rest(self):
        """The rig file's own `min`/`max` clamp is rig data the addon does not carry; the one
        bound it can apply itself is that a bone is not collapsed or mirrored."""
        for mode in bake.SCALE_MODES:
            self.assertEqual(bake.channel_scale(mode, -1.0), (1.0, 1.0, 1.0))
            self.assertEqual(bake.channel_scale(mode, -4.0), (1.0, 1.0, 1.0))


class ChannelTargets(unittest.TestCase):
    def test_undeclared_is_the_shape_key_where_the_character_has_one(self):
        mesh = _Mesh(["squash"])
        self.assertEqual(
            bake.resolve_channel(mesh, "squash"), (bake.KIND_KEY, "squash", "")
        )

    def test_undeclared_falls_back_to_a_custom_property(self):
        self.assertEqual(
            bake.resolve_channel(_Mesh([]), "stretch_torso"),
            (bake.KIND_PROP, "mocap_stretch_torso", ""),
        )

    def test_a_declaration_wins_over_the_default(self):
        """Bone scale is reachable *only* through the declaration: nothing guesses a bone."""
        declared = {"stretch_torso": bake.ChannelTarget(bake.KIND_SCALE, "spine", "axial")}
        self.assertEqual(
            bake.resolve_channel(_Mesh(["stretch_torso"]), "stretch_torso", declared),
            (bake.KIND_SCALE, "spine", "axial"),
        )

    def test_an_incomplete_declaration_behaves_as_if_it_were_not_there(self):
        """A scale row with no bone, and a mode this build does not know: both are half-filled
        rows, and a half-filled row must bake as it did before it was added."""
        for target in (
            bake.ChannelTarget(bake.KIND_SCALE, "", "axial"),
            bake.ChannelTarget(bake.KIND_SCALE, "spine", "sideways"),
            bake.ChannelTarget(bake.KIND_KEY, ""),
        ):
            self.assertEqual(
                bake.resolve_channel(_Mesh([]), "squash", {"squash": target}),
                (bake.KIND_PROP, "mocap_squash", ""),
                target,
            )


class _Bone:
    def __init__(self):
        self.scale = (1.0, 1.0, 1.0)


class _Armature:
    def __init__(self, names):
        self.pose = type("Pose", (), {"bones": {n: _Bone() for n in names}})()
        self._props = {}

    def __setitem__(self, key, value):
        self._props[key] = value

    def get(self, key, default=None):
        return self._props.get(key, default)


class ScaleAccumulation(unittest.TestCase):
    def targets(self):
        return {
            "stretch_torso": bake.ChannelTarget(bake.KIND_SCALE, "spine", bake.MODE_AXIAL),
            "limb_torso": bake.ChannelTarget(bake.KIND_SCALE, "spine", bake.MODE_LIMB),
        }

    def test_two_channels_on_one_bone_multiply(self):
        """`bone_scales` multiplies into one accumulator per joint; so does this."""
        scales = bake.scale_bones(
            _Armature(["spine"]), None, {"stretch_torso": 0.2, "limb_torso": 0.5}, self.targets()
        )
        axial = bake.channel_scale(bake.MODE_AXIAL, 0.2)
        limb = bake.channel_scale(bake.MODE_LIMB, 0.5)
        self.assertEqual(len(scales), 1)
        for axis, got in enumerate(scales["spine"]):
            self.assertAlmostEqual(got, axial[axis] * limb[axis], places=12)

    def test_a_declared_bone_with_no_value_this_frame_returns_to_rest(self):
        """`bone_scales` starts from 1 every frame, so a channel that stops has to let go."""
        scales = bake.scale_bones(_Armature(["spine"]), None, {}, self.targets())
        self.assertEqual(scales, {"spine": (1.0, 1.0, 1.0)})

    def test_without_a_declaration_nothing_is_scaled(self):
        self.assertEqual(bake.scale_bones(_Armature(["spine"]), None, {"squash": 1.0}), {})


if __name__ == "__main__":
    unittest.main()
