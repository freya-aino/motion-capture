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


if __name__ == "__main__":
    unittest.main()
