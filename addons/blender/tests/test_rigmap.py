"""Bone-name matching for non-baseline rigs, against real rigs' bone lists.

The two rigs here are the ones a user actually arrives with: the Rigify human meta-rig, whose
bone names are read out of the shipped `crates/mocap-rig/data/rigify_human_metarig.json`
baseline, and a Mixamo export, whose naming is written out in full below because there is no
Mixamo fixture in the repo to read. Both are checked for what matched *and* for what the
matcher refused to guess.
"""

from __future__ import annotations

import json
import tomllib
import unittest
from pathlib import Path

from mocap_blender import protocol, rigmap

#: The Canonical Rig's own description, which owns the joint names and their order.
CANONICAL_RIG = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data" / "canonical_rig.toml"
)

#: The shipped Rigify baseline: the meta-rig's own bone names, the rig a user starts from.
METARIG = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "mocap-rig"
    / "data"
    / "rigify_human_metarig.json"
)


def metarig_bones() -> list[str]:
    with open(METARIG, encoding="utf-8") as f:
        return [bone["name"] for bone in json.load(f)["meta"]]


def mixamo_bones() -> list[str]:
    """A Mixamo export's bone names, spelled as Mixamo spells them."""
    names = [
        "mixamorig:Hips",
        "mixamorig:Spine",
        "mixamorig:Spine1",
        "mixamorig:Spine2",
        "mixamorig:Neck",
        "mixamorig:Head",
        "mixamorig:HeadTop_End",
    ]
    for side in ("Left", "Right"):
        names += [
            f"mixamorig:{side}Shoulder",
            f"mixamorig:{side}Arm",
            f"mixamorig:{side}ForeArm",
            f"mixamorig:{side}Hand",
        ]
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            names += [f"mixamorig:{side}Hand{finger}{i}" for i in (1, 2, 3)]
        names += [
            f"mixamorig:{side}UpLeg",
            f"mixamorig:{side}Leg",
            f"mixamorig:{side}Foot",
            f"mixamorig:{side}ToeBase",
            f"mixamorig:{side}Toe_End",
        ]
    return names


class TheCanonicalNameList(unittest.TestCase):
    """`rigmap.CANONICAL_NAMES` against `canonical_rig.toml`'s `[[bone]]` list, in file order.

    This list is the one piece of the Canonical Rig the addon still holds, and `ADD-8` left it
    deliberately: bone matching is Character setup, which runs on a scene with no daemon
    connection, so there is no handshake to ask (`rigmap`'s module docstring). What it can be
    held to is this -- the names, bone by bone, so the copy cannot drift silently. The *groups*
    are not here and are not anywhere in the addon: they come from `Reply::Rig`.
    """

    def test_the_names_and_their_order_match_the_rust_data(self):
        with open(CANONICAL_RIG, "rb") as f:
            bones = tomllib.load(f)["bone"]
        self.assertEqual(
            tuple(bone["name"] for bone in bones), rigmap.CANONICAL_NAMES
        )

    def test_the_index_is_the_topology_order_poses_are_indexed_by(self):
        self.assertEqual(rigmap.CANONICAL_INDEX["pelvis"], 0)
        self.assertEqual(
            [rigmap.CANONICAL_NAMES[i] for i in sorted(rigmap.CANONICAL_INDEX.values())],
            list(rigmap.CANONICAL_NAMES),
        )

    def test_nothing_here_carries_a_joint_group(self):
        self.assertFalse(hasattr(rigmap, "CANONICAL_JOINTS"), "the group mirror came back")


class Fingerprints(unittest.TestCase):
    def test_a_canonical_name_matches_itself(self):
        for joint in rigmap.CANONICAL_NAMES:
            self.assertEqual(rigmap.match_name(joint), joint)

    def test_every_canonical_name_has_its_own_stem(self):
        """Two joints sharing a stem would make one of them unreachable."""
        stems = {rigmap.stem(j) for j in rigmap.CANONICAL_NAMES}
        self.assertEqual(len(stems), len(rigmap.CANONICAL_NAMES))

    def test_spelling_variants_reach_the_same_joint(self):
        for name in ("upper_arm.L", "upperarm_l", "UpperArm_Left", "mixamorig:LeftArm"):
            self.assertEqual(rigmap.match_name(name), "upper_arm_l", name)
        for name in ("forearm.R", "lowerarm_r", "mixamorig:RightForeArm"):
            self.assertEqual(rigmap.match_name(name), "forearm_r", name)
        for name in ("f_index.01.L", "index_1_l", "mixamorig:LeftHandIndex1"):
            self.assertEqual(rigmap.match_name(name), "index_1_l", name)

    def test_a_numbered_spine_segment_is_not_guessed_at(self):
        """Rigify and Mixamo number the spine differently, so neither is rewritten."""
        for name in ("spine.001", "spine.003", "mixamorig:Spine1", "mixamorig:Spine2"):
            self.assertIsNone(rigmap.match_name(name), name)

    def test_helpers_are_recognised_by_name(self):
        for name in (
            "DEF-upper_arm.L",
            "MCH-spine",
            "ORG-hand.L",
            "WGT-rig_hand",
            "upper_arm_twist.L",
            "thigh_roll.R",
            "hand_ik.L",
            "mixamorig:LeftToe_End",
        ):
            self.assertTrue(rigmap.is_helper(name), name)
        for name in ("hand.L", "spine", "mixamorig:LeftHand", "pelvis"):
            self.assertFalse(rigmap.is_helper(name), name)


class RigifyMetarig(unittest.TestCase):
    """What the shipped baseline's own names reach, and what they do not."""

    def setUp(self):
        self.mapping = rigmap.map_bones(metarig_bones())

    def test_fifty_of_the_fifty_five_joints_match_by_name(self):
        self.assertEqual(len(self.mapping), 50)
        self.assertEqual(len(rigmap.CANONICAL_NAMES), 55)

    def test_the_five_it_cannot_name_are_the_numbered_spine_chain(self):
        # `spine.001`..`spine.006` are chain positions, and `pelvis.L`/`pelvis.R` are hip-fan
        # bones rather than the root, so none of these five is reachable by name.
        self.assertEqual(
            self.mapping.missing, ["pelvis", "chest", "upper_chest", "neck", "head"]
        )

    def test_nothing_is_ambiguous_and_the_limbs_are_right(self):
        self.assertEqual(self.mapping.ambiguous, {})
        matched = self.mapping.matched
        self.assertEqual(matched["upper_arm_l"], "upper_arm.L")
        self.assertEqual(matched["hand_r"], "hand.R")
        self.assertEqual(matched["index_2_l"], "f_index.02.L")
        self.assertEqual(matched["thigh_r"], "thigh.R")
        self.assertEqual(matched["toe_l"], "toe.L")
        self.assertEqual(matched["jaw"], "jaw")
        self.assertEqual(matched["eye_l"], "eye.L")


class MixamoRig(unittest.TestCase):
    def setUp(self):
        self.mapping = rigmap.map_bones(mixamo_bones())

    def test_fifty_of_the_fifty_five_joints_match_by_name(self):
        self.assertEqual(len(self.mapping), 50)

    def test_what_mixamo_does_not_have_is_reported_rather_than_invented(self):
        # Mixamo rigs carry no jaw and no eye bones, and its spine is numbered.
        self.assertEqual(
            self.mapping.missing, ["chest", "upper_chest", "jaw", "eye_l", "eye_r"]
        )
        self.assertEqual(self.mapping.ambiguous, {})

    def test_the_limbs_reach_the_right_joints(self):
        matched = self.mapping.matched
        self.assertEqual(matched["pelvis"], "mixamorig:Hips")
        self.assertEqual(matched["clavicle_l"], "mixamorig:LeftShoulder")
        self.assertEqual(matched["upper_arm_l"], "mixamorig:LeftArm")
        self.assertEqual(matched["forearm_r"], "mixamorig:RightForeArm")
        self.assertEqual(matched["thumb_2_r"], "mixamorig:RightHandThumb2")
        self.assertEqual(matched["thigh_l"], "mixamorig:LeftUpLeg")
        self.assertEqual(matched["shin_l"], "mixamorig:LeftLeg")
        self.assertEqual(matched["toe_l"], "mixamorig:LeftToeBase")

    def test_leaf_markers_are_helpers_and_the_spine_is_merely_unused(self):
        self.assertEqual(
            sorted(self.mapping.helpers),
            [
                "mixamorig:HeadTop_End",
                "mixamorig:LeftToe_End",
                "mixamorig:RightToe_End",
            ],
        )
        self.assertEqual(
            sorted(self.mapping.unmatched), ["mixamorig:Spine1", "mixamorig:Spine2"]
        )


class UnrealNaming(unittest.TestCase):
    def test_the_ue_skeleton_spelling(self):
        matched = rigmap.map_bones(
            [
                "pelvis",
                "spine_01",
                "clavicle_l",
                "upperarm_l",
                "lowerarm_l",
                "hand_l",
                "thigh_l",
                "calf_l",
                "foot_l",
                "ball_l",
                "upperarm_twist_01_l",
            ]
        )
        self.assertEqual(matched.matched["upper_arm_l"], "upperarm_l")
        self.assertEqual(matched.matched["forearm_l"], "lowerarm_l")
        self.assertEqual(matched.matched["shin_l"], "calf_l")
        self.assertEqual(matched.matched["toe_l"], "ball_l")
        self.assertEqual(matched.helpers, ["upperarm_twist_01_l"])


class Overrides(unittest.TestCase):
    """What the bone-mapping UI edits: the rows a user fixes by hand."""

    def test_an_override_fills_a_gap_and_is_reported_as_manual(self):
        bones = metarig_bones()
        mapping = rigmap.map_bones(bones, {"head": "spine.006", "neck": "spine.004"})
        self.assertEqual(mapping.matched["head"], "spine.006")
        self.assertEqual(mapping.matched["neck"], "spine.004")
        self.assertEqual(mapping.missing, ["pelvis", "chest", "upper_chest"])
        rows = {joint: state for joint, _bone, state in mapping.rows()}
        self.assertEqual(rows["head"], "manual")
        self.assertEqual(rows["upper_arm_l"], "auto")
        self.assertEqual(rows["pelvis"], "missing")

    def test_an_override_beats_an_ambiguity(self):
        bones = ["hand.L", "wrist.L", "spine"]
        ambiguous = rigmap.map_bones(bones)
        self.assertEqual(sorted(ambiguous.ambiguous), ["hand_l"])
        self.assertIsNone(ambiguous.matched.get("hand_l"))
        resolved = rigmap.map_bones(bones, {"hand_l": "hand.L"})
        self.assertEqual(resolved.matched["hand_l"], "hand.L")
        self.assertEqual(resolved.ambiguous, {})

    def test_an_override_naming_an_absent_bone_is_ignored(self):
        """A stale map must degrade to the automatic match, not drive nothing."""
        mapping = rigmap.map_bones(["hand.L"], {"hand_l": "no_such_bone"})
        self.assertEqual(mapping.matched["hand_l"], "hand.L")
        self.assertEqual(mapping.overridden, {})

    def test_an_override_naming_a_joint_that_does_not_exist_is_ignored(self):
        mapping = rigmap.map_bones(["hand.L"], {"not_a_joint": "hand.L"})
        self.assertEqual(mapping.overridden, {})


class AgainstADescribedRig(unittest.TestCase):
    """`ADD-9`: the joint list a map is built against, when the daemon has described one.

    The rig here is `RIG-5`'s toe-less profile -- the Canonical Rig without `toe_l`/`toe_r`, so
    53 joints -- built through `protocol.rig_description` exactly as a `Reply::Rig` payload
    would be, which is the shape `runtime.rig` holds. The same thing against the *real* daemon's
    answer is `test_daemon_launch.py`'s
    `test_the_bone_map_follows_the_rig_the_session_described`; this is the part that needs no
    daemon.
    """

    def described(self, skeleton_id="toeless", drop=("toe_l", "toe_r")):
        with open(CANONICAL_RIG, "rb") as f:
            bones = tomllib.load(f)["bone"]
        return protocol.rig_description(
            {
                "skeleton_id": skeleton_id,
                "joints": [
                    {"name": b["name"], "group": b["group"]}
                    for b in bones
                    if b["name"] not in drop
                ],
            }
        )

    def test_the_joints_and_the_indices_are_the_described_rigs_own(self):
        rig = self.described()
        self.assertEqual(len(rig), 53)
        joints = rigmap.joint_list(rig)
        self.assertEqual(len(joints), 53)
        self.assertNotIn("toe_l", joints.index)
        # The shift the canonical list would get wrong: index 50 is `thigh_r` in this rig.
        self.assertEqual(joints.index["thigh_r"], 50)
        self.assertEqual(rigmap.CANONICAL_INDEX["thigh_r"], 51)

    def test_a_map_against_it_is_as_long_as_the_rig_and_indexed_by_it(self):
        rig = self.described()
        mapping = rigmap.map_bones(rigmap.CANONICAL_NAMES, rig=rig)
        self.assertEqual(len(mapping.by_index), 53)
        self.assertEqual(mapping.by_index[50], "thigh_r")
        self.assertEqual(mapping.report(), "53/53 joints mapped, 2 unused bone(s)")
        self.assertEqual([joint for joint, _b, _s in mapping.rows()], list(rig.names))

    def test_a_bone_this_rig_has_no_joint_for_is_unused_rather_than_mapped(self):
        """The toe bones are still in the armature; this rig simply has no joint for them."""
        bones = list(rigmap.CANONICAL_NAMES)
        mapping = rigmap.map_bones(bones, rig=self.described())
        self.assertIn("toe_l", mapping.unmatched)
        self.assertIn("toe_r", mapping.unmatched)
        self.assertNotIn("toe_l", mapping.matched)
        # What the fallback does with the same bones, which is the mis-map `ADD-9` names: the
        # pose at index 50 is this session's `thigh_r` and the canonical list hands it to a toe.
        fallback = rigmap.map_bones(bones)
        self.assertEqual(fallback.by_index[50], "toe_l")

    def test_the_count_is_read_from_the_names_and_never_from_the_skeleton_id(self):
        """The echoed id identifies the question, not the rig that answered it (`CORE-11`)."""
        rig = self.described(skeleton_id=protocol.CANONICAL_SKELETON)
        self.assertEqual(rig.skeleton_id, protocol.CANONICAL_SKELETON)
        mapping = rigmap.map_bones(rigmap.CANONICAL_NAMES, rig=rig)
        self.assertEqual(len(mapping.by_index), 53)
        self.assertIn("53/53 joints mapped", mapping.report())

    def test_no_description_in_hand_falls_back_to_the_canonical_names(self):
        """Character setup's own case: a scene with no daemon connection."""
        self.assertIs(rigmap.joint_list(None), rigmap.CANONICAL)
        mapping = rigmap.map_bones(rigmap.CANONICAL_NAMES)
        self.assertEqual(len(mapping.by_index), 55)
        self.assertEqual(mapping.report(), "55/55 joints mapped")

    def test_a_description_with_no_joints_is_read_as_no_description(self):
        """A rig with no joints is not a rig, and a 0/0 map would drive nothing silently."""
        empty = protocol.rig_description({"skeleton_id": "canonical55", "joints": []})
        self.assertEqual(len(empty), 0)
        self.assertIs(rigmap.joint_list(empty), rigmap.CANONICAL)

    def test_a_plain_sequence_of_joint_names_is_a_rig_too(self):
        mapping = rigmap.map_bones(["hand.L", "spine"], rig=["spine", "hand_l"])
        self.assertEqual(mapping.by_index, ["spine", "hand.L"])

    def test_a_rig_that_spells_a_joint_its_own_way_is_not_rewritten_to_a_canonical_name(self):
        """The no-rewrite guard is the matched rig's stems, not the canonical ones.

        `arm_l` is rewritten to `upper_arm_l` against the canonical list, because `arm` is a
        synonym there and nothing is spelled `arm_l`. A rig that *does* have a joint called
        `arm_l` spells it that way itself, so the synonym must not fire.
        """
        self.assertEqual(rigmap.match_name("arm_l"), "upper_arm_l")
        joints = rigmap.joint_list(["pelvis", "arm_l"])
        self.assertEqual(joints.match("arm_l"), "arm_l")
        self.assertEqual(joints.match("LeftArm"), "arm_l")
        self.assertIsNone(joints.match("upper_arm_l"))

    def test_an_override_for_a_joint_this_rig_does_not_have_is_dropped(self):
        """How a map edited against one rig degrades against another."""
        mapping = rigmap.map_bones(
            ["toe.L", "pelvis"], {"toe_l": "toe.L"}, rig=self.described()
        )
        self.assertEqual(mapping.overridden, {})
        self.assertIn("toe.L", mapping.unmatched)

    def test_a_bone_spelled_exactly_as_a_joint_is_that_joint_even_under_a_helpers_name(self):
        """`ADD-10`: a session driving an armature's own bones describes those bones as its
        joints. One the rig has under a helper's name is still a joint the daemon drives, so
        the helper rule -- which is a guess about a name -- does not get to set it aside."""
        names = ["Hips", "DEF-spine", "LeftToe_End", "MCH-roll"]
        self.assertTrue(all(rigmap.is_helper(n) for n in names[1:]))
        mapping = rigmap.map_bones(names, rig=names[:3])
        self.assertEqual(mapping.by_index, names[:3])
        # A helper-named bone the rig does *not* have as a joint is still a helper.
        self.assertEqual(mapping.helpers, ["MCH-roll"])
        self.assertEqual(mapping.report().split(",")[0], "3/3 joints mapped")

    def test_an_exact_spelling_settles_two_bones_that_reduce_to_one_stem(self):
        """Without the rule both bones claim whichever joint the shared stem finds first, and
        the map leaves that joint ambiguous and the other one empty."""
        names = ["thumb.01.L", "f_thumb.01.L", "hand.L"]
        described = rigmap.JointList(names)
        self.assertEqual(described.match("f_thumb.01.L"), described.match("thumb.01.L"))
        mapping = rigmap.map_bones(names, rig=names)
        self.assertEqual(mapping.by_index, names)
        self.assertEqual(mapping.ambiguous, {})

    def test_a_tolerant_match_never_takes_a_joint_an_exact_spelling_has(self):
        names = ["thumb.01.L", "Thumb_01_L"]
        mapping = rigmap.map_bones(names, rig=["thumb.01.L"])
        self.assertEqual(mapping.by_index, ["thumb.01.L"])
        self.assertEqual(mapping.ambiguous, {})
        self.assertEqual(mapping.unmatched, ["Thumb_01_L"])

    def test_the_exact_rule_changes_nothing_for_a_character_that_spells_canonically(self):
        """The canonical names were already their own match; the rule is a no-op there."""
        mapping = rigmap.map_bones(rigmap.CANONICAL_NAMES)
        self.assertEqual(mapping.by_index, list(rigmap.CANONICAL_NAMES))

    def test_the_module_level_match_is_still_the_canonical_one(self):
        """`stem` and `match_name` are the fallback's, so a caller with no rig is unaffected."""
        self.assertEqual(rigmap.match_name("mixamorig:LeftToeBase"), "toe_l")
        self.assertEqual(rigmap.stem("mixamorig:LeftToeBase"), "toel")


class Reporting(unittest.TestCase):
    def test_rows_cover_every_joint_in_canonical_order(self):
        rows = rigmap.map_bones(metarig_bones()).rows()
        self.assertEqual([joint for joint, _b, _s in rows], list(rigmap.CANONICAL_NAMES))

    def test_the_report_counts_what_it_says_it_counts(self):
        mapping = rigmap.map_bones(metarig_bones())
        report = mapping.report()
        self.assertIn("50/55 joints mapped", report)
        self.assertIn("5 unmapped", report)
        self.assertIn(f"{len(mapping.unmatched)} unused bone(s)", report)

    def test_a_complete_map_reports_no_gaps(self):
        mapping = rigmap.map_bones(rigmap.CANONICAL_NAMES)
        self.assertTrue(mapping.complete)
        self.assertEqual(mapping.report(), "55/55 joints mapped")

    def test_an_empty_armature_maps_nothing_rather_than_failing(self):
        mapping = rigmap.map_bones([])
        self.assertEqual(len(mapping), 0)
        self.assertEqual(len(mapping.missing), 55)


if __name__ == "__main__":
    unittest.main()
