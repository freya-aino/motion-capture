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

from mocap_blender import rigmap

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
