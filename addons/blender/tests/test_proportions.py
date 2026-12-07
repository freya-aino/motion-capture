"""The proportion fit (`ADD-2`): what `Reply::Rig`'s rest geometry makes computable.

Stdlib and `mocap_blender` only -- no Blender. `proportions` takes the character's bones as
anything carrying `name` and `length`, which `armature.data.bones` is, so the arithmetic is
checkable here and the Blender half (a real armature, measured through a real `bpy`) is the
headless UI session's.

The reference these mirror is Rust's, and it is named rather than paraphrased:
`crates/mocap-daemon/tests/protocol.rs::a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else`
recovers a 1.25 leg scale from two descriptions alone. The numbers below are chosen to echo it.
"""

from __future__ import annotations

import unittest

from mocap_blender import proportions, protocol


class Bone:
    """What `proportions.measure` needs of an `armature.data.bones` entry: a name and a length."""

    def __init__(self, name: str, length: float) -> None:
        self.name = name
        self.length = length


def described(joints, skeleton_id: str = "canonical55"):
    """A `Reply::Rig` payload, decoded the way one arriving off the socket is.

    `joints` is `(name, group, head, tail, parent)` per joint, or `(name, group)` for a joint
    with no rest geometry -- the shape a daemon predating `CORE-12` answers.
    """
    out = []
    for joint in joints:
        body = {"name": joint[0], "group": joint[1]}
        if len(joint) > 2:
            body["rest"] = {"head": list(joint[2]), "tail": list(joint[3]), "parent": joint[4]}
        out.append(body)
    return protocol.rig_description({"skeleton_id": skeleton_id, "joints": out})


#: A leg chain with a **gap above it**: the pelvis's tail is 12 cm from the thigh's head while
#: the thigh is 45 cm long, which is `CORE-12`'s own measurement of why head *and* tail travel.
#: Y-up metres, as the wire carries them.
LEGS = (
    ("pelvis", "torso", (0.0, 1.00, 0.0), (0.0, 1.08, 0.0), None),
    ("thigh_l", "leg", (0.1, 0.96, 0.0), (0.1, 0.51, 0.0), 0),
    ("shin_l", "leg", (0.1, 0.51, 0.0), (0.1, 0.06, 0.0), 1),
)


class TheDecode(unittest.TestCase):
    def test_rest_geometry_arrives_per_joint_with_its_parent(self):
        rig = described(LEGS)
        self.assertTrue(rig.has_rest_geometry())
        thigh = rig.bone(1)
        self.assertEqual(thigh.head, (0.1, 0.96, 0.0))
        self.assertEqual(thigh.tail, (0.1, 0.51, 0.0))
        # `parent` indexes this same joint list, and `None` is the root rather than "unknown".
        self.assertEqual(thigh.parent, 0)
        self.assertIsNone(rig.bone(0).parent)
        self.assertEqual(rig.bone(2).parent, 1)
        self.assertEqual(rig.parent_name(2), "thigh_l")

    def test_a_gap_in_the_chain_is_not_a_length(self):
        """`CORE-12`'s measurement, restated on the client: 12 cm apart, 45 cm long.

        A length read off neighbouring *heads* -- pelvis head to thigh head -- would be 4 cm
        here, and the pelvis is 8 cm long. So the two numbers are not interchangeable anywhere,
        and `RestBone.length` is head to tail of one bone.
        """
        rig = described(LEGS)
        pelvis, thigh = rig.bone(0), rig.bone(1)
        self.assertAlmostEqual(pelvis.length(), 0.08, places=9)
        self.assertAlmostEqual(thigh.length(), 0.45, places=9)
        gap = ((thigh.head[1] - pelvis.tail[1]) ** 2) ** 0.5
        self.assertAlmostEqual(gap, 0.12, places=9)
        self.assertNotAlmostEqual(gap, thigh.length(), places=3)
        # And the knee *is* one point, so a chain length is a sum: tail meets head there.
        self.assertEqual(rig.bone(1).tail, rig.bone(2).head)

    def test_a_description_from_an_older_daemon_carries_no_geometry(self):
        rig = described((("pelvis", "torso"), ("thigh_l", "leg")))
        self.assertEqual(rig.rest, (None, None))
        self.assertFalse(rig.has_rest_geometry())
        self.assertIn("no rest geometry", rig.summary())

    def test_a_rest_missing_a_position_is_no_geometry_rather_than_the_origin(self):
        rig = protocol.rig_description(
            {
                "skeleton_id": "x",
                "joints": [{"name": "pelvis", "group": "torso", "rest": {"parent": None}}],
            }
        )
        self.assertEqual(rig.rest, (None,))
        self.assertFalse(rig.has_rest_geometry())

    def test_an_empty_description_cannot_be_fitted_to(self):
        """`has_rest_geometry` is `all()` over the joints, and `all(())` is `True` in Python."""
        self.assertFalse(described(()).has_rest_geometry())


class TheFit(unittest.TestCase):
    def test_the_character_is_measured_in_metres_through_the_unit_scale(self):
        bones = [Bone("UpperLeg.L", 0.45), Bone("LowerLeg.L", 0.45)]
        self.assertEqual(
            proportions.measure(bones), {"UpperLeg.L": 0.45, "LowerLeg.L": 0.45}
        )
        # A scene whose unit is a centimetre: the same bones are 0.0045 m each.
        centimetres = proportions.measure(bones, 0.01)
        for name in ("UpperLeg.L", "LowerLeg.L"):
            self.assertAlmostEqual(centimetres[name], 0.0045, places=12)

    def test_a_group_ratio_is_the_summed_chain_and_the_names_need_not_match(self):
        """The Rust reference's own number, recovered the same way: 1.25 legs.

        Both leg bones are renamed on the character, exactly as `TargetCharacter.names` lets a
        session rename them, and the fit never reads a canonical name: the joint-to-bone answer
        comes in keyed by the *described* rig's joint names.
        """
        rig = described(LEGS)
        bones = {"thigh_l": "UpperLeg.L", "shin_l": "LowerLeg.L", "pelvis": "Hips"}
        lengths = proportions.measure(
            [Bone("UpperLeg.L", 0.5625), Bone("LowerLeg.L", 0.5625), Bone("Hips", 0.08)]
        )
        fit = proportions.fit(rig, bones, lengths, character="longshanks")
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertAlmostEqual(fit.group[protocol.JointGroup.LEG], 1.25, places=6)
        # The torso is the same size, so its ratio is 1 rather than absent: measured and equal.
        self.assertAlmostEqual(fit.group[protocol.JointGroup.TORSO], 1.0, places=9)
        leg = next(s for s in fit.spans if s.group == protocol.JointGroup.LEG)
        self.assertEqual((leg.joints, leg.measured), (2, 2))
        self.assertAlmostEqual(leg.rig, 0.9, places=9)
        self.assertAlmostEqual(leg.character, 1.125, places=9)

    def test_a_centimetre_scene_fits_identically_to_a_metre_scene(self):
        """A ratio is scale-free: both sides of it move with the unit, so the fit does not.

        Which is the practical reason the unit scale is all that crosses the boundary here. A
        scene measured in centimetres is the same character, and a fit that changed with the
        scene's unit would be reporting the scene rather than the character.
        """
        rig = described(LEGS)
        bones = {"thigh_l": "UpperLeg.L", "shin_l": "LowerLeg.L"}
        raw = [Bone("UpperLeg.L", 56.25), Bone("LowerLeg.L", 56.25)]
        metres = proportions.fit(
            rig, bones, proportions.measure([Bone(b.name, b.length / 100.0) for b in raw])
        )
        centimetres = proportions.fit(rig, bones, proportions.measure(raw, 0.01))
        assert metres is not None and centimetres is not None
        self.assertAlmostEqual(
            metres.group[protocol.JointGroup.LEG],
            centimetres.group[protocol.JointGroup.LEG],
            places=9,
        )
        self.assertAlmostEqual(centimetres.group[protocol.JointGroup.LEG], 1.25, places=6)

    def test_a_partly_measured_group_is_declined_rather_than_averaged(self):
        """A ratio of two sums is a ratio of sizes only when both sums cover the same joints."""
        rig = described(LEGS)
        bones = {"thigh_l": "UpperLeg.L", "pelvis": "Hips"}  # no shin
        lengths = proportions.measure([Bone("UpperLeg.L", 0.5625), Bone("Hips", 0.08)])
        fit = proportions.fit(rig, bones, lengths)
        assert fit is not None
        self.assertNotIn(protocol.JointGroup.LEG, fit.group)
        leg = next(s for s in fit.spans if s.group == protocol.JointGroup.LEG)
        self.assertEqual((leg.measured, leg.joints), (1, 2))
        self.assertIsNone(leg.ratio)
        self.assertIn("leg (1/2)", fit.report())
        # Had it summed what it had, the legs would have come out 0.5625/0.9 = 0.625x: a
        # character with one measured thigh declared to have legs a third shorter than it has.
        self.assertAlmostEqual(leg.character / leg.rig, 0.625, places=6)

    def test_a_group_the_described_rig_has_no_joint_in_is_absent_rather_than_declined(self):
        rig = described(LEGS)
        fit = proportions.fit(rig, {}, {})
        assert fit is not None
        groups = [span.group for span in fit.spans]
        self.assertEqual(groups, [protocol.JointGroup.TORSO, protocol.JointGroup.LEG])

    def test_a_joint_in_a_group_this_client_cannot_place_is_not_a_proportion_group(self):
        """`JointGroup.OTHER` is a refused session on the Rust side, not a weaker fit."""
        rig = described(
            (("tail", "tail-of-some-rig", (0.0, 1.0, 0.0), (0.0, 1.0, -0.3), None),)
        )
        self.assertEqual(rig.groups, (protocol.JointGroup.OTHER,))
        fit = proportions.fit(rig, {"tail": "Tail"}, {"Tail": 0.6})
        assert fit is not None
        self.assertEqual(fit.spans, ())
        self.assertEqual(fit.group, {})
        self.assertFalse(fit.fitted)
        self.assertIn("no joint in any proportion group", fit.report())
        self.assertNotIn(protocol.JointGroup.OTHER, protocol.JointGroup.PROPORTION)

    def test_a_zero_length_rig_chain_gives_no_ratio(self):
        rig = described((("pelvis", "torso", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), None),))
        fit = proportions.fit(rig, {"pelvis": "Hips"}, {"Hips": 0.08})
        assert fit is not None
        self.assertEqual(fit.group, {})

    def test_a_description_with_no_geometry_declines_to_fit(self):
        """The one thing this must not do is fit to zeros, so it returns `None` instead."""
        rig = described((("pelvis", "torso"), ("thigh_l", "leg")))
        self.assertIsNone(proportions.fit(rig, {"pelvis": "Hips"}, {"Hips": 0.08}))
        self.assertIsNone(proportions.fit(None, {}, {}))


class TheWireAnswer(unittest.TestCase):
    def test_the_scale_stays_at_the_identity_and_the_groups_carry_the_answer(self):
        """`Proportions::factor(g)` is `scale * group[g]`, so a non-unit scale would also
        stretch every group this fit *declined*, and "declined" would stop meaning
        "unchanged"."""
        rig = described(LEGS)
        fit = proportions.fit(
            rig,
            {"thigh_l": "UpperLeg.L", "shin_l": "LowerLeg.L"},
            proportions.measure([Bone("UpperLeg.L", 0.5625), Bone("LowerLeg.L", 0.5625)]),
            character="longshanks",
        )
        assert fit is not None
        self.assertEqual(fit.proportions()["scale"], 1.0)
        self.assertEqual(set(fit.proportions()["group"]), {protocol.JointGroup.LEG})
        self.assertNotIn(protocol.JointGroup.TORSO, fit.proportions()["group"])

    def test_the_target_is_the_protocols_own_field_set_and_carries_nothing_else(self):
        """`TargetCharacter` is `#[serde(deny_unknown_fields)]`, so the keys are exact; and the
        fit sends no `names`/`mapping`, because which bone drives which joint is `ADD-6`'s
        undecided question and a fit must not answer it."""
        rig = described(LEGS)
        fit = proportions.fit(
            rig,
            {"thigh_l": "UpperLeg.L", "shin_l": "LowerLeg.L"},
            proportions.measure([Bone("UpperLeg.L", 0.5625), Bone("LowerLeg.L", 0.5625)]),
            character="longshanks",
        )
        assert fit is not None
        target = fit.target()
        self.assertEqual(
            sorted(target),
            ["drop", "insert", "mapping", "name", "names", "proportions", "schema"],
        )
        self.assertEqual(target["schema"], protocol.TARGET_SCHEMA)
        self.assertEqual(target["name"], "longshanks")
        self.assertEqual((target["drop"], target["insert"]), ([], []))
        self.assertEqual((target["names"], target["mapping"]), ({}, {}))
        self.assertAlmostEqual(
            target["proportions"]["group"][protocol.JointGroup.LEG], 1.25, places=6
        )

    def test_the_target_survives_the_wire_untouched(self):
        from mocap_blender import wire

        rig = described(LEGS)
        fit = proportions.fit(
            rig,
            {"thigh_l": "UpperLeg.L", "shin_l": "LowerLeg.L"},
            proportions.measure([Bone("UpperLeg.L", 0.5625), Bone("LowerLeg.L", 0.5625)]),
        )
        assert fit is not None
        options = protocol.session_options("live", protocol.source_push(), target=fit.target())
        command = protocol.Commands.create_session(options)
        self.assertEqual(
            wire.decode_message(wire.encode_message(protocol.request(1, command))),
            {"Request": {"id": 1, "command": command}},
        )


if __name__ == "__main__":
    unittest.main()
