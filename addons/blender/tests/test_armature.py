"""Reading an armature onto `SessionOptions::target` (`ADD-12`), outside Blender.

Stdlib and `mocap_blender` only. `armature.read` takes the bones as anything carrying `name`,
`parent`, `matrix_local` and `length`, which `armature.data.bones` is, so the ordering, the
indices, the units and the frame conversion are checkable here; the Blender half -- a real
armature, rolled, through a real `bpy` and a real `mocap serve` -- is
`test_headless_blender.py`'s `RealArmatureSession`, and it is the one that holds this module's
arithmetic against the daemon that has to decode it.

The quantity under test is the **roll**. `CORE-13`'s `ArmatureBone` carries `rest_rotation` and
a `length` rather than a tail because `tail - head` cannot express roll, and
`crates/mocap-core/tests/protocol.rs::an_armature_bone_carries_a_frame_a_tail_cannot_express` is
the Rust assertion of that: it rolls a bone about its own Y and holds head, tail and length all
unchanged. `TheRollATailCannotCarry` below is the same statement from the client's side -- the
payload must change where the geometry does not -- and it is why `frame_from_blender` is a
left-multiplication and not the conjugation `rotation_from_blender` applies to a pose delta.
"""

from __future__ import annotations

import math
import unittest

from mocap_blender import armature as armature_mod
from mocap_blender import convert, protocol, rigmap


class Bone:
    """What `armature.read` needs of an `armature.data.bones` entry.

    `matrix_local` is a list of rows, which is the contract `convert.basis_quaternion` and
    `convert.camera_position_and_look_at` both take: `mathutils.Matrix` is indexable the same
    way, so a stand-in and a real bone go down one code path.
    """

    def __init__(self, name, parent=None, head=(0.0, 0.0, 0.0), basis=None, length=1.0):
        self.name = name
        self.parent = parent
        self.length = length
        rows = basis or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self.matrix_local = [
            [rows[0][0], rows[1][0], rows[2][0], head[0]],
            [rows[0][1], rows[1][1], rows[2][1], head[1]],
            [rows[0][2], rows[1][2], rows[2][2], head[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]


def axes(q):
    """The three columns of the rotation `q` stands for, as `(x_axis, y_axis, z_axis)`."""
    return tuple(
        convert.quat_rotate(q, axis)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )


def rolled(axis_angle: float):
    """A Blender bone basis: +Y up the bone, rolled `axis_angle` radians about that +Y.

    Columns as `(x, y, z)` axis triples, which is what `Bone` takes. The roll leaves the Y
    column alone, which is the whole point: it is the component a tail cannot carry.
    """
    c, s = math.cos(axis_angle), math.sin(axis_angle)
    return ((c, 0.0, -s), (0.0, 1.0, 0.0), (s, 0.0, c))


#: Three bones in a chain, handed over **child first** so the ordering is actually exercised.
#: Z-up Blender metres: the chain runs up +Z, which is the daemon's +Y.
CHAIN = (
    Bone("hand", "forearm", head=(0.0, 0.0, 1.0), length=0.1),
    Bone("forearm", "upper_arm", head=(0.0, 0.0, 0.7), length=0.3),
    Bone("upper_arm", None, head=(0.0, 0.0, 0.4), length=0.3),
)


def chain(bones=CHAIN):
    """`CHAIN` with its `parent` strings resolved to the stand-ins, as `bpy` hands them over."""
    by_name = {b.name: b for b in bones}
    out = []
    for bone in bones:
        copy = Bone(bone.name, None, length=bone.length)
        copy.matrix_local = [list(row) for row in bone.matrix_local]
        out.append(copy)
    for copy, bone in zip(out, bones):
        copy.parent = None if bone.parent is None else next(
            o for o in out if o.name == bone.parent
        )
        assert bone.parent is None or bone.parent in by_name
    return out


class TheOrder(unittest.TestCase):
    """`TargetArmature.bones` is root first, every parent before its children."""

    def test_a_child_handed_over_first_still_arrives_after_its_parent(self):
        read = armature_mod.read(chain(), name="c")
        self.assertEqual([b["name"] for b in read.bones], ["upper_arm", "forearm", "hand"])
        # `parent` is an index into this same list and points backwards, which is the wire's
        # requirement and the reason the order is produced rather than hoped for.
        self.assertEqual([b["parent"] for b in read.bones], [None, 0, 1])

    def test_siblings_and_roots_keep_the_armatures_own_order(self):
        """Stable, so the payload is a function of the armature and not of a dict's order."""
        root = Bone("root")
        kids = [Bone(f"kid{i}", root) for i in range(4)]
        read = armature_mod.read([root, *reversed(kids)], name="c")
        self.assertEqual(
            [b["name"] for b in read.bones], ["root", "kid3", "kid2", "kid1", "kid0"]
        )

    def test_two_roots_are_reported_and_not_refused(self):
        """`Rig::from_armature` says "a second root"; a client that refused it would be a
        second copy of that rule. So the panel is told, and the daemon is the authority."""
        read = armature_mod.read([Bone("a"), Bone("b")], name="c")
        self.assertEqual(read.roots, ("a", "b"))
        self.assertIn("2 roots", read.summary())

    def test_a_repeated_name_is_refused_before_anything_is_sent(self):
        with self.assertRaises(armature_mod.ArmatureError) as caught:
            armature_mod.read([Bone("a"), Bone("a")], name="c")
        self.assertIn("more than once", str(caught.exception))

    def test_a_parent_outside_the_set_is_refused_naming_it(self):
        orphan = Bone("hand", Bone("forearm"))
        with self.assertRaises(armature_mod.ArmatureError) as caught:
            armature_mod.read([orphan], name="c")
        self.assertIn("'forearm'", str(caught.exception))

    def test_a_cycle_names_the_bones_no_order_can_place(self):
        a, b = Bone("a"), Bone("b")
        a.parent, b.parent = b, a
        with self.assertRaises(armature_mod.ArmatureError) as caught:
            armature_mod.read([a, b], name="c")
        self.assertIn("parent cycle", str(caught.exception))


class TheFrame(unittest.TestCase):
    """The axis map on a rest frame: left-multiplied, because nothing is relabelled."""

    def test_a_frames_axes_are_the_blender_axes_re_expressed(self):
        """Column by column, which is the definition and not a restatement of the code.

        `convert.position_from_blender` is the axis map on a *vector*; a frame's columns are
        vectors, so each column of the converted frame has to be that map applied to the same
        column of the Blender one. That is the property a conjugation does not have.
        """
        basis = rolled(0.7)
        q = convert.frame_from_blender(convert.basis_quaternion(Bone("b", basis=basis).matrix_local))
        for column, blender_axis in zip(axes(q), basis):
            want = convert.position_from_blender(blender_axis)
            for got, expected in zip(column, want):
                self.assertAlmostEqual(got, expected, places=6)

    def test_the_bone_direction_is_the_frames_own_y(self):
        """`ArmatureBone.rest_rotation` is "local Y along the bone", so this is the contract
        `mocap_rig::rig::ArmatureBone` states and `Rig::from_armature` reads."""
        # A Blender bone pointing up +Z, which the daemon sees as +Y.
        up = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
        q = convert.frame_from_blender_matrix(Bone("b", basis=up).matrix_local)
        for got, expected in zip(axes(q)[1], (0.0, 1.0, 0.0)):
            self.assertAlmostEqual(got, expected, places=6)

    def test_conjugating_a_frame_puts_the_bone_somewhere_else(self):
        """Why the distinction is a function of its own, measured rather than asserted.

        `rotation_from_blender` is right for a pose *delta* and wrong for a frame: it relabels
        the local axes as well, so the frame's +Y becomes the image of the bone's local *Z*.
        On the bone below those two are a right angle apart; on a real rig it is how a tail
        0.55 m from where Blender has it reaches `DescribeRig` -- `RealArmatureSession` is where
        that is measured against the real daemon.
        """
        q = convert.basis_quaternion(Bone("b", basis=rolled(0.0)).matrix_local)
        frame = axes(convert.frame_from_blender(q))[1]
        delta = axes(convert.rotation_from_blender(q))[1]
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(frame, delta)), 0.0, places=6,
        )

    def test_a_basis_quaternion_round_trips_a_rotation_of_every_sign(self):
        """Shepperd's branch, exercised where the trace-only form divides by zero: a 180-degree
        rotation about each axis, which is a bone pointing straight back down its parent."""
        for axis in range(3):
            for angle in (0.0, 0.5, math.pi - 1e-6, math.pi):
                half = angle / 2.0
                q = [0.0, 0.0, 0.0, math.cos(half)]
                q[axis] = math.sin(half)
                q = tuple(q)
                columns = axes(q)
                matrix = [
                    [columns[c][r] for c in range(3)] + [0.0] for r in range(3)
                ] + [[0.0, 0.0, 0.0, 1.0]]
                got = convert.basis_quaternion(matrix)
                # A quaternion and its negation are the same rotation, so the axes are what is
                # compared and not the components.
                for a, b in zip(axes(got), axes(q)):
                    for x, y in zip(a, b):
                        self.assertAlmostEqual(x, y, places=5, msg=f"{axis} {angle}")

    def test_a_scaled_basis_still_yields_a_rotation(self):
        bone = Bone("b", basis=((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.0)))
        q = convert.basis_quaternion(bone.matrix_local)
        self.assertAlmostEqual(math.sqrt(sum(c * c for c in q)), 1.0, places=6)

    def test_a_flattened_basis_has_no_rotation_rather_than_an_exception(self):
        bone = Bone("b", basis=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        self.assertEqual(convert.basis_quaternion(bone.matrix_local), (0.0, 0.0, 0.0, 1.0))


class TheRollATailCannotCarry(unittest.TestCase):
    """The client's half of `an_armature_bone_carries_a_frame_a_tail_cannot_express`.

    Roll a bone about its own Y and the head, the tail and the length are unchanged; what
    changes is the frame. So a client that sent head and tail would send two identical
    payloads for two different characters, and the one that sends a frame does not.
    """

    def _read(self, angle):
        return armature_mod.read(
            [Bone("bone", head=(0.0, 0.0, 1.0), basis=rolled(angle), length=0.4)], name="c"
        ).bones[0]

    def test_the_head_the_tail_and_the_length_do_not_move(self):
        plain, roll = self._read(0.0), self._read(0.9)
        self.assertEqual(plain["rest_head"], roll["rest_head"])
        self.assertEqual(plain["length"], roll["length"])
        # The tail is `head + length * frame_y`, which is how the daemon rebuilds it
        # (`RestBone` in the description it answers), so this is the tail both payloads mean.
        def tail(bone):
            y = axes(tuple(bone["rest_rotation"]))[1]
            return tuple(h + bone["length"] * c for h, c in zip(bone["rest_head"], y))

        for a, b in zip(tail(plain), tail(roll)):
            self.assertAlmostEqual(a, b, places=6)

    def test_the_frame_does(self):
        plain, roll = self._read(0.0), self._read(0.9)
        apart = max(
            abs(a - b) for a, b in zip(plain["rest_rotation"], roll["rest_rotation"])
        )
        self.assertGreater(apart, 0.1, (plain["rest_rotation"], roll["rest_rotation"]))


class TheUnits(unittest.TestCase):
    def test_the_scene_scale_enters_the_head_and_the_length_and_not_the_frame(self):
        """`scale_length` is metres per scene unit. The axis map is a rotation and a rotation
        preserves lengths, so the scale is the whole unit conversion -- the rule `convert` and
        `proportions` already hold, applied to one more field."""
        bone = Bone("bone", head=(0.0, 0.0, 2.0), basis=rolled(0.3), length=0.5)
        metres = armature_mod.read([bone], unit_scale=0.01, name="c").bones[0]
        plain = armature_mod.read([bone], unit_scale=1.0, name="c").bones[0]
        self.assertAlmostEqual(metres["length"], 0.005, places=9)
        self.assertAlmostEqual(metres["rest_head"][1], 0.02, places=9)
        self.assertEqual(metres["rest_rotation"], plain["rest_rotation"])

    def test_the_head_is_the_matrixs_own_translation(self):
        """Head and frame come off one matrix, so they cannot disagree about where the bone is.

        `test_headless_blender.py` is where that is held against `bone.head_local`, which is
        the second place Blender states it.
        """
        bone = Bone("bone", head=(1.0, 2.0, 3.0))
        head = armature_mod.read([bone], name="c").bones[0]["rest_head"]
        self.assertEqual(tuple(head), convert.position_from_blender((1.0, 2.0, 3.0)))


class TheLikeHint(unittest.TestCase):
    """`like` is `rigmap`'s name match, inverted: a hint, against the canonical names."""

    def test_the_hint_names_a_canonical_bone_for_each_matched_bone(self):
        names = ["mixamorig:Hips", "mixamorig:LeftForeArm", "prop_sword"]
        hints = armature_mod.like_hints(names)
        self.assertEqual(hints["mixamorig:Hips"], "pelvis")
        self.assertEqual(hints["mixamorig:LeftForeArm"], "forearm_l")
        # A bone that is no canonical joint gets no hint, which means "inherit the nearest
        # templated ancestor's parameters" rather than "no parameters".
        self.assertNotIn("prop_sword", hints)
        # Every hint is a name `Rig::canonical()` has, which is what the field requires: one it
        # does not have is `RigError::UnknownBone` and a refused session.
        for canonical in hints.values():
            self.assertIn(canonical, rigmap.CANONICAL_NAMES)

    def test_a_helper_bone_is_hinted_at_nothing(self):
        """The reading the conformance report already shows: a helper is never driven."""
        hints = armature_mod.like_hints(["DEF-forearm.L", "MCH-hand.L", "forearm.L"])
        self.assertEqual(hints, {"forearm.L": "forearm_l"})

    def test_a_users_override_wins_here_because_it_wins_in_rigmap(self):
        hints = armature_mod.like_hints(
            ["bone_a", "bone_b"], {"forearm_l": "bone_b"}
        )
        self.assertEqual(hints, {"bone_b": "forearm_l"})

    def test_one_bone_named_by_two_joints_takes_the_earlier_joints_parameters(self):
        """The one case the inverse is not a bijection, and it is the user's to make.

        A name match gives a bone one joint, but an override is a free mapping. `like` is one
        canonical bone per armature bone, so the earlier joint in the rig's order wins --
        deterministically, rather than by dict order -- and a map that names one bone twice
        stays the conformance report's to report on.
        """
        hints = armature_mod.like_hints(["b"], {"spine": "b", "pelvis": "b"})
        self.assertEqual(hints, {"b": "pelvis"})
        self.assertLess(
            rigmap.CANONICAL_NAMES.index("pelvis"), rigmap.CANONICAL_NAMES.index("spine")
        )

    def test_an_unhinted_bone_sends_an_explicit_null(self):
        read = armature_mod.read([Bone("prop")], name="c")
        self.assertIsNone(read.bones[0]["like"])
        self.assertIn("like", read.bones[0])


class ThePayload(unittest.TestCase):
    """The field set, which `deny_unknown_fields` makes a refusal rather than a warning."""

    #: `TargetArmature`'s four fields and `ArmatureBone`'s six, as `protocol.rs` spells them.
    ARMATURE_FIELDS = {"schema", "name", "source", "bones"}
    BONE_FIELDS = {"name", "parent", "rest_head", "rest_rotation", "length", "like"}

    def test_the_two_forms_of_a_target_keep_their_keys_disjoint(self):
        """The dispatch `TargetSpec`'s hand-written `Deserialize` makes is exact only while the
        key sets do not overlap, which `mocap-core`'s
        `a_described_character_and_an_inline_armature_are_one_field_and_do_not_overlap` holds
        to `{"schema", "name"}`. This is the same assertion on this client's two builders, so
        a key added here cannot make the daemon read one form as the other.
        """
        described = set(protocol.target_character("c"))
        inline = set(protocol.target_armature("c", "s"))
        self.assertEqual(described & inline, {"schema", "name"})
        self.assertEqual(inline, self.ARMATURE_FIELDS)

    def test_a_bone_carries_exactly_the_six_fields(self):
        read = armature_mod.read(chain(), name="c")
        for bone in read.bones:
            self.assertEqual(set(bone), self.BONE_FIELDS)

    def test_the_payload_is_the_schema_the_builder_knows(self):
        payload = armature_mod.read(chain(), name="rig", source="s").payload()
        self.assertEqual(payload["schema"], protocol.ARMATURE_SCHEMA)
        self.assertEqual((payload["name"], payload["source"]), ("rig", "s"))
        self.assertEqual(len(payload["bones"]), 3)

    def test_the_schema_is_not_the_descriptions(self):
        """Two field sets, two version numbers, equal today and not tied."""
        self.assertEqual(protocol.ARMATURE_SCHEMA, 1)
        self.assertEqual(protocol.TARGET_SCHEMA, 1)

    def test_a_session_carries_it_as_the_targets_second_form(self):
        payload = armature_mod.read(chain(), name="rig").payload()
        options = protocol.session_options(
            protocol.Mode.LIVE, protocol.source_push(), target=payload
        )
        self.assertIs(options["target"], payload)
        # The armature form is told apart by `bones`/`source`, so a session built this way is
        # unambiguously an armature on the wire.
        self.assertIn("bones", options["target"])

    def test_the_payload_encodes_and_decodes_through_this_packages_own_codec(self):
        from mocap_blender import cbor, wire

        message = protocol.request(
            1,
            protocol.Commands.create_session(
                protocol.session_options(
                    protocol.Mode.LIVE,
                    protocol.source_push(),
                    target=armature_mod.read(chain(), name="rig").payload(),
                )
            ),
        )
        encoded = wire.encode_message(message)
        back = cbor.loads(encoded[4:])
        self.assertEqual(back, message)
        # What the form costs, recorded on a fixture this module owns, so the number moves only
        # with the encoding: the real figure for a real character is `RealArmatureSession`'s.
        self.assertLess(len(encoded), 1000)


class TheSummary(unittest.TestCase):
    def test_it_says_what_will_be_sent(self):
        bones = [
            Bone("pelvis"),
            Bone("upper_arm.L", "pelvis"),
            Bone("sword", "upper_arm.L"),
        ]
        by_name = {b.name: b for b in bones}
        for bone in bones:
            bone.parent = by_name.get(bone.parent) if isinstance(bone.parent, str) else None
        read = armature_mod.read(
            bones, name="rig", like=armature_mod.like_hints([b.name for b in bones])
        )
        # Two of the three name a canonical bone; the prop names none and inherits.
        self.assertEqual(read.hinted, ("pelvis", "upper_arm.L"))
        self.assertEqual(read.summary(), "rig: 3 bone(s), 2 hinted")

    def test_a_chain_with_no_side_word_is_hinted_at_nothing(self):
        """`rigmap` has no unsided `forearm`, so these three inherit rather than guess a side.

        Worth pinning: the hint is a name match and nothing here invents one, which is what
        keeps `like` a hint instead of a mapping (`IO-6`).
        """
        bones = chain()
        read = armature_mod.read(
            bones, name="rig", like=armature_mod.like_hints([b.name for b in bones])
        )
        self.assertEqual(read.hinted, ())

    def test_a_rootless_set_says_so_rather_than_claiming_one(self):
        a, b = Bone("a"), Bone("b")
        a.parent, b.parent = b, a
        with self.assertRaises(armature_mod.ArmatureError):
            armature_mod.read([a, b], name="c")
        # `Armature` itself is built from a payload, so a rootless one is reportable: the
        # panel's line is what a user reads before the daemon's refusal.
        rootless = armature_mod.Armature(
            "c", "s", [protocol.armature_bone("a", (0, 0, 0), (0, 0, 0, 1), 1.0, parent=0)]
        )
        self.assertEqual(rootless.roots, ())
        self.assertIn("no root", rootless.summary())


if __name__ == "__main__":
    unittest.main()
