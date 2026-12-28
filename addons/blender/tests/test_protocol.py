"""Tests that the message vocabulary matches serde's externally tagged encoding.

These are the shapes `ciborium` must be able to deserialise into `mocap_core::protocol` types.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from mocap_blender import clip, protocol, wire

#: `RefusalKind`'s own list of wire names, read rather than copied (see `RefusalCauses`).
PROTOCOL_RS = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-core" / "src" / "protocol.rs"
)


class Versions(unittest.TestCase):
    def test_protocol_version_matches_the_schema_version(self):
        self.assertEqual(protocol.PROTOCOL_VERSION, (0, 2))

    def test_compatibility_is_major_only(self):
        self.assertTrue(protocol.compatible((0, 2), (0, 2)))
        self.assertTrue(protocol.compatible((0, 2), (0, 9)))
        self.assertTrue(protocol.compatible((0, 9), (0, 2)))
        self.assertFalse(protocol.compatible((0, 2), (1, 0)))
        self.assertFalse(protocol.compatible((1, 0), (0, 2)))


class ExternallyTagged(unittest.TestCase):
    def test_unit_variant_is_a_bare_string(self):
        self.assertEqual(protocol.Commands.status(), "Status")
        self.assertEqual(protocol.Commands.shutdown(), "Shutdown")
        self.assertEqual(protocol.Commands.list_sessions(), "ListSessions")
        self.assertEqual(protocol.source_push(), "Push")

    def test_struct_variant_is_a_one_entry_map(self):
        self.assertEqual(
            protocol.Commands.close_session(4),
            {"CloseSession": {"session": 4}},
        )

    def test_newtype_variant_is_a_one_entry_map(self):
        options = protocol.session_options(protocol.Mode.LIVE, protocol.source_push())
        self.assertEqual(protocol.Commands.create_session(options), {"CreateSession": options})

    def test_hello_shape(self):
        self.assertEqual(
            protocol.hello("mocap-blender"),
            {"Hello": {"protocol": [0, 2], "client": "mocap-blender"}},
        )

    def test_request_shape(self):
        self.assertEqual(
            protocol.request(3, protocol.Commands.status()),
            {"Request": {"id": 3, "command": "Status"}},
        )

    def test_mode_and_space_use_snake_case(self):
        self.assertEqual(protocol.Mode.TRANSFER, "transfer")
        self.assertEqual(protocol.Mode.LIVE, "live")

    def test_stream_kinds_keep_rust_pascal_case(self):
        self.assertEqual(
            list(protocol.StreamKind.ALL),
            ["Frames", "Poses", "Engine", "Governor", "Assist", "Body"],
        )

    def test_variant_helpers(self):
        self.assertEqual(protocol.variant_name("Status"), "Status")
        self.assertIsNone(protocol.variant_payload("Status"))
        self.assertEqual(protocol.variant_name({"Event": 1}), "Event")
        self.assertEqual(protocol.variant_payload({"Event": 1}), 1)
        with self.assertRaises(ValueError):
            protocol.variant_name({"a": 1, "b": 2})

    def test_every_command_is_a_valid_enum_value(self):
        commands = [
            protocol.Commands.status(),
            protocol.Commands.list_sessions(),
            protocol.Commands.create_session(
                protocol.session_options("transfer", protocol.source_take("a.take"))
            ),
            protocol.Commands.close_session(1),
            protocol.Commands.start_capture(1),
            protocol.Commands.stop_capture(1),
            protocol.Commands.start_recording(1, "r.take"),
            protocol.Commands.stop_recording(1),
            protocol.Commands.subscribe(1, [protocol.StreamKind.POSES]),
            protocol.Commands.unsubscribe(1),
            protocol.Commands.set_style(1, protocol.style(0.5)),
            protocol.Commands.load_take("a.take"),
            protocol.Commands.retarget("a.take", "out.glb"),
            protocol.Commands.bake("a.take", 4, 20, 4),
            protocol.Commands.describe_rig(protocol.CANONICAL_SKELETON),
            protocol.Commands.cancel_job(2),
            protocol.Commands.shutdown(),
        ]
        names = [protocol.variant_name(c) for c in commands]
        self.assertEqual(len(set(names)), len(names))
        for command in commands:
            # Every command must survive the wire untouched.
            framed = wire.encode_message(protocol.request(1, command))
            self.assertEqual(
                wire.decode_message(framed), {"Request": {"id": 1, "command": command}}
            )

    def test_optional_fields_are_sent_as_null(self):
        """serde's `Option<T>` decodes CBOR null as `None`; omitting the key relies on
        `#[serde(default)]`, which not every field has, so we always send the key."""
        options = protocol.session_options("live", protocol.source_push())
        self.assertIsNone(options["tier"])
        self.assertIsNone(options["engine_rate_hz"])
        # `CORE-10`'s target and `CORE-6`'s view are the two newest of these, and they are sent
        # as nulls like the rest rather than dropped, so there is one spelling per field.
        self.assertIsNone(options["target"])
        self.assertIsNone(protocol.style()["view"])
        bake = protocol.Commands.bake("a.take")["Bake"]
        self.assertEqual((bake["start"], bake["end"], bake["step"]), (None, None, 1))
        # `reduce` has `#[serde(default)]`, so it is the one optional field the key *could* be
        # dropped for; it is sent as null anyway, so there is one spelling to tie to `ciborium`.
        self.assertIsNone(bake["reduce"])

    def test_style_defaults_match_the_rust_default(self):
        self.assertEqual(
            protocol.style(),
            {
                "s": 0.0,
                "text": None,
                "camera": None,
                # `CORE-6`'s `Style::view`, whose `Default` is `None` like the other two
                # `Option`s: no camera-referenced staging, and the daemon abstains.
                "view": None,
                "squash_stretch": False,
            },
        )

    def test_source_specs(self):
        self.assertEqual(
            protocol.source_take("a.take", True, True),
            {"Take": {"path": "a.take", "realtime": True, "looped": True}},
        )
        self.assertEqual(
            protocol.source_bvh("a.bvh"), {"Bvh": {"path": "a.bvh", "realtime": False}}
        )


class DescribeRig(unittest.TestCase):
    """`Command::DescribeRig` and `Reply::Rig` (`ADD-8`, `CORE-8`, `CORE-11`).

    There are no ciborium golden bytes for this command: the vectors in `CiboriumGoldenBytes`
    came from a throwaway Rust program and no new one was built for it. What stands in is
    stronger than a byte vector -- `test_daemon_launch.py`'s `RealDaemon` sends this command to
    the real `mocap serve`, which decodes it with `ciborium` into the real `Command` enum and
    answers, so the shape is checked by the consumer rather than against a recording of it.
    """

    def test_the_command_is_the_struct_variant_protocol_rs_declares(self):
        self.assertEqual(
            protocol.Commands.describe_rig("canonical55", 4),
            {"DescribeRig": {"skeleton_id": "canonical55", "session": 4}},
        )

    def test_the_session_is_sent_as_an_explicit_null_when_there_is_none(self):
        """`#[serde(default)] Option<SessionId>`, so omitting the key and sending a null are the
        same thing on the wire; the null is sent because that is what every other optional field
        in this module does. `test_daemon_launch.py` asserts the real daemon answers both."""
        body = protocol.Commands.describe_rig("canonical55")["DescribeRig"]
        self.assertIn("session", body)
        self.assertIsNone(body["session"])
        self.assertEqual(body["skeleton_id"], "canonical55")

    def test_the_skeleton_id_travels_even_when_a_session_does(self):
        """The safety property `CORE-11` kept: an older daemon that skips `session` still reads
        a skeleton id it can refuse, rather than answering about the wrong rig."""
        body = protocol.Commands.describe_rig("my-character", 2)["DescribeRig"]
        self.assertEqual(body["skeleton_id"], "my-character")

    def test_the_capability_names_are_the_crates_capability_names(self):
        if not PROTOCOL_RS.exists():
            self.skipTest("running outside the repository")
        text = PROTOCOL_RS.read_text()
        additive = re.search(r"ADDITIVE: &\[&str\] = &\[([^\]]*)\]", text)
        self.assertIsNotNone(additive, "capability::ADDITIVE not found in protocol.rs")
        constants = dict(re.findall(r'pub const (\w+): &str = "([^"]+)";', text))
        self.assertEqual(
            tuple(constants[name.strip()] for name in additive.group(1).split(",") if name.strip()),
            protocol.ADDITIVE_CAPABILITIES,
        )
        self.assertEqual(protocol.CAPABILITY_DESCRIBE_RIG, "describe_rig")

    def test_the_joint_groups_are_the_crates_joint_groups(self):
        if not PROTOCOL_RS.exists():
            self.skipTest("running outside the repository")
        names = re.search(
            r"impl JointGroup \{.*?NAMES: &'static \[&'static str\] = &\[(.*?)\]",
            PROTOCOL_RS.read_text(),
            re.S,
        )
        self.assertIsNotNone(names, "JointGroup::NAMES not found in protocol.rs")
        self.assertEqual(
            tuple(re.findall(r'"([^"]+)"', names.group(1))), protocol.JointGroup.ALL
        )

    def test_a_group_this_addon_has_never_heard_of_reads_as_other(self):
        """`JointGroup`'s hand-written `Deserialize` answers its catch-all; so does this."""
        self.assertEqual(protocol.joint_group("tail"), protocol.JointGroup.OTHER)
        self.assertEqual(protocol.joint_group(None), protocol.JointGroup.OTHER)
        self.assertEqual(protocol.joint_group("finger"), protocol.JointGroup.FINGER)

    def test_the_reply_decodes_into_names_groups_and_a_face_set(self):
        rig = protocol.rig_description(
            {
                "skeleton_id": "canonical55",
                "joints": [
                    {"name": "pelvis", "group": "torso"},
                    {"name": "hand_l", "group": "hand"},
                    {"name": "jaw", "group": "face"},
                ],
                "face_set": "arkit52",
            }
        )
        self.assertEqual(rig.skeleton_id, "canonical55")
        self.assertEqual(rig.names, ("pelvis", "hand_l", "jaw"))
        self.assertEqual(rig.groups, ("torso", "hand", "face"))
        self.assertEqual(rig.face_set, "arkit52")
        self.assertEqual(len(rig), 3)
        self.assertEqual(rig.joints[1], ("hand_l", "hand"))

    def test_a_faceless_rig_and_an_unknown_group_are_described_not_refused(self):
        rig = protocol.rig_description(
            {
                "skeleton_id": "beast",
                "joints": [{"name": "pelvis", "group": "torso"}, {"name": "tail", "group": "tail"}],
            }
        )
        self.assertIsNone(rig.face_set)
        self.assertEqual(rig.groups[1], protocol.JointGroup.OTHER)
        # A joint this client cannot place in a layer is reported, not guessed at.
        self.assertEqual(rig.unplaceable, (1,))
        self.assertIn("does not know", rig.summary())

    def test_the_joint_count_comes_from_the_reply_and_not_from_the_skeleton_id(self):
        """`RIG-5`'s toe-less profile: the same id, 53 joints. Nothing may read 55 off the name."""
        joints = [{"name": f"j{i}", "group": "torso"} for i in range(53)]
        rig = protocol.rig_description({"skeleton_id": "canonical55", "joints": joints})
        self.assertEqual(len(rig), 53)
        self.assertIn("53 joints", rig.summary())


class RefusalCauses(unittest.TestCase):
    """The refusal causes this addon classifies, against the daemon's own list.

    `protocol.REFUSAL_*` mirrors `mocap_core::protocol::RefusalKind`, and a mirror that drifts is
    how the substring match this replaced went wrong. `RefusalKind::NAMES` is read from the crate
    so a cause added there fails here until the addon knows it.
    """

    def test_the_known_causes_are_the_crate_s_causes(self):
        if not PROTOCOL_RS.exists():
            self.skipTest("running outside the repository")
        names = re.search(
            r"NAMES: &'static \[&'static str\] = &\[([^\]]*)\]", PROTOCOL_RS.read_text()
        )
        self.assertIsNotNone(names, "RefusalKind::NAMES not found in protocol.rs")
        self.assertEqual(
            tuple(re.findall(r'"([^"]+)"', names.group(1))), protocol.REFUSAL_KINDS
        )

    def test_a_missing_or_unknown_cause_reads_as_other(self):
        self.assertEqual(protocol.refusal_kind({"reason": "x"}), protocol.REFUSAL_OTHER)
        self.assertEqual(protocol.refusal_kind({"kind": 7}), protocol.REFUSAL_OTHER)
        # An unknown cause is passed through: it is not Other, but it is not any kind this addon
        # branches on either, so it lands in the generic arm.
        self.assertNotIn(protocol.refusal_kind({"kind": "RateLimited"}), protocol.REFUSAL_KINDS)


class PhysicsAlignment(unittest.TestCase):
    """`SessionOptions::align` (`DMN-21`), which is what gives a session a Physical Body."""

    def test_a_session_that_asks_for_nothing_sends_the_bytes_it_always_sent(self):
        """The Rust field is `skip_serializing_if = "Option::is_none"`, and this builder omits
        the key the same way rather than sending a null: the golden vectors above compare
        whole structures, and they are evidence only while the unasked message is unchanged."""
        options = protocol.session_options("live", protocol.source_push())
        self.assertNotIn("align", options)
        self.assertEqual(
            options, protocol.session_options("live", protocol.source_push(), align=None)
        )

    def test_a_request_names_its_simulator_as_rust_spells_it(self):
        self.assertEqual(protocol.AlignSimulator.ALL, ("Kinematic", "Rapier"))
        options = protocol.session_options(
            "live",
            protocol.source_push(),
            align=protocol.align_request(protocol.AlignSimulator.KINEMATIC),
        )
        self.assertEqual(options["align"], {"simulator": "Kinematic"})


class ThePhysicalBody(unittest.TestCase):
    """Decoding `Event::Body` (`ADD-2`). The real daemon's own bytes are decoded through these
    same functions in `test_daemon_launch.py`; what is here is every branch of them."""

    PAYLOAD = {
        "track_id": 4,
        "frame_index": 9,
        "timestamp": 0.3,
        "links": [
            {"Capsule": {"a": [0, 1, 0], "b": [0, 0.5, 0], "radius": 0.05}},
            {"Box": {"centre": [0, 0.05, 0.1], "rotation": [0, 0, 0, 1], "half": [0.05, 0.03, 0.1]}},
            {"Sphere": {"centre": [0, 1.6, 0], "radius": 0.1}},
        ],
        "pads": [{"link": 1, "centre": [0, 0.03, -0.05], "radius": 0.03}],
        "contacts": [
            {"link": 1, "position": [0, 0, 0.1], "normal": [0, 1, 0], "force": 350.0, "depth": 0.002}
        ],
    }

    def test_each_shape_keeps_its_own_fields_and_only_those(self):
        body = protocol.track_body(self.PAYLOAD)
        self.assertEqual((body.track_id, body.frame_index, body.timestamp), (4, 9, 0.3))
        capsule, box, sphere = body.links
        self.assertEqual(
            capsule,
            protocol.BodyShape("Capsule", a=(0.0, 1.0, 0.0), b=(0.0, 0.5, 0.0), radius=0.05),
        )
        self.assertEqual(
            box,
            protocol.BodyShape(
                "Box", centre=(0.0, 0.05, 0.1), rotation=(0.0, 0.0, 0.0, 1.0), half=(0.05, 0.03, 0.1)
            ),
        )
        self.assertEqual(sphere, protocol.BodyShape("Sphere", centre=(0.0, 1.6, 0.0), radius=0.1))
        self.assertIsNone(capsule.centre)
        self.assertIsNone(box.a)

    def test_pads_and_contacts_are_positions_in_the_wires_own_frame(self):
        body = protocol.track_body(self.PAYLOAD)
        self.assertEqual(body.pads, (((0.0, 0.03, -0.05), 0.03),))
        self.assertEqual(body.contacts, (((0.0, 0.0, 0.1), (0.0, 1.0, 0.0), 350.0),))
        self.assertEqual(body.summary(), "track 4: 3 link(s), 1 pad(s), 1 contact(s)")

    def test_a_body_of_links_alone_is_a_whole_body(self):
        """`pads` and `contacts` are `#[serde(default)]` on the Rust side; so are they here."""
        payload = {k: v for k, v in self.PAYLOAD.items() if k not in ("pads", "contacts")}
        body = protocol.track_body(payload)
        self.assertEqual(len(body.links), 3)
        self.assertEqual((body.pads, body.contacts), ((), ()))

    def test_a_shape_this_addon_cannot_read_is_counted_and_never_drawn_as_another(self):
        payload = dict(self.PAYLOAD)
        payload["links"] = list(self.PAYLOAD["links"]) + [
            {"Cone": {"apex": [0, 1, 0], "radius": 0.1}},
            {"Capsule": {"a": [0, 1, 0], "radius": 0.1}},
            "Sphere",
        ]
        body = protocol.track_body(payload)
        self.assertEqual(len(body.links), 3)
        self.assertEqual(body.unreadable, 3)
        self.assertIn("3 link(s) in a shape this addon cannot read", body.summary())
        self.assertIsNone(protocol.body_shape({"Cone": {}}))

    def test_a_pad_or_contact_with_no_position_is_dropped_rather_than_put_at_the_origin(self):
        payload = dict(self.PAYLOAD)
        payload["pads"] = [{"link": 1, "radius": 0.03}]
        payload["contacts"] = [{"link": 1, "normal": [0, 1, 0], "force": 1.0}]
        body = protocol.track_body(payload)
        self.assertEqual((body.pads, body.contacts), ((), ()))

    def test_something_that_is_not_a_body_is_none(self):
        for payload in (None, "Body", {}, {"track_id": 1}):
            with self.subTest(payload=payload):
                self.assertIsNone(protocol.track_body(payload))


class CiboriumGoldenBytes(unittest.TestCase):
    """Bytes captured from `ciborium` itself, encoding the real `protocol.rs` types.

    Produced by a throwaway Rust program with the `protocol.rs` definitions copied verbatim
    (`mocap-core` uses workspace dependency inheritance, so it cannot be a path dependency from
    outside the workspace). Decoding these is the check that this client's hand-written serde
    shapes are right; without them the externally tagged spellings are only an inference from
    reading `protocol.rs`.

    The three `refused*` vectors were regenerated when `kind` was added, from a throwaway
    integration test inside `mocap-core` that encoded the real `ServerMessage::Refused` with
    `wire::encode` and printed the hex -- inside the workspace, so no definition was copied.

    Note `create_session_push_live` and `set_style`: ciborium writes `f32` as a **16-bit** float
    when it round-trips (`f95380` is 60.0, `f93800` is 0.5). This encoder always writes 64-bit
    floats, which `ciborium` accepts for an `f32` field, so the two directions differ in bytes
    while agreeing in value -- that asymmetry is deliberate and tested here.
    """

    GOLDEN = {
        "hello": (
            "a16548656c6c6fa26870726f746f636f6c82000266636c69656e746d6d6f6361702d626c656e646572",
            {"Hello": {"protocol": [0, 2], "client": "mocap-blender"}},
        ),
        "status": (
            "a16752657175657374a26269640167636f6d6d616e6466537461747573",
            {"Request": {"id": 1, "command": "Status"}},
        ),
        "list_sessions": (
            "a16752657175657374a26269640267636f6d6d616e646c4c69737453657373696f6e73",
            {"Request": {"id": 2, "command": "ListSessions"}},
        ),
        "create_session_push_live": (
            "a16752657175657374a26269640367636f6d6d616e64a16d43726561746553657373696f6ea4646d"
            "6f6465646c6976656474696572f666736f7572636564507573686e656e67696e655f726174655f68"
            "7af95380",
            {
                "Request": {
                    "id": 3,
                    "command": {
                        "CreateSession": {
                            "mode": "live",
                            "tier": None,
                            "source": "Push",
                            "engine_rate_hz": 60.0,
                        }
                    },
                }
            },
        ),
        "create_session_take_transfer": (
            "a16752657175657374a26269640467636f6d6d616e64a16d43726561746553657373696f6ea4646d"
            "6f6465687472616e73666572647469657265736d616c6c66736f75726365a16454616b65a3647061"
            "746866612e74616b65687265616c74696d65f5666c6f6f706564f46e656e67696e655f726174655f"
            "687af6",
            {
                "Request": {
                    "id": 4,
                    "command": {
                        "CreateSession": {
                            "mode": "transfer",
                            "tier": "small",
                            "source": {
                                "Take": {"path": "a.take", "realtime": True, "looped": False}
                            },
                            "engine_rate_hz": None,
                        }
                    },
                }
            },
        ),
        "close_session": (
            "a16752657175657374a26269640567636f6d6d616e64a16c436c6f736553657373696f6ea1677365"
            "7373696f6e07",
            {"Request": {"id": 5, "command": {"CloseSession": {"session": 7}}}},
        ),
        "subscribe": (
            "a16752657175657374a26269640667636f6d6d616e64a169537562736372696265a26773657373696f"
            "6e016773747265616d7382664672616d657365506f736573",
            {
                "Request": {
                    "id": 6,
                    "command": {"Subscribe": {"session": 1, "streams": ["Frames", "Poses"]}},
                }
            },
        ),
        "set_style": (
            "a16752657175657374a26269640767636f6d6d616e64a1685365745374796c65a26773657373696f6e"
            "01657374796c65a46173f938006474657874646e6f69726663616d657261f66e7371756173685f7374"
            "7265746368f5",
            {
                "Request": {
                    "id": 7,
                    "command": {
                        "SetStyle": {
                            "session": 1,
                            "style": {
                                "s": 0.5,
                                "text": "noir",
                                "camera": None,
                                "squash_stretch": True,
                            },
                        }
                    },
                }
            },
        ),
        "retarget": (
            "a16752657175657374a26269640867636f6d6d616e64a1685265746172676574a36474616b6566612e"
            "74616b65666f7574707574656f2e676c6268747261636b5f6964f6",
            {
                "Request": {
                    "id": 8,
                    "command": {
                        "Retarget": {"take": "a.take", "output": "o.glb", "track_id": None}
                    },
                }
            },
        ),
        # `ADD-3` added `reduce`, so the dense bake now carries a fifth field spelled as the
        # null every other optional field here is sent as.
        "bake": (
            "a16752657175657374a26269640967636f6d6d616e64a16442616b65a56474616b6566612e74616b"
            "656573746172740463656e641464737465700466726564756365f6",
            {
                "Request": {
                    "id": 9,
                    "command": {
                        "Bake": {
                            "take": "a.take",
                            "start": 4,
                            "end": 20,
                            "step": 4,
                            "reduce": None,
                        }
                    },
                }
            },
        ),
        # The same bake asking for a reduction. The tolerances are powers of two rather than
        # the house default of 1e-3, for a reason worth keeping: `ReduceOptions`' fields are
        # `f32`, 1e-3 is not exactly representable in one, and `ciborium` writes the narrowest
        # lossless width -- so a golden carrying 1e-3 would decode to 0.0010000000474974513 and
        # could not be compared with the value the builder was given. These three decode
        # exactly, and at half precision (`f93800` is 0.5), while this package's encoder writes
        # 8 bytes: the same width-only difference `set_style` has, which is why this vector is
        # in the float set below rather than the byte-equal one. That the *default* is 1e-3 is
        # `test_clip.py`'s assertion, against `ReduceOptions::default()`.
        "bake_reduced": (
            "a16752657175657374a26269640967636f6d6d616e64a16442616b65a56474616b6566612e74616b"
            "656573746172740463656e641464737465700466726564756365a368706f736974696f6ef9380068"
            "726f746174696f6ef9340066776569676874f93000",
            {
                "Request": {
                    "id": 9,
                    "command": {
                        "Bake": {
                            "take": "a.take",
                            "start": 4,
                            "end": 20,
                            "step": 4,
                            "reduce": {
                                "position": 0.5,
                                "rotation": 0.25,
                                "weight": 0.125,
                            },
                        }
                    },
                }
            },
        ),
        "cancel_job": (
            "a16752657175657374a26269640a67636f6d6d616e64a16943616e63656c4a6f62a1636a6f6203",
            {"Request": {"id": 10, "command": {"CancelJob": {"job": 3}}}},
        ),
        "shutdown": (
            "a16752657175657374a26269640b67636f6d6d616e646853687574646f776e",
            {"Request": {"id": 11, "command": "Shutdown"}},
        ),
        "welcome": (
            "a16757656c636f6d65a36870726f746f636f6c82000266736572766572726d6f6361702d6461656d6f"
            "6e20302e312e306c6361706162696c697469657382666672616d657365706f736573",
            {
                "Welcome": {
                    "protocol": [0, 2],
                    "server": "mocap-daemon 0.1.0",
                    "capabilities": ["frames", "poses"],
                }
            },
        ),
        "refused": (
            "a16752656675736564a2646b696e64654f7468657266726561736f6e646e6f7065",
            {"Refused": {"kind": "Other", "reason": "nope"}},
        ),
        "refused_incompatible_version": (
            "a16752656675736564a2646b696e6473496e636f6d70617469626c6556657273696f6e6672656173"
            "6f6e785470726f746f636f6c2039392e3020697320696e636f6d70617469626c65207769746820746"
            "865206461656d6f6e277320302e323b207570646174652074686520636c69656e74206f7220746865"
            "206461656d6f6e",
            {
                "Refused": {
                    "kind": "IncompatibleVersion",
                    "reason": (
                        "protocol 99.0 is incompatible with the daemon's 0.2; "
                        "update the client or the daemon"
                    ),
                }
            },
        ),
        "refused_expected_hello": (
            "a16752656675736564a2646b696e646d457870656374656448656c6c6f66726561736f6e78236578"
            "7065637465642048656c6c6f20617320746865206669727374206d657373616765",
            {
                "Refused": {
                    "kind": "ExpectedHello",
                    "reason": "expected Hello as the first message",
                }
            },
        ),
        "response_ok": (
            "a168526573706f6e7365a26269640166726573756c74a1624f6b624f6b",
            {"Response": {"id": 1, "result": {"Ok": "Ok"}}},
        ),
        "response_session": (
            "a168526573706f6e7365a26269640266726573756c74a1624f6ba16e53657373696f6e4372656174"
            "6564a16773657373696f6e05",
            {"Response": {"id": 2, "result": {"Ok": {"SessionCreated": {"session": 5}}}}},
        ),
        "response_err": (
            "a168526573706f6e7365a26269640366726573756c74a163457272646e6f7065",
            {"Response": {"id": 3, "result": {"Err": "nope"}}},
        ),
    }

    def test_decoding_ciborium_bytes_gives_our_structures(self):
        from mocap_blender import cbor

        for name, (encoded, expected) in self.GOLDEN.items():
            with self.subTest(name=name):
                self.assertEqual(cbor.loads(bytes.fromhex(encoded)), expected)

    #: Fields the Rust types have gained **since** a vector above was captured, as
    #: ``name -> (path into the decoded structure, {field: value})``.
    #:
    #: A vector is a recording of `ciborium` encoding the type *as it was*, and the types grew:
    #: `CORE-10` added `SessionOptions::target` and `CORE-6` added `Style::view`, both
    #: `#[serde(default)] Option<T>`. So the bytes still decode into today's Rust types -- which
    #: is the property the vectors exist for and which `test_decoding_ciborium_bytes_gives_our_structures`
    #: still asserts unchanged -- while this client, which sends every optional key as an
    #: explicit null, now builds one key more.
    #:
    #: Stating the difference is the honest option rather than editing the bytes: a vector is
    #: only worth anything because `ciborium` produced it, and this workspace cannot produce a
    #: new one (the generator copied `protocol.rs` verbatim, because `mocap-core`'s workspace
    #: dependency inheritance makes it unusable as a path dependency from outside). What stands
    #: in for a re-capture is the real daemon decoding the real command --
    #: `test_daemon_launch.py`'s `RealDaemon`, which creates a session with a `target` and sets a
    #: style with a `view`.
    SINCE = {
        "create_session_push_live": (
            ("Request", "command", "CreateSession"),
            {"target": None},
        ),
        "create_session_take_transfer": (
            ("Request", "command", "CreateSession"),
            {"target": None},
        ),
        "set_style": (("Request", "command", "SetStyle", "style"), {"view": None}),
    }

    def _with_later_fields(self, name):
        """`GOLDEN[name]`'s structure, plus the fields the Rust type gained since: `SINCE`."""
        import copy

        expected = copy.deepcopy(self.GOLDEN[name][1])
        if name not in self.SINCE:
            return expected
        path, fields = self.SINCE[name]
        where = expected
        for key in path:
            where = where[key]
        where.update(fields)
        return expected

    def test_a_vector_that_predates_a_field_still_decodes_into_the_builders_shape(self):
        """`SINCE` is a difference in *keys only*: the values the vector carries are untouched.

        The point of saying so is that a vector's bytes stay evidence. If a later field's
        default were anything but the absence `serde` reads a missing key as, adding it here
        would be a claim about the bytes rather than about the type, and this is the assertion
        that catches that: every value in the vector survives into the shape the builder is
        compared against.
        """
        for name in self.SINCE:
            with self.subTest(name=name):
                vector = self.GOLDEN[name][1]
                grown = self._with_later_fields(name)
                self.assertNotEqual(vector, grown, "nothing was added")
                path, fields = self.SINCE[name]
                for key, value in fields.items():
                    self.assertIsNone(value, f"{name}.{key} is an absent Option, not a value")
                where = grown
                for key in path:
                    where = where[key]
                for key in fields:
                    self.assertNotIn(
                        key, self.GOLDEN[name][1], "the vector already carried the field"
                    )
                    del where[key]
                self.assertEqual(grown, vector, "a value, not just a key, was changed")

    def test_our_builders_produce_those_structures(self):
        built = {
            "hello": protocol.hello("mocap-blender"),
            "status": protocol.request(1, protocol.Commands.status()),
            "list_sessions": protocol.request(2, protocol.Commands.list_sessions()),
            "create_session_push_live": protocol.request(
                3,
                protocol.Commands.create_session(
                    protocol.session_options(
                        "live", protocol.source_push(), engine_rate_hz=60.0
                    )
                ),
            ),
            "create_session_take_transfer": protocol.request(
                4,
                protocol.Commands.create_session(
                    protocol.session_options(
                        "transfer", protocol.source_take("a.take", True, False), tier="small"
                    )
                ),
            ),
            "close_session": protocol.request(5, protocol.Commands.close_session(7)),
            "subscribe": protocol.request(
                6, protocol.Commands.subscribe(1, ["Frames", "Poses"])
            ),
            "set_style": protocol.request(
                7, protocol.Commands.set_style(1, protocol.style(0.5, "noir", None, True))
            ),
            "retarget": protocol.request(
                8, protocol.Commands.retarget("a.take", "o.glb")
            ),
            "bake": protocol.request(9, protocol.Commands.bake("a.take", 4, 20, 4)),
            "bake_reduced": protocol.request(
                9,
                protocol.Commands.bake(
                    "a.take", 4, 20, 4, reduce=clip.reduce_options(0.5, 0.25, 0.125)
                ),
            ),
            "cancel_job": protocol.request(10, protocol.Commands.cancel_job(3)),
            "shutdown": protocol.request(11, protocol.Commands.shutdown()),
        }
        for name, value in built.items():
            with self.subTest(name=name):
                self.assertEqual(value, self._with_later_fields(name))

    def test_byte_equality_holds_wherever_no_float_is_involved(self):
        from mocap_blender import cbor

        float_free = set(self.GOLDEN) - {
            "create_session_push_live",
            "set_style",
            "bake_reduced",
        }
        for name in sorted(float_free):
            encoded, expected = self.GOLDEN[name]
            with self.subTest(name=name):
                self.assertEqual(cbor.dumps(expected).hex(), encoded)

    def test_floats_differ_only_in_width(self):
        from mocap_blender import cbor

        for name in ("create_session_push_live", "set_style", "bake_reduced"):
            encoded, expected = self.GOLDEN[name]
            with self.subTest(name=name):
                self.assertNotEqual(cbor.dumps(expected).hex(), encoded)
                self.assertEqual(cbor.loads(bytes.fromhex(encoded)), expected)


if __name__ == "__main__":
    unittest.main()
