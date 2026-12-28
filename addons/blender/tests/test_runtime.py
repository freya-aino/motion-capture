"""Tests for the bpy-free event dispatch the main-thread timer drives."""

from __future__ import annotations

import unittest

from mocap_blender import protocol
from mocap_blender.runtime import Runtime


class FakeClient:
    """Stands in for `DaemonClient`: a fixed list of messages plus recorded requests."""

    def __init__(self, messages, capabilities=()):
        self._messages = list(messages)
        self.requests = []
        self.state = "connected"
        self.error = None
        self.welcome = None
        self.transport = "unix"
        self.closed = False
        #: What this daemon's handshake advertised. Empty by default, so the gated commands
        #: `Runtime` sends on its own are not sent in the tests that are not about them.
        self.capabilities = set(capabilities)

    @property
    def connected(self):
        return self.state == "connected"

    def supports(self, capability):
        return capability in self.capabilities

    def request_describe_rig(self, skeleton_id, session=None):
        """`DaemonClient.request_describe_rig`: gated, and `None` means nothing was sent."""
        if not self.supports(protocol.CAPABILITY_DESCRIBE_RIG):
            return None
        return self.request(protocol.Commands.describe_rig(skeleton_id, session))

    def drain(self, limit=256):
        out, self._messages = self._messages[:limit], self._messages[limit:]
        return out

    def request(self, command):
        self.requests.append(command)
        return len(self.requests)

    def close(self):
        self.closed = True


class FakeWriter:
    """Stands in for `ui.bake.BakeWriter`, which needs real `bpy` data to write anything.

    `Runtime` holds the writer opaquely -- that is how the module stays importable without
    `bpy` -- so what it owes the writer is exactly this surface: `adopt_keys`, `key`, `finish`.
    """

    def __init__(self):
        self.keys = None
        self.finished = False

    def adopt_keys(self, keys):
        self.keys = keys

    def key(self, pose_frame):
        return True

    def finish(self):
        self.finished = True


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def test_a_key_set_reaches_the_bake_in_flight(self):
        """`ADD-3`: `Event::BakeKeys` is the daemon's reduction, and the writer is the only
        thing that can use it. Decoded on the way through, so the writer is handed curves in
        the vocabulary it keys by rather than the wire's."""
        self.runtime.job = 7
        writer = self.runtime.bake = FakeWriter()
        self.runtime.client = FakeClient(
            [
                {
                    "Event": {
                        "BakeKeys": {
                            "job": 7,
                            "keys": [["Root", [4, 19]], [{"Bone": 1}, [4, 9, 19]]],
                        }
                    }
                }
            ]
        )
        self.runtime.drain()
        self.assertEqual(
            writer.keys,
            {("root",): frozenset({4, 19}), ("bone", 1): frozenset({4, 9, 19})},
        )

    def test_a_key_set_for_another_job_is_not_adopted(self):
        """A stale job's key set would reduce the wrong curves of this bake. Dropping it leaves
        a dense bake, which is correct; adopting it would not be."""
        self.runtime.job = 8
        writer = self.runtime.bake = FakeWriter()
        self.runtime.client = FakeClient(
            [{"Event": {"BakeKeys": {"job": 7, "keys": [["Root", [4]]]}}}]
        )
        self.runtime.drain()
        self.assertIsNone(writer.keys)

    def test_a_key_set_with_no_bake_in_flight_is_dropped(self):
        """Nothing to key, so nothing to do -- and in particular not an error: the event is
        legitimate, it is this client's bake that is already over."""
        self.runtime.job = 7
        self.runtime.client = FakeClient(
            [{"Event": {"BakeKeys": {"job": 7, "keys": [["Root", [4]]]}}}]
        )
        self.assertEqual(self.runtime.drain(), 1)
        self.assertIsNone(self.runtime.last_error)

    def test_governor_and_progress_are_recorded(self):
        status = {"tier": "canonical", "ladder_step": 0, "over_budget": False}
        self.runtime.client = FakeClient(
            [
                {"Event": {"Governor": {"session": 1, "status": status}}},
                {"Event": {"Progress": {"job": 3, "done": 5, "total": 30}}},
            ]
        )
        self.assertEqual(self.runtime.drain(), 2)
        self.assertEqual(self.runtime.governor, status)
        self.assertEqual(self.runtime.progress, (5, 30))

    def test_poses_go_to_the_injected_applier_in_order(self):
        messages = [
            {"Event": {"Pose": {"source": 9, "frame": {"frame_index": i}}}} for i in range(4)
        ]
        self.runtime.client = FakeClient(messages)
        seen = []
        self.runtime.drain(apply_pose=lambda source, frame: seen.append((source, frame)))
        self.assertEqual([f["frame_index"] for _s, f in seen], [0, 1, 2, 3])
        self.assertEqual({s for s, _f in seen}, {9})

    def test_engine_frames_also_reach_the_applier(self):
        self.runtime.client = FakeClient(
            [{"Event": {"Engine": {"session": 2, "frame": {"frame_index": 7}}}}]
        )
        seen = []
        self.runtime.drain(apply_pose=lambda source, frame: seen.append((source, frame)))
        self.assertEqual(seen[0][0], 2)

    def test_a_failed_job_records_the_error_and_clears_progress(self):
        self.runtime.client = FakeClient(
            [
                {"Event": {"Progress": {"job": 1, "done": 1, "total": 2}}},
                {"Event": {"JobFinished": {"job": 1, "outcome": {"Failed": {"error": "boom"}}}}},
            ]
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.last_error, "boom")
        self.assertIsNone(self.runtime.progress)

    def test_a_completed_job_clears_progress_without_an_error(self):
        self.runtime.client = FakeClient(
            [
                {
                    "Event": {
                        "JobFinished": {
                            "job": 1,
                            "outcome": {"Completed": {"frames": 30, "output": None}},
                        }
                    }
                }
            ]
        )
        self.runtime.drain()
        self.assertIsNone(self.runtime.progress)
        self.assertIsNone(self.runtime.last_error)

    def test_a_response_carries_the_session_and_job_ids(self):
        """`Reply::SessionCreated`/`JobStarted` are the only way these are ever set."""
        self.runtime.client = FakeClient(
            [
                {"Response": {"id": 1, "result": {"Ok": {"SessionCreated": {"session": 7}}}}},
                {"Response": {"id": 2, "result": {"Ok": {"JobStarted": {"job": 12}}}}},
            ]
        )
        self.assertEqual(self.runtime.drain(), 2)
        self.assertEqual(self.runtime.session, 7)
        self.assertEqual(self.runtime.job, 12)

    def test_a_refused_command_keeps_the_daemons_own_message(self):
        """What the conformance panel shows: the daemon's words, not a second judgement."""
        self.runtime.client = FakeClient(
            [{"Response": {"id": 3, "result": {"Err": "the rig has no jaw bone"}}}]
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.last_error, "the rig has no jaw bone")

    def test_an_ordinary_ok_reply_changes_nothing(self):
        self.runtime.client = FakeClient([{"Response": {"id": 4, "result": {"Ok": "Ok"}}}])
        self.runtime.drain()
        self.assertIsNone(self.runtime.session)
        self.assertIsNone(self.runtime.job)
        self.assertIsNone(self.runtime.last_error)

    def test_refusal_is_recorded(self):
        self.runtime.client = FakeClient([{"Refused": {"reason": "go away"}}])
        self.runtime.drain()
        self.assertEqual(self.runtime.last_error, "go away")

    def test_draining_without_a_client_is_a_no_op(self):
        self.assertEqual(self.runtime.drain(), 0)

    def test_messages_seen_accumulates(self):
        self.runtime.client = FakeClient(
            [{"Event": {"Progress": {"job": 1, "done": i, "total": 3}}} for i in range(3)]
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.messages_seen, 3)

    def test_cancel_sends_cancel_job_and_trips_the_token(self):
        from mocap_blender.client import CancelToken

        client = FakeClient([])
        self.runtime.client = client
        self.runtime.job = 42
        token = CancelToken()
        self.runtime.cancel = token
        self.runtime.cancel_current()
        self.assertTrue(token.cancelled)
        self.assertEqual(client.requests, [protocol.Commands.cancel_job(42)])

    def test_status_line(self):
        self.assertEqual(self.runtime.status_line, "not connected")
        client = FakeClient([])
        client.state = "failed"
        client.error = "nope"
        self.runtime.client = client
        self.assertEqual(self.runtime.status_line, "failed: nope")

    def test_disconnect_closes_and_resets(self):
        client = FakeClient([])
        self.runtime.client = client
        self.runtime.session = 1
        self.runtime.disconnect()
        self.assertTrue(client.closed)
        self.assertIsNone(self.runtime.client)
        self.assertIsNone(self.runtime.session)


class WhatTheOverlaysRead(unittest.TestCase):
    """`ADD-2`: what the dispatch keeps for the fused-skeleton and confidence overlays.

    Both were being dropped on the floor before this: `Event::Frame` was not handled at all,
    and a pose frame's `confidence` reached the applier and nowhere else.
    """

    def setUp(self):
        self.runtime = Runtime()

    def test_a_perception_frame_is_kept_for_the_fused_skeleton_overlay(self):
        body = {"session": 2, "frame": {"frame_index": 5, "subjects": []}}
        self.runtime.client = FakeClient([{"Event": {"Frame": body}}])
        self.runtime.drain()
        self.assertEqual(self.runtime.frame, body)

    def test_a_pose_frames_confidence_is_kept(self):
        frame = {"frame_index": 0, "pose": {"rotations": []}, "confidence": [0.9, 0.2]}
        self.runtime.client = FakeClient([{"Event": {"Pose": {"source": 1, "frame": frame}}}])
        self.runtime.drain()
        self.assertEqual(self.runtime.confidence, (0.9, 0.2))

    def test_an_empty_confidence_stays_empty_rather_than_becoming_ones(self):
        """`PoseFrame.confidence` empty is the daemon's "all 1"; filling it in here would be a
        measurement nobody made, and the overlay draws nothing instead."""
        frame = {"frame_index": 0, "pose": {"rotations": []}, "confidence": []}
        self.runtime.client = FakeClient([{"Event": {"Pose": {"source": 1, "frame": frame}}}])
        self.runtime.drain()
        self.assertEqual(self.runtime.confidence, ())

    def test_the_channels_seen_are_what_the_declaration_is_offered(self):
        """The addon holds no channel list of its own (`ADD-8`), so the stream is the list."""
        self.runtime.client = FakeClient(
            [
                {
                    "Event": {
                        "Pose": {
                            "source": 1,
                            "frame": {"pose": {"channels": {"stretch_torso": 0.2}}},
                        }
                    }
                },
                {
                    "Event": {
                        "Pose": {
                            "source": 1,
                            "frame": {"pose": {"channels": {"limb_arm_l": 0.1, "stretch_torso": 0.0}}},
                        }
                    }
                },
            ]
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.channels_seen, ("limb_arm_l", "stretch_torso"))

    def test_disconnecting_forgets_the_streams_but_keeps_the_channel_list(self):
        """A declaration the user filled in survives a reconnect, and so must the list it was
        declared from; the last frame and confidence are stale and go."""
        self.runtime.client = FakeClient([])
        self.runtime.frame = {"session": 1}
        self.runtime.confidence = (0.5,)
        self.runtime.channels_seen = ("stretch_torso",)
        self.runtime.disconnect()
        self.assertIsNone(self.runtime.frame)
        self.assertEqual(self.runtime.confidence, ())
        self.assertEqual(self.runtime.channels_seen, ("stretch_torso",))

    def test_subscribing_names_the_whole_stream_set(self):
        """`Session::subscribe` replaces the connection's `Subscriber`, so the list is the whole
        subscription; `Runtime` sends what it is given and remembers no set of its own."""
        client = FakeClient([])
        self.runtime.client = client
        self.runtime.session = 3
        self.assertIsNotNone(self.runtime.subscribe(["Poses", "Frames"]))
        self.assertEqual(
            client.requests, [protocol.Commands.subscribe(3, ["Poses", "Frames"])]
        )

    def test_without_a_session_there_is_nothing_to_subscribe_to(self):
        client = FakeClient([])
        self.runtime.client = client
        self.assertIsNone(self.runtime.subscribe(["Poses"]))
        self.assertEqual(client.requests, [])


def body_event(track, frame_index, session=3):
    """An `Event::Body` whose body is one sphere, which is enough to tell bodies apart."""
    return {
        "Event": {
            "Body": {
                "session": session,
                "body": {
                    "track_id": track,
                    "frame_index": frame_index,
                    "timestamp": frame_index / 30.0,
                    "links": [{"Sphere": {"centre": [0.0, 1.0, 0.0], "radius": 0.1}}],
                },
            }
        }
    }


class ThePhysicalBody(unittest.TestCase):
    """`ADD-2`: what the dispatch keeps of `Event::Body`, and what a refusal of it costs."""

    def setUp(self):
        self.runtime = Runtime()
        self.client = self.runtime.client = FakeClient(
            [], capabilities={protocol.CAPABILITY_BODY_STREAM}
        )
        self.runtime.session = 3

    def test_a_body_is_kept_per_track(self):
        self.client._messages += [body_event(1, 0), body_event(2, 0)]
        self.runtime.drain()
        self.assertEqual(sorted(self.runtime.bodies), [1, 2])
        self.assertEqual(len(self.runtime.bodies[1].links), 1)

    def test_a_track_that_stopped_arriving_goes_with_the_next_frame(self):
        """A frame's bodies come one event per track and nothing announces a track that has
        gone, so a body older than the newest frame is dropped when that frame's arrives."""
        self.client._messages += [body_event(1, 0), body_event(2, 0), body_event(2, 1)]
        self.runtime.drain()
        self.assertEqual(sorted(self.runtime.bodies), [2])
        self.assertEqual(self.runtime.bodies[2].frame_index, 1)

    def test_something_that_is_not_a_body_changes_nothing(self):
        self.client._messages += [
            body_event(1, 0),
            {"Event": {"Body": {"session": 3, "body": None}}},
        ]
        self.runtime.drain()
        self.assertEqual(sorted(self.runtime.bodies), [1])

    def test_a_refused_body_keeps_the_daemons_words_and_resubscribes_to_the_rest(self):
        """The daemon refuses the whole `Subscribe` and leaves the previous subscription in
        place, so the streams named beside `Body` were not subscribed either."""
        request_id = self.runtime.subscribe(["Poses", "Frames", "Body"])
        self.client._messages.append(
            {"Response": {"id": request_id, "result": {"Err": "session 3 does not align"}}}
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.body_refusal, "session 3 does not align")
        self.assertEqual(self.runtime.last_error, "session 3 does not align")
        self.assertEqual(
            self.client.requests,
            [
                protocol.Commands.subscribe(3, ["Poses", "Frames", "Body"]),
                protocol.Commands.subscribe(3, ["Poses", "Frames"]),
            ],
        )

    def test_a_refusal_of_another_command_is_not_the_bodys(self):
        self.runtime.subscribe(["Poses", "Body"])
        self.client._messages.append({"Response": {"id": 99, "result": {"Err": "nope"}}})
        self.runtime.drain()
        self.assertIsNone(self.runtime.body_refusal)
        self.assertEqual(len(self.client.requests), 1)

    def test_a_refusal_of_a_subscription_without_the_body_is_not_the_bodys(self):
        request_id = self.runtime.subscribe(["Poses", "Frames"])
        self.client._messages.append(
            {"Response": {"id": request_id, "result": {"Err": "no session 3"}}}
        )
        self.runtime.drain()
        self.assertIsNone(self.runtime.body_refusal)
        self.assertEqual(len(self.client.requests), 1)

    def test_an_accepted_body_clears_an_earlier_refusal(self):
        self.runtime.body_refusal = "an earlier session did not align"
        request_id = self.runtime.subscribe(["Poses", "Body"])
        self.client._messages.append({"Response": {"id": request_id, "result": {"Ok": "Ok"}}})
        self.runtime.drain()
        self.assertIsNone(self.runtime.body_refusal)

    def test_a_new_session_forgets_the_last_ones_body_and_its_refusal(self):
        self.client._messages.append(body_event(1, 0))
        self.runtime.drain()
        self.runtime.body_refusal = "session 3 does not align"
        self.client._messages.append(
            {"Response": {"id": 50, "result": {"Ok": {"SessionCreated": {"session": 4}}}}}
        )
        self.runtime.drain()
        self.assertEqual(self.runtime.bodies, {})
        self.assertIsNone(self.runtime.body_refusal)

    def test_a_new_session_is_announced_once_the_old_ones_state_is_gone(self):
        """`on_session` is where the UI re-asks for the overlays' streams: a subscription does
        not carry over to a new session, and the hook must see the new session's state."""
        self.runtime.body_refusal = "session 3 does not align"
        seen = []
        self.runtime.on_session = lambda: seen.append(
            (self.runtime.session, self.runtime.body_refusal)
        )
        self.client._messages.append(
            {"Response": {"id": 50, "result": {"Ok": {"SessionCreated": {"session": 4}}}}}
        )
        self.runtime.drain()
        self.assertEqual(seen, [(4, None)])
        # The hook is the UI's registration, not session state: a disconnect keeps it.
        self.runtime.disconnect()
        self.assertIsNotNone(self.runtime.on_session)

    def test_disconnecting_forgets_the_body(self):
        self.client._messages.append(body_event(1, 0))
        self.runtime.drain()
        self.runtime.body_refusal = "x"
        self.runtime.disconnect()
        self.assertEqual(self.runtime.bodies, {})
        self.assertIsNone(self.runtime.body_refusal)


def rig_reply(request_id, joints, skeleton_id="canonical55", face_set="arkit52"):
    """A `Response` carrying `Reply::Rig`, shaped as the daemon sends it."""
    return {
        "Response": {
            "id": request_id,
            "result": {
                "Ok": {
                    "Rig": {
                        "skeleton_id": skeleton_id,
                        "joints": [{"name": n, "group": g} for n, g in joints],
                        "face_set": face_set,
                    }
                }
            },
        }
    }


JOINTS = (("pelvis", "torso"), ("hand_l", "hand"), ("jaw", "face"))


class TheRigDescription(unittest.TestCase):
    """`ADD-8`: the addon asks the daemon for the rig, and nothing asks blind.

    The description is adopted the way `SessionCreated` is -- on the main thread, out of the
    drained `Response` -- so no socket round trip happens where Blender's UI could block on it.
    """

    def setUp(self):
        self.runtime = Runtime()
        self.capable = (protocol.CAPABILITY_DESCRIBE_RIG,)

    def test_a_daemon_that_does_not_advertise_it_is_never_sent_the_command(self):
        """The whole reason the capability exists: a daemon predating an additive command
        cannot decode the variant and drops the connection (`DMN-16`), so a blind send costs
        the connection rather than earning a refusal."""
        client = FakeClient([], capabilities=("poses", "bake"))
        self.runtime.client = client
        for _ in range(3):
            self.runtime.drain()
        self.assertEqual(client.requests, [])
        self.assertIsNone(self.runtime.describe_rig())
        self.assertEqual(client.requests, [])
        # And the addon still works: no groups, which `clip.layer_of` reads as one body layer.
        self.assertEqual(self.runtime.groups, ())
        self.assertFalse(self.runtime.rig_pending)
        self.assertIn("cannot describe", self.runtime.rig_line)

    def test_the_daemons_own_rig_is_asked_for_once_as_soon_as_the_handshake_allows(self):
        client = FakeClient([], capabilities=self.capable)
        self.runtime.client = client
        for _ in range(4):
            self.runtime.drain()
        self.assertEqual(
            client.requests, [protocol.Commands.describe_rig(protocol.CANONICAL_SKELETON, None)]
        )
        self.assertTrue(self.runtime.rig_pending)
        self.assertIn("waiting", self.runtime.rig_line)

    def test_a_new_session_is_asked_about_by_name(self):
        """`CORE-11`: a session may drive a character whose skeleton is not the daemon's."""
        client = FakeClient(
            [{"Response": {"id": 1, "result": {"Ok": {"SessionCreated": {"session": 7}}}}}],
            capabilities=self.capable,
        )
        self.runtime.client = client
        self.runtime.drain()
        self.assertEqual(
            client.requests[-1],
            protocol.Commands.describe_rig(protocol.CANONICAL_SKELETON, 7),
        )
        self.assertEqual(self.runtime.rig_session, 7)
        # Asked once per session, not once per drain.
        for _ in range(3):
            self.runtime.drain()
        describes = [
            r for r in client.requests if protocol.variant_name(r) == "DescribeRig"
        ]
        self.assertEqual(len(describes), 2, describes)  # the daemon's rig, then the session's

    def test_the_reply_becomes_the_groups_the_partition_reads(self):
        client = FakeClient([], capabilities=self.capable)
        self.runtime.client = client
        request_id = self.runtime.describe_rig()
        client._messages.append(rig_reply(request_id, JOINTS))
        self.runtime.drain()
        self.assertEqual(self.runtime.groups, ("torso", "hand", "face"))
        self.assertEqual(self.runtime.rig.names, ("pelvis", "hand_l", "jaw"))
        self.assertTrue(self.runtime.rig_described)
        self.assertFalse(self.runtime.rig_pending)
        self.assertIn("3 joints", self.runtime.rig_line)

    def test_an_answer_to_a_superseded_question_is_dropped(self):
        """Keyed by the request it answers, not by the echoed `skeleton_id`: the daemon echoes
        the id it was asked with whichever rig answered, so the echo cannot identify the
        question (measured against the real daemon -- see `addons/blender/SPEC.md`)."""
        client = FakeClient([], capabilities=self.capable)
        self.runtime.client = client
        stale = self.runtime.describe_rig(None)
        self.runtime.session = 7
        fresh = self.runtime.describe_rig(7)
        client._messages.append(rig_reply(stale, JOINTS))
        self.runtime.drain()
        self.assertIsNone(self.runtime.rig, "an answer to the previous ask was adopted")
        client._messages.append(rig_reply(fresh, JOINTS[:2]))
        self.runtime.drain()
        self.assertEqual(len(self.runtime.rig), 2)

    def test_a_refused_description_keeps_the_daemons_message_and_no_rig(self):
        client = FakeClient([], capabilities=self.capable)
        self.runtime.client = client
        request_id = self.runtime.describe_rig()
        client._messages.append(
            {"Response": {"id": request_id, "result": {"Err": "this daemon has no skeleton 'x'"}}}
        )
        self.runtime.drain()
        self.assertIsNone(self.runtime.rig)
        self.assertEqual(self.runtime.last_error, "this daemon has no skeleton 'x'")

    def test_disconnecting_forgets_the_rig(self):
        client = FakeClient([], capabilities=self.capable)
        self.runtime.client = client
        request_id = self.runtime.describe_rig()
        client._messages.append(rig_reply(request_id, JOINTS))
        self.runtime.drain()
        self.assertTrue(self.runtime.rig_described)
        self.runtime.disconnect()
        self.assertIsNone(self.runtime.rig)
        self.assertEqual(self.runtime.groups, ())
        self.assertEqual(self.runtime.rig_line, "rig: not connected")

    def test_nothing_is_asked_for_without_a_connection(self):
        self.assertIsNone(self.runtime.describe_rig())
        self.assertEqual(self.runtime.rig_line, "rig: not connected")


if __name__ == "__main__":
    unittest.main()
