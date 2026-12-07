"""Tests for the bpy-free event dispatch the main-thread timer drives."""

from __future__ import annotations

import unittest

from mocap_blender import protocol
from mocap_blender.runtime import Runtime


class FakeClient:
    """Stands in for `DaemonClient`: a fixed list of messages plus recorded requests."""

    def __init__(self, messages):
        self._messages = list(messages)
        self.requests = []
        self.state = "connected"
        self.error = None
        self.welcome = None
        self.transport = "unix"
        self.closed = False

    def drain(self, limit=256):
        out, self._messages = self._messages[:limit], self._messages[limit:]
        return out

    def request(self, command):
        self.requests.append(command)
        return len(self.requests)

    def close(self):
        self.closed = True


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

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


if __name__ == "__main__":
    unittest.main()
