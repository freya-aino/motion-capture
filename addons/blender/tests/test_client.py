"""Client tests against a mock daemon that speaks the real byte format."""

from __future__ import annotations

import socket
import threading
import time
import unittest

from mocap_blender import client as client_mod
from mocap_blender import protocol, wire

from mock_daemon import SERVER_NAME, MockDaemon


class ClientCase(unittest.TestCase):
    """Starts a mock daemon and a client wired to it, and tears both down."""

    def daemon(self, **kwargs) -> MockDaemon:
        d = MockDaemon(**kwargs)
        self.addCleanup(d.stop)
        return d.start()

    def client(self, daemon: MockDaemon, **kwargs) -> client_mod.DaemonClient:
        c = client_mod.DaemonClient(
            socket_path=daemon.socket_path,
            tcp=daemon.address,
            **kwargs,
        )
        self.addCleanup(c.close)
        return c


class Handshake(ClientCase):
    def test_successful_handshake(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        welcome = c.wait_until_connected(timeout=5.0)
        self.assertEqual(welcome.protocol, (0, 2))
        self.assertEqual(welcome.server, SERVER_NAME)
        self.assertTrue(welcome.has("accepts_3d_only"))
        self.assertEqual(c.state, client_mod.State.CONNECTED)
        self.assertEqual(c.transport, "unix")
        # The daemon saw a well-formed Hello as the very first message.
        self.assertEqual(d.hello, protocol.hello("mocap-blender"))

    def test_hello_is_the_first_message_on_the_wire(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        self.assertEqual(protocol.variant_name(d.hello), "Hello")
        self.assertEqual(protocol.variant_payload(d.hello)["protocol"], [0, 2])

    def test_minor_version_difference_is_accepted(self):
        d = self.daemon(protocol_version=(0, 9))
        c = self.client(d)
        c.connect()
        welcome = c.wait_until_connected(timeout=5.0)
        self.assertEqual(welcome.protocol, (0, 9))

    def test_major_version_mismatch_is_refused_clearly(self):
        d = self.daemon(protocol_version=(1, 0))
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.ClientError):
            c.wait_until_connected(timeout=5.0)
        self.assertEqual(c.state, client_mod.State.FAILED)
        self.assertIn("1.0", c.error)
        self.assertIn("0.2", c.error)
        self.assertIn("update", c.error)

    def test_refusal_from_the_daemon_is_surfaced(self):
        reason = "protocol 99.0 is incompatible with the daemon's 0.2; update the client"
        d = self.daemon(refuse=reason)
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.VersionMismatch):
            c.wait_until_connected(timeout=5.0)
        self.assertIn(reason, c.error)

    def test_a_version_refusal_is_classified_by_kind_not_by_wording(self):
        # The discriminant decides, so a reworded reason must still be a VersionMismatch.
        d = self.daemon(refuse="go away", refuse_kind="IncompatibleVersion")
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.VersionMismatch):
            c.wait_until_connected(timeout=5.0)

    def test_a_non_version_refusal_is_not_a_version_mismatch(self):
        # Conversely, "incompatible" appearing in unrelated text must not be misread as one.
        d = self.daemon(refuse="incompatible nonsense", refuse_kind="ExpectedHello")
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.HandshakeError) as caught:
            c.wait_until_connected(timeout=5.0)
        self.assertNotIsInstance(caught.exception, client_mod.VersionMismatch)

    def test_every_known_cause_is_classified_without_reading_the_reason(self):
        # One wording for all of them, so only the discriminant can be doing the work.
        for kind in protocol.REFUSAL_KINDS:
            with self.subTest(kind=kind):
                d = self.daemon(refuse="refused", refuse_kind=kind)
                c = self.client(d)
                c.connect()
                want = (
                    client_mod.VersionMismatch
                    if kind == protocol.REFUSAL_INCOMPATIBLE_VERSION
                    else client_mod.HandshakeError
                )
                with self.assertRaises(want) as caught:
                    c.wait_until_connected(timeout=5.0)
                if kind != protocol.REFUSAL_INCOMPATIBLE_VERSION:
                    self.assertNotIsInstance(caught.exception, client_mod.VersionMismatch)

    def test_a_cause_this_addon_has_never_heard_of_is_still_a_refusal(self):
        # A newer daemon's cause reads as Other rather than breaking the handshake, which is what
        # makes adding one a minor change.
        d = self.daemon(refuse="too many connections", refuse_kind="RateLimited")
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.HandshakeError) as caught:
            c.wait_until_connected(timeout=5.0)
        self.assertNotIsInstance(caught.exception, client_mod.VersionMismatch)
        self.assertIn("too many connections", str(caught.exception))

    def test_a_refusal_from_a_daemon_without_the_kind_field_still_decodes(self):
        # An older daemon sends no `kind`; it must read as Other, not crash the handshake.
        d = self.daemon(refuse="some older daemon")
        d.refuse_kind = None
        c = self.client(d)
        c.connect()
        with self.assertRaises(client_mod.HandshakeError):
            c.wait_until_connected(timeout=5.0)

    def test_a_non_welcome_first_message_is_an_error(self):
        def handler(daemon, _message):
            pass

        d = MockDaemon(handler=handler)
        self.addCleanup(d.stop)
        # Replace the handshake answer with an Event.
        progress = {"Progress": {"job": 1, "done": 0, "total": 1}}
        d._answer_hello = lambda: d.send({"Event": progress})
        d.start()
        c = self.client(d)
        c.connect()
        with self.assertRaisesRegex(client_mod.ClientError, "Welcome"):
            c.wait_until_connected(timeout=5.0)

    def test_unreachable_daemon_fails_with_both_transports_named(self):
        c = client_mod.DaemonClient(
            socket_path="/nonexistent/mocap-does-not-exist.sock",
            tcp=("127.0.0.1", 1),
        )
        self.addCleanup(c.close)
        c.connect()
        with self.assertRaises(client_mod.ClientError):
            c.wait_until_connected(timeout=5.0)
        self.assertIn("unix socket", c.error)
        self.assertIn("tcp 127.0.0.1:1", c.error)

    def test_tcp_loopback_fallback(self):
        d = self.daemon(unix=False)
        c = client_mod.DaemonClient(socket_path=None, tcp=d.address)
        self.addCleanup(c.close)
        # socket_path=None still tries the default path first, which nothing is listening on.
        c.connect()
        c.wait_until_connected(timeout=5.0)
        self.assertEqual(c.transport, "tcp")


class Reassembly(ClientCase):
    def test_a_frame_split_across_recv_chunks_is_reassembled(self):
        """The daemon writes one byte at a time; the client must still see whole messages."""
        big = ["x" * 200] * 50

        def handler(daemon, message):
            if protocol.variant_name(message) == "Request":
                daemon.respond(protocol.variant_payload(message)["id"], {"Sessions": big})

        d = self.daemon(handler=handler, chunk_size=1)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=10.0)
        reply = c.call(protocol.Commands.list_sessions(), timeout=20.0)
        self.assertEqual(reply, {"Sessions": big})


class Failures(ClientCase):
    def test_a_server_that_closes_mid_message_surfaces_an_error(self):
        def handler(daemon, message):
            if protocol.variant_name(message) == "Request":
                framed = wire.encode_message(
                    {"Response": {"id": 1, "result": {"Ok": {"Status": {"server": "x" * 500}}}}}
                )
                daemon.send_bytes(framed[: len(framed) // 2])
                daemon.close_connection()

        d = self.daemon(handler=handler)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        pending = c.request_response(protocol.Commands.status())
        with self.assertRaises(client_mod.ClientError) as caught:
            pending.wait(timeout=5.0)
        self.assertIn("mid-message", str(caught.exception))
        self.assertEqual(c.state, client_mod.State.FAILED)

    def test_a_clean_close_is_reported_not_hung(self):
        def handler(daemon, _message):
            daemon.close_connection()

        d = self.daemon(handler=handler)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        pending = c.request_response(protocol.Commands.status())
        with self.assertRaises(client_mod.ClientError) as caught:
            pending.wait(timeout=5.0)
        self.assertIn("closed", str(caught.exception))

    def test_an_err_response_becomes_an_exception(self):
        def handler(daemon, message):
            daemon.respond_err(protocol.variant_payload(message)["id"], "no such session")

        d = self.daemon(handler=handler)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        with self.assertRaisesRegex(client_mod.ClientError, "no such session"):
            c.call(protocol.Commands.close_session(7), timeout=5.0)

    def test_a_silent_daemon_times_out_rather_than_hanging(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)
        c = client_mod.DaemonClient(socket_path=None, tcp=listener.getsockname())
        self.addCleanup(c.close)
        c.connect()
        started = time.monotonic()
        with self.assertRaises(client_mod.ClientError):
            c.wait_until_connected(timeout=1.0)
        self.assertLess(time.monotonic() - started, 10.0)


class CapabilityGating(ClientCase):
    """`ADD-8`: an additive command is sent only to a daemon whose handshake advertised it.

    The mock here is the right instrument for the gate, because the case under test is a daemon
    that does *not* advertise the capability -- the real `mocap serve` always does, so it cannot
    play that part. The other half, the command the real daemon actually answers, is
    `test_daemon_launch.py`'s `RealDaemon`.
    """

    #: A daemon predating the additive command: the real list without `describe_rig`.
    OLDER = ("frames", "poses", "engine", "governor", "takes", "bvh", "gltf", "bake")

    def connected(self, **kwargs):
        d = self.daemon(**kwargs)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        return d, c

    def test_supports_reads_the_handshakes_own_capability_list(self):
        _d, c = self.connected()
        self.assertTrue(c.supports(protocol.CAPABILITY_DESCRIBE_RIG))
        self.assertFalse(c.supports("teleportation"))

    def test_an_unadvertised_command_is_refused_locally_without_being_sent(self):
        d, c = self.connected(capabilities=self.OLDER)
        self.assertFalse(c.supports(protocol.CAPABILITY_DESCRIBE_RIG))
        self.assertIsNone(c.request_describe_rig())
        with self.assertRaises(client_mod.Unsupported):
            c.describe_rig()
        # Nothing reached the daemon: the point is not to lose the connection to it.
        time.sleep(0.2)
        self.assertEqual(d.received, [])
        self.assertTrue(c.connected)

    def test_before_the_handshake_lands_nothing_is_supported(self):
        d = self.daemon()
        c = self.client(d)
        self.assertFalse(c.supports(protocol.CAPABILITY_DESCRIBE_RIG))
        self.assertIsNone(c.request_describe_rig())

    def test_an_advertised_describe_rig_round_trips_into_a_rig_description(self):
        joints = [
            {"name": "pelvis", "group": "torso"},
            {"name": "hand_l", "group": "hand"},
            {"name": "tail", "group": "tail"},
        ]

        def handler(daemon, message):
            if protocol.variant_name(message) != "Request":
                return
            body = protocol.variant_payload(message)
            command = body["command"]
            self.assertEqual(protocol.variant_name(command), "DescribeRig")
            asked = protocol.variant_payload(command)
            daemon.respond(
                body["id"],
                {
                    "Rig": {
                        "skeleton_id": asked["skeleton_id"],
                        "joints": joints,
                        "face_set": "arkit52",
                    }
                },
            )

        _d, c = self.connected(handler=handler)
        rig = c.describe_rig("canonical55", session=3, timeout=5.0)
        self.assertEqual(rig.skeleton_id, "canonical55")
        self.assertEqual(rig.names, ("pelvis", "hand_l", "tail"))
        self.assertEqual(rig.groups, ("torso", "hand", protocol.JointGroup.OTHER))
        self.assertEqual(rig.face_set, "arkit52")

    def test_a_refusal_comes_back_as_the_daemons_own_message(self):
        def handler(daemon, message):
            if protocol.variant_name(message) != "Request":
                return
            daemon.respond_err(
                protocol.variant_payload(message)["id"], "this daemon has no skeleton 'x'"
            )

        _d, c = self.connected(handler=handler)
        with self.assertRaises(client_mod.ClientError) as caught:
            c.describe_rig("x", timeout=5.0)
        self.assertIn("no skeleton 'x'", str(caught.exception))

    def test_the_wrong_reply_is_not_read_as_a_rig(self):
        def handler(daemon, message):
            if protocol.variant_name(message) != "Request":
                return
            daemon.respond(protocol.variant_payload(message)["id"], "Ok")

        _d, c = self.connected(handler=handler)
        with self.assertRaises(client_mod.ClientError) as caught:
            c.describe_rig(timeout=5.0)
        self.assertIn("expected Reply::Rig", str(caught.exception))


class Queue(ClientCase):
    def test_draining_preserves_message_order(self):
        count = 200

        def handler(daemon, message):
            if protocol.variant_name(message) != "Request":
                return
            for index in range(count):
                daemon.event({"Progress": {"job": 1, "done": index, "total": count}})
            daemon.event({"JobFinished": {"job": 1, "outcome": "Cancelled"}})

        d = self.daemon(handler=handler, chunk_size=7)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        c.request(protocol.Commands.bake("a.take"))
        collected = []
        deadline = time.monotonic() + 15.0
        while len(collected) < count + 1 and time.monotonic() < deadline:
            collected.extend(c.drain())
        self.assertEqual(len(collected), count + 1)
        progress = [
            protocol.variant_payload(protocol.variant_payload(m))["done"]
            for m in collected[:-1]
        ]
        self.assertEqual(progress, list(range(count)))
        self.assertEqual(
            protocol.variant_name(protocol.variant_payload(collected[-1])), "JobFinished"
        )

    def test_awaited_responses_do_not_enter_the_event_queue(self):
        def handler(daemon, message):
            request_id = protocol.variant_payload(message)["id"]
            daemon.event({"SessionState": {"session": 1, "state": "Idle"}})
            daemon.respond(request_id, {"SessionCreated": {"session": 1}})

        d = self.daemon(handler=handler)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        reply = c.call(
            protocol.Commands.create_session(
                protocol.session_options("transfer", protocol.source_push())
            ),
            timeout=5.0,
        )
        self.assertEqual(reply, {"SessionCreated": {"session": 1}})
        events = c.drain()
        self.assertEqual(len(events), 1)
        self.assertEqual(protocol.variant_name(events[0]), "Event")

    def test_unawaited_responses_reach_the_queue(self):
        def handler(daemon, message):
            daemon.respond(protocol.variant_payload(message)["id"], "Ok")

        d = self.daemon(handler=handler)
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        request_id = c.request(protocol.Commands.status())
        message = c.wait_for(
            lambda m: protocol.variant_name(m) == "Response", timeout=5.0
        )
        body = protocol.variant_payload(message)
        self.assertEqual(body["id"], request_id)
        self.assertEqual(body["result"], {"Ok": "Ok"})

    def test_request_ids_increase(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        ids = [c.request(protocol.Commands.status()) for _ in range(5)]
        self.assertEqual(ids, [1, 2, 3, 4, 5])

    def test_sends_are_queued_in_order(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        for index in range(20):
            c.send(protocol.push_frame(1, {"frame_index": index}))
        deadline = time.monotonic() + 10.0
        while len(d.received) < 20 and time.monotonic() < deadline:
            time.sleep(0.01)
        indices = [
            protocol.variant_payload(m)["frame"]["frame_index"] for m in d.received
        ]
        self.assertEqual(indices, list(range(20)))


class Cancellation(ClientCase):
    def test_a_long_wait_stops_when_cancelled(self):
        d = self.daemon()  # answers the handshake, then stays silent
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        token = client_mod.CancelToken()
        threading.Timer(0.2, token.cancel).start()
        started = time.monotonic()
        with self.assertRaises(client_mod.Cancelled):
            c.wait_for(lambda _m: False, timeout=600.0, cancel=token)
        self.assertLess(time.monotonic() - started, 10.0)

    def test_a_pending_request_stops_when_cancelled(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        token = client_mod.CancelToken()
        pending = c.request_response(protocol.Commands.bake("a.take"))
        threading.Timer(0.2, token.cancel).start()
        started = time.monotonic()
        with self.assertRaises(client_mod.Cancelled):
            pending.wait(timeout=600.0, cancel=token)
        self.assertLess(time.monotonic() - started, 10.0)

    def test_connect_is_cancellable(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)
        c = client_mod.DaemonClient(socket_path=None, tcp=listener.getsockname())
        self.addCleanup(c.close)
        c.connect()
        token = client_mod.CancelToken()
        threading.Timer(0.2, token.cancel).start()
        started = time.monotonic()
        with self.assertRaises(client_mod.Cancelled):
            c.wait_until_connected(timeout=600.0, cancel=token)
        self.assertLess(time.monotonic() - started, 10.0)

    def test_cancel_token_basics(self):
        token = client_mod.CancelToken()
        self.assertFalse(token.cancelled)
        token.raise_if_cancelled()
        token.cancel()
        self.assertTrue(token.cancelled)
        with self.assertRaises(client_mod.Cancelled):
            token.raise_if_cancelled()
        self.assertTrue(token.wait(5.0))

    def test_close_releases_pending_requests(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        pending = c.request_response(protocol.Commands.status())
        c.close()
        with self.assertRaises(client_mod.ClientError):
            pending.wait(timeout=5.0)

    def test_close_is_idempotent(self):
        d = self.daemon()
        c = self.client(d)
        c.connect()
        c.wait_until_connected(timeout=5.0)
        c.close()
        c.close()
        self.assertIn(c.state, (client_mod.State.CLOSED, client_mod.State.FAILED))


class SocketPath(unittest.TestCase):
    def test_default_socket_path_matches_the_daemon_default(self):
        import os
        import tempfile

        saved = os.environ.get("XDG_RUNTIME_DIR")
        try:
            os.environ["XDG_RUNTIME_DIR"] = "/run/user/1234"
            self.assertEqual(client_mod.default_socket_path(), "/run/user/1234/mocap.sock")
            os.environ.pop("XDG_RUNTIME_DIR")
            self.assertEqual(
                client_mod.default_socket_path(),
                os.path.join(tempfile.gettempdir(), "mocap.sock"),
            )
        finally:
            if saved is None:
                os.environ.pop("XDG_RUNTIME_DIR", None)
            else:
                os.environ["XDG_RUNTIME_DIR"] = saved


if __name__ == "__main__":
    unittest.main()
