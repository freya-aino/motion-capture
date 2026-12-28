"""Launching the daemon as a subprocess, and every way that can go wrong.

The rule under test is the one `addons/blender/SPEC.md` states for `ADD-5`: **a daemon that does
not start comes back as a message, not as a hang.** Blender's UI is single-threaded, so every
wait here is bounded and every failure carries a reason.

`RealDaemon` runs the launch path against the **real** daemon: `CLI-5` landed `mocap serve`, so
an addon user sets `daemon_path` to the `mocap` binary and `daemon_args` to `serve`, and the
command the addon runs is `mocap serve --socket <path>`. That is what is launched here, and the
addon's own client then handshakes with it, so the handshake, the capability list and a session
are checked against the Rust side rather than against `tests/mock_daemon.py`. It **skips with a
reason** when the binary is not built (`blender_env.mocap_binary`, the same convention the
Blender tests use for a missing Blender); it never builds one.

The `Failures` class keeps the stand-in Python scripts, because those are about the *launcher*
rather than about any daemon: a path that is not there, a file that will not execute, a process
that exits with a message on stderr before it listens, and one that stays up and never binds.
A real binary cannot be made to do the last three on demand, so losing them to the real happy
path would lose the only coverage the "a daemon that does not start comes back as a message"
rule has.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path

import blender_env
import waiting
from mocap_blender import client as client_mod
from mocap_blender import calibration as calibration_mod
from mocap_blender import clip, daemon, proportions, protocol, rigmap
from mocap_blender import runtime as runtime_mod
from mocap_blender.runtime import Runtime

from mock_daemon import CAPABILITIES as MOCK_CAPABILITIES
from mock_daemon import SERVER_NAME as MOCK_SERVER_NAME

#: The built `mocap` binary, or the reason the real-daemon tests cannot run.
MOCAP_BIN, MOCAP_BIN_SKIP = blender_env.mocap_binary()

#: The rig the daemon ships, which its `DescribeRig` has to answer with (`ADD-8`).
CANONICAL_RIG = (
    Path(__file__).resolve().parents[3] / "crates" / "mocap-rig" / "data" / "canonical_rig.toml"
)

#: `daemon_args` an addon user configures: `mocap` is a multi-command binary (`CLI-5`).
SERVE = ["serve"]

#: A daemon that binds its socket after a moment and then stays up: the normal case.
GOOD = """\
import os, socket, sys, time
path = sys.argv[sys.argv.index("--socket") + 1]
time.sleep(float(os.environ.get("MOCAP_FAKE_DELAY", "0")))
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.bind(path)
s.listen(1)
sys.stderr.write("listening\\n")
sys.stderr.flush()
while True:
    time.sleep(0.05)
"""

#: A daemon that refuses its arguments, the way a real one would: a message and a non-zero exit.
EXITS = """\
import sys
sys.stderr.write("unrecognised argument: --socket\\n")
sys.exit(2)
"""

#: A daemon that starts, says nothing and never binds: the hang this module exists to prevent.
NEVER_BINDS = """\
import time
while True:
    time.sleep(0.05)
"""


def script(body: str) -> str:
    """Write `body` as an executable script and return its path."""
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".py", prefix="mocap-fake-daemon-", delete=False
    )
    with handle as f:
        f.write(f"#!{sys.executable}\n")
        f.write(body)
    os.chmod(handle.name, os.stat(handle.name).st_mode | stat.S_IXUSR)
    return handle.name


def socket_path() -> str:
    """A path in the temp dir that nothing has bound yet."""
    handle = tempfile.NamedTemporaryFile(prefix="mocap-fake-", suffix=".sock", delete=True)
    path = handle.name
    handle.close()
    return path


class Launch(unittest.TestCase):
    def setUp(self):
        self.socket = socket_path()
        self.addCleanup(lambda: os.path.exists(self.socket) and os.unlink(self.socket))

    def launch(self, body, **kwargs):
        path = script(body)
        self.addCleanup(os.unlink, path)
        process = daemon.launch(path, socket_path=self.socket, **kwargs)
        self.addCleanup(process.stop)
        return process

    def test_a_daemon_that_binds_its_socket_is_launched_and_stopped(self):
        process = self.launch(GOOD, timeout=30.0)
        self.assertTrue(process.running)
        self.assertTrue(os.path.exists(self.socket))
        # Readiness means *listening*, not merely started: a connect has to succeed.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(self.socket)
        self.assertIn(f"(pid {process.pid})", process.status_line())
        self.assertIsNotNone(process.stop())
        self.assertFalse(process.running)

    def test_the_socket_path_is_passed_the_way_the_cli_spells_it(self):
        process = self.launch(GOOD, args=["--verbose"], timeout=30.0)
        self.assertEqual(list(process.args), ["--verbose", "--socket", self.socket])

    def test_a_daemon_that_starts_slowly_is_waited_for(self):
        path = script(GOOD)
        self.addCleanup(os.unlink, path)
        os.environ["MOCAP_FAKE_DELAY"] = "0.4"
        self.addCleanup(os.environ.pop, "MOCAP_FAKE_DELAY", None)
        started = time.monotonic()
        process = daemon.launch(path, socket_path=self.socket, timeout=30.0)
        self.addCleanup(process.stop)
        self.assertGreater(time.monotonic() - started, 0.3)
        self.assertTrue(process.running)


class Failures(unittest.TestCase):
    """Each of these must raise with a reason; none of them may wait indefinitely."""

    def setUp(self):
        self.socket = socket_path()

    def test_no_path_configured(self):
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch("", socket_path=self.socket)
        self.assertIn("no daemon executable configured", str(caught.exception))

    def test_a_path_that_is_not_there(self):
        missing = os.path.join(tempfile.gettempdir(), "mocap-no-such-daemon")
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch(missing, socket_path=self.socket, timeout=1.0)
        self.assertIn("would not start", str(caught.exception))
        self.assertIn("mocap-no-such-daemon", str(caught.exception))

    def test_a_file_that_is_not_executable(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        with handle as f:
            f.write("not a daemon")
        self.addCleanup(os.unlink, handle.name)
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch(handle.name, socket_path=self.socket, timeout=1.0)
        self.assertIn("would not start", str(caught.exception))

    def test_a_daemon_that_exits_reports_its_code_and_its_stderr(self):
        path = script(EXITS)
        self.addCleanup(os.unlink, path)
        started = time.monotonic()
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch(path, socket_path=self.socket, timeout=30.0)
        message = str(caught.exception)
        self.assertIn("exited 2 before it started listening", message)
        # The daemon's own words, which is where an argument mistake is explained.
        self.assertIn("unrecognised argument: --socket", message)
        # It must not have waited out the timeout to notice.
        self.assertLess(time.monotonic() - started, 20.0)

    def test_a_daemon_that_never_listens_times_out_and_is_killed(self):
        path = script(NEVER_BINDS)
        self.addCleanup(os.unlink, path)
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch(path, socket_path=self.socket, timeout=0.5)
        self.assertIn("did not start listening within 0.5s", str(caught.exception))
        self.assertFalse(os.path.exists(self.socket))
        # Nothing is left behind: a wedged daemon would otherwise hold the socket path.
        if shutil.which("pgrep"):
            self.assertEqual(
                subprocess.run(
                    ["pgrep", "-f", os.path.basename(path)], capture_output=True, text=True
                ).returncode,
                1,
            )

    def test_a_launch_with_nothing_to_wait_on_is_refused(self):
        """Without a socket or a probe, "started" could not be told from "listening"."""
        with self.assertRaises(daemon.LaunchError) as caught:
            daemon.launch("/bin/true")
        self.assertIn("needs a socket path or a readiness check", str(caught.exception))


class TcpReadiness(unittest.TestCase):
    def test_a_loopback_connect_is_the_tcp_readiness_check(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)
        host, port = listener.getsockname()
        self.assertTrue(daemon.tcp_ready(host, port)())
        listener.close()
        self.assertFalse(daemon.tcp_ready(host, port)())


class RuntimeHandle(unittest.TestCase):
    """What the operators see: `runtime` owns the handle, and only one of them."""

    def setUp(self):
        self.runtime = Runtime()
        self.socket = socket_path()
        self.path = script(GOOD)
        self.addCleanup(os.unlink, self.path)
        self.addCleanup(self.runtime.stop_daemon)

    def test_the_runtime_keeps_the_handle_and_reports_it(self):
        self.assertEqual(self.runtime.daemon_line, "no daemon started by this addon")
        process = self.runtime.launch_daemon(
            self.path, socket_path=self.socket, timeout=30.0
        )
        self.assertIs(self.runtime.daemon, process)
        self.assertIn("daemon running", self.runtime.daemon_line)
        self.assertIsNotNone(self.runtime.stop_daemon())
        self.assertIsNone(self.runtime.daemon)
        self.assertEqual(self.runtime.daemon_line, "no daemon started by this addon")

    def test_a_second_launch_is_refused_rather_than_leaking_the_first(self):
        first = self.runtime.launch_daemon(self.path, socket_path=self.socket, timeout=30.0)
        with self.assertRaises(daemon.LaunchError) as caught:
            self.runtime.launch_daemon(self.path, socket_path=self.socket, timeout=30.0)
        self.assertIn(f"already running (pid {first.pid})", str(caught.exception))
        self.assertIs(self.runtime.daemon, first)

    def test_stopping_when_nothing_was_launched_is_not_an_error(self):
        """A daemon the addon attached to is not the addon's to kill."""
        self.assertIsNone(self.runtime.stop_daemon())

    def test_a_failed_launch_leaves_no_handle_behind(self):
        with self.assertRaises(daemon.LaunchError):
            self.runtime.launch_daemon("", socket_path=self.socket)
        self.assertIsNone(self.runtime.daemon)


# --------------------------------------------------------------------------------------
# The real daemon
# --------------------------------------------------------------------------------------


@unittest.skipIf(MOCAP_BIN is None, MOCAP_BIN_SKIP or "")
class RealDaemon(unittest.TestCase):
    """`mocap serve --socket <path>`: the command the addon actually runs, really run.

    What this covers that `mock_daemon.py` cannot: the daemon's own handshake, its own
    capability list, its own answers to a session's commands, and what its process does when
    the addon stops it.
    """

    def setUp(self):
        self.socket = socket_path()
        self.addCleanup(lambda: os.path.exists(self.socket) and os.unlink(self.socket))

    def serve(self, **kwargs) -> daemon.DaemonProcess:
        """Launch the real daemon the way the addon preferences describe it."""
        process = daemon.launch(
            MOCAP_BIN, args=SERVE, socket_path=self.socket, timeout=60.0, **kwargs
        )
        self.addCleanup(process.stop)
        return process

    def connected(self, timeout: float = 30.0) -> client_mod.DaemonClient:
        c = client_mod.DaemonClient(socket_path=self.socket, tcp=None)
        self.addCleanup(c.close)
        c.connect()
        c.wait_until_connected(timeout=timeout)
        self.assertTrue(c.connected, c.error)
        return c

    def toeless_session(self, c: client_mod.DaemonClient) -> int:
        """A session driving `RIG-5`'s toe-less character: 53 joints for a canonical 55.

        Built with `protocol.target_character`, which is the addon's own builder, so the three
        tests that need a 53-joint description also hold that builder's field set to what the
        real `TargetCharacter` -- `#[serde(deny_unknown_fields)]` -- actually accepts.
        """
        options = protocol.session_options(
            mode=protocol.Mode.LIVE,
            source=protocol.source_push(),
            target=protocol.target_character("toeless", drop=["toe_l", "toe_r"]),
        )
        return c.call(protocol.Commands.create_session(options), timeout=30.0)[
            "SessionCreated"
        ]["session"]

    # -- the launch ------------------------------------------------------------------

    def test_the_real_daemon_is_launched_by_the_command_an_addon_user_configures(self):
        process = self.serve()
        # `daemon_path` = the `mocap` binary, `daemon_args` = `serve`, socket appended.
        self.assertEqual(list(process.args), ["serve", "--socket", self.socket])
        self.assertTrue(process.running)
        self.assertTrue(os.path.exists(self.socket))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.connect(self.socket)
        self.assertIn(f"(pid {process.pid})", process.status_line())

    def test_the_real_daemon_serves_more_than_one_client_at_once(self):
        """The mock is one-connection; the real daemon is not, and the addon may reconnect."""
        self.serve()
        first, second = self.connected(), self.connected()
        self.assertEqual(first.call(protocol.Commands.status())["Status"]["sessions"], 0)
        self.assertTrue(second.connected, second.error)

    # -- the handshake ---------------------------------------------------------------

    def test_the_handshake_the_real_daemon_answers(self):
        self.serve()
        welcome = self.connected().welcome
        self.assertEqual(welcome.protocol[0], protocol.PROTOCOL_VERSION[0])
        self.assertTrue(welcome.server.startswith("mocap-daemon "), welcome.server)
        self.assertTrue(welcome.has("accepts_3d_only"))
        # Not an expectation of its own: the mock's `SERVER_NAME` is what `test_client.py`
        # asserts against, so this is where its drift from the daemon's would be caught.
        self.assertEqual(
            welcome.server, MOCK_SERVER_NAME, "mock_daemon.SERVER_NAME has drifted"
        )

    # -- the reduced bake (`ADD-3`) ---------------------------------------------------

    def rollout_take(self) -> str:
        """A real `.take`, made by the binary under test: `mocap rollout --clip walk`.

        The *only* recorded take this workspace can produce -- camera capture is external, so
        nothing here records one -- and it is what makes an end-to-end reduction measurable:
        71 frames of a procedural walk, which is smooth motion rather than the noise a random
        fixture would give, and so has a reduction worth asking for. It is the rollout's own
        proof of export and not a motion claim (`mocap rollout` says so itself).

        ~1.8 s to write, so it is made per test that needs it rather than cached across the
        suite, and it is bounded: a `rollout` that does not finish is a failure with its own
        stderr, not a hang.
        """
        path = os.path.join(
            tempfile.mkdtemp(prefix="mocap-rollout-"), "walk.take"
        )
        self.addCleanup(shutil.rmtree, os.path.dirname(path), ignore_errors=True)
        made = subprocess.run(
            [MOCAP_BIN, "rollout", "--clip", "walk", "--out", path],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(made.returncode, 0, made.stderr[-2000:])
        self.assertTrue(os.path.exists(path), made.stdout[-2000:])
        return path

    def drain_until(self, c, done, idle: float = 60.0) -> list:
        """Collect messages until `done(messages)`; the budget is on *silence*, not on the work.

        The rule `DMN-18` settled for the daemon's own socket tests, applied to this side of the
        socket -- see `waiting.until`, which is where it lives now that the real-daemon Blender
        session waits by it too. A bake is never legitimately silent, so silence is exactly the
        thing worth bounding, and the failure says which silence it found.
        """
        seen: list = []

        def poll():
            messages = c.drain()
            seen.extend(messages)
            return len(messages)

        try:
            waiting.until(
                poll,
                lambda: done(seen),
                idle=idle,
                what=lambda: f"{len(seen)} message(s) and then silence",
            )
        except waiting.Stalled as stalled:
            self.fail(str(stalled))
        return seen

    def test_the_real_daemon_reduces_a_bake_and_sends_the_key_set_before_the_poses(self):
        """`ADD-3` end to end: the addon asks, the real daemon reduces, the addon decodes it.

        This is what stands in for a golden byte vector of `Command::Bake`'s `reduce` and
        `Event::BakeKeys`, the same way `test_the_real_daemon_describes_its_own_rig` does for
        `DescribeRig`: both are checked by the decoder that has to live with them -- `ciborium`
        for the command, this package for the event -- rather than against a hex string.

        The key set itself is `mocap_retarget::clip::reduce`'s output, which is the whole point:
        the addon does not reduce and must not, because `reduce` is a fixed point and a second
        implementation would be a second answer. So what is asserted here is that the answer
        *is* a reduction (fewer keys than frames), that it is addressed in the numbering the
        poses carry, and that the poses stay dense so a client ignoring it still gets the take.
        """
        self.serve()
        c = self.connected()
        self.assertIn(protocol.CAPABILITY_BAKE_REDUCE, c.welcome.capabilities)
        take = self.rollout_take()
        job = c.call(
            protocol.Commands.bake(take, reduce=clip.reduce_options()), timeout=60.0
        )["JobStarted"]["job"]

        def finished(messages):
            return any(
                protocol.server_message_kind(m) == "Event"
                and protocol.variant_name(protocol.variant_payload(m)) == "JobFinished"
                for m in messages
            )

        events = [
            protocol.variant_payload(m)
            for m in self.drain_until(c, finished)
            if protocol.server_message_kind(m) == "Event"
        ]
        names = [protocol.variant_name(e) for e in events]
        outcome = protocol.variant_payload(events[names.index("JobFinished")])
        self.assertEqual(outcome["job"], job)
        self.assertEqual(
            protocol.variant_name(outcome["outcome"]),
            "Completed",
            protocol.variant_payload(outcome["outcome"]),
        )

        # The ordering a client's curve allocation depends on, asserted on arrival order: the
        # key set is *read* before the first pose, not merely sent before it.
        self.assertEqual(names.count("BakeKeys"), 1, names)
        self.assertLess(names.index("BakeKeys"), names.index("Pose"), names)

        keys = clip.bake_keys(protocol.variant_payload(events[names.index("BakeKeys")]))
        poses = [
            protocol.variant_payload(e)["frame"]
            for e in events
            if protocol.variant_name(e) == "Pose"
        ]
        delivered = [f["frame_index"] for f in poses]
        # Dense on the wire: the reduction is a key set, not a decimation of the stream.
        self.assertEqual(delivered, sorted(delivered))
        self.assertEqual(len(delivered), outcome["outcome"]["Completed"]["frames"])
        self.assertGreater(len(delivered), 1)

        # One entry per curve of the clip: the root plus every joint of the rig the daemon
        # described, and nothing this addon cannot place in a layer.
        rig = c.describe_rig(timeout=60.0)
        self.assertEqual(len(keys), 1 + len(rig))
        groups = rig.groups
        for curve in keys:
            self.assertIn(clip.layer_of(curve, groups), clip.LAYERS)
        # Every key names a frame that actually arrived, in the take's own numbering, and the
        # ends are keys -- the two properties the writer relies on to place a curve at all.
        for curve, frames in keys.items():
            self.assertTrue(frames <= set(delivered), f"{curve}: {sorted(frames)[:8]}")
            self.assertIn(delivered[0], frames, curve)
            self.assertIn(delivered[-1], frames, curve)

        # And it is a reduction rather than a formality. The figure is reported as the test's
        # own measurement rather than pinned: it is the canonical solver's output on this
        # rollout, and would move with either.
        total = sum(len(f) for f in keys.values())
        dense = len(keys) * len(delivered)
        sys.stderr.write(
            f"\nreduced bake of {len(delivered)} frames: {total} keys against {dense} dense "
            f"({100.0 * total / dense:.1f}%)\n"
        )
        self.assertLess(total * 2, dense, f"{total} of {dense} is not a reduction")

    def test_the_real_capability_list_is_the_mocks(self):
        """The mock's list and the daemon's `CAPABILITIES`, held equal in both directions.

        `describe_rig` is `DMN-13`'s additive command. `ADD-7` found it advertised here and
        absent from the mock, which is how it was discovered that the addon had no constructor
        for it; `ADD-8` added both, so the two lists are now equal and this test is what keeps
        them so -- a capability added on either side fails here until the other follows.
        """
        self.serve()
        advertised = set(self.connected().welcome.capabilities)
        self.assertEqual(advertised, set(MOCK_CAPABILITIES))
        self.assertIn(protocol.CAPABILITY_DESCRIBE_RIG, advertised)
        self.assertTrue(
            hasattr(protocol.Commands, "describe_rig"),
            "the capability is advertised, so the addon must have a constructor for it",
        )

    # -- the rig it describes (`ADD-8`) ----------------------------------------------

    def test_the_real_daemon_describes_its_own_rig(self):
        """`Command::DescribeRig` -> `Reply::Rig`, decoded by `ciborium` into the real enum.

        This is what stands in for a golden byte vector: the command is checked by the consumer
        that has to decode it, and the joint groups the addon's layer partition reads are this
        answer rather than a copy of the rig (`ADD-8`).
        """
        self.serve()
        rig = self.connected().describe_rig(timeout=30.0)
        self.assertEqual(rig.skeleton_id, protocol.CANONICAL_SKELETON)
        self.assertEqual(rig.face_set, "arkit52")
        # Topology order: index `i` is `pose.rotations[i]` and `Curve::Bone(i)`.
        self.assertEqual(rig.names[:4], ("pelvis", "spine", "chest", "upper_chest"))
        self.assertEqual(rig.names[-1], "toe_r")
        self.assertEqual(len(rig), 55)
        # Every joint is in a group this addon can place in a layer.
        self.assertEqual(rig.unplaceable, ())
        self.assertEqual(rig.groups[0], protocol.JointGroup.TORSO)
        self.assertEqual(rig.groups[rig.names.index("hand_l")], protocol.JointGroup.HAND)

    def test_the_description_matches_the_rig_the_daemon_ships(self):
        """Name for name against `crates/mocap-rig/data/canonical_rig.toml`.

        Not a second mirror: it is the check that the answer the addon now depends on is the
        rig in the repository, which is what makes deleting the addon's copy safe.
        """
        with open(CANONICAL_RIG, "rb") as f:
            bones = tomllib.load(f)["bone"]
        self.serve()
        rig = self.connected().describe_rig(timeout=30.0)
        self.assertEqual(rig.joints, tuple((b["name"], b["group"]) for b in bones))

    def test_an_omitted_session_and_an_explicit_null_are_the_same_question(self):
        """`#[serde(default)] Option<SessionId>`: the addon sends the null, so both are run
        against the real decoder and asserted to answer identically."""
        self.serve()
        c = self.connected()
        with_null = c.call(
            protocol.Commands.describe_rig(protocol.CANONICAL_SKELETON), timeout=30.0
        )
        self.assertIsNone(
            protocol.Commands.describe_rig(protocol.CANONICAL_SKELETON)["DescribeRig"]["session"]
        )
        omitted = c.call(
            {"DescribeRig": {"skeleton_id": protocol.CANONICAL_SKELETON}}, timeout=30.0
        )
        self.assertEqual(with_null, omitted)
        self.assertEqual(protocol.variant_name(with_null), "Rig")

    def test_a_skeleton_the_daemon_does_not_hold_is_refused(self):
        """The safety property `CORE-11` kept: refused, not answered about the wrong rig."""
        self.serve()
        c = self.connected()
        with self.assertRaises(client_mod.ClientError) as caught:
            c.describe_rig("not-a-skeleton", timeout=30.0)
        self.assertIn("no skeleton 'not-a-skeleton'", str(caught.exception))
        # Refusing is not dropping the connection: the client is still usable.
        self.assertTrue(c.connected)
        self.assertEqual(len(c.describe_rig(timeout=30.0)), 55)

    def test_a_session_driving_its_own_character_is_described_by_that_character(self):
        """`CORE-11` and the toe-less case `ADD-8` asks for, against the real daemon.

        `SessionOptions::target` is how a session names a character of its own, and a character
        that drops `toe_l`/`toe_r` is `RIG-5`'s toe-less profile reached through the protocol:
        53 joints for a rig whose canonical form has 55. What is under test here is the
        *description*; the sending is `a_fit_the_addon_computed...` below, which is where
        `protocol.target_character` is the thing being checked rather than the vehicle.
        """
        self.serve()
        c = self.connected()
        session = self.toeless_session(c)

        rig = c.describe_rig("toeless", session=session, timeout=30.0)
        self.assertEqual(rig.skeleton_id, "toeless")
        self.assertEqual(len(rig), 53)
        self.assertNotIn("toe_l", rig.names)
        self.assertNotIn("toe_r", rig.names)
        self.assertEqual(rig.names[-1], "foot_r")
        self.assertEqual(rig.unplaceable, ())
        # The layer partition over the rig the session actually drives.
        layers = clip.layers(len(rig), face_len=52, groups=rig.groups)
        self.assertEqual(len(layers[clip.HANDS]), 32)
        self.assertEqual(len(layers[clip.BODY]), 19)
        self.assertEqual(sum(len(v) for v in layers.values()), 1 + 53 + 52)

        # The daemon's own rig is still the 55-joint one: the session's character is the
        # session's, and asking without the field does not see it.
        self.assertEqual(len(c.describe_rig(timeout=30.0)), 55)

    def test_the_echoed_skeleton_id_does_not_identify_the_rig_that_answered(self):
        """Measured, and it is why `runtime` keys a description by the request it answers.

        `describe_rig` accepts two spellings -- the topology id and the rig's own name -- and
        checks them against *whichever rig the session resolved to*. So a session driving a
        53-joint character answers `canonical55`, a name whose own topology has 55 joints, with
        53 joints and echoes the id back unchanged. The echo is therefore not an identifier,
        and `len(rig)` is the only honest joint count. Reported against `mocap-daemon`.
        """
        self.serve()
        c = self.connected()
        session = self.toeless_session(c)
        rig = c.describe_rig(protocol.CANONICAL_SKELETON, session=session, timeout=30.0)
        self.assertEqual(rig.skeleton_id, protocol.CANONICAL_SKELETON)
        self.assertEqual(len(rig), 53, "the id says 55; the answer is the session's character")

    def test_the_bone_map_follows_the_rig_the_session_described(self):
        """`ADD-9`, on the real toe-less description: 53 joints, and 53 indices.

        The armature here is a character that still has toe bones -- the canonical names, as a
        rig that spells them canonically would -- while the session it is to be streamed into
        drives a 53-joint character. So the toes are bones this rig has no joint for, and the
        joints after `foot_l` have moved: pose index 50 is `thigh_r` here and `toe_l` in the
        55-joint list. `rigmap` is handed the description rather than the name list, and the
        fallback's answer is asserted alongside it to show what the shift would have cost.

        No count here comes from `skeleton_id`: the id asked about is the canonical one and the
        answer has 53 joints, which is the sibling test above
        (`test_the_echoed_skeleton_id_does_not_identify_the_rig_that_answered`).
        """
        self.serve()
        c = self.connected()
        session = self.toeless_session(c)
        rig = c.describe_rig(protocol.CANONICAL_SKELETON, session=session, timeout=30.0)
        self.assertEqual(len(rig), 53)

        bones = list(rigmap.CANONICAL_NAMES)
        mapping = rigmap.map_bones(bones, rig=rig)
        self.assertEqual(len(mapping.by_index), 53)
        self.assertEqual([joint for joint, _b, _s in mapping.rows()], list(rig.names))
        self.assertEqual(mapping.by_index[50], "thigh_r")
        self.assertEqual(mapping.by_index[rig.names.index("thigh_r")], "thigh_r")
        self.assertEqual(sorted(mapping.unmatched), ["toe_l", "toe_r"])
        self.assertEqual(mapping.report(), "53/53 joints mapped, 2 unused bone(s)")

        # The name list, asked the same question: 55 indices, and the pose this session writes
        # at index 50 -- its `thigh_r` -- would be applied to a toe bone.
        fallback = rigmap.map_bones(bones)
        self.assertEqual(len(fallback.by_index), 55)
        self.assertEqual(fallback.by_index[50], "toe_l")

    # -- the proportion fit (`ADD-2`, `CORE-12`) -------------------------------------

    def test_the_real_daemon_describes_rest_geometry_a_fit_can_use(self):
        """`CORE-12`: head, tail and parent per joint, read off the real `mocap serve`.

        The three properties a fit rests on, measured on the rig the daemon ships rather than on
        a fixture: every joint has geometry, a bone's length is its own head-to-tail span, and
        the chain is walkable by `parent` -- with the gap that is the reason head *and* tail
        travel. The 12 cm pelvis-to-thigh step `CORE-12` names is this rig's own number.
        """
        self.serve()
        rig = self.connected().describe_rig(timeout=30.0)
        self.assertTrue(rig.has_rest_geometry(), rig.summary())
        self.assertEqual(len(rig.rest), 55)
        self.assertIsNone(rig.parent_name(rig.names.index("pelvis")), "the root")
        thigh = rig.names.index("thigh_l")
        shin = rig.names.index("shin_l")
        self.assertEqual(rig.parent_name(shin), "thigh_l")
        self.assertEqual(rig.parent_name(thigh), "pelvis")
        # The knee is one point, so a chain length is a sum of its bones' own lengths.
        knee = sum(
            (a - b) ** 2 for a, b in zip(rig.bone(thigh).tail, rig.bone(shin).head)
        ) ** 0.5
        self.assertLess(knee, 1e-5, f"the knee is {knee} m apart")
        # And the step above the thigh is *not* a bone length: pelvis tail to thigh head is a
        # gap, which is why a length inferred from neighbouring heads would be wrong here.
        pelvis = rig.names.index("pelvis")
        gap = sum(
            (a - b) ** 2 for a, b in zip(rig.bone(pelvis).tail, rig.bone(thigh).head)
        ) ** 0.5
        self.assertGreater(gap, 0.0)
        self.assertNotAlmostEqual(gap, rig.bone(thigh).length(), places=2)

    def test_a_fit_the_addon_computed_is_applied_by_the_real_daemon(self):
        """`ADD-2`'s own loop, end to end: describe, fit, send, describe again (`CORE-12`).

        The Python counterpart of
        `crates/mocap-daemon/tests/protocol.rs::a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else`,
        and the same number comes back: 1.25x legs, recovered from the second description's own
        geometry. Nothing here holds a copy of the rig -- the "character" is measured as the
        first description with its leg bones 1.25x longer, under bone names of its own, so the
        fit is keyed by the *described* joint names and never by a canonical spelling.

        What this proves that `test_proportions.py` cannot: that the ratios the addon computes
        are the ratios the daemon applies, through `ciborium` into the real
        `TargetProportions` and out through `mocap_retarget::target::build`. It also closes the
        other half of the loop -- `protocol.session_options`' `target` is a real route for the
        answer, and `SessionInfo.target` is the daemon saying what it understood.
        """
        self.serve()
        c = self.connected()
        canonical = c.describe_rig(timeout=30.0)
        self.assertTrue(canonical.has_rest_geometry(), canonical.summary())

        def chain(rig, group):
            """A group's summed bone lengths, which is what a group ratio is a ratio of."""
            return sum(
                rig.bone(i).length() for i, g in enumerate(rig.groups) if g == group
            )

        bones = {name: f"Bone.{index:03d}" for index, name in enumerate(canonical.names)}
        lengths = {
            bones[name]: canonical.bone(index).length()
            * (1.25 if canonical.groups[index] == protocol.JointGroup.LEG else 1.0)
            for index, name in enumerate(canonical.names)
        }
        fit = proportions.fit(canonical, bones, lengths, character="longshanks")
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertAlmostEqual(fit.group[protocol.JointGroup.LEG], 1.25, places=5)
        self.assertAlmostEqual(fit.group[protocol.JointGroup.ARM], 1.0, places=5)
        self.assertEqual(fit.declined, (), fit.report())

        options = protocol.session_options(
            mode=protocol.Mode.LIVE, source=protocol.source_push(), target=fit.target()
        )
        session = c.call(protocol.Commands.create_session(options), timeout=30.0)[
            "SessionCreated"
        ]["session"]
        # The daemon says what it understood, which is how "I sent a target and the session has
        # none" is readable rather than silent.
        listed = c.call(protocol.Commands.list_sessions())["Sessions"]
        self.assertEqual([s["target"] for s in listed], ["longshanks"])

        theirs = c.describe_rig("longshanks", session=session, timeout=30.0)
        self.assertTrue(theirs.has_rest_geometry(), theirs.summary())
        ours = chain(canonical, protocol.JointGroup.LEG)
        self.assertGreater(ours, 0.0, "the canonical leg chain has a length")
        measured = chain(theirs, protocol.JointGroup.LEG) / ours
        self.assertAlmostEqual(measured, 1.25, places=4, msg=f"legs came back {measured}x")
        # A per-group fit moves the groups it named and no others: the arms are untouched, and
        # `scale` being left at the identity is what makes that true.
        self.assertAlmostEqual(
            chain(theirs, protocol.JointGroup.ARM) / chain(canonical, protocol.JointGroup.ARM),
            1.0,
            places=5,
        )
        self.assertEqual(fit.proportions()["scale"], 1.0)

    def test_a_proportion_group_the_rig_does_not_have_is_refused_rather_than_ignored(self):
        """Why `JointGroup.PROPORTION` leaves `other` out: it is a refusal, not a weaker fit.

        `mocap_retarget::target::proportions` looks every key up in the rig's own `Group`, which
        has no catch-all, so a ratio keyed by `other` fails the session with a reason. The
        addon's fit therefore never produces one -- `test_proportions.py` asserts that -- and
        this is the daemon confirming what it would have cost.
        """
        self.serve()
        c = self.connected()
        options = protocol.session_options(
            mode=protocol.Mode.LIVE,
            source=protocol.source_push(),
            target=protocol.target_character(
                "impossible",
                protocol.target_proportions(group={protocol.JointGroup.OTHER: 1.25}),
            ),
        )
        with self.assertRaises(client_mod.ClientError) as caught:
            c.call(protocol.Commands.create_session(options), timeout=30.0)
        self.assertIn("not a bone group of this rig", str(caught.exception))
        self.assertTrue(c.connected, "a refused session is not a dropped connection")

    # -- the scene camera as `Style::view` (`ADD-11`) --------------------------------

    def test_the_real_daemon_takes_the_scene_cameras_geometry_as_a_style(self):
        """`ADD-11`: `Style::view` decoded by `ciborium` into the real `Style`, and accepted.

        The geometry is what `operators.scene_camera_view` builds from a Blender camera -- the
        headless UI session measures that conversion against a real `bpy` camera -- and this is
        the other end: the real `Command::SetStyle` carrying it, answered `Ok`. Both spellings
        are run, geometry and name, because `DMN-14`'s rule is about a daemon holding both.

        **What this does not assert is that the staging differs**, and the reason is not effort:
        nothing in this workspace pushes frames (camera capture is external), so a Push session
        produces no poses to compare. That difference is measured on the daemon's own side, by
        `mocap_daemon::stages`' `a_session_carrying_only_camera_geometry_stages` and
        `the_geometry_wins_over_a_name_pointing_at_a_different_camera`.
        """
        self.serve()
        c = self.connected()
        session = c.call(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=protocol.Mode.LIVE, source=protocol.source_push()
                )
            ),
            timeout=30.0,
        )["SessionCreated"]["session"]
        view = protocol.camera_view((0.0, 1.5, 4.0), (0.0, 1.5, 3.0), 50.0, 36.0)
        geometry = protocol.style(0.5, view=view)
        self.assertEqual(
            c.call(protocol.Commands.set_style(session, geometry), timeout=30.0), "Ok"
        )
        # The name alone, which is what this client sent before `ADD-11`, still decodes.
        self.assertEqual(
            c.call(
                protocol.Commands.set_style(session, protocol.style(0.5, camera="front")),
                timeout=30.0,
            ),
            "Ok",
        )
        # And the daemon still validates what it validates, with the view present: the refusal
        # is about `s`, so a view is not a way past the range check.
        with self.assertRaises(client_mod.ClientError) as caught:
            c.call(
                protocol.Commands.set_style(session, protocol.style(2.0, view=view)),
                timeout=30.0,
            )
        self.assertIn("outside [0, 1]", str(caught.exception))
        self.assertTrue(c.connected)

    def test_a_session_staged_by_the_scene_camera_differs_from_one_staged_by_the_calibration(
        self,
    ):
        """`ADD-11`'s criterion, measured on poses the real daemon produced.

        Three sessions, the same eight pushed frames, three styles: the scene camera's
        **geometry**, a *name* resolved against a pushed calibration, and neither. All three
        answers differ, which is three facts and not one:

        * geometry against nothing -- the staging operator fires with **no calibration anywhere**,
          which is the case `DMN-6` left inert and `CORE-6` exists for;
        * name against nothing -- the calibration route still works, so the comparison below is
          between two staged sessions rather than against a route that was never live;
        * geometry against the name -- the two cameras are in different places, so the styling
          is different, which is what makes `Style::view` worth sending.

        The frames are pushed **one at a time, each waited for**, and the reason is not politeness:
        the style stack keeps a history window per track, so a session that dropped a frame under
        load would be styled from a different window and the comparison would be between two
        different inputs. A drop here would be read as a staging difference, which is the one way
        this test could lie. Pushing the next frame only once the previous pose has arrived makes
        the three sessions see the same eight frames; `tests/waiting.py` is the wait, so what is
        bounded is a stretch of silence and not the work (`DMN-18`).

        Camera input is external to this workspace, so these frames are synthetic: the rig's own
        rest heads with a per-joint offset, which is enough for the styling to have something to
        move. What is under test is the staging, not the solve.
        """
        self.serve()
        c = self.connected()
        rig = c.describe_rig(timeout=30.0)
        self.assertTrue(rig.has_rest_geometry())
        joints = [
            {
                "joint_id": index,
                "position": [
                    rig.bone(index).head[0],
                    rig.bone(index).head[1],
                    rig.bone(index).head[2] + 0.2 * math.sin(index),
                ],
                "rotation": None,
                "confidence": 1.0,
            }
            for index in range(len(rig))
        ]
        frames = 8

        def poses(style, calibration):
            """Drive one session and return `{frame_index: rotations}` for every pushed frame."""
            session = c.call(
                protocol.Commands.create_session(
                    protocol.session_options(
                        mode=protocol.Mode.LIVE, source=protocol.source_push()
                    )
                ),
                timeout=30.0,
            )["SessionCreated"]["session"]
            self.assertEqual(c.call(protocol.Commands.subscribe(session, ["Poses"])), "Ok")
            if calibration is not None:
                c.send(protocol.push_calibration(session, calibration))
            self.assertEqual(c.call(protocol.Commands.set_style(session, style)), "Ok")
            self.assertEqual(c.call(protocol.Commands.start_capture(session)), "Ok")
            out: dict[int, list] = {}

            def drained():
                messages = c.drain()
                for message in messages:
                    if protocol.server_message_kind(message) != "Event":
                        continue
                    event = protocol.variant_payload(message)
                    if protocol.variant_name(event) != "Pose":
                        continue
                    frame = protocol.variant_payload(event)["frame"]
                    out[frame["frame_index"]] = frame["pose"]["rotations"]
                return bool(messages)

            for index in range(frames):
                c.push_frame(
                    session,
                    {
                        "session_id": "staging",
                        "frame_index": index,
                        "timestamp": index / 30.0,
                        "quality": 1.0,
                        "subjects": [
                            {
                                "track_id": 1,
                                "body": {
                                    "skeleton_id": protocol.CANONICAL_SKELETON,
                                    "space": "world",
                                    "joints": joints,
                                },
                            }
                        ],
                    },
                )
                waiting.until(
                    drained,
                    lambda index=index: index in out,
                    what=lambda index=index: f"the pose for pushed frame {index}",
                )
            self.assertEqual(c.call(protocol.Commands.close_session(session)), "Ok")
            self.assertEqual(sorted(out), list(range(frames)), "a frame was dropped")
            return out

        # A camera off to the side of the subject, looking at it: nothing like the scene camera
        # below, so the preference is measured against a name that really does resolve.
        side = {
            "cameras": [
                {
                    "camera_id": "front",
                    "world_from_camera": {
                        "position": [4.0, 1.3, 0.0],
                        # Camera axes are +Z forward, so this is -X: facing the subject.
                        "rotation": [0.0, -0.7071068, 0.0, 0.7071068],
                    },
                    "pinhole": {
                        "fx": 1200.0,
                        "fy": 1200.0,
                        "cx": 640.0,
                        "cy": 360.0,
                        "width": 1280,
                        "height": 720,
                    },
                }
            ]
        }
        calibration = calibration_mod.parse(side)
        self.assertEqual(calibration_mod.stageable(calibration), ["front"])
        scene = protocol.camera_view((0.0, 1.3, 4.0), (0.0, 1.3, 0.0), 50.0, 36.0)

        geometry = poses(protocol.style(1.0, view=scene), None)
        named = poses(protocol.style(1.0, camera="front"), calibration)
        blind = poses(protocol.style(1.0), None)

        def apart(a, b) -> float:
            return max(
                abs(x - y)
                for index in range(frames)
                for qa, qb in zip(a[index], b[index])
                for x, y in zip(qa, qb)
            )

        self.assertGreater(
            apart(geometry, blind),
            1e-4,
            "the scene camera's geometry staged nothing with no calibration anywhere",
        )
        self.assertGreater(
            apart(named, blind), 1e-4, "the calibration route did not stage, so there is "
            "nothing to compare the geometry with"
        )
        self.assertGreater(
            apart(geometry, named),
            1e-4,
            "a session staged by the scene camera is indistinguishable from one staged by the "
            "calibration, so Style::view bought nothing",
        )

    def test_a_session_the_daemon_does_not_have_is_refused(self):
        self.serve()
        c = self.connected()
        with self.assertRaises(client_mod.ClientError) as caught:
            c.describe_rig(protocol.CANONICAL_SKELETON, session=999, timeout=30.0)
        self.assertIn("no session 999", str(caught.exception))

    def test_the_addon_asks_the_real_daemon_for_the_rig_on_its_own(self):
        """End to end through `Runtime`'s pump: connect, drain, and the groups are there.

        Nothing in this test sends `DescribeRig`; the addon does, because the handshake
        advertised it, and the answer is what `runtime.groups` then holds.
        """
        self.serve()
        rt = runtime_mod.Runtime()
        self.addCleanup(rt.disconnect)
        rt.connect(socket_path=self.socket)
        rt.client.wait_until_connected(timeout=30.0)
        deadline = time.monotonic() + 30.0
        while not rt.rig_described and time.monotonic() < deadline:
            rt.drain()
        self.assertTrue(rt.rig_described, rt.rig_line)
        self.assertEqual(len(rt.groups), 55)
        self.assertEqual(rt.rig_session, None, "the first ask is about the daemon's own rig")
        self.assertIn("55 joints", rt.rig_line)

    # -- the Physical Body (`ADD-2`) ---------------------------------------------------

    def body_runtime(self, align) -> tuple:
        """A `Runtime` on the real daemon with a capturing Push session; `(runtime, rig, pump)`.

        `align` is `SessionOptions::align` as `protocol.align_request` builds it, or `None`.
        Everything goes through `Runtime`'s own dispatch, because what is under test is what
        the addon keeps of the daemon's answers and not a decoder called by hand.
        """
        self.serve()
        rt = runtime_mod.Runtime()
        self.addCleanup(rt.disconnect)
        rt.connect(socket_path=self.socket)
        rt.client.wait_until_connected(timeout=30.0)

        def pump(done, what):
            try:
                waiting.until(rt.drain, done, what=what)
            except waiting.Stalled as stalled:
                self.fail(str(stalled))

        pump(lambda: rt.rig_described, "the daemon's own rig")
        rig = rt.rig
        rt.client.request(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=protocol.Mode.LIVE, source=protocol.source_push(), align=align
                )
            )
        )
        pump(lambda: rt.session is not None, "the session")
        rt.client.request(protocol.Commands.start_capture(rt.session))
        return rt, rig, pump

    def standing_frame(self, rig, index: int) -> dict:
        """The rig's own rest heads as frame `index`: a performer standing still.

        Camera input is external to this workspace, so the frame is synthetic, as
        `test_a_session_staged_by_the_scene_camera_...`'s are.
        """
        return {
            "session_id": "body",
            "frame_index": index,
            "timestamp": index / 30.0,
            "quality": 1.0,
            "subjects": [
                {
                    "track_id": 1,
                    "body": {
                        "skeleton_id": protocol.CANONICAL_SKELETON,
                        "space": "world",
                        "joints": [
                            {
                                "joint_id": joint,
                                "position": list(rig.bone(joint).head),
                                "rotation": None,
                                "confidence": 1.0,
                            }
                            for joint in range(len(rig))
                        ],
                    },
                }
            ],
        }

    def test_the_real_daemon_streams_the_body_its_alignment_simulates(self):
        """End to end: an aligned session, `Subscribe` naming `Body`, and a body the addon
        can draw -- every link in a shape this addon reads, out of the real daemon's bytes.

        The kinematic stand-in, which every daemon has (`align_rapier` is the solver's and
        this suite's daemon is built without it). So what arrives is the body *following* the
        reference, which is all the stand-in does; that the solver's body does something else
        is `crates/mocap-daemon/tests/protocol.rs`'s, with the `rapier` feature.
        """
        from mocap_blender.ui import overlay

        rt, rig, pump = self.body_runtime(
            protocol.align_request(protocol.AlignSimulator.KINEMATIC)
        )
        self.assertTrue(rt.client.supports(protocol.CAPABILITY_BODY_STREAM))
        self.assertIsNotNone(rt.subscribe(["Poses", "Body"]))
        poses = []
        for index in range(3):
            rt.client.push_frame(rt.session, self.standing_frame(rig, index))
            try:
                waiting.until(
                    lambda: rt.drain(apply_pose=lambda _source, frame: poses.append(frame)),
                    lambda index=index: (
                        1 in rt.bodies and rt.bodies[1].frame_index == index
                    ),
                    what=lambda index=index: f"the body for pushed frame {index}",
                )
            except waiting.Stalled as stalled:
                self.fail(str(stalled))
        self.assertIsNone(rt.body_refusal)
        self.assertEqual(sorted(rt.bodies), [1])
        body = rt.bodies[1]
        # Every link the daemon sent is one this addon reads: nothing was counted and skipped.
        self.assertEqual(body.unreadable, 0, body.summary())
        kinds = [shape.kind for shape in body.links]
        self.assertEqual(set(kinds), set(protocol.BodyShape.KINDS))
        self.assertEqual(
            (len(body.links), len(body.pads)),
            (52, 2),
            "the canonical body: one link per joint it simulates, and a heel pad a foot",
        )
        # And it is where the performer is: the rest pose stands about 1.7 m tall on the
        # ground, so the wireframe's vertices are inside a box around a standing person.
        segments, colours = overlay.body_segments(body)
        self.assertEqual(len(segments), len(colours))
        heights = [vertex[1] for segment in segments for vertex in segment]
        self.assertGreater(max(heights), 1.5, "the head is not where a standing head is")
        self.assertLess(max(heights), 2.2)
        self.assertGreater(min(heights), -0.2, "the body is under the floor")
        self.assertLess(min(heights), 0.2, "the body is not standing on anything")
        # The body does not replace the pose stream: both were subscribed, both arrived.
        self.assertTrue(poses, "the pose stream stopped when the body was subscribed")

    def test_a_session_that_does_not_align_refuses_the_body_and_keeps_its_other_streams(self):
        """`DEC-41`: the body exists only while alignment refines a reference, so a session
        that does not align has none, and the daemon says so by name.

        The refusal is the daemon's and `Runtime` keeps its words. What it costs is asserted
        too: the daemon refuses the whole `Subscribe`, so `Runtime` asks again for the streams
        named beside the body -- and a pose for a frame pushed afterwards shows they flow.
        """
        rt, rig, pump = self.body_runtime(None)
        self.assertIsNotNone(rt.subscribe(["Poses", "Body"]))
        pump(lambda: rt.body_refusal is not None, "the refusal")
        self.assertIn("does not align", rt.body_refusal)
        self.assertIn("Physical Body", rt.body_refusal)
        self.assertIn(f"session {rt.session}", rt.body_refusal)
        self.assertEqual(rt.last_error, rt.body_refusal)
        poses = []
        rt.client.push_frame(rt.session, self.standing_frame(rig, 0))
        try:
            waiting.until(
                lambda: rt.drain(apply_pose=lambda _source, frame: poses.append(frame)),
                lambda: poses,
                what="a pose from the subscription that was asked for again",
            )
        except waiting.Stalled as stalled:
            self.fail(str(stalled))
        self.assertEqual(rt.bodies, {})

    # -- a session -------------------------------------------------------------------

    def test_a_session_runs_through_the_real_daemon_and_closes(self):
        """Create, subscribe, capture, close — against the daemon's own session table.

        No frames: camera capture is external to this workspace, so a Push session sits idle
        (`crates/mocap-cli/SPEC.md`, "Where the daemon comes from"). The counters saying zero
        *is* the assertion.
        """
        self.serve()
        c = self.connected()
        created = c.call(
            protocol.Commands.create_session(
                protocol.session_options(
                    mode=protocol.Mode.LIVE, source=protocol.source_push()
                )
            )
        )
        session = created["SessionCreated"]["session"]
        self.assertEqual(c.call(protocol.Commands.subscribe(session, ["Poses"])), "Ok")
        self.assertEqual(c.call(protocol.Commands.start_capture(session)), "Ok")
        listed = c.call(protocol.Commands.list_sessions())["Sessions"]
        self.assertEqual(len(listed), 1, listed)
        self.assertEqual(listed[0]["session"], session)
        self.assertEqual(listed[0]["mode"], "live")
        self.assertEqual(listed[0]["state"], "Capturing")
        self.assertEqual(
            (listed[0]["frames_in"], listed[0]["frames_out"], listed[0]["dropped"]),
            (0, 0, 0),
            "nothing in this workspace pushes frames, so an idle Push session is the truth",
        )
        self.assertEqual(c.call(protocol.Commands.stop_capture(session)), "Ok")
        self.assertEqual(c.call(protocol.Commands.close_session(session)), "Ok")
        self.assertEqual(c.call(protocol.Commands.list_sessions())["Sessions"], [])

    def test_a_take_that_is_not_there_fails_synchronously_but_a_bake_fails_as_a_job(self):
        """Two different shapes of failure, and the mock chooses both of them itself.

        `LoadTake` is answered `Err`, so `call` raises. `Bake` is answered `JobStarted` and
        *then* an `Event::JobFinished` carrying `Failed`, which is what the addon's bake has to
        be ready for: the request succeeding is not the job succeeding.
        """
        self.serve()
        c = self.connected()
        missing = os.path.join(tempfile.gettempdir(), "mocap-no-such.take")
        with self.assertRaises(client_mod.ClientError) as caught:
            c.call(protocol.Commands.load_take(missing))
        self.assertIn("No such file or directory", str(caught.exception))

        job = c.call(protocol.Commands.bake(missing))["JobStarted"]["job"]
        finished = c.wait_for(
            lambda m: protocol.server_message_kind(m) == "Event"
            and protocol.variant_name(protocol.variant_payload(m)) == "JobFinished",
            timeout=30.0,
        )
        body = protocol.variant_payload(protocol.variant_payload(finished))
        self.assertEqual(body["job"], job)
        self.assertEqual(protocol.variant_name(body["outcome"]), "Failed")
        self.assertIn(
            "No such file or directory",
            protocol.variant_payload(body["outcome"])["error"],
        )

    def test_a_command_the_real_daemon_cannot_decode_is_refused_and_the_connection_lives(self):
        """`DMN-16`: an undecodable message is answered and skipped, not dropped.

        The mock decodes with this package's own codec and so accepts anything the addon can
        encode; the real daemon decodes into a Rust enum. A `StreamKind` in the wrong case is
        the cheapest example -- CBOR writes a unit variant as its bare name, so `"poses"` for
        `"Poses"` keeps the frame well formed and fails inside the decoder.

        This test asserted the opposite until `DMN-16` landed: the connection used to die and
        the addon had to survive that. Now the refusal is the answer to *that message only*,
        and the socket is still usable afterwards -- asserted here by a `Status` round trip on
        the same client, not a fresh one.

        The refusal arrives with no request id, because the id is inside the bytes that failed
        to decode, so it cannot resolve the pending `call`: that call waits out its own
        timeout, and the `Refused` surfaces on the main-thread event queue where an id-less
        message belongs. Both halves are asserted, the timeout deliberately short.
        """
        self.serve()
        c = self.connected()
        with self.assertRaises(client_mod.ClientError) as caught:
            c.call({"Subscribe": {"session": 1, "streams": ["poses"]}}, timeout=1.0)
        self.assertIn("no response within", str(caught.exception))

        refused = c.wait_for(
            lambda m: protocol.server_message_kind(m) == "Refused", timeout=10.0
        )
        payload = protocol.variant_payload(refused)
        self.assertEqual(protocol.refusal_kind(payload), protocol.REFUSAL_UNDECODABLE)
        self.assertNotIn("id", payload)

        # The same connection, not a new one: the refusal cost one message, not the socket.
        self.assertEqual(c.state, client_mod.State.CONNECTED)
        self.assertEqual(
            c.call(protocol.Commands.status())["Status"]["protocol"],
            list(protocol.PROTOCOL_VERSION),
        )

    # -- stopping --------------------------------------------------------------------

    def test_the_addons_stop_shuts_the_daemon_down_cleanly_and_removes_the_socket(self):
        """`CLI-7`, now fixed -- this test asserted the defect until `DEC-25`.

        It used to read *the addon's stop signals the daemon and leaves the socket behind*,
        because `stop` was `SIGTERM` then `SIGKILL` and `serve` handles no signals, so the
        socket file outlived the process. That was recorded as blocked on a dependency decision
        for `libc`/`signal-hook`; `DEC-23` found the rule forbidding it was written down
        nowhere, and `DEC-25` took the cheaper route instead -- `stop` now asks over the
        protocol first, which `serve` has always handled, and only then signals.

        What it measures is unchanged and still worth measuring; the expectation is inverted.
        Nothing in the mock has a process to stop, so only the real binary can say this.
        """
        process = self.serve()
        self.assertTrue(daemon.socket_ready(self.socket)(), "bound before the stop")
        self.assertEqual(process.stop(), 0, process.stderr_tail())
        self.assertFalse(process.running)
        self.assertFalse(
            os.path.exists(self.socket),
            "a daemon asked to shut down removes its own socket",
        )

    def test_a_signalled_daemon_leaves_its_socket_and_the_probe_sees_through_it(self):
        """The half `DEC-25` deliberately did **not** fix, and the probe that covers for it.

        SIGTERM is still unhandled: a daemon stopped by a shell, a service manager or a crash
        dies without cleanup and leaves its socket file behind. That is why `socket_ready` had
        to stop being `os.path.exists` -- a stale file satisfied existence, so the next launch
        was reported ready before the new daemon had bound and an immediate connect was
        refused. It is now a real connect, as `tcp_ready` always was for TCP.

        Signals the process directly rather than through `stop`, because `stop` no longer takes
        this path first.
        """
        process = self.serve()
        process.process.terminate()
        deadline = time.monotonic() + 30.0
        while process.running and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(process.returncode, -signal.SIGTERM)
        self.assertTrue(
            os.path.exists(self.socket),
            "`serve` grew signal handling: this half of `DEC-25` can be revisited",
        )
        # The fix: existence no longer reads as readiness.
        self.assertFalse(
            daemon.socket_ready(self.socket)(),
            "a dead daemon's socket file must not read as a listening one",
        )
        # The mitigation still holds too: a second daemon binds over the stale file and serves.
        second = self.serve()
        self.assertTrue(second.running)
        deadline = time.monotonic() + 30.0
        while True:
            try:
                status = self.connected(timeout=5.0).call(protocol.Commands.status())
                break
            except client_mod.ClientError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        self.assertEqual(status["Status"]["sessions"], 0)

    def test_the_protocols_own_shutdown_removes_the_socket_and_exits_zero(self):
        """The contrast that makes the test above a defect rather than a fact of life."""
        process = self.serve()
        c = self.connected()
        self.assertEqual(c.call(protocol.Commands.shutdown()), "Ok")
        deadline = time.monotonic() + 30.0
        while process.running and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(process.returncode, 0, process.stderr_tail())
        self.assertFalse(os.path.exists(self.socket))


class RealDaemonSkipIsExplained(unittest.TestCase):
    """The skip must be visible and reasoned, not silent."""

    def test_the_reason_is_recorded(self):
        if MOCAP_BIN is not None:
            self.skipTest("the real daemon can be run in this environment")
        sys.stderr.write(f"\nreal-daemon launch tests skipped: {MOCAP_BIN_SKIP}\n")


if __name__ == "__main__":
    unittest.main()
