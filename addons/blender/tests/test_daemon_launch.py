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

import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest

import blender_env
from mocap_blender import client as client_mod
from mocap_blender import daemon, protocol
from mocap_blender.runtime import Runtime

from mock_daemon import CAPABILITIES as MOCK_CAPABILITIES
from mock_daemon import SERVER_NAME as MOCK_SERVER_NAME

#: The built `mocap` binary, or the reason the real-daemon tests cannot run.
MOCAP_BIN, MOCAP_BIN_SKIP = blender_env.mocap_binary()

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

    def test_the_real_capability_list_is_the_mocks_plus_describe_rig(self):
        """The difference the mock hides, and it is additive: the mock advertises nothing extra.

        `describe_rig` is `DMN-13`'s additive command, gated on exactly this capability. The
        addon reads capabilities but has no `Commands` constructor for it, so the one thing the
        real handshake offers that the mock does not is a command the addon cannot send; that is
        recorded here rather than left to be discovered.
        """
        self.serve()
        advertised = set(self.connected().welcome.capabilities)
        self.assertEqual(advertised - set(MOCK_CAPABILITIES), {"describe_rig"})
        self.assertEqual(set(MOCK_CAPABILITIES) - advertised, set())
        self.assertFalse(
            any(n.lower() == "describe_rig" for n in dir(protocol.Commands)),
            "the addon grew a DescribeRig command: the mock's capability list must grow with it",
        )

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

    def test_a_command_the_real_daemon_cannot_decode_closes_the_connection(self):
        """A message the daemon cannot decode is a dropped connection, not an `Err`.

        The mock decodes with this package's own codec and so accepts anything the addon can
        encode; the real daemon decodes into a Rust enum. A `StreamKind` in the wrong case is
        the cheapest example, and the lesson is the failure *mode*: the addon has to survive
        the connection going away mid-request rather than expect a refusal.
        """
        self.serve()
        c = self.connected()
        with self.assertRaises(client_mod.ClientError):
            c.call({"Subscribe": {"session": 1, "streams": ["poses"]}}, timeout=10.0)
        self.assertEqual(c.state, client_mod.State.FAILED)
        self.assertIn("closed the connection", c.error or "")
        # The daemon itself survives it: only that connection died.
        self.assertEqual(
            self.connected().call(protocol.Commands.status())["Status"]["protocol"],
            list(protocol.PROTOCOL_VERSION),
        )

    # -- stopping --------------------------------------------------------------------

    def test_the_addons_stop_signals_the_daemon_and_leaves_the_socket_behind(self):
        """`CLI-7`, asserted rather than discovered. **This is not the behaviour we want.**

        The addon's *Stop daemon* is `SIGTERM` then `SIGKILL` and `serve` handles no signals
        (`crates/mocap-cli/SPEC.md`: that crate will not take a dependency for one), so the
        socket file outlives the process. Fixing it needs that dependency decision; until then
        the next `mocap serve` binds over the stale file, which is the mitigation the CLI spec
        describes. Nothing in the mock has a process to signal, so only the real binary can say
        this at all.
        """
        process = self.serve()
        self.assertEqual(process.stop(), -signal.SIGTERM)
        self.assertFalse(process.running)
        self.assertTrue(
            os.path.exists(self.socket),
            "`serve` grew signal handling: `CLI-7` and this test can go",
        )
        # And the consequence for *this* module, which is worse than a stale file: readiness
        # here is "the socket file exists" (`daemon.socket_ready`), and the stale file already
        # satisfies it, so the next launch is reported ready before the daemon has bound and a
        # connect straight afterwards can be refused. Deterministic half first, with no daemon
        # running at all:
        self.assertFalse(process.running)
        self.assertTrue(
            daemon.socket_ready(self.socket)(),
            "a dead daemon's socket file reads as a listening one",
        )
        # The mitigation the CLI spec describes does hold: a second daemon binds over the stale
        # file and serves, once it gets there. Retried, because the launch above did not wait.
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
