"""Launching the daemon as a subprocess, with the binary's path from the addon preferences.

`addons/blender/SPEC.md`, "Connection": *the addon can launch the daemon as a subprocess (path
configured in addon preferences) or attach to a running one*. This module is the launch half,
and it is free of `bpy` so the failure paths below are testable outside Blender.

The rule this module exists for
-------------------------------
**A daemon that does not start must come back as a message, not as a hang.** Blender's UI is
single-threaded and a blocking wait on a socket that will never appear freezes it, so every
wait here is bounded and every failure raises `LaunchError` with a reason the operator can
report:

* no path configured, or a path that will not execute (`OSError` from `Popen`);
* the process exited before the socket appeared -- the exit code *and* the tail of its stderr,
  which is where a daemon says what was wrong with the arguments;
* the process is alive but the socket never appeared inside `timeout` -- and the process is then
  terminated, so a wedged daemon is not left running behind a failed launch.

Readiness is the *socket*, not the process
------------------------------------------
`Popen` returning is not readiness: the daemon binds its listener after start-up, and connecting
before the bind fails with `ECONNREFUSED`. So a launch waits for a predicate --
`socket_ready(path)` or `tcp_ready(host, port)` -- and only then is the client told to connect.
**Both are now real connects.** `socket_ready` used to be `os.path.exists(path)`, and that is the
defect described at the end of this docstring.

Stderr goes to a temporary file rather than a pipe: reading a pipe while the process still runs
is what deadlocks, and the file lets a failure quote the tail without waiting for EOF.

What this is run against
------------------------
The daemon is **`mocap serve`** (`CLI-5`): `daemon_path` is the `mocap` binary and `daemon_args`
is `serve`, so the command is `mocap serve --socket <path>` and `--socket` is the flag the CLI
itself spells. `tests/test_daemon_launch.py` launches that binary and handshakes with it, and
skips with a reason when it is not built; the failure paths above are still driven by stand-in
executables, because a real binary cannot be asked to exit, to never bind, or to not exist.

Stopping, and the defect that is now fixed
------------------------------------------
`serve` still handles no signals, so a *signalled* daemon leaves its socket **file** behind. While
readiness was the file's existence, that meant the next launch was reported ready before the new
daemon had bound and an immediate connect was refused -- mitigated only by the next bind clearing
the file, which helps on a retry and not on the first attempt.

`DEC-25` fixed both halves. `stop` now asks over the protocol first (`request_shutdown`), which
`serve` has always handled, so the daemon closes its sessions and removes its own socket; the
signal is the fallback for a wedged daemon. And `socket_ready` is a real connect, as `tcp_ready`
always was, so a stale file no longer reads as a listening socket. Asserted in
`test_the_addons_stop_shuts_the_daemon_down_cleanly_and_removes_the_socket` and
`test_a_signalled_daemon_leaves_its_socket_and_the_probe_sees_through_it`, the second of which
keeps measuring the signal path this decision deliberately did not fix.
"""

from __future__ import annotations

import os
import socket as socket_mod
import subprocess
import tempfile
import time

from . import protocol

__all__ = [
    "LaunchError",
    "DaemonProcess",
    "socket_ready",
    "tcp_ready",
    "launch",
    "DEFAULT_TIMEOUT",
    "SOCKET_ARG",
]

#: How long a launch waits for the daemon to start listening before giving up and killing it.
DEFAULT_TIMEOUT = 10.0

#: Granularity of the readiness wait.
_TICK = 0.05

#: How long `stop` gives the daemon to exit on its own before killing it.
_STOP_GRACE = 5.0

#: Bytes of the daemon's stderr a failure message quotes.
_STDERR_TAIL = 500

#: The flag the socket path is passed as, spelled as `crates/mocap-cli/src/main.rs` spells it.
SOCKET_ARG = "--socket"


class LaunchError(Exception):
    """The daemon did not start. The message is what the operator reports to the user."""


def socket_ready(path: str):
    """Readiness predicate: a connect to the daemon's Unix domain socket succeeds.

    This used to be `os.path.exists(path)`, and the difference is a real defect (`ADD-7`,
    `CLI-7`): a stale socket file left behind by a killed daemon already satisfies existence,
    so the next launch was reported ready *before the new daemon had bound* and an immediate
    connect was refused -- mitigated only by the next bind clearing the file, which helps on a
    retry and not on the first attempt. `tcp_ready` below has always done a real connect; this
    is the same test for the Unix socket, which is the fix `DEC-25` names.
    """

    def ready() -> bool:
        if not os.path.exists(path):
            return False
        sock = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
        try:
            sock.settimeout(0.5)
            sock.connect(path)
            return True
        except OSError:
            return False
        finally:
            sock.close()

    return ready


def tcp_ready(host: str, port: int):
    """Readiness predicate: a loopback connect to the daemon's TCP listener succeeds."""

    def ready() -> bool:
        try:
            with socket_mod.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            return False

    return ready


class DaemonProcess:
    """A daemon this addon started, and the only thing allowed to stop it.

    A daemon the addon *attached* to is never represented here, so `stop` can never kill
    somebody else's daemon.
    """

    __slots__ = (
        "path",
        "args",
        "process",
        "socket_path",
        "_stderr",
        "_stderr_path",
        "_tail",
    )

    def __init__(
        self,
        path: str,
        args,
        process,
        stderr,
        stderr_path: str,
        socket_path: str | None = None,
    ) -> None:
        self.path = path
        #: The Unix socket this daemon was started on, so `stop` can ask it to shut down
        #: rather than only signalling it (`DEC-25`). `None` for a TCP daemon.
        self.socket_path = socket_path
        self.args = tuple(args)
        self.process = process
        self._stderr = stderr
        self._stderr_path = stderr_path
        #: The stderr tail, read and cached before the log file is removed.
        self._tail: str | None = None

    # -- state ------------------------------------------------------------------------

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def returncode(self):
        """`None` while it runs, the exit code once it has exited."""
        return self.process.poll()

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    def stderr_tail(self, limit: int = _STDERR_TAIL) -> str:
        """The last `limit` bytes the daemon wrote to stderr, for a failure message."""
        if self._tail is not None:
            return self._tail[-limit:]
        try:
            with open(self._stderr_path, encoding="utf-8", errors="replace") as f:
                return f.read()[-limit:].strip()
        except OSError:
            return ""

    def status_line(self) -> str:
        """One line for the Connection panel."""
        if self.running:
            return f"daemon running (pid {self.pid})"
        return f"daemon exited {self.returncode}"

    # -- lifecycle --------------------------------------------------------------------

    def request_shutdown(self, timeout: float = 1.0) -> bool:
        """Ask the daemon to shut down over the protocol. True if it accepted the request.

        `DEC-25`: the daemon has always handled `Shutdown` -- closing its sessions and removing
        its socket -- and nothing sent it, so this addon's Stop button was the one path the
        daemon does **not** handle. A signalled daemon leaves its socket file behind; one that
        shuts down this way removes it.

        Best effort by design: a wedged daemon is still killed by `stop` below, which is why
        this reports rather than raises. Imported lazily so `daemon` does not depend on
        `client` at module scope.
        """
        if self.socket_path is None or self.process.poll() is not None:
            return False
        try:
            from .client import DaemonClient

            c = DaemonClient(socket_path=self.socket_path)
            try:
                c.connect()
                # `call`, not `request`: it waits for the daemon's "Ok", so a refusal is seen
                # here rather than discovered as a timeout in `stop`.
                accepted = c.call(protocol.Commands.shutdown(), timeout=timeout) == "Ok"
            finally:
                c.close()
            return accepted
        except Exception:
            # Any failure here means we fall through to the signal, which is the old
            # behaviour: never let a stop attempt leave a daemon running.
            return False

    def stop(self) -> int | None:
        """Shut the daemon down, kill it if it will not go, and return its exit code.

        Order matters (`DEC-25`): the protocol request first, so the daemon cleans up and
        removes its socket, and only then the signal it does not handle.
        """
        if self.process.poll() is None and self.request_shutdown():
            try:
                self.process.wait(timeout=_STOP_GRACE)
            except subprocess.TimeoutExpired:
                pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=_STOP_GRACE)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=_STOP_GRACE)
        code = self.process.poll()
        self._close()
        return code

    def _close(self) -> None:
        """Keep the stderr tail, then drop the log file: a failure message still reads."""
        self._tail = self.stderr_tail()
        try:
            self._stderr.close()
        except OSError:
            pass
        try:
            os.unlink(self._stderr_path)
        except OSError:
            pass

    def _failure(self, what: str) -> LaunchError:
        tail = self.stderr_tail()
        message = f"{self.path} {what}"
        return LaunchError(f"{message}: {tail}" if tail else message)


def launch(
    path: str,
    ready=None,
    args=(),
    socket_path: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    popen=subprocess.Popen,
) -> DaemonProcess:
    """Start the daemon at `path` and wait, bounded, until `ready()` or it fails.

    `socket_path`, when given, is appended as `--socket <path>` after `args`. `ready` defaults
    to `socket_ready(socket_path)`; a launch with neither cannot tell listening from started, so
    it is refused rather than reported as ready.
    """
    if not path:
        raise LaunchError(
            "no daemon executable configured: set it in the addon preferences, or start a "
            "daemon yourself and press Connect"
        )
    if ready is None:
        if not socket_path:
            raise LaunchError("a launch needs a socket path or a readiness check to wait on")
        ready = socket_ready(socket_path)
    command = [path, *args]
    if socket_path:
        command += [SOCKET_ARG, socket_path]
    stderr = tempfile.NamedTemporaryFile(  # noqa: SIM115 - closed by DaemonProcess
        prefix="mocap-daemon-", suffix=".log", mode="w+", delete=False
    )
    try:
        process = popen(command, stdout=subprocess.DEVNULL, stderr=stderr)
    except OSError as exc:
        stderr.close()
        os.unlink(stderr.name)
        raise LaunchError(f"{path} would not start ({exc.strerror or exc})") from exc
    daemon = DaemonProcess(
        path, command[1:], process, stderr, stderr.name, socket_path=socket_path
    )

    deadline = time.monotonic() + timeout
    while True:
        if ready():
            return daemon
        if not daemon.running:
            error = daemon._failure(f"exited {daemon.returncode} before it started listening")
            daemon._close()
            raise error
        if time.monotonic() >= deadline:
            daemon.stop()
            raise daemon._failure(f"did not start listening within {timeout:g}s")
        time.sleep(_TICK)
