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
`socket_ready(path)` (the Unix socket file exists) or `tcp_ready(host, port)` (a loopback
connect succeeds) -- and only then is the client told to connect.

Stderr goes to a temporary file rather than a pipe: reading a pipe while the process still runs
is what deadlocks, and the file lets a failure quote the tail without waiting for EOF.

What this is run against
------------------------
The daemon is **`mocap serve`** (`CLI-5`): `daemon_path` is the `mocap` binary and `daemon_args`
is `serve`, so the command is `mocap serve --socket <path>` and `--socket` is the flag the CLI
itself spells. `tests/test_daemon_launch.py` launches that binary and handshakes with it, and
skips with a reason when it is not built; the failure paths above are still driven by stand-in
executables, because a real binary cannot be asked to exit, to never bind, or to not exist.

One thing it is worth knowing before reading `socket_ready`: `serve` handles no signals
(`CLI-7`), so a `stop` here leaves the socket **file** behind, and readiness being the file's
existence means the *next* launch is reported ready before that daemon has bound. Asserted in
`test_the_addons_stop_signals_the_daemon_and_leaves_the_socket_behind`; a connect-based
readiness check for Unix sockets, as `tcp_ready` already does for TCP, is the addon-side fix.
"""

from __future__ import annotations

import os
import socket as socket_mod
import subprocess
import tempfile
import time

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
    """Readiness predicate: the daemon has created its Unix domain socket."""

    def ready() -> bool:
        return os.path.exists(path)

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

    __slots__ = ("path", "args", "process", "_stderr", "_stderr_path", "_tail")

    def __init__(self, path: str, args, process, stderr, stderr_path: str) -> None:
        self.path = path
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

    def stop(self) -> int | None:
        """Terminate the daemon, kill it if it will not go, and return its exit code."""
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
    daemon = DaemonProcess(path, command[1:], process, stderr, stderr.name)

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
