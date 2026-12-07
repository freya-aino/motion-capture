"""The addon's process-wide connection state, kept free of `bpy`.

Blender gives operators no place to hang a long-lived object, so the `DaemonClient` lives here as
a module singleton. The UI only ever reads the snapshot fields and calls the methods below; all
socket work stays on the client's worker thread.
"""

from __future__ import annotations

import threading
from typing import Any

from . import client as client_mod
from . import daemon as daemon_mod
from . import protocol

__all__ = ["Runtime", "runtime"]


class Runtime:
    """Holds the current client, the active session and the last status seen per stream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.client: client_mod.DaemonClient | None = None
        self.session: int | None = None
        self.job: int | None = None
        self.cancel: client_mod.CancelToken | None = None
        #: The bake in flight, if any: an opaque writer with `.key(frame)` and `.finish()`.
        #: Opaque exactly as `apply_pose` is, so this module stays importable without `bpy`.
        self.bake: Any = None
        #: The last finished writer, for the Bake panel's report and the bake test.
        self.last_bake: Any = None
        #: Latest `GovernorStatus` payload, for the Live capture panel's indicators.
        self.governor: dict[str, Any] | None = None
        #: Latest `Event::Progress` as `(done, total)`, for Transfer and Bake.
        self.progress: tuple[int, int] | None = None
        #: The daemon this addon launched, if any. A daemon it merely attached to is never
        #: here, so `stop_daemon` can only ever stop one the addon started itself.
        self.daemon: daemon_mod.DaemonProcess | None = None
        #: The calibration last pushed, as `calibration.parse` returned it, for the UI to show.
        self.calibration: dict | None = None
        self.last_error: str | None = None
        self.messages_seen = 0

    # -- the daemon process -----------------------------------------------------------

    def launch_daemon(
        self,
        path: str,
        socket_path: str | None = None,
        args=(),
        ready=None,
        timeout: float = daemon_mod.DEFAULT_TIMEOUT,
    ) -> daemon_mod.DaemonProcess:
        """Start a daemon and keep the handle. Raises `daemon.LaunchError` with a reason.

        Bounded: it returns once the daemon is listening, and raises otherwise -- the UI must
        never be left waiting on a daemon that is not coming (see `daemon`).
        """
        if self.daemon is not None and self.daemon.running:
            raise daemon_mod.LaunchError(
                f"a daemon this addon started is already running (pid {self.daemon.pid})"
            )
        process = daemon_mod.launch(
            path, ready=ready, args=args, socket_path=socket_path, timeout=timeout
        )
        self.daemon = process
        return process

    def stop_daemon(self) -> int | None:
        """Disconnect, then stop the daemon this addon started; `None` if there is none."""
        process = self.daemon
        if process is None:
            return None
        self.disconnect()
        self.daemon = None
        return process.stop()

    @property
    def daemon_line(self) -> str:
        """One line for the Connection panel: what this addon's own daemon is doing."""
        if self.daemon is None:
            return "no daemon started by this addon"
        return self.daemon.status_line()

    # -- connection -------------------------------------------------------------------

    def connect(
        self,
        socket_path: str | None = None,
        tcp: tuple[str, int] | None = None,
    ) -> client_mod.DaemonClient:
        self.disconnect()
        c = client_mod.DaemonClient(socket_path=socket_path, tcp=tcp)
        c.connect()
        self.client = c
        return c

    def disconnect(self) -> None:
        if self.client is not None:
            self.client.close()
        self.client = None
        self.session = None
        self.job = None
        self.governor = None
        self.progress = None
        self.finish_bake()

    @property
    def status_line(self) -> str:
        """One line for the Connection panel."""
        c = self.client
        if c is None:
            return "not connected"
        if c.state == client_mod.State.CONNECTED:
            w = c.welcome
            server = w.server if w is not None else "?"
            return f"{c.state} to {server} over {c.transport}"
        if c.state == client_mod.State.FAILED:
            return f"failed: {c.error}"
        return c.state

    def cancel_current(self) -> None:
        """Cancel whatever long operation is running: the local wait and the daemon-side job."""
        if self.cancel is not None:
            self.cancel.cancel()
        if self.client is not None and self.job is not None:
            self.client.request(protocol.Commands.cancel_job(self.job))

    # -- main-thread pump -------------------------------------------------------------

    def drain(self, apply_pose=None, limit: int = 256) -> int:
        """Drain the client queue on the main thread; returns how many messages were handled.

        `apply_pose(source, pose_frame)` is the only hook that touches `bpy`, so it is injected
        by the UI layer and this module stays importable without Blender.
        """
        c = self.client
        if c is None:
            return 0
        handled = 0
        for message in c.drain(limit):
            handled += 1
            kind = protocol.server_message_kind(message)
            body = protocol.variant_payload(message)
            if kind == "Event":
                self._on_event(body, apply_pose)
            elif kind == "Refused":
                self.last_error = body.get("reason")
            elif kind == "Response":
                self._on_response(body.get("result"))
        self.messages_seen += handled
        return handled

    def _on_response(self, result: Any) -> None:
        """`Result<Reply, String>` for a request: adopt the ids, keep the daemon's message.

        `SessionCreated` and `JobStarted` are the only replies that carry state the UI needs,
        and they are how `session` and `job` are ever set -- every session-scoped operator
        refuses without them. An `Err` is kept verbatim so a panel can show *the daemon's*
        message rather than forming a second judgement of its own
        (`addons/blender/SPEC.md`, "Classifying a refusal").
        """
        if not isinstance(result, dict):
            return
        if "Err" in result:
            self.last_error = result["Err"]
            return
        reply = result.get("Ok")
        if not isinstance(reply, dict):
            return
        name = protocol.variant_name(reply)
        body = protocol.variant_payload(reply)
        if name == "SessionCreated":
            self.session = body.get("session")
        elif name == "JobStarted":
            self.job = body.get("job")

    def _on_event(self, event: Any, apply_pose) -> None:
        name = protocol.variant_name(event)
        body = protocol.variant_payload(event)
        if name == "Governor":
            self.governor = body.get("status")
        elif name == "Progress":
            self.progress = (body.get("done", 0), body.get("total", 0))
        elif name in ("Pose", "Engine") and apply_pose is not None:
            source = body.get("source", body.get("session"))
            apply_pose(source, body.get("frame"))
        elif name == "JobFinished":
            self.progress = None
            outcome = body.get("outcome")
            if isinstance(outcome, dict) and "Failed" in outcome:
                self.last_error = outcome["Failed"].get("error")
            # Hand the bake over whatever the outcome: a cancelled or failed job still wrote
            # the frames that did arrive, and losing them would be worse than keeping them.
            self.finish_bake()
            self.job = None

    def finish_bake(self) -> None:
        """Close the bake in flight, if any, and keep the writer as `last_bake`."""
        writer = self.bake
        if writer is None:
            return
        self.bake = None
        writer.finish()
        self.last_bake = writer


#: The singleton the UI talks to.
runtime = Runtime()
