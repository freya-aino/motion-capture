"""The addon's process-wide connection state, kept free of `bpy`.

Blender gives operators no place to hang a long-lived object, so the `DaemonClient` lives here as
a module singleton. The UI only ever reads the snapshot fields and calls the methods below; all
socket work stays on the client's worker thread.
"""

from __future__ import annotations

import threading
from typing import Any

from . import clip as clip_mod
from . import client as client_mod
from . import daemon as daemon_mod
from . import protocol

__all__ = ["Runtime", "runtime"]


class _Unasked:
    """Sentinel: no rig description has been asked for yet. `None` is a session, not an absence."""

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return "<unasked>"


_UNASKED = _Unasked()


class Runtime:
    """Holds the current client, the active session and the last status seen per stream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.client: client_mod.DaemonClient | None = None
        self.session: int | None = None
        self.job: int | None = None
        self.cancel: client_mod.CancelToken | None = None
        #: The bake in flight, if any: an opaque writer with `.key(frame)`, `.adopt_keys(keys)`
        #: and `.finish()`.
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
        #: The session's rig as the daemon described it (`protocol.RigDescription`), or `None`
        #: while nothing has been described -- which is both "not asked yet" and "this daemon
        #: does not advertise `describe_rig`". `ADD-8`: the layer partition reads its `groups`,
        #: so the addon keeps no copy of the rig.
        self.rig: Any = None
        #: Which session `rig` describes, and the marker for "a description has been asked
        #: for": `_UNASKED` until one has. `None` is a real value here -- the daemon's own rig.
        self.rig_session: Any = _UNASKED
        #: Request id of the description in flight, so a superseded answer is not adopted.
        self._rig_request: int | None = None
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
        self.rig = None
        self.rig_session = _UNASKED
        self._rig_request = None
        self.finish_bake()

    # -- the session's rig (`ADD-8`) --------------------------------------------------

    def describe_rig(self, session: Any = _UNASKED) -> int | None:
        """Ask the daemon to describe a session's rig; returns the request id, or `None`.

        `None` is returned, and nothing sent, when there is no connection or when the handshake
        did not advertise `describe_rig` -- which is how a daemon that predates the command is
        respected: an additive command it cannot decode would cost the connection (`DMN-16`),
        not earn a refusal.

        The answer lands asynchronously, in `_on_response`, so this never blocks the main
        thread. `session` defaults to the active session: `None` asks about the daemon's own
        rig and an id asks about that session's own target character (`CORE-11`).
        """
        c = self.client
        if c is None:
            return None
        if session is _UNASKED:
            session = self.session
        request_id = c.request_describe_rig(protocol.CANONICAL_SKELETON, session)
        if request_id is None:
            return None
        # Mark it asked *and* drop any earlier description: a reply for the previous session
        # must not be read as this one's while the new answer is in flight.
        self.rig_session = session
        self.rig = None
        self._rig_request = request_id
        return request_id

    @property
    def groups(self) -> tuple:
        """`JointGroup` per joint index for the bake's layer partition; `()` if undescribed."""
        return self.rig.groups if self.rig is not None else ()

    @property
    def rig_described(self) -> bool:
        return self.rig is not None

    @property
    def rig_pending(self) -> bool:
        """A description was asked for and has not arrived: the bake must not guess yet."""
        return self.rig is None and self.rig_session is not _UNASKED

    @property
    def rig_line(self) -> str:
        """One line for the Bake panel, which is where a missing grouping has to be visible."""
        if self.rig is not None:
            return f"rig {self.rig.summary()}"
        if self.client is None:
            return "rig: not connected"
        if self.rig_session is not _UNASKED:
            return "rig: waiting for the daemon's description"
        if not self.client.supports(protocol.CAPABILITY_DESCRIBE_RIG):
            return "rig: this daemon cannot describe it; a bake is one body layer"
        return "rig: not described yet"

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
        # Asked from the pump rather than from `connect`, because the handshake lands on the
        # worker thread and the capability is only known once it has: one ask per session
        # value, including the `None` that means the daemon's own rig.
        asked = self.rig_session
        if (
            c.connected
            and (asked is _UNASKED or asked != self.session)
            and c.supports(protocol.CAPABILITY_DESCRIBE_RIG)
        ):
            self.describe_rig()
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
                self._on_response(body.get("result"), body.get("id"))
        self.messages_seen += handled
        return handled

    def _on_response(self, result: Any, request_id: Any = None) -> None:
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
            # A session may drive a character of its own, whose skeleton is not the daemon's
            # (`CORE-11`), so the rig is asked for again naming it.
            self.describe_rig(self.session)
        elif name == "JobStarted":
            self.job = body.get("job")
        elif name == "Rig":
            # Keyed by the request it answers, not by the reply's own `skeleton_id`: the id a
            # client asks with is echoed whichever rig answered (measured -- a session driving
            # a 53-joint character answers `canonical55` with 53 joints), so the echo cannot
            # say which question this is. An answer to a superseded ask is dropped.
            if request_id is None or request_id == self._rig_request:
                self.rig = protocol.rig_description(body)

    def _on_event(self, event: Any, apply_pose) -> None:
        name = protocol.variant_name(event)
        body = protocol.variant_payload(event)
        if name == "Governor":
            self.governor = body.get("status")
        elif name == "Progress":
            self.progress = (body.get("done", 0), body.get("total", 0))
        elif name == "BakeKeys":
            # `ADD-3`: the key set the daemon's reduction resolved to, which arrives before the
            # job's first pose. Handed to the writer in flight and nowhere else -- a key set for
            # a job that is not this bake would reduce the wrong curves, and one that arrives
            # with no bake running has nothing to key. Both are dropped silently: the writer
            # keys every frame without one, which is a dense bake and not a wrong one.
            writer = self.bake
            if writer is not None and body.get("job") == self.job:
                writer.adopt_keys(clip_mod.bake_keys(body))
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
