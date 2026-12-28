"""The addon's process-wide connection state, kept free of `bpy`.

Blender gives operators no place to hang a long-lived object, so the `DaemonClient` lives here as
a module singleton. The UI only ever reads the snapshot fields and calls the methods below; all
socket work stays on the client's worker thread.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol

from . import clip as clip_mod
from . import client as client_mod
from . import daemon as daemon_mod
from . import protocol

__all__ = ["ClientLike", "Runtime", "runtime"]


class ClientLike(Protocol):
    """Exactly what this module uses of `client.DaemonClient`, and nothing more.

    Structural, so the real client satisfies it by having the surface rather than by inheriting
    anything, and so a test's stand-in is a `Runtime.client` a type checker accepts -- which is
    the whole reason it is written down: `tests/test_runtime.py` drives the dispatch with a fake
    client, and that is the supported way to use this class, not a trick the annotation should
    reject. It is also narrower than `DaemonClient`: `send`, `call`, `push_frame` and the waits
    are the UI layer's, and a protocol that listed them would reject a stand-in for things this
    module never asks of it. The snapshot fields are read-only here because they are read-only on the client:
    they are `@property`, computed from the worker thread's state.
    """

    @property
    def state(self) -> str: ...

    @property
    def error(self) -> str | None: ...

    @property
    def welcome(self) -> Any: ...

    @property
    def transport(self) -> str: ...

    @property
    def connected(self) -> bool: ...

    def supports(self, capability: str) -> bool: ...

    def request(self, command: Any) -> int: ...

    def drain(self, limit: int = 256) -> list[Any]: ...

    def close(self) -> None: ...

    def request_describe_rig(self, skeleton_id: str, session: Any = None) -> int | None: ...


class _Unasked:
    """Sentinel: no rig description has been asked for yet. `None` is a session, not an absence."""

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return "<unasked>"


_UNASKED = _Unasked()


class Runtime:
    """Holds the current client, the active session and the last status seen per stream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.client: ClientLike | None = None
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
        #: The last `Event::Frame` body (`{"session": .., "frame": Frame}`), which is the
        #: Perception Stream's own fused observation and the only thing the fused-skeleton
        #: overlay has to draw (`ADD-2`, "The debug overlays"). Kept as the decoded dict: the
        #: overlay reads `subjects[].body.joints` and nothing here interprets it.
        self.frame: dict | None = None
        #: The last pose frame's per-joint `confidence`, for the confidence overlay. Empty is
        #: the daemon's own "all 1" (`PoseFrame.confidence`), so it is kept empty rather than
        #: filled with ones -- a flat curve would claim a measurement nobody made.
        self.confidence: tuple[float, ...] = ()
        #: The Physical Body per track, as the last frame that carried one posed it
        #: (`protocol.TrackBody`, `ADD-2`): what the Physical Body overlay draws. Only the
        #: newest frame's bodies are kept, so a performer who has left the frame leaves the
        #: viewport too -- see `_note_body`. Empty while no body has arrived, which is every
        #: session that does not align.
        self.bodies: dict[int, Any] = {}
        #: The daemon's own refusal of a `Subscribe` that named `StreamKind.BODY`, verbatim, or
        #: `None`. A session that does not align has no body and says so; the Debug panel shows
        #: these words rather than a guess at why nothing is drawn.
        self.body_refusal: str | None = None
        #: The last subscription asked for, and the request that carried it when it named the
        #: body stream -- so its refusal can be told from any other command's.
        self._subscription: tuple[str, ...] = ()
        self._body_request: int | None = None
        #: Called with no arguments when a session has just been created, after everything
        #: that belonged to the previous one was forgotten. The UI hangs the overlays' own
        #: `Subscribe` here: a Debug toggle is a scene setting that may be on before any
        #: session exists, and a subscription does not carry over to a new session, so without
        #: this a toggle left on would draw nothing until it was switched off and on again.
        #: Opaque, like the applier and the bake writer, so this module stays free of `bpy`;
        #: it survives a disconnect because it is the UI's registration and not session state.
        self.on_session = None
        #: Deformation channel names that have actually arrived, in sorted order: what the
        #: channel declaration is a declaration *of*. The addon holds no channel list of its
        #: own (the canonical one is rig data, which `ADD-8` stopped mirroring), so the only
        #: honest source is the stream.
        self.channels_seen: tuple[str, ...] = ()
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
        self.frame = None
        self.confidence = ()
        self._forget_body()
        # `channels_seen` is deliberately *not* cleared: a declaration the user has already
        # filled in survives a reconnect, and so must the list it was declared from.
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

    def subscribe(self, streams) -> int | None:
        """Subscribe this connection to `streams` for the active session; `None` if it cannot.

        **The list is the whole subscription, not an addition.** `Session::subscribe` drops the
        connection's previous `Subscriber` and pushes the new one, so a client that subscribes
        to `Frames` alone has unsubscribed itself from `Poses`. Every caller therefore names the
        full set it wants, and nothing here remembers a set of its own.
        """
        if self.client is None or self.session is None:
            return None
        streams = tuple(streams)
        request_id = self.client.request(
            protocol.Commands.subscribe(self.session, list(streams))
        )
        self._subscription = streams
        # Remembered only for a subscription naming the body stream: it is the one a session
        # may refuse (`ADD-2`), and the refusal has to be recognised as *this* request's.
        self._body_request = request_id if protocol.StreamKind.BODY in streams else None
        return request_id

    def _forget_body(self) -> None:
        """Drop everything known about a session's body: it does not outlive the session."""
        self.bodies = {}
        self.body_refusal = None
        self._subscription = ()
        self._body_request = None

    def _on_body_refused(self, reason: str) -> None:
        """A `Subscribe` naming the body stream was refused: keep the words, keep the rest.

        The daemon refuses the *whole* subscription and leaves the previous one in place, so
        the other streams that request named -- the fused skeleton's frames, say -- were not
        subscribed either. They are asked for again without the body, so that a toggle whose
        stream this session cannot serve does not cost the overlays it can.
        """
        self.body_refusal = reason
        self._body_request = None
        rest = tuple(k for k in self._subscription if k != protocol.StreamKind.BODY)
        if rest and self.client is not None and self.session is not None:
            self.client.request(protocol.Commands.subscribe(self.session, list(rest)))
            self._subscription = rest

    def _note_body(self, payload) -> None:
        """Keep one track's body, and only the newest frame's.

        A frame's bodies arrive one event per track, so the dict is keyed by track -- and a
        body from an earlier frame is dropped when a later frame's arrives, because the
        aligner drops a track that has gone and nothing else would ever tell the overlay.
        """
        body = protocol.track_body(payload)
        if body is None:
            return
        self.bodies = {
            track: kept
            for track, kept in self.bodies.items()
            if kept.frame_index >= body.frame_index
        }
        self.bodies[body.track_id] = body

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
            if request_id is not None and request_id == self._body_request:
                self._on_body_refused(result["Err"])
            return
        if request_id is not None and request_id == self._body_request:
            # Accepted: this session aligns, so an earlier session's refusal no longer applies.
            self.body_refusal = None
            self._body_request = None
        reply = result.get("Ok")
        if not isinstance(reply, dict):
            return
        name = protocol.variant_name(reply)
        body = protocol.variant_payload(reply)
        if name == "SessionCreated":
            self.session = body.get("session")
            # A body, a refusal and a subscription all belong to the session they were for.
            self._forget_body()
            # A session may drive a character of its own, whose skeleton is not the daemon's
            # (`CORE-11`), so the rig is asked for again naming it.
            self.describe_rig(self.session)
            if self.on_session is not None:
                self.on_session()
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
        elif name == "Body":
            # The Physical Body of one track, for the overlay (`ADD-2`). Sent only to a
            # subscriber of the stream, so one arriving means the session aligns.
            self._note_body(body.get("body"))
        elif name == "Frame":
            # The Perception Stream's own frame. Kept rather than dropped, because it is what
            # the fused-skeleton overlay draws; nothing else reads it.
            self.frame = body
        elif name in ("Pose", "Engine"):
            frame = body.get("frame")
            if isinstance(frame, dict):
                self.confidence = tuple(frame.get("confidence") or ())
                self._note_channels(frame)
            if apply_pose is not None:
                source = body.get("source", body.get("session"))
                apply_pose(source, frame)
        elif name == "JobFinished":
            self.progress = None
            outcome = body.get("outcome")
            if isinstance(outcome, dict) and "Failed" in outcome:
                self.last_error = outcome["Failed"].get("error")
            # Hand the bake over whatever the outcome: a cancelled or failed job still wrote
            # the frames that did arrive, and losing them would be worse than keeping them.
            self.finish_bake()
            self.job = None

    def _note_channels(self, frame) -> None:
        """Remember which deformation channels this stream carries, in sorted order."""
        channels = (frame.get("pose") or {}).get("channels") or {}
        if not channels or set(channels).issubset(self.channels_seen):
            return
        self.channels_seen = tuple(sorted(set(self.channels_seen) | set(channels)))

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
