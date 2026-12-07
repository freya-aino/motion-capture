"""Socket client for `mocap-daemon`: transport, handshake and the worker-thread machinery.

Shape required by `addons/blender/SPEC.md`, "Threading":

* socket I/O lives on one worker thread, never on Blender's main thread;
* decoded `ServerMessage`s land in a thread-safe queue that the modal operator's timer drains
  on the main thread, in arrival order;
* nothing the main thread calls blocks: `connect` only starts the worker, and sends are queued;
* every long wait takes a `CancelToken`, so operators stay cancellable.

Transport order follows the SPEC: a Unix domain socket first, TCP loopback as the fallback (the
daemon refuses non-loopback addresses outright -- see `mocap-daemon/src/server.rs`).

This module must stay free of `bpy`: it is the only part of the addon testable outside Blender.
"""

from __future__ import annotations

import os
import queue
import socket
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from . import protocol, wire

__all__ = [
    "ClientError",
    "ConnectionClosed",
    "HandshakeError",
    "VersionMismatch",
    "Unsupported",
    "Cancelled",
    "CancelToken",
    "DaemonClient",
    "Welcome",
    "State",
    "default_socket_path",
]

#: How long a worker iteration waits on the socket before servicing the outbound queue.
_POLL_INTERVAL = 0.05
#: Granularity of every cancellable wait in this module.
_WAIT_TICK = 0.01


class ClientError(Exception):
    """Any client-side protocol, transport or handshake failure."""


class ConnectionClosed(ClientError):
    """The daemon closed the connection (cleanly or mid-message)."""


class HandshakeError(ClientError):
    """The daemon refused the connection or answered the handshake with the wrong message."""


class VersionMismatch(HandshakeError):
    """The daemon's protocol major version is incompatible with ours."""


class Cancelled(ClientError):
    """A wait was cancelled through its `CancelToken`."""


class Unsupported(ClientError):
    """An additive command was asked for that this daemon's handshake did not advertise.

    Raised *instead of sending*, which is the point: a daemon predating an additive command
    cannot decode the variant and drops the connection (`DMN-16`), so a blind send costs the
    connection rather than earning a refusal.
    """


class State:
    """Connection lifecycle, as reported by `DaemonClient.state`."""

    IDLE = "idle"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    FAILED = "failed"
    CLOSED = "closed"


def default_socket_path() -> str:
    """`DaemonConfig::default_socket`: `$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir."""
    base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return os.path.join(base, "mocap.sock")


class CancelToken:
    """A cooperative cancel flag shared between the UI and a long wait."""

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise Cancelled("operation cancelled")

    def wait(self, timeout: float) -> bool:
        """Sleep up to `timeout`; returns True as soon as cancellation happens."""
        return self._event.wait(timeout)


class Welcome:
    """The decoded `ServerMessage::Welcome`."""

    __slots__ = ("protocol", "server", "capabilities")

    def __init__(
        self, protocol_version: tuple[int, int], server: str, capabilities: Sequence[str]
    ) -> None:
        self.protocol = protocol_version
        self.server = server
        self.capabilities = tuple(capabilities)

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"Welcome(protocol={self.protocol}, server={self.server!r}, "
            f"capabilities={self.capabilities!r})"
        )


class _Pending:
    """A request awaiting its `Response`, resolved by the worker thread."""

    __slots__ = ("done", "result", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: Any = None
        self.error: str | None = None

    def wait(self, timeout: float = 10.0, cancel: CancelToken | None = None) -> Any:
        """Block (off the main thread) until the reply lands; raises on `Err` or cancel."""
        deadline = time.monotonic() + timeout
        while not self.done.wait(_WAIT_TICK):
            if cancel is not None and cancel.cancelled:
                raise Cancelled("request cancelled")
            if time.monotonic() > deadline:
                raise ClientError(f"no response within {timeout} s")
        if self.error is not None:
            raise ClientError(self.error)
        return self.result


class DaemonClient:
    """A connection to the daemon, with its I/O on a worker thread.

    Main-thread safe: `connect`, `send`, `request`, `drain`, `close` and the `state`/`welcome`
    properties never block on the socket.
    """

    def __init__(
        self,
        socket_path: str | None = None,
        tcp: tuple[str, int] | None = None,
        client_name: str = protocol.CLIENT_NAME,
        max_queue: int = 0,
    ) -> None:
        self.socket_path = socket_path
        self.tcp = tcp
        self.client_name = client_name
        #: Decoded `ServerMessage`s in arrival order (`Event`s, and `Response`s nobody awaited).
        self.events: queue.Queue = queue.Queue(maxsize=max_queue)

        self._lock = threading.Lock()
        self._state = State.IDLE
        self._error: str | None = None
        self._error_exc: ClientError | None = None
        self._welcome: Welcome | None = None
        self._transport = ""
        self._sock: socket.socket | None = None
        self._outbox: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._settled = threading.Event()  # connected or failed
        self._pending: dict[int, _Pending] = {}
        self._next_id = 1

    # -- state ------------------------------------------------------------------------

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def error(self) -> str | None:
        """The failure message, once `state` is `FAILED`."""
        with self._lock:
            return self._error

    @property
    def welcome(self) -> Welcome | None:
        with self._lock:
            return self._welcome

    @property
    def transport(self) -> str:
        """`"unix"` or `"tcp"` once connected, for the Connection panel."""
        with self._lock:
            return self._transport

    @property
    def connected(self) -> bool:
        return self.state == State.CONNECTED

    # -- lifecycle --------------------------------------------------------------------

    def connect(self) -> None:
        """Start the worker, which connects and handshakes. Returns immediately."""
        if self._thread is not None and self._thread.is_alive():
            raise ClientError("already connected or connecting")
        self._stop.clear()
        self._connected.clear()
        self._settled.clear()
        with self._lock:
            self._state = State.CONNECTING
            self._error = None
            self._error_exc = None
            self._welcome = None
        self._thread = threading.Thread(target=self._run, name="mocap-blender-io", daemon=True)
        self._thread.start()

    def wait_until_connected(
        self, timeout: float = 5.0, cancel: CancelToken | None = None
    ) -> Welcome:
        """Block until the handshake settles. Only for worker/scripted use, never the UI."""
        deadline = time.monotonic() + timeout
        while not self._settled.wait(_WAIT_TICK):
            if cancel is not None and cancel.cancelled:
                raise Cancelled("connect cancelled")
            if time.monotonic() > deadline:
                self.close()
                raise ClientError(f"the daemon did not answer within {timeout} s")
        welcome = self.welcome
        if welcome is None:
            with self._lock:
                exc = self._error_exc
                reason = self._error
            raise exc if exc is not None else ClientError(reason or "connection failed")
        return welcome

    def close(self) -> None:
        """Stop the worker and close the socket. Safe to call more than once."""
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        self._settled.set()
        with self._lock:
            if self._state != State.FAILED:
                self._state = State.CLOSED

    # -- sending ----------------------------------------------------------------------

    def send(self, message: Any) -> None:
        """Queue one `ClientMessage` for the worker to write. Never blocks."""
        self._outbox.put(wire.encode_message(message))

    def request(self, command: Any) -> int:
        """Send a `Request` and return its id; the `Response` arrives on `events`."""
        request_id = self._claim_id()
        self.send(protocol.request(request_id, command))
        return request_id

    def request_response(self, command: Any) -> _Pending:
        """Send a `Request` and get a handle the worker resolves with the reply."""
        request_id = self._claim_id()
        pending = _Pending()
        with self._lock:
            self._pending[request_id] = pending
        self.send(protocol.request(request_id, command))
        return pending

    def call(self, command: Any, timeout: float = 10.0, cancel: CancelToken | None = None) -> Any:
        """Request/response round trip. Blocking, so never call it on the main thread."""
        return self.request_response(command).wait(timeout=timeout, cancel=cancel)

    def push_frame(self, session: int, frame: Any) -> None:
        self.send(protocol.push_frame(session, frame))

    # -- capability-gated commands ----------------------------------------------------

    def supports(self, capability: str) -> bool:
        """Whether the handshake advertised `capability`; `False` before it has landed."""
        welcome = self.welcome
        return welcome is not None and welcome.has(capability)

    def describe_rig(
        self,
        skeleton_id: str = protocol.CANONICAL_SKELETON,
        session: int | None = None,
        timeout: float = 10.0,
        cancel: CancelToken | None = None,
    ) -> protocol.RigDescription:
        """`Command::DescribeRig`, gated on the capability. Blocking: never the main thread.

        Raises `Unsupported` -- without sending anything -- when this daemon did not advertise
        `describe_rig`, and `ClientError` with the daemon's own message when it refuses the
        skeleton id or the session.
        """
        if not self.supports(protocol.CAPABILITY_DESCRIBE_RIG):
            raise Unsupported(
                "this daemon does not advertise 'describe_rig', so it cannot describe its rig; "
                "a bake against it has no joint groups and becomes one body layer"
            )
        reply = self.call(
            protocol.Commands.describe_rig(skeleton_id, session),
            timeout=timeout,
            cancel=cancel,
        )
        name = protocol.variant_name(reply)
        if name != "Rig":
            raise ClientError(f"expected Reply::Rig for DescribeRig, got {name}")
        return protocol.rig_description(protocol.variant_payload(reply))

    def request_describe_rig(
        self, skeleton_id: str = protocol.CANONICAL_SKELETON, session: int | None = None
    ) -> int | None:
        """Queue a `DescribeRig` and return its request id, or `None` if it is not supported.

        Non-blocking, so this is the main thread's path: the `Reply::Rig` arrives on `events`
        and `runtime.Runtime` adopts it, the way it adopts `SessionCreated`.
        """
        if not self.supports(protocol.CAPABILITY_DESCRIBE_RIG):
            return None
        return self.request(protocol.Commands.describe_rig(skeleton_id, session))

    def _claim_id(self) -> int:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        return request_id

    # -- receiving --------------------------------------------------------------------

    def drain(self, limit: int = 256) -> list[Any]:
        """Pop up to `limit` queued messages, in arrival order. For the main-thread timer."""
        out: list[Any] = []
        for _ in range(limit):
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                break
        return out

    def drain_iter(self) -> Iterator[Any]:
        while True:
            try:
                yield self.events.get_nowait()
            except queue.Empty:
                return

    def wait_for(
        self,
        predicate: Callable[[Any], bool],
        timeout: float = 10.0,
        cancel: CancelToken | None = None,
    ) -> Any:
        """Drain until a message matches. Blocking: worker/scripted use only."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                message = self.events.get(timeout=_WAIT_TICK)
            except queue.Empty:
                message = None
            if message is not None and predicate(message):
                return message
            if cancel is not None and cancel.cancelled:
                raise Cancelled("wait cancelled")
            if time.monotonic() > deadline:
                raise ClientError(f"no matching message within {timeout} s")
            if self.state in (State.FAILED, State.CLOSED) and self.events.empty():
                raise ConnectionClosed(self.error or "the connection closed while waiting")

    # -- worker -----------------------------------------------------------------------

    def _run(self) -> None:
        try:
            sock, transport = self._open_socket()
        except OSError as exc:
            self._fail(f"cannot reach the daemon: {exc}")
            return
        self._sock = sock
        with self._lock:
            self._transport = transport
        reader = wire.FrameReader()
        try:
            self._handshake(sock, reader)
        except ClientError as exc:
            self._fail(str(exc), exc)
            self._shutdown_socket(sock)
            return
        except (OSError, wire.WireError) as exc:
            self._fail(f"handshake failed: {exc}")
            self._shutdown_socket(sock)
            return

        with self._lock:
            self._state = State.CONNECTED
        self._connected.set()
        self._settled.set()
        try:
            self._pump(sock, reader)
        except (OSError, wire.WireError, ClientError) as exc:
            self._fail(f"connection lost: {exc}")
        finally:
            self._shutdown_socket(sock)
            with self._lock:
                if self._state == State.CONNECTED:
                    self._state = State.CLOSED
            self._settled.set()
            self._abandon_pending()

    def _open_socket(self) -> tuple[socket.socket, str]:
        """Unix domain socket first, TCP loopback as the fallback (SPEC, "Connection")."""
        errors = []
        path = self.socket_path if self.socket_path is not None else default_socket_path()
        if path and hasattr(socket, "AF_UNIX"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(2.0)
                sock.connect(path)
                sock.settimeout(_POLL_INTERVAL)
                return sock, "unix"
            except OSError as exc:
                sock.close()
                errors.append(f"unix socket {path}: {exc}")
        if self.tcp is not None:
            host, port = self.tcp
            try:
                sock = socket.create_connection((host, port), timeout=2.0)
                sock.settimeout(_POLL_INTERVAL)
                return sock, "tcp"
            except OSError as exc:
                errors.append(f"tcp {host}:{port}: {exc}")
        raise OSError("; ".join(errors) or "no transport configured")

    def _handshake(self, sock: socket.socket, reader: wire.FrameReader) -> None:
        sock.sendall(wire.encode_message(protocol.hello(self.client_name)))
        message = self._read_one(sock, reader, timeout=5.0)
        kind = protocol.server_message_kind(message)
        if kind == "Refused":
            payload = protocol.variant_payload(message)
            reason = payload.get("reason", "no reason given")
            # Branch on the discriminant rather than the wording: `reason` is free text the
            # daemon may reword without that being a protocol change.
            if protocol.refusal_kind(payload) == protocol.REFUSAL_INCOMPATIBLE_VERSION:
                raise VersionMismatch(
                    f"the daemon refused this client: {reason}. "
                    f"The addon speaks protocol {protocol.PROTOCOL_VERSION[0]}."
                    f"{protocol.PROTOCOL_VERSION[1]}; install a matching daemon build."
                )
            raise HandshakeError(f"the daemon refused this client: {reason}")
        if kind != "Welcome":
            raise HandshakeError(f"expected Welcome as the first message, got {kind}")
        body = protocol.variant_payload(message)
        version = tuple(body.get("protocol", (0, 0)))
        welcome = Welcome(version, body.get("server", "?"), body.get("capabilities", ()))
        if not protocol.compatible(protocol.PROTOCOL_VERSION, version):
            raise VersionMismatch(
                f"the daemon speaks protocol {version[0]}.{version[1]} but this addon speaks "
                f"{protocol.PROTOCOL_VERSION[0]}.{protocol.PROTOCOL_VERSION[1]}; "
                "update whichever is older."
            )
        with self._lock:
            self._welcome = welcome

    def _read_one(self, sock: socket.socket, reader: wire.FrameReader, timeout: float) -> Any:
        """Read one framed message, reassembling across however many chunks it takes."""
        deadline = time.monotonic() + timeout
        while True:
            body = reader.next_frame()
            if body is not None:
                return wire.decode_body(body)
            if self._stop.is_set():
                raise ClientError("closed while waiting for a message")
            try:
                chunk = sock.recv(65536)
            except (socket.timeout, TimeoutError):
                chunk = b""
            except OSError as exc:
                raise ConnectionClosed(f"socket error: {exc}") from exc
            else:
                if not chunk:
                    # Clean EOF is only clean on a frame boundary.
                    reader.finish()
                    raise ConnectionClosed("the daemon closed the connection")
            reader.feed(chunk)
            if time.monotonic() > deadline:
                raise ClientError(f"no message within {timeout} s")

    def _pump(self, sock: socket.socket, reader: wire.FrameReader) -> None:
        while not self._stop.is_set():
            self._flush_outbox(sock)
            try:
                chunk = sock.recv(65536)
            except (socket.timeout, TimeoutError):
                continue
            except OSError as exc:
                if self._stop.is_set():
                    return
                raise ConnectionClosed(f"socket error: {exc}") from exc
            if not chunk:
                reader.finish()  # raises if the daemon died mid-frame
                raise ConnectionClosed("the daemon closed the connection")
            reader.feed(chunk)
            for body in reader.frames():
                self._dispatch(wire.decode_body(body))

    def _flush_outbox(self, sock: socket.socket) -> None:
        while True:
            try:
                data = self._outbox.get_nowait()
            except queue.Empty:
                return
            sock.sendall(data)

    def _dispatch(self, message: Any) -> None:
        """Resolve an awaited `Response`, else hand the message to the main-thread queue."""
        if protocol.server_message_kind(message) == "Response":
            body = protocol.variant_payload(message)
            with self._lock:
                pending = self._pending.pop(body.get("id"), None)
            if pending is not None:
                result = body.get("result")
                # `Result<Reply, String>` is externally tagged: {"Ok": reply} / {"Err": msg}.
                if isinstance(result, dict) and "Err" in result:
                    pending.error = str(result["Err"])
                elif isinstance(result, dict) and "Ok" in result:
                    pending.result = result["Ok"]
                else:
                    pending.error = f"malformed response result: {result!r}"
                pending.done.set()
                return
        self.events.put(message)

    def _fail(self, message: str, exc: ClientError | None = None) -> None:
        with self._lock:
            self._state = State.FAILED
            self._error = message
            self._error_exc = exc if exc is not None else ClientError(message)
        self._settled.set()
        self._abandon_pending()

    def _abandon_pending(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
            reason = self._error or "the connection closed"
        for item in pending.values():
            item.error = reason
            item.done.set()

    @staticmethod
    def _shutdown_socket(sock: socket.socket) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    # -- context manager --------------------------------------------------------------

    def __enter__(self) -> "DaemonClient":
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
