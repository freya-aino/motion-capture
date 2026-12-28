"""A mock daemon that speaks the real byte format, for the client tests.

It is deliberately byte-level: it frames with the same little-endian 4-byte prefix and encodes
with this package's CBOR codec, so a test failure means the client and `mocap-core/src/wire.rs`
disagree, not that a Python stub drifted.
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import uuid
from typing import Any, Callable

from mocap_blender import protocol, wire

__all__ = ["MockDaemon"]

SERVER_NAME = "mocap-daemon 0.1.0"
CAPABILITIES = [
    "frames",
    "poses",
    "engine",
    "governor",
    "takes",
    "bvh",
    "gltf",
    "bake",
    "accepts_3d_only",
    # `DMN-13`'s additive command, which the real daemon advertises and the addon now sends
    # (`ADD-8`). `test_daemon_launch.py` holds this list to the real `CAPABILITIES`.
    "describe_rig",
    # `ADD-3`: the daemon honours `Command::Bake`'s `reduce` and sends `Event::BakeKeys` before
    # the pose stream. A mock advertising it must answer for it -- the handlers in
    # `test_headless_blender.py` send a key set, and a `capabilities=` list without this name
    # is how a test stands in for a daemon that bakes dense.
    "bake_reduce",
    # `CORE-13`: `SessionOptions::target` may carry an inline armature. This mock advertises the
    # name because the real daemon does and `test_daemon_launch.py` holds the two lists equal,
    # **not** because this mock builds a rig from one -- it stores whatever `target` it is sent
    # and answers `DescribeRig` from the canonical rig either way. The addon sends one since
    # `ADD-12`; the tests that care use their own handlers.
    "session_armature",
    # `DMN-21`: `SessionOptions::align` and the `Assist` stream. Advertised because the real
    # daemon does, and **not** honoured: this mock aligns nothing and never sends an assist. The
    # addon asks for alignment since `ADD-2` (the Mode panel's Physics alignment), and what the
    # mock does with the request is whatever a test's handler does. `align_rapier` is absent, as it is from a daemon built
    # without the solver, which is the one this suite launches.
    "session_align",
    # `ADD-2`: `StreamKind::Body` and `Event::Body`. Advertised because the real daemon does,
    # and **not** honoured by this mock itself: it simulates no body. The UI session's handler
    # sends one by hand, and a `capabilities=` list without this name is a daemon the addon
    # must not name the stream to.
    "body_stream",
]


class MockDaemon:
    """One-connection daemon stand-in.

    Parameters
    ----------
    protocol_version:
        Version sent in `Welcome`. Use a different major number to exercise the mismatch path.
    refuse:
        When set, answer `Hello` with `ServerMessage::Refused { kind, reason }` instead.
    refuse_kind:
        The refusal's cause; `None` omits the field, as a daemon predating it would.
    handler:
        ``handler(daemon, message)`` called for each decoded `ClientMessage` after the
        handshake. Use `daemon.send` / `daemon.send_bytes` to answer.
    unix:
        Listen on a Unix domain socket (the default). Otherwise TCP on loopback.
    chunk_size:
        Split every outgoing write into pieces this big, to prove the client reassembles frames.
    capabilities:
        The capability list sent in `Welcome`. The default is `CAPABILITIES`; pass a list
        without `describe_rig` to stand in for a daemon that predates an additive command, which
        a client must then not send at all.
    """

    def __init__(
        self,
        protocol_version: tuple[int, int] = protocol.PROTOCOL_VERSION,
        refuse: str | None = None,
        refuse_kind: str | None = "IncompatibleVersion",
        handler: Callable[["MockDaemon", Any], None] | None = None,
        unix: bool = True,
        chunk_size: int | None = None,
        capabilities=None,
    ) -> None:
        self.protocol_version = protocol_version
        self.refuse = refuse
        self.refuse_kind = refuse_kind
        self.handler = handler
        self.chunk_size = chunk_size
        self.capabilities = list(CAPABILITIES if capabilities is None else capabilities)
        self.received: list[Any] = []
        self.hello: Any = None
        self._conn: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self.ready = threading.Event()
        #: Set once the handshake has been answered.
        self.handshaked = threading.Event()

        if unix:
            self.socket_path = os.path.join(
                tempfile.gettempdir(), f"mocap-mock-{uuid.uuid4().hex[:12]}.sock"
            )
            self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._listener.bind(self.socket_path)
            self.address = None
        else:
            self.socket_path = None
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._listener.bind(("127.0.0.1", 0))
            self.address = self._listener.getsockname()
        self._listener.listen(1)
        self._listener.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, name="mock-daemon", daemon=True)

    # -- lifecycle --------------------------------------------------------------------

    def start(self) -> "MockDaemon":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)
        for sock in (self._conn, self._listener):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        if self.socket_path and os.path.exists(self.socket_path):
            os.unlink(self.socket_path)

    def __enter__(self) -> "MockDaemon":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # -- writing ----------------------------------------------------------------------

    def send(self, message: Any) -> None:
        """Frame and send one `ServerMessage`."""
        self.send_bytes(wire.encode_message(message))

    def send_bytes(self, data: bytes) -> None:
        """Send raw bytes, honouring `chunk_size`."""
        conn = self._conn
        if conn is None:
            raise RuntimeError("no client connected yet")
        step = self.chunk_size or len(data) or 1
        with self._send_lock:
            for start in range(0, len(data), step):
                conn.sendall(data[start : start + step])

    def send_truncated(self, message: Any, keep: int) -> None:
        """Send only the first `keep` bytes of a framed message, then close: a dead daemon."""
        self.send_bytes(wire.encode_message(message)[:keep])
        self.close_connection()

    def close_connection(self) -> None:
        conn = self._conn
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
            self._conn = None

    def event(self, event: Any) -> None:
        self.send({"Event": event})

    def respond(self, request_id: int, reply: Any) -> None:
        self.send({"Response": {"id": request_id, "result": {"Ok": reply}}})

    def respond_err(self, request_id: int, message: str) -> None:
        self.send({"Response": {"id": request_id, "result": {"Err": message}}})

    # -- serving ----------------------------------------------------------------------

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                return
            self._conn = conn
            conn.settimeout(0.1)
            self.ready.set()
            self._handle(conn)
            return

    def _handle(self, conn: socket.socket) -> None:
        reader = wire.FrameReader()
        handshake_done = False
        while not self._stop.is_set():
            try:
                chunk = conn.recv(65536)
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                return
            if not chunk:
                return
            reader.feed(chunk)
            for body in reader.frames():
                message = wire.decode_body(body)
                if not handshake_done:
                    self.hello = message
                    self._answer_hello()
                    handshake_done = True
                    self.handshaked.set()
                    if self.refuse is not None:
                        return
                    continue
                self.received.append(message)
                if self.handler is not None:
                    self.handler(self, message)

    def _answer_hello(self) -> None:
        if self.refuse is not None:
            body = {"reason": self.refuse}
            if self.refuse_kind is not None:
                body["kind"] = self.refuse_kind
            self.send({"Refused": body})
            return
        self.send(
            {
                "Welcome": {
                    "protocol": list(self.protocol_version),
                    "server": SERVER_NAME,
                    "capabilities": list(self.capabilities),
                }
            }
        )
