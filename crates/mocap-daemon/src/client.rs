//! Blocking client for the daemon protocol (used by the CLI and the tests; the Blender addon
//! implements the same protocol in Python).

use mocap_core::calibration::Calibration;
use mocap_core::protocol::{
    ClientMessage, Command, Event, PROTOCOL_VERSION, RefusalKind, Reply, ServerMessage, SessionId,
};
use mocap_core::stream::Frame;
use mocap_core::wire::{self, WireError};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("connect: {0}")]
    Connect(std::io::Error),
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error("daemon refused the connection: {reason}")]
    Refused { kind: RefusalKind, reason: String },
    #[error(
        "daemon speaks protocol {}.{}, which is incompatible with this client's {}.{}",
        server.0,
        server.1,
        PROTOCOL_VERSION.0,
        PROTOCOL_VERSION.1
    )]
    Incompatible { server: (u16, u16) },
    #[error("daemon closed the connection")]
    Closed,
    #[error("unexpected message: {0}")]
    Unexpected(String),
    #[error("request failed: {0}")]
    Failed(String),
}

enum Stream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
}

impl Stream {
    fn set_read_timeout(&self, t: Option<Duration>) -> std::io::Result<()> {
        match self {
            Stream::Tcp(s) => s.set_read_timeout(t),
            #[cfg(unix)]
            Stream::Unix(s) => s.set_read_timeout(t),
        }
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Stream::Unix(s) => s.read(buf),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Stream::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Stream::Unix(s) => s.flush(),
        }
    }
}

pub struct Client {
    stream: Stream,
    next_id: u64,
    events: VecDeque<Event>,
    pub server: String,
    pub capabilities: Vec<String>,
    /// Protocol version the daemon answered with. Checked against [`PROTOCOL_VERSION`] during
    /// the handshake, so it is always compatible with this client's.
    pub protocol: (u16, u16),
}

impl Client {
    pub fn connect_tcp(addr: SocketAddr, name: &str) -> Result<Client, ClientError> {
        let s = TcpStream::connect(addr).map_err(ClientError::Connect)?;
        s.set_nodelay(true).map_err(ClientError::Connect)?;
        Self::handshake(Stream::Tcp(s), name)
    }

    #[cfg(unix)]
    pub fn connect_unix(path: &Path, name: &str) -> Result<Client, ClientError> {
        let s = std::os::unix::net::UnixStream::connect(path).map_err(ClientError::Connect)?;
        Self::handshake(Stream::Unix(s), name)
    }

    /// `tcp:HOST:PORT` or a socket path.
    pub fn connect(target: &str, name: &str) -> Result<Client, ClientError> {
        if let Some(a) = target.strip_prefix("tcp:") {
            let addr = a.parse().map_err(|e| {
                ClientError::Connect(std::io::Error::new(std::io::ErrorKind::InvalidInput, e))
            })?;
            return Self::connect_tcp(addr, name);
        }
        #[cfg(unix)]
        {
            Self::connect_unix(Path::new(target), name)
        }
        #[cfg(not(unix))]
        {
            Err(ClientError::Connect(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "socket paths need Unix; use tcp:HOST:PORT",
            )))
        }
    }

    fn handshake(mut stream: Stream, name: &str) -> Result<Client, ClientError> {
        wire::write_message(
            &mut stream,
            &ClientMessage::Hello {
                protocol: PROTOCOL_VERSION,
                client: name.into(),
            },
        )?;
        match wire::read_message::<_, ServerMessage>(&mut stream)? {
            // Version negotiation cuts both ways: the daemon refuses an incompatible client, and
            // the client checks the version the daemon answered with rather than trusting the
            // Welcome. A daemon that accepted a handshake it should have refused would otherwise
            // be found out only when a message failed to decode.
            Some(ServerMessage::Welcome { protocol, .. })
                if !mocap_core::stream::compatible(PROTOCOL_VERSION, protocol) =>
            {
                Err(ClientError::Incompatible { server: protocol })
            }
            Some(ServerMessage::Welcome {
                protocol,
                server,
                capabilities,
            }) => Ok(Client {
                stream,
                next_id: 1,
                events: VecDeque::new(),
                server,
                capabilities,
                protocol,
            }),
            Some(ServerMessage::Refused { kind, reason }) => {
                Err(ClientError::Refused { kind, reason })
            }
            Some(other) => Err(ClientError::Unexpected(format!("{other:?}"))),
            None => Err(ClientError::Closed),
        }
    }

    /// Send a command and wait for its reply; events arriving meanwhile are buffered.
    pub fn request(&mut self, command: Command) -> Result<Reply, ClientError> {
        let id = self.next_id;
        self.next_id += 1;
        wire::write_message(&mut self.stream, &ClientMessage::Request { id, command })?;
        self.stream
            .set_read_timeout(None)
            .map_err(ClientError::Connect)?;
        loop {
            match wire::read_message::<_, ServerMessage>(&mut self.stream)? {
                Some(ServerMessage::Response { id: rid, result }) if rid == id => {
                    return result.map_err(ClientError::Failed);
                }
                Some(ServerMessage::Event(e)) => self.events.push_back(e),
                Some(other) => return Err(ClientError::Unexpected(format!("{other:?}"))),
                None => return Err(ClientError::Closed),
            }
        }
    }

    pub fn push_frame(&mut self, session: SessionId, frame: Frame) -> Result<(), ClientError> {
        wire::write_message(
            &mut self.stream,
            &ClientMessage::PushFrame { session, frame },
        )?;
        Ok(())
    }

    pub fn push_calibration(
        &mut self,
        session: SessionId,
        calibration: Calibration,
    ) -> Result<(), ClientError> {
        wire::write_message(
            &mut self.stream,
            &ClientMessage::PushCalibration {
                session,
                calibration,
            },
        )?;
        Ok(())
    }

    /// Next event, waiting up to `timeout`; `Ok(None)` on timeout.
    pub fn next_event(&mut self, timeout: Duration) -> Result<Option<Event>, ClientError> {
        if let Some(e) = self.events.pop_front() {
            return Ok(Some(e));
        }
        self.stream
            .set_read_timeout(Some(timeout.max(Duration::from_millis(1))))
            .map_err(ClientError::Connect)?;
        match wire::read_message::<_, ServerMessage>(&mut self.stream) {
            Ok(Some(ServerMessage::Event(e))) => Ok(Some(e)),
            Ok(Some(other)) => Err(ClientError::Unexpected(format!("{other:?}"))),
            Ok(None) => Err(ClientError::Closed),
            Err(WireError::Io(e))
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::protocol::{Reply, SessionState};
    use std::net::TcpListener;
    use std::sync::mpsc;

    /// A scripted daemon: accepts one connection and hands it to `f`. Returns the address and
    /// the receiver `f` reports the client's messages on.
    fn fake_daemon(
        f: impl FnOnce(&mut TcpStream, &mpsc::Sender<ClientMessage>) + Send + 'static,
    ) -> (SocketAddr, mpsc::Receiver<ClientMessage>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            f(&mut s, &tx);
        });
        (addr, rx)
    }

    /// Reads one client message and reports it, so a test can assert what was sent.
    fn expect_message(s: &mut TcpStream, tx: &mpsc::Sender<ClientMessage>) -> ClientMessage {
        let m = wire::read_message::<_, ClientMessage>(s)
            .expect("read")
            .expect("a message");
        let _ = tx.send(m.clone());
        m
    }

    fn send(s: &mut TcpStream, m: &ServerMessage) {
        wire::write_message(s, m).expect("write");
        s.flush().expect("flush");
    }

    fn welcome() -> ServerMessage {
        ServerMessage::Welcome {
            protocol: PROTOCOL_VERSION,
            server: "fake-daemon 0.1.0".into(),
            capabilities: vec!["frames".into(), "poses".into()],
        }
    }

    #[test]
    fn the_handshake_sends_hello_and_keeps_what_the_welcome_carries() {
        let (addr, rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            // Hold the connection open so the client is not torn down mid-assertion.
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let c = Client::connect_tcp(addr, "unit-test").expect("connect");
        assert_eq!(c.server, "fake-daemon 0.1.0");
        assert_eq!(c.capabilities, ["frames", "poses"]);
        assert_eq!(c.protocol, PROTOCOL_VERSION);
        match rx.recv().expect("hello") {
            ClientMessage::Hello { protocol, client } => {
                assert_eq!(
                    protocol, PROTOCOL_VERSION,
                    "the client declares its version"
                );
                assert_eq!(client, "unit-test");
            }
            other => panic!("the first message must be Hello: {other:?}"),
        }
    }

    /// A minor-version difference is compatible in both directions (mocap-core's `compatible`),
    /// so the client must accept a daemon that is ahead or behind within the same major.
    #[test]
    fn a_minor_version_difference_is_accepted() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Welcome {
                    protocol: (PROTOCOL_VERSION.0, PROTOCOL_VERSION.1 + 7),
                    server: "newer".into(),
                    capabilities: vec![],
                },
            );
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let c = Client::connect_tcp(addr, "unit-test").expect("connect");
        assert_eq!(c.protocol, (PROTOCOL_VERSION.0, PROTOCOL_VERSION.1 + 7));
    }

    /// The other half of version negotiation: a daemon that answers with another major version
    /// is rejected by the client, instead of being trusted until a message fails to decode.
    #[test]
    fn an_incompatible_major_version_in_the_welcome_is_rejected() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Welcome {
                    protocol: (PROTOCOL_VERSION.0 + 99, 0),
                    server: "from-the-future".into(),
                    capabilities: vec![],
                },
            );
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        match Client::connect_tcp(addr, "unit-test") {
            Err(ClientError::Incompatible { server }) => {
                assert_eq!(server, (PROTOCOL_VERSION.0 + 99, 0));
            }
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn a_refusal_is_surfaced_with_its_reason() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Refused {
                    kind: RefusalKind::IncompatibleVersion,
                    reason: "protocol 99.0 is incompatible with the daemon's 1.0".into(),
                },
            );
        });
        match Client::connect_tcp(addr, "old") {
            // The kind is what a client branches on; the reason is free text, passed through
            // verbatim rather than matched on its wording.
            Err(ClientError::Refused { kind, reason }) => {
                assert_eq!(kind, RefusalKind::IncompatibleVersion);
                assert!(reason.starts_with("protocol 99.0"));
            }
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn anything_other_than_welcome_or_refused_is_unexpected() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Response {
                    id: 1,
                    result: Ok(Reply::Ok),
                },
            );
        });
        assert!(matches!(
            Client::connect_tcp(addr, "x"),
            Err(ClientError::Unexpected(_))
        ));
    }

    #[test]
    fn a_daemon_that_hangs_up_during_the_handshake_is_reported_as_closed() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            let _ = s.shutdown(std::net::Shutdown::Both);
        });
        assert!(matches!(
            Client::connect_tcp(addr, "x"),
            Err(ClientError::Closed)
        ));
    }

    #[test]
    fn connect_routes_tcp_targets_and_rejects_malformed_ones() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let c = Client::connect(&format!("tcp:{addr}"), "unit-test").expect("connect");
        assert_eq!(c.server, "fake-daemon 0.1.0");
        for bad in ["tcp:not-an-address", "tcp:127.0.0.1", "tcp:"] {
            assert!(
                matches!(Client::connect(bad, "x"), Err(ClientError::Connect(_))),
                "{bad} must not parse"
            );
        }
    }

    #[test]
    fn a_request_waits_for_its_own_reply_and_buffers_events_meanwhile() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            expect_message(s, tx);
            // Two events arrive before the answer and must not be mistaken for it.
            for state in [SessionState::Capturing, SessionState::Finished] {
                send(
                    s,
                    &ServerMessage::Event(Event::SessionState { session: 1, state }),
                );
            }
            send(
                s,
                &ServerMessage::Response {
                    id: 1,
                    result: Ok(Reply::SessionCreated { session: 42 }),
                },
            );
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Response {
                    id: 2,
                    result: Err("no session 42".into()),
                },
            );
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let mut c = Client::connect_tcp(addr, "unit-test").expect("connect");
        assert_eq!(
            c.request(Command::Status).expect("reply"),
            Reply::SessionCreated { session: 42 }
        );
        // The events that arrived while waiting were kept, in order, and come out first.
        for want in [SessionState::Capturing, SessionState::Finished] {
            match c.next_event(Duration::from_millis(1)).expect("event") {
                Some(Event::SessionState { state, .. }) => assert_eq!(state, want),
                other => panic!("{other:?}"),
            }
        }
        // A failed request surfaces the daemon's message, not a transport error. Request ids
        // increment, so the second request is id 2.
        match c.request(Command::Status) {
            Err(ClientError::Failed(e)) => assert_eq!(e, "no session 42"),
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    /// A reply carrying someone else's id cannot be matched to a request, so it is reported
    /// rather than dropped: ids are client-generated and sequential, so this means the daemon
    /// (or something in between) is out of step.
    #[test]
    fn a_reply_with_the_wrong_id_is_reported() {
        let (addr, _rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Response {
                    id: 99,
                    result: Ok(Reply::Ok),
                },
            );
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let mut c = Client::connect_tcp(addr, "unit-test").expect("connect");
        assert!(matches!(
            c.request(Command::Status),
            Err(ClientError::Unexpected(_))
        ));
    }

    #[test]
    fn next_event_times_out_without_closing_the_connection() {
        let (addr, rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            // Stay silent, then answer, so the client must survive the timeout to see it.
            expect_message(s, tx);
            send(
                s,
                &ServerMessage::Event(Event::Progress {
                    job: 3,
                    done: 1,
                    total: 2,
                }),
            );
            let _ = wire::read_message::<_, ClientMessage>(s);
        });
        let mut c = Client::connect_tcp(addr, "unit-test").expect("connect");
        assert_eq!(
            c.next_event(Duration::from_millis(20)).expect("no error"),
            None
        );
        // A zero timeout is clamped to something a socket accepts rather than meaning "forever".
        assert_eq!(c.next_event(Duration::ZERO).expect("no error"), None);
        c.push_calibration(1, Calibration::default()).expect("push");
        let _ = rx.recv().expect("hello");
        assert!(matches!(
            rx.recv().expect("calibration"),
            ClientMessage::PushCalibration { session: 1, .. }
        ));
        match c.next_event(Duration::from_secs(10)).expect("no error") {
            Some(Event::Progress { job: 3, .. }) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn pushed_frames_go_out_as_push_frame_messages() {
        let (addr, rx) = fake_daemon(|s, tx| {
            expect_message(s, tx);
            send(s, &welcome());
            expect_message(s, tx);
        });
        let mut c = Client::connect_tcp(addr, "unit-test").expect("connect");
        c.push_frame(5, Frame::new("push", 1, 0.5)).expect("push");
        let _ = rx.recv().expect("hello");
        match rx.recv().expect("frame") {
            ClientMessage::PushFrame { session, frame } => {
                assert_eq!(session, 5);
                assert_eq!((frame.frame_index, frame.timestamp), (1, 0.5));
            }
            other => panic!("{other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_missing_socket_path_is_a_connect_error() {
        let p = std::env::temp_dir().join("mocap-no-such-daemon.sock");
        let _ = std::fs::remove_file(&p);
        assert!(matches!(
            Client::connect(p.to_str().expect("utf-8"), "x"),
            Err(ClientError::Connect(_))
        ));
    }
}
