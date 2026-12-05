//! Blocking client for the daemon protocol (used by the CLI and the tests; the Blender addon
//! implements the same protocol in Python).

use mocap_core::calibration::Calibration;
use mocap_core::protocol::{
    ClientMessage, Command, Event, PROTOCOL_VERSION, Reply, ServerMessage, SessionId,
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
    #[error("daemon refused the connection: {0}")]
    Refused(String),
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
            Some(ServerMessage::Welcome {
                server,
                capabilities,
                ..
            }) => Ok(Client {
                stream,
                next_id: 1,
                events: VecDeque::new(),
                server,
                capabilities,
            }),
            Some(ServerMessage::Refused { reason }) => Err(ClientError::Refused(reason)),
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
