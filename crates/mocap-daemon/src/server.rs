//! Socket server: listeners, connections, the handshake and request dispatch.
//!
//! Transports: a Unix domain socket (Unix) and/or a TCP listener restricted to loopback
//! (every platform; the fallback where Unix sockets are unavailable). Remote daemons are out of
//! scope (open question in SPEC.md), so non-loopback TCP addresses are refused.

use crate::governor::{GpuProbe, NoGpu, Tier, reserve_tier};
use crate::jobs::{Job, JobKind};
use crate::pipeline::{StageFactory, default_stages};
use crate::queue::{Policy, Queue};
use crate::session::{Outbox, Session, SessionEnv};
use mocap_core::mode::LiveBudget;
use mocap_core::protocol::{
    ClientMessage, Command, DaemonStatus, PROTOCOL_VERSION, Reply, ServerMessage, SessionId,
};
use mocap_core::stream::compatible;
use mocap_core::wire;
use mocap_rig::Rig;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const SERVER_NAME: &str = concat!("mocap-daemon ", env!("CARGO_PKG_VERSION"));

/// What the daemon advertises in the handshake.
pub const CAPABILITIES: [&str; 9] = [
    "frames",
    "poses",
    "engine",
    "governor",
    "takes",
    "bvh",
    "gltf",
    "bake",
    "accepts_3d_only",
];

pub struct DaemonConfig {
    pub socket: Option<PathBuf>,
    pub tcp: Option<SocketAddr>,
    pub budget: LiveBudget,
    pub sim_hz: f32,
    /// Model tiers, largest first (the default pipeline needs no GPU memory).
    pub tiers: Vec<Tier>,
    pub queue_capacity: usize,
    pub rig: Arc<Rig>,
    pub stages: Arc<StageFactory>,
    pub gpu: Arc<dyn Fn() -> Box<dyn GpuProbe> + Send + Sync>,
}

impl DaemonConfig {
    pub fn new(rig: Rig) -> DaemonConfig {
        DaemonConfig {
            socket: None,
            tcp: None,
            budget: LiveBudget::default(),
            sim_hz: 60.0,
            tiers: vec![Tier {
                name: "canonical".into(),
                vram_bytes: 0,
            }],
            queue_capacity: 8,
            rig: Arc::new(rig),
            stages: Arc::new(default_stages),
            gpu: Arc::new(|| Box::new(NoGpu)),
        }
    }

    /// Default socket path: `$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir.
    pub fn default_socket() -> PathBuf {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("mocap.sock")
    }
}

struct Inner {
    config: DaemonConfig,
    sessions: Mutex<BTreeMap<SessionId, Arc<Session>>>,
    jobs: Mutex<BTreeMap<u64, Arc<Job>>>,
    next_id: AtomicU64,
    next_conn: AtomicU64,
    started: Instant,
    shutdown: AtomicBool,
}

/// A running daemon.
pub struct Daemon {
    inner: Arc<Inner>,
    threads: Vec<JoinHandle<()>>,
    pub tcp_addr: Option<SocketAddr>,
    pub socket: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("bind {0}: {1}")]
    Bind(String, std::io::Error),
    #[error("refusing non-loopback address {0} (remote daemons are not supported)")]
    NotLoopback(SocketAddr),
    #[error("no listener configured (socket or tcp)")]
    NoListener,
}

trait Conn: Read + Write + Send {
    fn split(&self) -> std::io::Result<Box<dyn Conn>>;
    fn shutdown(&self);
    fn set_blocking(&self) -> std::io::Result<()>;
}

impl Conn for TcpStream {
    fn split(&self) -> std::io::Result<Box<dyn Conn>> {
        Ok(Box::new(self.try_clone()?))
    }
    fn set_blocking(&self) -> std::io::Result<()> {
        self.set_nodelay(true)?;
        self.set_nonblocking(false)
    }
    fn shutdown(&self) {
        let _ = TcpStream::shutdown(self, std::net::Shutdown::Both);
    }
}

#[cfg(unix)]
impl Conn for std::os::unix::net::UnixStream {
    fn split(&self) -> std::io::Result<Box<dyn Conn>> {
        Ok(Box::new(self.try_clone()?))
    }
    fn set_blocking(&self) -> std::io::Result<()> {
        self.set_nonblocking(false)
    }
    fn shutdown(&self) {
        let _ = std::os::unix::net::UnixStream::shutdown(self, std::net::Shutdown::Both);
    }
}

impl Daemon {
    pub fn start(config: DaemonConfig) -> Result<Daemon, ServeError> {
        if config.socket.is_none() && config.tcp.is_none() {
            return Err(ServeError::NoListener);
        }
        if let Some(a) = config.tcp
            && !a.ip().is_loopback()
        {
            return Err(ServeError::NotLoopback(a));
        }
        let inner = Arc::new(Inner {
            config,
            sessions: Mutex::new(BTreeMap::new()),
            jobs: Mutex::new(BTreeMap::new()),
            next_id: AtomicU64::new(1),
            next_conn: AtomicU64::new(1),
            started: Instant::now(),
            shutdown: AtomicBool::new(false),
        });
        let mut threads = vec![];
        let mut tcp_addr = None;
        if let Some(addr) = inner.config.tcp {
            let l = TcpListener::bind(addr).map_err(|e| ServeError::Bind(addr.to_string(), e))?;
            tcp_addr = l.local_addr().ok();
            l.set_nonblocking(true)
                .map_err(|e| ServeError::Bind(addr.to_string(), e))?;
            let inner = inner.clone();
            threads.push(std::thread::spawn(move || {
                accept_loop(&inner, || {
                    l.accept().map(|(s, _)| Box::new(s) as Box<dyn Conn>)
                })
            }));
        }
        #[cfg(unix)]
        let socket = if let Some(path) = inner.config.socket.clone() {
            use std::os::unix::net::UnixListener;
            // A stale socket from a crashed daemon would block the bind.
            if path.exists() && std::os::unix::net::UnixStream::connect(&path).is_err() {
                let _ = std::fs::remove_file(&path);
            }
            let l = UnixListener::bind(&path)
                .map_err(|e| ServeError::Bind(path.display().to_string(), e))?;
            l.set_nonblocking(true)
                .map_err(|e| ServeError::Bind(path.display().to_string(), e))?;
            let inner = inner.clone();
            threads.push(std::thread::spawn(move || {
                accept_loop(&inner, || {
                    l.accept().map(|(s, _)| Box::new(s) as Box<dyn Conn>)
                })
            }));
            Some(path)
        } else {
            None
        };
        #[cfg(not(unix))]
        let socket = None;
        tracing::info!(?tcp_addr, ?socket, "daemon listening");
        Ok(Daemon {
            inner,
            threads,
            tcp_addr,
            socket,
        })
    }

    pub fn is_shut_down(&self) -> bool {
        self.inner.shutdown.load(Ordering::SeqCst)
    }

    /// Stop listening, close sessions and jobs.
    pub fn shutdown(&self) {
        shutdown(&self.inner);
    }

    /// Block until a `Shutdown` request (or [`Daemon::shutdown`]) and clean up.
    pub fn wait(mut self) {
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        shutdown(&self.inner);
        if let Some(p) = &self.socket {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn shutdown(inner: &Inner) {
    if inner.shutdown.swap(true, Ordering::SeqCst) {
        return;
    }
    let sessions: Vec<_> = std::mem::take(&mut *inner.sessions.lock().expect("lock"))
        .into_values()
        .collect();
    for s in sessions {
        s.close();
    }
    let jobs: Vec<_> = std::mem::take(&mut *inner.jobs.lock().expect("lock"))
        .into_values()
        .collect();
    for j in &jobs {
        j.cancel();
    }
    for j in jobs {
        j.join();
    }
}

fn accept_loop(inner: &Arc<Inner>, accept: impl Fn() -> std::io::Result<Box<dyn Conn>>) {
    while !inner.shutdown.load(Ordering::SeqCst) {
        match accept() {
            Ok(conn) => {
                let inner = inner.clone();
                std::thread::spawn(move || {
                    if let Err(e) = serve_connection(&inner, conn) {
                        tracing::debug!("connection closed: {e}");
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                tracing::warn!("accept: {e}");
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn serve_connection(inner: &Arc<Inner>, conn: Box<dyn Conn>) -> Result<(), wire::WireError> {
    let id = inner.next_conn.fetch_add(1, Ordering::SeqCst);
    // Blocking mode for the connection itself (the listener is non-blocking).
    conn.set_blocking()?;
    let mut reader = conn.split()?;
    let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
    let writer_box = outbox.clone();
    let mut writer = conn;
    let writer_thread = std::thread::spawn(move || {
        while let Some(m) = writer_box.pop() {
            if wire::write_message(&mut writer, &m).is_err() || writer.flush().is_err() {
                break;
            }
        }
        writer.shutdown();
    });

    let result = (|| -> Result<(), wire::WireError> {
        match wire::read_message::<_, ClientMessage>(&mut reader)? {
            Some(ClientMessage::Hello { protocol, client })
                if compatible(PROTOCOL_VERSION, protocol) =>
            {
                tracing::info!(connection = id, client, ?protocol, "client connected");
                outbox.push(
                    ServerMessage::Welcome {
                        protocol: PROTOCOL_VERSION,
                        server: SERVER_NAME.into(),
                        capabilities: CAPABILITIES.iter().map(|s| s.to_string()).collect(),
                    },
                    Policy::Block,
                );
            }
            Some(ClientMessage::Hello { protocol, .. }) => {
                outbox.push(
                    ServerMessage::Refused {
                        reason: format!(
                            "protocol {}.{} is incompatible with the daemon's {}.{}; update the client or the daemon",
                            protocol.0, protocol.1, PROTOCOL_VERSION.0, PROTOCOL_VERSION.1
                        ),
                    },
                    Policy::Block,
                );
                return Ok(());
            }
            _ => {
                outbox.push(
                    ServerMessage::Refused {
                        reason: "expected Hello as the first message".into(),
                    },
                    Policy::Block,
                );
                return Ok(());
            }
        }
        while let Some(msg) = wire::read_message::<_, ClientMessage>(&mut reader)? {
            match msg {
                ClientMessage::Hello { .. } => {}
                ClientMessage::Request { id: rid, command } => {
                    let stop = matches!(command, Command::Shutdown);
                    let result = handle(inner, id, &outbox, command);
                    outbox.push(ServerMessage::Response { id: rid, result }, Policy::Block);
                    if stop {
                        // Let the reply go out before the listeners stop.
                        std::thread::sleep(Duration::from_millis(50));
                        shutdown(inner);
                        return Ok(());
                    }
                }
                ClientMessage::PushFrame { session, frame } => {
                    if let Some(s) = inner.sessions.lock().expect("lock").get(&session).cloned() {
                        s.push_frame(frame);
                    }
                }
                ClientMessage::PushCalibration {
                    session,
                    calibration,
                } => {
                    if let Some(s) = inner.sessions.lock().expect("lock").get(&session).cloned() {
                        s.push_calibration(calibration);
                    }
                }
            }
        }
        Ok(())
    })();
    for s in inner.sessions.lock().expect("lock").values() {
        s.unsubscribe(id);
    }
    outbox.close();
    let _ = writer_thread.join();
    result
}

fn session(inner: &Inner, id: SessionId) -> Result<Arc<Session>, String> {
    inner
        .sessions
        .lock()
        .expect("lock")
        .get(&id)
        .cloned()
        .ok_or_else(|| format!("no session {id}"))
}

fn handle(
    inner: &Arc<Inner>,
    conn: u64,
    outbox: &Arc<Outbox>,
    cmd: Command,
) -> Result<Reply, String> {
    let cfg = &inner.config;
    match cmd {
        Command::Status => Ok(Reply::Status(DaemonStatus {
            server: SERVER_NAME.into(),
            protocol: PROTOCOL_VERSION,
            sessions: inner.sessions.lock().expect("lock").len(),
            jobs: inner
                .jobs
                .lock()
                .expect("lock")
                .values()
                .filter(|j| !j.is_finished())
                .count(),
            uptime_s: inner.started.elapsed().as_secs_f64(),
        })),
        Command::ListSessions => Ok(Reply::Sessions(
            inner
                .sessions
                .lock()
                .expect("lock")
                .values()
                .map(|s| s.info())
                .collect(),
        )),
        Command::CreateSession(opts) => {
            let mut gpu = (cfg.gpu)();
            let tier = match opts.mode {
                mocap_core::mode::Mode::Live => {
                    reserve_tier(
                        &cfg.tiers,
                        opts.tier.as_deref(),
                        &cfg.budget,
                        gpu.vram_total(),
                    )
                    .map_err(|e| e.to_string())?
                    .name
                }
                mocap_core::mode::Mode::Transfer => opts
                    .tier
                    .clone()
                    .unwrap_or_else(|| cfg.tiers[0].name.clone()),
            };
            let id = inner.next_id.fetch_add(1, Ordering::SeqCst);
            let stages = (cfg.stages)(&opts, &cfg.rig);
            let env = SessionEnv {
                rig: cfg.rig.clone(),
                budget: cfg.budget,
                sim_hz: cfg.sim_hz,
                queue_capacity: cfg.queue_capacity,
                gpu,
            };
            let s = Session::new(id, opts, tier, stages, env);
            inner.sessions.lock().expect("lock").insert(id, s);
            Ok(Reply::SessionCreated { session: id })
        }
        Command::CloseSession { session: id } => {
            let s = inner
                .sessions
                .lock()
                .expect("lock")
                .remove(&id)
                .ok_or_else(|| format!("no session {id}"))?;
            s.close();
            Ok(Reply::Ok)
        }
        Command::StartCapture { session: id } => {
            session(inner, id)?.start_capture()?;
            Ok(Reply::Ok)
        }
        Command::StopCapture { session: id } => {
            session(inner, id)?.stop_capture();
            Ok(Reply::Ok)
        }
        Command::StartRecording { session: id, path } => {
            session(inner, id)?.start_recording(&path)?;
            Ok(Reply::Ok)
        }
        Command::StopRecording { session: id } => {
            let (path, frames) = session(inner, id)?.stop_recording()?;
            Ok(Reply::Recorded { path, frames })
        }
        Command::Subscribe {
            session: id,
            streams,
        } => {
            session(inner, id)?.subscribe(conn, streams, outbox.clone());
            Ok(Reply::Ok)
        }
        Command::Unsubscribe { session: id } => {
            session(inner, id)?.unsubscribe(conn);
            Ok(Reply::Ok)
        }
        Command::SetStyle { session: id, style } => {
            if !(0.0..=1.0).contains(&style.s) {
                return Err(format!("style s = {} is outside [0, 1]", style.s));
            }
            session(inner, id)?.set_style(style);
            Ok(Reply::Ok)
        }
        Command::LoadTake { path } => {
            let r = mocap_io::take::TakeReader::open(&path).map_err(|e| format!("{path}: {e}"))?;
            Ok(Reply::Take(r.summary()))
        }
        Command::Retarget {
            take,
            output,
            track_id,
        } => Ok(start_job(
            inner,
            outbox,
            JobKind::Retarget {
                take,
                output,
                track_id,
            },
        )),
        Command::Bake {
            take,
            start,
            end,
            step,
        } => Ok(start_job(
            inner,
            outbox,
            JobKind::Bake {
                take,
                start,
                end,
                step,
            },
        )),
        Command::CancelJob { job } => {
            let j = inner
                .jobs
                .lock()
                .expect("lock")
                .get(&job)
                .cloned()
                .ok_or_else(|| format!("no job {job}"))?;
            j.cancel();
            Ok(Reply::Ok)
        }
        Command::Shutdown => Ok(Reply::Ok),
    }
}

fn start_job(inner: &Arc<Inner>, outbox: &Arc<Outbox>, kind: JobKind) -> Reply {
    let id = inner.next_id.fetch_add(1, Ordering::SeqCst);
    let job = Job::start(id, kind, inner.config.rig.clone(), outbox.clone());
    let mut jobs = inner.jobs.lock().expect("lock");
    jobs.retain(|_, j| !j.is_finished());
    jobs.insert(id, job);
    Reply::JobStarted { job: id }
}
