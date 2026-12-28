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
use mocap_core::math::add;
use mocap_core::mode::LiveBudget;
use mocap_core::protocol::{
    ClientMessage, Command, DaemonStatus, JointGroup, PROTOCOL_VERSION, RefusalKind, Reply,
    RestBone, RigDescription, RigJoint, ServerMessage, SessionId,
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

/// Published default port for the TCP loopback transport.
///
/// Part of the protocol contract, not a daemon implementation detail: a client that has no way
/// to be told a port (the Blender addon's connection panel, an engine plugin) must default to
/// this one, and the daemon's own default listener uses it ([`DaemonConfig::default_tcp`]).
/// Anything else makes the two sides guess at each other.
pub const DEFAULT_TCP_PORT: u16 = 9510;

/// What the daemon advertises in the handshake.
///
/// A name here is a promise this daemon keeps: `mocap_core::protocol::capability`'s additive
/// commands are gated on these names precisely because an older daemon cannot decode them, so a
/// capability may not be advertised while the command behind it is unimplemented, and an
/// implemented command may not be left unadvertised — a correctly written client would never
/// send it. `the_additive_commands_are_advertised_exactly_when_they_are_implemented` holds both
/// directions.
pub const CAPABILITIES: [&str; 14] = [
    "frames",
    "poses",
    "engine",
    "governor",
    "takes",
    "bvh",
    "gltf",
    "bake",
    "accepts_3d_only",
    // `DMN-13`: answered from `DaemonConfig::rig` below.
    mocap_core::protocol::capability::DESCRIBE_RIG,
    // `ADD-3`: `Command::Bake`'s `reduce` is honoured by `jobs::keys`, which sends
    // `Event::BakeKeys` before the pose stream. Advertising it is additive in the only sense
    // that matters here -- it adds an answer, it does not withdraw one: a client that asks for
    // no reduction gets the same dense stream it always got, and the poses stay dense even for
    // one that does ask, so the capability buys the key set rather than changing the bake.
    mocap_core::protocol::capability::BAKE_REDUCE,
    // `CORE-13`: `SessionOptions::target` may carry a whole armature inline, and this daemon
    // builds a character from one (`crate::stages::armature_target`). Unlike the two above this
    // name gates a *payload* rather than a command, for the same reason: a daemon that predates
    // the form cannot decode the `CreateSession` that carries it at all, so a client must not
    // send one blind.
    mocap_core::protocol::capability::SESSION_ARMATURE,
    // `DMN-21`: `SessionOptions::align` is honoured or refused, `SessionInfo::align` reports what
    // a session aligns on, and `StreamKind::Assist` carries the figures. Gates the stream: an
    // older daemon cannot decode a `Subscribe` that names it.
    mocap_core::protocol::capability::SESSION_ALIGN,
    // `ADD-2`: `StreamKind::Body` carries the Physical Body a session's alignment simulates.
    // Gates the stream, like the name above, and says only that this daemon can send it: a
    // session that does not align has no body, and `Session::subscribe` refuses it by name.
    mocap_core::protocol::capability::BODY_STREAM,
];

/// Everything [`CAPABILITIES`] names, and what this build adds to it: `align_rapier` only when
/// the daemon was built with a solver, since a client asking for Rapier from one without is
/// refused.
pub fn capabilities() -> Vec<&'static str> {
    let mut all = CAPABILITIES.to_vec();
    if cfg!(feature = "rapier") {
        all.push(mocap_core::protocol::capability::ALIGN_RAPIER);
    }
    all
}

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
    /// Physics alignment for a session that does not ask for any (`DMN-21`): resolved into
    /// `SessionOptions::align` when the session is created, the way `engine_rate_hz` is, so the
    /// stages and `SessionInfo` see one answer. `None`, the default, aligns nothing unasked.
    pub align: Option<mocap_core::protocol::AlignRequest>,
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
            align: None,
        }
    }

    /// Drive an **output character**: every session this daemon creates retargets onto
    /// `target` (`DMN-8`), through [`crate::stages::stages_retargeting_onto`].
    ///
    /// This is the **daemon-wide** character: the one every session that names none of its own
    /// drives. A session may name its own (`SessionOptions::target`, `CORE-10`), and
    /// [`crate::stages::stages_for`] prefers that; this stays as the default, and as the way to
    /// point a daemon at a character no client has to describe.
    pub fn retarget_onto(mut self, target: mocap_retarget::TargetRig) -> DaemonConfig {
        self.stages = crate::stages::stages_retargeting_onto(target);
        self
    }

    /// Default socket path: `$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir.
    pub fn default_socket() -> PathBuf {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("mocap.sock")
    }

    /// Default TCP listener: loopback on [`DEFAULT_TCP_PORT`]. Remote addresses are refused, so
    /// the host is fixed.
    pub fn default_tcp() -> SocketAddr {
        SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, DEFAULT_TCP_PORT))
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
        // The first message is read as bytes and decoded here, rather than through
        // `read_message`, for the same reason as the request loop below: a `Hello` that does not
        // decode earns a refusal naming the decode error instead of a dropped connection
        // (`DMN-16`).
        let first = wire::read_raw(&mut reader)?;
        match first.as_deref().map(wire::decode::<ClientMessage>) {
            Some(Ok(ClientMessage::Hello { protocol, client }))
                if compatible(PROTOCOL_VERSION, protocol) =>
            {
                tracing::info!(connection = id, client, ?protocol, "client connected");
                outbox.push(
                    ServerMessage::Welcome {
                        protocol: PROTOCOL_VERSION,
                        server: SERVER_NAME.into(),
                        capabilities: capabilities().iter().map(|s| s.to_string()).collect(),
                    },
                    Policy::Block,
                );
            }
            Some(Ok(ClientMessage::Hello { protocol, .. })) => {
                outbox.push(
                    ServerMessage::Refused {
                        kind: RefusalKind::IncompatibleVersion,
                        reason: format!(
                            "protocol {}.{} is incompatible with the daemon's {}.{}; update the client or the daemon",
                            protocol.0, protocol.1, PROTOCOL_VERSION.0, PROTOCOL_VERSION.1
                        ),
                    },
                    Policy::Block,
                );
                return Ok(());
            }
            Some(Err(e)) => {
                let bytes = first.as_deref().map_or(0, <[u8]>::len);
                outbox.push(undecodable(bytes, &e), Policy::Block);
                return Ok(());
            }
            _ => {
                outbox.push(
                    ServerMessage::Refused {
                        kind: RefusalKind::ExpectedHello,
                        reason: "expected Hello as the first message".into(),
                    },
                    Policy::Block,
                );
                return Ok(());
            }
        }
        // Read the frame, then decode it: a message that does not decode is answered and
        // skipped, not fatal (`DMN-16`). The length prefix is what makes that possible — the
        // bad message's bytes are already consumed, so the next one starts where it should.
        while let Some(body) = wire::read_raw(&mut reader)? {
            let msg = match wire::decode::<ClientMessage>(&body) {
                Ok(m) => m,
                Err(e) => {
                    tracing::debug!(connection = id, bytes = body.len(), "undecodable: {e}");
                    outbox.push(undecodable(body.len(), &e), Policy::Block);
                    continue;
                }
            };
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

/// The answer to a message that did not decode (`DMN-16`).
///
/// It carries no request id, and that is the honest answer rather than a gap: the id is a field
/// *inside* the message that failed to decode, so the daemon does not have one. `Refused` has no
/// id field at all, so a client correlating replies by id sees a message that is not a
/// `Response` and does not claim to be one — whereas `Response { id: 0, result: Err(..) }` would
/// be indistinguishable from the failure of a real request with id 0 (a legal id; this
/// workspace's own `Client` happens to start at 1, but a hand-written one need not), and would
/// make the client report the wrong command as having failed. What the client needs instead is
/// in `reason`: the decoder's own error, which names the offending field and value, and the
/// message's length, which is how a hand-written codec finds *which* send it was.
fn undecodable(bytes: usize, e: &wire::WireError) -> ServerMessage {
    ServerMessage::Refused {
        kind: RefusalKind::Undecodable,
        reason: format!(
            "could not decode a message of {bytes} bytes: {e}; the connection stays open and \
             this message was skipped, so no request id could be read from it"
        ),
    }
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
            // One engine rate for the stage factory and the session: the client's if it asked
            // for one, otherwise the daemon's simulation tick (docs/modes.md: *the simulation
            // ticks at 60 Hz on timestamps*). Resolved here so the two cannot disagree.
            let mut opts = opts;
            if opts.engine_rate_hz.is_none() {
                opts.engine_rate_hz = Some(cfg.sim_hz);
            }
            // Physics alignment the same way: the session's own request, else the daemon's
            // default (`DMN-21`). A simulator this build lacks is refused by name, before
            // anything is built.
            if opts.align.is_none() {
                opts.align = cfg.align;
            }
            if let Some(request) = opts.align {
                crate::align::AlignBackend::from_request(request.simulator)?;
            }
            // The character this session drives: its own if it named one, else the daemon's
            // (`DMN-12`, `crate::stages::stages_for`). Resolved *before* anything is inserted,
            // so a description that does not conform leaves no session behind — and the refusal
            // is `mocap-retarget`'s conformance report, which this daemon does not paraphrase.
            let stages = crate::stages::stages_for(&opts, &cfg.rig, cfg.stages.as_ref())
                .map_err(|e| e.to_string())?;
            // What was asked is what runs, or there is no session. The stages are read back
            // rather than trusted: a daemon given its own stage factory, or a rig the body
            // cannot be built for, yields a mapper that does not align, and a session reporting
            // alignment it does not perform would be the silent zero `D9` was.
            if let Some(request) = opts.align
                && stages.mapper.aligns() != Some(request.simulator)
            {
                return Err(format!(
                    "physics alignment on {:?} was asked for, and this daemon's stages for the \
                     session do not perform it (they align on {:?}); the session was not created",
                    request.simulator,
                    stages.mapper.aligns()
                ));
            }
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
            session(inner, id)?.subscribe(conn, streams, outbox.clone())?;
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
            reduce,
        } => Ok(start_job(
            inner,
            outbox,
            JobKind::Bake {
                take,
                start,
                end,
                step,
                // `ADD-3`: honoured by the job, which answers it with `Event::BakeKeys` before
                // its first pose. `None` -- which is also every client predating the field --
                // is the dense stream, and is not an error.
                reduce,
            },
        )),
        Command::DescribeRig {
            skeleton_id,
            session: id,
        } => {
            // Which skeleton this is about: a named session's character, or the daemon's own rig
            // (`CORE-11`). Resolved here rather than inside `describe_rig`, because the lookup
            // of an unknown session is the same refusal every other session command gives.
            let own = match id {
                Some(id) => Some(
                    crate::stages::session_rig(&session(inner, id)?.options, &cfg.rig)
                        .map_err(|e| e.to_string())?,
                ),
                None => None,
            };
            let rig = own.as_ref().unwrap_or(&cfg.rig);
            Ok(Reply::Rig(describe_rig(rig, &skeleton_id)?))
        }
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

/// The rig `skeleton_id` names, as the protocol describes a rig (`DMN-13`, `CORE-8`).
///
/// **Which rig is resolved before this**: the command's `session`, if it named one, selects that
/// session's own character (`CORE-11`, `crate::stages::session_rig`); with no session it is the
/// daemon's. This function then only matches the id against the rig it was handed, so the two
/// questions — *whose* skeleton and *which* spelling of it — stay separable.
///
/// **Two spellings name this rig and both are accepted**, because they are both in a client's
/// hands: `PoseFrame.skeleton_id` carries the *topology* id (`topology::CANONICAL_BODY`), which
/// is what a client reads off a pose and asks about, while the rig's own `name` is what a rig
/// description file calls it. The answer echoes the id that was asked for, so a client can key
/// what it gets by what it sent. Anything else is an `Err`, as any other unknown argument is:
/// answering with the canonical rig would tell a client its own character has canonical joints.
///
/// **The length is not a constant.** `RIG-5`'s toe-less profile drops `toe_l`/`toe_r`, so this
/// answers 55 joints or 53 for the same `skeleton_id`; `rig.joints` is the answer and nothing
/// here names a count.
///
/// **The rest geometry is joined here** (`CORE-12`), for the same reason the group conversion is:
/// `mocap-core` names no workspace crate, so it can declare `RestBone`'s shape but cannot reach
/// `mocap_rig::rig::Joint`'s rest pose. The head is the rig's own `rest_head`, the tail is
/// `rest_head + rest_rotation * (0, length, 0)` — the one place that derivation is written for
/// the protocol, matching `WorldPose::tail` — and the parent index is the rig's, which already
/// indexes the joint list being described. A profile's absent bone is therefore not a hole: the
/// rig reparented its children to the nearest kept ancestor before this ever sees it.
fn describe_rig(rig: &Rig, skeleton_id: &str) -> Result<RigDescription, String> {
    if skeleton_id != mocap_core::topology::CANONICAL_BODY && skeleton_id != rig.name {
        return Err(format!(
            "this daemon has no skeleton '{skeleton_id}' (it holds '{}', whose poses are '{}')",
            rig.name,
            mocap_core::topology::CANONICAL_BODY
        ));
    }
    Ok(RigDescription {
        skeleton_id: skeleton_id.to_string(),
        // Topology order, which is `rig.joints` order: index `i` is `pose.rotations[i]`.
        joints: rig
            .joints
            .iter()
            .map(|j| RigJoint {
                name: j.name.clone(),
                group: joint_group(j.group),
                // `CORE-12`: the rest geometry, which `mocap-core` cannot reach on its own —
                // it names no workspace crate, so the join of the protocol's shape and
                // `mocap-rig`'s rest pose is the daemon's job, exactly as `JointGroup`'s is.
                // `j.parent` already indexes *this* rig's joint list, including a profile's
                // compacted one (`Rig::with_profile` reparents to the nearest kept ancestor),
                // so no renumbering happens here.
                rest: Some(RestBone {
                    head: j.rest_head,
                    tail: add(j.rest_head, j.rest_rotation.rotate([0.0, j.length, 0.0])),
                    parent: j.parent,
                }),
            })
            .collect(),
        // A rig with no face is `None` rather than an empty name — a description, not an error.
        face_set: Some(rig.face_set.clone()).filter(|s| !s.is_empty()),
    })
}

/// `mocap-rig`'s bone group as the protocol's, which is the conversion `CORE-8` says the
/// answering side owns: `mocap-core` depends on no workspace crate and cannot name
/// `mocap_rig::rig::Group`.
///
/// Exhaustive on purpose — a group added to the rig fails to compile here rather than silently
/// describing a joint as `JointGroup::Other`, which is the one group a client cannot place in a
/// layer. The spellings are checked against `mocap-retarget`'s conversion the other way round
/// (`the_two_group_conversions_are_each_others_inverse`), so the two cannot drift.
fn joint_group(g: mocap_rig::rig::Group) -> JointGroup {
    use mocap_rig::rig::Group;
    match g {
        Group::Torso => JointGroup::Torso,
        Group::Head => JointGroup::Head,
        Group::Face => JointGroup::Face,
        Group::Arm => JointGroup::Arm,
        Group::Hand => JointGroup::Hand,
        Group::Finger => JointGroup::Finger,
        Group::Leg => JointGroup::Leg,
        Group::Foot => JointGroup::Foot,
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

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::mode::Mode;
    use mocap_core::protocol::{SessionOptions, SourceSpec, StreamKind, Style};

    fn config() -> DaemonConfig {
        let mut c = DaemonConfig::new(Rig::canonical());
        c.tcp = Some("127.0.0.1:0".parse().expect("loopback"));
        c
    }

    /// The dispatch arms under test need an `Inner`, which `Daemon::start` builds privately.
    fn inner(config: DaemonConfig) -> Arc<Inner> {
        Arc::new(Inner {
            config,
            sessions: Mutex::new(BTreeMap::new()),
            jobs: Mutex::new(BTreeMap::new()),
            next_id: AtomicU64::new(1),
            next_conn: AtomicU64::new(1),
            started: Instant::now(),
            shutdown: AtomicBool::new(false),
        })
    }

    #[test]
    fn default_socket_is_under_the_runtime_dir() {
        let p = DaemonConfig::default_socket();
        assert_eq!(p.file_name().and_then(|s| s.to_str()), Some("mocap.sock"));
        // Reading the environment, not writing it: a test that set XDG_RUNTIME_DIR would race
        // every other test in the binary.
        let expected = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        assert_eq!(p.parent(), Some(expected.as_path()));
    }

    #[test]
    fn default_tcp_is_the_published_loopback_port() {
        let a = DaemonConfig::default_tcp();
        assert!(a.ip().is_loopback());
        assert_eq!(a.port(), DEFAULT_TCP_PORT);
        assert_eq!(DEFAULT_TCP_PORT, 9510, "the published port must not drift");
    }

    #[test]
    fn a_daemon_needs_a_listener() {
        assert!(matches!(
            Daemon::start(DaemonConfig::new(Rig::canonical())),
            Err(ServeError::NoListener)
        ));
    }

    #[test]
    fn a_taken_port_is_refused_rather_than_shadowed() {
        let held = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = held.local_addr().expect("addr");
        let mut c = DaemonConfig::new(Rig::canonical());
        c.tcp = Some(addr);
        match Daemon::start(c) {
            Err(ServeError::Bind(what, _)) => assert_eq!(what, addr.to_string()),
            other => panic!("a second bind must fail: {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn startup_and_shutdown_are_idempotent() {
        let d = Daemon::start(config()).expect("start");
        assert!(!d.is_shut_down());
        assert!(d.tcp_addr.is_some_and(|a| a.port() != 0));
        d.shutdown();
        assert!(d.is_shut_down());
        // A second (and third) shutdown is a no-op, not a double close of sessions and jobs.
        d.shutdown();
        d.shutdown();
        assert!(d.is_shut_down());
        // `wait` joins the listener threads, which the shutdown flag has already stopped.
        d.wait();
    }

    #[cfg(unix)]
    #[test]
    fn wait_removes_the_socket_file() {
        let dir = std::env::temp_dir().join(format!("mocap-server-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("wait.sock");
        let mut c = DaemonConfig::new(Rig::canonical());
        c.socket = Some(path.clone());
        let d = Daemon::start(c).expect("start");
        assert!(path.exists());
        assert_eq!(d.socket.as_deref(), Some(path.as_path()));
        d.shutdown();
        d.wait();
        assert!(!path.exists());
    }

    #[test]
    fn status_and_session_listing_report_what_is_running() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let Ok(Reply::Status(s)) = handle(&inner, 1, &outbox, Command::Status) else {
            panic!("status")
        };
        assert_eq!((s.sessions, s.jobs), (0, 0));
        assert_eq!(s.protocol, PROTOCOL_VERSION);
        assert!(s.server.starts_with("mocap-daemon"));
        assert!(s.uptime_s >= 0.0);
        assert_eq!(
            handle(&inner, 1, &outbox, Command::ListSessions),
            Ok(Reply::Sessions(vec![]))
        );

        let opts = SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
            align: None,
        };
        let Ok(Reply::SessionCreated { session }) =
            handle(&inner, 1, &outbox, Command::CreateSession(opts))
        else {
            panic!("create")
        };
        let Ok(Reply::Sessions(list)) = handle(&inner, 1, &outbox, Command::ListSessions) else {
            panic!("list")
        };
        assert_eq!(list.len(), 1);
        assert_eq!(
            (list[0].session, list[0].tier.as_str()),
            (session, "canonical")
        );
        let Ok(Reply::Status(s)) = handle(&inner, 1, &outbox, Command::Status) else {
            panic!("status")
        };
        assert_eq!(s.sessions, 1);
        shutdown(&inner);
    }

    #[test]
    fn commands_for_an_unknown_session_fail_with_its_id() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let missing = [
            Command::CloseSession { session: 77 },
            Command::StartCapture { session: 77 },
            Command::StopCapture { session: 77 },
            Command::StartRecording {
                session: 77,
                path: "x.take".into(),
            },
            Command::StopRecording { session: 77 },
            Command::Subscribe {
                session: 77,
                streams: vec![StreamKind::Poses],
            },
            Command::Unsubscribe { session: 77 },
            Command::SetStyle {
                session: 77,
                style: Style::default(),
            },
        ];
        for c in missing {
            let label = format!("{c:?}");
            assert_eq!(
                handle(&inner, 1, &outbox, c),
                Err("no session 77".into()),
                "{label}"
            );
        }
        assert_eq!(
            handle(&inner, 1, &outbox, Command::CancelJob { job: 77 }),
            Err("no job 77".into())
        );
        assert!(
            handle(
                &inner,
                1,
                &outbox,
                Command::LoadTake {
                    path: "/nonexistent.take".into()
                }
            )
            .is_err()
        );
        shutdown(&inner);
    }

    #[test]
    fn subscribe_unsubscribe_and_style_validation_round_trip() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let Ok(Reply::SessionCreated { session }) = handle(
            &inner,
            1,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Transfer,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: None,
            }),
        ) else {
            panic!("create")
        };
        for c in [
            Command::Subscribe {
                session,
                streams: vec![StreamKind::Poses, StreamKind::Engine],
            },
            Command::Unsubscribe { session },
            Command::StartCapture { session },
            Command::StopCapture { session },
            Command::SetStyle {
                session,
                style: Style {
                    s: 1.0,
                    ..Style::default()
                },
            },
            // `Shutdown` only answers; `serve_connection` is what stops the listeners.
            Command::Shutdown,
        ] {
            let label = format!("{c:?}");
            assert_eq!(handle(&inner, 1, &outbox, c), Ok(Reply::Ok), "{label}");
        }
        assert!(!inner.shutdown.load(Ordering::SeqCst));
        // `s` outside [0, 1] is rejected at the edge, so no stage ever sees it.
        for s in [-0.1, 1.1, f32::NAN] {
            assert!(
                handle(
                    &inner,
                    1,
                    &outbox,
                    Command::SetStyle {
                        session,
                        style: Style {
                            s,
                            ..Style::default()
                        }
                    }
                )
                .is_err(),
                "s = {s} must be refused"
            );
        }
        // Closing twice: the first removes the session, the second cannot find it.
        assert_eq!(
            handle(&inner, 1, &outbox, Command::CloseSession { session }),
            Ok(Reply::Ok)
        );
        assert!(
            handle(&inner, 1, &outbox, Command::CloseSession { session }).is_err(),
            "a closed session must not be closable again"
        );
        shutdown(&inner);
    }

    #[test]
    fn a_live_session_that_does_not_fit_the_vram_cap_is_refused() {
        struct SmallCard;
        impl GpuProbe for SmallCard {
            fn utilisation(&mut self) -> Option<f32> {
                None
            }
            fn vram_used(&mut self) -> Option<u64> {
                None
            }
            fn vram_total(&mut self) -> Option<u64> {
                Some(1 << 30)
            }
        }
        let mut c = config();
        c.tiers = vec![Tier {
            name: "big".into(),
            vram_bytes: 8 << 30,
        }];
        c.gpu = Arc::new(|| Box::new(SmallCard));
        let inner = inner(c);
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let opts = |mode| {
            Command::CreateSession(SessionOptions {
                mode,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: None,
            })
        };
        let e = handle(&inner, 1, &outbox, opts(Mode::Live)).expect_err("must not fit");
        assert!(e.contains("big"), "{e}");
        // Transfer has no cap, so the same tier is fine there (docs/modes.md).
        assert!(matches!(
            handle(&inner, 1, &outbox, opts(Mode::Transfer)),
            Ok(Reply::SessionCreated { .. })
        ));
        shutdown(&inner);
    }

    #[test]
    fn finished_jobs_are_reaped_when_a_new_one_starts() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        let missing_take = || JobKind::Bake {
            // A job on a missing Take fails immediately, so it becomes reapable on its own.
            take: "/nonexistent.take".into(),
            start: None,
            end: None,
            step: 1,
            reduce: None,
        };
        let Reply::JobStarted { job: first } = start_job(&inner, &outbox, missing_take()) else {
            panic!("started")
        };
        inner.jobs.lock().expect("lock")[&first].join();
        let Reply::JobStarted { job: second } = start_job(&inner, &outbox, missing_take()) else {
            panic!("started")
        };
        assert!(second > first);
        let jobs = inner.jobs.lock().expect("lock");
        assert_eq!(jobs.keys().copied().collect::<Vec<_>>(), vec![second]);
        drop(jobs);
        shutdown(&inner);
    }

    #[test]
    fn shutdown_closes_sessions_and_cancels_jobs() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        handle(
            &inner,
            1,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Live,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: None,
            }),
        )
        .expect("create");
        start_job(
            &inner,
            &outbox,
            JobKind::Bake {
                take: "/nonexistent.take".into(),
                start: None,
                end: None,
                step: 1,
                reduce: None,
            },
        );
        shutdown(&inner);
        assert!(inner.shutdown.load(Ordering::SeqCst));
        assert!(inner.sessions.lock().expect("lock").is_empty());
        assert!(inner.jobs.lock().expect("lock").is_empty());
        // Idempotent: nothing is joined or closed twice.
        shutdown(&inner);
    }

    /// `DMN-8`'s seam: the one place a daemon is told which character its sessions drive. A
    /// configuration method with no test is a comment, so this builds the stages the way the
    /// server does and reads the skeleton the retarget stage writes.
    #[test]
    fn retarget_onto_points_every_new_sessions_stages_at_the_character() {
        let canonical = Rig::canonical();
        let mut rig = canonical.with_proportions(&mocap_rig::rig::Proportions {
            scale: 1.4,
            ..Default::default()
        });
        rig.name = "tall".into();
        let target = mocap_retarget::TargetRig::automapped(&canonical, rig)
            .expect("a scaled canonical conforms");
        let cfg = DaemonConfig::new(Rig::canonical()).retarget_onto(target);
        let opts = SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
            align: None,
        };
        let mut stages = (cfg.stages)(&opts, &cfg.rig);
        let pose = mocap_core::pose::PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            face_set: None,
            pose: mocap_rig::kinematics::rest_pose(&cfg.rig),
            confidence: vec![],
            contacts: vec![],
        };
        assert_eq!(stages.retarget.retarget(pose).skeleton_id, "tall");
        // The default is unchanged: a daemon nobody gave a character to stays canonical.
        let mut default = (DaemonConfig::new(Rig::canonical()).stages)(&opts, &cfg.rig);
        let pose = mocap_core::pose::PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            face_set: None,
            pose: mocap_rig::kinematics::rest_pose(&cfg.rig),
            confidence: vec![],
            contacts: vec![],
        };
        assert_eq!(
            default.retarget.retarget(pose).skeleton_id,
            mocap_core::topology::CANONICAL_BODY
        );
    }

    #[test]
    fn capabilities_are_distinct_and_advertise_the_documented_streams() {
        let mut seen: Vec<&str> = CAPABILITIES.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), CAPABILITIES.len(), "duplicate capability");
        for required in ["frames", "poses", "engine", "governor"] {
            assert!(CAPABILITIES.contains(&required), "missing {required}");
        }
    }

    /// mocap-core's additive commands are gated on a capability, and **the pairing is what
    /// matters in both directions**: a capability may not appear in the handshake while the
    /// command behind it is unimplemented, and an implemented command may not go unadvertised —
    /// a correctly written client would never send it. So this test asks, for every additive
    /// name, whether it is advertised, and then holds the daemon to that answer.
    #[test]
    fn the_additive_commands_are_advertised_exactly_when_they_are_implemented() {
        use mocap_core::protocol::capability;
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));

        // `describe_rig`: advertised, and answered from the daemon's rig (`DMN-13`).
        assert!(CAPABILITIES.contains(&capability::DESCRIBE_RIG));
        let answered = handle(
            &inner,
            1,
            &outbox,
            Command::DescribeRig {
                skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
                session: None,
            },
        );
        assert!(
            matches!(answered, Ok(Reply::Rig(_))),
            "an advertised capability must be implemented: {answered:?}"
        );

        // `bake_reduce`: advertised since `ADD-3`, and honoured by the job the request starts.
        // What this half can assert is that the command is accepted — the reduction itself is a
        // property of the job, so it is asserted where the job's events are visible:
        // `jobs::tests::a_reduced_bake_sends_the_key_set_the_retargeter_resolved_before_its_poses`
        // off the socket, and `a_reduced_bake_sends_its_key_set_over_the_socket` in
        // `tests/protocol.rs` on it. Advertising it took the `reduce` field from "decodable and
        // dropped" to "answered"; the dense bake a client that does not ask for one still gets
        // is `a_bake_that_asked_for_no_reduction_sends_no_key_set`.
        assert!(CAPABILITIES.contains(&capability::BAKE_REDUCE));
        let accepted = handle(
            &inner,
            1,
            &outbox,
            Command::Bake {
                take: "/nonexistent.take".into(),
                start: None,
                end: None,
                step: 1,
                reduce: Some(Default::default()),
            },
        );
        assert!(
            matches!(accepted, Ok(Reply::JobStarted { .. })),
            "an advertised capability must be implemented: {accepted:?}"
        );

        // `session_armature`: advertised since `CORE-13`, and the session it gates is created.
        // This name gates a *payload* rather than a command, and the pairing argument is the
        // same one: an older daemon cannot decode a `CreateSession` carrying an armature at all,
        // so advertising it unimplemented would make a client send a message nothing reads.
        assert!(CAPABILITIES.contains(&capability::SESSION_ARMATURE));
        let created = handle(
            &inner,
            1,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Live,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: Some(canonical_armature("advertised").into()),
                align: None,
            }),
        );
        assert!(
            matches!(created, Ok(Reply::SessionCreated { .. })),
            "an advertised capability must be implemented: {created:?}"
        );

        // `DMN-21`: alignment, asked for and read back. The stream and the refusals are
        // asserted over a socket in `tests/protocol.rs`.
        assert!(CAPABILITIES.contains(&capability::SESSION_ALIGN));
        let created = handle(
            &inner,
            4,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Transfer,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: Some(mocap_core::protocol::AlignRequest {
                    simulator: mocap_core::protocol::AlignSimulator::Kinematic,
                }),
            }),
        );
        assert!(
            matches!(created, Ok(Reply::SessionCreated { .. })),
            "an advertised capability must be implemented: {created:?}"
        );
        // `ADD-2`: the body stream, which exists for the session that aligns and is refused,
        // naming the reason, for one that does not. The events themselves are asserted over a
        // socket in `tests/protocol.rs`.
        assert!(CAPABILITIES.contains(&capability::BODY_STREAM));
        let Ok(Reply::SessionCreated { session: aligned }) = created else {
            unreachable!("asserted above")
        };
        let body = |session| Command::Subscribe {
            session,
            streams: vec![
                mocap_core::protocol::StreamKind::Poses,
                mocap_core::protocol::StreamKind::Body,
            ],
        };
        assert_eq!(handle(&inner, 4, &outbox, body(aligned)), Ok(Reply::Ok));
        let Ok(Reply::SessionCreated { session: unaligned }) = handle(
            &inner,
            4,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Transfer,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: None,
            }),
        ) else {
            panic!("an unaligned session is still a session")
        };
        let refused = handle(&inner, 4, &outbox, body(unaligned)).unwrap_err();
        assert!(
            refused.contains("does not align") && refused.contains("Physical Body"),
            "{refused}"
        );
        // `align_rapier` is advertised by a build with the solver and only by one.
        assert_eq!(
            capabilities().contains(&capability::ALIGN_RAPIER),
            cfg!(feature = "rapier")
        );

        // And nothing else is advertised unimplemented: every additive name is one of those.
        for additive in capability::ADDITIVE {
            assert!(
                [
                    capability::DESCRIBE_RIG,
                    capability::BAKE_REDUCE,
                    capability::SESSION_ARMATURE,
                    capability::SESSION_ALIGN,
                    capability::ALIGN_RAPIER,
                    capability::BODY_STREAM,
                ]
                .contains(additive),
                "{additive} is additive and this test says nothing about it"
            );
        }
        shutdown(&inner);
    }

    /// `DMN-13`: the joint layout a client would otherwise have to mirror. The answer is the
    /// rig's own joints, in topology order, each with the group `CORE-8`'s `JointGroup` spells —
    /// so the addon's copy of the Canonical Rig's grouping (`clip.py`) has something to be
    /// replaced by.
    #[test]
    fn describe_rig_answers_the_daemons_rig_in_topology_order() {
        let rig = Rig::canonical();
        let d = describe_rig(&rig, mocap_core::topology::CANONICAL_BODY).expect("the rig it holds");
        assert_eq!(d.skeleton_id, mocap_core::topology::CANONICAL_BODY);
        assert_eq!(d.joints.len(), rig.len());
        for (i, j) in rig.joints.iter().enumerate() {
            // Order, not merely membership: index `i` is `pose.rotations[i]` and `Curve::Bone(i)`.
            assert_eq!(d.joints[i].name, j.name, "joint {i}");
            // Every canonical joint has a group a client can place in a layer; `Other` is the
            // one that says "I cannot place this", and nothing here is that.
            assert_ne!(
                d.joints[i].group,
                JointGroup::Other,
                "{} has no layer group",
                j.name
            );
        }
        assert_eq!(d.joints[0].name, "pelvis");
        assert_eq!(d.joints[0].group, JointGroup::Torso);
        assert_eq!(
            d.joints[rig.idx("jaw")].group,
            JointGroup::Face,
            "the face layer"
        );
        assert_eq!(
            d.joints[rig.idx("thumb_1_l")].group,
            JointGroup::Finger,
            "the hands layer"
        );
        assert_eq!(d.face_set.as_deref(), Some("arkit52"));
        // The rig's own name is the other spelling a client may hold, and it answers too.
        assert_eq!(
            describe_rig(&rig, &rig.name).expect("its own name").joints,
            d.joints
        );
    }

    /// `RIG-5`: the same `skeleton_id` describes as 55 joints or 53 depending on the profile the
    /// daemon holds, so the reply must not assume a count — and a client that hard-codes one is
    /// wrong for the other.
    #[test]
    fn describe_rig_does_not_assume_a_bone_count() {
        let full = describe_rig(&Rig::canonical(), mocap_core::topology::CANONICAL_BODY)
            .expect("canonical");
        let toeless =
            describe_rig(&Rig::toeless(), mocap_core::topology::CANONICAL_BODY).expect("toeless");
        assert_eq!(full.joints.len(), 55);
        assert_eq!(toeless.joints.len(), 53);
        assert_eq!(full.skeleton_id, toeless.skeleton_id, "one id, two lengths");
        assert!(full.joints.iter().any(|j| j.name == "toe_l"));
        assert!(
            !toeless.joints.iter().any(|j| j.name.starts_with("toe_")),
            "the toe-less profile carries no toes"
        );
        // A daemon on the toe-less profile still answers its own name.
        assert!(describe_rig(&Rig::toeless(), "canonical").is_ok());
    }

    /// An unknown `skeleton_id` is an `Err`, as any other unknown argument is. Answering it with
    /// the canonical rig would tell a client that its own character has canonical joints — and a
    /// character a *session* was given is exactly such an id, because the command names no
    /// session (see this crate's SPEC).
    #[test]
    fn an_unknown_skeleton_id_is_refused_rather_than_answered_with_the_canonical_rig() {
        let rig = Rig::canonical();
        for unknown in ["tall", "canonical57", "", "mixamorig"] {
            let err = describe_rig(&rig, unknown).expect_err(unknown);
            assert!(err.contains(unknown), "{err}");
        }
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        assert!(
            handle(
                &inner,
                1,
                &outbox,
                Command::DescribeRig {
                    skeleton_id: "tall".into(),
                    session: None,
                }
            )
            .is_err()
        );
        shutdown(&inner);
    }

    /// The two group conversions — this crate's rig-to-protocol and `mocap-retarget`'s
    /// protocol-to-rig — are each other's inverse, so neither can drift into renaming a group.
    #[test]
    fn the_two_group_conversions_are_each_others_inverse() {
        for g in mocap_rig::rig::Group::ALL {
            let protocol = joint_group(g);
            assert_ne!(protocol, JointGroup::Other, "{g:?} has no protocol group");
            assert_eq!(
                mocap_retarget::target::rig_group(protocol),
                Some(g),
                "{g:?} does not survive the round trip"
            );
        }
        assert_eq!(mocap_retarget::target::rig_group(JointGroup::Other), None);
    }

    /// `DMN-12`/`CORE-10`: a session names its own output character, and the daemon drives it.
    /// Before this, `DaemonConfig::retarget_onto` was the only way to name one, so one daemon
    /// drove one character however many sessions it had.
    #[test]
    fn a_session_can_name_its_own_output_character() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let opts = SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(character("sessions", 1.3).into()),
            align: None,
        };
        let Ok(Reply::SessionCreated { session }) =
            handle(&inner, 1, &outbox, Command::CreateSession(opts))
        else {
            panic!("create")
        };
        let Ok(Reply::Sessions(list)) = handle(&inner, 1, &outbox, Command::ListSessions) else {
            panic!("list")
        };
        assert_eq!(list[0].session, session);
        assert_eq!(
            list[0].target.as_deref(),
            Some("sessions"),
            "SessionInfo must name the character, so a client can tell it was understood"
        );
        // A session that named none reports none, which is what makes the field readable.
        let Ok(Reply::SessionCreated { .. }) = handle(
            &inner,
            1,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Live,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: None,
                align: None,
            }),
        ) else {
            panic!("create")
        };
        let Ok(Reply::Sessions(list)) = handle(&inner, 1, &outbox, Command::ListSessions) else {
            panic!("list")
        };
        assert_eq!(list.len(), 2);
        assert_eq!(list[1].target, None);
        shutdown(&inner);
    }

    /// The refusal `DMN-12` asks for: the conformance report as the message, and **no session
    /// left behind** — the character is resolved before anything is inserted.
    #[test]
    fn a_character_that_cannot_be_driven_is_refused_and_leaves_no_session() {
        let inner = inner(config());
        let outbox: Arc<Outbox> = Arc::new(Queue::new(16));
        let mut desc = character("broken", 1.0);
        desc.drop.push("forearm_l".into());
        let err = handle(
            &inner,
            1,
            &outbox,
            Command::CreateSession(SessionOptions {
                mode: Mode::Live,
                tier: None,
                source: SourceSpec::Push,
                engine_rate_hz: None,
                target: Some(desc.into()),
                align: None,
            }),
        )
        .expect_err("a missing forearm cannot be driven");
        assert!(err.contains("not conformant"), "{err}");
        assert!(err.contains("forearm_l"), "{err}");
        assert!(
            inner.sessions.lock().expect("lock").is_empty(),
            "nothing partially configured may be left behind"
        );
        shutdown(&inner);
    }

    /// The character as a client sends it **as an armature** (`CORE-13`): the Canonical Rig's
    /// own bones, each naming itself as its `like`, under a name of its own.
    ///
    /// Derived from `Rig::canonical()` rather than typed, so it cannot drift from the bone list;
    /// the armature a *client* would actually send is a foreign one, and that is asserted over a
    /// real socket on the imported Mixamo hierarchy in `tests/protocol.rs`.
    fn canonical_armature(name: &str) -> mocap_core::protocol::TargetArmature {
        let rig = Rig::canonical();
        mocap_core::protocol::TargetArmature {
            bones: rig
                .joints
                .iter()
                .map(|j| mocap_core::protocol::ArmatureBone {
                    name: j.name.clone(),
                    parent: j.parent,
                    rest_head: j.rest_head,
                    rest_rotation: j.rest_rotation,
                    length: j.length,
                    like: Some(j.name.clone()),
                })
                .collect(),
            ..mocap_core::protocol::TargetArmature::new(name, "canonical")
        }
    }

    /// The character as a client describes it: the canonical bone list at `scale` under its own
    /// name — the *diff* form of `SessionOptions::target` (`CORE-10`), beside
    /// [`canonical_armature`]'s inline form (`CORE-13`).
    fn character(name: &str, scale: f32) -> mocap_core::protocol::TargetCharacter {
        mocap_core::protocol::TargetCharacter {
            proportions: mocap_core::protocol::TargetProportions {
                scale,
                group: Default::default(),
            },
            ..mocap_core::protocol::TargetCharacter::new(name)
        }
    }
}
