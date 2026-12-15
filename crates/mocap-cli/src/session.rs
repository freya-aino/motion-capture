//! `mocap record` and `mocap replay`: driving one daemon session from the CLI (milestone M3).
//!
//! Wiring only. The session, its queues, the Take writer and the drop policy all live in
//! [`mocap_daemon`]; this module opens a connection, issues the commands in the right order and
//! prints what came back. `crates/mocap-daemon/tests/protocol.rs` is the reference conversation.
//!
//! **Where the daemon comes from.** `record` *attaches* to a running daemon and never starts one:
//! the frames it records are pushed into that daemon by the external capture system (camera
//! capture, calibration and clock sync are out of scope here), so a daemon started by `record`
//! would have nobody pushing to it and would record an empty Take. `replay` is the opposite case
//! — the Take *is* the source — so it starts a daemon in-process on a loopback port of the
//! kernel's choosing, and only attaches when `--socket` says to.

use mocap_core::mode::Mode;
use mocap_core::protocol::{
    Command, Event, Reply, SessionId, SessionInfo, SessionOptions, SessionState, SourceSpec,
};
use mocap_daemon::governor::{GpuProbe, NoGpu};
use mocap_daemon::{Client, Daemon, DaemonConfig};
use mocap_rig::Rig;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// How long a wait tolerates *silence* from the daemon. It is a budget on silence rather than on
/// the whole wait, and resets on every event: a session that is making steady progress simply
/// takes longer on a loaded machine, and failing it for that would be a test of the machine.
const IDLE_BUDGET: Duration = Duration::from_secs(30);

/// A daemon this command talks to, plus the one it owns if it started one.
pub(crate) struct Attached {
    pub(crate) client: Client,
    /// Kept alive for the duration of the command; dropping it leaves the daemon running, so it
    /// is shut down explicitly in [`Attached::close`].
    owned: Option<Daemon>,
    /// The GPU probe factory of a daemon this process owns. A daemon in another process has its
    /// probe there, not here, so attaching leaves this as [`NoGpu`] rather than guessing.
    gpu: Arc<dyn Fn() -> Box<dyn GpuProbe> + Send + Sync>,
}

impl Attached {
    /// Connect to the daemon at `socket`, or to the per-user default socket.
    pub(crate) fn attach(socket: Option<&Path>, who: &str) -> Fallible<Attached> {
        let path = socket.map_or_else(DaemonConfig::default_socket, Path::to_path_buf);
        let target = path.to_str().ok_or("socket path is not valid UTF-8")?;
        // Phrased as reachability rather than as absence: the connection can also fail because
        // the path is unusable (too long for a Unix socket, say), and claiming no daemon is
        // running would send the reader looking in the wrong place.
        let client = Client::connect(target, who).map_err(|e| {
            format!(
                "cannot reach a daemon at {}: {e} (is one running? --socket selects another)",
                path.display()
            )
        })?;
        Ok(Attached {
            client,
            owned: None,
            gpu: Arc::new(|| Box::new(NoGpu)),
        })
    }

    /// Start a daemon in this process and connect to it over loopback.
    pub(crate) fn in_process(who: &str) -> Fallible<Attached> {
        Attached::in_process_with(who, |_| {})
    }

    /// As [`Attached::in_process`], letting the caller adjust the daemon's configuration first
    /// (the budget and the probes a benchmark reads).
    pub(crate) fn in_process_with(
        who: &str,
        configure: impl FnOnce(&mut DaemonConfig),
    ) -> Fallible<Attached> {
        let mut config = DaemonConfig::new(Rig::canonical());
        configure(&mut config);
        // Port 0: the kernel picks a free port, so two concurrent runs never collide.
        config.tcp = Some("127.0.0.1:0".parse().expect("loopback literal"));
        let gpu = config.gpu.clone();
        let daemon = Daemon::start(config)?;
        let addr = daemon.tcp_addr.ok_or("in-process daemon has no address")?;
        let client = Client::connect_tcp(addr, who)?;
        Ok(Attached {
            client,
            owned: Some(daemon),
            gpu,
        })
    }

    /// A probe for the GPU this process's daemon uses, or [`NoGpu`] when there is none to read.
    pub(crate) fn owned_gpu_probe(&self) -> Box<dyn GpuProbe> {
        (self.gpu)()
    }

    pub(crate) fn close(self) {
        if let Some(d) = self.owned {
            d.shutdown();
            d.wait();
        }
    }
}

/// Blocks until `f` accepts an event, or until the daemon has been silent for [`IDLE_BUDGET`].
pub(crate) fn wait_for<T>(c: &mut Client, mut f: impl FnMut(Event) -> Option<T>) -> Fallible<T> {
    let mut deadline = Instant::now() + IDLE_BUDGET;
    loop {
        if let Some(e) = c.next_event(Duration::from_millis(50))? {
            deadline = Instant::now() + IDLE_BUDGET;
            if let Some(v) = f(e) {
                return Ok(v);
            }
        } else if Instant::now() >= deadline {
            return Err(format!("daemon sent no event for {IDLE_BUDGET:?}").into());
        }
    }
}

/// Waits for the pipeline to drain after the source finished: every frame read is either out or
/// dropped. Bounded by silence (no change for [`IDLE_BUDGET`]), not by wall clock, so a slow
/// machine only makes the wait longer rather than failing it.
pub(crate) fn settle(c: &mut Client, session: SessionId) -> Fallible<SessionInfo> {
    let mut last = None;
    let mut unchanged_since = Instant::now();
    loop {
        let Reply::Sessions(list) = c.request(Command::ListSessions)? else {
            return Err("expected a session list".into());
        };
        let info = list
            .into_iter()
            .find(|s| s.session == session)
            .ok_or("the session vanished")?;
        if info.frames_out + info.dropped >= info.frames_in {
            return Ok(info);
        }
        if last.as_ref() != Some(&info) {
            last = Some(info);
            unchanged_since = Instant::now();
        } else if unchanged_since.elapsed() >= IDLE_BUDGET {
            return Err(format!("the pipeline made no progress for {IDLE_BUDGET:?}").into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn session_of(reply: Reply) -> Fallible<SessionId> {
    match reply {
        Reply::SessionCreated { session } => Ok(session),
        other => Err(format!("expected a session, got {other:?}").into()),
    }
}

fn recorded(reply: Reply) -> Fallible<(String, u64)> {
    match reply {
        Reply::Recorded { path, frames } => Ok((path, frames)),
        other => Err(format!("expected a recording, got {other:?}").into()),
    }
}

/// A Take source for the daemon, or `Push` when frames come from a capture client.
fn source(from: Option<&Path>, realtime: bool) -> SourceSpec {
    match from {
        Some(p) => SourceSpec::Take {
            path: p.display().to_string(),
            realtime,
            looped: false,
        },
        None => SourceSpec::Push,
    }
}

/// Why a recording stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stopped {
    /// The source reached its end.
    SourceFinished,
    /// The requested frame count was reached.
    FrameLimit,
    /// The requested wall-clock duration elapsed.
    TimeLimit,
}

impl Stopped {
    fn as_str(self) -> &'static str {
        match self {
            Stopped::SourceFinished => "source finished",
            Stopped::FrameLimit => "frame limit reached",
            Stopped::TimeLimit => "time limit reached",
        }
    }
}

/// `mocap record`: options as parsed from the command line.
pub struct RecordOptions {
    /// Destination Take file.
    pub out: PathBuf,
    /// Daemon socket; `None` means the per-user default.
    pub socket: Option<PathBuf>,
    pub mode: Mode,
    /// Record a Take source instead of frames pushed by a capture client.
    pub from: Option<PathBuf>,
    /// Pace a `from` source by its own timestamps.
    pub realtime: bool,
    pub frames: Option<u64>,
    pub seconds: Option<f64>,
}

impl RecordOptions {
    /// A recording needs an end. A Take source supplies one; pushed frames do not, so one of
    /// `--frames`/`--seconds` is required there (the CLI has no signal handling to stop on).
    pub fn check(&self) -> Result<(), String> {
        if self.from.is_none() && self.frames.is_none() && self.seconds.is_none() {
            return Err(
                "recording pushed frames needs a stop condition: pass --frames or --seconds \
                 (or --from <take> to record a Take source, which ends by itself)"
                    .into(),
            );
        }
        if self.frames == Some(0) {
            return Err("--frames 0 would record nothing".into());
        }
        if let Some(s) = self.seconds
            && (s <= 0.0 || !s.is_finite())
        {
            return Err(format!("--seconds must be a positive duration, got {s}"));
        }
        Ok(())
    }
}

/// Attaches to a daemon, records a session to a Take and reports what was written.
pub fn record(opts: &RecordOptions) -> Fallible<()> {
    opts.check()?;
    let mut a = Attached::attach(opts.socket.as_deref(), "mocap record")?;
    let result = record_on(&mut a.client, opts);
    a.close();
    let (path, frames, why) = result?;
    println!(
        "recorded {frames} frame(s) to {path} ({}, {})",
        match opts.mode {
            Mode::Live => "live",
            Mode::Transfer => "transfer",
        },
        why.as_str()
    );
    Ok(())
}

fn record_on(c: &mut Client, opts: &RecordOptions) -> Fallible<(String, u64, Stopped)> {
    let session = session_of(c.request(Command::CreateSession(SessionOptions {
        mode: opts.mode,
        tier: None,
        source: source(opts.from.as_deref(), opts.realtime),
        engine_rate_hz: None,
        // The character is the daemon's, not this command's: `CORE-10`'s per-session
        // target is for a client that names one, and no subcommand here does.
        target: None,
        align: None,
    }))?)?;
    // Subscribing with no streams still delivers session-state events, which is all `record`
    // needs: the frames go to the Take, not over the wire.
    c.request(Command::Subscribe {
        session,
        streams: vec![],
    })?;
    c.request(Command::StartRecording {
        session,
        path: opts.out.display().to_string(),
    })?;
    c.request(Command::StartCapture { session })?;
    let why = wait_until_done(c, session, opts.frames, opts.seconds)?;
    // A source that reached its end means the *reader* is done, not the pipeline: frames it
    // already read can still be in flight, and they are recorded as the processing thread
    // reaches them. Stopping here would write a Take short by however many were still moving,
    // which on a loaded machine is not zero. So drain first, on the frame counts rather than on
    // a clock -- the same wait `replay` ends on. Only for the source's own end: a frame or time
    // limit stops a recording deliberately early, and the frames that never got recorded are
    // the point rather than a loss.
    if why == Stopped::SourceFinished {
        settle(c, session)?;
    }
    let (path, frames) = recorded(c.request(Command::StopRecording { session })?)?;
    c.request(Command::CloseSession { session })?;
    Ok((path, frames, why))
}

/// Waits for whichever stop condition arrives first.
fn wait_until_done(
    c: &mut Client,
    session: SessionId,
    frames: Option<u64>,
    seconds: Option<f64>,
) -> Fallible<Stopped> {
    let started = Instant::now();
    let limit = seconds.map(Duration::from_secs_f64);
    let mut silent_since = Instant::now();
    loop {
        if let Some(d) = limit
            && started.elapsed() >= d
        {
            return Ok(Stopped::TimeLimit);
        }
        if let Some(n) = frames {
            let Reply::Sessions(list) = c.request(Command::ListSessions)? else {
                return Err("expected a session list".into());
            };
            if let Some(s) = list.iter().find(|s| s.session == session) {
                if s.frames_out >= n {
                    return Ok(Stopped::FrameLimit);
                }
                if s.state == SessionState::Finished {
                    return Ok(Stopped::SourceFinished);
                }
            }
        }
        match c.next_event(Duration::from_millis(50))? {
            Some(Event::SessionState {
                session: id,
                state: SessionState::Finished,
            }) if id == session => return Ok(Stopped::SourceFinished),
            Some(_) => silent_since = Instant::now(),
            None => {
                // With no frame or time limit the only end is the source's, so silence is only
                // fatal when nothing else can stop the wait.
                if frames.is_none() && limit.is_none() && silent_since.elapsed() >= IDLE_BUDGET {
                    return Err(format!("daemon sent no event for {IDLE_BUDGET:?}").into());
                }
            }
        }
    }
}

/// `mocap replay`: options as parsed from the command line.
pub struct ReplayOptions {
    /// Take to replay.
    pub take: PathBuf,
    /// Record the replayed stream here instead of only reporting a summary.
    pub out: Option<PathBuf>,
    /// Attach to this daemon instead of starting one in-process.
    pub socket: Option<PathBuf>,
    pub mode: Mode,
    /// Pace the replay by the Take's timestamps rather than running it as fast as it solves.
    pub realtime: bool,
}

/// What a replay produced; returned so that the M3 exit criterion can be asserted on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replayed {
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    /// The Take written, when `--out` asked for one.
    pub written: Option<(String, u64)>,
}

/// Replays a Take through the pipeline, optionally recording the result.
pub fn replay(opts: &ReplayOptions) -> Fallible<()> {
    let r = run_replay(opts)?;
    match &r.written {
        Some((path, frames)) => println!(
            "replayed {} frame(s) of {} -> {path} ({frames} recorded, {} dropped)",
            r.frames_in,
            opts.take.display(),
            r.dropped
        ),
        None => println!(
            "replayed {} frame(s) of {} ({} out, {} dropped)",
            r.frames_in,
            opts.take.display(),
            r.frames_out,
            r.dropped
        ),
    }
    Ok(())
}

/// The replay itself, separated from printing so tests can assert on the result.
pub fn run_replay(opts: &ReplayOptions) -> Fallible<Replayed> {
    let mut a = match opts.socket.as_deref() {
        Some(s) => Attached::attach(Some(s), "mocap replay")?,
        None => Attached::in_process("mocap replay")?,
    };
    let result = replay_on(&mut a.client, opts);
    a.close();
    result
}

fn replay_on(c: &mut Client, opts: &ReplayOptions) -> Fallible<Replayed> {
    let path = opts.take.display().to_string();
    // Read the header first: a Take the daemon cannot open should fail before a session exists.
    let Reply::Take(summary) = c.request(Command::LoadTake { path: path.clone() })? else {
        return Err("expected a take summary".into());
    };
    let session = session_of(c.request(Command::CreateSession(SessionOptions {
        mode: opts.mode,
        tier: None,
        source: SourceSpec::Take {
            path,
            realtime: opts.realtime,
            looped: false,
        },
        engine_rate_hz: None,
        // The character is the daemon's, not this command's: `CORE-10`'s per-session
        // target is for a client that names one, and no subcommand here does.
        target: None,
        align: None,
    }))?)?;
    c.request(Command::Subscribe {
        session,
        streams: vec![],
    })?;
    if let Some(out) = &opts.out {
        c.request(Command::StartRecording {
            session,
            path: out.display().to_string(),
        })?;
    }
    c.request(Command::StartCapture { session })?;
    wait_for(c, |e| match e {
        Event::SessionState {
            session: id,
            state: SessionState::Finished,
        } if id == session => Some(()),
        _ => None,
    })?;
    // `Finished` means the *source* is exhausted; frames already queued are still in flight.
    let info = settle(c, session)?;
    let written = match opts.out {
        Some(_) => Some(recorded(c.request(Command::StopRecording { session })?)?),
        None => None,
    };
    if info.frames_in != summary.frames {
        tracing::warn!(
            header = summary.frames,
            read = info.frames_in,
            "the take's header and the frames replayed disagree"
        );
    }
    let out = Replayed {
        frames_in: info.frames_in,
        frames_out: info.frames_out,
        dropped: info.dropped,
        written,
    };
    c.request(Command::CloseSession { session })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::stream::{Frame, Subject};
    use mocap_io::take::{TakeHeader, TakeReader, TakeWriter};

    /// Fixed seed in the geometric sense: a deterministic pose sweep, so two runs of the same
    /// Take are comparable frame by frame.
    fn frame(rig: &Rig, i: u64) -> Frame {
        let mut p = mocap_rig::rest_pose(rig);
        p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.01 * i as f32);
        let mut f = Frame::new("cli-test", i, i as f64 / 30.0);
        let mut s = Subject::new(1);
        s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
        f.subjects.push(s);
        f
    }

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir.join(name)
    }

    fn write_take(path: &Path, frames: u64) {
        let rig = Rig::canonical();
        let mut w =
            TakeWriter::create(path, TakeHeader::new("cli-test", Mode::Transfer)).expect("create");
        for i in 0..frames {
            w.push(frame(&rig, i)).expect("push");
        }
        w.finish().expect("finish");
    }

    /// The M3 exit criterion, at the CLI level: a Take replayed through the pipeline and
    /// recorded again holds the same observations, frame for frame.
    #[test]
    fn a_replayed_take_is_recorded_identically() {
        let src = tmp("replay-in.take");
        let out = tmp("replay-out.take");
        write_take(&src, 40);
        let r = run_replay(&ReplayOptions {
            take: src.clone(),
            out: Some(out.clone()),
            socket: None,
            mode: Mode::Transfer,
            realtime: false,
        })
        .expect("replay");
        assert_eq!(r.dropped, 0, "Transfer must not drop");
        let (path, frames) = r.written.expect("a recording was asked for");
        assert_eq!(path, out.display().to_string());
        assert_eq!(frames, 40);
        let mut a = TakeReader::open(&src).expect("open source");
        let mut b = TakeReader::open(&out).expect("open replay");
        let (fa, fb) = (a.read_all().expect("read"), b.read_all().expect("read"));
        assert_eq!(fa.len(), fb.len());
        for (x, y) in fa.iter().zip(&fb) {
            assert_eq!(x.frame_index, y.frame_index);
            assert_eq!(x.subjects, y.subjects);
            assert_eq!(y.mode(), Some(Mode::Transfer));
        }
    }

    #[test]
    fn a_replay_without_an_out_path_writes_nothing() {
        let src = tmp("replay-summary.take");
        write_take(&src, 8);
        let r = run_replay(&ReplayOptions {
            take: src,
            out: None,
            socket: None,
            mode: Mode::Transfer,
            realtime: false,
        })
        .expect("replay");
        assert_eq!(r.written, None);
        assert_eq!(r.frames_out, 8);
    }

    #[test]
    fn replaying_a_missing_take_fails_before_a_session_exists() {
        let err = run_replay(&ReplayOptions {
            take: tmp("does-not-exist.take"),
            out: None,
            socket: None,
            mode: Mode::Transfer,
            realtime: false,
        })
        .expect_err("a missing take must fail");
        assert!(!err.to_string().is_empty());
    }

    /// `record` attaches, so the test supplies the daemon the way a real run's would be supplied.
    ///
    /// Every frame of the source, not however many had made it through when the source's end
    /// arrived: `record` drains the pipeline on the frame counts, which is what
    /// `record_waits_for_the_pipeline_rather_than_a_clock` pins deliberately.
    #[cfg(unix)]
    #[test]
    fn record_attaches_to_a_running_daemon_and_writes_a_take() {
        let src = tmp("record-in.take");
        let out = tmp("record-out.take");
        let socket = tmp("record.sock");
        write_take(&src, 24);
        let mut cfg = DaemonConfig::new(Rig::canonical());
        cfg.socket = Some(socket.clone());
        let d = Daemon::start(cfg).expect("daemon");
        let opts = RecordOptions {
            out: out.clone(),
            socket: Some(socket),
            mode: Mode::Transfer,
            from: Some(src),
            realtime: false,
            frames: None,
            seconds: None,
        };
        let result = record(&opts);
        d.shutdown();
        d.wait();
        result.expect("record");
        let mut r = TakeReader::open(&out).expect("open recording");
        // Every frame of the source: the count in the index and the frames that are there.
        assert_eq!(r.frames(), 24);
        assert_eq!(r.read_all().expect("read").len(), 24);
    }

    /// `record` ends on the frames, not on a clock.
    ///
    /// The source finishing means the *reader* is done: frames it already read are still in
    /// flight, and the recorder is fed as the processing thread reaches them. Here the pipeline
    /// is deliberately slower than the reader — a mapper that sleeps a second per frame, behind
    /// a queue deep enough to take the whole Take at once — so the source finishes with the
    /// recording seconds from complete, and the backlog outlives the five seconds the daemon's
    /// own `stop_recording` gives its input queue. A `record` that stopped the recording when
    /// the source finished loses whatever was still moving; this one waits until every frame is
    /// accounted for, so what the Take holds does not depend on how loaded the machine is.
    #[cfg(unix)]
    #[test]
    fn record_waits_for_the_pipeline_rather_than_a_clock() {
        /// A stage like any other, slowed down. It wraps the mapper the shipped factory built,
        /// so the pipeline under test is the shipped one with a delay in it.
        struct Slow {
            inner: Box<dyn mocap_daemon::pipeline::Mapper>,
            per_frame: Duration,
        }

        impl mocap_daemon::pipeline::Mapper for Slow {
            fn map(
                &mut self,
                frame: &Frame,
                style: &mocap_core::protocol::Style,
            ) -> Vec<mocap_core::pose::PoseFrame> {
                std::thread::sleep(self.per_frame);
                self.inner.map(frame, style)
            }

            fn set_calibration(&mut self, calibration: &mocap_core::calibration::Calibration) {
                self.inner.set_calibration(calibration);
            }
        }

        const FRAMES: u64 = 8;
        let src = tmp("record-slow-in.take");
        let out = tmp("record-slow-out.take");
        let socket = tmp("record-slow.sock");
        write_take(&src, FRAMES);
        let mut cfg = DaemonConfig::new(Rig::canonical());
        cfg.socket = Some(socket.clone());
        // Deep enough that the reader never waits: the whole Take is read, the source reports
        // itself finished, and the backlog is the pipeline's.
        cfg.queue_capacity = FRAMES as usize * 2;
        cfg.stages = Arc::new(|opts, rig| {
            let mut stages = mocap_daemon::pipeline::default_stages(opts, rig);
            stages.mapper = Box::new(Slow {
                inner: stages.mapper,
                per_frame: Duration::from_secs(1),
            });
            stages
        });
        let d = Daemon::start(cfg).expect("daemon");
        let result = record(&RecordOptions {
            out: out.clone(),
            socket: Some(socket),
            mode: Mode::Transfer,
            from: Some(src),
            realtime: false,
            frames: None,
            seconds: None,
        });
        d.shutdown();
        d.wait();
        result.expect("record");
        let mut r = TakeReader::open(&out).expect("open recording");
        assert_eq!(r.frames(), FRAMES, "every frame of the source");
        assert_eq!(r.read_all().expect("read").len(), FRAMES as usize);
    }

    #[test]
    fn recording_pushed_frames_without_a_stop_condition_is_rejected() {
        let mut opts = RecordOptions {
            out: PathBuf::from("o.take"),
            socket: None,
            mode: Mode::Live,
            from: None,
            realtime: false,
            frames: None,
            seconds: None,
        };
        assert!(opts.check().is_err(), "no end to the recording");
        opts.frames = Some(0);
        assert!(opts.check().is_err(), "zero frames records nothing");
        opts.frames = Some(10);
        opts.check().expect("a frame limit is an end");
        opts.frames = None;
        opts.seconds = Some(0.0);
        assert!(opts.check().is_err(), "zero seconds records nothing");
        opts.seconds = Some(1.5);
        opts.check().expect("a time limit is an end");
    }

    #[test]
    fn a_take_source_ends_a_recording_by_itself() {
        let opts = RecordOptions {
            out: PathBuf::from("o.take"),
            socket: None,
            mode: Mode::Transfer,
            from: Some(PathBuf::from("in.take")),
            realtime: false,
            frames: None,
            seconds: None,
        };
        opts.check().expect("the take's end is the recording's end");
    }

    #[test]
    fn a_take_source_is_paced_only_when_asked() {
        let p = PathBuf::from("a.take");
        assert_eq!(source(None, true), SourceSpec::Push);
        match source(Some(&p), false) {
            SourceSpec::Take {
                realtime, looped, ..
            } => assert_eq!((realtime, looped), (false, false)),
            other => panic!("{other:?}"),
        }
        match source(Some(&p), true) {
            SourceSpec::Take { realtime, .. } => assert!(realtime),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_reply_of_the_wrong_shape_is_an_error_not_a_panic() {
        assert!(session_of(Reply::Ok).is_err());
        assert!(recorded(Reply::Ok).is_err());
        assert_eq!(
            session_of(Reply::SessionCreated { session: 7 }).expect("session"),
            7
        );
        assert_eq!(
            recorded(Reply::Recorded {
                path: "a".into(),
                frames: 3
            })
            .expect("recorded"),
            ("a".to_string(), 3)
        );
    }
}
