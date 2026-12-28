//! A session: one source feeding one pipeline, with subscribers, recording and (Live) the
//! budget governor. Threads: a source thread (Take/BVH replay) and a processing thread,
//! connected by a bounded queue (block in Transfer, drop oldest in Live).

use crate::clip::ClipRecorder;
use crate::governor::{Governor, GpuProbe};
use crate::pipeline::Stages;
use crate::queue::{Policy, Queue};
use mocap_core::calibration::Calibration;
use mocap_core::mode::{LiveBudget, Mode};
use mocap_core::protocol::{
    Event, GovernorStatus, SessionId, SessionInfo, SessionOptions, SessionState, SourceSpec,
    StreamKind, Style,
};
use mocap_core::stream::{Frame, Value, keys};
use mocap_io::take::{TakeHeader, TakeReader, TakeWriter};
use mocap_rig::Rig;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Outbound messages of one client connection.
pub type Outbox = Queue<mocap_core::protocol::ServerMessage>;

pub enum Input {
    Frame(Frame, Instant),
    Calibration(Calibration),
}

struct Subscriber {
    connection: u64,
    streams: Vec<StreamKind>,
    outbox: Arc<Outbox>,
}

pub struct Session {
    pub id: SessionId,
    pub options: SessionOptions,
    pub tier: String,
    pub input: Arc<Queue<Input>>,
    state: Mutex<SessionState>,
    subscribers: Mutex<Vec<Subscriber>>,
    recording: Mutex<Option<TakeWriter>>,
    /// The glTF clip recorder, when the session is recording one instead of a Take.
    clip: Mutex<Option<ClipRecorder>>,
    style: Mutex<Style>,
    calibration: Mutex<Option<Calibration>>,
    governor: Mutex<Option<GovernorStatus>>,
    frames_in: AtomicU64,
    frames_out: AtomicU64,
    stop_source: Arc<AtomicBool>,
    source: Mutex<Option<JoinHandle<()>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    rig: Arc<Rig>,
    /// The simulator this session's mapper aligns on, read off it when it was built
    /// (`DMN-21`): what `SessionInfo::align` reports.
    align: Option<mocap_core::protocol::AlignSimulator>,
}

/// Session-wide settings from the daemon.
pub struct SessionEnv {
    pub rig: Arc<Rig>,
    pub budget: LiveBudget,
    /// Simulation tick. The engine feed's rate is *not* read from here: the server resolves
    /// `SessionOptions::engine_rate_hz` against it before building the stages, so the stage
    /// factory and the session cannot end up on two different rates.
    pub sim_hz: f32,
    pub queue_capacity: usize,
    pub gpu: Box<dyn GpuProbe>,
}

impl Session {
    pub fn new(
        id: SessionId,
        options: SessionOptions,
        tier: String,
        stages: Stages,
        env: SessionEnv,
    ) -> Arc<Session> {
        let input = Arc::new(Queue::new(env.queue_capacity));
        let s = Arc::new(Session {
            id,
            tier,
            input: input.clone(),
            state: Mutex::new(SessionState::Idle),
            subscribers: Mutex::new(vec![]),
            recording: Mutex::new(None),
            clip: Mutex::new(None),
            style: Mutex::new(Style::default()),
            calibration: Mutex::new(None),
            governor: Mutex::new(None),
            frames_in: AtomicU64::new(0),
            frames_out: AtomicU64::new(0),
            stop_source: Arc::new(AtomicBool::new(false)),
            source: Mutex::new(None),
            worker: Mutex::new(None),
            rig: env.rig.clone(),
            align: stages.mapper.aligns(),
            options,
        });
        let me = s.clone();
        let handle = std::thread::Builder::new()
            .name(format!("session-{id}"))
            .spawn(move || me.process(stages, env))
            .expect("spawn session worker");
        *s.worker.lock().expect("lock") = Some(handle);
        s
    }

    pub fn policy(&self) -> Policy {
        match self.options.mode {
            Mode::Live => Policy::DropOldest,
            Mode::Transfer => Policy::Block,
        }
    }

    pub fn state(&self) -> SessionState {
        *self.state.lock().expect("lock")
    }

    fn set_state(&self, st: SessionState) {
        *self.state.lock().expect("lock") = st;
        self.publish(
            StreamKind::Frames,
            Event::SessionState {
                session: self.id,
                state: st,
            },
            true,
        );
    }

    pub fn info(&self) -> SessionInfo {
        SessionInfo {
            session: self.id,
            mode: self.options.mode,
            tier: self.tier.clone(),
            state: self.state(),
            frames_in: self.frames_in.load(Ordering::Relaxed),
            frames_out: self.frames_out.load(Ordering::Relaxed),
            dropped: self.input.dropped(),
            recording: self.recording_path(),
            // The character this session was *given*, which is the one its retarget stage was
            // built for (`DMN-12`): the server refuses the session outright if the character
            // does not conform, so a listed target is one that was understood. `TargetSpec::name`
            // answers for both forms (`CORE-13`) — a client that sent an armature reads back the
            // name it gave it, the same way a client that sent a description does.
            target: self.options.target.as_ref().map(|t| t.name().to_string()),
            // Read off the session's mapper when it was built, not off the request (`DMN-21`).
            align: self.align,
        }
    }

    /// Path of whatever this session is recording: a Take, or a glTF clip.
    fn recording_path(&self) -> Option<String> {
        if let Some(w) = self.recording.lock().expect("lock").as_ref() {
            return Some(w.path().display().to_string());
        }
        self.clip
            .lock()
            .expect("lock")
            .as_ref()
            .map(|c| c.path().display().to_string())
    }

    /// Replace `connection`'s subscription with `streams`.
    ///
    /// Refused, with the subscription the connection already has left as it was, when `streams`
    /// names [`StreamKind::Body`] and this session does not align (`ADD-2`): the Physical Body
    /// exists only while alignment refines a reference (`DEC-41`), so there is nothing to
    /// send, and a subscription that could never deliver would read as a body that is merely
    /// late. `StreamKind::Assist` on such a session is answered with silence instead, and stays
    /// so: that is what `DMN-21` shipped, and its figures are a report, not something a client
    /// waits to draw.
    pub fn subscribe(
        &self,
        connection: u64,
        streams: Vec<StreamKind>,
        outbox: Arc<Outbox>,
    ) -> Result<(), String> {
        if streams.contains(&StreamKind::Body) && self.align.is_none() {
            return Err(format!(
                "session {} does not align, so it has no Physical Body to stream: the body \
                 exists only while physics alignment refines the session's motion. Create the \
                 session with `align` (or start the daemon with one) to subscribe to `Body`",
                self.id
            ));
        }
        let mut subs = self.subscribers.lock().expect("lock");
        subs.retain(|s| s.connection != connection);
        subs.push(Subscriber {
            connection,
            streams,
            outbox,
        });
        Ok(())
    }

    /// Whether any subscriber asked for `kind`.
    fn wanted(&self, kind: StreamKind) -> bool {
        self.subscribers
            .lock()
            .expect("lock")
            .iter()
            .any(|s| s.streams.contains(&kind))
    }

    pub fn unsubscribe(&self, connection: u64) {
        self.subscribers
            .lock()
            .expect("lock")
            .retain(|s| s.connection != connection);
    }

    pub fn set_style(&self, style: Style) {
        *self.style.lock().expect("lock") = style;
    }

    /// Send an event to the subscribers of `kind` (`always`: to every subscriber).
    fn publish(&self, kind: StreamKind, event: Event, always: bool) {
        let policy = self.policy();
        let subs = self.subscribers.lock().expect("lock");
        for s in subs.iter().filter(|s| always || s.streams.contains(&kind)) {
            s.outbox.push_with(
                mocap_core::protocol::ServerMessage::Event(event.clone()),
                policy,
                |m| matches!(m, mocap_core::protocol::ServerMessage::Event(_)),
            );
        }
    }

    /// Accept a frame pushed by a client (Push sources) or a source thread.
    pub fn push_frame(&self, frame: Frame) -> bool {
        self.frames_in.fetch_add(1, Ordering::Relaxed);
        self.input
            .push(Input::Frame(frame, Instant::now()), self.policy())
    }

    pub fn push_calibration(&self, c: Calibration) {
        self.input.push(Input::Calibration(c), Policy::Block);
    }

    pub fn start_capture(self: &Arc<Self>) -> Result<(), String> {
        if self.state() == SessionState::Capturing {
            return Ok(());
        }
        self.stop_source.store(false, Ordering::SeqCst);
        let frames = match &self.options.source {
            SourceSpec::Push => {
                self.set_state(SessionState::Capturing);
                return Ok(());
            }
            SourceSpec::Take {
                path,
                realtime,
                looped,
            } => {
                let mut r = TakeReader::open(path).map_err(|e| e.to_string())?;
                if self.calibration.lock().expect("lock").is_none()
                    && let Some(c) = r.header.calibration.clone()
                {
                    self.push_calibration(c);
                }
                (r.read_all().map_err(|e| e.to_string())?, *realtime, *looped)
            }
            SourceSpec::Bvh { path, realtime } => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                let bvh = mocap_io::bvh::Bvh::parse(&text).map_err(|e| e.to_string())?;
                let opts = mocap_io::bvh::ImportOptions {
                    session_id: format!("session-{}", self.id),
                    ..Default::default()
                };
                let imp =
                    mocap_io::bvh::import(&self.rig, &bvh, &opts).map_err(|e| e.to_string())?;
                (imp.frames, *realtime, false)
            }
        };
        self.set_state(SessionState::Capturing);
        let me = self.clone();
        let stop = self.stop_source.clone();
        let handle = std::thread::Builder::new()
            .name(format!("source-{}", self.id))
            .spawn(move || me.replay(frames.0, frames.1, frames.2, &stop))
            .map_err(|e| e.to_string())?;
        *self.source.lock().expect("lock") = Some(handle);
        Ok(())
    }

    fn replay(&self, frames: Vec<Frame>, realtime: bool, looped: bool, stop: &AtomicBool) {
        if frames.is_empty() {
            self.set_state(SessionState::Finished);
            return;
        }
        let first = frames[0].timestamp;
        let last = frames.last().expect("non-empty").timestamp;
        let period = if frames.len() > 1 {
            (last - first) / (frames.len() - 1) as f64
        } else {
            1.0 / 30.0
        };
        let start = Instant::now();
        let mut offset = 0.0;
        let mut index = 0u64;
        loop {
            for f in &frames {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                let mut f = f.clone();
                f.timestamp = f.timestamp - first + offset;
                f.frame_index = index;
                f.session_id = format!("session-{}", self.id);
                index += 1;
                if realtime {
                    let due = start + Duration::from_secs_f64(f.timestamp.max(0.0));
                    let now = Instant::now();
                    if due > now {
                        std::thread::sleep(due - now);
                    }
                }
                if !self.push_frame(f) {
                    return;
                }
            }
            if !looped {
                break;
            }
            offset += last - first + period;
        }
        self.set_state(SessionState::Finished);
    }

    pub fn stop_capture(&self) {
        self.stop_source.store(true, Ordering::SeqCst);
        if let Some(h) = self.source.lock().expect("lock").take() {
            let _ = h.join();
        }
        if self.state() == SessionState::Capturing {
            self.set_state(SessionState::Idle);
        }
    }

    /// Start recording: a glTF clip of the engine feed when `path` ends in `.glb`
    /// (see [`crate::clip`]), otherwise a Take of the Perception Stream.
    pub fn start_recording(&self, path: &str) -> Result<(), String> {
        let mut rec = self.recording.lock().expect("lock");
        let mut clip = self.clip.lock().expect("lock");
        if rec.is_some() || clip.is_some() {
            return Err("already recording".into());
        }
        if crate::clip::is_clip_path(path) {
            *clip = Some(ClipRecorder::new(path, format!("session-{}", self.id)));
            return Ok(());
        }
        let mut h = TakeHeader::new(format!("session-{}", self.id), self.options.mode);
        h.calibration = self.calibration.lock().expect("lock").clone();
        h.metadata
            .insert(keys::TIER.into(), Value::Text(self.tier.clone()));
        *rec = Some(TakeWriter::create(path, h).map_err(|e| e.to_string())?);
        Ok(())
    }

    /// Finish the recording, waiting for the frames already queued to be written.
    ///
    /// For a glTF clip this is also the point the file is written, whole: the session may be
    /// mid-capture and the clip still holds every engine sample accepted up to here. A sample
    /// the processing thread produces after the recorder has been taken is not in the clip,
    /// which is why the queued input is drained first.
    pub fn stop_recording(&self) -> Result<(String, u64), String> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.input.is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(w) = self.recording.lock().expect("lock").take() {
            let path = w.path().display().to_string();
            let idx = w.finish().map_err(|e| e.to_string())?;
            return Ok((path, idx.frames));
        }
        let clip = self
            .clip
            .lock()
            .expect("lock")
            .take()
            .ok_or("not recording")?;
        let path = clip.path().display().to_string();
        let frames = clip.finish(&self.rig)?;
        Ok((path, frames))
    }

    pub fn governor_status(&self) -> Option<GovernorStatus> {
        self.governor.lock().expect("lock").clone()
    }

    /// Stop everything and wait for the threads.
    pub fn close(&self) {
        self.stop_capture();
        if self.recording_path().is_some() {
            let _ = self.stop_recording();
        }
        self.input.close();
        if let Some(h) = self.worker.lock().expect("lock").take() {
            let _ = h.join();
        }
    }

    fn process(&self, mut stages: Stages, env: SessionEnv) {
        let mode = self.options.mode;
        let mut governor = (mode == Mode::Live).then(|| {
            Governor::new(
                env.budget,
                self.tier.clone(),
                Duration::from_secs_f32(1.0 / 30.0),
                env.gpu,
            )
        });
        let mut last_report = Instant::now();
        let mut validator = mocap_core::validate::StreamValidator::default();
        let mut engine_out = vec![];
        let mut assists = vec![];
        let mut bodies = vec![];
        while let Some(input) = self.input.pop() {
            let (frame, arrived) = match input {
                Input::Calibration(c) => {
                    // In input order, so a frame is styled against the cameras known when it
                    // arrived rather than whichever calibration the thread happened to see.
                    stages.mapper.set_calibration(&c);
                    *self.calibration.lock().expect("lock") = Some(c);
                    continue;
                }
                Input::Frame(f, t) => (f, t),
            };
            let started = Instant::now();
            let mut frame = stages.extraction.process(frame);
            frame.set_mode(mode, &self.tier);
            if let Some(g) = &governor {
                frame
                    .metadata
                    .insert(keys::LADDER_STEP.into(), Value::Int(g.step() as i64));
            }
            if let Err(e) = validator.check(&frame) {
                tracing::warn!(
                    session = self.id,
                    "dropping invalid frame {}: {e}",
                    frame.frame_index
                );
                continue;
            }
            if let Some(w) = self.recording.lock().expect("lock").as_mut()
                && let Err(e) = w.push(frame.clone())
            {
                tracing::warn!(session = self.id, "recording: {e}");
            }
            let style = self.style.lock().expect("lock").clone();
            // The Physical Body is posed only for a frame somebody will be sent it for
            // (`ADD-2`); asked per frame, so a subscriber that joins mid-session gets the next.
            stages.mapper.capture_bodies(self.wanted(StreamKind::Body));
            let poses: Vec<_> = stages
                .mapper
                .map(&frame, &style)
                .into_iter()
                .map(|p| stages.retarget.retarget(p))
                .collect();
            let latency = arrived.elapsed();
            if mode == Mode::Live {
                frame.set_latency_ms(latency.as_secs_f64() * 1e3);
            }
            self.publish(
                StreamKind::Frames,
                Event::Frame {
                    session: self.id,
                    frame,
                },
                false,
            );
            // Physics alignment's figures for this frame (`DMN-21`), after its poses so a client
            // has the pose an assist belongs to by the time the assist arrives.
            stages.mapper.drain_assists(&mut assists);
            stages.mapper.drain_bodies(&mut bodies);
            for p in poses {
                stages.engine.push(p.clone(), &mut engine_out);
                self.publish(
                    StreamKind::Poses,
                    Event::Pose {
                        source: self.id,
                        frame: p,
                    },
                    false,
                );
            }
            for assist in assists.drain(..) {
                self.publish(
                    StreamKind::Assist,
                    Event::Assist {
                        session: self.id,
                        assist,
                    },
                    false,
                );
            }
            // And the body each of those poses was read from, in the same order.
            for body in bodies.drain(..) {
                self.publish(
                    StreamKind::Body,
                    Event::Body {
                        session: self.id,
                        body,
                    },
                    false,
                );
            }
            if !engine_out.is_empty()
                && let Some(c) = self.clip.lock().expect("lock").as_mut()
            {
                for p in &engine_out {
                    c.push(p);
                }
            }
            for p in engine_out.drain(..) {
                self.publish(
                    StreamKind::Engine,
                    Event::Engine {
                        session: self.id,
                        frame: p,
                    },
                    false,
                );
            }
            self.frames_out.fetch_add(1, Ordering::Relaxed);
            if let Some(g) = governor.as_mut() {
                g.record(started.elapsed(), Some(latency));
                if let Some(step) = g.evaluate(Instant::now()) {
                    stages.extraction.set_ladder_step(step);
                    tracing::info!(session = self.id, "quality ladder step {step}");
                }
                if last_report.elapsed() >= Duration::from_secs(1) {
                    last_report = Instant::now();
                    let status = g.status();
                    *self.governor.lock().expect("lock") = Some(status.clone());
                    self.publish(
                        StreamKind::Governor,
                        Event::Governor {
                            session: self.id,
                            status,
                        },
                        false,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::front_calibration;
    use crate::governor::NoGpu;
    use crate::pipeline::{Extraction, Identity, Mapper, PassThrough};
    use mocap_core::math::Quat;
    use mocap_core::pose::PoseFrame;
    use mocap_core::protocol::ServerMessage;
    use mocap_core::stream::Subject;
    use mocap_rig::testutil::{Lcg, random_pose};
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU32;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-session-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        dir.join(name)
    }

    fn env(rig: &Arc<Rig>, queue_capacity: usize) -> SessionEnv {
        SessionEnv {
            rig: rig.clone(),
            budget: LiveBudget::default(),
            sim_hz: 60.0,
            queue_capacity,
            gpu: Box::new(NoGpu),
        }
    }

    fn options(mode: Mode, source: SourceSpec) -> SessionOptions {
        SessionOptions {
            mode,
            tier: None,
            source,
            engine_rate_hz: None,
            target: None,
            align: None,
        }
    }

    fn default_stages(rig: &Rig) -> Stages {
        crate::pipeline::default_stages(&options(Mode::Live, SourceSpec::Push), rig)
    }

    /// One frame carrying a pose for each of `tracks`, so that per-track state is observable.
    fn frame(rig: &Rig, index: u64, tracks: &[(u64, f32)]) -> Frame {
        let mut f = Frame::new("session", index, index as f64 / 30.0);
        for &(track, angle) in tracks {
            let mut p = mocap_rig::rest_pose(rig);
            p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], angle);
            let mut s = Subject::new(track);
            s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
            f.subjects.push(s);
        }
        f
    }

    fn write_take(path: &std::path::Path, frames: u64) {
        let rig = Rig::canonical();
        let mut rng = Lcg(0x5e55);
        let mut w = TakeWriter::create(path, TakeHeader::new("src", Mode::Transfer)).expect("open");
        for i in 0..frames {
            let p = random_pose(&rig, &mut rng, 0.3);
            let mut f = Frame::new("src", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
    }

    /// Collects the poses a subscriber receives, waiting only on silence.
    fn drain_poses(outbox: &Outbox, want: usize) -> Vec<PoseFrame> {
        let mut got = vec![];
        while got.len() < want {
            match outbox.pop_timeout(Duration::from_secs(10)) {
                Some(ServerMessage::Event(Event::Pose { frame, .. })) => got.push(frame),
                Some(_) => {}
                None => break,
            }
        }
        got
    }

    #[test]
    fn the_back_pressure_policy_follows_the_mode() {
        let rig = Arc::new(Rig::canonical());
        for (mode, want) in [
            (Mode::Live, Policy::DropOldest),
            (Mode::Transfer, Policy::Block),
        ] {
            let s = Session::new(
                1,
                options(mode, SourceSpec::Push),
                "canonical".into(),
                default_stages(&rig),
                env(&rig, 4),
            );
            assert_eq!(s.policy(), want, "{mode:?}");
            s.close();
        }
    }

    /// A stage slow enough that the input queue fills while the test pushes.
    struct Slow(Duration);
    impl Mapper for Slow {
        fn map(&mut self, _f: &Frame, _s: &Style) -> Vec<PoseFrame> {
            std::thread::sleep(self.0);
            vec![]
        }
    }

    fn slow_stages(d: Duration) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(Slow(d)),
            retarget: Box::new(Identity),
            engine: Box::new(crate::pipeline::EngineResampler::new(60.0)),
        }
    }

    /// docs/modes.md: Live *drops oldest*, Transfer *blocks and never drops*. The session is
    /// where the policy is chosen; `queue.rs` tests the mechanism itself.
    #[test]
    fn live_drops_under_load_and_transfer_does_not() {
        let rig = Arc::new(Rig::canonical());
        let push = |mode| {
            let s = Session::new(
                1,
                options(mode, SourceSpec::Push),
                "canonical".into(),
                slow_stages(Duration::from_millis(20)),
                env(&rig, 2),
            );
            for i in 0..12 {
                assert!(s.push_frame(frame(&rig, i, &[])), "push must be accepted");
            }
            // Every frame has been accounted for once the pipeline is idle.
            while s.info().frames_out + s.info().dropped < 12 {
                std::thread::sleep(Duration::from_millis(5));
            }
            let info = s.info();
            s.close();
            info
        };
        let live = push(Mode::Live);
        assert_eq!(live.frames_in, 12);
        assert!(live.dropped > 0, "Live must drop oldest under load");
        assert_eq!(live.frames_out + live.dropped, 12);
        let transfer = push(Mode::Transfer);
        assert_eq!(
            (transfer.frames_in, transfer.frames_out, transfer.dropped),
            (12, 12, 0),
            "Transfer must never drop a frame"
        );
    }

    #[test]
    fn each_track_gets_its_own_solver_state() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 16),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Poses], outbox.clone())
            .unwrap();
        // Two subjects held at different elbow angles for several frames.
        for i in 0..4 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.0), (2, 0.6)])));
        }
        let poses = drain_poses(&outbox, 8);
        assert_eq!(poses.len(), 8);
        let fa = rig.idx("forearm_l");
        let angle = |track: u64| {
            poses
                .iter()
                .filter(|p| p.track_id == track)
                .map(|p| p.pose.rotations[fa].angle_to(Quat::IDENTITY))
                .next_back()
                .expect("a pose per track")
        };
        // Each track keeps its own pose: state does not leak between them. The noise floor of
        // `angle_to` is ~9e-4 rad, so nothing here is asserted tighter than 1e-3.
        assert!(angle(1) < 0.05, "track 1: {}", angle(1));
        assert!((angle(2) - 0.6).abs() < 0.05, "track 2: {}", angle(2));
        s.close();
    }

    #[test]
    fn a_push_session_cycles_between_idle_and_capturing() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 4),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![], outbox.clone()).unwrap();
        assert_eq!(s.state(), SessionState::Idle);
        s.start_capture().expect("start");
        assert_eq!(s.state(), SessionState::Capturing);
        // Idempotent: a second start does not reset or duplicate anything.
        s.start_capture().expect("start again");
        assert_eq!(s.state(), SessionState::Capturing);
        s.stop_capture();
        assert_eq!(s.state(), SessionState::Idle);
        // Stopping when already idle is a no-op.
        s.stop_capture();
        assert_eq!(s.state(), SessionState::Idle);
        // State changes reach every subscriber regardless of the streams it asked for.
        let states: Vec<SessionState> = std::iter::from_fn(|| outbox.pop_timeout(Duration::ZERO))
            .filter_map(|m| match m {
                ServerMessage::Event(Event::SessionState { state, .. }) => Some(state),
                _ => None,
            })
            .collect();
        assert_eq!(
            states,
            vec![SessionState::Capturing, SessionState::Idle],
            "an unchanged state must not be republished"
        );
        s.close();
    }

    #[test]
    fn a_take_source_finishes_and_then_replays_again() {
        let path = tmp("replay.take");
        write_take(&path, 6);
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(
                Mode::Transfer,
                SourceSpec::Take {
                    path: path.display().to_string(),
                    realtime: false,
                    looped: false,
                },
            ),
            "canonical".into(),
            slow_stages(Duration::ZERO),
            env(&rig, 8),
        );
        s.start_capture().expect("start");
        while s.state() != SessionState::Finished {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(s.info().frames_in, 6);
        // A finished source can be started again: `stop_capture` joins the old source thread
        // first, so the second run does not race the first.
        s.stop_capture();
        s.start_capture().expect("restart");
        while s.state() != SessionState::Finished {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(s.info().frames_in, 12);
        s.close();
    }

    #[test]
    fn a_missing_source_file_fails_without_changing_the_state() {
        let rig = Arc::new(Rig::canonical());
        for source in [
            SourceSpec::Take {
                path: "/nonexistent.take".into(),
                realtime: false,
                looped: false,
            },
            SourceSpec::Bvh {
                path: "/nonexistent.bvh".into(),
                realtime: false,
            },
        ] {
            let s = Session::new(
                1,
                options(Mode::Transfer, source),
                "canonical".into(),
                slow_stages(Duration::ZERO),
                env(&rig, 4),
            );
            assert!(s.start_capture().is_err());
            assert_eq!(s.state(), SessionState::Idle, "a failed start stays idle");
            s.close();
        }
    }

    #[test]
    fn closing_joins_the_threads_and_is_safe_twice() {
        let path = tmp("close.take");
        write_take(&path, 8);
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(
                Mode::Transfer,
                SourceSpec::Take {
                    path: path.display().to_string(),
                    realtime: true,
                    looped: true,
                },
            ),
            "canonical".into(),
            slow_stages(Duration::from_millis(5)),
            env(&rig, 4),
        );
        s.start_capture().expect("start");
        s.close();
        // Both threads have been joined and taken, and the input queue is closed, so nothing is
        // still running behind the session.
        assert!(s.source.lock().expect("lock").is_none());
        assert!(s.worker.lock().expect("lock").is_none());
        assert!(s.input.is_closed());
        assert!(
            !s.push_frame(frame(&rig, 0, &[])),
            "a closed session takes no frames"
        );
        s.close();
    }

    #[test]
    fn recording_is_exclusive_and_reports_its_path() {
        let path = tmp("rec.take");
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Transfer, SourceSpec::Push),
            "student-s".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        assert!(s.stop_recording().is_err(), "not recording yet");
        s.start_recording(&path.display().to_string())
            .expect("start");
        assert_eq!(s.info().recording, Some(path.display().to_string()));
        assert_eq!(
            s.start_recording(&path.display().to_string()),
            Err("already recording".into())
        );
        for i in 0..3 {
            s.push_frame(frame(&rig, i, &[(1, 0.1)]));
        }
        // `push_frame` only enqueues: the processing thread records a frame when it reaches it,
        // so stopping straight away races it and the recorded count comes back short on a loaded
        // machine. Wait for the frames to come out, bounded by a lack of progress rather than by
        // the clock, so a real regression still fails instead of hanging.
        let mut idle = Instant::now();
        let mut seen = 0;
        while s.info().frames_out < 3 {
            let now = s.info().frames_out;
            if now > seen {
                seen = now;
                idle = Instant::now();
            } else if idle.elapsed() > Duration::from_secs(10) {
                panic!("only {now} of 3 frames were processed");
            }
            std::thread::yield_now();
        }
        let (got, frames) = s.stop_recording().expect("stop");
        assert_eq!((got, frames), (path.display().to_string(), 3));
        assert_eq!(s.info().recording, None);
        // The tier is recorded with the Take, so a Live recording can be re-processed later
        // (docs/modes.md, "Live to Transfer workflow").
        let r = TakeReader::open(&path).expect("open");
        assert_eq!(
            r.header.metadata.get(keys::TIER),
            Some(&Value::Text("student-s".into()))
        );
        s.close();
    }

    /// Collects the engine samples a subscriber receives, waiting only on silence.
    fn drain_engine(outbox: &Outbox, want: usize) -> Vec<PoseFrame> {
        let mut got = vec![];
        while got.len() < want {
            match outbox.pop_timeout(Duration::from_secs(10)) {
                Some(ServerMessage::Event(Event::Engine { frame, .. })) => got.push(frame),
                Some(_) => {}
                None => break,
            }
        }
        got
    }

    /// Waits for `n` frames to come out of the pipeline, bounded by a lack of progress rather
    /// than by the clock, so a real regression fails instead of hanging.
    fn wait_processed(s: &Session, n: u64) {
        let mut idle = Instant::now();
        let mut seen = 0;
        while s.info().frames_out < n {
            let now = s.info().frames_out;
            if now > seen {
                seen = now;
                idle = Instant::now();
            } else if idle.elapsed() > Duration::from_secs(10) {
                panic!("only {now} of {n} frames were processed");
            }
            std::thread::yield_now();
        }
    }

    /// docs/modes.md, "Engine-ready output": *output is sampled at a fixed rate with
    /// timestamps*. The grid is in the session clock, so it is fixed whatever the frames'
    /// arrival rate is — here they are pushed as fast as the loop runs while claiming 30 Hz
    /// timestamps, and the feed still comes out at 60 Hz on those timestamps.
    #[test]
    fn the_engine_feed_is_fixed_rate_and_timestamped() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 32),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Engine], outbox.clone())
            .unwrap();
        for i in 0..9 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.1)])));
        }
        // 9 frames spanning 8/30 s: sample 0 plus one every 1/60 s up to 16/60.
        let samples = drain_engine(&outbox, 17);
        assert_eq!(samples.len(), 17, "60 Hz over 8/30 s");
        for (i, p) in samples.iter().enumerate() {
            let want = i as f64 / 60.0;
            assert!(
                (p.timestamp - want).abs() < 1e-9,
                "sample {i} at {} wanted {want}",
                p.timestamp
            );
        }
        s.close();
    }

    /// docs/modes.md: *only the deform skeleton plus `root` is exported; system bones (IK
    /// effectors, centre of mass) never leave the daemon*. The feed is the place that could
    /// break it, because the poses it resamples do carry effector names in their contacts.
    #[test]
    fn no_system_bone_reaches_the_engine_feed() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 32),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(512));
        s.subscribe(
            1,
            vec![StreamKind::Poses, StreamKind::Engine],
            outbox.clone(),
        )
        .unwrap();
        for i in 0..8 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.1)])));
        }
        wait_processed(&s, 8);
        let mut poses = vec![];
        let mut samples = vec![];
        while let Some(m) = outbox.pop_timeout(Duration::from_millis(200)) {
            match m {
                ServerMessage::Event(Event::Pose { frame, .. }) => poses.push(frame),
                ServerMessage::Event(Event::Engine { frame, .. }) => samples.push(frame),
                _ => {}
            }
        }
        assert_eq!(poses.len(), 8);
        assert!(samples.len() >= 14, "{}", samples.len());
        // Not vacuous: the poses the feed resamples do name system bones.
        let named: Vec<&str> = poses
            .iter()
            .flat_map(|p| p.contacts.iter().map(|c| c.effector.as_str()))
            .collect();
        assert!(!named.is_empty(), "the poses stream carries no contacts");
        for name in &named {
            assert!(
                rig.system_bone(name).is_some(),
                "{name} is not a system bone, so this test proves nothing"
            );
        }
        // ...and none of them reaches the feed, which carries the deform bones and nothing else.
        for p in &samples {
            assert!(p.contacts.is_empty(), "a system bone reached the feed");
            assert_eq!(
                p.pose.rotations.len(),
                rig.joints.len(),
                "the feed carries exactly the deform bones"
            );
            for channel in p.pose.channels.keys() {
                assert!(
                    rig.system_bone(channel).is_none(),
                    "channel {channel} names a system bone"
                );
            }
        }
        s.close();
    }

    /// docs/modes.md: *no Blender-specific conventions leak into the stream (conversion at the
    /// edges)*. The feed is in mocap-core's conventions — Y-up, metres — and the addon converts
    /// on its own side, so a pelvis lifted along +Y arrives lifted along +Y.
    #[test]
    fn the_engine_feed_is_y_up_metres() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 32),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Engine], outbox.clone())
            .unwrap();
        let root = [0.2f32, 1.3, 0.4];
        for i in 0..4 {
            let mut f = Frame::new("session", i, i as f64 / 30.0);
            let mut p = mocap_rig::rest_pose(&rig);
            p.root_position = root;
            let mut sub = Subject::new(1);
            sub.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(sub);
            assert!(s.push_frame(f));
        }
        let samples = drain_engine(&outbox, 6);
        assert!(!samples.is_empty());
        let got = samples.last().expect("a sample").pose.root_position;
        for (a, b) in got.iter().zip(&root) {
            assert!((a - b).abs() < 1e-3, "{got:?} is not {root:?} in metres");
        }
        // Explicitly not Blender's Z-up: that conversion would move the 1.3 m into z.
        let blender = mocap_core::math::blender::position_to_blender(root);
        assert!(
            (got[1] - blender[1]).abs() > 0.5,
            "the stream looks Z-up: {got:?}"
        );
        s.close();
    }

    /// A Live session records its engine output as a glTF clip, written through mocap-io's
    /// writer (docs/modes.md, "Engine-ready output", delivery (b)).
    #[test]
    fn a_live_session_records_a_gltf_clip() {
        let path = tmp("session.glb");
        let _ = std::fs::remove_file(&path);
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 32),
        );
        s.start_recording(&path.display().to_string())
            .expect("start");
        assert_eq!(s.info().recording, Some(path.display().to_string()));
        // A Take recording and a clip recording are the same exclusive slot.
        assert_eq!(
            s.start_recording(&tmp("also.take").display().to_string()),
            Err("already recording".into())
        );
        for i in 0..8 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.2)])));
        }
        wait_processed(&s, 8);
        let (got, frames) = s.stop_recording().expect("stop");
        assert_eq!(got, path.display().to_string());
        assert!(frames >= 14, "{frames} samples at 60 Hz over 7/30 s");
        assert_eq!(s.info().recording, None);
        // The file mocap-io's reader accepts, with a keyframe per recorded sample.
        let bytes = std::fs::read(&path).expect("the clip landed");
        let (doc, _) = mocap_io::gltf::read_glb(&bytes).expect("mocap-io accepts the clip");
        let input = doc["animations"][0]["samplers"][0]["input"]
            .as_u64()
            .expect("a sampler input");
        let keys = doc["accessors"][input as usize]["count"].as_u64();
        assert_eq!(keys, Some(frames), "a keyframe per recorded sample");
        s.close();
    }

    /// Stopping in the middle of a session leaves a complete clip, not a truncated one: the
    /// document is built whole and moved into place, and the session keeps running afterwards.
    #[test]
    fn stopping_a_clip_mid_session_leaves_a_complete_clip() {
        let path = tmp("mid-session.glb");
        let _ = std::fs::remove_file(&path);
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 32),
        );
        s.start_capture().expect("start");
        s.start_recording(&path.display().to_string())
            .expect("record");
        for i in 0..6 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.2)])));
        }
        wait_processed(&s, 6);
        // Stop while the session is still capturing.
        let (_, frames) = s.stop_recording().expect("stop");
        assert_eq!(s.state(), SessionState::Capturing);
        let bytes = std::fs::read(&path).expect("the clip landed");
        let (doc, _) = mocap_io::gltf::read_glb(&bytes).expect("a complete document");
        let input = doc["animations"][0]["samplers"][0]["input"]
            .as_u64()
            .expect("a sampler input");
        let keys = doc["accessors"][input as usize]["count"].as_u64();
        assert_eq!(keys, Some(frames), "the clip is complete, not cut off");
        // The session goes on, and what it produces afterwards does not reach the stopped clip.
        for i in 6..14 {
            assert!(s.push_frame(frame(&rig, i, &[(1, 0.4)])));
        }
        wait_processed(&s, 14);
        assert_eq!(
            std::fs::read(&path).expect("still there"),
            bytes,
            "a stopped clip must not keep growing"
        );
        s.close();
    }

    /// Recording nothing leaves no file: a path that exists holds a clip.
    #[test]
    fn a_clip_that_recorded_nothing_leaves_no_file() {
        let path = tmp("never-captured.glb");
        let _ = std::fs::remove_file(&path);
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        s.start_recording(&path.display().to_string())
            .expect("start");
        assert!(s.stop_recording().is_err(), "nothing was recorded");
        assert!(!path.exists());
        // The slot is free again after a failed stop.
        s.start_recording(&path.display().to_string())
            .expect("start again");
        s.close();
    }

    #[test]
    fn subscriptions_are_one_per_connection_and_removable() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        let first: Arc<Outbox> = Arc::new(Queue::new(16));
        let second: Arc<Outbox> = Arc::new(Queue::new(16));
        s.subscribe(1, vec![StreamKind::Poses], first.clone())
            .unwrap();
        // The same connection re-subscribing replaces its earlier registration rather than
        // doubling every event.
        s.subscribe(1, vec![StreamKind::Poses], second.clone())
            .unwrap();
        s.push_frame(frame(&rig, 0, &[(1, 0.2)]));
        assert!(drain_poses(&second, 1).len() == 1);
        assert!(first.is_empty(), "the replaced outbox must get nothing");
        s.unsubscribe(1);
        s.unsubscribe(1);
        s.push_frame(frame(&rig, 1, &[(1, 0.2)]));
        // Nothing arrives after unsubscribing (a short wait: this asserts absence).
        assert_eq!(second.pop_timeout(Duration::from_millis(200)), None);
        s.close();
    }

    #[test]
    fn only_live_sessions_report_a_governor() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Transfer, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        for i in 0..4 {
            s.push_frame(frame(&rig, i, &[(1, 0.0)]));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            s.governor_status(),
            None,
            "Transfer has no budget governor (docs/modes.md)"
        );
        s.close();
    }

    /// Records the quality-ladder steps the governor pushes down to extraction.
    struct Degradable(Arc<AtomicU32>);
    impl Extraction for Degradable {
        fn process(&mut self, frame: Frame) -> Frame {
            frame
        }
        fn set_ladder_step(&mut self, step: u32) {
            self.0.store(step, Ordering::SeqCst);
        }
    }

    /// docs/modes.md, design rule 7: the governor *moves the session along a quality ladder*.
    /// This is the wiring test - a step decided by the governor must reach the extraction stage
    /// and be reported in the frame metadata - so it drives a mapper that cannot meet the 30 Hz
    /// deadline and waits for the governor to react. No assertion on how long that takes: the
    /// governor's evaluation interval is wall-clock, but the frame rate is not.
    #[test]
    fn a_ladder_step_reaches_the_extraction_stage() {
        let rig = Arc::new(Rig::canonical());
        let step = Arc::new(AtomicU32::new(0));
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            Stages {
                extraction: Box::new(Degradable(step.clone())),
                // 40 ms per frame against a 33 ms deadline: p99 is over budget at once.
                mapper: Box::new(Slow(Duration::from_millis(40))),
                retarget: Box::new(Identity),
                engine: Box::new(crate::pipeline::EngineResampler::new(60.0)),
            },
            env(&rig, 2),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(
            1,
            vec![StreamKind::Frames, StreamKind::Governor],
            outbox.clone(),
        )
        .unwrap();
        let mut i = 0;
        let give_up = Instant::now() + Duration::from_secs(60);
        while step.load(Ordering::SeqCst) == 0 {
            assert!(Instant::now() < give_up, "the governor never stepped down");
            s.push_frame(frame(&rig, i, &[(1, 0.0)]));
            i += 1;
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(step.load(Ordering::SeqCst), 1, "one rung at a time");
        // The degradation is visible to clients, in the frames and in the governor report.
        let mut saw_step = false;
        let mut saw_report = false;
        while let Some(m) = outbox.pop_timeout(Duration::from_secs(5)) {
            match m {
                ServerMessage::Event(Event::Frame { frame, .. }) => {
                    assert_eq!(frame.mode(), Some(Mode::Live));
                    if frame.metadata.get(keys::LADDER_STEP) == Some(&Value::Int(1)) {
                        saw_step = true;
                    }
                }
                ServerMessage::Event(Event::Governor { status, .. }) => {
                    assert!(status.over_budget);
                    assert_eq!(status.tier, "canonical");
                    saw_report = true;
                }
                _ => {}
            }
            if saw_step && saw_report {
                break;
            }
            s.push_frame(frame(&rig, i, &[(1, 0.0)]));
            i += 1;
        }
        assert!(
            saw_step,
            "the ladder step must be reported in frame metadata"
        );
        assert!(
            saw_report,
            "the governor must report its status to subscribers"
        );
        assert!(s.governor_status().is_some_and(|g| g.ladder_step >= 1));
        s.close();
    }

    #[test]
    fn an_invalid_frame_is_dropped_without_stopping_the_pipeline() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Live, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Poses], outbox.clone())
            .unwrap();
        // Two frames claiming the same index: the stream validator rejects the second.
        s.push_frame(frame(&rig, 0, &[(1, 0.1)]));
        s.push_frame(frame(&rig, 0, &[(1, 0.1)]));
        s.push_frame(frame(&rig, 1, &[(1, 0.1)]));
        let poses = drain_poses(&outbox, 3);
        assert_eq!(poses.len(), 2, "the duplicate frame must be dropped");
        assert_eq!(s.info().frames_out, 2);
        s.close();
    }

    /// The **unstyled** pipeline, as the baseline the default session is measured against: a
    /// plain `CanonicalMapper` with no style stack over it, carrying the same post-processing
    /// pass the shipped stages do (`DMN-11`) because that pass is not style — only its
    /// deformation channels are scaled by `s`, and those are exactly zero at `s = 0`.
    ///
    /// Keeping it hand-built is the point: the assertions below cannot be satisfied by the
    /// default stages comparing themselves.
    fn unstyled_stages(rig: &Rig) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(crate::stages::PostMapper::new(
                crate::pipeline::CanonicalMapper::new(rig.clone()),
                rig.clone(),
                Mode::Live,
            )),
            retarget: Box::new(Identity),
            engine: Box::new(crate::pipeline::EngineResampler::new(60.0)),
        }
    }

    /// Runs `frames` through a Transfer session built from `stages` at style `style`, and
    /// collects the poses a subscriber sees. Transfer blocks rather than dropping, so the output
    /// is a function of the input alone.
    fn session_poses(stages: Stages, style: &Style, frames: &[Frame]) -> Vec<PoseFrame> {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Transfer, SourceSpec::Push),
            "canonical".into(),
            stages,
            env(&rig, 64),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Poses], outbox.clone())
            .unwrap();
        s.set_style(style.clone());
        for f in frames {
            s.push_frame(f.clone());
        }
        let poses = drain_poses(&outbox, frames.len());
        s.close();
        poses
    }

    /// `DMN-8` at the level that matters: a session configured with a target character
    /// delivers that character's poses to a subscriber, through the whole session machinery
    /// rather than through a stage held in a test.
    #[test]
    fn a_session_configured_with_a_target_delivers_that_characters_poses() {
        let rig = Rig::canonical();
        let frames = varied_frames(&rig, 8);
        let canonical = Rig::canonical();
        let mut target_rig = canonical.with_proportions(&mocap_rig::rig::Proportions {
            scale: 1.4,
            ..Default::default()
        });
        target_rig.name = "tall".into();
        let target = mocap_retarget::TargetRig::automapped(&canonical, target_rig)
            .expect("a scaled canonical conforms");
        let factory = crate::stages::stages_retargeting_onto(target);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let onto = session_poses(
            factory(&options(Mode::Transfer, SourceSpec::Push), &rig),
            &hot,
            &frames,
        );
        assert!(!onto.is_empty());
        assert!(
            onto.iter().all(|p| p.skeleton_id == "tall"),
            "a session's poses must name the character it was given"
        );
        // And the default session is still canonical, so this is not a change of baseline.
        let plain = session_poses(default_stages(&rig), &hot, &frames);
        assert!(plain.iter().all(|p| p.skeleton_id != "tall"));
        assert_ne!(onto, plain);
    }

    /// `DMN-12`/`CORE-10` end to end through the session machinery: the character arrives in the
    /// session's **own options**, the stages are resolved from them, and the poses a subscriber
    /// receives are that character's — with `SessionInfo` naming it, which is how a client knows
    /// its description was understood rather than ignored by a daemon that predates the field.
    #[test]
    fn a_session_that_named_its_own_character_delivers_and_reports_it() {
        let rig = Arc::new(Rig::canonical());
        let frames = varied_frames(&rig, 8);
        let opts = SessionOptions {
            target: Some(
                mocap_core::protocol::TargetCharacter {
                    proportions: mocap_core::protocol::TargetProportions {
                        scale: 1.3,
                        group: Default::default(),
                    },
                    ..mocap_core::protocol::TargetCharacter::new("sessions")
                }
                .into(),
            ),
            ..options(Mode::Transfer, SourceSpec::Push)
        };
        let stages = crate::stages::stages_for(&opts, &rig, &crate::pipeline::default_stages)
            .expect("a scaled canonical conforms");
        let s = Session::new(1, opts, "canonical".into(), stages, env(&rig, 64));
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Poses], outbox.clone())
            .unwrap();
        for f in &frames {
            s.push_frame(f.clone());
        }
        let poses = drain_poses(&outbox, frames.len());
        let info = s.info();
        s.close();

        assert_eq!(poses.len(), frames.len());
        assert!(
            poses.iter().all(|p| p.skeleton_id == "sessions"),
            "the poses must name the character the session asked for"
        );
        assert_eq!(
            info.target.as_deref(),
            Some("sessions"),
            "and so must the session listing"
        );
        // Not the identity case: a default session's poses stay canonical.
        let plain = session_poses(default_stages(&rig), &Style::default(), &frames);
        assert!(plain.iter().all(|p| p.skeleton_id != "sessions"));
    }

    /// `DMN-7` at the level that matters: not that a `StyledMapper` styles, but that the session
    /// a client can actually create does. `DaemonConfig::stages` defaults to
    /// `pipeline::default_stages`, which is what this builds.
    #[test]
    fn a_default_configured_session_styles_at_s_above_zero() {
        let rig = Rig::canonical();
        let frames = varied_frames(&rig, 8);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let styled = session_poses(default_stages(&rig), &hot, &frames);
        let plain = session_poses(unstyled_stages(&rig), &hot, &frames);
        assert_eq!(styled.len(), frames.len());
        assert_eq!(styled.len(), plain.len());
        assert_ne!(
            styled, plain,
            "a default session must apply the style stage at s = 1"
        );

        // The contract that bounds it, at session level: at s = 0 the two agree bitwise, so
        // styling by default costs the realism path nothing. Since `DMN-11` the baseline is
        // post-processed too, so what this says is that at s = 0 a default session is exactly
        // the canonical solve post-processed with no style — not that it is the bare solve.
        let cold = Style::default();
        assert_eq!(cold.s, 0.0, "Style::default must be the s = 0 baseline");
        assert_eq!(
            session_poses(default_stages(&rig), &cold, &frames),
            session_poses(unstyled_stages(&rig), &cold, &frames)
        );
        // And no deformation channel is written at all, exactly rather than nearly.
        for p in session_poses(default_stages(&rig), &cold, &frames) {
            for (k, v) in &p.pose.channels {
                assert_eq!(*v, 0.0, "{k} must be exactly zero at s = 0");
            }
        }
    }

    /// Frames of varied poses: a pose the camera already reads clearly gives the staging search
    /// nothing to improve, which would make the test below vacuous.
    fn varied_frames(rig: &Rig, n: u64) -> Vec<Frame> {
        let mut rng = Lcg(0xcafe);
        (0..n)
            .map(|i| {
                let p = random_pose(rig, &mut rng, 0.3);
                let mut f = Frame::new("session", i, i as f64 / 30.0);
                let mut s = Subject::new(1);
                s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
                f.subjects.push(s);
                f
            })
            .collect()
    }

    /// Runs `frames` through a default-configured session, with and without a calibration to
    /// resolve the style's camera against.
    fn staged_session(calibration: Option<Calibration>, frames: &[Frame]) -> Vec<PoseFrame> {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Transfer, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 64),
        );
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        s.subscribe(1, vec![StreamKind::Poses], outbox.clone())
            .unwrap();
        s.set_style(Style {
            s: 1.0,
            camera: Some("front".into()),
            ..Style::default()
        });
        if let Some(c) = calibration {
            s.push_calibration(c);
        }
        for f in frames {
            s.push_frame(f.clone());
        }
        let poses = drain_poses(&outbox, frames.len());
        s.close();
        poses
    }

    #[test]
    fn a_pushed_calibration_reaches_the_style_stage() {
        // DMN-6 end to end, now over the default stages (`DMN-7`): the camera the client names
        // resolves through the calibration the client pushed, and the staging operator changes
        // the session's own output. Both runs are styled at s = 1 and name the same camera, so
        // the calibration is the only difference -- the assertion cannot be satisfied by styling
        // alone.
        let rig = Rig::canonical();
        let frames = varied_frames(&rig, 8);
        let staged = staged_session(Some(front_calibration()), &frames);
        let abstained = staged_session(None, &frames);
        assert_eq!(staged.len(), frames.len());
        assert_eq!(staged.len(), abstained.len());
        assert_ne!(
            staged, abstained,
            "a pushed calibration must make the staging operator fire"
        );
    }

    #[test]
    fn a_pushed_calibration_is_adopted() {
        let rig = Arc::new(Rig::canonical());
        let s = Session::new(
            1,
            options(Mode::Transfer, SourceSpec::Push),
            "canonical".into(),
            default_stages(&rig),
            env(&rig, 8),
        );
        s.push_calibration(Calibration::default());
        s.push_frame(frame(&rig, 0, &[(1, 0.0)]));
        while s.info().frames_out < 1 {
            std::thread::sleep(Duration::from_millis(5));
        }
        // The calibration reaches the recording header, which is the observable effect.
        let path = tmp("calibrated.take");
        s.start_recording(&path.display().to_string()).expect("rec");
        s.push_frame(frame(&rig, 1, &[(1, 0.0)]));
        let (_, frames) = s.stop_recording().expect("stop");
        assert_eq!(frames, 1);
        assert!(
            TakeReader::open(&path)
                .expect("open")
                .header
                .calibration
                .is_some()
        );
        s.close();
    }
}
