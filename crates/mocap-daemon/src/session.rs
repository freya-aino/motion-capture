//! A session: one source feeding one pipeline, with subscribers, recording and (Live) the
//! budget governor. Threads: a source thread (Take/BVH replay) and a processing thread,
//! connected by a bounded queue (block in Transfer, drop oldest in Live).

use crate::governor::{Governor, GpuProbe};
use crate::pipeline::{EngineResampler, Stages};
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
    style: Mutex<Style>,
    calibration: Mutex<Option<Calibration>>,
    governor: Mutex<Option<GovernorStatus>>,
    frames_in: AtomicU64,
    frames_out: AtomicU64,
    stop_source: Arc<AtomicBool>,
    source: Mutex<Option<JoinHandle<()>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    rig: Arc<Rig>,
}

/// Session-wide settings from the daemon.
pub struct SessionEnv {
    pub rig: Arc<Rig>,
    pub budget: LiveBudget,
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
            style: Mutex::new(Style::default()),
            calibration: Mutex::new(None),
            governor: Mutex::new(None),
            frames_in: AtomicU64::new(0),
            frames_out: AtomicU64::new(0),
            stop_source: Arc::new(AtomicBool::new(false)),
            source: Mutex::new(None),
            worker: Mutex::new(None),
            rig: env.rig.clone(),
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
            recording: self
                .recording
                .lock()
                .expect("lock")
                .as_ref()
                .map(|w| w.path().display().to_string()),
        }
    }

    pub fn subscribe(&self, connection: u64, streams: Vec<StreamKind>, outbox: Arc<Outbox>) {
        let mut subs = self.subscribers.lock().expect("lock");
        subs.retain(|s| s.connection != connection);
        subs.push(Subscriber {
            connection,
            streams,
            outbox,
        });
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

    pub fn start_recording(&self, path: &str) -> Result<(), String> {
        let mut rec = self.recording.lock().expect("lock");
        if rec.is_some() {
            return Err("already recording".into());
        }
        let mut h = TakeHeader::new(format!("session-{}", self.id), self.options.mode);
        h.calibration = self.calibration.lock().expect("lock").clone();
        h.metadata
            .insert(keys::TIER.into(), Value::Text(self.tier.clone()));
        *rec = Some(TakeWriter::create(path, h).map_err(|e| e.to_string())?);
        Ok(())
    }

    /// Finish the recording, waiting for the frames already queued to be written.
    pub fn stop_recording(&self) -> Result<(String, u64), String> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.input.is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        let w = self
            .recording
            .lock()
            .expect("lock")
            .take()
            .ok_or("not recording")?;
        let path = w.path().display().to_string();
        let idx = w.finish().map_err(|e| e.to_string())?;
        Ok((path, idx.frames))
    }

    pub fn governor_status(&self) -> Option<GovernorStatus> {
        self.governor.lock().expect("lock").clone()
    }

    /// Stop everything and wait for the threads.
    pub fn close(&self) {
        self.stop_capture();
        if self.recording.lock().expect("lock").is_some() {
            let _ = self.stop_recording();
        }
        self.input.close();
        if let Some(h) = self.worker.lock().expect("lock").take() {
            let _ = h.join();
        }
    }

    fn process(&self, mut stages: Stages, env: SessionEnv) {
        let mode = self.options.mode;
        let rate = self.options.engine_rate_hz.unwrap_or(env.sim_hz);
        let mut engine = EngineResampler::new(rate);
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
        while let Some(input) = self.input.pop() {
            let (frame, arrived) = match input {
                Input::Calibration(c) => {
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
            for p in poses {
                engine.push(p.clone(), &mut engine_out);
                self.publish(
                    StreamKind::Poses,
                    Event::Pose {
                        source: self.id,
                        frame: p,
                    },
                    false,
                );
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
