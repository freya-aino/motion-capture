//! Daemon socket protocol: messages between `mocap-daemon` and its clients (Blender addon, CLI,
//! engine plugins). Defined here so every client shares one schema; encoded with [`crate::wire`].
//!
//! Flow: the client sends [`ClientMessage::Hello`], the daemon answers [`ServerMessage::Welcome`]
//! or [`ServerMessage::Refused`], which carries both a [`RefusalKind`] to branch on and
//! human-readable text. After that the client sends
//! requests and the daemon answers each with a response carrying the same id, interleaved with
//! asynchronous [`Event`]s for the streams the client subscribed to.

use crate::calibration::Calibration;
use crate::mode::Mode;
use crate::pose::PoseFrame;
use crate::stream::Frame;
use serde::{Deserialize, Serialize};

/// The protocol is versioned together with the stream schema.
pub const PROTOCOL_VERSION: (u16, u16) = crate::stream::SCHEMA_VERSION;

pub type SessionId = u64;
pub type JobId = u64;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClientMessage {
    Hello {
        protocol: (u16, u16),
        client: String,
    },
    Request {
        id: u64,
        command: Command,
    },
    /// A frame for a session whose source is [`SourceSpec::Push`].
    PushFrame {
        session: SessionId,
        frame: Frame,
    },
    /// Extrinsics (and pinhole model, if known) from the external capture system.
    PushCalibration {
        session: SessionId,
        calibration: Calibration,
    },
}

/// Why a handshake was refused, so a client can react without parsing `reason`.
///
/// `reason` stays the human-readable text; this is the part clients may branch on. A cause this
/// client does not know, and a message from a daemon that predates the field, both decode as
/// [`RefusalKind::Other`] — so adding a cause here is not a breaking change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefusalKind {
    /// The client's protocol major version is incompatible with the daemon's.
    IncompatibleVersion,
    /// The first message was not `Hello`.
    ExpectedHello,
    #[default]
    Other,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ServerMessage {
    Welcome {
        protocol: (u16, u16),
        server: String,
        capabilities: Vec<String>,
    },
    Refused {
        /// Machine-readable cause. `#[serde(default)]` so a message from a daemon predating
        /// this field still decodes, as [`RefusalKind::Other`].
        #[serde(default)]
        kind: RefusalKind,
        reason: String,
    },
    Response {
        id: u64,
        result: Result<Reply, String>,
    },
    Event(Event),
}

/// Where a session's Perception Stream comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SourceSpec {
    /// Frames are pushed by a client (an adaptor for the external capture system, another tracker).
    Push,
    /// Replay a Take file; `realtime` paces frames by their timestamps.
    Take {
        path: String,
        realtime: bool,
        looped: bool,
    },
    /// Import a BVH file (retarget-in to the Canonical Rig).
    Bvh { path: String, realtime: bool },
}

/// Which streams a session sends to subscribers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamKind {
    /// Perception Stream frames after extraction.
    Frames,
    /// Poses after the mapper and retargeting (Body State / Character pose).
    Poses,
    /// Engine output: poses resampled at the session's fixed engine rate.
    Engine,
    /// Budget governor reports (Live).
    Governor,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionOptions {
    pub mode: Mode,
    /// Model tier for Live sessions; `None` lets the governor pick the largest that fits.
    #[serde(default)]
    pub tier: Option<String>,
    pub source: SourceSpec,
    /// Fixed output rate for the engine stream (Live); defaults to the simulation tick.
    #[serde(default)]
    pub engine_rate_hz: Option<f32>,
}

/// Style controls (mocap-style). `s = 0` is physical realism.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub s: f32,
    #[serde(default)]
    pub text: Option<String>,
    /// Camera used for camera-referenced staging.
    #[serde(default)]
    pub camera: Option<String>,
    #[serde(default)]
    pub squash_stretch: bool,
}

impl Default for Style {
    fn default() -> Self {
        Style {
            s: 0.0,
            text: None,
            camera: None,
            squash_stretch: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Command {
    Status,
    ListSessions,
    CreateSession(SessionOptions),
    CloseSession {
        session: SessionId,
    },
    StartCapture {
        session: SessionId,
    },
    StopCapture {
        session: SessionId,
    },
    StartRecording {
        session: SessionId,
        path: String,
    },
    StopRecording {
        session: SessionId,
    },
    Subscribe {
        session: SessionId,
        streams: Vec<StreamKind>,
    },
    Unsubscribe {
        session: SessionId,
    },
    SetStyle {
        session: SessionId,
        style: Style,
    },
    /// Read a Take's header.
    LoadTake {
        path: String,
    },
    /// Transfer job: process a Take and write the result as a glTF clip at `output`.
    Retarget {
        take: String,
        output: String,
        #[serde(default)]
        track_id: Option<u64>,
    },
    /// Transfer job: process a Take and stream the resulting poses to this client as
    /// [`Event::Pose`] (for baking), from frame `start` to `end` (exclusive) every `step` frames.
    Bake {
        take: String,
        #[serde(default)]
        start: Option<u64>,
        #[serde(default)]
        end: Option<u64>,
        #[serde(default = "one")]
        step: u64,
    },
    CancelJob {
        job: JobId,
    },
    Shutdown,
}

fn one() -> u64 {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Reply {
    Ok,
    Status(DaemonStatus),
    Sessions(Vec<SessionInfo>),
    SessionCreated { session: SessionId },
    Take(TakeSummary),
    JobStarted { job: JobId },
    Recorded { path: String, frames: u64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub server: String,
    pub protocol: (u16, u16),
    pub sessions: usize,
    pub jobs: usize,
    pub uptime_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionState {
    Idle,
    Capturing,
    /// Source exhausted (end of Take).
    Finished,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session: SessionId,
    pub mode: Mode,
    pub tier: String,
    pub state: SessionState,
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    pub recording: Option<String>,
}

/// Summary of a Take header.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeSummary {
    pub path: String,
    pub schema: (u16, u16),
    pub session_id: String,
    pub frames: u64,
    pub duration_s: f64,
    pub topologies: Vec<String>,
    pub source_video: Vec<String>,
}

/// Live budget report (docs/modes.md). GPU figures are `None` when no probe is available.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GovernorStatus {
    pub tier: String,
    /// 0 = full quality; each step is one rung down the quality ladder.
    pub ladder_step: u32,
    pub ladder_label: String,
    pub cpu_util: Option<f32>,
    pub gpu_util: Option<f32>,
    pub vram_bytes: Option<u64>,
    pub frame_time_p50_ms: f32,
    pub frame_time_p99_ms: f32,
    pub latency_p50_ms: f32,
    pub over_budget: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JobOutcome {
    Completed { frames: u64, output: Option<String> },
    Cancelled,
    Failed { error: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Frame {
        session: SessionId,
        frame: Frame,
    },
    Pose {
        /// The session, or the job for [`Command::Bake`].
        source: u64,
        frame: PoseFrame,
    },
    Engine {
        session: SessionId,
        frame: PoseFrame,
    },
    Governor {
        session: SessionId,
        status: GovernorStatus,
    },
    SessionState {
        session: SessionId,
        state: SessionState,
    },
    Progress {
        job: JobId,
        done: u64,
        total: u64,
    },
    JobFinished {
        job: JobId,
        outcome: JobOutcome,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{decode, encode};

    #[test]
    fn messages_round_trip() {
        let msgs = vec![
            ClientMessage::Hello {
                protocol: PROTOCOL_VERSION,
                client: "test".into(),
            },
            ClientMessage::Request {
                id: 1,
                command: Command::CreateSession(SessionOptions {
                    mode: Mode::Live,
                    tier: None,
                    source: SourceSpec::Take {
                        path: "a.take".into(),
                        realtime: true,
                        looped: false,
                    },
                    engine_rate_hz: Some(60.0),
                }),
            },
            ClientMessage::Request {
                id: 2,
                command: Command::Bake {
                    take: "a".into(),
                    start: None,
                    end: Some(10),
                    step: 2,
                },
            },
        ];
        for m in msgs {
            let back: ClientMessage = decode(&encode(&m).unwrap()).unwrap();
            assert_eq!(back, m);
        }
        let s = ServerMessage::Response {
            id: 3,
            result: Err("nope".into()),
        };
        assert_eq!(decode::<ServerMessage>(&encode(&s).unwrap()).unwrap(), s);
    }
}
