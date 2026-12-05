//! Direct tests for `src/protocol.rs`, the daemon wire protocol.
//!
//! These live in `tests/` rather than inline (the house convention) on purpose: `src/protocol.rs`
//! is frozen read-only for other workstreams this wave, so its coverage is added from outside.
//!
//! The `*_variant` functions below use exhaustive `match`es with no wildcard arm. Adding a
//! variant to any protocol enum therefore fails to compile until this file is updated and the
//! new variant is given a round-trip sample — that is the point of the file.

use mocap_core::calibration::{Calibration, CameraCalibration, Pinhole};
use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::pose::{Contact, Pose, PoseFrame};
use mocap_core::protocol::{
    ClientMessage, Command, DaemonStatus, Event, GovernorStatus, JobOutcome, PROTOCOL_VERSION,
    RefusalKind, Reply, ServerMessage, SessionInfo, SessionOptions, SessionState, SourceSpec,
    StreamKind, Style, TakeSummary,
};
use mocap_core::stream::{Frame, Subject, Transform, compatible};
use mocap_core::wire::{decode, encode};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeSet;
use std::fmt::Debug;

// --------------------------------------------------------------------------------------------
// Versioning and the handshake policy
// --------------------------------------------------------------------------------------------

#[test]
fn the_protocol_version_is_the_stream_schema_version() {
    assert_eq!(PROTOCOL_VERSION, mocap_core::stream::SCHEMA_VERSION);
    assert_eq!(PROTOCOL_VERSION, (0, 2));
}

/// Reference implementation of the policy the module header documents: the daemon answers
/// `Welcome` to a compatible major and `Refused` to an incompatible one.
fn handshake(hello: &ClientMessage) -> ServerMessage {
    match hello {
        ClientMessage::Hello { protocol, client } => {
            if compatible(PROTOCOL_VERSION, *protocol) {
                ServerMessage::Welcome {
                    protocol: PROTOCOL_VERSION,
                    server: "mocap-daemon".into(),
                    capabilities: vec![format!("hello:{client}")],
                }
            } else {
                ServerMessage::Refused {
                    kind: RefusalKind::Other,
                    reason: format!("protocol {protocol:?} is incompatible"),
                }
            }
        }
        _ => panic!("not a handshake"),
    }
}

fn hello(protocol: (u16, u16)) -> ClientMessage {
    ClientMessage::Hello {
        protocol,
        client: "test".into(),
    }
}

#[test]
fn the_handshake_accepts_every_minor_of_our_major_and_refuses_other_majors() {
    for minor in [0u16, 1, 2, 3, 99, u16::MAX] {
        assert!(
            matches!(
                handshake(&hello((PROTOCOL_VERSION.0, minor))),
                ServerMessage::Welcome { .. }
            ),
            "minor {minor} of our own major must be welcomed"
        );
    }
    for major in [PROTOCOL_VERSION.0 + 1, 7, u16::MAX] {
        assert!(
            matches!(
                handshake(&hello((major, PROTOCOL_VERSION.1))),
                ServerMessage::Refused { .. }
            ),
            "major {major} must be refused"
        );
    }
}

#[test]
fn the_handshake_round_trips_over_the_wire() {
    let h = hello(PROTOCOL_VERSION);
    let back: ClientMessage = decode(&encode(&h).unwrap()).unwrap();
    assert_eq!(back, h);
    let w = handshake(&back);
    assert_eq!(decode::<ServerMessage>(&encode(&w).unwrap()).unwrap(), w);
    let r = handshake(&hello((PROTOCOL_VERSION.0 + 1, 0)));
    assert_eq!(decode::<ServerMessage>(&encode(&r).unwrap()).unwrap(), r);
}

// --------------------------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------------------------

fn frame() -> Frame {
    let mut f = Frame::new("sess", 5, 0.25);
    f.subjects.push(Subject::new(1));
    f.set_mode(Mode::Live, "small");
    f
}

fn pose_frame() -> PoseFrame {
    PoseFrame {
        track_id: 1,
        frame_index: 5,
        timestamp: 0.25,
        skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
        face_set: Some(mocap_core::topology::ARKIT_52.into()),
        pose: Pose {
            root_position: [0.0, 1.0, 0.0],
            rotations: vec![Quat::IDENTITY, Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5)],
            face: vec![0.25, 0.5],
            channels: [("stretch".to_string(), 0.5)].into_iter().collect(),
        },
        confidence: vec![1.0, 0.75],
        contacts: vec![Contact {
            effector: "ik_foot_l".into(),
            position: [0.0, 0.0, 0.0],
            confidence: 0.875,
        }],
    }
}

fn calibration() -> Calibration {
    Calibration {
        cameras: vec![CameraCalibration {
            camera_id: "cam0".into(),
            world_from_camera: Transform {
                position: [0.0, 1.5, -3.0],
                rotation: Quat::IDENTITY.0,
            },
            pinhole: Some(Pinhole {
                fx: 800.0,
                fy: 800.0,
                cx: 640.0,
                cy: 360.0,
                width: 1280,
                height: 720,
            }),
        }],
    }
}

fn session_options() -> SessionOptions {
    SessionOptions {
        mode: Mode::Live,
        tier: Some("small".into()),
        source: SourceSpec::Push,
        engine_rate_hz: Some(60.0),
    }
}

fn style() -> Style {
    Style {
        s: 0.75,
        text: Some("bouncy".into()),
        camera: Some("cam0".into()),
        squash_stretch: true,
    }
}

fn daemon_status() -> DaemonStatus {
    DaemonStatus {
        server: "mocap-daemon".into(),
        protocol: PROTOCOL_VERSION,
        sessions: 2,
        jobs: 1,
        uptime_s: 123.5,
    }
}

fn session_info() -> SessionInfo {
    SessionInfo {
        session: 3,
        mode: Mode::Transfer,
        tier: "large".into(),
        state: SessionState::Capturing,
        frames_in: 100,
        frames_out: 98,
        dropped: 2,
        recording: Some("out.take".into()),
    }
}

fn take_summary() -> TakeSummary {
    TakeSummary {
        path: "a.take".into(),
        schema: PROTOCOL_VERSION,
        session_id: "sess".into(),
        frames: 120,
        duration_s: 4.0,
        topologies: vec!["canonical55".into(), "arkit52".into()],
        source_video: vec!["cam0.mp4".into()],
    }
}

fn governor_status() -> GovernorStatus {
    GovernorStatus {
        tier: "small".into(),
        ladder_step: 2,
        ladder_label: "half-res face".into(),
        cpu_util: Some(0.18),
        gpu_util: None,
        vram_bytes: Some(2_400_000_000),
        frame_time_p50_ms: 8.5,
        frame_time_p99_ms: 14.25,
        latency_p50_ms: 22.0,
        over_budget: false,
    }
}

// --------------------------------------------------------------------------------------------
// Exhaustive variant coverage
// --------------------------------------------------------------------------------------------

fn round_trip<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: &T) {
    let bytes = encode(value).unwrap();
    let back: T = decode(&bytes).unwrap();
    assert_eq!(&back, value, "cbor round trip of {value:?}");
}

/// Asserts that `samples` covers every variant `variant` can name, and that each round trips.
fn check_all<T, F>(samples: Vec<T>, variant: F, expected: &[&str])
where
    T: Serialize + DeserializeOwned + PartialEq + Debug,
    F: Fn(&T) -> &'static str,
{
    for s in &samples {
        round_trip(s);
    }
    let covered: BTreeSet<&str> = samples.iter().map(&variant).collect();
    let want: BTreeSet<&str> = expected.iter().copied().collect();
    assert_eq!(covered, want, "every variant needs a round-trip sample");
}

fn client_message_variant(m: &ClientMessage) -> &'static str {
    match m {
        ClientMessage::Hello { .. } => "Hello",
        ClientMessage::Request { .. } => "Request",
        ClientMessage::PushFrame { .. } => "PushFrame",
        ClientMessage::PushCalibration { .. } => "PushCalibration",
    }
}

#[test]
fn every_client_message_survives_a_cbor_round_trip() {
    check_all(
        vec![
            hello(PROTOCOL_VERSION),
            ClientMessage::Request {
                id: 1,
                command: Command::Status,
            },
            ClientMessage::PushFrame {
                session: 4,
                frame: frame(),
            },
            ClientMessage::PushCalibration {
                session: 4,
                calibration: calibration(),
            },
        ],
        client_message_variant,
        &["Hello", "Request", "PushFrame", "PushCalibration"],
    );
}

fn server_message_variant(m: &ServerMessage) -> &'static str {
    match m {
        ServerMessage::Welcome { .. } => "Welcome",
        ServerMessage::Refused { .. } => "Refused",
        ServerMessage::Response { .. } => "Response",
        ServerMessage::Event(_) => "Event",
    }
}

#[test]
fn every_server_message_survives_a_cbor_round_trip() {
    check_all(
        vec![
            ServerMessage::Welcome {
                protocol: PROTOCOL_VERSION,
                server: "mocap-daemon".into(),
                capabilities: vec!["frames".into(), "poses".into()],
            },
            ServerMessage::Refused {
                kind: RefusalKind::Other,
                reason: "incompatible major".into(),
            },
            ServerMessage::Response {
                id: 7,
                result: Ok(Reply::Ok),
            },
            ServerMessage::Response {
                id: 8,
                result: Err("no such session".into()),
            },
            ServerMessage::Event(Event::Progress {
                job: 1,
                done: 5,
                total: 10,
            }),
        ],
        server_message_variant,
        &["Welcome", "Refused", "Response", "Event"],
    );
}

#[test]
fn both_arms_of_a_response_result_survive_a_cbor_round_trip() {
    // `Result<Reply, String>` goes over the wire as an externally tagged enum; both arms matter.
    for result in [Ok(Reply::JobStarted { job: 9 }), Err("boom".to_string())] {
        round_trip(&ServerMessage::Response { id: 1, result });
    }
}

fn source_spec_variant(s: &SourceSpec) -> &'static str {
    match s {
        SourceSpec::Push => "Push",
        SourceSpec::Take { .. } => "Take",
        SourceSpec::Bvh { .. } => "Bvh",
    }
}

#[test]
fn every_source_spec_survives_a_cbor_round_trip() {
    check_all(
        vec![
            SourceSpec::Push,
            SourceSpec::Take {
                path: "a.take".into(),
                realtime: true,
                looped: false,
            },
            SourceSpec::Bvh {
                path: "a.bvh".into(),
                realtime: false,
            },
        ],
        source_spec_variant,
        &["Push", "Take", "Bvh"],
    );
}

fn stream_kind_variant(k: &StreamKind) -> &'static str {
    match k {
        StreamKind::Frames => "Frames",
        StreamKind::Poses => "Poses",
        StreamKind::Engine => "Engine",
        StreamKind::Governor => "Governor",
    }
}

#[test]
fn every_stream_kind_survives_a_cbor_round_trip() {
    check_all(
        vec![
            StreamKind::Frames,
            StreamKind::Poses,
            StreamKind::Engine,
            StreamKind::Governor,
        ],
        stream_kind_variant,
        &["Frames", "Poses", "Engine", "Governor"],
    );
}

fn command_variant(c: &Command) -> &'static str {
    match c {
        Command::Status => "Status",
        Command::ListSessions => "ListSessions",
        Command::CreateSession(_) => "CreateSession",
        Command::CloseSession { .. } => "CloseSession",
        Command::StartCapture { .. } => "StartCapture",
        Command::StopCapture { .. } => "StopCapture",
        Command::StartRecording { .. } => "StartRecording",
        Command::StopRecording { .. } => "StopRecording",
        Command::Subscribe { .. } => "Subscribe",
        Command::Unsubscribe { .. } => "Unsubscribe",
        Command::SetStyle { .. } => "SetStyle",
        Command::LoadTake { .. } => "LoadTake",
        Command::Retarget { .. } => "Retarget",
        Command::Bake { .. } => "Bake",
        Command::CancelJob { .. } => "CancelJob",
        Command::Shutdown => "Shutdown",
    }
}

fn all_commands() -> Vec<Command> {
    vec![
        Command::Status,
        Command::ListSessions,
        Command::CreateSession(session_options()),
        Command::CreateSession(SessionOptions {
            mode: Mode::Transfer,
            tier: None,
            source: SourceSpec::Bvh {
                path: "a.bvh".into(),
                realtime: false,
            },
            engine_rate_hz: None,
        }),
        Command::CloseSession { session: 1 },
        Command::StartCapture { session: 1 },
        Command::StopCapture { session: 1 },
        Command::StartRecording {
            session: 1,
            path: "out.take".into(),
        },
        Command::StopRecording { session: 1 },
        Command::Subscribe {
            session: 1,
            streams: vec![
                StreamKind::Frames,
                StreamKind::Poses,
                StreamKind::Engine,
                StreamKind::Governor,
            ],
        },
        Command::Subscribe {
            session: 1,
            streams: vec![],
        },
        Command::Unsubscribe { session: 1 },
        Command::SetStyle {
            session: 1,
            style: style(),
        },
        Command::SetStyle {
            session: 1,
            style: Style::default(),
        },
        Command::LoadTake {
            path: "a.take".into(),
        },
        Command::Retarget {
            take: "a.take".into(),
            output: "a.gltf".into(),
            track_id: Some(3),
        },
        Command::Retarget {
            take: "a.take".into(),
            output: "a.gltf".into(),
            track_id: None,
        },
        Command::Bake {
            take: "a.take".into(),
            start: Some(0),
            end: Some(10),
            step: 2,
        },
        Command::Bake {
            take: "a.take".into(),
            start: None,
            end: None,
            step: 1,
        },
        Command::CancelJob { job: 2 },
        Command::Shutdown,
    ]
}

#[test]
fn every_command_survives_a_cbor_round_trip() {
    check_all(
        all_commands(),
        command_variant,
        &[
            "Status",
            "ListSessions",
            "CreateSession",
            "CloseSession",
            "StartCapture",
            "StopCapture",
            "StartRecording",
            "StopRecording",
            "Subscribe",
            "Unsubscribe",
            "SetStyle",
            "LoadTake",
            "Retarget",
            "Bake",
            "CancelJob",
            "Shutdown",
        ],
    );
}

#[test]
fn every_command_also_survives_the_request_envelope() {
    for (i, command) in all_commands().into_iter().enumerate() {
        round_trip(&ClientMessage::Request {
            id: i as u64,
            command,
        });
    }
}

fn reply_variant(r: &Reply) -> &'static str {
    match r {
        Reply::Ok => "Ok",
        Reply::Status(_) => "Status",
        Reply::Sessions(_) => "Sessions",
        Reply::SessionCreated { .. } => "SessionCreated",
        Reply::Take(_) => "Take",
        Reply::JobStarted { .. } => "JobStarted",
        Reply::Recorded { .. } => "Recorded",
    }
}

#[test]
fn every_reply_survives_a_cbor_round_trip() {
    check_all(
        vec![
            Reply::Ok,
            Reply::Status(daemon_status()),
            Reply::Sessions(vec![session_info()]),
            Reply::Sessions(vec![]),
            Reply::SessionCreated { session: 4 },
            Reply::Take(take_summary()),
            Reply::JobStarted { job: 9 },
            Reply::Recorded {
                path: "out.take".into(),
                frames: 120,
            },
        ],
        reply_variant,
        &[
            "Ok",
            "Status",
            "Sessions",
            "SessionCreated",
            "Take",
            "JobStarted",
            "Recorded",
        ],
    );
}

fn event_variant(e: &Event) -> &'static str {
    match e {
        Event::Frame { .. } => "Frame",
        Event::Pose { .. } => "Pose",
        Event::Engine { .. } => "Engine",
        Event::Governor { .. } => "Governor",
        Event::SessionState { .. } => "SessionState",
        Event::Progress { .. } => "Progress",
        Event::JobFinished { .. } => "JobFinished",
    }
}

#[test]
fn every_event_survives_a_cbor_round_trip() {
    check_all(
        vec![
            Event::Frame {
                session: 1,
                frame: frame(),
            },
            Event::Pose {
                source: 1,
                frame: pose_frame(),
            },
            Event::Engine {
                session: 1,
                frame: pose_frame(),
            },
            Event::Governor {
                session: 1,
                status: governor_status(),
            },
            Event::SessionState {
                session: 1,
                state: SessionState::Finished,
            },
            Event::Progress {
                job: 1,
                done: 0,
                total: 0,
            },
            Event::JobFinished {
                job: 1,
                outcome: JobOutcome::Cancelled,
            },
        ],
        event_variant,
        &[
            "Frame",
            "Pose",
            "Engine",
            "Governor",
            "SessionState",
            "Progress",
            "JobFinished",
        ],
    );
}

#[test]
fn every_event_also_survives_the_server_message_envelope() {
    for e in [
        Event::Frame {
            session: 1,
            frame: frame(),
        },
        Event::Pose {
            source: 2,
            frame: pose_frame(),
        },
    ] {
        round_trip(&ServerMessage::Event(e));
    }
}

fn session_state_variant(s: &SessionState) -> &'static str {
    match s {
        SessionState::Idle => "Idle",
        SessionState::Capturing => "Capturing",
        SessionState::Finished => "Finished",
    }
}

#[test]
fn every_session_state_survives_a_cbor_round_trip() {
    check_all(
        vec![
            SessionState::Idle,
            SessionState::Capturing,
            SessionState::Finished,
        ],
        session_state_variant,
        &["Idle", "Capturing", "Finished"],
    );
}

fn job_outcome_variant(o: &JobOutcome) -> &'static str {
    match o {
        JobOutcome::Completed { .. } => "Completed",
        JobOutcome::Cancelled => "Cancelled",
        JobOutcome::Failed { .. } => "Failed",
    }
}

#[test]
fn every_job_outcome_survives_a_cbor_round_trip() {
    check_all(
        vec![
            JobOutcome::Completed {
                frames: 120,
                output: Some("a.gltf".into()),
            },
            JobOutcome::Completed {
                frames: 0,
                output: None,
            },
            JobOutcome::Cancelled,
            JobOutcome::Failed {
                error: "bad take".into(),
            },
        ],
        job_outcome_variant,
        &["Completed", "Cancelled", "Failed"],
    );
}

#[test]
fn every_protocol_struct_survives_a_cbor_round_trip() {
    round_trip(&session_options());
    round_trip(&style());
    round_trip(&Style::default());
    round_trip(&daemon_status());
    round_trip(&session_info());
    round_trip(&SessionInfo {
        recording: None,
        state: SessionState::Idle,
        ..session_info()
    });
    round_trip(&take_summary());
    round_trip(&governor_status());
    round_trip(&GovernorStatus {
        cpu_util: None,
        gpu_util: None,
        vram_bytes: None,
        over_budget: true,
        ..governor_status()
    });
}

// --------------------------------------------------------------------------------------------
// Documented defaults
// --------------------------------------------------------------------------------------------

#[test]
fn style_defaults_to_physical_realism() {
    let d = Style::default();
    assert_eq!(d.s, 0.0, "s = 0 is physical realism");
    assert_eq!(d.text, None);
    assert_eq!(d.camera, None);
    assert!(!d.squash_stretch);
}

#[test]
fn session_options_without_its_default_tail_fields_decode_to_the_documented_defaults() {
    let o: SessionOptions = serde_json::from_str(r#"{"mode": "live", "source": "Push"}"#).unwrap();
    assert_eq!(o.mode, Mode::Live);
    assert_eq!(o.tier, None, "no tier lets the governor pick");
    assert_eq!(o.engine_rate_hz, None, "no rate means the simulation tick");
    assert_eq!(o.source, SourceSpec::Push);
}

#[test]
fn style_without_its_default_tail_fields_decodes_to_the_documented_defaults() {
    let s: Style = serde_json::from_str(r#"{"s": 0.5}"#).unwrap();
    assert_eq!(
        s,
        Style {
            s: 0.5,
            ..Style::default()
        }
    );
}

#[test]
fn bake_defaults_to_every_frame_of_the_whole_take() {
    let c: Command = serde_json::from_str(r#"{"Bake": {"take": "a.take"}}"#).unwrap();
    assert_eq!(
        c,
        Command::Bake {
            take: "a.take".into(),
            start: None,
            end: None,
            step: 1,
        },
        "an omitted `step` must mean every frame, not zero"
    );
}

#[test]
fn retarget_defaults_to_every_track() {
    let c: Command =
        serde_json::from_str(r#"{"Retarget": {"take": "a.take", "output": "a.gltf"}}"#).unwrap();
    assert_eq!(
        c,
        Command::Retarget {
            take: "a.take".into(),
            output: "a.gltf".into(),
            track_id: None,
        }
    );
}
