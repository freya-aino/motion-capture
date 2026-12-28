//! Direct tests for `src/protocol.rs`, the daemon wire protocol.
//!
//! These live in `tests/` rather than inline (the house convention) on purpose: `src/protocol.rs`
//! is frozen read-only for other workstreams this wave, so its coverage is added from outside.
//!
//! The `*_variant` functions below use exhaustive `match`es with no wildcard arm. Adding a
//! variant to any protocol enum therefore fails to compile until this file is updated and the
//! new variant is given a round-trip sample — that is the point of the file.

use mocap_core::calibration::{Calibration, CameraCalibration, Pinhole};
use mocap_core::clip::{Curve, ReduceOptions};
use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::pose::{Contact, Pose, PoseFrame};
use mocap_core::protocol::{
    ARMATURE_SCHEMA, AlignRequest, AlignSimulator, ArmatureBone, BodyContact, BodyPad, BodyShape,
    CameraView, ClientMessage, Command, DaemonStatus, Event, GovernorStatus, JobOutcome,
    JointGroup, PROTOCOL_VERSION, RefusalKind, Reply, RestBone, RigDescription, RigJoint,
    ServerMessage, SessionId, SessionInfo, SessionOptions, SessionState, SourceSpec, StreamKind,
    Style, TARGET_SCHEMA, TakeSummary, TargetArmature, TargetCharacter, TargetInsert,
    TargetProportions, TargetSpec, TrackAssist, TrackBody, capability,
};
use mocap_core::stream::{Frame, Subject, Transform, compatible};
use mocap_core::wire::{decode, encode};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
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
                    kind: RefusalKind::IncompatibleVersion,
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
        target: Some(target_character().into()),
        align: None,
    }
}

/// A character described the way `CORE-10` means it: a diff against the Canonical Rig that
/// exercises every part of the description — a dropped bone, an inserted one, both proportion
/// forms, a rename and an explicit mapping entry.
fn target_character() -> TargetCharacter {
    TargetCharacter {
        drop: vec!["upper_chest".into()],
        insert: vec![TargetInsert {
            name: "neck_twist".into(),
            above: "head".into(),
        }],
        proportions: TargetProportions {
            scale: 1.05,
            group: [(JointGroup::Arm, 0.85), (JointGroup::Leg, 1.15)]
                .into_iter()
                .collect(),
        },
        names: [("pelvis".to_string(), "Hips".to_string())]
            .into_iter()
            .collect(),
        mapping: [("pelvis".to_string(), "Hips".to_string())]
            .into_iter()
            .collect(),
        ..TargetCharacter::new("foreign")
    }
}

fn camera_view() -> CameraView {
    CameraView {
        position: [0.0, 1.6, 4.0],
        target: [0.0, 1.0, 0.0],
        focal_length_mm: 50.0,
        sensor_width_mm: 36.0,
    }
}

fn style() -> Style {
    Style {
        s: 0.75,
        text: Some("bouncy".into()),
        camera: Some("cam0".into()),
        view: Some(camera_view()),
        squash_stretch: true,
    }
}

fn rig_description() -> RigDescription {
    RigDescription {
        skeleton_id: "canonical55".into(),
        joints: vec![
            RigJoint {
                name: "pelvis".into(),
                group: JointGroup::Torso,
                rest: Some(RestBone {
                    head: [0.0, 1.0, 0.0],
                    tail: [0.0, 1.1, 0.0],
                    parent: None,
                }),
            },
            RigJoint {
                name: "jaw".into(),
                group: JointGroup::Face,
                rest: Some(RestBone {
                    head: [0.0, 1.6, 0.02],
                    tail: [0.0, 1.55, 0.09],
                    parent: Some(0),
                }),
            },
            RigJoint {
                name: "thumb_1_l".into(),
                group: JointGroup::Finger,
                rest: Some(RestBone {
                    head: [0.18, 1.1, 0.03],
                    tail: [0.2, 1.08, 0.05],
                    parent: Some(0),
                }),
            },
        ],
        face_set: Some("arkit52".into()),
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
        target: Some("foreign".into()),
        align: None,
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

fn refusal_kind_variant(k: &RefusalKind) -> &'static str {
    match k {
        RefusalKind::IncompatibleVersion => "IncompatibleVersion",
        RefusalKind::ExpectedHello => "ExpectedHello",
        RefusalKind::Undecodable => "Undecodable",
        RefusalKind::Other => "Other",
    }
}

#[test]
fn every_refusal_kind_survives_a_cbor_round_trip() {
    check_all(
        vec![
            RefusalKind::IncompatibleVersion,
            RefusalKind::ExpectedHello,
            RefusalKind::Undecodable,
            RefusalKind::Other,
        ],
        refusal_kind_variant,
        RefusalKind::NAMES,
    );
}

/// The names a client branches on are part of the protocol, so they are pinned here rather than
/// left to whatever the enum happens to spell. `NAMES` is what a client mirrors (the addon's
/// `protocol.REFUSAL_*`), so it must list every variant and nothing else.
#[test]
fn the_published_refusal_kind_names_are_exactly_the_variants() {
    let named: BTreeSet<&str> = RefusalKind::NAMES.iter().copied().collect();
    let variants: BTreeSet<&str> = [
        RefusalKind::IncompatibleVersion,
        RefusalKind::ExpectedHello,
        RefusalKind::Undecodable,
        RefusalKind::Other,
    ]
    .iter()
    .map(refusal_kind_variant)
    .collect();
    assert_eq!(named, variants);
    assert_eq!(RefusalKind::default(), RefusalKind::Other);
}

/// A later daemon's refusal, as an older client sees it: a cause it has never heard of, and the
/// field missing entirely from a daemon that predates it. Both must read as `Other` with the
/// reason intact, or every added cause would be a breaking change — which the minor-version rule
/// (README.md, "Versioning") says it is not.
#[test]
fn a_refusal_from_a_newer_or_older_daemon_still_decodes() {
    /// Stands in for a cause added after this client was built.
    #[derive(Serialize)]
    enum LaterKind {
        RateLimited,
    }

    #[derive(Serialize)]
    enum LaterServerMessage {
        Refused { kind: LaterKind, reason: String },
    }

    /// Stands in for a daemon that predates the field.
    #[derive(Serialize)]
    enum EarlierServerMessage {
        Refused { reason: String },
    }

    let later = LaterServerMessage::Refused {
        kind: LaterKind::RateLimited,
        reason: "too many connections".into(),
    };
    assert_eq!(
        decode::<ServerMessage>(&encode(&later).unwrap()).unwrap(),
        ServerMessage::Refused {
            kind: RefusalKind::Other,
            reason: "too many connections".into(),
        }
    );

    let earlier = EarlierServerMessage::Refused {
        reason: "no reason given".into(),
    };
    assert_eq!(
        decode::<ServerMessage>(&encode(&earlier).unwrap()).unwrap(),
        ServerMessage::Refused {
            kind: RefusalKind::Other,
            reason: "no reason given".into(),
        }
    );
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
        StreamKind::Assist => "Assist",
        StreamKind::Body => "Body",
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
            StreamKind::Assist,
            StreamKind::Body,
        ],
        stream_kind_variant,
        &["Frames", "Poses", "Engine", "Governor", "Assist", "Body"],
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
        Command::DescribeRig { .. } => "DescribeRig",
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
            target: None,
            align: None,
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
            reduce: None,
        },
        Command::Bake {
            take: "a.take".into(),
            start: None,
            end: None,
            step: 1,
            reduce: Some(ReduceOptions::default()),
        },
        Command::Bake {
            take: "a.take".into(),
            start: None,
            end: None,
            step: 1,
            reduce: Some(ReduceOptions::lossless()),
        },
        Command::DescribeRig {
            skeleton_id: "canonical55".into(),
            session: None,
        },
        Command::DescribeRig {
            skeleton_id: "tall".into(),
            session: Some(7),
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
            "DescribeRig",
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
        Reply::Rig(_) => "Rig",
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
            Reply::Rig(rig_description()),
            Reply::Rig(RigDescription::default()),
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
            "Rig",
        ],
    );
}

/// A key set with one curve of each kind, so the `Curve` enum is covered by the event's own
/// round trip rather than only by its own test.
fn bake_keys() -> Vec<(Curve, Vec<u64>)> {
    vec![
        (Curve::Root, vec![0, 17, 59]),
        (Curve::Bone(3), vec![0, 59]),
        (Curve::Face(11), vec![0, 4, 5, 59]),
        (Curve::Channel("stretch_torso".into()), vec![0, 59]),
    ]
}

fn track_assist() -> TrackAssist {
    TrackAssist {
        track_id: 2,
        frame_index: 41,
        timestamp: 41.0 / 30.0,
        assist_force: 1.0,
        assist_torque: 0.25,
        root_error: 0.062,
        joint_error: 0.088,
        contacts: 0,
        reset: false,
        diverged: false,
    }
}

/// One shape of each kind, a pad and a contact: every field the body stream carries.
fn track_body() -> TrackBody {
    TrackBody {
        track_id: 2,
        frame_index: 41,
        timestamp: 41.0 / 30.0,
        links: vec![
            BodyShape::Box {
                centre: [0.0, 1.05, -0.03],
                rotation: Quat([0.125, 0.0, 0.0, 0.992]),
                half: [0.16, 0.09, 0.11],
            },
            BodyShape::Capsule {
                a: [0.1, 0.98, 0.0],
                b: [0.1, 0.53, 0.02],
                radius: 0.07,
            },
            BodyShape::Sphere {
                centre: [0.0, 1.85, 0.02],
                radius: 0.1,
            },
        ],
        pads: vec![BodyPad {
            link: 1,
            centre: [0.1, 0.03, -0.05],
            radius: 0.03,
        }],
        contacts: vec![BodyContact {
            link: 1,
            position: [0.1, 0.0, -0.05],
            normal: [0.0, 1.0, 0.0],
            force: 412.5,
            depth: 0.002,
        }],
    }
}

fn event_variant(e: &Event) -> &'static str {
    match e {
        Event::Frame { .. } => "Frame",
        Event::Pose { .. } => "Pose",
        Event::Engine { .. } => "Engine",
        Event::Governor { .. } => "Governor",
        Event::SessionState { .. } => "SessionState",
        Event::BakeKeys { .. } => "BakeKeys",
        Event::Progress { .. } => "Progress",
        Event::JobFinished { .. } => "JobFinished",
        Event::Assist { .. } => "Assist",
        Event::Body { .. } => "Body",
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
            Event::BakeKeys {
                job: 7,
                keys: bake_keys(),
            },
            Event::BakeKeys {
                job: 7,
                keys: vec![],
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
            Event::Assist {
                session: 1,
                assist: track_assist(),
            },
            Event::Body {
                session: 1,
                body: track_body(),
            },
        ],
        event_variant,
        &[
            "Frame",
            "Pose",
            "Engine",
            "Governor",
            "SessionState",
            "BakeKeys",
            "Progress",
            "JobFinished",
            "Assist",
            "Body",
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
    round_trip(&camera_view());
    round_trip(&rig_description());
    round_trip(&RigDescription::default());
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
    assert_eq!(
        d.view, None,
        "no camera geometry means no staging, not a default view"
    );
    assert!(!d.squash_stretch);
}

#[test]
fn session_options_without_its_default_tail_fields_decode_to_the_documented_defaults() {
    let o: SessionOptions = serde_json::from_str(r#"{"mode": "live", "source": "Push"}"#).unwrap();
    assert_eq!(o.mode, Mode::Live);
    assert_eq!(o.tier, None, "no tier lets the governor pick");
    assert_eq!(o.engine_rate_hz, None, "no rate means the simulation tick");
    assert_eq!(o.source, SourceSpec::Push);
    assert_eq!(
        o.target, None,
        "no character named means a canonical session"
    );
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
            reduce: None,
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

// --------------------------------------------------------------------------------------------
// `CORE-6`: the camera geometry beside the camera name
// --------------------------------------------------------------------------------------------

/// `Style` as a peer built before the geometry existed sees it: the field is simply not in its
/// struct. A derived `Deserialize` ignores an unknown field, so the message still decodes and
/// everything else in it survives — which is what makes carrying the geometry a *minor* bump
/// (README.md, "Versioning": an additive field must be ignorable).
#[test]
fn a_style_carrying_camera_geometry_is_ignorable_by_a_peer_that_does_not_know_it() {
    #[derive(Debug, PartialEq, Deserialize)]
    struct EarlierStyle {
        s: f32,
        text: Option<String>,
        camera: Option<String>,
        squash_stretch: bool,
    }

    let bytes = encode(&style()).unwrap();
    assert_eq!(
        decode::<EarlierStyle>(&bytes).unwrap(),
        EarlierStyle {
            s: 0.75,
            text: Some("bouncy".into()),
            camera: Some("cam0".into()),
            squash_stretch: true,
        },
        "an older peer skips the geometry and keeps the rest of the style"
    );

    // And inside the command it actually travels in.
    #[derive(Debug, PartialEq, Deserialize)]
    enum EarlierCommand {
        SetStyle { session: u64, style: EarlierStyle },
    }
    let set = Command::SetStyle {
        session: 4,
        style: style(),
    };
    let EarlierCommand::SetStyle { session, style: st } =
        decode::<EarlierCommand>(&encode(&set).unwrap()).unwrap();
    assert_eq!((session, st.camera), (4, Some("cam0".into())));
}

/// The other direction: a client that predates the field sends no `view`, and the daemon reads
/// it as "no geometry" rather than failing or inventing one.
#[test]
fn a_style_from_a_peer_predating_the_camera_geometry_decodes_with_no_view() {
    #[derive(Serialize)]
    struct EarlierStyle {
        s: f32,
        text: Option<String>,
        camera: Option<String>,
        squash_stretch: bool,
    }

    let bytes = encode(&EarlierStyle {
        s: 0.5,
        text: None,
        camera: Some("cam0".into()),
        squash_stretch: false,
    })
    .unwrap();
    assert_eq!(
        decode::<Style>(&bytes).unwrap(),
        Style {
            s: 0.5,
            camera: Some("cam0".into()),
            ..Style::default()
        }
    );
    // A Blender scene camera, which is the case `CORE-6` exists for: a name no calibration
    // holds, now with the geometry beside it.
    let scene = Style {
        camera: Some("Camera".into()),
        view: Some(camera_view()),
        ..Style::default()
    };
    round_trip(&scene);
    assert_eq!(scene.view.unwrap().position, [0.0, 1.6, 4.0]);
}

/// The lens is sent as a focal length and a sensor width because that is what a client reads off
/// its own camera; the angle every consumer actually wants is derived once, here.
#[test]
fn the_camera_views_horizontal_field_of_view_is_derived_from_the_lens() {
    let v = camera_view();
    let fov = v.horizontal_fov().expect("a 50 mm lens on 36 mm has a fov");
    // 2 * atan(36 / 100) = 0.69107 rad = 39.6 degrees, the standard figure for a 50 mm lens.
    assert!((fov - 0.691_07).abs() < 1e-4, "{fov} rad");
    // A degenerate lens is not a field of view, and abstains rather than defaulting.
    for bad in [
        CameraView {
            focal_length_mm: 0.0,
            ..v
        },
        CameraView {
            focal_length_mm: -50.0,
            ..v
        },
        CameraView {
            sensor_width_mm: 0.0,
            ..v
        },
    ] {
        assert_eq!(bad.horizontal_fov(), None);
    }
}

// --------------------------------------------------------------------------------------------
// `CORE-7`: a bake can ask for reduced keys
// --------------------------------------------------------------------------------------------

/// A bake from a client that predates `reduce` asks for the dense stream, and a bake *with* a
/// reduction is readable by a daemon that predates it — as the dense bake it would have been.
#[test]
fn the_bake_reduction_is_ignorable_in_both_directions() {
    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    enum EarlierCommand {
        Bake {
            take: String,
            start: Option<u64>,
            end: Option<u64>,
            step: u64,
        },
    }

    let earlier = EarlierCommand::Bake {
        take: "a.take".into(),
        start: Some(2),
        end: None,
        step: 1,
    };
    assert_eq!(
        decode::<Command>(&encode(&earlier).unwrap()).unwrap(),
        Command::Bake {
            take: "a.take".into(),
            start: Some(2),
            end: None,
            step: 1,
            reduce: None,
        },
        "no reduction asked for is the dense stream, not a tolerance of zero"
    );

    let reduced = Command::Bake {
        take: "a.take".into(),
        start: Some(2),
        end: None,
        step: 1,
        reduce: Some(ReduceOptions::default()),
    };
    assert_eq!(
        decode::<EarlierCommand>(&encode(&reduced).unwrap()).unwrap(),
        earlier,
        "an older daemon reads it as the dense bake it knows how to run"
    );
}

/// `Event::BakeKeys` is an added *variant*, which is the case a `#[serde(default)]` field does
/// not cover: an older peer's `Event` has no arm for it and the decode fails. What makes the
/// addition minor is that the failure is **confined to that one message** — the socket is
/// length-prefixed (`wire`), so an unknown message is skipped by its length and the stream stays
/// in sync — and that the event is only ever sent in answer to a `Bake` carrying `reduce`, which
/// an older client cannot send. A client that wants it looks for
/// [`capability::BAKE_REDUCE`] in the handshake first.
#[test]
fn an_unknown_event_is_skipped_without_desyncing_an_older_clients_stream() {
    #[derive(Deserialize, Debug, PartialEq)]
    enum EarlierEvent {
        Pose { source: u64, frame: PoseFrame },
        Progress { job: u64, done: u64, total: u64 },
    }
    #[derive(Deserialize, Debug, PartialEq)]
    enum EarlierServerMessage {
        Event(EarlierEvent),
    }

    let stream = [
        ServerMessage::Event(Event::BakeKeys {
            job: 7,
            keys: bake_keys(),
        }),
        ServerMessage::Event(Event::Pose {
            source: 7,
            frame: pose_frame(),
        }),
        ServerMessage::Event(Event::Progress {
            job: 7,
            done: 1,
            total: 2,
        }),
    ];
    let mut buf: Vec<u8> = Vec::new();
    for m in &stream {
        mocap_core::wire::write_message(&mut buf, m).unwrap();
    }

    let mut r = std::io::Cursor::new(buf);
    let mut skipped = 0;
    let mut read = Vec::new();
    while let Some(body) = mocap_core::wire::read_raw(&mut r).unwrap() {
        match decode::<EarlierServerMessage>(&body) {
            Ok(m) => read.push(m),
            Err(_) => skipped += 1,
        }
    }
    assert_eq!(skipped, 1, "exactly the one message it does not know");
    assert_eq!(read.len(), 2, "and the rest of the stream still decodes");
    assert_eq!(
        read[1],
        EarlierServerMessage::Event(EarlierEvent::Progress {
            job: 7,
            done: 1,
            total: 2,
        }),
        "the message after the unknown one is not misread"
    );
    // The gate that means an older client never gets here at all.
    assert!(capability::ADDITIVE.contains(&capability::BAKE_REDUCE));
}

/// The key set is keyed by curve and carries frame indices, with no total and no per-curve count
/// a client could disagree with.
#[test]
fn the_bake_key_set_names_a_curve_of_every_kind() {
    let e = Event::BakeKeys {
        job: 7,
        keys: bake_keys(),
    };
    round_trip(&e);
    round_trip(&ServerMessage::Event(e));
    let kinds: Vec<Curve> = bake_keys().into_iter().map(|(c, _)| c).collect();
    assert_eq!(
        kinds,
        vec![
            Curve::Root,
            Curve::Bone(3),
            Curve::Face(11),
            Curve::Channel("stretch_torso".into()),
        ]
    );
}

// --------------------------------------------------------------------------------------------
// `CORE-8`: the session's rig, described
// --------------------------------------------------------------------------------------------

/// A rig description is as long as the rig is. `RIG-5`'s toe-less profile drops two bones, so
/// the Canonical Rig describes as 55 joints or 53, and nothing in the type says which.
#[test]
fn a_rig_description_does_not_assume_a_bone_count() {
    let full: Vec<RigJoint> = (0usize..55)
        .map(|i| RigJoint {
            name: format!("bone_{i}"),
            group: JointGroup::Torso,
            // `CORE-12`: the geometry is as long as the rig is too, and a parent index is an
            // index into *this* list — which is why dropping two bones is not a truncation a
            // client can patch up afterwards.
            rest: Some(RestBone {
                head: [0.0, 0.1 * i as f32, 0.0],
                tail: [0.0, 0.1 * i as f32 + 0.08, 0.0],
                parent: i.checked_sub(1),
            }),
        })
        .collect();
    let toeless: Vec<RigJoint> = full[..53].to_vec();
    for joints in [full, toeless] {
        let n = joints.len();
        let d = RigDescription {
            skeleton_id: "canonical55".into(),
            joints,
            face_set: Some("arkit52".into()),
        };
        round_trip(&Reply::Rig(d.clone()));
        assert_eq!(d.joints.len(), n);
        assert!(d.has_rest_geometry());
        for (i, j) in d.joints.iter().enumerate() {
            let rest = j.rest.expect("geometry per joint");
            assert_eq!(rest.parent, i.checked_sub(1));
            assert!(
                rest.parent.is_none_or(|p| p < i),
                "a parent index is inside the described list and precedes its child"
            );
        }
    }
    // A rig with no face at all is a description too, not an error.
    let faceless = RigDescription {
        skeleton_id: "toy".into(),
        joints: vec![RigJoint {
            name: "root".into(),
            group: JointGroup::Torso,
            rest: None,
        }],
        face_set: None,
    };
    round_trip(&Reply::Rig(faceless));
}

// --------------------------------------------------------------------------------------------
// `CORE-12`: the described rig's rest geometry
// --------------------------------------------------------------------------------------------

/// What a proportion fit actually needs, and the derivation it must not have to write itself.
///
/// A fit compares the character's measured bones against the described rig's: a length per bone
/// and a span between two heads. So `head`/`tail` are carried and the length is *derived here*,
/// once — a client that recomputed it from neighbouring heads would be wrong wherever the chain
/// has a gap, which this test pins with a detached child whose head is not its parent's tail.
#[test]
fn a_rest_bone_derives_its_length_and_a_gap_in_the_chain_is_not_a_length() {
    let pelvis = RestBone {
        head: [0.0, 1.0, 0.0],
        tail: [0.0, 1.1, 0.0],
        parent: None,
    };
    let thigh = RestBone {
        head: [0.09, 0.98, 0.0],
        tail: [0.09, 0.53, 0.0],
        parent: Some(0),
    };
    assert!((pelvis.length() - 0.1).abs() < 1e-6, "{}", pelvis.length());
    assert!((thigh.length() - 0.45).abs() < 1e-6, "{}", thigh.length());
    // The thigh's head is 12 cm from the pelvis's tail: the gap is real, so a length read off
    // the two heads (0.1204 m) is neither bone's length.
    let between = mocap_core::math::length(mocap_core::math::sub(thigh.head, pelvis.head));
    assert!(
        (between - thigh.length()).abs() > 0.3,
        "a span between heads is not a bone length ({between})"
    );
    assert_eq!(pelvis.parent, None, "the root names no parent");

    // And the question a client asks before fitting at all.
    let d = rig_description();
    assert!(d.has_rest_geometry());
    assert!(
        !RigDescription::default().has_rest_geometry(),
        "an empty description has no geometry to fit to"
    );
    let partial = RigDescription {
        joints: vec![
            d.joints[0].clone(),
            RigJoint {
                rest: None,
                ..d.joints[1].clone()
            },
        ],
        ..d
    };
    assert!(
        !partial.has_rest_geometry(),
        "all or nothing: one joint without geometry is a description no fit can use"
    );
}

/// The additive half of the rule: a client that predates the geometry skips it and still reads
/// every joint's name and group, so `CORE-12` is a **minor** bump and not a break.
#[test]
fn rest_geometry_is_ignorable_by_a_peer_that_does_not_know_it() {
    #[derive(Debug, PartialEq, Deserialize)]
    struct EarlierJoint {
        name: String,
        group: JointGroup,
    }
    #[derive(Debug, PartialEq, Deserialize)]
    struct EarlierRig {
        skeleton_id: String,
        joints: Vec<EarlierJoint>,
        face_set: Option<String>,
    }

    let bytes = encode(&rig_description()).unwrap();
    assert_eq!(
        decode::<EarlierRig>(&bytes).unwrap(),
        EarlierRig {
            skeleton_id: "canonical55".into(),
            joints: vec![
                EarlierJoint {
                    name: "pelvis".into(),
                    group: JointGroup::Torso,
                },
                EarlierJoint {
                    name: "jaw".into(),
                    group: JointGroup::Face,
                },
                EarlierJoint {
                    name: "thumb_1_l".into(),
                    group: JointGroup::Finger,
                },
            ],
            face_set: Some("arkit52".into()),
        },
        "an older client skips the geometry and keeps the joint list it came for"
    );

    // And inside the reply it actually travels in.
    #[derive(Debug, PartialEq, Deserialize)]
    enum EarlierReply {
        Rig(EarlierRig),
    }
    let EarlierReply::Rig(rig) =
        decode::<EarlierReply>(&encode(&Reply::Rig(rig_description())).unwrap()).unwrap();
    assert_eq!(rig.joints.len(), 3);
    assert_eq!(rig.joints[2].name, "thumb_1_l");
}

/// The other direction: an older daemon's answer carries no `rest`, and that decodes as "no
/// geometry" rather than failing the description or fabricating a rig at the origin.
#[test]
fn a_rig_description_from_a_peer_predating_the_rest_geometry_decodes_with_none() {
    #[derive(Serialize)]
    struct EarlierJoint {
        name: &'static str,
        group: &'static str,
    }
    #[derive(Serialize)]
    struct EarlierRig {
        skeleton_id: &'static str,
        joints: Vec<EarlierJoint>,
        face_set: Option<String>,
    }

    let bytes = encode(&EarlierRig {
        skeleton_id: "canonical55",
        joints: vec![
            EarlierJoint {
                name: "pelvis",
                group: "torso",
            },
            EarlierJoint {
                name: "jaw",
                group: "face",
            },
        ],
        face_set: Some("arkit52".into()),
    })
    .unwrap();
    let got: RigDescription = decode(&bytes).unwrap();
    assert_eq!(got.joints.len(), 2);
    assert_eq!(got.joints[0].name, "pelvis");
    assert_eq!(got.joints[0].group, JointGroup::Torso);
    assert!(
        got.joints.iter().all(|j| j.rest.is_none()),
        "no geometry, not geometry at the origin"
    );
    assert!(
        !got.has_rest_geometry(),
        "a client asks this and declines to fit, rather than fitting to zeros"
    );
}

fn joint_group_variant(g: &JointGroup) -> &'static str {
    match g {
        JointGroup::Torso => "torso",
        JointGroup::Head => "head",
        JointGroup::Face => "face",
        JointGroup::Arm => "arm",
        JointGroup::Hand => "hand",
        JointGroup::Finger => "finger",
        JointGroup::Leg => "leg",
        JointGroup::Foot => "foot",
        JointGroup::Other => "other",
    }
}

#[test]
fn every_joint_group_survives_a_cbor_round_trip_and_is_published() {
    let all = vec![
        JointGroup::Torso,
        JointGroup::Head,
        JointGroup::Face,
        JointGroup::Arm,
        JointGroup::Hand,
        JointGroup::Finger,
        JointGroup::Leg,
        JointGroup::Foot,
        JointGroup::Other,
    ];
    check_all(all.clone(), joint_group_variant, JointGroup::NAMES);
    let named: BTreeSet<&str> = JointGroup::NAMES.iter().copied().collect();
    let variants: BTreeSet<&str> = all.iter().map(joint_group_variant).collect();
    assert_eq!(
        named, variants,
        "NAMES is the wire spelling of the variants"
    );
    assert_eq!(JointGroup::default(), JointGroup::Other);
}

/// A group a client has never heard of reads as `Other` rather than failing the whole
/// description — the same rule [`RefusalKind`] follows, and the reason a group added to the rig
/// later is a minor bump.
#[test]
fn a_joint_group_from_a_newer_daemon_reads_as_other() {
    #[derive(Serialize)]
    struct LaterJoint {
        name: String,
        group: &'static str,
    }
    #[derive(Serialize)]
    struct LaterRig {
        skeleton_id: String,
        joints: Vec<LaterJoint>,
        face_set: Option<String>,
    }

    let later = LaterRig {
        skeleton_id: "canonical57".into(),
        joints: vec![
            LaterJoint {
                name: "pelvis".into(),
                group: "torso",
            },
            LaterJoint {
                name: "tail_1".into(),
                group: "tail",
            },
        ],
        face_set: None,
    };
    let got: RigDescription = decode(&encode(&later).unwrap()).unwrap();
    assert_eq!(got.joints[0].group, JointGroup::Torso);
    assert_eq!(
        got.joints[1].group,
        JointGroup::Other,
        "an unknown group must not fail the description"
    );
    assert_eq!(got.joints[1].name, "tail_1", "and the joint is still named");
}

/// `Command::DescribeRig` is an added variant on the *client's* side of the socket, and an older
/// daemon cannot decode it. That is why it is gated on a handshake capability rather than simply
/// sent: the daemon advertises [`capability::DESCRIBE_RIG`] and a client that does not see it
/// keeps doing whatever it did before.
#[test]
fn describe_rig_is_gated_on_a_capability_because_an_older_daemon_cannot_read_it() {
    #[derive(Deserialize, Debug, PartialEq)]
    enum EarlierCommand {
        Status,
        Shutdown,
    }

    let bytes = encode(&Command::DescribeRig {
        skeleton_id: "canonical55".into(),
        session: None,
    })
    .unwrap();
    assert!(
        decode::<EarlierCommand>(&bytes).is_err(),
        "an older daemon has no arm for it, which is what the capability is for"
    );
    // The names both sides spell, published here so neither invents one.
    assert_eq!(capability::BAKE_REDUCE, "bake_reduce");
    assert_eq!(capability::DESCRIBE_RIG, "describe_rig");
    assert_eq!(capability::SESSION_ARMATURE, "session_armature");
    assert_eq!(capability::SESSION_ALIGN, "session_align");
    assert_eq!(capability::ALIGN_RAPIER, "align_rapier");
    assert_eq!(capability::BODY_STREAM, "body_stream");
    assert_eq!(
        capability::ADDITIVE,
        [
            "bake_reduce",
            "describe_rig",
            "session_armature",
            "session_align",
            "align_rapier",
            "body_stream"
        ],
        "every capability this crate names"
    );
    // And the reply is only ever sent in answer to it, so an older client never sees it either.
    round_trip(&Reply::Rig(rig_description()));
}

// --------------------------------------------------------------------------------------------
// `CORE-10`: a session names its own output character
// --------------------------------------------------------------------------------------------

/// The field is additive and `#[serde(default)]`, so a daemon that predates it skips the whole
/// description and keeps every other option — which is what makes carrying a character a
/// *minor* bump (README.md, "Versioning").
///
/// The price is stated rather than hidden: such a daemon creates the session **without** the
/// character, so a client that cares reads `SessionInfo::target` back instead of assuming.
#[test]
fn a_session_carrying_a_target_character_is_ignorable_by_a_peer_that_does_not_know_it() {
    #[derive(Debug, PartialEq, Deserialize)]
    struct EarlierOptions {
        mode: Mode,
        tier: Option<String>,
        source: SourceSpec,
        engine_rate_hz: Option<f32>,
    }

    let bytes = encode(&session_options()).unwrap();
    assert_eq!(
        decode::<EarlierOptions>(&bytes).unwrap(),
        EarlierOptions {
            mode: Mode::Live,
            tier: Some("small".into()),
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
        },
        "an older daemon skips the character and keeps the rest of the options"
    );

    // And inside the command it actually travels in.
    #[derive(Debug, PartialEq, Deserialize)]
    enum EarlierCommand {
        CreateSession(EarlierOptions),
    }
    let create = Command::CreateSession(session_options());
    let EarlierCommand::CreateSession(opts) =
        decode::<EarlierCommand>(&encode(&create).unwrap()).unwrap();
    assert_eq!(opts.mode, Mode::Live);
}

/// The other direction: a client that predates the field sends no `target`, and the daemon reads
/// it as "no character" rather than fabricating one.
#[test]
fn session_options_from_a_peer_predating_the_target_decode_with_none() {
    #[derive(Serialize)]
    struct EarlierOptions {
        mode: Mode,
        tier: Option<String>,
        source: SourceSpec,
        engine_rate_hz: Option<f32>,
    }

    let bytes = encode(&EarlierOptions {
        mode: Mode::Transfer,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: None,
    })
    .unwrap();
    assert_eq!(
        decode::<SessionOptions>(&bytes).unwrap(),
        SessionOptions {
            mode: Mode::Transfer,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
            align: None,
        },
        "no character asked for is a canonical session, not a default character"
    );

    // `SessionInfo` is additive in both directions for the same reason, and this is the field a
    // client reads to find out whether the character it sent was understood at all.
    #[derive(Serialize)]
    struct EarlierInfo {
        session: SessionId,
        mode: Mode,
        tier: String,
        state: SessionState,
        frames_in: u64,
        frames_out: u64,
        dropped: u64,
        recording: Option<String>,
    }
    let bytes = encode(&EarlierInfo {
        session: 3,
        mode: Mode::Live,
        tier: "canonical".into(),
        state: SessionState::Idle,
        frames_in: 0,
        frames_out: 0,
        dropped: 0,
        recording: None,
    })
    .unwrap();
    assert_eq!(
        decode::<SessionInfo>(&bytes).unwrap().target,
        None,
        "a daemon predating the field reports no character"
    );

    #[derive(Deserialize, Debug, PartialEq)]
    struct EarlierInfoIn {
        session: SessionId,
        tier: String,
        recording: Option<String>,
    }
    assert_eq!(
        decode::<EarlierInfoIn>(&encode(&session_info()).unwrap())
            .unwrap()
            .tier,
        "large",
        "and an older client skips the character and reads the rest"
    );
}

/// The description is a **diff against the Canonical Rig**, and every part of it round-trips:
/// the dropped bones, the inserted ones, both proportion forms, the renames and the mapping.
#[test]
fn a_target_character_round_trips_every_part_of_the_diff() {
    let c = target_character();
    round_trip(&c);
    round_trip(&SessionOptions {
        target: Some(c.clone().into()),
        ..session_options()
    });
    let back: TargetCharacter = decode(&encode(&c).unwrap()).unwrap();
    assert_eq!(back.schema, TARGET_SCHEMA);
    assert_eq!(back.drop, vec!["upper_chest".to_string()]);
    assert_eq!(back.insert[0].above, "head");
    assert_eq!(back.proportions.group[&JointGroup::Arm], 0.85);
    assert_eq!(back.names["pelvis"], "Hips");
    assert_eq!(back.mapping["pelvis"], "Hips");

    // A character with no differences at all is the Canonical Rig under another name, which is
    // a description rather than an error. The builder decides whether it conforms.
    round_trip(&TargetCharacter::new("plain"));
    assert_eq!(TargetCharacter::new("plain").proportions.scale, 1.0);
    assert!(TargetCharacter::new("plain").proportions.group.is_empty());
}

/// The proportion groups are keyed by [`JointGroup`] — the vocabulary this crate already
/// publishes for a rig description — so the group names on the wire are the snake-case ones the
/// rig description files use, and a client reads one spelling for both messages.
///
/// A group this build does not know decodes as [`JointGroup::Other`], which is not a proportion
/// group; the builder refuses it rather than silently scaling nothing (`mocap-retarget`).
#[test]
fn the_proportion_groups_are_the_published_joint_group_names() {
    let json = serde_json::to_value(&TargetProportions {
        scale: 1.0,
        group: [(JointGroup::Arm, 0.85), (JointGroup::Finger, 1.2)]
            .into_iter()
            .collect(),
    })
    .unwrap();
    let keys: Vec<&String> = json["group"].as_object().expect("a map").keys().collect();
    assert_eq!(keys, vec!["arm", "finger"], "the published spellings");
    assert!((json["group"]["arm"].as_f64().expect("a ratio") - 0.85).abs() < 1e-6);

    #[derive(Serialize)]
    struct LaterProportions {
        scale: f32,
        group: std::collections::BTreeMap<&'static str, f32>,
    }
    let later: TargetProportions = decode(
        &encode(&LaterProportions {
            scale: 1.0,
            group: [("tail", 0.5)].into_iter().collect(),
        })
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        later.group.keys().copied().collect::<Vec<_>>(),
        vec![JointGroup::Other],
        "an unknown group reads as Other, which is not a proportion group"
    );
}

/// The description's field set is pinned by its own `schema`, not by the protocol's minor rule:
/// an unknown key is a mistake rather than something to skip, and a schema this build does not
/// read is refused whole by the builder rather than half-applied.
#[test]
fn a_target_description_is_versioned_by_its_schema_and_refuses_unknown_keys() {
    assert_eq!(TARGET_SCHEMA, 1, "the schema this build reads");
    assert!(
        serde_json::from_str::<TargetCharacter>(r#"{"schema":1,"name":"x","wibble":3}"#).is_err(),
        "an unknown key is a mistake, not something to ignore"
    );
    assert!(
        serde_json::from_str::<TargetCharacter>(r#"{"schema":1,"name":"x"}"#).is_ok(),
        "everything but the schema and the name is optional"
    );
    // A future schema still *decodes* — the refusal is the builder's, so the number reaches it.
    let future: TargetCharacter =
        serde_json::from_str(r#"{"schema":2,"name":"x"}"#).expect("decodes");
    assert_eq!(future.schema, 2);
}

// --------------------------------------------------------------------------------------------
// `CORE-11`: `DescribeRig` names a session, not only a skeleton
// --------------------------------------------------------------------------------------------

/// The session is an additive *field* on a command that already exists, so it is ignorable: a
/// daemon that predates it skips the field and answers from its own rig, which is exactly what
/// it did before. That is what makes naming a session a *minor* bump (README.md, "Versioning")
/// and why it needs no capability of its own — `describe_rig` already gates the command.
///
/// Ignored is not the same as answered, and the test asserts the part that saves a client from
/// a wrong answer: `skeleton_id` still travels and the reply still echoes it, so a client asking
/// an older daemon about its session's character names a skeleton that daemon does not hold and
/// is refused rather than handed the canonical rig under its character's name.
#[test]
fn a_describe_rig_naming_a_session_is_ignorable_by_a_peer_that_does_not_know_it() {
    #[derive(Debug, PartialEq, Deserialize)]
    enum EarlierCommand {
        DescribeRig { skeleton_id: String },
    }

    let bytes = encode(&Command::DescribeRig {
        skeleton_id: "tall".into(),
        session: Some(7),
    })
    .unwrap();
    assert_eq!(
        decode::<EarlierCommand>(&bytes).unwrap(),
        EarlierCommand::DescribeRig {
            skeleton_id: "tall".into()
        },
        "an older daemon skips the session and still reads the skeleton it was asked about"
    );
    // Which is a question it cannot answer, and the id it echoes is how a client tells: the
    // reply names the skeleton that was asked for, so "tall" back means "tall" described.
    assert_eq!(
        decode::<Command>(&bytes).unwrap(),
        Command::DescribeRig {
            skeleton_id: "tall".into(),
            session: Some(7),
        }
    );
}

/// The other direction: a client that predates the field sends no session, and the daemon reads
/// it as "the daemon's own rig" rather than guessing at a session.
#[test]
fn describe_rig_from_a_peer_predating_the_session_decodes_with_none() {
    #[derive(Serialize)]
    enum EarlierCommand {
        DescribeRig { skeleton_id: String },
    }

    let bytes = encode(&EarlierCommand::DescribeRig {
        skeleton_id: "canonical55".into(),
    })
    .unwrap();
    assert_eq!(
        decode::<Command>(&bytes).unwrap(),
        Command::DescribeRig {
            skeleton_id: "canonical55".into(),
            session: None,
        },
        "no session named is the daemon's rig, not session zero"
    );
    // The same default from the other encoding a client may use.
    assert_eq!(
        serde_json::from_str::<Command>(r#"{"DescribeRig":{"skeleton_id":"canonical55"}}"#)
            .unwrap(),
        Command::DescribeRig {
            skeleton_id: "canonical55".into(),
            session: None,
        }
    );
}

// --------------------------------------------------------------------------------------------
// `CORE-13`: a session can be handed a whole armature, inline
// --------------------------------------------------------------------------------------------

/// A small armature with everything the type can say: a root with no parent and no `like`, a
/// templated child, and a helper bone that names no canonical bone at all.
fn target_armature() -> TargetArmature {
    TargetArmature {
        bones: vec![
            ArmatureBone {
                name: "mixamorig:Hips".into(),
                parent: None,
                rest_head: [0.0, 0.95, 0.0],
                rest_rotation: Quat::IDENTITY,
                length: 0.1,
                like: Some("pelvis".into()),
            },
            ArmatureBone {
                name: "mixamorig:Spine".into(),
                parent: Some(0),
                rest_head: [0.0, 1.05, 0.0],
                rest_rotation: Quat::IDENTITY,
                length: 0.12,
                like: Some("spine".into()),
            },
            ArmatureBone {
                name: "vendor_twist".into(),
                parent: Some(1),
                rest_head: [0.0, 1.17, 0.0],
                rest_rotation: Quat::from_axis_angle([0.0, 1.0, 0.0], 0.25),
                length: 0.05,
                like: None,
            },
        ],
        ..TargetArmature::new("imported", "foreign_rig.bvh")
    }
}

/// The armature round-trips whole: the hierarchy, the rest frames and the two fields that are
/// allowed to be absent.
///
/// `parent: None` is the root and `like: None` is a bone no canonical bone was named for, and
/// both are `#[serde(default)]`, so a sender that omits the keys and one that sends explicit
/// nulls mean the same thing — which is the property the Blender client's "every optional field
/// is an explicit null" convention relies on everywhere else in this module.
#[test]
fn an_armature_round_trips_its_hierarchy_and_its_rest_frames() {
    let a = target_armature();
    round_trip(&a);
    let back: TargetArmature = decode(&encode(&a).unwrap()).unwrap();
    assert_eq!(back.schema, ARMATURE_SCHEMA);
    assert_eq!(back.source, "foreign_rig.bvh");
    assert_eq!(back.bones[0].parent, None, "the root names no parent");
    assert_eq!(back.bones[1].parent, Some(0));
    assert_eq!(back.bones[2].like, None, "a helper names no canonical bone");
    assert_eq!(back.bones[1].rest_head, [0.0, 1.05, 0.0]);
    assert_eq!(back.bones[2].length, 0.05);

    // The two absent-by-default keys, omitted rather than nulled.
    #[derive(Serialize)]
    struct Terse {
        name: String,
        rest_head: [f32; 3],
        rest_rotation: Quat,
        length: f32,
    }
    let terse: ArmatureBone = decode(
        &encode(&Terse {
            name: "root".into(),
            rest_head: [0.0; 3],
            rest_rotation: Quat::IDENTITY,
            length: 0.3,
        })
        .unwrap(),
    )
    .unwrap();
    assert_eq!((terse.parent, terse.like), (None, None));

    // An armature carries a schema for the same reason a description does, and a future one
    // decodes as itself rather than as this build's: the receiver refuses what it cannot read.
    let future: TargetArmature = decode(
        &encode(&TargetArmature {
            schema: 2,
            ..target_armature()
        })
        .unwrap(),
    )
    .unwrap();
    assert_eq!(future.schema, 2);
}

/// The two forms of `SessionOptions::target` are told apart by their keys, and **the described
/// form's bytes do not move**: a `TargetSpec::Character` encodes exactly as a bare
/// `TargetCharacter` always did, which is what keeps the Blender addon's proportion fit
/// (`ADD-2`) working byte for byte across this change.
///
/// The discrimination is asserted in both directions rather than assumed, because untagged
/// serde picks the first variant that decodes: an armature must not be read as a description
/// with odd keys, and a description must not be read as an armature with no bones.
#[test]
fn a_described_character_and_an_inline_armature_are_one_field_and_do_not_overlap() {
    let c = target_character();
    let a = target_armature();

    assert_eq!(
        encode(&TargetSpec::Character(c.clone())).unwrap(),
        encode(&c).unwrap(),
        "the described form must encode as it always did"
    );
    assert_eq!(
        encode(&TargetSpec::Armature(a.clone())).unwrap(),
        encode(&a).unwrap(),
        "and the armature form as the armature alone"
    );

    assert_eq!(
        decode::<TargetSpec>(&encode(&c).unwrap()).unwrap(),
        TargetSpec::Character(c.clone())
    );
    assert_eq!(
        decode::<TargetSpec>(&encode(&a).unwrap()).unwrap(),
        TargetSpec::Armature(a.clone())
    );
    // Neither form decodes as the other, which is what `deny_unknown_fields` on both buys.
    assert!(decode::<TargetCharacter>(&encode(&a).unwrap()).is_err());
    assert!(decode::<TargetArmature>(&encode(&c).unwrap()).is_err());

    // The key sets must stay **disjoint**, because that is what makes the hand-written
    // `Deserialize` a dispatch rather than a guess: `bones` and `source` choose the armature,
    // and a description that ever gained either key would be read as one. Asserted off the
    // serialized shapes so growing either type fails here rather than being discovered by a
    // client whose character decoded as the wrong form.
    let keys = |v: serde_json::Value| -> BTreeSet<String> {
        v.as_object()
            .expect("both forms are maps")
            .keys()
            .cloned()
            .collect()
    };
    let described = keys(serde_json::to_value(&c).unwrap());
    let imported = keys(serde_json::to_value(&a).unwrap());
    assert_eq!(
        described
            .intersection(&imported)
            .cloned()
            .collect::<Vec<_>>(),
        ["name".to_string(), "schema".to_string()],
        "only the two keys the discriminators are not may be shared"
    );
    for discriminator in ["bones", "source"] {
        assert!(imported.contains(discriminator), "{discriminator}");
        assert!(
            !described.contains(discriminator),
            "a description carrying {discriminator} would decode as an armature"
        );
    }

    // One name for the session listing, whichever form it arrived in.
    assert_eq!(TargetSpec::Character(c).name(), "foreign");
    assert_eq!(TargetSpec::Armature(a).name(), "imported");

    round_trip(&SessionOptions {
        target: Some(target_armature().into()),
        ..session_options()
    });
    round_trip(&Command::CreateSession(SessionOptions {
        target: Some(target_armature().into()),
        ..session_options()
    }));
}

/// An inline armature is **not** ignorable, and that is why it is gated.
///
/// An older daemon's `target` is an `Option<TargetCharacter>` with `deny_unknown_fields`, so an
/// armature's `source` and `bones` keys do not decode at all and the whole `CreateSession` is
/// refused as `RefusalKind::Undecodable` (`DMN-16`) rather than quietly creating a canonical
/// session. So the armature form carries the same obligation an added *command* does
/// (`CORE-8`): a client looks for `capability::SESSION_ARMATURE` in the handshake before
/// sending one. The described form stays ignorable exactly as `CORE-10` left it.
#[test]
fn an_inline_armature_is_gated_on_a_capability_because_an_older_daemon_cannot_read_it() {
    #[derive(Debug, PartialEq, Deserialize)]
    struct EarlierOptions {
        mode: Mode,
        tier: Option<String>,
        source: SourceSpec,
        engine_rate_hz: Option<f32>,
        #[serde(default)]
        target: Option<TargetCharacter>,
    }

    let described = encode(&SessionOptions {
        target: Some(target_character().into()),
        ..session_options()
    })
    .unwrap();
    assert_eq!(
        decode::<EarlierOptions>(&described).unwrap().target,
        Some(target_character()),
        "a daemon that knows only the described form still reads one"
    );

    let armature = encode(&SessionOptions {
        target: Some(target_armature().into()),
        ..session_options()
    })
    .unwrap();
    assert!(
        decode::<EarlierOptions>(&armature).is_err(),
        "an armature is refused outright by such a daemon, not driven canonically"
    );
    // Inside the command it actually travels in, which is the message that is refused.
    assert!(
        decode::<EarlierOptions>(&armature).is_err() && decode::<SessionOptions>(&armature).is_ok(),
        "and this build reads what that one cannot"
    );

    assert!(capability::ADDITIVE.contains(&capability::SESSION_ARMATURE));
    assert_eq!(capability::SESSION_ARMATURE, "session_armature");
}

/// The field set is the answer to "what does building a rig need", and the one difference from
/// `RestBone` (`CORE-12`) is deliberate: an armature carries the bone's **frame**, not its tail.
///
/// A fit reads lengths and spans, so head and tail are enough for the outbound description. A
/// rig needs the roll about the bone, which `tail - head` cannot express — the test rotates a
/// bone about its own Y and asserts the head, the tail *and* the length are all unchanged, so a
/// receiver handed head and tail would have had to invent the frame that differs.
#[test]
fn an_armature_bone_carries_a_frame_a_tail_cannot_express() {
    let along = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.9);
    let upright = ArmatureBone {
        name: "forearm".into(),
        parent: None,
        rest_head: [0.1, 1.3, 0.0],
        rest_rotation: Quat::IDENTITY,
        length: 0.26,
        like: Some("forearm_l".into()),
    };
    let rolled = ArmatureBone {
        rest_rotation: along,
        ..upright.clone()
    };
    let tail = |b: &ArmatureBone| {
        let d = b.rest_rotation.rotate([0.0, b.length, 0.0]);
        [
            b.rest_head[0] + d[0],
            b.rest_head[1] + d[1],
            b.rest_head[2] + d[2],
        ]
    };
    for (a, b) in tail(&upright).iter().zip(tail(&rolled).iter()) {
        assert!((a - b).abs() < 1e-6, "a roll moves no tail: {a} {b}");
    }
    assert_eq!(upright.rest_head, rolled.rest_head);
    assert_eq!(upright.length, rolled.length);
    assert_ne!(upright, rolled, "and yet they are different bones");
    round_trip(&rolled);
}

/// The refusal names the key that is wrong, which is the whole reason `TargetSpec` hand-writes
/// its `Deserialize` instead of deriving `#[serde(untagged)]`.
///
/// Untagged decodes by trying each variant and, having failed both, reports neither's reason:
/// every one of these would be "data did not match any variant of untagged enum TargetSpec".
/// `TargetCharacter`'s `deny_unknown_fields` exists so that a misspelled key is a mistake rather
/// than something to skip, and a refusal that cannot say *which* key gives a client nothing to
/// act on. The texts below are measured, not predicted.
#[test]
fn a_malformed_target_is_refused_with_its_own_forms_reason() {
    // A description with a misspelled key: `names` typed as `nmes`.
    #[derive(Serialize)]
    struct Misspelled {
        schema: u32,
        name: String,
        nmes: std::collections::BTreeMap<String, String>,
    }
    let e = decode::<TargetSpec>(
        &encode(&Misspelled {
            schema: TARGET_SCHEMA,
            name: "foreign".into(),
            nmes: Default::default(),
        })
        .unwrap(),
    )
    .expect_err("a misspelled key is a mistake, not something to skip")
    .to_string();
    let misspelled = e.clone();
    assert!(e.contains("unknown field `nmes`"), "{e}");
    assert!(e.contains("names"), "and it lists what was expected: {e}");

    // An armature that forgot its bones: chosen by `source`, so it is refused as an armature
    // rather than as a description carrying an unknown key.
    #[derive(Serialize)]
    struct Boneless {
        schema: u32,
        name: String,
        source: String,
    }
    let e = decode::<TargetSpec>(
        &encode(&Boneless {
            schema: ARMATURE_SCHEMA,
            name: "imported".into(),
            source: "foreign_rig.bvh".into(),
        })
        .unwrap(),
    )
    .expect_err("an armature has bones")
    .to_string();
    let boneless = e.clone();
    assert!(e.contains("missing field `bones`"), "{e}");

    // An armature whose bone carries a key the type does not have — the same
    // `deny_unknown_fields` promise, one level down.
    #[derive(Serialize)]
    struct TailBone {
        name: String,
        rest_head: [f32; 3],
        rest_rotation: Quat,
        length: f32,
        rest_tail: [f32; 3],
    }
    #[derive(Serialize)]
    struct Tailed {
        schema: u32,
        name: String,
        source: String,
        bones: Vec<TailBone>,
    }
    let e = decode::<TargetSpec>(
        &encode(&Tailed {
            schema: ARMATURE_SCHEMA,
            name: "imported".into(),
            source: "foreign_rig.bvh".into(),
            bones: vec![TailBone {
                name: "root".into(),
                rest_head: [0.0; 3],
                rest_rotation: Quat::IDENTITY,
                length: 0.3,
                rest_tail: [0.0, 0.3, 0.0],
            }],
        })
        .unwrap(),
    )
    .expect_err("a bone states a frame, not a tail")
    .to_string();
    let tailed = e.clone();
    assert!(e.contains("unknown field `rest_tail`"), "{e}");

    // And a bone with the wrong type for a field it does have.
    #[derive(Serialize)]
    struct Stringly {
        name: String,
        rest_head: [f32; 3],
        rest_rotation: Quat,
        length: String,
    }
    #[derive(Serialize)]
    struct WrongType {
        schema: u32,
        name: String,
        source: String,
        bones: Vec<Stringly>,
    }
    let e = decode::<TargetSpec>(
        &encode(&WrongType {
            schema: ARMATURE_SCHEMA,
            name: "imported".into(),
            source: "foreign_rig.bvh".into(),
            bones: vec![Stringly {
                name: "root".into(),
                rest_head: [0.0; 3],
                rest_rotation: Quat::IDENTITY,
                length: "long".into(),
            }],
        })
        .unwrap(),
    )
    .expect_err("a length is a number")
    .to_string();
    // The value and the expectation both travel. `f64` and not `f32` is the one place the
    // buffer shows through: `ciborium::value::Value` holds CBOR's number model, so the width in
    // the message is the buffer's rather than the field's. The offending value is named, which
    // is what a client acts on.
    let wrong_type = e.clone();
    assert!(
        e.contains("invalid type: string") && e.contains("long") && e.contains("expected f64"),
        "{e}"
    );

    // A value that is not a map at all reads as the form that predates the other, and is
    // refused with its reason rather than with a verdict on both.
    let e = decode::<TargetSpec>(&encode(&vec![1u32, 2, 3]).unwrap())
        .expect_err("a target is a map")
        .to_string();
    assert!(e.contains("invalid type: sequence, expected map"), "{e}");

    // Printed rather than paraphrased, so the texts this test pins can be read (`--nocapture`).
    for (what, why) in [
        ("a misspelled description key", &misspelled),
        ("an armature with no bones", &boneless),
        ("a bone carrying a tail", &tailed),
        ("a length that is not a number", &wrong_type),
        ("a target that is not a map", &e),
    ] {
        println!("{what}: {why}");
    }
}

// --------------------------------------------------------------------------------------------
// `DMN-21`: a session asks for physics alignment and reads what it measured
// --------------------------------------------------------------------------------------------

/// The request is additive: a daemon that predates it skips it and creates the session
/// unaligned, and an older client skips the answer. That is why `SessionInfo::align` exists — it
/// is read off the session's stages, so "I asked and the session has none" is visible rather than
/// assumed — and why a request nobody makes costs nothing: the field is not written at all, so
/// the bytes are the ones a client sent before it existed.
#[test]
fn an_alignment_request_is_ignorable_by_a_peer_that_does_not_know_it() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct EarlierOptions {
        mode: Mode,
        tier: Option<String>,
        source: SourceSpec,
        engine_rate_hz: Option<f32>,
        target: Option<TargetSpec>,
    }
    let asked = SessionOptions {
        align: Some(AlignRequest {
            simulator: AlignSimulator::Kinematic,
        }),
        ..session_options()
    };
    let earlier = decode::<EarlierOptions>(&encode(&asked).unwrap()).unwrap();
    assert_eq!(earlier.mode, Mode::Live);
    assert_eq!(earlier.target, session_options().target);

    // A request nobody makes is not on the wire, and an older client's options decode as none.
    let unasked = session_options();
    assert_eq!(unasked.align, None);
    let then = EarlierOptions {
        mode: unasked.mode,
        tier: unasked.tier.clone(),
        source: unasked.source.clone(),
        engine_rate_hz: unasked.engine_rate_hz,
        target: unasked.target.clone(),
    };
    assert_eq!(encode(&unasked).unwrap(), encode(&then).unwrap());
    assert_eq!(
        decode::<SessionOptions>(&encode(&then).unwrap()).unwrap(),
        unasked
    );
    round_trip(&asked);

    // The answer: an older client reads the rest of the listing, and an older daemon's
    // listing reads as "not aligned".
    #[derive(Debug, Deserialize)]
    struct EarlierInfo {
        session: SessionId,
        target: Option<String>,
    }
    let info = SessionInfo {
        session: 3,
        mode: Mode::Live,
        tier: "canonical".into(),
        state: SessionState::Capturing,
        frames_in: 0,
        frames_out: 0,
        dropped: 0,
        recording: None,
        target: None,
        align: Some(AlignSimulator::Rapier),
    };
    let read = decode::<EarlierInfo>(&encode(&info).unwrap()).unwrap();
    assert_eq!((read.session, read.target), (3, None));
    let none = SessionInfo {
        align: None,
        ..info
    };
    let bytes = encode(&none).unwrap();
    assert_eq!(decode::<SessionInfo>(&bytes).unwrap().align, None);
    round_trip(&none);
}

/// The stream is what the capability gates: a daemon that predates `StreamKind::Assist`
/// cannot decode a `Subscribe` naming it, so a client looks for `session_align` before it
/// asks. And the event is sent only to that stream's subscribers, so an older client — which
/// cannot subscribe to it — never receives a variant it cannot decode.
#[test]
fn the_assist_stream_is_gated_on_its_capability() {
    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    enum EarlierStreamKind {
        Frames,
        Poses,
        Engine,
        Governor,
    }
    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    enum EarlierCommand {
        Subscribe {
            session: SessionId,
            streams: Vec<EarlierStreamKind>,
        },
    }
    let old = Command::Subscribe {
        session: 1,
        streams: vec![StreamKind::Poses],
    };
    assert!(decode::<EarlierCommand>(&encode(&old).unwrap()).is_ok());
    let new = Command::Subscribe {
        session: 1,
        streams: vec![StreamKind::Poses, StreamKind::Assist],
    };
    assert!(
        decode::<EarlierCommand>(&encode(&new).unwrap()).is_err(),
        "an older daemon cannot read it, which is what the capability is for"
    );
    round_trip(&Event::Assist {
        session: 1,
        assist: track_assist(),
    });
}

// --------------------------------------------------------------------------------------------
// `ADD-2`: the Physical Body as a stream
// --------------------------------------------------------------------------------------------

/// The body stream is additive in the way the assist stream was, and the proof is the same
/// two halves. **Nothing that existed moves**: a `Subscribe` that does not name the stream is
/// the bytes it always was, and every message a peer predating the variant could already read
/// it still reads. **And the new name is gated**: that peer cannot decode a `Subscribe` naming
/// `Body`, so a client looks for `body_stream` first — while the event goes only to that
/// stream's subscribers, so a client that cannot subscribe never receives a variant it cannot
/// decode.
#[test]
fn the_body_stream_is_gated_on_its_capability_and_moves_no_existing_bytes() {
    /// `StreamKind` as of `DMN-21`, before this stream.
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum EarlierStreamKind {
        Frames,
        Poses,
        Engine,
        Governor,
        Assist,
    }
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum EarlierCommand {
        Subscribe {
            session: SessionId,
            streams: Vec<EarlierStreamKind>,
        },
    }
    let then = EarlierCommand::Subscribe {
        session: 1,
        streams: vec![
            EarlierStreamKind::Frames,
            EarlierStreamKind::Poses,
            EarlierStreamKind::Engine,
            EarlierStreamKind::Governor,
            EarlierStreamKind::Assist,
        ],
    };
    let now = Command::Subscribe {
        session: 1,
        streams: vec![
            StreamKind::Frames,
            StreamKind::Poses,
            StreamKind::Engine,
            StreamKind::Governor,
            StreamKind::Assist,
        ],
    };
    assert_eq!(
        encode(&now).unwrap(),
        encode(&then).unwrap(),
        "every stream that existed is spelled as it was"
    );
    assert_eq!(
        decode::<EarlierCommand>(&encode(&now).unwrap()).unwrap(),
        then
    );

    let new = Command::Subscribe {
        session: 1,
        streams: vec![StreamKind::Poses, StreamKind::Body],
    };
    assert!(
        decode::<EarlierCommand>(&encode(&new).unwrap()).is_err(),
        "an older daemon cannot read it, which is what the capability is for"
    );

    // The event an older client already reads is the bytes it was, beside the new variant.
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum EarlierEvent {
        Assist {
            session: SessionId,
            assist: TrackAssist,
        },
    }
    let assist = Event::Assist {
        session: 1,
        assist: track_assist(),
    };
    assert_eq!(
        encode(&assist).unwrap(),
        encode(&EarlierEvent::Assist {
            session: 1,
            assist: track_assist(),
        })
        .unwrap()
    );
    let body = Event::Body {
        session: 1,
        body: track_body(),
    };
    assert!(decode::<EarlierEvent>(&encode(&body).unwrap()).is_err());
    round_trip(&body);
    round_trip(&ServerMessage::Event(body));
}

/// A body's pads and contacts are optional on the wire, because most frames of most bodies have
/// neither a pad nor a contact to state: absent reads as none.
#[test]
fn a_body_with_no_pads_and_no_contacts_decodes_from_its_links_alone() {
    #[derive(Serialize)]
    struct Bare {
        track_id: u64,
        frame_index: u64,
        timestamp: f64,
        links: Vec<BodyShape>,
    }
    let full = track_body();
    let bare = Bare {
        track_id: full.track_id,
        frame_index: full.frame_index,
        timestamp: full.timestamp,
        links: full.links.clone(),
    };
    let read = decode::<TrackBody>(&encode(&bare).unwrap()).unwrap();
    assert_eq!(read.links, full.links);
    assert!(read.pads.is_empty() && read.contacts.is_empty());
}

/// The three shapes are told apart by name, and each is posed in world space: a capsule by its
/// two ends, a box and a sphere by their centre. A shape this build has never heard of is a
/// decode error, not a link quietly left out — which is why adding one is not additive.
#[test]
fn a_body_shape_is_named_and_an_unknown_one_is_refused() {
    #[derive(Serialize)]
    enum LaterShape {
        Cylinder {
            a: [f32; 3],
            b: [f32; 3],
            radius: f32,
        },
    }
    for shape in track_body().links {
        round_trip(&shape);
    }
    let later = LaterShape::Cylinder {
        a: [0.0; 3],
        b: [0.0, 1.0, 0.0],
        radius: 0.1,
    };
    assert!(decode::<BodyShape>(&encode(&later).unwrap()).is_err());
}
