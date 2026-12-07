//! End-to-end tests over real sockets.

use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::protocol::{
    ClientMessage, Command, Event, JobOutcome, JointGroup, RefusalKind, Reply, ServerMessage,
    SessionOptions, SessionState, SourceSpec, StreamKind, Style, TargetCharacter,
    TargetProportions, capability,
};
use mocap_core::stream::{Frame, Subject};
use mocap_core::wire;
use mocap_daemon::pipeline::{Identity, Mapper, PassThrough, Stages};
use mocap_daemon::{Client, Daemon, DaemonConfig};
use mocap_io::take::{TakeHeader, TakeReader, TakeWriter};
use mocap_rig::Rig;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mocap-daemon-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn start(config: impl FnOnce(&mut DaemonConfig)) -> Daemon {
    let mut c = DaemonConfig::new(Rig::canonical());
    c.tcp = Some("127.0.0.1:0".parse().unwrap());
    config(&mut c);
    Daemon::start(c).unwrap()
}

fn connect(d: &Daemon) -> Client {
    Client::connect_tcp(d.tcp_addr.unwrap(), "test").unwrap()
}

fn frame(rig: &Rig, i: u64, angle: f32) -> Frame {
    let mut p = mocap_rig::rest_pose(rig);
    p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], angle);
    let mut f = Frame::new("push", i, i as f64 / 30.0);
    let mut s = Subject::new(1);
    s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
    f.subjects.push(s);
    f
}

fn write_take(path: &PathBuf, frames: u64) {
    let rig = Rig::canonical();
    let mut w = TakeWriter::create(path, TakeHeader::new("rec", Mode::Transfer)).unwrap();
    for i in 0..frames {
        w.push(frame(&rig, i, 0.02 * i as f32)).unwrap();
    }
    w.finish().unwrap();
}

/// Waits for an event `f` accepts.
///
/// `idle` is a budget on *silence*, not on the whole wait: it resets whenever any event arrives.
/// A wall-clock budget made these tests fail on a loaded machine, where a job that is making
/// steady progress simply takes longer than it does on an idle one. Only a daemon that has gone
/// quiet fails the test now.
fn wait_for<T>(c: &mut Client, idle: Duration, mut f: impl FnMut(Event) -> Option<T>) -> T {
    let mut deadline = Instant::now() + idle;
    loop {
        if let Some(e) = c.next_event(Duration::from_millis(50)).unwrap() {
            deadline = Instant::now() + idle;
            if let Some(v) = f(e) {
                return v;
            }
        } else if Instant::now() >= deadline {
            panic!("no event for {idle:?} while waiting");
        }
    }
}

#[test]
fn handshake_and_major_version_refusal() {
    let d = start(|_| {});
    let c = connect(&d);
    assert!(c.server.starts_with("mocap-daemon"));
    assert!(c.capabilities.iter().any(|s| s == "accepts_3d_only"));
    // A client with another major version is refused with a clear message.
    let mut s = std::net::TcpStream::connect(d.tcp_addr.unwrap()).unwrap();
    wire::write_message(
        &mut s,
        &ClientMessage::Hello {
            protocol: (99, 0),
            client: "old".into(),
        },
    )
    .unwrap();
    match wire::read_message::<_, ServerMessage>(&mut s).unwrap() {
        // Asserted on the discriminant, not the wording: the reason is free text and may be
        // reworded without that being a protocol change.
        Some(ServerMessage::Refused { kind, reason }) => {
            assert_eq!(kind, RefusalKind::IncompatibleVersion);
            assert!(reason.contains("incompatible"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    d.shutdown();
}

#[test]
fn a_first_message_that_is_not_hello_is_refused_with_its_own_kind() {
    let d = start(|_| {});
    let mut s = std::net::TcpStream::connect(d.tcp_addr.unwrap()).unwrap();
    wire::write_message(
        &mut s,
        &ClientMessage::Request {
            id: 1,
            command: Command::Status,
        },
    )
    .unwrap();
    match wire::read_message::<_, ServerMessage>(&mut s).unwrap() {
        Some(ServerMessage::Refused { kind, .. }) => assert_eq!(kind, RefusalKind::ExpectedHello),
        other => panic!("{other:?}"),
    }
    d.shutdown();
}

/// Every refusal the daemon emits carries a kind, and a kind a client can act on: `Other` would
/// put the client back to reading the prose. `ServerMessage::Refused` makes `kind` mandatory at
/// compile time, so what is left to enforce is the *choice* — hence reading the source. A new
/// refusal site fails this until it is given a cause of its own and listed here, which is also
/// the cue to teach the clients about it (`protocol.REFUSAL_*` in the addon).
#[test]
fn every_refusal_site_in_the_server_names_a_cause() {
    const SERVER: &str = include_str!("../src/server.rs");

    let mut kinds = Vec::new();
    for (i, _) in SERVER.match_indices("ServerMessage::Refused") {
        let site = &SERVER[i..];
        // The construction is short; the kind is the first field of the literal.
        let head = &site[..site.len().min(200)];
        let (_, after) = head
            .split_once("kind: RefusalKind::")
            .unwrap_or_else(|| panic!("a refusal without a kind: {head}"));
        let name: String = after.chars().take_while(|c| c.is_alphanumeric()).collect();
        assert_ne!(name, "Other", "a refusal site needs a cause of its own");
        kinds.push(name);
    }
    kinds.sort();
    assert_eq!(kinds, ["ExpectedHello", "IncompatibleVersion"]);
}

#[test]
fn refuses_remote_addresses() {
    let mut c = DaemonConfig::new(Rig::canonical());
    c.tcp = Some("0.0.0.0:0".parse().unwrap());
    assert!(matches!(
        Daemon::start(c),
        Err(mocap_daemon::server::ServeError::NotLoopback(_))
    ));
}

#[test]
fn pushed_frames_become_poses_and_engine_output() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Frames, StreamKind::Poses, StreamKind::Engine],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    // Paced like a camera (Live drops the oldest frames when pushed faster than processed).
    for i in 0..10 {
        c.push_frame(session, frame(&rig, i, 0.05 * i as f32))
            .unwrap();
        std::thread::sleep(Duration::from_millis(15));
    }
    let (mut poses, mut engine, mut frames) = (vec![], 0, 0);
    let deadline = Instant::now() + Duration::from_secs(5);
    while poses.len() < 10 && Instant::now() < deadline {
        match c.next_event(Duration::from_millis(50)).unwrap() {
            Some(Event::Pose { frame, .. }) => poses.push(frame),
            Some(Event::Engine { .. }) => engine += 1,
            Some(Event::Frame { frame, .. }) => {
                assert_eq!(frame.mode(), Some(Mode::Live));
                assert!(frame.latency_ms().is_some());
                frames += 1;
            }
            _ => {}
        }
    }
    assert_eq!(poses.len(), 10);
    assert!(frames >= 9);
    // The mapper reproduces the elbow angle; engine output runs at 60 Hz (twice the input rate).
    let fa = rig.idx("forearm_l");
    let got = poses[9].pose.rotations[fa].angle_to(Quat::IDENTITY);
    assert!((got - 0.45).abs() < 0.02, "{got}");
    while let Some(e) = c.next_event(Duration::from_millis(100)).unwrap() {
        if matches!(e, Event::Engine { .. }) {
            engine += 1;
        }
    }
    assert!(engine >= 17, "{engine}");
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert_eq!(list[0].frames_in, 10);
    // Style is validated.
    assert!(
        c.request(Command::SetStyle {
            session,
            style: Style {
                s: 2.0,
                ..Style::default()
            }
        })
        .is_err()
    );
    c.request(Command::SetStyle {
        session,
        style: Style {
            s: 0.5,
            squash_stretch: true,
            ..Style::default()
        },
    })
    .unwrap();
    c.request(Command::CloseSession { session }).unwrap();
    assert!(c.request(Command::StartCapture { session }).is_err());
    d.shutdown();
}

#[test]
fn take_replay_is_recorded_identically() {
    let src = tmp("replay-src.take");
    let rec = tmp("replay-rec.take");
    write_take(&src, 40);
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::Take(summary) = c
        .request(Command::LoadTake {
            path: src.display().to_string(),
        })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(summary.frames, 40);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Transfer,
            tier: None,
            source: SourceSpec::Take {
                path: src.display().to_string(),
                realtime: false,
                looped: false,
            },
            engine_rate_hz: None,
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![],
    })
    .unwrap();
    c.request(Command::StartRecording {
        session,
        path: rec.display().to_string(),
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    wait_for(&mut c, Duration::from_secs(10), |e| match e {
        Event::SessionState {
            state: SessionState::Finished,
            ..
        } => Some(()),
        _ => None,
    });
    let Reply::Recorded { frames, .. } = c.request(Command::StopRecording { session }).unwrap()
    else {
        panic!()
    };
    assert_eq!(frames, 40);
    // Transfer never drops; the replayed body data is identical.
    let mut a = TakeReader::open(&src).unwrap();
    let mut b = TakeReader::open(&rec).unwrap();
    let (fa, fb) = (a.read_all().unwrap(), b.read_all().unwrap());
    for (x, y) in fa.iter().zip(&fb) {
        assert_eq!(x.subjects, y.subjects);
        assert_eq!(y.mode(), Some(Mode::Transfer));
    }
    d.shutdown();
}

#[test]
fn retarget_and_bake_jobs_report_progress_and_results() {
    let src = tmp("job-src.take");
    let out = tmp("job-out.glb");
    write_take(&src, 30);
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::JobStarted { job } = c
        .request(Command::Retarget {
            take: src.display().to_string(),
            output: out.display().to_string(),
            track_id: None,
        })
        .unwrap()
    else {
        panic!()
    };
    let mut progress = 0;
    let outcome = wait_for(&mut c, Duration::from_secs(60), |e| match e {
        Event::Progress { job: j, .. } if j == job => {
            progress += 1;
            None
        }
        Event::JobFinished { job: j, outcome } if j == job => Some(outcome),
        _ => None,
    });
    assert!(progress > 0);
    assert_eq!(
        outcome,
        JobOutcome::Completed {
            frames: 30,
            output: Some(out.display().to_string())
        }
    );
    let glb = std::fs::read(&out).unwrap();
    assert!(mocap_io::gltf::read_glb(&glb).is_some());

    let Reply::JobStarted { job } = c
        .request(Command::Bake {
            take: src.display().to_string(),
            start: Some(4),
            end: Some(20),
            step: 4,
            // The daemon does not advertise `bake_reduce`, so a bake is the dense stream.
            reduce: None,
        })
        .unwrap()
    else {
        panic!()
    };
    let mut baked = vec![];
    let outcome = wait_for(&mut c, Duration::from_secs(60), |e| match e {
        Event::Pose { source, frame } if source == job => {
            baked.push(frame.frame_index);
            None
        }
        Event::JobFinished { job: j, outcome } if j == job => Some(outcome),
        _ => None,
    });
    assert_eq!(baked, [4, 8, 12, 16]);
    assert_eq!(
        outcome,
        JobOutcome::Completed {
            frames: 4,
            output: None
        }
    );

    // A failing job reports the error.
    let Reply::JobStarted { job } = c
        .request(Command::Retarget {
            take: "/nonexistent.take".into(),
            output: out.display().to_string(),
            track_id: None,
        })
        .unwrap()
    else {
        panic!()
    };
    let outcome = wait_for(&mut c, Duration::from_secs(10), |e| match e {
        Event::JobFinished { job: j, outcome } if j == job => Some(outcome),
        _ => None,
    });
    assert!(matches!(outcome, JobOutcome::Failed { .. }));
    d.shutdown();
}

#[test]
fn jobs_can_be_cancelled() {
    let src = tmp("cancel-src.take");
    write_take(&src, 600);
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::JobStarted { job } = c
        .request(Command::Bake {
            take: src.display().to_string(),
            start: None,
            end: None,
            step: 1,
            reduce: None,
        })
        .unwrap()
    else {
        panic!()
    };
    // Cancel as soon as the solve reports progress.
    wait_for(&mut c, Duration::from_secs(30), |e| {
        matches!(e, Event::Progress { .. }).then_some(())
    });
    c.request(Command::CancelJob { job }).unwrap();
    let outcome = wait_for(&mut c, Duration::from_secs(60), |e| match e {
        Event::JobFinished { job: j, outcome } if j == job => Some(outcome),
        _ => None,
    });
    assert_eq!(outcome, JobOutcome::Cancelled);
    d.shutdown();
}

struct Slow(Duration);
impl Mapper for Slow {
    fn map(&mut self, _f: &Frame, _s: &Style) -> Vec<mocap_core::pose::PoseFrame> {
        std::thread::sleep(self.0);
        vec![]
    }
}

fn backpressure(mode: Mode) -> (u64, u64) {
    let rig = Rig::canonical();
    let d = start(|c| {
        c.queue_capacity = 2;
        c.stages = Arc::new(|_, _| Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(Slow(Duration::from_millis(15))),
            retarget: Box::new(Identity),
            engine: Box::new(mocap_daemon::pipeline::EngineResampler::new(60.0)),
        });
    });
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    for i in 0..30 {
        c.push_frame(session, frame(&rig, i, 0.0)).unwrap();
    }
    // Wait until the pipeline is idle.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
            panic!()
        };
        let s = &list[0];
        if s.frames_out + s.dropped >= 30 || Instant::now() > deadline {
            d.shutdown();
            return (s.frames_out, s.dropped);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn live_drops_oldest_and_transfer_blocks() {
    let (out, dropped) = backpressure(Mode::Live);
    assert!(dropped > 0, "Live must drop under load");
    assert_eq!(out + dropped, 30);
    let (out, dropped) = backpressure(Mode::Transfer);
    assert_eq!((out, dropped), (30, 0));
}

#[test]
fn live_sessions_report_the_governor() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Governor],
    })
    .unwrap();
    // Unknown tiers are refused up front.
    assert!(
        c.request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: Some("huge".into()),
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None
        }))
        .is_err()
    );
    let start = Instant::now();
    let mut i = 0;
    let status = loop {
        c.push_frame(session, frame(&rig, i, 0.0)).unwrap();
        i += 1;
        if let Some(Event::Governor { status, .. }) =
            c.next_event(Duration::from_millis(30)).unwrap()
        {
            break status;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "no governor report"
        );
    };
    assert_eq!(status.tier, "canonical");
    assert!(status.frame_time_p50_ms > 0.0);
    d.shutdown();
}

#[cfg(unix)]
#[test]
fn unix_socket_transport_and_shutdown_request() {
    let path = tmp("d.sock");
    let mut cfg = DaemonConfig::new(Rig::canonical());
    cfg.socket = Some(path.clone());
    let d = Daemon::start(cfg).unwrap();
    let mut c = Client::connect(path.to_str().unwrap(), "unix-test").unwrap();
    let Reply::Status(s) = c.request(Command::Status).unwrap() else {
        panic!()
    };
    assert_eq!(s.sessions, 0);
    c.request(Command::Shutdown).unwrap();
    let t = Instant::now();
    while !d.is_shut_down() && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(d.is_shut_down());
    d.wait();
    assert!(!path.exists());
}

/// A Live session records its engine output as a glTF clip, over the protocol: the recording
/// path's extension is what chooses the clip recorder over the Take writer, and the file that
/// lands is one `mocap-io` reads back with a keyframe per recorded sample.
#[test]
fn a_live_session_records_an_engine_clip() {
    let src = tmp("clip-src.take");
    let out = tmp("clip-out.glb");
    let _ = std::fs::remove_file(&out);
    write_take(&src, 30);
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Take {
                path: src.display().to_string(),
                realtime: false,
                looped: false,
            },
            engine_rate_hz: Some(60.0),
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Engine],
    })
    .unwrap();
    c.request(Command::StartRecording {
        session,
        path: out.display().to_string(),
    })
    .unwrap();
    // The clip and a Take share one exclusive recording slot.
    assert!(
        c.request(Command::StartRecording {
            session,
            path: tmp("clip-also.take").display().to_string(),
        })
        .is_err()
    );
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert_eq!(list[0].recording, Some(out.display().to_string()));
    c.request(Command::StartCapture { session }).unwrap();
    let mut samples = vec![];
    wait_for(&mut c, Duration::from_secs(10), |e| match e {
        Event::Engine { frame, .. } => {
            samples.push(frame);
            None
        }
        Event::SessionState {
            state: SessionState::Finished,
            ..
        } => Some(()),
        _ => None,
    });
    // The source finishes before the pipeline has drained, so collect what is still in flight.
    while let Some(e) = c.next_event(Duration::from_millis(200)).unwrap() {
        if let Event::Engine { frame, .. } = e {
            samples.push(frame);
        }
    }
    let Reply::Recorded { path, frames } = c.request(Command::StopRecording { session }).unwrap()
    else {
        panic!()
    };
    assert_eq!(path, out.display().to_string());
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    // The session is Finished and the recording stopped, so these counts are final. A Take
    // replayed into a Live session at no particular rate is mostly dropped (drop oldest), and
    // the clip is of what the pipeline actually produced: at 60 Hz that is at least one sample
    // per processed frame, since the Take's frames are 30 Hz apart.
    assert_eq!(list[0].recording, None);
    assert!(
        frames >= list[0].frames_out && list[0].frames_out > 0,
        "{frames} samples for {} frames",
        list[0].frames_out
    );
    // Every sample sits on the same 1/60 s grid. Not *consecutive* grid points: this is a Live
    // session, so back-pressure may drop an event on its way to the client — but a dropped
    // event never moves the samples that do arrive off the grid.
    assert!(samples.len() >= 2, "{} samples", samples.len());
    let origin = samples[0].timestamp;
    for s in &samples {
        let n = ((s.timestamp - origin) * 60.0).round();
        assert!(
            (s.timestamp - origin - n / 60.0).abs() < 1e-9,
            "{} is not on the grid",
            s.timestamp
        );
    }
    let bytes = std::fs::read(&out).unwrap();
    let (doc, _) = mocap_io::gltf::read_glb(&bytes).expect("mocap-io accepts the clip");
    let input = doc["animations"][0]["samplers"][0]["input"]
        .as_u64()
        .unwrap();
    assert_eq!(
        doc["accessors"][input as usize]["count"].as_u64(),
        Some(frames),
        "a keyframe per recorded sample"
    );
    d.shutdown();
}

/// `CORE-10`/`DMN-12` as a client sees it: a session created with a character in its options
/// delivers that character's poses over the socket, and the session listing names it.
///
/// This is the acceptance criterion in full, over a real socket: nothing in the test builds a
/// `TargetRig` — the description travels as the message, and the daemon resolves it.
#[test]
fn a_client_can_create_a_session_that_names_its_own_output_character() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let character = TargetCharacter {
        proportions: TargetProportions {
            scale: 1.3,
            group: Default::default(),
        },
        ..TargetCharacter::new("clients")
    };
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
            target: Some(character),
        }))
        .unwrap()
    else {
        panic!()
    };
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert_eq!(
        list[0].target.as_deref(),
        Some("clients"),
        "the listing must name the character the session was given"
    );
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    for i in 0..6 {
        c.push_frame(session, frame(&rig, i, 0.05 * i as f32))
            .unwrap();
        std::thread::sleep(Duration::from_millis(15));
    }
    let skeleton = wait_for(&mut c, Duration::from_secs(5), |e| match e {
        Event::Pose { frame, .. } => Some(frame.skeleton_id),
        _ => None,
    });
    assert_eq!(
        skeleton, "clients",
        "the poses must name that character's skeleton"
    );
    d.shutdown();
}

/// A character that cannot be driven is refused when the session is created, with
/// `mocap-retarget`'s conformance report as the reason — and no session is created.
#[test]
fn a_session_naming_a_non_conformant_character_is_refused_with_the_report() {
    let d = start(|_| {});
    let mut c = connect(&d);
    let mut character = TargetCharacter::new("broken");
    character.drop.push("forearm_l".into());
    let err = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(character),
        }))
        .expect_err("a character missing a required bone cannot be driven");
    let message = err.to_string();
    assert!(message.contains("not conformant"), "{message}");
    assert!(message.contains("forearm_l"), "{message}");
    // Nothing partially configured left behind.
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert!(list.is_empty(), "{list:?}");
    d.shutdown();
}

/// `DMN-13`: the capability is advertised in the handshake and the command behind it is
/// answered, which is the pairing a client depends on — it sends `DescribeRig` only because the
/// handshake said it could.
#[test]
fn describe_rig_is_advertised_and_answered_over_the_socket() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    assert!(
        c.capabilities.iter().any(|s| s == capability::DESCRIBE_RIG),
        "{:?}",
        c.capabilities
    );
    let Reply::Rig(description) = c
        .request(Command::DescribeRig {
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            session: None,
        })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(description.joints.len(), rig.len());
    assert_eq!(description.joints[0].name, "pelvis");
    assert_eq!(description.face_set.as_deref(), Some("arkit52"));
    // The layer partition a client would otherwise mirror: no joint is unplaceable.
    assert!(
        description
            .joints
            .iter()
            .all(|j| j.group != mocap_core::protocol::JointGroup::Other)
    );
    // An unknown skeleton is an error, not the canonical rig under another name.
    assert!(
        c.request(Command::DescribeRig {
            skeleton_id: "clients".into(),
            session: None,
        })
        .is_err()
    );
    d.shutdown();
}

/// `CORE-11` as a client sees it, over a real socket: the client that supplied a character
/// reads that character's joint list and groups back, which before this it could not — the
/// command named only a skeleton, so its own character was an unknown `skeleton_id`.
///
/// The character here is also the **toe-less** case `RIG-5` named: dropping `toe_l`/`toe_r`
/// describes as **53** joints, and nothing in the reply names a count.
#[test]
fn a_client_that_supplied_a_character_reads_back_its_joints_and_groups() {
    let d = start(|_| {});
    let mut c = connect(&d);
    let character = TargetCharacter {
        drop: vec!["toe_l".into(), "toe_r".into()],
        names: [("pelvis".to_string(), "Hips".to_string())]
            .into_iter()
            .collect(),
        ..TargetCharacter::new("toeless_client")
    };
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(character),
        }))
        .unwrap()
    else {
        panic!()
    };

    // Without naming the session this is still a skeleton the daemon does not hold, which is
    // the refusal `CORE-11` exists to answer — and the proof that the session is what answers it.
    assert!(
        c.request(Command::DescribeRig {
            skeleton_id: "toeless_client".into(),
            session: None,
        })
        .is_err(),
        "the daemon's own rig is not this character"
    );

    let Reply::Rig(described) = c
        .request(Command::DescribeRig {
            skeleton_id: "toeless_client".into(),
            session: Some(session),
        })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(
        described.skeleton_id, "toeless_client",
        "the reply echoes the id that was asked for"
    );
    assert_eq!(
        described.joints.len(),
        53,
        "the toe-less profile's length, not the canonical 55"
    );
    assert!(
        !described.joints.iter().any(|j| j.name.starts_with("toe_")),
        "{:?}",
        described.joints
    );
    assert_eq!(
        described.joints[0].name, "Hips",
        "the character's own name for the bone, not the canonical one"
    );
    assert_eq!(described.joints[0].group, JointGroup::Torso);
    // The layer partition the addon would otherwise mirror: every joint is placeable, and the
    // groups survive the rename.
    assert!(
        described
            .joints
            .iter()
            .all(|j| j.group != JointGroup::Other)
    );
    assert!(
        described
            .joints
            .iter()
            .filter(|j| j.group == JointGroup::Foot)
            .count()
            == 2,
        "a foot each and no toes"
    );
    assert_eq!(described.face_set.as_deref(), Some("arkit52"));

    // A session that named no character describes the daemon's rig, by either spelling, so the
    // field changes whose skeleton is described and nothing else.
    let Reply::SessionCreated { session: plain } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    let Reply::Rig(canonical) = c
        .request(Command::DescribeRig {
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            session: Some(plain),
        })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(canonical.joints.len(), Rig::canonical().len());
    assert_eq!(canonical.joints[0].name, "pelvis");
    // And an unknown session is refused the way every other session command refuses one.
    assert!(
        c.request(Command::DescribeRig {
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            session: Some(9999),
        })
        .is_err()
    );
    d.shutdown();
}

/// `DMN-15`'s second half: the back-pressure figure that excluded the IK re-apply, re-measured.
///
/// `DMN-11` reported that leaving the step in collapsed a Live session to **zero** engine
/// samples. That run was a debug build, which is the same mistake the 415 ms/frame cost figure
/// was (see `stages::tests::post_cost_of_the_ik_re_apply`, which measured the step at 4.52 ms
/// p50 in release). This runs the engine-clip session twice in one process — once on the shipped
/// stages, once with the step switched on — and prints what each got through, so the exclusion
/// can rest on a release measurement or be lifted.
///
/// It changes nothing: the step-on factory is built here, not in `session_post_options`.
///
/// `cargo test --release -p mocap-daemon --test protocol -- --ignored --nocapture back_pressure`
#[test]
#[ignore = "measurement; run with --release --ignored --nocapture"]
fn post_back_pressure_with_the_ik_re_apply() {
    use mocap_daemon::stages::{PostMapper, StyledMapper, session_post_options};
    use mocap_retarget::post::PostOptions;

    fn run(step: bool, realtime: bool, src: &std::path::Path) -> (u64, u64, u64, usize, f64) {
        let d = start(|c| {
            if !step {
                return;
            }
            c.stages = Arc::new(|opts: &SessionOptions, rig: &Rig| Stages {
                extraction: Box::new(PassThrough),
                mapper: Box::new(PostMapper::with_options(
                    StyledMapper::new(
                        mocap_daemon::pipeline::CanonicalMapper::new(rig.clone()),
                        rig.clone(),
                        mocap_daemon::stages::DEFAULT_STYLE_RATE_HZ,
                    ),
                    rig.clone(),
                    PostOptions {
                        reapply_ik: true,
                        lock_contacts: true,
                        ..session_post_options(opts.mode)
                    },
                )),
                retarget: Box::new(Identity),
                engine: Box::new(mocap_daemon::pipeline::EngineResampler::new(
                    opts.engine_rate_hz.unwrap_or(60.0),
                )),
            });
        });
        let mut c = connect(&d);
        let Reply::SessionCreated { session } = c
            .request(Command::CreateSession(SessionOptions {
                mode: Mode::Live,
                tier: None,
                source: SourceSpec::Take {
                    path: src.display().to_string(),
                    realtime,
                    looped: false,
                },
                engine_rate_hz: Some(60.0),
                target: None,
            }))
            .unwrap()
        else {
            panic!("the session must be created")
        };
        c.request(Command::Subscribe {
            session,
            streams: vec![StreamKind::Engine],
        })
        .unwrap();
        let t = Instant::now();
        c.request(Command::StartCapture { session }).unwrap();
        let mut samples = 0usize;
        wait_for(&mut c, Duration::from_secs(60), |e| match e {
            Event::Engine { .. } => {
                samples += 1;
                None
            }
            Event::SessionState {
                state: SessionState::Finished,
                ..
            } => Some(()),
            _ => None,
        });
        while let Some(e) = c.next_event(Duration::from_millis(500)).unwrap() {
            if let Event::Engine { .. } = e {
                samples += 1;
            }
        }
        let elapsed = t.elapsed().as_secs_f64();
        let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
            panic!("the session must be listed")
        };
        (
            list[0].frames_in,
            list[0].frames_out,
            list[0].dropped,
            samples,
            elapsed,
        )
    }

    let src = tmp("back-pressure.take");
    write_take(&src, 30);
    let build = if cfg!(debug_assertions) {
        "debug (debug_assertions on)"
    } else {
        "release (debug_assertions off)"
    };
    println!("DMN-15 back-pressure, {build}; a 30-frame Take into a Live session at 60 Hz");
    println!(
        "  realtime=false floods the pipeline as fast as the Take reads, so most source frames"
    );
    println!(
        "  are dropped either way; realtime=true delivers them at the Take's own 30 Hz, which is"
    );
    println!("  the per-frame budget the exclusion is actually about.");
    for realtime in [false, true] {
        println!("  realtime = {realtime}:");
        for (what, step) in [("shipped (step off)", false), ("step on", true)] {
            let (frames_in, frames_out, dropped, samples, elapsed) = run(step, realtime, &src);
            println!(
                "    {what:<18} frames_in {frames_in:3}  frames_out {frames_out:3}  dropped {dropped:3}  engine samples {samples:4}  {elapsed:6.3} s"
            );
        }
    }
    let _ = std::fs::remove_file(&src);
}
