//! End-to-end tests over real sockets.

use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::protocol::{
    ClientMessage, Command, Event, JobOutcome, RefusalKind, Reply, ServerMessage, SessionOptions,
    SessionState, SourceSpec, StreamKind, Style,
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
        });
    });
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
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
            engine_rate_hz: None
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
