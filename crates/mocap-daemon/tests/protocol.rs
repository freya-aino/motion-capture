//! End-to-end tests over real sockets.

use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::protocol::{
    ARMATURE_SCHEMA, AlignRequest, AlignSimulator, ArmatureBone, BodyShape, ClientMessage, Command,
    Event, JobOutcome, JointGroup, RefusalKind, Reply, ServerMessage, SessionId, SessionInfo,
    SessionOptions, SessionState, SourceSpec, StreamKind, Style, TargetArmature, TargetCharacter,
    TargetProportions, TrackBody, capability,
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
///
/// The failure says which of the two silences it found — nothing at all, or a stream that
/// stopped after n events — because a thread that was never scheduled and a job that died
/// mid-flight used to report in the same words (`DMN-18`). A caller whose test has nothing to
/// watch between its request and the end cannot use this at all, because its silence budget is
/// then a wall-clock budget on the whole job: `take_replay_is_recorded_identically` waits on the
/// session's own counters through [`wait_until_accounted`] instead.
fn wait_for<T>(c: &mut Client, idle: Duration, mut f: impl FnMut(Event) -> Option<T>) -> T {
    let start = Instant::now();
    let mut last = Instant::now();
    let mut seen = 0usize;
    loop {
        if let Some(e) = c.next_event(Duration::from_millis(50)).unwrap() {
            seen += 1;
            last = Instant::now();
            if let Some(v) = f(e) {
                return v;
            }
        } else if last.elapsed() >= idle {
            let waited = start.elapsed();
            assert!(
                seen > 0,
                "no event at all for {idle:?} ({waited:?} in all): the daemon never started \
                 sending, so nothing here has run"
            );
            panic!(
                "{seen} event(s) and then {idle:?} of silence ({waited:?} in all): the stream \
                 stopped before the event this test waits for"
            );
        }
    }
}

/// Polls a session until it has accounted for `frames` frames and stopped capturing.
///
/// The budget is on the session's counters *not moving*, never on how long the work takes
/// (`DMN-18`): a loaded machine needs longer for the same 40 frames, and the failure names the
/// count and state it stopped at, so a stalled pipeline does not read like a slow one.
fn wait_until_accounted(
    c: &mut Client,
    session: SessionId,
    frames: u64,
    stall: Duration,
) -> SessionInfo {
    let mut last_change = Instant::now();
    let mut progress = (0, 0);
    loop {
        let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
            panic!()
        };
        let info = list
            .into_iter()
            .find(|s| s.session == session)
            .expect("the session is listed");
        if info.frames_out + info.dropped >= frames && info.state != SessionState::Capturing {
            return info;
        }
        let now = (info.frames_in, info.frames_out + info.dropped);
        if now != progress {
            progress = now;
            last_change = Instant::now();
        }
        assert!(
            last_change.elapsed() < stall,
            "the session stopped at {} in, {} out, {} dropped of {frames} (state {:?})",
            info.frames_in,
            info.frames_out,
            info.dropped,
            info.state
        );
        std::thread::sleep(Duration::from_millis(20));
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
    assert_eq!(
        kinds,
        ["ExpectedHello", "IncompatibleVersion", "Undecodable"]
    );
}

/// `DMN-16`: a hand-written client misspells a `StreamKind` — `"poses"` for `"Poses"` — and gets
/// an answer instead of a dropped connection.
///
/// The bad message is built by encoding the *real* one and changing the one byte a case error
/// changes: CBOR writes a unit variant as its bare name, so the frame stays well-formed and the
/// length prefix is still right, which is exactly the shape of a typo in a hand-written codec.
/// The second half is the half that matters — the next command on the same connection is
/// answered normally, so the refusal cost one message and not the session.
#[test]
fn a_misspelled_variant_is_refused_and_the_connection_survives() {
    let d = start(|_| {});
    let mut s = std::net::TcpStream::connect(d.tcp_addr.unwrap()).unwrap();
    wire::write_message(
        &mut s,
        &ClientMessage::Hello {
            protocol: mocap_core::protocol::PROTOCOL_VERSION,
            client: "hand-written".into(),
        },
    )
    .unwrap();
    assert!(matches!(
        wire::read_message::<_, ServerMessage>(&mut s).unwrap(),
        Some(ServerMessage::Welcome { .. })
    ));

    let mut body = wire::encode(&ClientMessage::Request {
        id: 7,
        command: Command::Subscribe {
            session: 1,
            streams: vec![StreamKind::Poses],
        },
    })
    .unwrap();
    let at = body
        .windows(5)
        .position(|w| w == b"Poses")
        .expect("the variant name is in the encoding");
    body[at] = b'p';
    let expected = wire::decode::<ClientMessage>(&body)
        .expect_err("the misspelling must not decode")
        .to_string();
    wire::write_raw(&mut s, &body).unwrap();
    match wire::read_message::<_, ServerMessage>(&mut s).unwrap() {
        // No `Response`, because there is no id to answer with: id 7 is inside the bytes that
        // did not decode. The reason carries the decoder's own error — compared against this
        // build's decoder rather than against wording — and the length, which is how a client
        // works out which of its sends was refused.
        Some(ServerMessage::Refused { kind, reason }) => {
            assert_eq!(kind, RefusalKind::Undecodable);
            assert!(reason.contains(&expected), "{reason}");
            assert!(reason.contains(&body.len().to_string()), "{reason}");
        }
        other => panic!("{other:?}"),
    }

    // The connection survived, and the framing is still aligned: the next request is answered.
    wire::write_message(
        &mut s,
        &ClientMessage::Request {
            id: 8,
            command: Command::Status,
        },
    )
    .unwrap();
    match wire::read_message::<_, ServerMessage>(&mut s).unwrap() {
        Some(ServerMessage::Response { id: 8, result }) => {
            assert!(matches!(result, Ok(Reply::Status(_))), "{result:?}");
        }
        other => panic!("{other:?}"),
    }
    d.shutdown();
}

/// The same refusal before the handshake: a `Hello` that does not decode is a spelling mistake a
/// hand-written client makes on its very first message, and it earns the same diagnosis. The
/// connection does close here — nothing has been negotiated — but the client is told why.
#[test]
fn an_undecodable_first_message_is_refused_rather_than_dropped() {
    let d = start(|_| {});
    let mut s = std::net::TcpStream::connect(d.tcp_addr.unwrap()).unwrap();
    // Well-framed bytes that are not any `ClientMessage`: a bare string where a variant was due.
    wire::write_message(&mut s, &"Helo").unwrap();
    match wire::read_message::<_, ServerMessage>(&mut s).unwrap() {
        Some(ServerMessage::Refused { kind, reason }) => {
            assert_eq!(kind, RefusalKind::Undecodable);
            assert!(!reason.is_empty());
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
            target: None,
            align: None,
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
    // Five seconds of *silence*, not five seconds in all (`DMN-18`): a loaded machine delivers
    // the same ten poses more slowly. And since Live may legitimately drop, the failure asks
    // the session which happened rather than reporting a short count as a stalled pipeline.
    let mut last = Instant::now();
    while poses.len() < 10 {
        match c.next_event(Duration::from_millis(50)).unwrap() {
            Some(e) => {
                last = Instant::now();
                match e {
                    Event::Pose { frame, .. } => poses.push(frame),
                    Event::Engine { .. } => engine += 1,
                    Event::Frame { frame, .. } => {
                        assert_eq!(frame.mode(), Some(Mode::Live));
                        assert!(frame.latency_ms().is_some());
                        frames += 1;
                    }
                    _ => {}
                }
            }
            None if last.elapsed() >= Duration::from_secs(5) => {
                let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
                    panic!()
                };
                let s = &list[0];
                panic!(
                    "{} of 10 poses, then 5 s of silence; the session reports {} in, {} out, \
                     {} dropped",
                    poses.len(),
                    s.frames_in,
                    s.frames_out,
                    s.dropped
                );
            }
            None => {}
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
    // What this test asserts is the recording path, which sits *upstream* of the mapper: the
    // session writes each Perception Stream frame to the Take before it maps it. Running the
    // real canonical solve 40 times for poses nothing here looks at is what made the test
    // sensitive to how much CPU the session thread got — under deliberate starvation the
    // pipeline produced 0 of 40 frames in 10 s, and no deadline can tell that from a stall
    // (`DMN-18`). With a mapper that produces no poses, a frame costs microseconds, so the
    // stall budget below really does bound stalling. The default stages are exercised by the
    // tests that assert poses: `pushed_frames_become_poses_and_engine_output`,
    // `a_live_session_records_an_engine_clip` and `tests/causality.rs`.
    let d = start(|c| {
        c.stages = Arc::new(|_, _| Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(Slow(Duration::ZERO)),
            retarget: Box::new(Identity),
            engine: Box::new(mocap_daemon::pipeline::EngineResampler::new(60.0)),
        });
    });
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
            align: None,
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
    // The session's counters are the liveness signal (`DMN-18`), because its events are not
    // one: it subscribes to no stream, so between `StartCapture` and the `Finished` it is
    // waiting for there is nothing for an event wait to see, and a 10 s budget on silence was
    // therefore a 10 s budget on the whole replay. The counters move per frame, so a loaded
    // machine is merely slow here, and only a replay that has actually stopped fails. It is
    // also the stronger wait: all 40 frames are through the pipeline and in the writer before
    // the recording is stopped, so the count below is exact rather than dependent on
    // `Session::stop_recording`'s own 5 s drain catching up.
    let info = wait_until_accounted(&mut c, session, 40, Duration::from_secs(10));
    assert_eq!(
        (info.state, info.frames_out, info.dropped),
        (SessionState::Finished, 40, 0),
        "Transfer never drops"
    );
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
            // No reduction asked for, which is the dense stream and what every client that
            // predates the field sends. The reduced bake is the test below.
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

/// `ADD-3` over a real socket: the capability, the key set, and the order they arrive in.
///
/// The ordering is the part only an end-to-end test can speak for, because it is a property of
/// one connection's byte stream rather than of the job: a client allocates its curves from
/// `Event::BakeKeys`, so the event has to be *read* before the first `Event::Pose`, not merely
/// sent before it. Asserted by consuming the stream and refusing a pose until the keys have
/// landed.
///
/// `write_take` turns one joint at a constant rate and holds the rest, so the reduction has a
/// known shape: a constant-rate rotation is what a slerp chord reproduces exactly, and so is a
/// hold, which is why 30 frames come back as a handful of keys: **168 keys against 1680 dense
/// ones**, a tenth, measured here. The assertion is a bound rather than that figure, because it
/// is the canonical solver's output on this fixture and not the fixture's own.
#[test]
fn a_reduced_bake_sends_its_key_set_over_the_socket() {
    let src = tmp("reduced-src.take");
    write_take(&src, 30);
    let d = start(|_| {});
    let mut c = connect(&d);
    assert!(
        c.capabilities.iter().any(|s| s == capability::BAKE_REDUCE),
        "{:?}",
        c.capabilities
    );
    let Reply::JobStarted { job } = c
        .request(Command::Bake {
            take: src.display().to_string(),
            start: None,
            end: None,
            step: 1,
            reduce: Some(mocap_core::clip::ReduceOptions::default()),
        })
        .unwrap()
    else {
        panic!()
    };
    let mut keys: Option<Vec<(mocap_core::clip::Curve, Vec<u64>)>> = None;
    let mut baked = vec![];
    let outcome = wait_for(&mut c, Duration::from_secs(60), |e| match e {
        Event::BakeKeys { job: j, keys: k } if j == job => {
            assert!(keys.is_none(), "one key set per job");
            assert!(baked.is_empty(), "the key set arrived after the poses did");
            keys = Some(k);
            None
        }
        Event::Pose { source, frame } if source == job => {
            assert!(keys.is_some(), "a pose arrived before the key set");
            baked.push(frame.frame_index);
            None
        }
        Event::JobFinished { job: j, outcome } if j == job => Some(outcome),
        _ => None,
    });
    assert_eq!(
        outcome,
        JobOutcome::Completed {
            frames: 30,
            output: None
        }
    );
    // The stream itself is unchanged: a reduced bake is a dense bake plus a key set, so a
    // client that ignores the event still receives every frame it asked for.
    assert_eq!(baked, (0..30).collect::<Vec<u64>>());
    let keys = keys.expect("a reduced bake sends its key set");
    let rig = Rig::canonical();
    assert_eq!(keys.len(), 1 + rig.len(), "one entry per curve of the clip");
    let total: usize = keys.iter().map(|(_, f)| f.len()).sum();
    let dense = keys.len() * baked.len();
    assert!(
        total * 4 < dense,
        "{total} keys against {dense} dense ones is not a reduction"
    );
    // Every key names a frame the client was actually sent, in the take's own numbering, and
    // the ends are always keys — both of which a client's curve allocation depends on.
    for (curve, frames) in &keys {
        assert!(
            frames.iter().all(|f| baked.contains(f)),
            "{curve:?}: {frames:?} names a frame this bake never delivered"
        );
        assert_eq!(frames.first(), Some(&0), "{curve:?}");
        assert_eq!(frames.last(), Some(&29), "{curve:?}");
    }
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

/// A mapper that produces no poses, after sleeping: `Slow(Duration::ZERO)` is the cheapest
/// pipeline a session can be given, which is what a test of the *recording* path wants.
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
            align: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    for i in 0..30 {
        c.push_frame(session, frame(&rig, i, 0.0)).unwrap();
    }
    // Wait until the pipeline is idle. The budget is on the counters *not moving* rather than
    // on the whole wait (`DMN-18`): a loaded machine takes longer to account for the same 30
    // frames, and a wall-clock deadline turned that into a short count — a wrong answer to the
    // back-pressure question, reported as if the policy had dropped frames it never saw.
    let mut last_change = Instant::now();
    let mut accounted = 0;
    loop {
        let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
            panic!()
        };
        let s = &list[0];
        if s.frames_out + s.dropped >= 30 {
            d.shutdown();
            return (s.frames_out, s.dropped);
        }
        if s.frames_out + s.dropped != accounted {
            accounted = s.frames_out + s.dropped;
            last_change = Instant::now();
        }
        assert!(
            last_change.elapsed() < Duration::from_secs(10),
            "the pipeline stopped at {accounted} of 30 frames ({} out, {} dropped)",
            s.frames_out,
            s.dropped
        );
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
            align: None,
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
            target: None,
            align: None,
        }))
        .is_err()
    );
    let mut i = 0;
    let status = loop {
        c.push_frame(session, frame(&rig, i, 0.0)).unwrap();
        i += 1;
        if let Some(Event::Governor { status, .. }) =
            c.next_event(Duration::from_millis(30)).unwrap()
        {
            break status;
        }
        // Bounded by the work this loop does, not by the clock (`DMN-18`): each turn pushes a
        // frame and waits 30 ms for an answer, so on a loaded machine the governor's report is
        // late in frames too. The count is what the failure names.
        assert!(i < 2000, "no governor report after {i} pushed frames");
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
    // No clock here either (`DMN-18`): `wait` joins the listener threads, so it returns when the
    // daemon has actually stopped rather than when a deadline says it should have — and it is
    // the stronger assertion, since the flag alone does not say the listeners are gone. A daemon
    // that ignored the request hangs here with a backtrace that names the thread, instead of
    // being reported as a daemon that did not shut down.
    d.wait();
    assert!(!path.exists(), "the socket is removed on shutdown");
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
            align: None,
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
            target: Some(character.into()),
            align: None,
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
            target: Some(character.into()),
            align: None,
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
    // `CORE-12`: the rest geometry, joint for joint, against the rig the daemon actually holds.
    assert!(description.has_rest_geometry());
    for (i, j) in description.joints.iter().enumerate() {
        let rest = j.rest.expect("geometry per joint");
        assert_eq!(rest.head, rig.joints[i].rest_head, "{}", j.name);
        assert_eq!(rest.parent, rig.joints[i].parent, "{}", j.name);
        assert!(
            (rest.length() - rig.joints[i].length).abs() < 1e-6,
            "{}: {} vs {}",
            j.name,
            rest.length(),
            rig.joints[i].length
        );
        assert!(
            rest.parent.is_none_or(|p| p < i),
            "{}: a parent index is inside the described list and precedes its child",
            j.name
        );
    }
    assert_eq!(
        description.joints[0].rest.unwrap().parent,
        None,
        "the root names no parent"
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

/// `CORE-12`'s point, done: a client computes a **proportion fit** from two `Reply::Rig`
/// descriptions and nothing else — no copy of the Canonical Rig, no rest-pose file, no bone
/// name it knew in advance.
///
/// The character is the canonical rig with its leg group at `1.25` and every bone renamed. The
/// fit is the ratio of the summed leg-chain lengths, read from the two descriptions' geometry,
/// and it recovers 1.25 — which is the measurement `ADD-2` could not take at all, because the
/// reply carried names and groups and no geometry. The renaming is part of the test: a fit that
/// needed the canonical names would be a mirror of the rig, which is what this item refuses.
#[test]
fn a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else() {
    let d = start(|_| {});
    let mut c = connect(&d);

    // Leg-chain length from a description alone: the `leg` group's bones, measured head to tail.
    let leg_chain = |rig: &mocap_core::protocol::RigDescription| -> f32 {
        rig.joints
            .iter()
            .filter(|j| j.group == JointGroup::Leg)
            .map(|j| j.rest.expect("geometry per joint").length())
            .sum()
    };

    let Reply::Rig(canonical) = c
        .request(Command::DescribeRig {
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            session: None,
        })
        .unwrap()
    else {
        panic!()
    };

    let character = TargetCharacter {
        proportions: TargetProportions {
            scale: 1.0,
            group: [(JointGroup::Leg, 1.25)].into_iter().collect(),
        },
        names: [
            ("thigh_l".to_string(), "UpperLeg.L".to_string()),
            ("shin_l".to_string(), "LowerLeg.L".to_string()),
        ]
        .into_iter()
        .collect(),
        ..TargetCharacter::new("longshanks")
    };
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(character.into()),
            align: None,
        }))
        .unwrap()
    else {
        panic!()
    };
    let Reply::Rig(theirs) = c
        .request(Command::DescribeRig {
            skeleton_id: "longshanks".into(),
            session: Some(session),
        })
        .unwrap()
    else {
        panic!()
    };

    assert!(canonical.has_rest_geometry() && theirs.has_rest_geometry());
    let (ours, their_legs) = (leg_chain(&canonical), leg_chain(&theirs));
    assert!(ours > 0.0, "the canonical leg chain has a length");
    let fit = their_legs / ours;
    assert!(
        (fit - 1.25).abs() < 1e-4,
        "the fit the geometry makes possible: {fit} (legs {their_legs} m against {ours} m)"
    );

    // And the chain is walkable by index rather than by name, which is why `parent` travels:
    // the character renamed both leg bones and the fit above never read a name.
    let shin = theirs
        .joints
        .iter()
        .position(|j| j.name == "LowerLeg.L")
        .expect("the renamed shin");
    let parent = theirs.joints[shin].rest.unwrap().parent.expect("a parent");
    assert_eq!(theirs.joints[parent].name, "UpperLeg.L");
    assert_eq!(theirs.joints[parent].group, JointGroup::Leg);
    // Head to tail, the two bones meet: the knee is one point, so a chain length is a sum.
    let (thigh, shin) = (
        theirs.joints[parent].rest.unwrap(),
        theirs.joints[shin].rest.unwrap(),
    );
    let gap = mocap_core::math::length(mocap_core::math::sub(shin.head, thigh.tail));
    assert!(gap < 1e-5, "the knee is one point, {gap} m apart");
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
            target: Some(character.into()),
            align: None,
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
    // `CORE-12` on the 53-joint profile: the geometry is as long as the list, and every parent
    // index is an index into *this* list. An absent bone is not a hole — the character's rig
    // reparented the toes' children before the description was built — so the ankles are the
    // last of the foot chain and nothing points past the end.
    assert!(described.has_rest_geometry());
    for (i, j) in described.joints.iter().enumerate() {
        let rest = j.rest.expect("geometry per joint");
        assert!(
            rest.parent.is_none_or(|p| p < i),
            "{}: parent {:?} is not inside the 53",
            j.name,
            rest.parent
        );
        assert!(rest.length() > 0.0 || j.name.contains("toe"), "{}", j.name);
    }
    assert_eq!(
        described.joints[0].rest.unwrap().parent,
        None,
        "the root names no parent"
    );
    // The measurement a fit is for: the character is the canonical rig renamed, so its hip
    // height is the canonical rig's and the geometry is in metres, not in some rig unit.
    let canonical = Rig::canonical();
    assert!(
        (described.joints[0].rest.unwrap().head[1] - canonical.joints[0].rest_head[1]).abs() < 1e-6,
        "{:?}",
        described.joints[0].rest
    );

    // A session that named no character describes the daemon's rig, by either spelling, so the
    // field changes whose skeleton is described and nothing else.
    let Reply::SessionCreated { session: plain } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
            align: None,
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
/// The step-on side is the **shipped** option, `stages::stages_reapplying_ik` at
/// `MAX_REAPPLY_IK_SOURCE_HZ` (`DMN-15`), which is exactly the Take's own rate: the figures below
/// are the ones a session that asks for the step would get, not a factory assembled in a test.
/// It still changes nothing by default — `session_post_options` leaves the step off.
///
/// `cargo test --release -p mocap-daemon --test protocol -- --ignored --nocapture back_pressure`
#[test]
#[ignore = "measurement; run with --release --ignored --nocapture"]
fn post_back_pressure_with_the_ik_re_apply() {
    use mocap_daemon::stages::{MAX_REAPPLY_IK_SOURCE_HZ, stages_reapplying_ik};

    fn run(step: bool, realtime: bool, src: &std::path::Path) -> (u64, u64, u64, usize, f64) {
        let d = start(|c| {
            if !step {
                return;
            }
            // The Take is written at 30 Hz, which is the bound, so this is the option honoured
            // rather than refused.
            c.stages = stages_reapplying_ik(MAX_REAPPLY_IK_SOURCE_HZ)
                .expect("30 Hz is at the bound the option carries");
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
                align: None,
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

// -----------------------------------------------------------------------------------------
// `CORE-13`: a session is handed an armature, inline
// -----------------------------------------------------------------------------------------

/// The Mixamo name of every canonical bone that has one. A copy of the table `mocap-cli`'s
/// `target::tests::mixamo_names` writes, because that one is private to its test module and
/// `mocap-cli` is not this crate's to change; the point of the copy is that the hierarchy
/// asserted here is *the same hierarchy* `mocap bake --target` bakes, bone for bone and name
/// for name. Spelled out rather than derived, so a change to the canonical bone list fails here
/// instead of silently renaming nothing.
fn mixamo_names() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = [
        ("pelvis", "Hips"),
        ("spine", "Spine"),
        ("chest", "Spine1"),
        ("neck", "Neck"),
        ("head", "Head"),
        ("jaw", "JawRoot"),
    ]
    .iter()
    .map(|(c, t)| (c.to_string(), t.to_string()))
    .collect();
    for (suffix, side) in [("_l", "Left"), ("_r", "Right")] {
        for (base, mixamo) in [
            ("eye", "Eye"),
            ("clavicle", "Shoulder"),
            ("upper_arm", "Arm"),
            ("forearm", "ForeArm"),
            ("hand", "Hand"),
            ("thigh", "UpLeg"),
            ("shin", "Leg"),
            ("foot", "Foot"),
        ] {
            out.push((format!("{base}{suffix}"), format!("{side}{mixamo}")));
        }
        for digit in ["thumb", "index", "middle", "ring", "pinky"] {
            for i in 1..=3 {
                let mut c = digit.chars();
                let cap = c
                    .next()
                    .map(|f| f.to_uppercase().to_string())
                    .unwrap_or_default()
                    + c.as_str();
                out.push((
                    format!("{digit}_{i}{suffix}"),
                    format!("{side}Hand{cap}{i}"),
                ));
            }
        }
    }
    out.into_iter()
        .map(|(c, t)| (c, format!("mixamorig:{t}")))
        .collect()
}

/// A **foreign armature** as a client would send it: the hierarchy of a canonical BVH export
/// with every joint renamed, Mixamo where Mixamo has a name for it and `vendor_` otherwise, so
/// nothing matches by canonical spelling.
fn foreign_bvh() -> String {
    let rig = Rig::canonical();
    let text = mocap_io::bvh::export(&rig, &[mocap_rig::rest_pose(&rig)], 1.0 / 30.0);
    let names: std::collections::BTreeMap<String, String> = mixamo_names().into_iter().collect();
    text.lines()
        .map(|l| {
            let t = l.trim_start();
            let Some((kw, name)) = t
                .split_once(' ')
                .filter(|(k, _)| *k == "ROOT" || *k == "JOINT")
            else {
                return l.to_string();
            };
            let indent = &l[..l.len() - t.len()];
            let renamed = names
                .get(name)
                .cloned()
                .unwrap_or_else(|| format!("vendor_{name}"));
            format!("{indent}{kw} {renamed}")
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// [`foreign_bvh`] imported with `mocap-io` and handed to the protocol type: exactly the route
/// `mocap bake --target foo.bvh` takes, up to the point where the CLI has a file and a client
/// has a socket.
///
/// The conversion is field for field, which is the join `CORE-13` put in the daemon
/// (`stages::armature_target`) read backwards — a client does this half, and the two halves
/// have to be the same six fields or the character does not survive the trip.
fn imported_armature(name: &str) -> TargetArmature {
    let canonical = Rig::canonical();
    let bvh = mocap_io::bvh::Bvh::parse(&foreign_bvh()).expect("the export parses");
    let a = mocap_io::bvh::armature(
        &canonical,
        &bvh,
        &mocap_io::bvh::ArmatureOptions {
            name: name.into(),
            unit_scale: None,
            z_up: false,
        },
    )
    .expect("the hierarchy imports");
    TargetArmature {
        bones: a
            .bones
            .iter()
            .map(|b| ArmatureBone {
                name: b.name.clone(),
                parent: b.parent,
                rest_head: b.rest_head,
                rest_rotation: b.rest_rotation,
                length: b.length,
                like: b.like.clone(),
            })
            .collect(),
        ..TargetArmature::new(name, a.source.clone())
    }
}

/// `CORE-13`'s acceptance criterion in full, over a real socket: a session is handed an
/// **armature** — inline, on the wire — and drives it, on the same imported Mixamo hierarchy
/// `mocap bake --target` bakes.
///
/// Nothing in this test builds a `Rig` or a `TargetRig`: the armature travels as the message and
/// the daemon joins it to `mocap-rig` (`stages::armature_target`). What it then asserts is that
/// the character is the armature's and not the Canonical Rig's — the handshake advertises the
/// capability the form is gated on, the listing names the character, the poses carry its skeleton
/// id, and `DescribeRig` on the session answers with the armature's own 55 Mixamo-named joints,
/// which is the one reply a client has no other way to obtain for a character the daemon has
/// never seen (`CORE-11`).
#[test]
fn a_client_can_create_a_session_that_names_an_inline_armature() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    assert!(
        c.capabilities
            .iter()
            .any(|s| s == capability::SESSION_ARMATURE),
        "the form is gated on this name, so it must be advertised: {:?}",
        c.capabilities
    );
    let armature = imported_armature("foreign_rig");
    assert_eq!(armature.bones.len(), 55, "the hierarchy the CLI bakes");
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
            target: Some(armature.into()),
            align: None,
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
        Some("foreign_rig"),
        "the listing must name the character the session was given"
    );

    // The joints the session's poses are in: the armature's own, under its own names.
    let Reply::Rig(desc) = c
        .request(Command::DescribeRig {
            skeleton_id: "foreign_rig".into(),
            session: Some(session),
        })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(desc.joints.len(), 55);
    assert_eq!(
        desc.joints[0].name, "mixamorig:Hips",
        "{:?}",
        desc.joints[0]
    );
    assert!(
        desc.joints.iter().all(|j| j.name != "pelvis"),
        "it is not the canonical rig"
    );
    assert!(
        desc.joints
            .iter()
            .any(|j| j.name == "mixamorig:LeftHandThumb1"),
        "the fingers are the armature's too"
    );
    // `CORE-12`'s geometry, from a rig that was imported rather than loaded: a client can fit
    // against an armature it sent, which is the same answer it gets for the daemon's own rig.
    assert!(desc.has_rest_geometry());
    let root = desc.joints[0].rest.as_ref().expect("the root's geometry");
    assert_eq!(root.parent, None);
    assert!(root.length() > 0.0);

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
    let pose = wait_for(&mut c, Duration::from_secs(5), |e| match e {
        Event::Pose { frame, .. } => Some(frame),
        _ => None,
    });
    assert_eq!(
        pose.skeleton_id, "foreign_rig",
        "the poses must name the imported character's skeleton"
    );
    assert_eq!(
        pose.pose.rotations.len(),
        55,
        "and carry a rotation per imported bone"
    );
    d.shutdown();
}

/// An imported armature gets **no easier a ride** than a description: a character missing a bone
/// the retarget requires is refused when the session is created, with `mocap-retarget`'s
/// conformance report as the reason, and no session is left behind.
///
/// **Renaming the bone is not enough to make it missing**, which is worth recording: an armature
/// whose left forearm is called `unmatchable_segment` still conforms, because `automap` places
/// that chain structurally rather than by spelling alone. So the bone is *deleted* — with its
/// children reparented and every index after it renumbered, so the armature stays structurally
/// valid and the refusal is the conformance report's rather than `Rig::from_armature`'s, which
/// is asserted separately below.
#[test]
fn a_session_naming_a_non_conformant_armature_is_refused_with_the_report() {
    let d = start(|_| {});
    let mut c = connect(&d);
    let mut armature = imported_armature("broken_rig");
    let i = armature
        .bones
        .iter()
        .position(|b| b.name == "mixamorig:LeftForeArm")
        .expect("the fixture has a left forearm");
    let parent = armature.bones[i].parent;
    armature.bones.remove(i);
    for b in armature.bones.iter_mut() {
        b.parent = match b.parent {
            Some(p) if p == i => parent,
            Some(p) if p > i => Some(p - 1),
            p => p,
        };
    }
    assert_eq!(armature.bones.len(), 54);
    let err = c
        .request(Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(armature.into()),
            align: None,
        }))
        .expect_err("an armature missing a required bone cannot be driven");
    let message = err.to_string();
    assert!(message.contains("not conformant"), "{message}");
    assert!(message.contains("forearm_l"), "{message}");
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert!(list.is_empty(), "{list:?}");
    d.shutdown();
}

/// The structural refusals are `Rig::from_armature`'s and reach the client as themselves
/// (`IO-6`), and the schema refusal is this field's own: an armature a build cannot read is
/// refused whole rather than half-imported, the way a description's schema is.
#[test]
fn an_armature_the_daemon_cannot_build_is_refused_naming_what_is_wrong() {
    let d = start(|_| {});
    let mut c = connect(&d);
    let create = |a: TargetArmature| {
        Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: Some(a.into()),
            align: None,
        })
    };

    let future = TargetArmature {
        schema: ARMATURE_SCHEMA + 1,
        ..imported_armature("from_the_future")
    };
    let err = c.request(create(future)).expect_err("an unread schema");
    assert!(err.to_string().contains("schema"), "{err}");

    let mut two_roots = imported_armature("two_roots");
    two_roots.bones[1].parent = None;
    let err = c.request(create(two_roots)).expect_err("a second root");
    assert!(err.to_string().contains("second root"), "{err}");

    let err = c
        .request(create(TargetArmature::new("empty", "nothing")))
        .expect_err("an armature with no bones");
    assert!(err.to_string().contains("no bones"), "{err}");

    // Every one of them refused *before* anything was inserted.
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert!(list.is_empty(), "{list:?}");
    d.shutdown();
}

/// What an inline armature costs on the wire, recorded so that reopening the "path, or inline"
/// question is a measurement and not an opinion (SPEC.md, `CORE-13`).
///
/// The fixture is the imported 55-bone Mixamo hierarchy above — the expensive realistic end for
/// a humanoid, with a `mixamorig:`-prefixed name and a canonical `like` hint per bone. The test
/// asserts the **byte count**, which is a property of the encoding and the fixture alone; it is
/// the same discipline `mocap-core`'s `encoding_cost_of_the_reference_frame_is_recorded` applies
/// to a frame, and the comparison against that 10 399-byte frame is the whole argument: an
/// armature is sent **once per session**, a frame 60 times a second.
#[test]
fn encoding_cost_of_an_inline_armature_is_recorded() {
    let armature = imported_armature("foreign_rig");
    assert_eq!(armature.bones.len(), 55);
    let alone = wire::encode(&armature).unwrap().len();
    let request = wire::encode(&ClientMessage::Request {
        id: 1,
        command: Command::CreateSession(SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
            target: Some(armature.into()),
            align: None,
        }),
    })
    .unwrap()
    .len();
    println!("inline armature: {alone} bytes, in a CreateSession: {request} bytes");
    assert_eq!(alone, 6709, "the armature's own CBOR body");
    assert_eq!(request, 6800, "and the message that carries it");
}

// --------------------------------------------------------------------------------------------
// `DMN-21`: a session asks for physics alignment and reads what it measured
// --------------------------------------------------------------------------------------------

fn aligned(simulator: AlignSimulator) -> Option<AlignRequest> {
    Some(AlignRequest { simulator })
}

fn options_aligned(align: Option<AlignRequest>) -> SessionOptions {
    SessionOptions {
        mode: Mode::Transfer,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: None,
        target: None,
        align,
    }
}

fn listed(c: &mut Client, session: SessionId) -> SessionInfo {
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    list.into_iter()
        .find(|s| s.session == session)
        .expect("the session is listed")
}

/// A pelvis that floats 0.3 m after the first frame: a reference the body can follow only with
/// its whole weight held up, so the figure a client reads is unmistakable.
fn floating_frame(rig: &Rig, i: u64) -> Frame {
    let mut p = mocap_rig::rest_pose(rig);
    if i > 0 {
        p.root_position[1] += 0.3;
    }
    let mut f = Frame::new("push", i, i as f64 / 30.0);
    let mut s = Subject::new(1);
    s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
    f.subjects.push(s);
    f
}

/// The criterion end to end, over a socket: the client sees the capability, asks for
/// alignment, reads back that the session aligns, and receives one assist per frame for its
/// track — after the frame's pose, in order, with the figure that says the body was held up.
#[test]
fn a_client_asks_for_alignment_and_reads_each_tracks_assist() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    assert!(
        c.capabilities
            .iter()
            .any(|n| n == capability::SESSION_ALIGN),
        "{:?}",
        c.capabilities
    );
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(aligned(
            AlignSimulator::Kinematic,
        ))))
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(
        listed(&mut c, session).align,
        Some(AlignSimulator::Kinematic)
    );
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses, StreamKind::Assist],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    // Two seconds: the root's 2 Hz pull has settled well before the last frame.
    const N: u64 = 60;
    for i in 0..N {
        c.push_frame(session, floating_frame(&rig, i)).unwrap();
    }
    let (mut assists, mut posed) = (vec![], vec![]);
    wait_for(&mut c, Duration::from_secs(5), |e| {
        match e {
            Event::Pose { frame, .. } => posed.push(frame.frame_index),
            Event::Assist { session: s, assist } => {
                assert_eq!(s, session);
                assert!(
                    posed.contains(&assist.frame_index),
                    "the assist for frame {} came before its pose",
                    assist.frame_index
                );
                assists.push(assist);
            }
            _ => {}
        }
        (assists.len() as u64 == N).then_some(())
    });
    let indices: Vec<u64> = assists.iter().map(|a| a.frame_index).collect();
    assert_eq!(
        indices,
        (0..N).collect::<Vec<_>>(),
        "one per frame, in order"
    );
    assert!(assists.iter().all(|a| a.track_id == 1));
    assert!(assists[0].reset, "the track's first frame starts the body");
    let held = &assists[N as usize - 1];
    assert!((held.assist_force - 1.0).abs() < 1e-3, "{held:?}");
    assert!(
        !held.reset && !held.diverged && held.root_error < 0.07,
        "{held:?}"
    );
    d.shutdown();
}

/// A session that does not ask is not aligned, says so, and sends no assist even to a
/// subscriber of the stream: the stream is the figures of an alignment, not a promise of one.
#[test]
fn a_session_that_does_not_ask_reports_no_alignment_and_sends_no_assist() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(None)))
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(listed(&mut c, session).align, None);
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses, StreamKind::Assist],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    for i in 0..6 {
        c.push_frame(session, floating_frame(&rig, i)).unwrap();
    }
    let mut poses = 0;
    wait_for(&mut c, Duration::from_secs(5), |e| {
        match e {
            Event::Pose { .. } => poses += 1,
            Event::Assist { assist, .. } => panic!("an unaligned session sent {assist:?}"),
            _ => {}
        }
        (poses == 6).then_some(())
    });
    d.shutdown();
}

/// A daemon given a default aligns the sessions that do not ask, and they say so; one that asks
/// for itself is still answered.
#[test]
fn a_daemon_default_aligns_a_session_that_does_not_ask() {
    let d = start(|c| c.align = aligned(AlignSimulator::Kinematic));
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(None)))
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(
        listed(&mut c, session).align,
        Some(AlignSimulator::Kinematic)
    );
    d.shutdown();
}

/// What a daemon cannot perform it refuses, when the session is created, and leaves nothing
/// behind: a simulator this build lacks, by name, and a request the daemon's own stage factory
/// would leave unmet — a session that reported alignment it did not perform would be a silent
/// zero.
#[test]
fn alignment_the_daemon_cannot_perform_is_refused() {
    let d = start(|c| {
        c.stages = Arc::new(|_, _| Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(Slow(Duration::ZERO)),
            retarget: Box::new(Identity),
            engine: Box::new(mocap_daemon::pipeline::EngineResampler::new(60.0)),
        });
    });
    let mut c = connect(&d);
    let err = c
        .request(Command::CreateSession(options_aligned(aligned(
            AlignSimulator::Kinematic,
        ))))
        .expect_err("these stages do not align")
        .to_string();
    assert!(err.contains("do not perform it"), "{err}");
    if !cfg!(feature = "rapier") {
        let err = c
            .request(Command::CreateSession(options_aligned(aligned(
                AlignSimulator::Rapier,
            ))))
            .expect_err("no solver in this build")
            .to_string();
        assert!(err.contains("align_rapier"), "{err}");
    }
    let Reply::Sessions(list) = c.request(Command::ListSessions).unwrap() else {
        panic!()
    };
    assert!(list.is_empty(), "{list:?}");
    d.shutdown();
}

/// `align_rapier` is advertised exactly when the build can honour it.
#[test]
fn the_solver_capability_is_advertised_exactly_when_built() {
    let d = start(|_| {});
    let mut c = connect(&d);
    let advertised = c.capabilities.iter().any(|n| n == capability::ALIGN_RAPIER);
    assert_eq!(advertised, cfg!(feature = "rapier"));
    let created = c.request(Command::CreateSession(options_aligned(aligned(
        AlignSimulator::Rapier,
    ))));
    assert_eq!(created.is_ok(), advertised, "{created:?}");
    if let Ok(Reply::SessionCreated { session }) = created {
        assert_eq!(listed(&mut c, session).align, Some(AlignSimulator::Rapier));
    }
    d.shutdown();
}

// --------------------------------------------------------------------------------------------
// `ADD-2`: the Physical Body a session's alignment simulates, as a stream
// --------------------------------------------------------------------------------------------

/// `(the body alone, the `ServerMessage` that carries it)` in bytes of CBOR, for the canonical
/// body at rest with no contacts: `encoding_cost_of_a_body_frame_is_recorded`.
const BODY_FRAME_BYTES: (usize, usize) = (3218, 3246);

/// The rest pose, standing where the rig stands, as frame `i` at 30 Hz.
fn standing_frame(rig: &Rig, i: u64) -> Frame {
    let mut f = Frame::new("push", i, i as f64 / 30.0);
    let mut s = Subject::new(1);
    s.body = Some(mocap_rig::canonical::observe(
        rig,
        &mocap_rig::rest_pose(rig),
        true,
    ));
    f.subjects.push(s);
    f
}

/// The lowest point of a body as the wire carries it: every shape and pad, in world space.
fn lowest_point(body: &TrackBody) -> f32 {
    let shapes = body.links.iter().map(|shape| match *shape {
        BodyShape::Capsule { a, b, radius } => a[1].min(b[1]) - radius,
        BodyShape::Sphere { centre, radius } => centre[1] - radius,
        BodyShape::Box {
            centre,
            rotation,
            half,
        } => {
            let mut low = f32::INFINITY;
            for sx in [-1.0, 1.0f32] {
                for sy in [-1.0, 1.0f32] {
                    for sz in [-1.0, 1.0f32] {
                        let corner = rotation.rotate([sx * half[0], sy * half[1], sz * half[2]]);
                        low = low.min(centre[1] + corner[1]);
                    }
                }
            }
            low
        }
    });
    let pads = body.pads.iter().map(|p| p.centre[1] - p.radius);
    shapes.chain(pads).fold(f32::INFINITY, f32::min)
}

/// A session that aligns, subscribed to its poses and its body.
fn body_session(c: &mut Client, simulator: AlignSimulator) -> SessionId {
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(aligned(simulator))))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses, StreamKind::Body],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    session
}

/// Every body the session sends for `frames`, in arrival order, each after its frame's pose.
fn bodies_of(c: &mut Client, session: SessionId, frames: u64) -> Vec<TrackBody> {
    let (mut bodies, mut posed) = (vec![], vec![]);
    wait_for(c, Duration::from_secs(5), |e| {
        match e {
            Event::Pose { frame, .. } => posed.push(frame.frame_index),
            Event::Body { session: s, body } => {
                assert_eq!(s, session);
                assert!(
                    posed.contains(&body.frame_index),
                    "the body for frame {} came before its pose",
                    body.frame_index
                );
                bodies.push(body);
            }
            _ => {}
        }
        (bodies.len() as u64 == frames).then_some(())
    });
    bodies
}

/// The criterion's first half, over a socket: the capability is advertised, and a subscriber of
/// the body stream on a session that aligns receives the body the simulation holds — one per
/// frame for its track, after the frame's pose, every link of `mocap-physics`' own body with
/// that link's own dimensions, standing on the ground on the frame that starts it and
/// following the reference up when the reference floats.
#[test]
fn a_subscriber_is_sent_the_body_alignment_simulates() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    assert!(
        c.capabilities.iter().any(|n| n == capability::BODY_STREAM),
        "{:?}",
        c.capabilities
    );
    let session = body_session(&mut c, AlignSimulator::Kinematic);
    const N: u64 = 60;
    for i in 0..N {
        c.push_frame(session, floating_frame(&rig, i)).unwrap();
    }
    let bodies = bodies_of(&mut c, session, N);
    let indices: Vec<u64> = bodies.iter().map(|b| b.frame_index).collect();
    assert_eq!(
        indices,
        (0..N).collect::<Vec<_>>(),
        "one per frame, in order"
    );
    assert!(bodies.iter().all(|b| b.track_id == 1));

    // The links are the simulated body's own, shape for shape: nothing here is a drawing of the
    // session's character.
    let physical = mocap_physics::align::body_for(&rig).unwrap();
    for b in &bodies {
        assert_eq!(b.links.len(), physical.links.len());
        for (sent, link) in b.links.iter().zip(&physical.links) {
            match (*sent, link.shape) {
                (
                    BodyShape::Capsule { a, b, radius },
                    mocap_physics::Shape::Capsule { radius: r, length },
                ) => {
                    assert_eq!(radius, r);
                    let span = mocap_core::math::length(mocap_core::math::sub(b, a));
                    assert!((span - length).abs() < 1e-4, "{span} against {length}");
                }
                (BodyShape::Box { half, .. }, mocap_physics::Shape::Box { half: h }) => {
                    assert_eq!(half, h)
                }
                (BodyShape::Sphere { radius, .. }, mocap_physics::Shape::Sphere { radius: r }) => {
                    assert_eq!(radius, r)
                }
                (sent, shape) => panic!("{sent:?} was sent for {shape:?}"),
            }
        }
        let pads: usize = physical.links.iter().map(|l| l.pads.len()).sum();
        assert_eq!(b.pads.len(), pads);
        assert!(
            b.pads
                .iter()
                .all(|p| !physical.links[p.link as usize].pads.is_empty())
        );
    }

    // Where the body is: grounded when the track starts, because alignment grounds the first
    // frame, and 0.3 m up once the reference floats there — with nothing touching the ground.
    let (first, last) = (&bodies[0], &bodies[N as usize - 1]);
    assert!(
        lowest_point(first).abs() < 1e-4,
        "the body starts {} m off the ground",
        lowest_point(first)
    );
    assert!(first.contacts.is_empty(), "nothing has been stepped yet");
    let lifted = lowest_point(last);
    assert!((0.23..0.37).contains(&lifted), "lowest point at {lifted} m");
    assert!(last.contacts.is_empty(), "{:?}", last.contacts);
    d.shutdown();
}

/// A standing reference is in contact with the ground, and the stream says where: each contact
/// names a link of the body it was sent with, at the height of the ground.
#[test]
fn a_standing_body_reports_its_ground_contacts() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let session = body_session(&mut c, AlignSimulator::Kinematic);
    const N: u64 = 12;
    for i in 0..N {
        c.push_frame(session, standing_frame(&rig, i)).unwrap();
    }
    let bodies = bodies_of(&mut c, session, N);
    let last = &bodies[N as usize - 1];
    assert!(!last.contacts.is_empty(), "a standing body touches nothing");
    for contact in &last.contacts {
        assert!((contact.link as usize) < last.links.len(), "{contact:?}");
        assert!(contact.position[1].abs() < 0.02, "{contact:?}");
    }
    d.shutdown();
}

/// The criterion's refusal: a session that does not align has no body, so subscribing to the
/// stream there is refused naming the reason — and the subscription the connection already had
/// is left alone, so the refusal does not cost the poses.
#[test]
fn a_session_that_does_not_align_refuses_the_body_stream_by_name() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(None)))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses],
    })
    .unwrap();
    let refused = c
        .request(Command::Subscribe {
            session,
            streams: vec![StreamKind::Poses, StreamKind::Body],
        })
        .expect_err("there is no body to stream")
        .to_string();
    assert!(
        refused.contains("does not align") && refused.contains("Physical Body"),
        "{refused}"
    );
    c.request(Command::StartCapture { session }).unwrap();
    for i in 0..4 {
        c.push_frame(session, floating_frame(&rig, i)).unwrap();
    }
    let mut poses = 0;
    wait_for(&mut c, Duration::from_secs(5), |e| {
        match e {
            Event::Pose { .. } => poses += 1,
            Event::Body { body, .. } => panic!("an unaligned session sent {body:?}"),
            _ => {}
        }
        (poses == 4).then_some(())
    });
    d.shutdown();
}

/// A subscriber of the poses alone is sent no body, though the session aligns: the stream is
/// opt-in, and nothing is posed for a client that did not ask.
#[test]
fn a_session_that_aligns_sends_no_body_to_a_client_that_did_not_ask() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(aligned(
            AlignSimulator::Kinematic,
        ))))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    for i in 0..6 {
        c.push_frame(session, floating_frame(&rig, i)).unwrap();
    }
    let mut poses = 0;
    wait_for(&mut c, Duration::from_secs(5), |e| {
        match e {
            Event::Pose { .. } => poses += 1,
            Event::Body { body, .. } => panic!("nobody asked for {body:?}"),
            _ => {}
        }
        (poses == 6).then_some(())
    });
    d.shutdown();
}

/// What a body costs on the wire, recorded rather than bounded (`mocap-core`'s README): the
/// whole canonical body goes out every frame to a subscriber, shapes included, and the figure
/// to weigh it against is the 10 399-byte reference frame the Perception Stream sends at the
/// same rate.
#[test]
fn encoding_cost_of_a_body_frame_is_recorded() {
    let rig = Rig::canonical();
    let physical = mocap_physics::align::body_for(&rig).unwrap();
    let backend = mocap_physics::KinematicBackend::new(physical.clone(), 1);
    let body = mocap_daemon::align::track_body(&backend, 1, 0, 0.0);
    let (capsules, boxes, spheres) = body.links.iter().fold((0, 0, 0), |(c, b, s), l| match l {
        BodyShape::Capsule { .. } => (c + 1, b, s),
        BodyShape::Box { .. } => (c, b + 1, s),
        BodyShape::Sphere { .. } => (c, b, s + 1),
    });
    let alone = wire::encode(&body).unwrap().len();
    let event = wire::encode(&ServerMessage::Event(Event::Body { session: 1, body }))
        .unwrap()
        .len();
    println!(
        "body frame: {} links ({capsules} capsules, {boxes} boxes, {spheres} spheres), \
         {} pads, {alone} bytes, as an event: {event} bytes",
        physical.links.len(),
        physical.links.iter().map(|l| l.pads.len()).sum::<usize>(),
    );
    assert_eq!(
        (alone, event),
        BODY_FRAME_BYTES,
        "a body at rest, no contacts"
    );
}

/// On the solver, where a contact is the solver's own: a standing body is held on its feet, and
/// the contacts the stream carries are the ones the assist figure counted.
#[cfg(feature = "rapier")]
#[test]
fn on_a_solver_the_body_stream_carries_the_solvers_contacts() {
    let rig = Rig::canonical();
    let d = start(|_| {});
    let mut c = connect(&d);
    let Reply::SessionCreated { session } = c
        .request(Command::CreateSession(options_aligned(aligned(
            AlignSimulator::Rapier,
        ))))
        .unwrap()
    else {
        panic!()
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses, StreamKind::Assist, StreamKind::Body],
    })
    .unwrap();
    c.request(Command::StartCapture { session }).unwrap();
    const N: u64 = 30;
    for i in 0..N {
        c.push_frame(session, standing_frame(&rig, i)).unwrap();
    }
    let (mut bodies, mut assists) = (vec![], vec![]);
    wait_for(&mut c, Duration::from_secs(20), |e| {
        match e {
            Event::Body { body, .. } => bodies.push(body),
            Event::Assist { assist, .. } => assists.push(assist),
            _ => {}
        }
        (bodies.len() as u64 == N && assists.len() as u64 == N).then_some(())
    });
    let (body, assist) = (&bodies[N as usize - 1], &assists[N as usize - 1]);
    assert_eq!(body.frame_index, assist.frame_index);
    assert_eq!(body.contacts.len() as u32, assist.contacts);
    assert!(!body.contacts.is_empty(), "a standing body on a solver");
    assert!(body.contacts.iter().all(|k| k.force >= 0.0), "{body:?}");
    d.shutdown();
}
