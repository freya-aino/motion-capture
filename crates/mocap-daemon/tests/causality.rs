//! The causality gate of docs/modes.md, applied to the stages a Live session really gets.
//!
//! `src/causality.rs` checks hand-built stages; this runs the same harness over
//! `pipeline::default_stages`, which is what `DaemonConfig::stages` defaults to, so the gate
//! follows the daemon's configuration rather than a copy of it. A new Live model is wired in by
//! pointing `stages` at its factory and adding it to `FACTORIES` below.

use mocap_core::calibration::{Calibration, CameraCalibration, Pinhole};
use mocap_core::math::{Quat, Rigid};
use mocap_core::mode::{LiveBudget, Mode};
use mocap_core::protocol::{SessionOptions, SourceSpec, Style, TargetCharacter, TargetProportions};
use mocap_core::stream::{Frame, Subject};
use mocap_daemon::camera::CameraTable;
use mocap_daemon::causality::{CausalityOptions, check, nudge_body};
use mocap_daemon::pipeline::{
    CanonicalMapper, EngineResampler, Identity, Mapper, PassThrough, StageFactory, Stages,
    default_stages,
};
use mocap_daemon::stages::{
    MAX_REAPPLY_IK_SOURCE_HZ, PostMapper, StyledMapper, session_post_options, stages_for,
    stages_reapplying_ik, stages_retargeting_onto,
};
use mocap_retarget::TargetRig;
use mocap_rig::Rig;
use mocap_rig::testutil::{Lcg, random_pose};
use std::sync::Arc;

fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
    let mut rng = Lcg(0xca05a1);
    (0..n)
        .map(|i| {
            let p = random_pose(rig, &mut rng, 0.6);
            let mut f = Frame::new("causality", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
            f.subjects.push(s);
            f
        })
        .collect()
}

/// A camera the staging operator can be pointed at: 4 m in front of the subject, looking back
/// at it (+Z forward is the calibration's convention), with a projection, which is what makes it
/// resolvable at all.
fn front_calibration() -> Calibration {
    Calibration {
        cameras: vec![CameraCalibration {
            camera_id: CAMERA.into(),
            world_from_camera: Rigid::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::PI),
                [0.0, 1.3, 4.0],
            )
            .into(),
            pinhole: Some(Pinhole {
                fx: 1000.0,
                fy: 1000.0,
                cx: 960.0,
                cy: 540.0,
                width: 1920,
                height: 1080,
            }),
        }],
    }
}

/// The camera name the styles below select, and the only name `front_calibration` resolves.
const CAMERA: &str = "front";

/// The default stages with a camera already resolved, so the gate covers `mocap-style`'s
/// `stage` operator firing and not only a session whose calibration resolves nothing.
/// `STY-1`'s operator claims zero lookahead; this is where that claim is checked against the
/// stages a session would really run.
fn camera_staged(opts: &SessionOptions, rig: &Rig) -> Stages {
    let mut mapper = StyledMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), 30.0);
    mapper.set_cameras(CameraTable::from_calibration(&front_calibration()));
    Stages {
        extraction: Box::new(PassThrough),
        // The post-processing pass as well (`DMN-11`), because this factory stands in for
        // `default_stages` with a camera already resolved: without it the matrix would gate one
        // factory that is not the shipped path.
        mapper: Box::new(PostMapper::with_options(
            mapper,
            rig.clone(),
            session_post_options(opts.mode),
        )),
        retarget: Box::new(Identity),
        engine: Box::new(EngineResampler::new(opts.engine_rate_hz.unwrap_or(60.0))),
    }
}

/// A character the retargeting factory can drive: the canonical bone list at 1.4x, under its
/// own name, which is a foreign skeleton as far as `mocap-retarget` is concerned (different
/// segment lengths) without being an imported armature — `IO-6` imports one, but nothing
/// carries an armature over the socket, so no session has ever been handed one.
fn tall_target() -> TargetRig {
    let canonical = Rig::canonical();
    let mut rig = canonical.with_proportions(&mocap_rig::rig::Proportions {
        scale: 1.4,
        ..Default::default()
    });
    rig.name = TARGET.into();
    TargetRig::automapped(&canonical, rig).expect("a scaled canonical conforms")
}

/// The name the target character's poses carry, and how the gate tells the retargeting factory
/// apart from a factory that quietly stayed canonical.
const TARGET: &str = "tall";

/// The character as a **client describes it** (`CORE-10`): the same skeleton `tall_target`
/// builds, named by the session rather than by the daemon.
fn tall_description() -> TargetCharacter {
    TargetCharacter {
        proportions: TargetProportions {
            scale: 1.4,
            group: Default::default(),
        },
        ..TargetCharacter::new(TARGET)
    }
}

/// The options a factory is driven with, and the character the *session* names (`DMN-12`).
fn options(target: Option<TargetCharacter>) -> SessionOptions {
    SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: Some(60.0),
        target: target.map(Into::into),
        align: None,
    }
}

/// `DMN-12`: the stages a session gets when it names its own character, which is
/// `stages_for` resolving `SessionOptions::target` rather than a target built by a test.
fn session_target(opts: &SessionOptions, rig: &Rig) -> Stages {
    stages_for(opts, rig, &default_stages).expect("the described character conforms")
}

/// Every stage factory a Live session may be configured with, each with the options it is
/// driven with — because one of them takes its character *from* those options.
fn factories() -> Vec<(&'static str, Arc<StageFactory>, SessionOptions)> {
    vec![
        (
            "default_stages",
            Arc::new(default_stages) as Arc<StageFactory>,
            options(None),
        ),
        (
            "camera_staged",
            Arc::new(camera_staged) as Arc<StageFactory>,
            options(None),
        ),
        // `DMN-8`: a session driving an output character. The analytic IK is pointwise per
        // frame over its own previous output, so it claims zero lookahead like the rest; this
        // is where that claim is checked rather than asserted.
        (
            "retarget_onto",
            stages_retargeting_onto(tall_target()),
            options(None),
        ),
        // `DMN-12`: the same character, named by the session instead of the daemon. The gate
        // covers a session-supplied target rather than a test-built one, which is the only way
        // a client can ask for one at all.
        (
            "session_target",
            Arc::new(session_target) as Arc<StageFactory>,
            options(Some(tall_description())),
        ),
    ]
}

/// The gate above would pass for a matrix of factories that had no post-processing pass at all,
/// which is the state `DMN-11` found the daemon in. This pins that every factory in the matrix
/// carries it: each one's mapper is bitwise `default_stages`' mapper at `s = 0`, and that mapper
/// is **not** a bare `StyledMapper` — the post pass's cleanup runs at every temperature, so it
/// changes the output at `s = 0` too.
#[test]
fn every_live_stage_factory_post_processes() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 12);
    let cold = Style::default();
    assert_eq!(cold.s, 0.0);
    let mapped = |mut stages: Stages| {
        frames
            .iter()
            .flat_map(|f| stages.mapper.map(f, &cold))
            .collect::<Vec<_>>()
    };
    let default = mapped(default_stages(&options(None), &rig));
    // A post-free mapper: the style stack alone, which is what the Live path used to be.
    let mut post_free = StyledMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), 30.0);
    let without = frames
        .iter()
        .flat_map(|f| post_free.map(f, &cold))
        .collect::<Vec<_>>();
    assert_eq!(default.len(), without.len());
    assert_ne!(
        default, without,
        "the shipped mapper must post-process, at s = 0 as well"
    );
    for (name, factory, opts) in factories() {
        assert_eq!(
            mapped(factory(&opts, &rig)),
            default,
            "{name} must carry the same post-processing mapper"
        );
    }
}

/// The gate above would pass for a session-target factory that ignored the description, so this
/// pins that the description really reaches the retarget — and that it is the *session's*, since
/// the fallback factory it is handed is the plain default.
#[test]
fn the_session_supplied_character_really_retargets() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 8);
    let style = Style {
        s: 1.0,
        ..Style::default()
    };
    let run = |opts: &SessionOptions| {
        let mut stages = session_target(opts, &rig);
        frames
            .iter()
            .flat_map(|f| stages.mapper.map(f, &style))
            .map(|p| stages.retarget.retarget(p))
            .collect::<Vec<_>>()
    };
    let described = run(&options(Some(tall_description())));
    assert!(!described.is_empty());
    assert!(
        described.iter().all(|p| p.skeleton_id == TARGET),
        "the poses must be the described character's"
    );
    // The same description the daemon-configured factory drives, bitwise — one description, one
    // character, whichever side named it.
    let mut daemon = stages_retargeting_onto(tall_target())(&options(None), &rig);
    let onto = frames
        .iter()
        .flat_map(|f| daemon.mapper.map(f, &style))
        .map(|p| daemon.retarget.retarget(p))
        .collect::<Vec<_>>();
    assert_eq!(described, onto);
    // And with no description the same factory stays canonical, so the gate cannot pass
    // vacuously for a factory that retargets whatever it is given.
    assert!(run(&options(None)).iter().all(|p| p.skeleton_id != TARGET));
}

/// The gate above would pass for a retargeting factory that never retargeted, so this pins that
/// the factory in the matrix really drives the character.
#[test]
fn the_retargeting_factory_really_retargets() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 8);
    let options = SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: Some(60.0),
        target: None,
        align: None,
    };
    let style = Style {
        s: 1.0,
        ..Style::default()
    };
    let run = |factory: Arc<StageFactory>| {
        let mut stages = factory(&options, &rig);
        frames
            .iter()
            .flat_map(|f| stages.mapper.map(f, &style))
            .map(|p| stages.retarget.retarget(p))
            .collect::<Vec<_>>()
    };
    let onto = run(stages_retargeting_onto(tall_target()));
    assert!(!onto.is_empty());
    assert!(
        onto.iter().all(|p| p.skeleton_id == TARGET),
        "the poses must be the character's"
    );
    assert_ne!(
        onto,
        run(Arc::new(default_stages) as Arc<StageFactory>),
        "retargeting onto a character must change the poses"
    );
}

#[test]
fn every_live_stage_factory_respects_its_declared_lookahead() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 30);
    // The lookahead the Live budget declares, and zero, which today's causal solver claims.
    let lookaheads = [0, LiveBudget::default().max_lookahead_frames];
    let mut configurations = 0;
    for (name, factory, options) in factories() {
        for style in [
            Style::default(),
            Style {
                s: 1.0,
                squash_stretch: true,
                ..Style::default()
            },
            // Names a camera. Both factories style (`DMN-7`), so this is the staging
            // operator firing for `camera_staged` and abstaining for `default_stages`, whose
            // session has had no calibration pushed into it and so resolves no camera.
            Style {
                s: 1.0,
                squash_stretch: true,
                camera: Some(CAMERA.into()),
                ..Style::default()
            },
        ] {
            for lookahead in lookaheads {
                let report = check(
                    &|| factory(&options, &rig),
                    &frames,
                    &style,
                    &nudge_body(0.05),
                    &CausalityOptions {
                        // Spread over the clip: early, mid and late perturbations exercise
                        // different amounts of accumulated solver state.
                        perturb_at: vec![3, 11, 20, 29],
                        ..CausalityOptions::with_lookahead(lookahead)
                    },
                );
                assert!(
                    report.comparisons > 0,
                    "{name}: nothing was compared at lookahead {lookahead}"
                );
                println!(
                    "{name} / {lookahead}: {} comparisons over {} outputs",
                    report.comparisons, report.outputs
                );
                configurations += 1;
                // Any violation here is a model bug, not a tolerance to relax.
                report.assert_holds();
            }
        }
    }
    // Four factories at three styles and two lookaheads: twelve configurations per lookahead,
    // asserted so that a factory or a style dropped from the matrix fails rather than quietly
    // narrowing the gate.
    assert_eq!(configurations, 4 * 3 * 2, "the whole matrix must have run");
}

/// The gate above would pass trivially for a factory whose staging operator never fires, which
/// is exactly the state `DMN-6` found the daemon in. This pins that it does fire.
#[test]
fn the_camera_staged_factory_really_stages() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 12);
    let options = SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: Some(60.0),
        target: None,
        align: None,
    };
    let run = |camera: Option<&str>| {
        let mut stages = camera_staged(&options, &rig);
        let style = Style {
            s: 1.0,
            squash_stretch: true,
            camera: camera.map(str::to_owned),
            ..Style::default()
        };
        frames
            .iter()
            .flat_map(|f| stages.mapper.map(f, &style))
            .collect::<Vec<_>>()
    };
    assert_ne!(
        run(Some(CAMERA)),
        run(None),
        "naming the camera must change what the staged factory produces"
    );
    // And a name the calibration does not hold abstains rather than falling back to the one it
    // does hold.
    assert_eq!(run(Some("Camera")), run(None));
}

/// A Take replayed into a Live session goes through the same stages, so the gate must also hold
/// for a clip with several tracks in one frame: per-track state must not couple them.
#[test]
fn causality_holds_with_several_tracks_in_one_frame() {
    let rig = Rig::canonical();
    let mut rng = Lcg(0x7acc);
    let frames: Vec<Frame> = (0..20)
        .map(|i| {
            let mut f = Frame::new("causality", i, i as f64 / 30.0);
            for track in 1..=3 {
                let p = random_pose(&rig, &mut rng, 0.6);
                let mut s = Subject::new(track);
                s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
                f.subjects.push(s);
            }
            f
        })
        .collect();
    let options = SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: None,
        target: None,
        align: None,
    };
    let report = check(
        &|| default_stages(&options, &rig),
        &frames,
        &Style {
            s: 0.5,
            squash_stretch: true,
            ..Style::default()
        },
        &nudge_body(0.05),
        &CausalityOptions {
            perturb_at: vec![5, 13, 19],
            ..CausalityOptions::default()
        },
    );
    assert!(report.outputs >= 3 * 20 - 3, "{} outputs", report.outputs);
    report.assert_holds();
}

/// `DMN-15`: the gate at tolerance **exactly zero** over the factory that switches `post`'s
/// step 1 on for a 30 Hz source.
///
/// The step is one `solver::WholeBody` solve per contact-carrying frame over the pose the pass
/// was handed and the locks it carried out of its own previous output, so it claims the same
/// zero lookahead as the rest of the pass — and `DMN-17`'s guard, which the step can now reach,
/// restores the *prior* pose rather than anything from the future. This is where both claims
/// are checked instead of asserted.
///
/// It is **not** in `factories()`, deliberately: that matrix asserts every factory's mapper is
/// bitwise `default_stages`' mapper, which this one must not be — it has a step the shipped path
/// does not. So it gets the same three styles and both lookaheads here, over a clip that
/// **plants contacts**, because `clip`'s random poses never touch the ground and the step would
/// be inert on them.
#[test]
fn the_ik_re_apply_at_thirty_hertz_is_causal() {
    let rig = Rig::canonical();
    // The pass's own planted fixture: the root drifts 4 mm a frame with all four contacts down,
    // which is what makes step 1 run on every frame. Short, because a planted clip pays for a
    // solve per frame and the gate reruns the whole clip per perturbation.
    let rest = mocap_rig::kinematics::rest_pose(&rig);
    let frames: Vec<Frame> = (0..8u64)
        .map(|i| {
            let mut p = rest.clone();
            p.root_position[0] += 0.004 * i as f32;
            let mut f = Frame::new("planted", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            f
        })
        .collect();
    let factory = stages_reapplying_ik(MAX_REAPPLY_IK_SOURCE_HZ).expect("30 Hz is honoured");
    let opts = options(None);

    // Non-vacuity first: the step really runs on this clip, and it really changes the poses.
    let mut on = factory(&opts, &rig);
    let mut off = default_stages(&opts, &rig);
    let hot = Style {
        s: 1.0,
        squash_stretch: true,
        ..Style::default()
    };
    let mut differed = false;
    for f in &frames {
        let a = on.mapper.map(f, &hot);
        let b = off.mapper.map(f, &hot);
        assert_eq!(a.len(), 1, "one subject per frame");
        assert_eq!(a[0].contacts.len(), 4, "the fixture must stay planted");
        differed |= a != b;
    }
    assert!(differed, "the step never fired, so the gate would be inert");

    let mut configurations = 0;
    for style in [Style::default(), hot.clone()] {
        for lookahead in [0, LiveBudget::default().max_lookahead_frames] {
            let report = check(
                &|| factory(&opts, &rig),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions {
                    perturb_at: vec![1, 4, 7],
                    ..CausalityOptions::with_lookahead(lookahead)
                },
            );
            assert_eq!(CausalityOptions::default().tolerance, 0.0);
            assert!(
                report.comparisons > 0,
                "nothing was compared at lookahead {lookahead}"
            );
            configurations += 1;
            // Any violation here is a model bug, not a tolerance to relax.
            report.assert_holds();
        }
    }
    assert_eq!(configurations, 2 * 2, "the whole matrix must have run");
}

/// Physics alignment is causal: a frame's result reads that frame and the one before it, so a
/// perturbation never moves an earlier output, including through the body's simulated state.
/// The clip floats the pelvis 0.2 m and drifts it, so the root wrench and the ground contact both
/// do work on every frame, and alignment is asserted to change the poses first, so the gate is
/// not run over a stage that does nothing.
#[test]
fn physics_alignment_is_causal() {
    use mocap_core::protocol::{AlignRequest, AlignSimulator};
    let rig = Rig::canonical();
    let rest = mocap_rig::kinematics::rest_pose(&rig);
    let frames: Vec<Frame> = (0..12u64)
        .map(|i| {
            let mut p = rest.clone();
            p.root_position[0] += 0.01 * i as f32;
            if i % 4 >= 2 {
                p.root_position[1] += 0.2;
            }
            let mut f = Frame::new("aligned", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            f
        })
        .collect();
    // The shipped factory, asked for alignment the way a session asks (`DMN-21`): the gate runs
    // over the path a client gets, not over a factory built for the test.
    let plain = options(None);
    let opts = SessionOptions {
        align: Some(AlignRequest {
            simulator: AlignSimulator::Kinematic,
        }),
        ..plain.clone()
    };
    let factory = default_stages;

    let mut on = factory(&opts, &rig);
    let mut off = default_stages(&plain, &rig);
    let mut differed = false;
    for f in &frames {
        differed |= on.mapper.map(f, &Style::default()) != off.mapper.map(f, &Style::default());
    }
    assert!(
        differed,
        "alignment never changed a pose, so the gate would be inert"
    );

    let mut configurations = 0;
    for style in [
        Style::default(),
        Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        },
    ] {
        for lookahead in [0, LiveBudget::default().max_lookahead_frames] {
            let report = check(
                &|| factory(&opts, &rig),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions {
                    perturb_at: vec![2, 6, 11],
                    ..CausalityOptions::with_lookahead(lookahead)
                },
            );
            assert!(
                report.comparisons > 0,
                "nothing compared at lookahead {lookahead}"
            );
            configurations += 1;
            // Any violation here is a model bug, not a tolerance to relax.
            report.assert_holds();
        }
    }
    assert_eq!(configurations, 2 * 2, "the whole matrix must have run");
}
