//! Tracking on a dynamics solver: the tests that need `mocap_physics::RapierBackend`
//! (`RL-11`/`PHY-9`, `RL-3`), behind the non-default `rapier` feature.
//!
//! Everything here is the **refinement setting** of
//! [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md): a reference clip, the joints
//! driven by an action that offsets the oracle ([`ActionMode::Residual`]), and the free base
//! pulled toward the reference's root by the residual wrench ([`RootAssist`]) — what
//! `mocap_physics::align::Aligner` does, with a policy where it has the oracle. Nothing here
//! asks the body to balance on its own, and the two runs that take the wrench away say so:
//! they are there to show that the fall count is a live measurement on this backend, not to
//! set a bar.
//!
//! **What a figure from this module is.** The references are the procedural clips of
//! [`crate::clips`] — there is no mocap corpus — so a tracking error or a fall rate measured
//! here is a statement about the wiring: that a policy can be trained and evaluated on the
//! solver, that the harness counts a fall when one happens, and that a push reaches the body.
//! It is not a statement about motion quality. And `RapierBackend` repeats itself only to a
//! tolerance (`mocap_physics::rapier::REPEAT_TOLERANCE_RAD`), so a trained figure is one run's
//! reading: the tests assert what must hold on any run and print the rest.

use crate::clips::{Clip, walk};
use crate::env::{ActionMode, AssistReport, Pushes, RootAssist, TrackingEnv, TrackingEnvConfig};
use crate::episode::Termination;
use crate::metrics::{Controller, Evaluation, FallRate, Policy, Zero, evaluate};
use crate::train::{Trainer, TrainerConfig};
use mocap_nn::backend::DeviceKind;
use mocap_nn::mlp::Activation;
use mocap_nn::policy::ActorCriticConfig;
use mocap_nn::ppo::PpoConfig;
use mocap_physics::{Body, RapierBackend};

/// Solver steps per control step: 240 Hz under a 30 Hz clip, the rate
/// `mocap_physics::align::AlignOptions` steps at and the one every figure in `mocap-physics`'
/// SPEC was measured at.
const SUBSTEPS: usize = 8;

/// How far a full-scale policy output moves a PD target, as a fraction of the joint's hard
/// limit box ([`ActionMode::Residual`]).
const RESIDUAL_SCALE: f32 = 0.25;

/// Every PD target at the top of its box: the policy `PHY-9`'s acceptance criterion names.
struct Saturated;

impl Controller for Saturated {
    fn act(&mut self, _obs: &[f32], out: &mut [f32]) {
        out.iter_mut().for_each(|v| *v = 1.0);
    }
}

/// The refinement setting on the solver, with the three things the tests vary.
fn config(
    seed: u64,
    root_assist: Option<RootAssist>,
    action: ActionMode,
    pushes: Option<Pushes>,
) -> TrackingEnvConfig {
    TrackingEnvConfig {
        // Two intent frames: the one the body is on and the one the step is headed for, which
        // is the frame the residual offsets.
        window: 2,
        substeps: SUBSTEPS,
        seed,
        root_assist,
        action,
        pushes,
        termination: Termination {
            max_steps: 120,
            ..Termination::default()
        },
        ..TrackingEnvConfig::default()
    }
}

fn env(clip: Clip, envs: usize, cfg: TrackingEnvConfig) -> TrackingEnv<RapierBackend> {
    let backend = RapierBackend::new(Body::canonical(), envs);
    TrackingEnv::new(backend, clip, cfg).expect("a valid environment on the solver")
}

/// `steps` control steps of `controller`, and what the residual wrench gave over them.
fn measure(
    env: &mut TrackingEnv<RapierBackend>,
    controller: &mut dyn Controller,
    steps: usize,
) -> (Evaluation, AssistReport) {
    let e = evaluate(env, controller, steps);
    (e, env.assist())
}

fn report(what: &str, e: &Evaluation, a: &AssistReport) {
    println!(
        "{what}: fall rate {}, tracking error {:.4} rad, root drift {:.4} m, skate {:.4} m, \
         penetration {:.4} m, {} frames; assist {:.4} of body weight, {:.2} N m; {} pushes",
        e.fall_rate,
        e.tracking_error,
        e.root_drift,
        e.foot_skate,
        e.penetration,
        e.frames,
        a.force,
        a.torque,
        a.pushes
    );
}

/// The reference every run here tracks: four cycles of the procedural walk, 144 frames.
///
/// Every run starts on frame 0 and lasts at most 120 steps, so none reaches the last frame,
/// where a clip that travels is not periodic and the reference would stop dead.
fn reference() -> Clip {
    walk(&Body::canonical(), 4, 0.4)
}

fn residual() -> ActionMode {
    ActionMode::Residual {
        scale: RESIDUAL_SCALE,
    }
}

/// An episode from frame 0 that only a fall or its 120 steps can end.
///
/// The two tracking terminations are taken off so that a body which leaves its reference is
/// kept until it is on the floor: with them on, a saturated policy's episode ends on its first
/// step for being a radian off, and the fall the run exists to count is never reached.
fn until_it_falls(mut cfg: TrackingEnvConfig) -> TrackingEnvConfig {
    cfg.reference_state_init = false;
    cfg.termination.max_rotation_error = f32::MAX;
    cfg.termination.max_root_error = f32::MAX;
    cfg
}

/// From frame 0 with the default terminations: what training and its evaluation run on.
fn from_the_start(mut cfg: TrackingEnvConfig) -> TrackingEnvConfig {
    cfg.reference_state_init = false;
    cfg
}

/// Pushes hard and often enough to land several in a 120-step episode: 0.3 to 0.6 of body
/// weight for a fifth of a second, a quarter to half a second apart.
const SHOVES: Pushes = Pushes {
    interval: [8, 16],
    force: [0.3, 0.6],
    duration: 6,
};

fn measured(rate: FallRate) -> f32 {
    match rate {
        FallRate::Measured(r) => r,
        FallRate::NotMeasurable { why } => panic!("no fall rate on a solver: {why}"),
    }
}

/// `PHY-9`'s acceptance criterion, and the second half of `RL-11`: a saturated policy on
/// `RapierBackend` reports a `Measured` fall rate, and it is not zero.
///
/// Every PD target at the top of its box, on the walk, with no root wrench. Measured:
/// a fall rate of **0.2500** over 120 frames at a tracking error of **1.2598 rad**. With the
/// residual wrench on, the same targets end every episode on its first step — a fall rate of
/// **1.0000**, the wrench averaging **24.5** body weights against a body the joints are
/// throwing about — which is the wrench doing what it is not for: it refines a motion the
/// joints are already following, it does not rescue one they are not.
#[test]
fn a_saturated_policy_on_the_solver_reports_a_measured_fall_rate() {
    let clip = reference();
    let mut alone = env(
        clip.clone(),
        1,
        until_it_falls(config(3, None, ActionMode::Absolute, None)),
    );
    let (e, a) = measure(&mut alone, &mut Saturated, 120);
    report("saturated, no wrench", &e, &a);
    assert!(measured(e.fall_rate) > 0.0);
    assert!(e.tracking_error > 1.0, "{} rad", e.tracking_error);
    assert!(e.is_finite());

    let mut held = env(
        clip,
        1,
        until_it_falls(config(
            3,
            Some(RootAssist::default()),
            ActionMode::Absolute,
            None,
        )),
    );
    let (e, a) = measure(&mut held, &mut Saturated, 120);
    report("saturated, residual wrench", &e, &a);
    assert!(measured(e.fall_rate) > 0.0);
    assert!(
        a.force > 1.0,
        "the wrench averaged {} body weights",
        a.force
    );
}

/// The refinement setting, measured on the solver with the oracle on the joints
/// ([`Zero`] in [`ActionMode::Residual`]): under the residual wrench the walk is followed
/// without a fall, and with the wrench taken away the harness counts one.
///
/// Measured over 120 steps from frame 0. **With the wrench**: fall rate **0.0000**, tracking
/// error **0.0175 rad**, root drift **0.0192 m**, the wrench averaging **0.378** of body
/// weight and 8.07 N m. **Without**: fall rate **0.0250**, tracking error 0.0231 rad, root
/// drift 0.1130 m. The second run is not a bar the body is held to — standalone balance is a
/// non-goal (DEC-41) — it is what shows the zero in the first is a measurement.
///
/// Both read **0.03 m** of penetration, and that is the solver's and not this crate's:
/// `mocap_physics::align::Aligner` on the same clip reads 0.0305 m after its first frame, the
/// feet sinking as the walk's first step loads them, and recovers to 0.012 m by the sixth.
#[test]
fn under_the_residual_wrench_the_oracle_follows_a_walk_and_without_it_a_fall_is_counted() {
    let clip = reference();
    let mut held = env(
        clip.clone(),
        1,
        from_the_start(config(3, Some(RootAssist::default()), residual(), None)),
    );
    let (e, a) = measure(&mut held, &mut Zero, 120);
    report("oracle, residual wrench", &e, &a);
    assert_eq!(e.fall_rate, FallRate::Measured(0.0));
    assert!(e.tracking_error < 0.05, "{} rad", e.tracking_error);
    assert!(e.root_drift < 0.05, "{} m", e.root_drift);
    assert!(a.force > 0.0 && a.force < 1.0, "{} body weights", a.force);
    assert_eq!(a.substeps, 120 * SUBSTEPS);

    let mut alone = env(clip, 1, from_the_start(config(3, None, residual(), None)));
    let (e, a) = measure(&mut alone, &mut Zero, 120);
    report("oracle, no wrench", &e, &a);
    assert!(measured(e.fall_rate) > 0.0);
    assert_eq!((a.force, a.substeps), (0.0, 0));
}

/// A push reaches the body on the solver, and the residual wrench is what answers it
/// (`RL-3`).
///
/// The oracle on the joints, the wrench on, [`SHOVES`] against none. Measured over 120 steps:
/// **6** pushes land, the root's drift from its reference goes from 0.0192 m to **0.0219 m**
/// and the wrench's mean from 0.378 to **0.422** of body weight; nothing falls and the
/// tracking error does not move (0.0175 rad to 0.0176 rad). That is the refinement layer
/// working as designed and it is also the limit of what a push can teach here: the push and
/// the wrench act on the same link, so the wrench cancels most of a shove before a joint
/// feels it.
#[test]
fn a_push_reaches_the_body_on_the_solver_and_the_residual_wrench_answers_it() {
    let clip = reference();
    let assist = Some(RootAssist::default());
    let mut calm = env(
        clip.clone(),
        1,
        from_the_start(config(3, assist, residual(), None)),
    );
    let (quiet, gave) = measure(&mut calm, &mut Zero, 120);
    let mut shoved = env(
        clip,
        1,
        from_the_start(config(3, assist, residual(), Some(SHOVES))),
    );
    let (pushed, paid) = measure(&mut shoved, &mut Zero, 120);
    report("oracle, unpushed", &quiet, &gave);
    report("oracle, pushed", &pushed, &paid);
    assert_eq!(gave.pushes, 0);
    assert!(paid.pushes >= 4, "{} pushes in 120 steps", paid.pushes);
    assert!(pushed.root_drift > quiet.root_drift);
    assert!(paid.force > gave.force);
    assert!(pushed.is_finite());
    measured(pushed.fall_rate);
}

/// PPO on the solver, in the refinement setting: a residual policy over the oracle, the
/// residual wrench on the root.
fn trainer(seed: u64, pushes: Option<Pushes>) -> Trainer<RapierBackend> {
    let cfg = from_the_start(config(
        seed,
        Some(RootAssist::default()),
        residual(),
        pushes,
    ));
    let net = ActorCriticConfig {
        hidden: vec![64, 64],
        activation: Activation::Tanh,
        shared_trunk: false,
        // A standard deviation of 0.1 of the residual's scale: exploration that offsets the
        // oracle's targets by a fortieth of a joint's box, not one that replaces them.
        init_log_std: -2.3,
        obs: 0,
        action: 0,
    };
    let ppo = PpoConfig {
        epochs: 5,
        minibatch: 256,
        lr: 3e-4,
        max_grad_norm: None,
        entropy_coef: 0.0,
        seed,
        ..PpoConfig::default()
    };
    let tcfg = TrainerConfig {
        steps: TRAIN_STEPS,
        seed,
        gamma: 0.6,
        lambda: 0.8,
        ..TrainerConfig::default()
    };
    Trainer::new(
        env(reference(), TRAIN_ENVS, cfg),
        net,
        ppo,
        tcfg,
        DeviceKind::Cpu,
    )
    .expect("a valid trainer")
}

const TRAIN_ENVS: usize = 8;
const TRAIN_STEPS: usize = 64;
const TRAIN_ITERATIONS: usize = 30;

/// [`TRAIN_ITERATIONS`] iterations, printing each one's rollout.
fn train(what: &str, t: &mut Trainer<RapierBackend>) {
    let started = std::time::Instant::now();
    for i in 0..TRAIN_ITERATIONS {
        let m = t.iterate().expect("an iteration on the solver");
        assert!(m.rollout.tracking_error_mean.is_finite(), "iteration {i}");
        assert!(m.ppo.policy_loss.is_finite() && m.ppo.value_loss.is_finite());
        if i == 0 || i + 1 == TRAIN_ITERATIONS || (i + 1) % 5 == 0 {
            println!(
                "{what} iteration {}: tracking error {:.4} rad, mean reward {:.4}, {} episodes \
                 ended, {} in a fall",
                i + 1,
                m.rollout.tracking_error_mean,
                m.rollout.reward_mean,
                m.rollout.episodes,
                m.rollout.falls
            );
        }
    }
    println!(
        "{what}: {} iterations of {TRAIN_ENVS} x {TRAIN_STEPS} control steps in {:.0} s",
        TRAIN_ITERATIONS,
        started.elapsed().as_secs_f64()
    );
}

/// `controller` on a fresh four-environment solver for 120 steps each.
fn judge(
    what: &str,
    seed: u64,
    pushes: Option<Pushes>,
    controller: &mut dyn Controller,
) -> (Evaluation, AssistReport) {
    let cfg = from_the_start(config(
        seed,
        Some(RootAssist::default()),
        residual(),
        pushes,
    ));
    let mut e = env(reference(), 4, cfg);
    let out = measure(&mut e, controller, 120);
    report(what, &out.0, &out.1);
    out
}

/// A tracking policy is trained with PPO on `RapierBackend` and its fall rate comes back
/// `Measured` (`RL-11`, `PHY-9`).
///
/// Ignored because it is a training run: about ten minutes of one core in release. Run it
/// with
///
/// ```text
/// cargo test -p mocap-rl --release --features rapier -- --ignored --nocapture \
///     a_policy_trained_on_the_solver_has_a_measured_fall_rate
/// ```
///
/// It asserts what must hold on any run — the rate is a measurement, every figure is finite,
/// the policy stays inside the termination's own tracking bound — and prints the rest next
/// to the oracle's reading of the same environment, which is the baseline a residual policy
/// starts from. The figures are in the SPEC with the seed; they are one run's, on a
/// procedural clip, and say that the loop is wired, not that the motion is good.
#[test]
#[ignore = "a training run on the solver: minutes in release"]
fn a_policy_trained_on_the_solver_has_a_measured_fall_rate() {
    let seed = 11;
    let mut t = trainer(seed, None);
    train("walk", &mut t);
    let (oracle, _) = judge("oracle", seed + 1, None, &mut Zero);
    let mut policy = Policy::new(t.learner.policy(), Some(&t.norm));
    let (trained, _) = judge("trained", seed + 1, None, &mut policy);
    measured(oracle.fall_rate);
    measured(trained.fall_rate);
    assert!(trained.is_finite());
    assert!(trained.tracking_error < Termination::default().max_rotation_error);
}

/// Perturbation training on the solver (`RL-3`): one policy trained under [`SHOVES`] and one
/// trained without, both then evaluated under the same pushes, next to the oracle.
///
/// Ignored for the same reason as the run above, and twice as long. Run it with
///
/// ```text
/// cargo test -p mocap-rl --release --features rapier -- --ignored --nocapture \
///     a_policy_trained_under_pushes_is_evaluated_under_them
/// ```
///
/// What it asserts is that pushes entered the training rollouts and the evaluation, and that
/// every figure is a finite measurement. Whether push training *helps* is printed, not
/// asserted: in this setting the residual wrench answers a push on the root directly, so
/// there is little left for the joints to learn from one, and the SPEC records what was
/// read.
#[test]
#[ignore = "two training runs on the solver: minutes in release"]
fn a_policy_trained_under_pushes_is_evaluated_under_them() {
    let seed = 21;
    let mut pushed = trainer(seed, Some(SHOVES));
    train("walk under pushes", &mut pushed);
    let during = pushed.env.assist();
    assert!(during.pushes > 0, "no push entered a training rollout");
    println!(
        "training under pushes: {} pushes, the wrench averaging {:.4} of body weight",
        during.pushes, during.force
    );
    let mut plain = trainer(seed, None);
    train("walk without pushes", &mut plain);

    let (oracle, gave) = judge("oracle under pushes", seed + 1, Some(SHOVES), &mut Zero);
    let mut a = Policy::new(pushed.learner.policy(), Some(&pushed.norm));
    let (with, _) = judge("push-trained under pushes", seed + 1, Some(SHOVES), &mut a);
    let mut b = Policy::new(plain.learner.policy(), Some(&plain.norm));
    let (without, _) = judge("plain-trained under pushes", seed + 1, Some(SHOVES), &mut b);
    assert!(gave.pushes > 0);
    for e in [&oracle, &with, &without] {
        measured(e.fall_rate);
        assert!(e.is_finite());
    }
}
