//! The evaluation harness: what a policy, or a replay, actually did.
//!
//! The six numbers in [`Evaluation`] are the ones the SPEC asks for, and every physical one is
//! `mocap_physics::metrics`' own function rather than a second implementation of it — a
//! plausibility measure that disagrees with the reward's measure of the same thing would be
//! worse than no measure at all.
//!
//! [`plausibility_vs_s`] sweeps the style temperature and returns the curve, which is the
//! plot `mocap-style`'s SPEC wants: how much physical plausibility a given amount of style
//! costs. The curve is only as meaningful as the policy that produced it, and no policy
//! trained in this repository is a validated result.

use crate::clips::Clip;
use crate::env::{TrackingEnv, VecEnv};
use crate::episode::TerminationReason;
use crate::reward::{RewardInput, RewardWeights, rotation_error};
use mocap_core::math::{Quat, distance};
use mocap_core::pose::Pose;
use mocap_nn::norm::RunningNorm;
use mocap_nn::policy::ActorCritic;
use mocap_physics::{
    Body, BodyState, ContactPoint, FallOptions, PhysicsBackend, fallen, foot_skate,
    penetration_depth,
};
use mocap_style::StyleParams;

/// What one evaluation run measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Evaluation {
    /// Mean rotation error over the actuated joints, over every frame, radians.
    pub tracking_error: f32,
    /// Mean distance between the body's root and the reference's root, metres.
    pub root_drift: f32,
    /// **Greatest** horizontal slide of any planted contact between two consecutive frames,
    /// metres. The worst case rather than the mean, because one slipped step is visible and
    /// an average hides it.
    pub foot_skate: f32,
    /// Deepest overlap with the ground plane over the run, metres.
    pub penetration: f32,
    /// Mean mechanical power proxy over the actuated joints and over every frame, watts.
    pub energy: f32,
    /// Fraction of frames on which the body counted as down. Frames, not episodes: a replay
    /// has no episodes, and this way the same number means the same thing either way. A frame
    /// whose episode ended in a fall counts, which is why [`Evaluator::note_termination`]
    /// exists — that frame is the one a vectorised environment has already reset past.
    pub fall_rate: f32,
    /// Frames the run covered, including the ones that ended an episode.
    pub frames: usize,
}

impl Evaluation {
    /// Whether every number is finite. A run under a random policy must satisfy this.
    pub fn is_finite(&self) -> bool {
        [
            self.tracking_error,
            self.root_drift,
            self.foot_skate,
            self.penetration,
            self.energy,
            self.fall_rate,
        ]
        .iter()
        .all(|v| v.is_finite())
    }
}

/// Accumulates [`Evaluation`] frame by frame, so a simulated rollout and a kinematic replay
/// are measured by exactly the same code.
#[derive(Clone, Debug)]
pub struct Evaluator {
    ground_y: f32,
    fall: FallOptions,
    weights: RewardWeights,
    frames: usize,
    /// Frames that ended an episode. Counted for `fall_rate` and for `frames`, but not
    /// averaged into the other metrics: a vectorised environment has already reset past them,
    /// so there is no post-step state left to measure.
    terminated: usize,
    tracking: f32,
    drift: f32,
    skate: f32,
    penetration: f32,
    energy: f32,
    falls: usize,
}

impl Evaluator {
    pub fn new(ground_y: f32, fall: FallOptions) -> Evaluator {
        Evaluator {
            ground_y,
            fall,
            weights: RewardWeights::default(),
            frames: 0,
            terminated: 0,
            tracking: 0.0,
            drift: 0.0,
            skate: 0.0,
            penetration: 0.0,
            energy: 0.0,
            falls: 0,
        }
    }

    /// Folds one frame in.
    ///
    /// `previous` is the state before the step, `contacts` the ones that were planted on both
    /// frames (a contact that has just touched down has not slid), and `action` the flat
    /// action that produced `state`.
    pub fn observe(
        &mut self,
        body: &Body,
        previous: &BodyState,
        state: &BodyState,
        contacts: &[ContactPoint],
        reference: &Pose,
        action: &[f32],
    ) {
        self.frames += 1;
        let n = body.joints.len().max(1) as f32;
        let mut rotation = 0.0f32;
        for a in &body.joints {
            let have = state
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let want = reference
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            rotation += rotation_error(have, want);
        }
        self.tracking += rotation / n;
        self.drift += distance(state.root.translation, reference.root_position);
        self.skate = self.skate.max(foot_skate(body, previous, state, contacts));
        self.penetration = self
            .penetration
            .max(penetration_depth(body, state, self.ground_y));
        // The energy proxy, taken from the reward so the two can never disagree. `s = 0`, so
        // no style tolerance is applied to anything.
        let style = StyleParams::default();
        let terms = crate::reward::evaluate(
            &RewardInput {
                body,
                state,
                target: reference,
                target_velocity: &[],
                confidence: &[],
                action,
                previous_action: &[],
                style: &style,
            },
            &self.weights,
        );
        self.energy += terms.energy;
        if fallen(body, state, &self.fall) {
            self.falls += 1;
        }
    }

    /// Counts a frame that ended an episode. `reason` of [`TerminationReason::Fall`] is what
    /// makes the fall rate nonzero: by the time a [`VecEnv`] has reported that done it has
    /// already reset the environment, so the frame the body went down on is gone and
    /// [`Evaluator::observe`] could not have seen it.
    pub fn note_termination(&mut self, reason: TerminationReason) {
        self.terminated += 1;
        if reason == TerminationReason::Fall {
            self.falls += 1;
        }
    }

    pub fn finish(&self) -> Evaluation {
        // Means over the frames there was a state to measure; rates over every frame.
        let n = self.frames.max(1) as f32;
        let total = (self.frames + self.terminated).max(1) as f32;
        Evaluation {
            tracking_error: self.tracking / n,
            root_drift: self.drift / n,
            foot_skate: self.skate,
            penetration: self.penetration,
            energy: self.energy / n,
            fall_rate: self.falls as f32 / total,
            frames: self.frames + self.terminated,
        }
    }
}

/// Something that turns an observation into an action: what [`evaluate`] drives.
pub trait Controller {
    /// Writes one environment's action into `out`, which is already the right width.
    fn act(&mut self, obs: &[f32], out: &mut [f32]);
}

/// Holds every joint at its rest rotation: the do-nothing baseline.
#[derive(Clone, Copy, Debug, Default)]
pub struct Zero;

impl Controller for Zero {
    fn act(&mut self, _obs: &[f32], out: &mut [f32]) {
        out.iter_mut().for_each(|v| *v = 0.0);
    }
}

/// A trained policy, evaluated deterministically through its own normaliser.
pub struct Policy<'a> {
    pub policy: &'a ActorCritic,
    pub norm: Option<&'a RunningNorm>,
    scratch: Vec<f32>,
}

impl<'a> Policy<'a> {
    pub fn new(policy: &'a ActorCritic, norm: Option<&'a RunningNorm>) -> Policy<'a> {
        Policy {
            scratch: vec![0.0; policy.obs_dim()],
            policy,
            norm,
        }
    }
}

impl Controller for Policy<'_> {
    fn act(&mut self, obs: &[f32], out: &mut [f32]) {
        let seen: &[f32] = match self.norm {
            Some(n) if n.dims() == obs.len() => {
                n.normalise_into(obs, &mut self.scratch);
                &self.scratch
            }
            _ => obs,
        };
        let mean = self.policy.act_mean(seen);
        for (o, m) in out.iter_mut().zip(&mean) {
            *o = *m;
        }
    }
}

/// Runs `steps` control steps of every environment under `controller` and measures them.
///
/// Every environment is measured into one [`Evaluation`], which is what a batched backend is
/// for. The reference each frame is judged against is the clean clip, never a corrupted one.
pub fn evaluate<B: PhysicsBackend>(
    env: &mut TrackingEnv<B>,
    controller: &mut dyn Controller,
    steps: usize,
) -> Evaluation {
    let envs = env.envs();
    let obs_dim = env.obs_dim();
    let action_dim = env.action_dim();
    let ground_y = env.config().termination.fall.ground_y;
    let fall = env.config().termination.fall;
    let mut eval = Evaluator::new(ground_y, fall);
    let mut actions = vec![0.0f32; envs * action_dim];
    let mut obs: Vec<f32> = env.reset().to_vec();
    // Planted-on-both-frames contacts, per environment.
    let mut planted: Vec<Vec<ContactPoint>> = vec![Vec::new(); envs];
    for (e, p) in planted.iter_mut().enumerate() {
        *p = env.backend().contacts(e).to_vec();
    }

    for _ in 0..steps {
        for e in 0..envs {
            let row = e * action_dim;
            controller.act(
                &obs[e * obs_dim..(e + 1) * obs_dim],
                &mut actions[row..row + action_dim],
            );
        }
        let before: Vec<BodyState> = (0..envs).map(|e| env.backend().state(e).clone()).collect();
        let references: Vec<Pose> = (0..envs).map(|e| env.reference(e).clone()).collect();
        let was = planted.clone();
        let out = env.step(&actions);
        let reasons: Vec<Option<TerminationReason>> = out.reasons.to_vec();
        obs.clear();
        obs.extend_from_slice(out.obs);

        for e in 0..envs {
            let now = env.backend().contacts(e).to_vec();
            // A contact counts as planted only if the same link was touching on both frames;
            // one that has just touched down cannot have slid.
            let both: Vec<ContactPoint> = now
                .iter()
                .copied()
                .filter(|c| was[e].iter().any(|p| p.link == c.link))
                .collect();
            match reasons[e] {
                // Done: the environment has already reset, so the state that ended the
                // episode is gone. Count the frame and why it ended, and measure nothing.
                Some(reason) => eval.note_termination(reason),
                None => eval.observe(
                    env.backend().body(),
                    &before[e],
                    env.backend().state(e),
                    &both,
                    &references[e],
                    &actions[e * action_dim..(e + 1) * action_dim],
                ),
            }
            planted[e] = now;
        }
    }
    eval.finish()
}

/// A kinematic replay of `clip` on `body`: the body *is* the clip, frame by frame.
///
/// No simulation and no policy, so this is the floor every metric is measured against. A
/// clip that is itself physically consistent reads zero skate, zero drift and no falls.
pub fn replay(body: &Body, clip: &Clip) -> Evaluation {
    let fall = FallOptions::default();
    let mut eval = Evaluator::new(fall.ground_y, fall);
    let action = vec![0.0f32; 3 * body.joints.len()];
    let links = crate::obs::contact_links(body);
    for i in 1..clip.len() {
        let previous = BodyState::from_pose(body, clip.pose(i - 1));
        let state = BodyState::from_pose(body, clip.pose(i));
        let mut contacts = Vec::new();
        for (k, link) in links.iter().enumerate() {
            if let Some(l) = *link
                && clip.contacts_at(i)[k]
                && clip.contacts_at(i - 1)[k]
            {
                contacts.extend(mocap_physics::metrics::ground_contacts(
                    body,
                    &state,
                    l,
                    body.total_mass * 9.81,
                ));
            }
        }
        eval.observe(body, &previous, &state, &contacts, clip.pose(i), &action);
    }
    eval.finish()
}

/// The plausibility-versus-style curve: one [`Evaluation`] per style temperature.
///
/// The environment's style is restored before returning, so a caller can keep using it.
pub fn plausibility_vs_s<B: PhysicsBackend>(
    env: &mut TrackingEnv<B>,
    controller: &mut dyn Controller,
    steps: usize,
    temperatures: &[f32],
) -> Vec<(f32, Evaluation)> {
    let original = env.config().style.clone();
    let mut curve = Vec::with_capacity(temperatures.len());
    for s in temperatures {
        env.set_style(StyleParams {
            s: *s,
            ..original.clone()
        });
        curve.push((*s, evaluate(env, controller, steps)));
    }
    env.set_style(original);
    curve
}

/// Fraction of a run's episodes that ended in a fall, for a caller that would rather count
/// episodes than frames. [`Evaluation::fall_rate`] counts frames; this counts endings.
pub fn fall_rate_by_episode(reasons: &[Option<TerminationReason>]) -> f32 {
    let episodes = reasons.iter().filter(|r| r.is_some()).count();
    if episodes == 0 {
        return 0.0;
    }
    let falls = reasons
        .iter()
        .filter(|r| **r == Some(TerminationReason::Fall))
        .count();
    falls as f32 / episodes as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{stand, walk};
    use crate::env::TrackingEnvConfig;
    use crate::episode::Termination;
    use mocap_core::math::add;
    use mocap_physics::KinematicBackend;
    use mocap_rig::testutil::Lcg;

    #[test]
    fn a_perfect_replay_has_no_skate_no_drift_and_no_falls() {
        let body = Body::canonical();
        let mut clip = walk(&body.rig, 1, 0.4);
        clip.ground_to_body(&body);
        let e = replay(&body, &clip);
        assert_eq!(e.frames, clip.len() - 1);
        // The body *is* the clip, so there is nothing to track and nothing drifts.
        assert_eq!(e.tracking_error, 0.0);
        assert_eq!(e.root_drift, 0.0);
        assert_eq!(e.fall_rate, 0.0);
        // Skate: f32 rounding in the local-to-world round trip, not motion.
        assert!(e.foot_skate < 1e-5, "{}", e.foot_skate);
        assert!(e.is_finite());
    }

    #[test]
    fn an_injected_one_centimetre_slide_reads_as_one_centimetre_of_skate() {
        let body = Body::canonical();
        let clip = stand(&body.rig, 4);
        let fall = FallOptions::default();
        let mut eval = Evaluator::new(fall.ground_y, fall);
        let reference = clip.pose(0);
        let previous = BodyState::from_pose(&body, reference);
        // The whole body slid 1 cm along +X between the two frames, so every planted contact
        // slid 1 cm with it.
        let mut slid = reference.clone();
        slid.root_position = add(slid.root_position, [0.01, 0.0, 0.0]);
        let state = BodyState::from_pose(&body, &slid);
        let link = crate::obs::contact_links(&body)[2].expect("foot_r is a link");
        let contacts = mocap_physics::metrics::ground_contacts(&body, &state, link, 400.0);
        let action = vec![0.0f32; 3 * body.joints.len()];
        eval.observe(&body, &previous, &state, &contacts, reference, &action);
        let e = eval.finish();
        assert!(
            (e.foot_skate - 0.01).abs() < 1e-6,
            "skate read {}",
            e.foot_skate
        );
        // And the drift is the same 1 cm, measured against the reference it slid away from.
        assert!((e.root_drift - 0.01).abs() < 1e-6, "{}", e.root_drift);
    }

    fn env(envs: usize) -> TrackingEnv<KinematicBackend> {
        let body = Body::canonical();
        let clip = stand(&body.rig, 40);
        let cfg = TrackingEnvConfig {
            window: 1,
            termination: Termination {
                max_steps: 60,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        TrackingEnv::new(KinematicBackend::new(body, envs), clip, cfg).expect("a valid env")
    }

    #[test]
    fn every_metric_is_finite_under_a_random_policy() {
        let mut e = env(2);
        struct Random(Lcg);
        impl Controller for Random {
            fn act(&mut self, _obs: &[f32], out: &mut [f32]) {
                out.iter_mut().for_each(|v| *v = self.0.range(-2.0, 2.0));
            }
        }
        let mut c = Random(Lcg(19));
        let result = evaluate(&mut e, &mut c, 80);
        assert!(result.is_finite(), "{result:?}");
        assert!(result.frames > 0);
        assert!(
            result.tracking_error > 0.0,
            "a random policy tracks nothing"
        );
        assert!(result.energy >= 0.0 && result.penetration >= 0.0);
        assert!((0.0..=1.0).contains(&result.fall_rate));
    }

    #[test]
    fn a_zero_controller_tracks_the_standing_clip_better_than_a_random_one() {
        let mut e = env(1);
        let mut zero = Zero;
        let quiet = evaluate(&mut e, &mut zero, 40);
        struct Random(Lcg);
        impl Controller for Random {
            fn act(&mut self, _obs: &[f32], out: &mut [f32]) {
                out.iter_mut().for_each(|v| *v = self.0.range(-1.0, 1.0));
            }
        }
        let mut e = env(1);
        let mut noisy = Random(Lcg(23));
        let loud = evaluate(&mut e, &mut noisy, 40);
        // On `stand` the zero action *is* the oracle, so this is a decrease and not a bar.
        assert!(
            quiet.tracking_error < loud.tracking_error,
            "{} vs {}",
            quiet.tracking_error,
            loud.tracking_error
        );
        assert!(quiet.energy < loud.energy);
    }

    /// The fall that ends an episode is the one frame a vectorised environment has already
    /// reset past, so [`Evaluator::note_termination`] is the only thing that can put it in
    /// the rate. Driven directly, because no policy can produce a fall on this backend — see
    /// the next test.
    #[test]
    fn a_noted_fall_reaches_the_fall_rate_and_the_frame_count() {
        let fall = FallOptions::default();
        let mut eval = Evaluator::new(fall.ground_y, fall);
        let body = Body::canonical();
        let clip = stand(&body.rig, 4);
        let reference = clip.pose(0);
        let state = BodyState::from_pose(&body, reference);
        let action = vec![0.0f32; 3 * body.joints.len()];
        for _ in 0..3 {
            eval.observe(&body, &state, &state, &[], reference, &action);
        }
        eval.note_termination(TerminationReason::Fall);
        eval.note_termination(TerminationReason::TimeLimit);
        let e = eval.finish();
        assert_eq!(e.frames, 5, "every frame counts, measured or not");
        assert!((e.fall_rate - 1.0 / 5.0).abs() < 1e-6, "{}", e.fall_rate);
        // The means are over the three frames there was a state to measure, so a
        // terminated frame does not dilute them towards zero.
        assert_eq!(e.tracking_error, 0.0);
    }

    /// Why the test above has to drive the accumulator by hand. Recorded as a test so that it
    /// starts failing the day a real solver lands and the claim stops being true.
    #[test]
    fn no_policy_falls_on_the_kinematic_backend_so_its_fall_rate_is_always_zero() {
        let body = Body::canonical();
        let clip = stand(&body.rig, 60);
        let cfg = TrackingEnvConfig {
            window: 1,
            reference_state_init: false,
            termination: Termination {
                max_steps: 400,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut e =
            TrackingEnv::new(KinematicBackend::new(body, 1), clip, cfg).expect("a valid env");
        struct Saturated;
        impl Controller for Saturated {
            fn act(&mut self, _obs: &[f32], out: &mut [f32]) {
                out.iter_mut().for_each(|v| *v = 1.0);
            }
        }
        let result = evaluate(&mut e, &mut Saturated, 300);
        // `KinematicBackend` lifts the whole body out of the ground plane, so the root
        // cannot sink however the legs fold, and nothing rotates the free base, so it cannot
        // tilt: both of `FallOptions`' criteria are out of reach. The episode fails on
        // tracking error instead, which `Evaluation` does not count as a fall.
        assert_eq!(result.fall_rate, 0.0, "{result:?}");
        assert!(result.tracking_error > 0.0, "{result:?}");
        assert!(result.is_finite());
        assert_eq!(result.frames, 300, "every frame counts, measured or not");
    }

    #[test]
    fn the_style_curve_has_one_entry_per_temperature_and_restores_the_style() {
        let mut e = env(1);
        let before = e.config().style.clone();
        let mut zero = Zero;
        let curve = plausibility_vs_s(&mut e, &mut zero, 10, &[0.0, 0.5, 1.0]);
        assert_eq!(curve.len(), 3);
        assert_eq!(
            curve.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            vec![0.0, 0.5, 1.0]
        );
        assert!(curve.iter().all(|(_, e)| e.is_finite()));
        assert_eq!(e.config().style, before);
        // The metrics are not style-dependent — they measure the body, not the reward — so
        // the curve's value is in the policy's response to `s`, not in a rescaled metric.
        assert_eq!(curve[0].1.tracking_error, curve[2].1.tracking_error);
    }

    #[test]
    fn the_episode_fall_rate_counts_endings_not_frames() {
        assert_eq!(fall_rate_by_episode(&[]), 0.0);
        assert_eq!(fall_rate_by_episode(&[None, None]), 0.0);
        assert_eq!(
            fall_rate_by_episode(&[
                Some(TerminationReason::Fall),
                Some(TerminationReason::TimeLimit),
                None
            ]),
            0.5
        );
    }
}
