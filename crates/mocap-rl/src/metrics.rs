//! The evaluation harness: what a policy, or a replay, actually did.
//!
//! The six numbers in [`Evaluation`] are the ones the SPEC asks for, and every physical one is
//! `mocap_physics::metrics`' own function rather than a second implementation of it — a
//! plausibility measure that disagrees with the reward's measure of the same thing would be
//! worse than no measure at all.
//!
//! **`fall_rate` is not a number on every backend** (`RL-8`). `mocap_physics::KinematicBackend`
//! resolves ground contact by lifting the whole body out of the plane and nothing in it
//! rotates the free base, so neither of `FallOptions`' criteria can be reached and no policy
//! can fall: the fraction of frames the body was down is *structurally* zero there, and a zero
//! in a report is indistinguishable from a good result. So a backend declares whether a fall
//! is reachable at all and [`Evaluation::fall_rate`] is a [`FallRate`], which is either
//! `Measured` or `NotMeasurable` with the reason.
//!
//! The declaration is `mocap_physics::PhysicsBackend::fall_reachability` — on the trait, next
//! to the rest of what a backend says about itself (`RL-11`/`PHY-9`). It used to be a *local*
//! `FallCapable` trait here with one implementation, which meant a backend written anywhere
//! else could reach a consumer that had never been told whether falls happen in it; that trait
//! is **deleted**, not kept in parallel, and [`FallReachability`] is re-exported from
//! `mocap-physics` so a caller reading an [`Evaluation`] does not have to reach for the other
//! crate. Any `PhysicsBackend` can now be evaluated, and one that declares nothing answers
//! `Unreachable` rather than defaulting to a measurable zero.
//!
//! [`plausibility_vs_s`] sweeps the style temperature and returns the curve, which is the
//! plot `mocap-style`'s SPEC wants: how much physical plausibility a given amount of style
//! costs. The curve is only as meaningful as the policy that produced it, and no policy
//! trained in this repository is a validated result.

use crate::clips::Clip;
use crate::env::{TrackingEnv, VecEnv};
use crate::episode::TerminationReason;
use crate::export::{Discard, ExportConfig, FrameDebug, FrameMetrics, RolloutSink, RolloutStep};
use crate::reward::{RewardInput, RewardWeights, rotation_error};
use mocap_core::math::{Quat, distance};
use mocap_core::pose::Pose;
use mocap_nn::norm::RunningNorm;
use mocap_nn::policy::ActorCritic;
use mocap_physics::{
    Body, BodyState, ContactPoint, FallOptions, PhysicsBackend, fallen, foot_skate,
    penetration_depth,
};

/// A backend's own declaration of whether a fall is reachable in it, from
/// `mocap_physics::PhysicsBackend::fall_reachability` (`RL-11`/`PHY-9`). Re-exported because
/// it is what [`FallRate`] is built from, so a report reading an [`Evaluation`] needs the name.
pub use mocap_physics::{FallReachability, KINEMATIC_CANNOT_FALL};
use mocap_style::StyleParams;

/// The fraction of frames a body counted as down, or the reason that fraction would be a
/// structural zero.
///
/// There is no `f32` to read out of a `NotMeasurable`: `measured` returns an `Option`, and a
/// report that wants a number has to say what it does with the absence of one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FallRate {
    /// Frames the body counted as down over frames measured, on a backend where a fall is
    /// reachable.
    Measured(f32),
    NotMeasurable {
        why: &'static str,
    },
}

impl FallRate {
    /// The rate, or `None` when the backend cannot fall.
    pub fn measured(&self) -> Option<f32> {
        match self {
            FallRate::Measured(v) => Some(*v),
            FallRate::NotMeasurable { .. } => None,
        }
    }

    pub fn is_measurable(&self) -> bool {
        self.measured().is_some()
    }

    /// `v` on a reachable backend, `NotMeasurable` otherwise.
    pub fn of(reachability: FallReachability, v: f32) -> FallRate {
        match reachability {
            FallReachability::Reachable => FallRate::Measured(v),
            FallReachability::Unreachable(why) => FallRate::NotMeasurable { why },
        }
    }
}

impl Default for FallRate {
    /// Not a zero: an `Evaluation` nothing has been folded into has not measured a fall rate
    /// of nought, it has not measured one.
    fn default() -> FallRate {
        FallRate::NotMeasurable {
            why: "nothing has been measured yet",
        }
    }
}

impl std::fmt::Display for FallRate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FallRate::Measured(v) => write!(f, "{v:.4}"),
            FallRate::NotMeasurable { why } => write!(f, "not measurable: {why}"),
        }
    }
}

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
    /// Fraction of frames on which the body counted as down — or [`FallRate::NotMeasurable`]
    /// on a backend where a fall cannot happen at all (`RL-8`). Frames, not episodes: a replay
    /// has no episodes, and this way the same number means the same thing either way. A frame
    /// whose episode ended in a fall counts, which is why [`Evaluator::note_termination`]
    /// exists — that frame is the one a vectorised environment has already reset past.
    pub fall_rate: FallRate,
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
            self.fall_rate.measured().unwrap_or(0.0),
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
    reachability: FallReachability,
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
    /// `reachability` is the backend's own answer to whether a fall can happen
    /// (`mocap_physics::PhysicsBackend::fall_reachability`); it decides whether
    /// [`Evaluation::fall_rate`] is a number.
    pub fn new(ground_y: f32, fall: FallOptions, reachability: FallReachability) -> Evaluator {
        Evaluator {
            ground_y,
            fall,
            reachability,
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
    ///
    /// `reference` is the frame the state is judged against — the pose **and** what that
    /// frame plants, as [`crate::episode::terminated`] takes it, so the two paths cannot come
    /// to different conclusions about the same clip. The support gates the fall count for the
    /// reason it gates the termination (`RL-9`): a sit's reference root is on the floor and a
    /// crawl's is pitched a right angle, so `fallen` answers yes on a perfect track of either
    /// and a fall rate over such a clip would be a measurement of the clip's name rather than
    /// of the motion. On a [`Support::Grounded`](crate::obs::Support::Grounded) reference the
    /// frame is not counted as a fall; on anything else, including a flight phase, nothing
    /// changed, and neither did a reference that states no support at all (`RL-13`): the fall
    /// count is gated on a positive `Grounded` claim, exactly as the termination is, so the
    /// two paths cannot come to different conclusions about a quiet clip either.
    ///
    /// Returns what it measured about this one frame, which is the per-frame debug view
    /// (`RL-7`): every number in a [`FrameMetrics`] is one this function already computed to
    /// fold into the run's means, and used to discard. A caller that only wants the summary
    /// ignores the return.
    pub fn observe(
        &mut self,
        body: &Body,
        previous: &BodyState,
        state: &BodyState,
        contacts: &[ContactPoint],
        reference: crate::episode::Reference,
        action: &[f32],
    ) -> FrameMetrics {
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
                .pose
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            rotation += rotation_error(have, want);
        }
        let tracking_error = rotation / n;
        let root_drift = distance(state.root.translation, reference.pose.root_position);
        self.tracking += tracking_error;
        self.drift += root_drift;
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
                target: reference.pose,
                target_velocity: &[],
                confidence: &[],
                action,
                previous_action: &[],
                style: &style,
            },
            &self.weights,
        );
        self.energy += terms.energy;
        if reference.support != Some(crate::obs::Support::Grounded)
            && fallen(body, state, &self.fall)
        {
            self.falls += 1;
        }
        FrameMetrics {
            tracking_error,
            root_drift,
            terms,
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
            fall_rate: FallRate::of(self.reachability, self.falls as f32 / total),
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
///
/// Nothing is exported: see [`evaluate_exported`] for the run that can be looked at.
pub fn evaluate<B: PhysicsBackend>(
    env: &mut TrackingEnv<B>,
    controller: &mut dyn Controller,
    steps: usize,
) -> Evaluation {
    evaluate_exported(
        env,
        controller,
        steps,
        &ExportConfig::default(),
        &mut Discard,
    )
}

/// As [`evaluate`], handing every control step to `sink` as it happens (`RL-7`).
///
/// The summary is identical: this is the same loop, and `evaluate` is this function with a
/// [`Discard`] sink. What the sink receives per step is the achieved pose of every
/// environment that still had one — [`BodyState::to_pose`], which round-trips — as a
/// [`crate::export::RolloutStep`] whose frame a Take can carry, plus one
/// [`crate::export::FrameDebug`] per environment. A sink that does not want frames
/// ([`RolloutSink::wants_frames`]) costs nothing: no pose is converted and no observation is
/// built.
///
/// The debug records carry the **environment's own** reward terms, the ones the policy was
/// judged by, including confidence weighting and the learned plausibility term — not a second
/// measurement of the same quantities.
pub fn evaluate_exported<B: PhysicsBackend>(
    env: &mut TrackingEnv<B>,
    controller: &mut dyn Controller,
    steps: usize,
    export: &ExportConfig,
    sink: &mut dyn RolloutSink,
) -> Evaluation {
    let envs = env.envs();
    let obs_dim = env.obs_dim();
    let action_dim = env.action_dim();
    let ground_y = env.config().termination.fall.ground_y;
    let fall = env.config().termination.fall;
    let mut eval = Evaluator::new(ground_y, fall, env.backend().fall_reachability());
    let mut actions = vec![0.0f32; envs * action_dim];
    let mut obs: Vec<f32> = env.reset().to_vec();
    // Planted-on-both-frames contacts, per environment.
    let mut planted: Vec<Vec<ContactPoint>> = vec![Vec::new(); envs];
    for (e, p) in planted.iter_mut().enumerate() {
        *p = env.backend().contacts(e).to_vec();
    }

    let wants_frames = sink.wants_frames();
    let mut debug: Vec<FrameDebug> = vec![FrameDebug::default(); envs];
    let mut poses: Vec<(usize, Pose)> = Vec::new();

    for step in 0..steps {
        for e in 0..envs {
            let row = e * action_dim;
            controller.act(
                &obs[e * obs_dim..(e + 1) * obs_dim],
                &mut actions[row..row + action_dim],
            );
        }
        let before: Vec<BodyState> = (0..envs).map(|e| env.backend().state(e).clone()).collect();
        let references: Vec<Pose> = (0..envs).map(|e| env.reference(e).clone()).collect();
        // The clip frame each environment was judged against on *this* step: by the time the
        // step has returned, a running environment has advanced and a terminated one has
        // reset, so neither can be asked afterwards.
        let reference_frames: Vec<usize> = (0..envs).map(|e| env.frame(e)).collect();
        let was = planted.clone();
        let out = env.step(&actions);
        let reasons: Vec<Option<TerminationReason>> = out.reasons.to_vec();
        let rewards: Vec<f32> = out.rewards.to_vec();
        let terms: Vec<crate::reward::RewardTerms> = out.terms.to_vec();
        obs.clear();
        obs.extend_from_slice(out.obs);
        poses.clear();

        for e in 0..envs {
            let now = env.backend().contacts(e).to_vec();
            // A contact counts as planted only if the same link was touching on both frames;
            // one that has just touched down cannot have slid.
            let both: Vec<ContactPoint> = now
                .iter()
                .copied()
                .filter(|c| was[e].iter().any(|p| p.link == c.link))
                .collect();
            let measured = match reasons[e] {
                // Done: the environment has already reset, so the state that ended the
                // episode is gone. Count the frame and why it ended, and measure nothing.
                Some(reason) => {
                    eval.note_termination(reason);
                    FrameMetrics::default()
                }
                None => {
                    let m = eval.observe(
                        env.backend().body(),
                        &before[e],
                        env.backend().state(e),
                        &both,
                        crate::episode::Reference::new(
                            &references[e],
                            env.clip().contacts_at(reference_frames[e]).support(),
                        ),
                        &actions[e * action_dim..(e + 1) * action_dim],
                    );
                    if wants_frames {
                        poses.push((e, env.backend().state(e).to_pose(env.backend().body())));
                    }
                    m
                }
            };
            debug[e] = FrameDebug {
                env: e,
                step,
                reference_frame: reference_frames[e],
                reward: Some(rewards[e]),
                terms: terms[e],
                terms_are_weighted: true,
                tracking_error: measured.tracking_error,
                root_drift: measured.root_drift,
                terminated: reasons[e],
            };
            planted[e] = now;
        }

        let frame = if wants_frames {
            crate::export::step_frame(export, &env.backend().body().rig, step, &poses, &debug)
        } else {
            mocap_core::stream::Frame::new(export.session_id.clone(), step as u64, 0.0)
        };
        sink.step(RolloutStep {
            step,
            frame,
            debug: &debug,
        });
    }
    eval.finish()
}

/// A kinematic replay of `clip` on `body`: the body *is* the clip, frame by frame.
///
/// No simulation and no policy, so this is the floor every metric is measured against. A
/// clip that is itself physically consistent reads zero skate, zero drift and no falls.
pub fn replay(body: &Body, clip: &Clip) -> Evaluation {
    replay_exported(body, clip, &ExportConfig::default(), &mut Discard)
}

/// What is planted on frame `i` of `clip`, for the measures a replay takes over a *pair* of
/// frames — the foot skate above all.
///
/// The clip's own flags when it states them, and otherwise ([`crate::clips::ClipContacts`],
/// `RL-13`) what the frame itself has on the floor: `crate::clips::planted_on_floor` over the
/// pose, the same measured-rather-than-declared contact set `crate::clips::sit` records its own
/// flags with, at the same millimetre tolerance.
///
/// **Why measure rather than report nothing.** A clip that states no contacts used to
/// synthesise no contacts here, and [`mocap_physics::foot_skate`] over an empty contact set is
/// `0.0` — so an unstated clip read as a clean bill of health on the one metric that is about
/// contacts sliding, over a run in which nothing was ever measured. A replay is the one place
/// the derivation is not a guess: the state **is** the clip, frame for frame, so what the pose
/// has on the floor is a measurement of the very body the skate is measured on. The fall gate
/// is not derived this way — see [`crate::episode::terminated`]: suspending a termination
/// criterion needs a claim the clip actually made.
fn planted(body: &Body, clip: &Clip, i: usize) -> [bool; crate::obs::CONTACTS] {
    match clip.contacts_at(i).stated() {
        Some(f) => f,
        None => crate::clips::planted_on_floor(body, clip.pose(i), crate::clips::PLANTED_TOLERANCE),
    }
}

/// As [`replay`], handing every frame to `sink` (`RL-7`).
///
/// The controller-free path: there is no policy and no environment, so a record's `reward` is
/// `None` and its terms are the evaluator's own unweighted reading
/// ([`FrameDebug::terms_are_weighted`] is false). A replay has no episodes either, so no
/// record is ever terminated.
///
/// `export.dt` is ignored in favour of the clip's own interval: the frames a replay exports
/// *are* the clip's, and timing them by anything else would misreport the motion.
pub fn replay_exported(
    body: &Body,
    clip: &Clip,
    export: &ExportConfig,
    sink: &mut dyn RolloutSink,
) -> Evaluation {
    let export = ExportConfig::new(export.session_id.clone(), clip.dt() as f64);
    let wants_frames = sink.wants_frames();
    let fall = FallOptions::default();
    // A replay has no backend: the state *is* the clip, so a clip whose pose satisfies
    // `fallen` reports a fall, and the rate is a measurement of the clip — except on a frame
    // the clip itself says is resting on something that is not a foot, where `fallen`'s two
    // root criteria cannot tell a sit from a collapse (`RL-9`, `Evaluator::observe`). A clip
    // that says nothing has made no such claim, so its frames are judged on the root as any
    // other frame is, and a replay of a grounded clip that dropped its contacts reports a
    // fall rate of one — a measurement of the silence, and the loud end of `RL-13`.
    let mut eval = Evaluator::new(fall.ground_y, fall, FallReachability::Reachable);
    let action = vec![0.0f32; 3 * body.joints.len()];
    let links = crate::obs::contact_links(body);
    for i in 1..clip.len() {
        let previous = BodyState::from_pose(body, clip.pose(i - 1));
        let state = BodyState::from_pose(body, clip.pose(i));
        let mut contacts = Vec::new();
        let (now, before) = (planted(body, clip, i), planted(body, clip, i - 1));
        for (k, link) in links.iter().enumerate() {
            if let Some(l) = *link
                && now[k]
                && before[k]
            {
                // Only the points of the link that are on the floor. For a foot that is every
                // one it has; for a crawl's thigh it is one of two (`RL-12`): a capsule has a
                // sphere at each end, the one at the hip is half a metre up and moving at the
                // body's own speed, and counting it would report the crawl's speed as skate.
                contacts.extend(
                    mocap_physics::metrics::ground_contacts(
                        body,
                        &state,
                        l,
                        body.total_mass * 9.81,
                    )
                    .into_iter()
                    .filter(|c| c.position[1] <= fall.ground_y + crate::clips::PLANTED_TOLERANCE),
                );
            }
        }
        let measured = eval.observe(
            body,
            &previous,
            &state,
            &contacts,
            crate::episode::Reference::new(clip.pose(i), clip.contacts_at(i).support()),
            &action,
        );
        // Step `i - 1` of the export: a replay measures frame 1 onwards, because the first
        // frame has no previous frame to have slid from.
        let step = i - 1;
        let debug = [FrameDebug {
            env: 0,
            step,
            reference_frame: i,
            reward: None,
            terms: measured.terms,
            terms_are_weighted: false,
            tracking_error: measured.tracking_error,
            root_drift: measured.root_drift,
            terminated: None,
        }];
        let frame = if wants_frames {
            let poses = [(0usize, state.to_pose(body))];
            crate::export::step_frame(&export, &body.rig, step, &poses, &debug)
        } else {
            mocap_core::stream::Frame::new(export.session_id.clone(), step as u64, 0.0)
        };
        sink.step(RolloutStep {
            step,
            frame,
            debug: &debug,
        });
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
///
/// `reachability` is the backend's declaration, for the same reason as there: a run with no
/// episode in it, and a run on a backend that cannot fall, both have no rate to report rather
/// than a rate of zero.
pub fn fall_rate_by_episode(
    reasons: &[Option<TerminationReason>],
    reachability: FallReachability,
) -> FallRate {
    let episodes = reasons.iter().filter(|r| r.is_some()).count();
    if episodes == 0 {
        return FallRate::NotMeasurable {
            why: "no episode ended in this run",
        };
    }
    let falls = reasons
        .iter()
        .filter(|r| **r == Some(TerminationReason::Fall))
        .count();
    FallRate::of(reachability, falls as f32 / episodes as f32)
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
        let clip = walk(&body, 1, 0.4);
        let e = replay(&body, &clip);
        assert_eq!(e.frames, clip.len() - 1);
        // The body *is* the clip, so there is nothing to track and nothing drifts.
        assert_eq!(e.tracking_error, 0.0);
        assert_eq!(e.root_drift, 0.0);
        // A replay's state *is* the clip, so a fall is reachable here and reads zero.
        assert_eq!(e.fall_rate, FallRate::Measured(0.0));
        // Skate: f32 rounding in the local-to-world round trip, not motion.
        assert!(e.foot_skate < 1e-5, "{}", e.foot_skate);
        assert!(e.is_finite());
    }

    /// A replay of a `crawl` measures the knee the thigh rests on and not the hip above it
    /// (`RL-12`).
    ///
    /// A planted thigh is the first planted link here with a collision sphere that is not on
    /// the floor: a capsule has one at each end, and the hip's travels with the body. Read
    /// over both, a perfect replay of `crawl(body, 2, 0.3)` would report **8.4 mm** of skate a
    /// frame — which is most of the 10 mm a frame the clip crawls at, and nothing to do with a
    /// contact. Read over the points that are on the floor it reports the f32 round trip, as a
    /// walk does. The fall rate is a measured zero for the reason `RL-9` gave: every frame's
    /// reference is itself on the ground, at a root tilt of 1.5629 rad.
    #[test]
    fn a_replay_of_a_crawl_measures_the_knee_on_the_floor_and_not_the_hip_above_it() {
        let body = Body::canonical();
        let clip = crate::clips::crawl(&body, 2, 0.3);
        let e = replay(&body, &clip);
        assert_eq!(e.frames, clip.len() - 1);
        assert_eq!(e.tracking_error, 0.0);
        assert_eq!(e.root_drift, 0.0);
        assert_eq!(e.fall_rate, FallRate::Measured(0.0));
        assert!(e.foot_skate < 1e-5, "{}", e.foot_skate);
        assert!(e.penetration < 1e-6, "{}", e.penetration);

        // What the hip's sphere would have added, on one planted frame.
        let thigh = crate::obs::CONTACT_BONES
            .iter()
            .position(|b| *b == "thigh_l")
            .expect("a contact slot");
        let link = crate::obs::contact_links(&body)[thigh].expect("thigh_l is a link");
        let flags = |i: usize| clip.contacts_at(i).stated().expect("a generated clip");
        assert!(flags(4)[thigh] && flags(5)[thigh]);
        let before = BodyState::from_pose(&body, clip.pose(4));
        let now = BodyState::from_pose(&body, clip.pose(5));
        let both = mocap_physics::metrics::ground_contacts(&body, &now, link, 1.0);
        assert_eq!(both.len(), 2, "a capsule has a sphere at each end");
        let with_the_hip = foot_skate(&body, &before, &now, &both);
        assert!(
            (with_the_hip - 8.4e-3).abs() < 5e-4,
            "the hip's sphere reads {with_the_hip} m"
        );
    }

    #[test]
    fn an_injected_one_centimetre_slide_reads_as_one_centimetre_of_skate() {
        let body = Body::canonical();
        let clip = stand(&body, 4);
        let fall = FallOptions::default();
        let mut eval = Evaluator::new(fall.ground_y, fall, FallReachability::Reachable);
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
        eval.observe(
            &body,
            &previous,
            &state,
            &contacts,
            crate::episode::Reference::on_feet(reference),
            &action,
        );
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
        let clip = stand(&body, 40);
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
        // This backend cannot fall, so there is no number to put in a range (`RL-8`).
        assert!(!result.fall_rate.is_measurable(), "{}", result.fall_rate);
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
        let mut eval = Evaluator::new(fall.ground_y, fall, FallReachability::Reachable);
        let body = Body::canonical();
        let clip = stand(&body, 4);
        let reference = clip.pose(0);
        let state = BodyState::from_pose(&body, reference);
        let action = vec![0.0f32; 3 * body.joints.len()];
        for _ in 0..3 {
            eval.observe(
                &body,
                &state,
                &state,
                &[],
                crate::episode::Reference::on_feet(reference),
                &action,
            );
        }
        eval.note_termination(TerminationReason::Fall);
        eval.note_termination(TerminationReason::TimeLimit);
        let e = eval.finish();
        assert_eq!(e.frames, 5, "every frame counts, measured or not");
        let rate = e
            .fall_rate
            .measured()
            .expect("a reachable backend reports a number");
        assert!((rate - 1.0 / 5.0).abs() < 1e-6, "{}", e.fall_rate);
        // The means are over the three frames there was a state to measure, so a
        // terminated frame does not dilute them towards zero.
        assert_eq!(e.tracking_error, 0.0);
    }

    /// Why the test above has to drive the accumulator by hand, and `RL-8`'s whole claim:
    /// a saturated policy on this backend produces **no** fall, and what the evaluation
    /// reports for it is *not measurable* rather than zero. Recorded as a test so that it
    /// starts failing the day a real solver lands and the claim stops being true.
    #[test]
    fn a_backend_that_cannot_fall_reports_no_fall_rate_rather_than_a_zero() {
        let body = Body::canonical();
        let clip = stand(&body, 60);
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
        assert_eq!(
            e.backend().fall_reachability(),
            FallReachability::Unreachable(KINEMATIC_CANNOT_FALL)
        );
        let result = evaluate(&mut e, &mut Saturated, 300);
        // `KinematicBackend` lifts the whole body out of the ground plane, so the root
        // cannot sink however the legs fold, and nothing rotates the free base, so it cannot
        // tilt: both of `FallOptions`' criteria are out of reach. The episode fails on
        // tracking error instead, which `Evaluation` does not count as a fall — and the
        // structural zero that would come of counting is not reportable as a number.
        assert_eq!(
            result.fall_rate,
            FallRate::NotMeasurable {
                why: KINEMATIC_CANNOT_FALL
            },
            "{result:?}"
        );
        assert_eq!(result.fall_rate.measured(), None);
        assert!(
            result.fall_rate.to_string().starts_with("not measurable:"),
            "{}",
            result.fall_rate
        );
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
        let open = FallReachability::Reachable;
        // No episode ended: nothing to report, and in particular not a zero.
        assert!(!fall_rate_by_episode(&[], open).is_measurable());
        assert!(!fall_rate_by_episode(&[None, None], open).is_measurable());
        assert_eq!(
            fall_rate_by_episode(
                &[
                    Some(TerminationReason::Fall),
                    Some(TerminationReason::TimeLimit),
                    None
                ],
                open
            ),
            FallRate::Measured(0.5)
        );
        // And on a backend that cannot fall, the same endings are not a rate either.
        assert!(
            !fall_rate_by_episode(
                &[Some(TerminationReason::TrackingError)],
                FallReachability::Unreachable(KINEMATIC_CANNOT_FALL)
            )
            .is_measurable()
        );
    }

    /// `RL-11`/`PHY-9`: the declaration is the **backend's**, on
    /// `mocap_physics::PhysicsBackend`, so a backend this crate has never heard of can be
    /// handed to the harness — and one that declares nothing is reported as not having
    /// answered rather than as a backend in which nothing fell. There is no local
    /// `FallCapable` left to implement, which is what makes this backend evaluable at all.
    #[test]
    fn a_backend_that_declares_nothing_about_falls_is_evaluated_and_reports_no_rate() {
        /// Delegates every method and overrides `fall_reachability` for none of them.
        struct Undeclared(KinematicBackend);
        impl PhysicsBackend for Undeclared {
            type Error = mocap_physics::PhysicsError;
            fn body(&self) -> &Body {
                self.0.body()
            }
            fn envs(&self) -> usize {
                self.0.envs()
            }
            fn reset(&mut self, env: usize, state: &BodyState) {
                self.0.reset(env, state);
            }
            fn set_state(&mut self, env: usize, state: &BodyState) {
                self.0.set_state(env, state);
            }
            fn state(&self, env: usize) -> &BodyState {
                self.0.state(env)
            }
            fn step(
                &mut self,
                actions: &[mocap_physics::Action],
                dt: f32,
            ) -> Result<(), Self::Error> {
                self.0.step(actions, dt)
            }
            fn contacts(&self, env: usize) -> &[ContactPoint] {
                self.0.contacts(env)
            }
        }

        let body = Body::canonical();
        let clip = stand(&body, 40);
        let backend = Undeclared(KinematicBackend::new(body, 1));
        assert_eq!(
            backend.fall_reachability(),
            FallReachability::Unreachable(mocap_physics::UNDECLARED_FALL_REACHABILITY),
            "the trait's default is the answer that cannot be mistaken for a measurement"
        );
        let cfg = TrackingEnvConfig {
            window: 1,
            termination: Termination {
                max_steps: 60,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut e = TrackingEnv::new(backend, clip, cfg).expect("a valid env");
        let result = evaluate(&mut e, &mut Zero, 20);
        assert!(!result.fall_rate.is_measurable(), "{}", result.fall_rate);
        assert!(
            result.fall_rate.to_string().contains("does not declare"),
            "{}",
            result.fall_rate
        );
        assert!(result.is_finite());
    }

    /// `RL-13`, the skate metric's half: a clip that states no contacts is measured against
    /// the **floor** rather than against an empty contact set.
    ///
    /// The clip is `stand` slid 1 cm along +X per frame with both feet left on the floor, so
    /// every frame plants the feet and the toes and every pair of frames slides a centimetre.
    /// Stated, the replay reads 0.0100 m. Unstated it reads the same number bit-for-bit,
    /// because `clips::planted_on_floor` recovers exactly the set the flags claimed; before
    /// `RL-13` it read **0.0** — `foot_skate` over no contacts at all — which is a clean bill
    /// of health on the one metric that is about contacts sliding.
    #[test]
    fn a_clip_that_states_no_contacts_has_its_skate_measured_against_the_floor() {
        let body = Body::canonical();
        let mut stated = stand(&body, 5);
        stated.periodic = false;
        for (i, f) in stated.frames.iter_mut().enumerate() {
            f.root_position[0] += 0.01 * i as f32;
        }
        let mut unstated = stated.clone();
        unstated.contacts.clear();
        assert!(stated.states_contacts());
        assert!(!unstated.states_contacts());
        assert_eq!(
            unstated.contacts_at(0),
            crate::clips::ClipContacts::Unstated
        );

        let with = replay(&body, &stated);
        let without = replay(&body, &unstated);
        assert!(
            (with.foot_skate - 0.01).abs() < 1e-6,
            "the stated clip slides a centimetre a frame: {}",
            with.foot_skate
        );
        assert_eq!(
            without.foot_skate, with.foot_skate,
            "the floor and the flags are the same contact set on this clip"
        );
        // What it used to answer: no contacts synthesised, so nothing measured, reported as a
        // worst-case slide of nought.
        let empty_contacts = {
            let fall = FallOptions::default();
            let mut eval = Evaluator::new(fall.ground_y, fall, FallReachability::Reachable);
            let action = vec![0.0f32; 3 * body.joints.len()];
            for i in 1..unstated.len() {
                eval.observe(
                    &body,
                    &BodyState::from_pose(&body, unstated.pose(i - 1)),
                    &BodyState::from_pose(&body, unstated.pose(i)),
                    &[],
                    crate::episode::Reference::new(unstated.pose(i), None),
                    &action,
                );
            }
            eval.finish().foot_skate
        };
        assert_eq!(empty_contacts, 0.0, "the zero RL-13 removed");
    }

    /// The default is not a zero. An `Evaluation` nothing has been folded into has measured
    /// no fall rate, which is a different claim from "no falls".
    #[test]
    fn a_default_evaluation_has_no_fall_rate_rather_than_a_zero_one() {
        let e = Evaluation::default();
        assert!(!e.fall_rate.is_measurable(), "{}", e.fall_rate);
        assert_eq!(e.fall_rate.measured(), None);
        assert!(e.is_finite());
        assert_eq!(e.frames, 0);
    }
}
