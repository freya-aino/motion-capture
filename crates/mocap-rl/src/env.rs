//! The tracking environment: a batch of bodies following one reference clip.
//!
//! [`TrackingEnv`] sits over any [`PhysicsBackend`] and joins the pieces of this crate into
//! the loop PPO needs — observation in, flat action out, reward and done back. It is
//! vectorised because the backends are: `envs()` bodies share one [`mocap_physics::Body`] and
//! step together.
//!
//! The convention [`VecEnv::step`] follows is the usual vectorised one: `rewards`, `dones`
//! and `terms` describe the step that just finished, while the observation of an environment
//! that is done is already the **first observation of its next episode**. A learner that
//! needs the final observation of an episode must read it before stepping.
//!
//! What the environment cannot do is make up for the backend. With
//! [`mocap_physics::KinematicBackend`] the root is integrated ballistically and no action
//! touches it, so a policy here can track a clip's *joint rotations* and cannot track a
//! clip's root trajectory at all. That is a property of the stand-in backend, not of the
//! task, and no test in this crate pretends otherwise.

use crate::RlError;
use crate::action::ActionLayout;
use crate::clips::Clip;
use crate::episode::{Reference, Termination, TerminationReason, reference_state, terminated};
use crate::noise::Corruption;
use crate::obs::{ObsContext, ObsLayout};
use crate::prior::{MotionPrior, PriorLayout, WindowBuffer};
use crate::reward::{RewardInput, RewardTerms, RewardWeights, evaluate};
use mocap_core::pose::Pose;
use mocap_data::rng::Rng;
use mocap_physics::{Action, BodyState, PhysicsBackend};
use mocap_style::StyleParams;

/// What one [`VecEnv::step`] produced. Every slice is `envs()` long except `obs`, which is
/// `envs() * obs_dim` row-major.
#[derive(Clone, Copy, Debug)]
pub struct StepOut<'a> {
    pub obs: &'a [f32],
    pub rewards: &'a [f32],
    pub dones: &'a [bool],
    /// Why each environment ended, `None` where it did not.
    pub reasons: &'a [Option<TerminationReason>],
    /// The reward's nine errors per environment, so an evaluation harness or a training loop
    /// can report tracking error without recomputing it.
    pub terms: &'a [RewardTerms],
}

/// The interface a learner sees: flat observations in, flat actions out.
pub trait VecEnv {
    fn envs(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    /// Start every environment on a new episode and return the first observations,
    /// `envs() * obs_dim` row-major.
    fn reset(&mut self) -> &[f32];
    /// Apply `envs() * action_dim` action values and advance by one control step.
    fn step(&mut self, actions: &[f32]) -> StepOut<'_>;
}

/// How a [`TrackingEnv`] is configured.
#[derive(Clone, Debug)]
pub struct TrackingEnvConfig {
    /// Motion Intent frames the observation carries.
    pub window: usize,
    /// Control step, seconds.
    pub dt: f32,
    /// Physics steps per control step. The clip advances once per control step.
    pub substeps: usize,
    pub weights: RewardWeights,
    pub termination: Termination,
    pub style: StyleParams,
    /// Seeds the start-frame choice and the target corruption.
    pub seed: u64,
    /// Begin each episode at a random clip frame in that frame's pose and velocity. With it
    /// off, every episode starts at frame zero.
    pub reference_state_init: bool,
    /// Whether the observation carries a phase scalar.
    pub phase: bool,
    /// Ground every clip frame on the body when the clip is installed, through
    /// `mocap_physics::grounding` — the workspace's one definition of grounded (DEC-1). On by
    /// default. The procedural clips of [`crate::clips`] are generated grounded on the body
    /// they are built for, so this moves nothing for them; it is what keeps a clip from
    /// anywhere else from charging the policy for the gap between the clip and the floor. A
    /// clip grounded on the rig's lowest *joint* rather than on the body sits 1.5 cm low on
    /// the canonical body — 6.2 cm before `PHY-1` shrank the foot box.
    pub ground_clip_to_body: bool,
}

impl Default for TrackingEnvConfig {
    fn default() -> TrackingEnvConfig {
        TrackingEnvConfig {
            window: 4,
            dt: 1.0 / 30.0,
            substeps: 1,
            weights: RewardWeights::default(),
            termination: Termination::default(),
            style: StyleParams::default(),
            seed: 0,
            reference_state_init: true,
            phase: true,
            ground_clip_to_body: true,
        }
    }
}

/// A batch of bodies tracking one reference clip.
pub struct TrackingEnv<B: PhysicsBackend> {
    backend: B,
    clip: Clip,
    cfg: TrackingEnvConfig,
    obs_layout: ObsLayout,
    action_layout: ActionLayout,
    rng: Rng,
    /// Clip frame each environment's body should currently be in.
    frame: Vec<usize>,
    /// Control steps taken in the current episode.
    steps: Vec<usize>,
    /// The action applied on the previous step; empty at the start of an episode.
    previous_action: Vec<Vec<f32>>,
    /// The state before the last step, for skate and for an evaluation harness.
    previous: Vec<BodyState>,
    confidence: Vec<Vec<f32>>,
    corruption: Option<Corruption>,
    /// The learned plausibility term's other half: `None` means the term stays at zero
    /// ([`crate::prior`]).
    prior: Option<MotionPrior>,
    /// Rolling window of the frames each environment's body has produced, for the prior.
    windows: Vec<WindowBuffer>,
    obs: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<bool>,
    reasons: Vec<Option<TerminationReason>>,
    terms: Vec<RewardTerms>,
    decoded: Vec<Action>,
    /// Scratch for the intent window and the (possibly corrupted) target.
    intent: Vec<Pose>,
    target: Pose,
}

impl<B: PhysicsBackend> TrackingEnv<B> {
    /// Builds the environment. Fails on an empty clip or a non-positive step.
    pub fn new(
        backend: B,
        mut clip: Clip,
        cfg: TrackingEnvConfig,
    ) -> Result<TrackingEnv<B>, RlError> {
        if cfg.ground_clip_to_body {
            clip.ground(backend.body());
        }
        if clip.is_empty() {
            return Err(RlError::Invalid {
                what: "clip",
                why: "a reference clip needs at least one frame".into(),
            });
        }
        if !(cfg.dt.is_finite() && cfg.dt > 0.0) {
            return Err(RlError::Invalid {
                what: "dt",
                why: format!("must be finite and positive, got {}", cfg.dt),
            });
        }
        let envs = backend.envs();
        let body = backend.body();
        let mut obs_layout = ObsLayout::canonical(body, cfg.window);
        obs_layout.phase = cfg.phase;
        let action_layout = ActionLayout::canonical(body);
        let joints = action_layout.joints;
        let target = clip.pose(0).clone();
        let mut env = TrackingEnv {
            obs: vec![0.0; envs * obs_layout.len()],
            rewards: vec![0.0; envs],
            dones: vec![false; envs],
            reasons: vec![None; envs],
            terms: vec![RewardTerms::default(); envs],
            decoded: vec![Action::rest(body); envs],
            previous: vec![BodyState::rest(body); envs],
            confidence: vec![vec![1.0; joints]; envs],
            previous_action: vec![Vec::new(); envs],
            frame: vec![0; envs],
            steps: vec![0; envs],
            intent: vec![target.clone(); cfg.window],
            target,
            rng: Rng::from_parts(&[cfg.seed, 0xE5A1]),
            corruption: None,
            prior: None,
            windows: Vec::new(),
            obs_layout,
            action_layout,
            clip,
            cfg,
            backend,
        };
        env.reset();
        Ok(env)
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn clip(&self) -> &Clip {
        &self.clip
    }

    /// Swap in another clip: how the curriculum advances. Every environment restarts.
    pub fn set_clip(&mut self, mut clip: Clip) -> Result<(), RlError> {
        if clip.is_empty() {
            return Err(RlError::Invalid {
                what: "clip",
                why: "a reference clip needs at least one frame".into(),
            });
        }
        if self.cfg.ground_clip_to_body {
            clip.ground(self.backend.body());
        }
        self.clip = clip;
        self.reset();
        Ok(())
    }

    /// Corrupt the targets the observation and the confidences are built from, as the
    /// extraction system would ([`crate::noise`]). `None` means clean targets. The *reward*
    /// is always measured against the clean reference either way.
    pub fn set_corruption(&mut self, corruption: Option<Corruption>) {
        self.corruption = corruption;
        self.reset();
    }

    pub fn corruption(&self) -> Option<&Corruption> {
        self.corruption.as_ref()
    }

    /// Wire a learned motion prior into the reward, or take it out again.
    ///
    /// This is one half of the flag `RL-5` is behind; the other is
    /// [`RewardWeights::prior`]'s weight, which is `0.0` by default, so a prior wired in
    /// without a weight changes [`RewardTerms::prior`] and changes no reward. Every
    /// environment restarts, because the prior reads a window of recent frames and a window
    /// spanning a reset would describe motion that never happened.
    ///
    /// A prior trained in this repository is trained on procedural clips, which makes it
    /// wiring rather than a motion prior; [`crate::prior`] says so at length.
    pub fn set_prior(&mut self, prior: Option<MotionPrior>) {
        let envs = self.backend.envs();
        self.windows = match &prior {
            Some(p) => vec![WindowBuffer::new(p.layout()); envs],
            None => Vec::new(),
        };
        self.prior = prior;
        self.reset();
    }

    pub fn prior(&self) -> Option<&MotionPrior> {
        self.prior.as_ref()
    }

    /// The prior window layout this environment is judging against, if any.
    pub fn prior_layout(&self) -> Option<PriorLayout> {
        self.prior.as_ref().map(MotionPrior::layout)
    }

    /// Set the style the observation and the reward see. How the plausibility-versus-`s`
    /// curve ([`crate::metrics::plausibility_vs_s`]) is swept.
    pub fn set_style(&mut self, style: StyleParams) {
        self.cfg.style = style;
        for env in 0..self.backend.envs() {
            self.encode(env);
        }
    }

    pub fn obs_layout(&self) -> ObsLayout {
        self.obs_layout
    }

    pub fn action_layout(&self) -> ActionLayout {
        self.action_layout
    }

    pub fn config(&self) -> &TrackingEnvConfig {
        &self.cfg
    }

    /// The clip frame environment `env`'s body is being judged against.
    pub fn frame(&self, env: usize) -> usize {
        self.frame[env]
    }

    /// The state of `env` before the last step.
    pub fn previous_state(&self, env: usize) -> &BodyState {
        &self.previous[env]
    }

    /// The reference pose environment `env` is currently tracking, uncorrupted.
    pub fn reference(&self, env: usize) -> &Pose {
        self.clip.pose(self.frame[env])
    }

    /// Starts a fresh episode in `env` from a reference state.
    pub fn reset_env(&mut self, env: usize) {
        let start = if self.cfg.reference_state_init {
            self.rng.below(self.clip.len())
        } else {
            0
        };
        let state = reference_state(&self.clip, start, self.backend.body());
        self.backend.reset(env, &state);
        self.previous[env] = state;
        self.frame[env] = start;
        self.steps[env] = 0;
        self.previous_action[env].clear();
        self.confidence[env].iter_mut().for_each(|c| *c = 1.0);
        if let Some(c) = &mut self.corruption {
            c.reset(env);
        }
        if self.prior.is_some() {
            let state = self.backend.state(env).clone();
            self.windows[env].fill(self.backend.body(), &state);
        }
        self.prepare_targets(env);
        self.encode(env);
    }

    /// Fills the intent window and `target` for `env`, applying the corruption if there is
    /// one. The *reward* always uses the clean reference: a policy is judged on the motion it
    /// should have produced, not on the noisy measurement of it.
    fn prepare_targets(&mut self, env: usize) {
        let frame = self.frame[env];
        self.target.clone_from(self.clip.pose(frame));
        for f in 0..self.cfg.window {
            self.intent[f].clone_from(self.clip.pose(frame + f));
        }
        let joints = self.action_layout.joints;
        self.confidence[env].resize(joints, 1.0);
        match &mut self.corruption {
            Some(c) => c.corrupt(
                env,
                self.backend.body(),
                &mut self.intent,
                &mut self.confidence[env],
            ),
            None => self.confidence[env].iter_mut().for_each(|c| *c = 1.0),
        }
    }

    /// Encodes `env`'s observation into its row of the buffer from the targets
    /// [`Self::prepare_targets`] left behind. The two are separate because a corruption is a
    /// random draw: preparing once per control step and encoding from that is what keeps the
    /// confidences the reward saw and the confidences the observation carries the same draw.
    fn encode(&mut self, env: usize) {
        let width = self.obs_layout.len();
        let phase = if !self.clip.is_empty() {
            (self.frame[env] % self.clip.len()) as f32 / self.clip.len() as f32
        } else {
            0.0
        };
        let ctx = ObsContext {
            body: self.backend.body(),
            state: self.backend.state(env),
            contacts: self.backend.contacts(env),
            intent: &self.intent,
            confidence: &self.confidence[env],
            style: &self.cfg.style,
            phase,
        };
        self.obs_layout
            .encode(&ctx, &mut self.obs[env * width..(env + 1) * width]);
    }
}

impl<B: PhysicsBackend> VecEnv for TrackingEnv<B> {
    fn envs(&self) -> usize {
        self.backend.envs()
    }

    fn obs_dim(&self) -> usize {
        self.obs_layout.len()
    }

    fn action_dim(&self) -> usize {
        self.action_layout.len()
    }

    fn reset(&mut self) -> &[f32] {
        for env in 0..self.backend.envs() {
            self.reset_env(env);
        }
        self.rewards.iter_mut().for_each(|r| *r = 0.0);
        self.dones.iter_mut().for_each(|d| *d = false);
        self.reasons.iter_mut().for_each(|r| *r = None);
        self.terms
            .iter_mut()
            .for_each(|t| *t = RewardTerms::default());
        &self.obs
    }

    fn step(&mut self, actions: &[f32]) -> StepOut<'_> {
        let envs = self.backend.envs();
        let width = self.action_layout.len();
        for env in 0..envs {
            let row = env * width;
            let slice = if row + width <= actions.len() {
                &actions[row..row + width]
            } else {
                &[][..]
            };
            let mut decoded = std::mem::replace(&mut self.decoded[env], Action(Vec::new()));
            self.action_layout
                .decode(slice, self.backend.body(), &mut decoded);
            self.decoded[env] = decoded;
            self.previous[env] = self.backend.state(env).clone();
        }

        let substeps = self.cfg.substeps.max(1);
        let sub_dt = self.cfg.dt / substeps as f32;
        let mut failure = None;
        for _ in 0..substeps {
            if let Err(e) = self.backend.step(&self.decoded, sub_dt) {
                failure = Some(e.to_string());
                break;
            }
        }

        for env in 0..envs {
            self.frame[env] += 1;
            self.steps[env] += 1;
            // Targets for the frame just reached, so the reward and the next observation
            // agree about which frame the body is being judged against.
            self.prepare_targets(env);
            let row = env * width;
            let action = if row + width <= actions.len() {
                &actions[row..row + width]
            } else {
                &[][..]
            };
            let clean = self.clip.pose(self.frame[env]);
            let velocity = self.clip.joint_velocity(self.frame[env]);
            let input = RewardInput {
                body: self.backend.body(),
                state: self.backend.state(env),
                target: clean,
                target_velocity: &velocity,
                confidence: &self.confidence[env],
                action,
                previous_action: &self.previous_action[env],
                style: &self.cfg.style,
            };
            let mut terms = evaluate(&input, &self.cfg.weights);
            // The ninth error, which `evaluate` cannot compute: the prior judges the window
            // the body has just produced, not this one step (`crate::prior`).
            if let Some(prior) = &self.prior {
                let state = self.backend.state(env).clone();
                self.windows[env].push(self.backend.body(), &state);
                terms.prior = prior.plausibility(self.windows[env].window());
            }
            let conf = mean(&self.confidence[env]);
            self.terms[env] = terms;
            self.rewards[env] = terms.total(&self.cfg.weights, conf);

            let reason = if failure.is_some() {
                Some(TerminationReason::NotFinite)
            } else {
                // The reference's own contact set travels with its pose: a frame that plants a
                // sit's pelvis or a crawl's hands and knees is not a frame on which a low or
                // a tilted root means the body went down (`RL-9`, `episode::terminated`). A
                // clip that states no contacts states no support either (`RL-13`), and the
                // guard applies the fall criterion to it rather than reading the silence as a
                // flight phase.
                let support = self.clip.contacts_at(self.frame[env]).support();
                terminated(
                    self.backend.body(),
                    self.backend.state(env),
                    Some(Reference::new(clean, support)),
                    self.steps[env],
                    &self.cfg.termination,
                )
            };
            self.reasons[env] = reason;
            self.dones[env] = reason.is_some();
            self.previous_action[env].clear();
            self.previous_action[env].extend_from_slice(action);
            if reason.is_some() {
                self.reset_env(env);
            } else {
                self.encode(env);
            }
        }

        StepOut {
            obs: &self.obs,
            rewards: &self.rewards,
            dones: &self.dones,
            reasons: &self.reasons,
            terms: &self.terms,
        }
    }
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 1.0;
    }
    v.iter().sum::<f32>() / v.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{grounded_rest, stand};
    use mocap_core::math::Quat;
    use mocap_physics::{Body, KinematicBackend};

    /// A slow, smooth clip with no root motion: every actuated joint sweeps a small sine.
    ///
    /// Slow on purpose. The PD joints have a time constant of `kd / kp = 0.1 s`, so a target
    /// moving at `w` rad/s is followed with a steady-state lag of about `0.1 * w` radians.
    /// The amplitude and period here put that lag near a hundredth of a radian, which is what
    /// the oracle test's tolerance is made of.
    fn sine_clip(body: &Body, frames: usize, amplitude: f32, period: f32) -> Clip {
        let base = grounded_rest(body);
        let mut clip = stand(body, frames);
        clip.name = "sine".into();
        clip.periodic = false;
        for (i, f) in clip.frames.iter_mut().enumerate() {
            *f = base.clone();
            let t = i as f32 / period * std::f32::consts::TAU;
            for (k, a) in body.joints.iter().enumerate() {
                let phase = k as f32 * 0.37;
                f.rotations[a.joint] = Quat::from_rotation_vector([
                    amplitude * (t + phase).sin(),
                    0.0,
                    amplitude * 0.5 * (t + phase).cos(),
                ]);
            }
            // Grounded per frame: the one definition, `mocap_physics::grounding`.
            mocap_physics::grounding::ground(body, f, 0.0);
        }
        clip.contacts = vec![crate::obs::FEET_PLANTED; frames];
        clip
    }

    fn env_with(clip: Clip, envs: usize, cfg: TrackingEnvConfig) -> TrackingEnv<KinematicBackend> {
        let backend = KinematicBackend::new(Body::canonical(), envs);
        TrackingEnv::new(backend, clip, cfg).expect("a valid environment")
    }

    fn mean_rotation_error(env: &TrackingEnv<KinematicBackend>, e: usize) -> f32 {
        let body = env.backend().body();
        let state = env.backend().state(e);
        let want = env.reference(e);
        let n = body.joints.len() as f32;
        body.joints
            .iter()
            .map(|a| {
                crate::reward::rotation_error(state.rotations[a.joint], want.rotations[a.joint])
            })
            .sum::<f32>()
            / n
    }

    /// The decisive test. An oracle policy — the clip's own poses pushed through
    /// `ActionLayout::encode_target` — must track the clip. If the observation layout, the
    /// action convention, the reward and the backend disagree about anything, this is where
    /// it shows.
    ///
    /// Measured, not aspirational. Over 100 frames of the sine clip the mean rotation error
    /// peaks at **6.13e-3 rad** and the worst single joint at **1.32e-2 rad**, with a worst
    /// joint-position error of 7.3 mm, a worst end-effector error of 10.3 mm and a worst root
    /// error of 1.4 mm. The residue is the PD time constant (`kd / kp = 0.1 s` for every
    /// group) lagging a moving target; the action round trip itself contributes nothing here,
    /// because these targets are inside the swing ball. The thresholds below are those
    /// numbers with a small margin, and loosening them means something broke.
    #[test]
    fn an_oracle_policy_tracks_the_clip_for_a_hundred_frames() {
        let body = Body::canonical();
        let clip = sine_clip(&body, 160, 0.1, 200.0);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 1000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip.clone(), 1, cfg);
        env.reset();
        let clip = env.clip().clone();
        let layout = env.action_layout();
        let mut action = vec![0.0f32; layout.len()];
        let mut worst_mean = 0.0f32;
        let mut worst_joint = 0.0f32;
        for step in 0..100 {
            // The oracle asks for the pose of the frame it is about to be judged against.
            let next = env.frame(0) + 1;
            layout.encode_target(&body, clip.pose(next), &mut action);
            let out = env.step(&action);
            assert!(!out.dones[0], "the oracle ended the episode at step {step}");
            worst_mean = worst_mean.max(mean_rotation_error(&env, 0));
            let state = env.backend().state(0);
            let want = env.reference(0);
            for a in &body.joints {
                worst_joint = worst_joint.max(crate::reward::rotation_error(
                    state.rotations[a.joint],
                    want.rotations[a.joint],
                ));
            }
        }
        assert!(
            worst_mean < 8.0e-3,
            "mean rotation error reached {worst_mean}"
        );
        assert!(
            worst_joint < 2.0e-2,
            "worst single joint reached {worst_joint}"
        );
        // And the error is real rather than a measurement artefact: the clip does move.
        assert!(worst_mean > 1e-5, "{worst_mean}");
    }

    #[test]
    fn the_oracles_reward_is_near_the_maximum_the_weights_allow() {
        let body = Body::canonical();
        let clip = sine_clip(&body, 160, 0.1, 200.0);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 1000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let max = cfg.weights.max_total();
        let mut env = env_with(clip.clone(), 1, cfg);
        env.reset();
        let clip = env.clip().clone();
        let layout = env.action_layout();
        let mut action = vec![0.0f32; layout.len()];
        let mut worst = f32::INFINITY;
        for _ in 0..100 {
            let next = env.frame(0) + 1;
            layout.encode_target(&body, clip.pose(next), &mut action);
            let out = env.step(&action);
            worst = worst.min(out.rewards[0]);
        }
        // Measured: the oracle's worst step of a hundred scores 0.968 of the ceiling. What
        // it gives up is the velocity term (the kinematic backend's joint rate is the
        // commanded one, not the clip's) and a millimetre or two of root height, because the
        // root falls ballistically between ground resolutions.
        assert!(worst > 0.95 * max, "worst oracle reward {worst} of {max}");
    }

    #[test]
    fn a_zero_policy_gives_finite_observations_and_at_least_one_termination() {
        let body = Body::canonical();
        let clip = stand(&body, 60);
        let cfg = TrackingEnvConfig {
            termination: Termination {
                max_steps: 50,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip, 2, cfg);
        let first = env.reset().to_vec();
        assert!(first.iter().all(|v| v.is_finite()));
        let action = vec![0.0f32; env.action_dim() * env.envs()];
        let mut terminations = 0usize;
        for step in 0..200 {
            let out = env.step(&action);
            assert!(
                out.obs.iter().all(|v| v.is_finite()),
                "non-finite observation at step {step}"
            );
            assert!(out.rewards.iter().all(|r| r.is_finite()));
            terminations += out.dones.iter().filter(|d| **d).count();
        }
        assert!(terminations > 0, "nothing ever terminated");
        assert!(!body.joints.is_empty());
    }

    /// The companion to the zero-policy test, which can only ever hit the step budget: a
    /// policy that drives every joint hard must *fail* an episode, not merely run out of
    /// time.
    ///
    /// It fails on [`TerminationReason::TrackingError`], every time, and never on a fall —
    /// which is worth knowing and is a property of the backend, not of the policy.
    /// `KinematicBackend` resolves ground contact by lifting the **whole body** out of the
    /// plane, so the root cannot sink however the legs fold, and nothing in it rotates the
    /// free base, so the root never tilts either. Both of `FallOptions`' criteria are
    /// therefore close to unreachable there. The fall path is tested directly instead, in
    /// `episode` (against a state written by hand) and in `metrics` (against the
    /// accumulator); a fall under load is something only a real solver can show.
    #[test]
    fn a_saturated_policy_fails_an_episode_on_tracking_error() {
        let body = Body::canonical();
        let clip = stand(&body, 60);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 400,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip, 1, cfg);
        env.reset();
        // Every joint pinned at one end of its hard limit: a shape no body stands up in.
        let action = vec![1.0f32; env.action_dim()];
        let mut reasons = Vec::new();
        for _ in 0..400 {
            let out = env.step(&action);
            if let Some(r) = out.reasons[0] {
                reasons.push(r);
            }
        }
        assert!(
            reasons.iter().any(|r| r.is_failure()),
            "nothing ever failed: {reasons:?}"
        );
        assert!(
            reasons
                .iter()
                .all(|r| *r == TerminationReason::TrackingError),
            "this backend cannot produce anything else: {reasons:?}"
        );
    }

    /// `RL-13`, the observation's half: a clip that states no contacts does **not** make the
    /// observation describe an airborne body, and does not change the layout.
    ///
    /// The contact block has never been the clip's: `ObsLayout::encode` fills it from the
    /// backend's own contacts, so a standing body reads its feet planted whatever the
    /// reference says, and the clip's silence cannot reach the policy's input at all. What the
    /// clip's contacts feed is the *support claim* beside the pose, and `ClipContacts::support`
    /// answers `None` for a silence instead of `Flight`. The layout, the schema hash and the
    /// width are identical on the two clips, which is `RL-13`'s acceptance criterion: no
    /// checkpoint is invalidated.
    #[test]
    fn a_clip_that_states_no_contacts_still_observes_the_bodys_own_contacts() {
        let body = Body::canonical();
        let stated = stand(&body, 30);
        let mut quiet = stated.clone();
        quiet.contacts.clear();
        assert_eq!(
            quiet.contacts_at(0),
            crate::clips::ClipContacts::Unstated,
            "the clip this test is about"
        );

        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(quiet, 1, cfg.clone());
        let mut reference = env_with(stated, 1, cfg);
        assert_eq!(env.obs_layout(), reference.obs_layout());
        assert_eq!(
            env.obs_layout().schema_hash(),
            reference.obs_layout().schema_hash(),
            "a change to Clip is not a change to the observation layout"
        );

        let o = env.obs_layout().offsets();
        env.reset();
        let action = vec![0.0f32; env.action_dim()];
        let block = |obs: &[f32]| obs[o.contacts..o.contacts + crate::obs::CONTACTS].to_vec();
        let out = env.step(&action);
        let measured = block(out.obs);
        assert!(
            measured.iter().any(|v| *v > 0.0),
            "a quiet clip reads as a flight phase: {measured:?}"
        );
        assert_eq!(
            measured[..crate::obs::FOOT_CONTACTS],
            [1.0; crate::obs::FOOT_CONTACTS],
            "the feet and the toes are what a standing body plants"
        );
        // And the same step against the clip that states its contacts writes the same block,
        // because the block is the backend's reading either way.
        reference.reset();
        assert_eq!(measured, block(reference.step(&action).obs));
    }

    /// `RL-9` end to end: the `sit` clip runs in an environment, and would not have.
    ///
    /// Its reference root is at 0.0771 of the rest root height, so before the guard every
    /// single step of it ended as a `Fall` and the clip was untrainable whatever the policy
    /// did. With the guard an oracle policy runs sixty steps of it with **no** termination,
    /// and the observation's contact block carries the pelvis and the two shins the clip
    /// actually rests on. Turning the guard off puts the fall back, which is what makes this a
    /// test of the guard and not of the clip.
    #[test]
    fn a_sit_clip_runs_instead_of_ending_as_a_fall_on_every_step() {
        let body = Body::canonical();
        let clip = crate::clips::sit(&body, 30, crate::clips::MIN_SIT_FLEXION);
        let flags = clip
            .contacts_at(0)
            .stated()
            .expect("a generated clip states its contacts");
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 1000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip.clone(), 1, cfg.clone());
        env.reset();
        let layout = env.action_layout();
        let obs_layout = env.obs_layout();
        let o = obs_layout.offsets();
        let mut action = vec![0.0f32; layout.len()];
        let mut reasons = Vec::new();
        for _ in 0..60 {
            let next = env.frame(0) + 1;
            layout.encode_target(&body, clip.pose(next), &mut action);
            let out = env.step(&action);
            if let Some(r) = out.reasons[0] {
                reasons.push(r);
            }
            // The contact block says what the body is resting on, which is the whole of the
            // layout change: the pelvis and the shins, and no foot.
            let block = &out.obs[o.contacts..o.contacts + crate::obs::CONTACTS];
            assert!(
                block.iter().any(|v| *v > 0.0),
                "a sit reads as a flight phase: {block:?}"
            );
        }
        assert!(reasons.is_empty(), "the sit ended: {reasons:?}");
        assert_eq!(crate::obs::support(&flags), crate::obs::Support::Grounded);

        // And without the guard it is a fall on the first step, every time.
        let strict = TrackingEnvConfig {
            termination: Termination {
                ground_suspends_fall: false,
                ..cfg.termination
            },
            ..cfg
        };
        let mut env = env_with(clip.clone(), 1, strict);
        env.reset();
        let next = env.frame(0) + 1;
        layout.encode_target(&body, clip.pose(next), &mut action);
        assert_eq!(
            env.step(&action).reasons[0],
            Some(TerminationReason::Fall),
            "the guard is not what is holding the episode open"
        );
    }

    #[test]
    fn the_same_seed_gives_identical_observations() {
        let body = Body::canonical();
        let clip = sine_clip(&body, 48, 0.2, 60.0);
        let cfg = TrackingEnvConfig {
            seed: 1234,
            ..TrackingEnvConfig::default()
        };
        let run = |cfg: TrackingEnvConfig| {
            let mut env = env_with(clip.clone(), 2, cfg);
            let mut trace = env.reset().to_vec();
            let action: Vec<f32> = (0..env.action_dim() * env.envs())
                .map(|i| ((i % 7) as f32 - 3.0) / 10.0)
                .collect();
            for _ in 0..40 {
                let out = env.step(&action);
                trace.extend_from_slice(out.obs);
                trace.extend_from_slice(out.rewards);
            }
            trace
        };
        assert_eq!(run(cfg.clone()), run(cfg.clone()));
        // And a different seed picks different start frames, so the trace moves.
        let other = TrackingEnvConfig { seed: 99, ..cfg };
        assert_ne!(
            run(other),
            run(TrackingEnvConfig {
                seed: 1234,
                ..TrackingEnvConfig::default()
            })
        );
    }

    /// A corruption must reach the observation's confidence block and must *not* reach the
    /// reward: the reward is measured against the clean reference, so a policy is judged on
    /// the motion it should have produced rather than on a noisy measurement of it.
    #[test]
    fn a_corruption_reaches_the_observation_but_not_the_reward() {
        let body = Body::canonical();
        let clip = sine_clip(&body, 48, 0.1, 200.0);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip.clone(), 1, cfg);
        let layout = env.obs_layout();
        let o = layout.offsets();
        let action = vec![0.0f32; env.action_dim()];

        let clean_terms = env.step(&action).terms[0];
        env.reset();

        let profile = crate::noise::NoiseProfile {
            dropout: 1.0,
            ..crate::noise::NoiseProfile::IDENTITY
        };
        env.set_corruption(Some(crate::noise::Corruption::uniform(
            profile, &body, 1, 5,
        )));
        let w = env.config().weights;
        let out = env.step(&action);
        // Everything was dropped, so every confidence slot is zero...
        assert!(
            out.obs[o.confidence..o.confidence + layout.joints]
                .iter()
                .all(|v| *v == 0.0)
        );
        // ...the terms that are not confidence-weighted are bit-for-bit what the clean run
        // scored, which is how we know the reward read the clean clip and not the corrupted
        // intent...
        assert_eq!(out.terms[0].effector, clean_terms.effector);
        assert_eq!(out.terms[0].root, clean_terms.root);
        // ...while the per-joint terms have collapsed, since every joint's weight is zero...
        assert!(clean_terms.rotation > 0.0);
        assert_eq!(out.terms[0].rotation, 0.0);
        // ...and the scalar confidence has collapsed the total onto the regularisers.
        assert!((out.rewards[0] - out.terms[0].total(&w, 0.0)).abs() < 1e-6);
    }

    #[test]
    fn an_empty_clip_is_rejected_rather_than_panicking() {
        let backend = KinematicBackend::new(Body::canonical(), 1);
        let clip = Clip {
            name: "empty".into(),
            fps: 30.0,
            frames: vec![],
            contacts: vec![],
            periodic: false,
        };
        assert!(TrackingEnv::new(backend, clip, TrackingEnvConfig::default()).is_err());
    }

    #[test]
    fn a_non_finite_action_does_not_reach_the_simulator() {
        let body = Body::canonical();
        let clip = stand(&body, 30);
        let mut env = env_with(clip, 1, TrackingEnvConfig::default());
        env.reset();
        let action = vec![f32::NAN; env.action_dim()];
        let out = env.step(&action);
        assert!(out.obs.iter().all(|v| v.is_finite()));
        assert_ne!(out.reasons[0], Some(TerminationReason::NotFinite));
    }

    #[test]
    fn a_done_environment_comes_back_already_restarted() {
        let body = Body::canonical();
        let clip = stand(&body, 30);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 1,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip, 1, cfg);
        env.reset();
        let action = vec![0.0f32; env.action_dim()];
        let out = env.step(&action);
        assert_eq!(out.reasons[0], Some(TerminationReason::TimeLimit));
        assert!(out.dones[0]);
        // Restarted: back at frame zero of a fresh episode.
        assert_eq!(env.frame(0), 0);
    }
    /// `RL-5`'s flag, from the environment's side: with no prior wired the ninth error is
    /// exactly zero and the reward is bit-for-bit what it was, and wiring one changes the
    /// term without changing the reward until the weight is nonzero too.
    #[test]
    fn the_prior_term_is_zero_until_a_prior_is_wired_and_free_until_it_is_weighted() {
        use crate::prior::{MotionPrior, PriorLayout, PriorTrainConfig};
        let body = Body::canonical();
        let clip = stand(&body, 30);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            window: 1,
            ..TrackingEnvConfig::default()
        };
        let mut env = env_with(clip.clone(), 1, cfg.clone());
        let action = vec![0.0f32; env.action_dim()];
        let (bare_terms, bare_reward) = {
            let out = env.step(&action);
            (out.terms[0], out.rewards[0])
        };
        assert_eq!(bare_terms.prior, 0.0, "no prior, no term");

        let layout = PriorLayout::canonical(&body);
        let prior = MotionPrior::untrained(layout, &PriorTrainConfig::default())
            .expect("an untrained prior");
        env.set_prior(Some(prior));
        assert_eq!(env.prior_layout(), Some(layout));
        let (wired_terms, wired_reward) = {
            let out = env.step(&action);
            (out.terms[0], out.rewards[0])
        };
        // The term is now a number about the window the body produced, and the reward has
        // not moved, because `RewardWeights::prior` is zero by default.
        assert!(
            wired_terms.prior > 0.0 && wired_terms.prior.is_finite(),
            "{}",
            wired_terms.prior
        );
        assert_eq!(wired_reward, bare_reward, "an unweighted prior is free");
        assert_eq!(wired_terms.rotation, bare_terms.rotation);

        // With a weight, the same term is charged for, and a larger plausibility error is a
        // smaller reward.
        let w = crate::reward::RewardWeights {
            prior: crate::reward::Term::new(0.2, 0.05),
            ..RewardWeights::default()
        };
        assert!(wired_terms.total(&w, 1.0) < bare_terms.total(&w, 1.0));
        assert!(env.prior().is_some());
        env.set_prior(None);
        let out = env.step(&action);
        assert_eq!(out.terms[0].prior, 0.0);
    }

    /// **What the prior costs per control step**, measured rather than asserted: the same
    /// environment, the same clip and the same action, stepped with and without a prior
    /// wired in.
    ///
    /// Measured on the canonical body with the canonical prior window (4 frames x 204
    /// channels, a 32-entry codebook over two 64-wide layers), 300 control steps of one
    /// environment, debug profile: **0.179 ms a step without the prior and 0.240 ms with it,
    /// so the prior costs 0.061 ms a step — 34 % on top of a control step** — of which
    /// **0.050 ms** is the `Vqvae` forward pass itself, timed separately here, and the rest
    /// is the rolling window. Three runs agree to a microsecond.
    ///
    /// It is one forward pass per environment per step on the `flex` CPU backend in an
    /// unoptimised build, which is the figure to beat rather than a budget: a release build
    /// and a batched forward over the environments would both move it. What the shape of it
    /// rules out is the cost that would make the term unusable — it is a constant per step,
    /// not a function of the rollout — and what it does not tell you is anything about a GPU,
    /// since there is none here (`NN-2`).
    #[test]
    fn the_prior_costs_a_measured_amount_per_control_step() {
        use crate::prior::{MotionPrior, PriorLayout, PriorTrainConfig};
        let body = Body::canonical();
        let clip = stand(&body, 200);
        let cfg = TrackingEnvConfig {
            reference_state_init: false,
            window: 1,
            termination: Termination {
                max_steps: 10_000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        const STEPS: usize = 300;
        let mut env = env_with(clip.clone(), 1, cfg.clone());
        let action = vec![0.0f32; env.action_dim()];
        let t = std::time::Instant::now();
        for _ in 0..STEPS {
            std::hint::black_box(env.step(&action).rewards[0]);
        }
        let bare = t.elapsed().as_secs_f64() / STEPS as f64;

        let layout = PriorLayout::canonical(&body);
        let prior = MotionPrior::untrained(layout, &PriorTrainConfig::default()).expect("a prior");
        env.set_prior(Some(prior));
        let t = std::time::Instant::now();
        for _ in 0..STEPS {
            std::hint::black_box(env.step(&action).rewards[0]);
        }
        let wired = t.elapsed().as_secs_f64() / STEPS as f64;

        let profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        println!(
            "control step ({profile}): {:.3} ms bare, {:.3} ms with the prior, \
             {:.3} ms of prior ({:.0}%)",
            bare * 1e3,
            wired * 1e3,
            (wired - bare) * 1e3,
            100.0 * (wired - bare) / bare
        );
        // And the same forward pass on its own, so the step figure can be read against it.
        let window = vec![0.0f32; layout.window()];
        let prior = env.prior().expect("a prior");
        let t = std::time::Instant::now();
        for _ in 0..STEPS {
            std::hint::black_box(prior.plausibility(&window));
        }
        let forward = t.elapsed().as_secs_f64() / STEPS as f64;
        println!("one prior forward pass: {:.3} ms", forward * 1e3);
        assert!(bare > 0.0 && wired > 0.0, "the clock did not move");
        assert!(wired.is_finite() && forward > 0.0);
    }
}
