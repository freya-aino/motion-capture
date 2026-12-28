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
use mocap_core::math::{Quat, Vec3, add, length, lerp, scale, sub};
use mocap_core::pose::Pose;
use mocap_data::rng::Rng;
use mocap_physics::align::RootPull;
use mocap_physics::{Action, BodyState, PhysicsBackend, RootWrench};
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

/// The residual root wrench of [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md), as
/// the environment applies it (`RL-11`).
///
/// The simulation in this project **refines a reference**; it is never asked to balance from
/// nothing. On a solver that means what `mocap_physics::align::Aligner` already does: the
/// joints are driven by an action and the free base is pulled toward the reference's own root
/// by a PD wrench, with the reference's velocity fed forward. This is that pull, by the same
/// law ([`RootPull`]) and at the same default rate, with a policy on the joints where the
/// aligner has the oracle. Without it a tracking episode on `RapierBackend` is the
/// standalone-balance setting the decision rules out.
///
/// It is help the body did not give itself, so it is **reported**:
/// [`TrackingEnv::assist`] returns the mean pull as a fraction of body weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootAssist {
    /// Natural frequency of the pull, Hz. `mocap_physics::align::AlignOptions::root_hz`.
    pub root_hz: f32,
    /// Damping ratio; 1 is critical.
    pub damping: f32,
}

impl Default for RootAssist {
    /// The aligner's own defaults, so a policy trained here is trained under the pull the
    /// refinement layer applies.
    fn default() -> RootAssist {
        let o = mocap_physics::align::AlignOptions::default();
        RootAssist {
            root_hz: o.root_hz,
            damping: o.root_damping,
        }
    }
}

/// What the policy's output means to the joints.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ActionMode {
    /// The output *is* the PD target, in the `[-1, 1]` box of each joint's hard limits
    /// ([`ActionLayout`]). A zero output holds the rest pose.
    #[default]
    Absolute,
    /// The output is an **offset on the oracle action**: the PD target is the reference
    /// frame's own rotation ([`ActionLayout::encode_target`]) plus `scale` times the output,
    /// clamped into the box. A zero output is the oracle, which is the action
    /// `mocap_physics::align::Aligner` drives the joints with — so a policy in this mode
    /// *replaces the oracle where the aligner has it* and starts from it rather than from the
    /// rest pose (`RL-11`).
    ///
    /// The reference frame is the one the step is headed for, read from the intent window the
    /// observation carries (so a corrupted target corrupts the oracle too, and the policy
    /// sees what it is offsetting): the second frame of the window, or the only one when the
    /// window is one frame wide.
    Residual {
        /// How far a full-scale output moves a target, as a fraction of the joint's hard
        /// limit box.
        scale: f32,
    },
}

/// Random pushes on the root: perturbation training (`RL-3`).
///
/// A push is a horizontal force on the free base, constant for `duration` control steps, in a
/// direction drawn uniformly and with a magnitude drawn uniformly from `force`, entering
/// through the same declared seam the residual wrench uses
/// (`mocap_physics::PhysicsBackend::set_root_wrench`). Between pushes the environment waits a
/// number of control steps drawn uniformly from `interval`. The draws come from a generator
/// of their own, seeded from [`TrackingEnvConfig::seed`], so turning pushes on does not move
/// the start frames reference-state initialisation draws.
///
/// **Only the root is pushed.** It is the one link the backend seam can apply an external
/// force to, so a push on a hand or a shin is not something this can express.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pushes {
    /// Control steps between the end of one push and the start of the next, inclusive bounds.
    pub interval: [usize; 2],
    /// Push magnitude as a fraction of body weight, inclusive bounds.
    pub force: [f32; 2],
    /// Control steps a push lasts; at least one.
    pub duration: usize,
}

impl Default for Pushes {
    /// A push every one to three seconds at 30 Hz, of a tenth to four tenths of body weight
    /// (72 N to 286 N on the canonical body) for a fifth of a second. Not tuned against
    /// anything: the figures are of the order DeepMimic-style perturbation uses.
    fn default() -> Pushes {
        Pushes {
            interval: [30, 90],
            force: [0.1, 0.4],
            duration: 6,
        }
    }
}

/// How much help the residual root wrench gave, and how many pushes were started: means over
/// every simulation substep since the last [`VecEnv::reset`] (or
/// [`TrackingEnv::clear_assist`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AssistReport {
    /// Mean magnitude of the residual root force, as a fraction of body weight. Zero when
    /// [`TrackingEnvConfig::root_assist`] is off.
    pub force: f32,
    /// Mean magnitude of the residual root torque, N m.
    pub torque: f32,
    /// Substeps the means are over, summed across environments.
    pub substeps: usize,
    /// Pushes started ([`Pushes`]), summed across environments.
    pub pushes: usize,
}

/// One environment's push, between draws.
#[derive(Clone, Copy, Debug, Default)]
struct PushState {
    /// Control steps until the next push starts.
    wait: usize,
    /// Control steps the current push still has to run; zero means none is on.
    left: usize,
    /// The force of the push that ran on the last step; zero when none did.
    force: Vec3,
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
    /// Pull the free base toward the reference's root ([`RootAssist`], `RL-11`). `None`, the
    /// default, applies nothing, which is every run from before a solver existed. On a
    /// solver, `Some` is the refinement setting of
    /// [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md) and `None` is the
    /// balance-from-nothing setting the decision names a non-goal.
    pub root_assist: Option<RootAssist>,
    /// What the policy's output means to the joints ([`ActionMode`]).
    pub action: ActionMode,
    /// Random pushes on the root ([`Pushes`], `RL-3`). `None`, the default, pushes nothing.
    pub pushes: Option<Pushes>,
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
            root_assist: None,
            action: ActionMode::Absolute,
            pushes: None,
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
    /// The oracle action each environment's next step offsets, in [`ActionMode::Residual`]:
    /// filled when the targets are prepared, so it is the same draw of a corruption the
    /// observation carries. Empty rows in [`ActionMode::Absolute`].
    oracle: Vec<Vec<f32>>,
    /// The action each environment's joints were actually asked for on the last step, flat:
    /// the policy's output in [`ActionMode::Absolute`], the oracle plus the scaled output in
    /// [`ActionMode::Residual`].
    applied: Vec<Vec<f32>>,
    /// The residual root pull, when [`TrackingEnvConfig::root_assist`] is on.
    pull: Option<RootPull>,
    push_rng: Rng,
    push: Vec<PushState>,
    /// Sums behind [`TrackingEnv::assist`].
    assist_force: f64,
    assist_torque: f64,
    assist_substeps: usize,
    pushes_started: usize,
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
        if (cfg.root_assist.is_some() || cfg.pushes.is_some()) && !backend.supports_root_wrench() {
            return Err(RlError::Invalid {
                what: "backend",
                why: "it does not apply a root wrench, so the residual pull or a push would be \
                      silently dropped while the run reported it"
                    .into(),
            });
        }
        if let Some(a) = cfg.root_assist
            && !(a.root_hz.is_finite()
                && a.root_hz > 0.0
                && a.damping.is_finite()
                && a.damping >= 0.0)
        {
            return Err(RlError::Invalid {
                what: "root_assist",
                why: format!(
                    "the rate must be finite and positive and the damping non-negative, got \
                     {} Hz and {}",
                    a.root_hz, a.damping
                ),
            });
        }
        if let ActionMode::Residual { scale } = cfg.action
            && !(scale.is_finite() && scale > 0.0)
        {
            return Err(RlError::Invalid {
                what: "action",
                why: format!("a residual scale must be finite and positive, got {scale}"),
            });
        }
        if let Some(p) = cfg.pushes
            && !(p.interval[0] <= p.interval[1]
                && p.force[0].is_finite()
                && p.force[1].is_finite()
                && 0.0 <= p.force[0]
                && p.force[0] <= p.force[1])
        {
            return Err(RlError::Invalid {
                what: "pushes",
                why: format!(
                    "bounds must be ordered and the force finite and non-negative, got \
                     {:?} steps and {:?} of body weight",
                    p.interval, p.force
                ),
            });
        }
        let envs = backend.envs();
        let body = backend.body();
        let pull = cfg
            .root_assist
            .map(|a| RootPull::new(body, a.root_hz, a.damping));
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
            oracle: vec![Vec::new(); envs],
            applied: vec![vec![0.0; action_layout.len()]; envs],
            pull,
            push_rng: Rng::from_parts(&[cfg.seed, 0x9054]),
            push: vec![PushState::default(); envs],
            assist_force: 0.0,
            assist_torque: 0.0,
            assist_substeps: 0,
            pushes_started: 0,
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

    /// The action `env`'s joints were asked for on the last step, flat and before the clamp
    /// into the box: the policy's own output in [`ActionMode::Absolute`], and the oracle plus
    /// the scaled output in [`ActionMode::Residual`]. This is the action the reward's energy
    /// and rate terms were charged on.
    pub fn applied_action(&self, env: usize) -> &[f32] {
        &self.applied[env]
    }

    /// How much the residual root wrench has helped since the last [`VecEnv::reset`], and how
    /// many pushes have started ([`AssistReport`]).
    pub fn assist(&self) -> AssistReport {
        let n = self.assist_substeps.max(1) as f64;
        let weight = f64::from(self.backend.body().total_mass) * 9.81;
        AssistReport {
            force: (self.assist_force / n / weight) as f32,
            torque: (self.assist_torque / n) as f32,
            substeps: self.assist_substeps,
            pushes: self.pushes_started,
        }
    }

    /// Zero the sums behind [`Self::assist`] without restarting any episode.
    pub fn clear_assist(&mut self) {
        self.assist_force = 0.0;
        self.assist_torque = 0.0;
        self.assist_substeps = 0;
        self.pushes_started = 0;
    }

    /// The push that acted on `env` during the step that just ran, newtons in world axes;
    /// zero when none was on.
    pub fn push(&self, env: usize) -> Vec3 {
        self.push[env].force
    }

    /// Draws how long `env` waits for its next push.
    fn draw_push_wait(&mut self, env: usize) {
        if let Some(p) = self.cfg.pushes {
            let span = p.interval[1] - p.interval[0] + 1;
            self.push[env] = PushState {
                wait: p.interval[0] + self.push_rng.below(span),
                left: 0,
                force: [0.0; 3],
            };
        }
    }

    /// Advances `env`'s push by one control step and returns the force it applies on it.
    fn advance_push(&mut self, env: usize) -> Vec3 {
        let Some(p) = self.cfg.pushes else {
            return [0.0; 3];
        };
        if self.push[env].left == 0 {
            if self.push[env].wait > 0 {
                self.push[env].wait -= 1;
                self.push[env].force = [0.0; 3];
                return [0.0; 3];
            }
            let weight = self.backend.body().total_mass * 9.81;
            let magnitude = weight * self.push_rng.range_f32(p.force[0], p.force[1]);
            let heading = self.push_rng.range_f32(0.0, std::f32::consts::TAU);
            self.push[env].force = [magnitude * heading.cos(), 0.0, magnitude * heading.sin()];
            self.push[env].left = p.duration.max(1);
            self.pushes_started += 1;
        }
        let force = self.push[env].force;
        self.push[env].left -= 1;
        if self.push[env].left == 0 {
            let span = p.interval[1] - p.interval[0] + 1;
            self.push[env].wait = p.interval[0] + self.push_rng.below(span);
        }
        force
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
        self.draw_push_wait(env);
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
        if matches!(self.cfg.action, ActionMode::Residual { .. }) {
            // The frame the next step is headed for, as the observation shows it.
            let ahead = self.intent.len().saturating_sub(1).min(1);
            let mut oracle = std::mem::take(&mut self.oracle[env]);
            oracle.clear();
            oracle.resize(self.action_layout.len(), 0.0);
            if let Some(pose) = self.intent.get(ahead) {
                self.action_layout
                    .encode_target(self.backend.body(), pose, &mut oracle);
            }
            self.oracle[env] = oracle;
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
        self.clear_assist();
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
            match self.cfg.action {
                ActionMode::Absolute => {
                    self.action_layout
                        .decode(slice, self.backend.body(), &mut decoded);
                    self.applied[env].clear();
                    self.applied[env].extend_from_slice(slice);
                }
                ActionMode::Residual { scale } => {
                    let applied = &mut self.applied[env];
                    applied.clear();
                    applied.extend_from_slice(&self.oracle[env]);
                    for (a, v) in applied.iter_mut().zip(slice) {
                        if v.is_finite() {
                            *a += scale * v;
                        }
                    }
                    self.action_layout
                        .decode(applied, self.backend.body(), &mut decoded);
                }
            }
            self.decoded[env] = decoded;
            self.previous[env] = self.backend.state(env).clone();
        }

        let substeps = self.cfg.substeps.max(1);
        let sub_dt = self.cfg.dt / substeps as f32;
        let pushes: Vec<Vec3> = (0..envs).map(|env| self.advance_push(env)).collect();
        let wrenched = self.pull.is_some() || self.cfg.pushes.is_some();
        let root_rest = self.backend.body().rig.joints[0].rest_local;
        let mut failure = None;
        for k in 1..=substeps {
            if wrenched {
                let t = k as f32 / substeps as f32;
                for (env, push) in pushes.iter().enumerate() {
                    let mut wrench = RootWrench {
                        force: *push,
                        torque: [0.0; 3],
                    };
                    if let Some(pull) = &self.pull {
                        // The reference's root between the frame the body is on and the one
                        // the step is headed for, exactly as the aligner interpolates it.
                        let from = self.clip.pose(self.frame[env]);
                        let to = self.clip.pose(self.frame[env] + 1);
                        let q0 = (root_rest * root_rotation(from)).normalized();
                        let q1 = (root_rest * root_rotation(to)).normalized();
                        let velocity =
                            scale(sub(to.root_position, from.root_position), 1.0 / self.cfg.dt);
                        let angular = scale(
                            (q1 * q0.inverse())
                                .normalized()
                                .canonical()
                                .to_rotation_vector(),
                            1.0 / self.cfg.dt,
                        );
                        let assist = pull.wrench(
                            self.backend.state(env),
                            lerp(from.root_position, to.root_position, t),
                            q0.slerp(q1, t),
                            velocity,
                            angular,
                        );
                        let (f, tq) = (length(assist.force), length(assist.torque));
                        if f.is_finite() && tq.is_finite() {
                            self.assist_force += f64::from(f);
                            self.assist_torque += f64::from(tq);
                            self.assist_substeps += 1;
                        }
                        wrench.force = add(wrench.force, assist.force);
                        wrench.torque = assist.torque;
                    }
                    self.backend.set_root_wrench(env, wrench);
                }
            }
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
            // What the joints were asked for, which is what the energy and rate terms are
            // about: the policy's own slice in `Absolute` — empty for a short batch, which
            // the reward reads as zeros, exactly as before the mode existed — and the oracle
            // plus the offset in `Residual`.
            let action: Vec<f32> = self.applied[env].clone();
            let action = &action[..];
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

/// A pose's root rotation, local to the rig's root rest frame; identity when it has none.
fn root_rotation(p: &Pose) -> Quat {
    p.rotations.first().copied().unwrap_or(Quat::IDENTITY)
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

    /// `ActionMode::Residual` with a zero output **is** the oracle (`RL-11`): the joints are
    /// asked for the reference frame the step is headed for, which is the action
    /// `mocap_physics::align::Aligner` drives them with, and a policy in this mode offsets
    /// that rather than the rest pose.
    ///
    /// Asserted two ways: the action the environment says it applied equals
    /// `encode_target` of the next frame exactly, and a hundred steps of zeros track the
    /// sine clip as tightly as the oracle test above does — which the same zeros in
    /// `Absolute` mode do not, since they ask for the rest pose. And a nonzero output moves
    /// the target by exactly `scale` times itself.
    #[test]
    fn a_residual_action_of_zero_is_the_oracle() {
        let body = Body::canonical();
        let clip = sine_clip(&body, 160, 0.1, 200.0);
        let cfg = |action: ActionMode| TrackingEnvConfig {
            reference_state_init: false,
            action,
            termination: Termination {
                max_steps: 1000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        };
        let scale = 0.25;
        let mut residual = env_with(clip.clone(), 2, cfg(ActionMode::Residual { scale }));
        let mut absolute = env_with(clip, 2, cfg(ActionMode::Absolute));
        residual.reset();
        absolute.reset();
        let layout = residual.action_layout();
        let zeros = vec![0.0f32; 2 * layout.len()];
        let mut oracle = vec![0.0f32; layout.len()];
        let (mut worst_residual, mut worst_absolute) = (0.0f32, 0.0f32);
        for _ in 0..100 {
            let next = residual.frame(1) + 1;
            layout.encode_target(&body, residual.clip().pose(next), &mut oracle);
            residual.step(&zeros);
            absolute.step(&zeros);
            assert_eq!(residual.applied_action(1), &oracle[..]);
            assert!(absolute.applied_action(1).iter().all(|v| *v == 0.0));
            worst_residual = worst_residual.max(mean_rotation_error(&residual, 1));
            worst_absolute = worst_absolute.max(mean_rotation_error(&absolute, 1));
        }
        assert!(worst_residual < 8.0e-3, "{worst_residual}");
        assert!(
            worst_absolute > 5.0 * worst_residual,
            "zeros in the absolute box track as well as the oracle: {worst_absolute}"
        );

        // A nonzero output is an offset of `scale` times itself on that oracle.
        let next = residual.frame(0) + 1;
        layout.encode_target(&body, residual.clip().pose(next), &mut oracle);
        let mut nudge = zeros.clone();
        nudge[3] = 0.4;
        nudge[7] = f32::NAN;
        residual.step(&nudge);
        let applied = residual.applied_action(0);
        assert!((applied[3] - (oracle[3] + scale * 0.4)).abs() < 1e-7);
        assert_eq!(applied[7], oracle[7], "a non-finite output offsets nothing");
        assert_eq!(applied[4], oracle[4]);

        let silly = TrackingEnv::new(
            KinematicBackend::new(body.clone(), 1),
            stand(&body, 4),
            cfg(ActionMode::Residual { scale: 0.0 }),
        );
        assert!(
            silly.is_err(),
            "a residual that cannot move a target is refused"
        );
    }

    /// The residual root wrench carries the root along a reference the joints alone cannot
    /// move it along (`RL-11`,
    /// [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md)), and what it gave is
    /// reported.
    ///
    /// This module's own header says that on `KinematicBackend` "a policy here can track a
    /// clip's joint rotations and cannot track a clip's root trajectory at all": the root is
    /// ballistic and no action touches it. That is what the unassisted run below measures —
    /// the oracle on a `walk` is left behind by the clip at the clip's own speed — and with
    /// [`RootAssist`] on the same oracle stays with it. The figures are printed rather than
    /// pinned to more than their order, because they are this backend's and not physics.
    #[test]
    fn the_root_assist_carries_the_root_along_the_reference_and_reports_what_it_gave() {
        let body = Body::canonical();
        let run = |root_assist: Option<RootAssist>| {
            let cfg = TrackingEnvConfig {
                reference_state_init: false,
                root_assist,
                action: ActionMode::Residual { scale: 0.25 },
                termination: Termination {
                    max_steps: 1000,
                    max_root_error: 10.0,
                    ..Termination::default()
                },
                ..TrackingEnvConfig::default()
            };
            let mut env = env_with(crate::clips::walk(&body, 3, 0.4), 1, cfg);
            env.reset();
            let zeros = vec![0.0f32; env.action_dim()];
            let mut worst = 0.0f32;
            for _ in 0..90 {
                env.step(&zeros);
                let off = mocap_core::math::distance(
                    env.backend().state(0).root.translation,
                    env.reference(0).root_position,
                );
                worst = worst.max(off);
            }
            (worst, env.assist())
        };
        let (alone, none) = run(None);
        let (held, given) = run(Some(RootAssist::default()));
        println!(
            "walk on KinematicBackend, oracle joints: root error {alone:.4} m unassisted, \
             {held:.4} m assisted at {:.4} of body weight and {:.3} N m over {} substeps",
            given.force, given.torque, given.substeps
        );
        assert_eq!(none, AssistReport::default(), "nothing was given");
        assert!(alone > 0.5, "the root kept up unaided: {alone} m");
        assert!(held < 0.05, "the assisted root is {held} m off");
        assert_eq!(given.substeps, 90);
        assert!(given.force > 0.0 && given.force.is_finite(), "{given:?}");
    }

    /// A backend that would silently drop a root wrench cannot be given the residual pull or
    /// a push: the run would report help, or a perturbation, that never reached the body —
    /// the hazard `mocap_physics::align::Aligner::new` refuses for the same reason.
    #[test]
    fn a_backend_that_applies_no_root_wrench_is_refused_the_assist_and_the_pushes() {
        struct Silent(KinematicBackend);
        impl PhysicsBackend for Silent {
            type Error = <KinematicBackend as PhysicsBackend>::Error;
            fn body(&self) -> &Body {
                self.0.body()
            }
            fn envs(&self) -> usize {
                self.0.envs()
            }
            fn reset(&mut self, env: usize, state: &BodyState) {
                self.0.reset(env, state)
            }
            fn set_state(&mut self, env: usize, state: &BodyState) {
                self.0.set_state(env, state)
            }
            fn state(&self, env: usize) -> &BodyState {
                self.0.state(env)
            }
            fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), Self::Error> {
                self.0.step(actions, dt)
            }
            fn contacts(&self, env: usize) -> &[mocap_physics::ContactPoint] {
                self.0.contacts(env)
            }
        }
        let body = Body::canonical();
        let silent = || Silent(KinematicBackend::new(body.clone(), 1));
        let plain = TrackingEnv::new(silent(), stand(&body, 4), TrackingEnvConfig::default());
        assert!(plain.is_ok(), "with neither, any backend will do");
        for cfg in [
            TrackingEnvConfig {
                root_assist: Some(RootAssist::default()),
                ..TrackingEnvConfig::default()
            },
            TrackingEnvConfig {
                pushes: Some(Pushes::default()),
                ..TrackingEnvConfig::default()
            },
        ] {
            let Err(e) = TrackingEnv::new(silent(), stand(&body, 4), cfg) else {
                panic!("a silent backend was accepted");
            };
            assert!(e.to_string().contains("root wrench"), "{e}");
        }
        // And a push that cannot be drawn is refused whatever the backend.
        let backwards = TrackingEnvConfig {
            pushes: Some(Pushes {
                force: [0.4, 0.1],
                ..Pushes::default()
            }),
            ..TrackingEnvConfig::default()
        };
        assert!(
            TrackingEnv::new(
                KinematicBackend::new(body.clone(), 1),
                stand(&body, 4),
                backwards
            )
            .is_err()
        );
    }

    /// `RL-3`: a push enters the environment. It is drawn from the seed, it is horizontal,
    /// its magnitude is inside the configured fraction of body weight, it lasts the configured
    /// number of control steps, and it reaches the body — the pushed root leaves the unpushed
    /// one — while the start frames reference-state initialisation draws do not move.
    ///
    /// This is the wiring, on the backend CI runs. What a push *does* to a body is a question
    /// for a solver and is asked there (`solver`'s tests, behind the `rapier` feature): this
    /// backend integrates the root's velocity and has nothing to topple.
    #[test]
    fn a_push_is_drawn_from_the_seed_and_reaches_the_root() {
        let body = Body::canonical();
        let pushes = Pushes {
            interval: [3, 9],
            force: [0.2, 0.5],
            duration: 4,
        };
        let run = |pushes: Option<Pushes>, seed: u64| {
            let cfg = TrackingEnvConfig {
                pushes,
                seed,
                termination: Termination {
                    max_steps: 1000,
                    max_root_error: 100.0,
                    ..Termination::default()
                },
                ..TrackingEnvConfig::default()
            };
            let mut env = env_with(stand(&body, 60), 2, cfg);
            env.reset();
            let start = [env.frame(0), env.frame(1)];
            let zeros = vec![0.0f32; 2 * env.action_dim()];
            let mut forces = Vec::new();
            for _ in 0..120 {
                env.step(&zeros);
                forces.push([env.push(0), env.push(1)]);
            }
            let root = env.backend().state(0).root.translation;
            (start, forces, root, env.assist().pushes)
        };
        let (start, forces, pushed, count) = run(Some(pushes), 5);
        let (start_again, forces_again, pushed_again, _) = run(Some(pushes), 5);
        let (start_quiet, quiet, unpushed, none) = run(None, 5);
        let (_, other_seed, _, _) = run(Some(pushes), 6);

        assert_eq!(forces, forces_again, "the same seed pushes the same way");
        assert_eq!(pushed, pushed_again);
        assert_ne!(forces, other_seed, "another seed pushes differently");
        assert_eq!(start, start_again);
        assert_eq!(start, start_quiet, "pushes moved the start frames");
        assert!(quiet.iter().flatten().all(|f| *f == [0.0; 3]));
        assert_eq!(none, 0);

        let weight = body.total_mass * 9.81;
        let mut runs = Vec::new();
        let mut on = 0usize;
        for f in forces.iter().map(|f| f[0]) {
            let magnitude = mocap_core::math::length(f);
            if magnitude == 0.0 {
                if on > 0 {
                    runs.push(on);
                }
                on = 0;
                continue;
            }
            on += 1;
            assert_eq!(f[1], 0.0, "a push is horizontal");
            let fraction = magnitude / weight;
            assert!(
                (pushes.force[0] - 1e-4..=pushes.force[1] + 1e-4).contains(&fraction),
                "a push of {fraction} of body weight"
            );
        }
        assert!(runs.len() >= 5, "{runs:?}");
        assert!(
            runs.iter().all(|r| *r == pushes.duration),
            "every push lasts {} steps: {runs:?}",
            pushes.duration
        );
        assert!(count > runs.len(), "{count} pushes over two environments");
        // Two environments do not share a push.
        assert!(forces.iter().any(|f| f[0] != f[1]));

        let moved = mocap_core::math::distance(pushed, unpushed);
        // Measured: 0.0326 m after 120 steps, on a backend whose ground contact opposes a
        // sliding root with Coulomb friction at 0.8 of body weight.
        assert!(
            moved > 0.01,
            "the pushed root is {moved} m from the unpushed"
        );
    }
}
