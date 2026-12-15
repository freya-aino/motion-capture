//! The two modes, configured: Transfer and Live.
//!
//! The SPEC's [modes](../../../docs/modes.md) are two points in the same task, not two tasks:
//! the body, the action, the reward and the observation *layout* are identical, and what
//! differs is how far ahead the policy is allowed to look and how much network it is allowed
//! to spend. [`ModeConfig`] is that difference written down — an intent window, a hidden
//! stack, an environment count and a fixed control tick — so that a mode is a value a caller
//! passes rather than a set of knobs it has to get right.
//!
//! **The Live lookahead is declared, and the declaration is the point.** A Live policy runs
//! inside the daemon's causal path, which holds the Live stages at tolerance *exactly* zero,
//! so a policy that quietly read one frame further ahead than it admitted would be a
//! correctness bug and not a quality one. [`ModeConfig::lookahead`] is the number of intent
//! frames *beyond the current target* the observation carries, and
//! [`ModeConfig::lookahead_seconds`] is that in seconds at the mode's own tick. The test
//! `nothing_before_the_declared_lookahead_moves_when_a_future_frame_is_perturbed` runs
//! `mocap-vision`'s method for the same claim (`VIS-2`, which could not depend on the daemon
//! either): perturb clip frame `p`, and every step whose window cannot reach `p` must come
//! back **bit-identical** — observation, reward, every reward term and the action the
//! controller chose — at tolerance zero rather than merely close. The perturbation then has
//! to be visible at the first step that *can* reach it, or the check would pass on an
//! environment that ignored the clip.
//!
//! **Distillation is here, and it is measured twice over** (`RL-10`). [`project_obs`] turns
//! one Transfer observation into the Live observation of the same step, bit for bit, which is
//! what lets one rollout feed both networks; `mocap_nn::distill::DistillLearner` is the
//! supervised regression step PPO cannot provide. The tests below measure a Live student
//! *distilled* from a Transfer teacher against a Live policy merely *trained alongside* one —
//! same clip, same PPO configuration, same seed, the two mode configurations — and the two
//! gaps are not the same quantity: see
//! `a_distilled_live_student_matches_its_teacher_closer_than_one_trained_alongside`, which
//! states what each number spans before it compares them. A distilled student inherits
//! behaviour and the teacher's observation normaliser, and neither a usable critic nor the
//! teacher's exploration scale.

use crate::RlError;
use crate::clips::FPS;
use crate::env::TrackingEnvConfig;
use crate::obs::ObsLayout;
use mocap_nn::mlp::Activation;
use mocap_nn::policy::ActorCriticConfig;
use mocap_physics::Body;

/// Which of the two modes a configuration is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Offline retargeting of a whole clip: a long future window and a larger network.
    Transfer,
    /// One environment on one thread at a fixed tick, with a short bounded lookahead.
    Live,
}

impl Mode {
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Transfer => "transfer",
            Mode::Live => "live",
        }
    }
}

/// Everything that sets the two modes apart. The observation *layout* is otherwise the same
/// one in both, which is what makes [`project_obs`] possible.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeConfig {
    pub mode: Mode,
    /// Motion Intent frames the observation carries, **including** the current target, so a
    /// `window` of 1 is a policy with no lookahead at all.
    pub window: usize,
    /// Hidden widths of the actor and the critic.
    pub hidden: Vec<usize>,
    pub activation: Activation,
    /// Parallel environments. Live is one, by definition of the mode.
    pub envs: usize,
    /// Seconds per control step. Fixed for Live: the loop is not allowed to spend a variable
    /// amount of time per frame, so the tick is configuration rather than a measurement of
    /// how long a step took.
    pub tick: f32,
    /// Physics steps per control step.
    pub substeps: usize,
}

impl ModeConfig {
    /// The Transfer configuration: twelve intent frames (eleven of lookahead, 0.367 s at the
    /// clip rate) and a 256-wide stack over eight environments.
    ///
    /// Twelve frames is not a measurement either — no corpus here could have chosen it. It is
    /// a third of a `walk` cycle ([`crate::clips::CYCLE_FRAMES`] is 36), which is the shortest
    /// window that can contain a whole stance or a whole swing.
    pub fn transfer() -> ModeConfig {
        ModeConfig {
            mode: Mode::Transfer,
            window: 12,
            hidden: vec![256, 256],
            activation: Activation::Tanh,
            envs: 8,
            tick: 1.0 / FPS,
            substeps: 1,
        }
    }

    /// The Live configuration: two intent frames — the current target and **one** frame of
    /// declared lookahead, 33.3 ms at the clip rate — a 64-wide stack, one environment, one
    /// fixed tick.
    ///
    /// One frame rather than zero because the reward judges the frame the step *arrives* at,
    /// so a policy with a window of 1 is being asked to reach a target it has not been shown.
    /// One frame is the smallest lookahead that makes the task causal in the daemon's sense
    /// and solvable at all; the daemon pays for it in latency, which is what the budget in
    /// [modes](../../../docs/modes.md) is about.
    pub fn live() -> ModeConfig {
        ModeConfig {
            mode: Mode::Live,
            window: 2,
            hidden: vec![64, 64],
            activation: Activation::Tanh,
            envs: 1,
            tick: 1.0 / FPS,
            substeps: 1,
        }
    }

    /// Intent frames beyond the current target: the lookahead this mode **declares**.
    pub fn lookahead(&self) -> usize {
        self.window.saturating_sub(1)
    }

    /// The declared lookahead in seconds at this mode's own tick.
    pub fn lookahead_seconds(&self) -> f32 {
        self.lookahead() as f32 * self.tick
    }

    /// Rejects a configuration the environment could not be built from.
    pub fn validate(&self) -> Result<(), RlError> {
        if self.window == 0 {
            return Err(RlError::Invalid {
                what: "mode window",
                why: "an observation carries at least the current target".into(),
            });
        }
        if self.envs == 0 {
            return Err(RlError::Invalid {
                what: "mode envs",
                why: "a mode runs at least one environment".into(),
            });
        }
        if self.mode == Mode::Live && self.envs != 1 {
            return Err(RlError::Invalid {
                what: "mode envs",
                why: format!(
                    "Live is one environment on one thread, not {} of them",
                    self.envs
                ),
            });
        }
        if !(self.tick.is_finite() && self.tick > 0.0) {
            return Err(RlError::Invalid {
                what: "mode tick",
                why: format!("must be finite and positive, got {}", self.tick),
            });
        }
        Ok(())
    }

    /// `base` with this mode's window and tick written into it. Everything else about the
    /// environment — the reward weights, the termination, the style, the corruption — is the
    /// same in both modes, so a caller passes the one it wants and the mode only overrides
    /// what the mode is about.
    pub fn env_config(&self, base: TrackingEnvConfig) -> TrackingEnvConfig {
        TrackingEnvConfig {
            window: self.window,
            dt: self.tick,
            substeps: self.substeps.max(1),
            ..base
        }
    }

    /// The observation layout of this mode on `body`.
    pub fn obs_layout(&self, body: &Body, phase: bool) -> ObsLayout {
        let mut l = ObsLayout::canonical(body, self.window);
        l.phase = phase;
        l
    }

    /// The network this mode asks for, with the widths left for [`crate::train::Trainer`] to
    /// overwrite from the environment.
    pub fn net(&self) -> ActorCriticConfig {
        ActorCriticConfig {
            hidden: self.hidden.clone(),
            activation: self.activation,
            shared_trunk: false,
            init_log_std: 0.0,
            obs: 0,
            action: 0,
        }
    }
}

/// Rewrites one Transfer observation as the Live observation of the same step.
///
/// The two layouts differ in the intent block alone, so this copies the three blocks before
/// it unchanged, keeps the first `to.window` intent frames and drops the rest, and copies the
/// four blocks after it unchanged. Every value in `dst` is one that was in `src`: the
/// projection introduces no arithmetic, which is what lets a distillation step feed both
/// networks from one rollout without the student seeing a different world.
///
/// Fails unless the two layouts agree on everything but the window, and the target window is
/// no wider than the source's.
pub fn project_obs(
    from: &ObsLayout,
    to: &ObsLayout,
    src: &[f32],
    dst: &mut [f32],
) -> Result<(), RlError> {
    if from.joints != to.joints || from.latent_dims != to.latent_dims || from.phase != to.phase {
        return Err(RlError::Invalid {
            what: "observation projection",
            why: format!("{from:?} and {to:?} differ in more than the window"),
        });
    }
    if to.window > from.window {
        return Err(RlError::Invalid {
            what: "observation projection",
            why: format!(
                "a {} frame window cannot be widened to {}: the frames are not there",
                from.window, to.window
            ),
        });
    }
    if src.len() < from.len() {
        return Err(RlError::Width {
            what: "source observation",
            expected: from.len(),
            got: src.len(),
        });
    }
    if dst.len() < to.len() {
        return Err(RlError::Width {
            what: "target observation",
            expected: to.len(),
            got: dst.len(),
        });
    }
    let (fo, to_off) = (from.offsets(), to.offsets());
    // The body, root and contact blocks: identical widths, identical offsets.
    dst[..to_off.intent].copy_from_slice(&src[..fo.intent]);
    let keep = to.window * to.intent_frame();
    dst[to_off.intent..to_off.intent + keep].copy_from_slice(&src[fo.intent..fo.intent + keep]);
    // Confidence, `s`, the latent and the phase: one contiguous tail in both layouts.
    let tail = from.len() - fo.confidence;
    dst[to_off.confidence..to_off.confidence + tail]
        .copy_from_slice(&src[fo.confidence..fo.confidence + tail]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ActionLayout;
    use crate::clips::{Clip, walk};
    use crate::env::{TrackingEnv, VecEnv};
    use crate::episode::Termination;
    use crate::reward::RewardTerms;
    use crate::train::{Trainer, TrainerConfig};
    use mocap_core::math::Quat;
    use mocap_nn::backend::DeviceKind;
    use mocap_nn::distill::{DistillBatch, DistillConfig, DistillLearner};
    use mocap_nn::ppo::PpoConfig;
    use mocap_physics::{BodyState, KinematicBackend, PhysicsBackend};
    use mocap_style::StyleParams;

    #[test]
    fn the_two_modes_differ_in_the_window_the_stack_and_the_environment_count() {
        let (t, l) = (ModeConfig::transfer(), ModeConfig::live());
        t.validate().expect("transfer is valid");
        l.validate().expect("live is valid");
        assert_eq!(t.mode.name(), "transfer");
        assert_eq!(l.mode.name(), "live");
        assert!(t.window > l.window, "{} vs {}", t.window, l.window);
        assert!(t.hidden[0] > l.hidden[0]);
        assert_eq!(l.envs, 1, "Live is one environment on one thread");
        assert!(t.envs > 1);
        // The declared lookahead, in frames and in seconds at the mode's own tick.
        assert_eq!(l.lookahead(), 1);
        assert_eq!(t.lookahead(), 11);
        assert!((l.lookahead_seconds() - 1.0 / 30.0).abs() < 1e-6);
        assert!((t.lookahead_seconds() - 11.0 / 30.0).abs() < 1e-6);
        // And the layouts differ in the intent block alone.
        let body = Body::canonical();
        let (lt, ll) = (t.obs_layout(&body, true), l.obs_layout(&body, true));
        assert_eq!(lt.joints, ll.joints);
        assert_eq!(lt.latent_dims, ll.latent_dims);
        assert_eq!(
            lt.len() - ll.len(),
            (t.window - l.window) * lt.intent_frame()
        );
    }

    #[test]
    fn a_live_mode_with_more_than_one_environment_is_rejected() {
        let bad = ModeConfig {
            envs: 4,
            ..ModeConfig::live()
        };
        assert!(bad.validate().is_err());
        let bad = ModeConfig {
            window: 0,
            ..ModeConfig::live()
        };
        assert!(bad.validate().is_err());
        let bad = ModeConfig {
            tick: 0.0,
            ..ModeConfig::live()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn the_mode_writes_its_window_and_its_tick_into_the_environment() {
        let base = TrackingEnvConfig::default();
        let live = ModeConfig::live().env_config(base.clone());
        assert_eq!(live.window, 2);
        assert!((live.dt - 1.0 / 30.0).abs() < 1e-7);
        // Everything the mode is not about is carried through unchanged.
        assert_eq!(live.weights, base.weights);
        assert_eq!(live.termination, base.termination);
        assert_eq!(live.reference_state_init, base.reference_state_init);
        let transfer = ModeConfig::transfer().env_config(base.clone());
        assert_eq!(transfer.window, 12);
        assert_eq!(transfer.dt, live.dt, "both modes run at the clip's rate");
    }

    /// The projection is a copy: every value the Live observation carries is a value the
    /// Transfer observation carried, at the same meaning, bit for bit.
    #[test]
    fn a_live_observation_is_the_transfer_observation_with_the_far_frames_dropped() {
        let body = Body::canonical();
        let (t, l) = (ModeConfig::transfer(), ModeConfig::live());
        let (wide, narrow) = (t.obs_layout(&body, true), l.obs_layout(&body, true));
        let clip = walk(&body, 2, 0.4);
        let mut env = TrackingEnv::new(
            KinematicBackend::new(body.clone(), 1),
            clip,
            t.env_config(TrackingEnvConfig {
                reference_state_init: false,
                ..TrackingEnvConfig::default()
            }),
        )
        .expect("a valid env");
        let src = env.reset().to_vec();
        let mut dst = vec![f32::NAN; narrow.len()];
        project_obs(&wide, &narrow, &src, &mut dst).expect("projects");
        assert!(dst.iter().all(|v| v.is_finite()), "a slot was left unset");

        let (wo, no) = (wide.offsets(), narrow.offsets());
        assert_eq!(&dst[..no.intent], &src[..wo.intent]);
        let keep = narrow.window * narrow.intent_frame();
        assert_eq!(
            &dst[no.intent..no.intent + keep],
            &src[wo.intent..wo.intent + keep]
        );
        let tail = wide.len() - wo.confidence;
        assert_eq!(
            &dst[no.confidence..no.confidence + tail],
            &src[wo.confidence..wo.confidence + tail]
        );
        // And the same observation encoded by the narrow layout directly is that projection,
        // so the projection is the Live observation and not merely a prefix of something.
        let state = env.backend().state(0).clone();
        let style = StyleParams::default();
        let intent: Vec<_> = (0..narrow.window)
            .map(|f| env.clip().pose(env.frame(0) + f).clone())
            .collect();
        let ctx = crate::obs::ObsContext {
            body: env.backend().body(),
            state: &state,
            contacts: env.backend().contacts(0),
            intent: &intent,
            confidence: &[],
            style: &style,
            phase: 0.0,
        };
        let mut direct = vec![0.0f32; narrow.len()];
        narrow.encode(&ctx, &mut direct);
        assert_eq!(direct, dst);
    }

    #[test]
    fn a_projection_between_layouts_that_disagree_is_refused() {
        let body = Body::canonical();
        let wide = ModeConfig::transfer().obs_layout(&body, true);
        let narrow = ModeConfig::live().obs_layout(&body, true);
        let src = vec![0.0f32; wide.len()];
        let mut dst = vec![0.0f32; wide.len()];
        // Widening is not a projection: the frames are not there.
        assert!(project_obs(&narrow, &wide, &src, &mut dst).is_err());
        let mut odd = narrow;
        odd.phase = false;
        assert!(project_obs(&wide, &odd, &src, &mut dst).is_err());
        assert!(project_obs(&wide, &narrow, &src[..10], &mut dst).is_err());
        assert!(project_obs(&wide, &narrow, &src, &mut dst[..10]).is_err());
    }

    /// One step's whole output, for the causality check: nothing is compared approximately.
    #[derive(Clone, PartialEq, Debug)]
    struct Recorded {
        /// The clip frame the step *arrived* at, which is the frame its reward is measured
        /// against and the frame its window is anchored on.
        arrival: usize,
        action: Vec<f32>,
        obs: Vec<f32>,
        reward: f32,
        terms: RewardTerms,
        done: bool,
    }

    /// A deterministic controller that reads the **whole** observation: action component `i`
    /// is a fixed weighted sum of every slot. A controller that looked at a few slots could
    /// pass the causality check by ignoring the part of the window the perturbation lands in,
    /// so every slot has to reach every component.
    fn mix(obs: &[f32], out: &mut [f32]) {
        for (i, a) in out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (k, v) in obs.iter().enumerate() {
                let w = (((i * 31 + k * 17) % 13) as f32 - 6.0) / 6.0;
                sum += w * v;
            }
            *a = (sum * 1e-3).clamp(-1.0, 1.0);
        }
    }

    /// Runs `mode` over `clip` with that controller and records every step.
    fn run(
        mode: &ModeConfig,
        body: &Body,
        clip: &crate::clips::Clip,
        steps: usize,
    ) -> Vec<Recorded> {
        let cfg = mode.env_config(TrackingEnvConfig {
            reference_state_init: false,
            ground_clip_to_body: false,
            termination: Termination {
                max_steps: steps + 10,
                max_rotation_error: 10.0,
                max_root_error: 10.0,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        });
        let layout = ActionLayout::canonical(body);
        let mut env = TrackingEnv::new(KinematicBackend::new(body.clone(), 1), clip.clone(), cfg)
            .expect("a valid env");
        let obs_dim = env.obs_dim();
        let mut out = Vec::with_capacity(steps);
        let mut obs = env.reset().to_vec();
        let mut action = vec![0.0f32; layout.len()];
        for _ in 0..steps {
            mix(&obs, &mut action);
            let record = {
                let step = env.step(&action);
                Recorded {
                    arrival: 0,
                    action: action.clone(),
                    obs: step.obs[..obs_dim].to_vec(),
                    reward: step.rewards[0],
                    terms: step.terms[0],
                    done: step.dones[0],
                }
            };
            obs.clear();
            obs.extend_from_slice(&record.obs);
            out.push(Recorded {
                arrival: env.frame(0),
                ..record
            });
        }
        out
    }

    /// `RL-4`, the property the daemon's causality harness would hold a Live policy to, held
    /// locally because this crate cannot depend on `mocap-daemon`.
    ///
    /// `mocap-vision`'s `VIS-2` asserts the same claim the same way for the same reason:
    /// perturb clip frame `p`, and every step whose declared window cannot reach `p` must be
    /// **bit-identical** — the observation, the reward, all nine reward terms, the action and
    /// the done flag — at tolerance exactly zero. A step that arrives at clip frame `g` reads
    /// frames `g ..= g + lookahead`, so with the Live mode's declared lookahead of one frame
    /// the steps that must not move are those with `g + 1 < p`, and the step with
    /// `g + 1 == p` must move or the environment is ignoring the clip.
    #[test]
    fn nothing_before_the_declared_lookahead_moves_when_a_future_frame_is_perturbed() {
        let body = Body::canonical();
        let clip = walk(&body, 2, 0.4);
        let live = ModeConfig::live();
        let steps = 24;
        let clean = run(&live, &body, &clip, steps);

        let p = 14usize;
        let mut perturbed = clip.clone();
        let pose = &mut perturbed.frames[p];
        for a in &body.joints {
            pose.rotations[a.joint] = (Quat::from_rotation_vector([0.2, 0.0, 0.0])
                * pose.rotations[a.joint])
                .normalized();
        }
        let dirty = run(&live, &body, &perturbed, steps);

        assert_eq!(clean.len(), dirty.len());
        let mut moved = Vec::new();
        for (a, b) in clean.iter().zip(&dirty) {
            assert_eq!(a.arrival, b.arrival);
            let reach = a.arrival + live.lookahead();
            if reach < p {
                assert_eq!(
                    a, b,
                    "the step arriving at frame {} moved although its window stops at frame \
                     {reach}, before the perturbed frame {p}",
                    a.arrival
                );
            } else if a != b {
                moved.push(a.arrival);
            }
        }
        // The perturbation has to be visible, and the first step it is visible on is exactly
        // the one whose window reaches it. Otherwise the check above proves nothing.
        assert_eq!(
            moved.first().copied(),
            Some(p - live.lookahead()),
            "the perturbation first showed at {moved:?}, not at the frame that reads it"
        );
    }

    /// And the same perturbation *does* reach a Transfer policy earlier, which is what makes
    /// the Live bound a bound rather than a coincidence of this clip.
    #[test]
    fn the_transfer_window_reaches_a_frame_the_live_window_cannot() {
        let body = Body::canonical();
        let clip = walk(&body, 2, 0.4);
        let transfer = ModeConfig {
            envs: 1,
            ..ModeConfig::transfer()
        };
        let steps = 24;
        let p = 14usize;
        let clean = run(&transfer, &body, &clip, steps);
        let mut perturbed = clip.clone();
        let pose = &mut perturbed.frames[p];
        for a in &body.joints {
            pose.rotations[a.joint] = (Quat::from_rotation_vector([0.2, 0.0, 0.0])
                * pose.rotations[a.joint])
                .normalized();
        }
        let dirty = run(&transfer, &body, &perturbed, steps);
        let first = clean
            .iter()
            .zip(&dirty)
            .find(|(a, b)| a != b)
            .map(|(a, _)| a.arrival)
            .expect("the perturbation is visible somewhere");
        assert_eq!(first, p - transfer.lookahead());
        assert!(
            first < p - ModeConfig::live().lookahead(),
            "Transfer saw frame {p} at step {first}, no earlier than Live"
        );
    }

    /// Iterations and steps every measurement against a trained policy here shares, so that
    /// the trained-alongside gap and the distilled one are measured against *the same*
    /// teacher rather than against two runs that happen to be configured alike.
    const ITERATIONS: usize = 20;
    const STEPS: usize = 96;

    /// [`ModeConfig::transfer`] narrowed to Live's stack and to one environment: the teacher
    /// both Live measurements are made against. The narrowing is what makes the run fit in a
    /// test, and it is also the better measurement, because with the two stacks equal the
    /// only thing left between the modes is the lookahead.
    fn narrowed_transfer() -> ModeConfig {
        ModeConfig {
            hidden: vec![64, 64],
            envs: 1,
            ..ModeConfig::transfer()
        }
    }

    /// Trains one mode on `clip` with the PPO configuration both Live measurements share, and
    /// returns the trainer with its first and its last mean tracking error.
    fn train_mode(
        body: &Body,
        clip: &Clip,
        mode: &ModeConfig,
        iterations: usize,
        steps: usize,
    ) -> (Trainer<KinematicBackend>, f32, f32) {
        let cfg = mode.env_config(TrackingEnvConfig {
            termination: Termination {
                max_steps: 128,
                ..Termination::default()
            },
            seed: 1,
            ..TrackingEnvConfig::default()
        });
        let env = TrackingEnv::new(
            KinematicBackend::new(body.clone(), mode.envs),
            clip.clone(),
            cfg,
        )
        .expect("a valid env");
        let ppo = PpoConfig {
            epochs: 10,
            minibatch: 256,
            lr: 1e-3,
            max_grad_norm: None,
            entropy_coef: 0.0,
            seed: 1,
            ..PpoConfig::default()
        };
        let tcfg = TrainerConfig {
            steps,
            seed: 1,
            gamma: 0.6,
            lambda: 0.8,
            ..TrainerConfig::default()
        };
        let mut t =
            Trainer::new(env, mode.net(), ppo, tcfg, DeviceKind::Cpu).expect("a valid trainer");
        let (mut first, mut last) = (0.0f32, 0.0f32);
        for i in 0..iterations {
            let m = t.iterate().expect("an iteration");
            if i == 0 {
                first = m.rollout.tracking_error_mean;
            }
            last = m.rollout.tracking_error_mean;
        }
        (t, first, last)
    }

    /// One step of a teacher-driven rollout, with what each kind of Live policy reads at it.
    struct Row {
        /// The teacher's *normalised* observation, projected to the Live layout: what a
        /// student distilled from this teacher reads. Normalising first and projecting after
        /// is the same thing as projecting first and normalising with the teacher's own
        /// statistic for each kept slot, because [`project_obs`] copies slots and the two
        /// layouts agree on every block but the window — so a distilled student inherits the
        /// teacher's observation normaliser and has to be carried with it.
        student_obs: Vec<f32>,
        /// The same step's *raw* Live observation, for a Live policy that was trained
        /// separately and so carries a normaliser of its own.
        live_obs: Vec<f32>,
        /// The teacher's deterministic action at this step: the regression target, and the
        /// thing every gap below is measured against.
        action: Vec<f32>,
    }

    /// One rollout of `clip` under `teacher`'s own deterministic action, `steps` control steps
    /// long, recording what a Live policy would read at each.
    ///
    /// `seed` picks the episode start frames, so two rollouts at two seeds are two different
    /// trajectories of the same teacher on the same clip — which is what makes one of them a
    /// held-out rollout. Episodes end and the environment restarts inside one rollout, exactly
    /// as they do in training; this teacher is undertrained enough to lose the target's root
    /// after some tens of steps, so a single 136-step episode is not available to split.
    fn teacher_rollout(
        body: &Body,
        clip: &Clip,
        mode: &ModeConfig,
        teacher: &Trainer<KinematicBackend>,
        seed: u64,
        steps: usize,
    ) -> Vec<Row> {
        assert!(
            teacher.config().normalise_obs,
            "the projection of a normalised observation is only the student's input if the \
             teacher normalises at all"
        );
        let wide = mode.obs_layout(body, true);
        let narrow = ModeConfig::live().obs_layout(body, true);
        let cfg = mode.env_config(TrackingEnvConfig {
            seed,
            ..TrackingEnvConfig::default()
        });
        let mut env = TrackingEnv::new(KinematicBackend::new(body.clone(), 1), clip.clone(), cfg)
            .expect("a valid env");
        let mut obs = env.reset().to_vec();
        let mut rows = Vec::with_capacity(steps);
        let mut episodes = 1;
        for _ in 0..steps {
            let mut student_obs = vec![0.0f32; narrow.len()];
            project_obs(
                &wide,
                &narrow,
                &teacher.norm.normalise(&obs),
                &mut student_obs,
            )
            .expect("projects");
            let mut live_obs = vec![0.0f32; narrow.len()];
            project_obs(&wide, &narrow, &obs, &mut live_obs).expect("projects");
            let action = teacher.act_mean(&obs);
            let out = env.step(&action);
            episodes += usize::from(out.dones[0]);
            obs.clear();
            obs.extend_from_slice(out.obs);
            rows.push(Row {
                student_obs,
                live_obs,
                action,
            });
        }
        println!("rollout at seed {seed}: {steps} steps over {episodes} episodes");
        rows
    }

    /// Mean and worst absolute difference between the teacher's action and `act`'s, per action
    /// component over every row: the pair of statistics every gap here is reported as.
    fn action_gap(rows: &[Row], act: impl Fn(&Row) -> Vec<f32>) -> (f32, f32) {
        let (mut sum, mut worst, mut n) = (0.0f32, 0.0f32, 0.0f32);
        for row in rows {
            let a = act(row);
            assert_eq!(a.len(), row.action.len());
            for (x, y) in row.action.iter().zip(&a) {
                sum += (x - y).abs();
                worst = worst.max((x - y).abs());
                n += 1.0;
            }
        }
        assert!(n > 0.0, "an empty rollout has no gap");
        (sum / n, worst)
    }

    /// **The measured Live gap**, and what it is a gap between.
    ///
    /// Two policies, the two mode configurations, the same clip, the same PPO configuration
    /// and the same seed, trained alongside each other for fifteen iterations of 96 steps.
    /// There is no distillation here: this is the gap between *independently trained*
    /// policies, which is the distance a distilled student has to make up — and
    /// `a_distilled_live_student_matches_its_teacher_closer_than_one_trained_alongside`
    /// measures what it makes up of it.
    ///
    /// The Transfer stack is narrowed to the Live one's [64, 64] and to one environment, so
    /// that the run fits in a unit test — and that narrowing is the better measurement
    /// anyway: with the two stacks equal, the only thing left between the two policies is the
    /// **lookahead**, which is what the gap is supposed to be about. What it does *not*
    /// measure is the other half of the Transfer configuration, the larger network, which no
    /// budget here could train.
    ///
    /// Measured on the canonical body at seed 1, on `walk(body, 4, 0.4)`:
    ///
    /// | | window | lookahead | hidden | first | twentieth |
    /// |---|---|---|---|---|---|
    /// | Transfer | 12 | 11 frames, 0.367 s | [64, 64] | 0.3328 rad | 0.3062 rad |
    /// | Live | 2 | 1 frame, 33.3 ms | [64, 64] | 0.3326 rad | 0.2983 rad |
    ///
    /// so the measured gap is **-0.0079 rad, -2.6 % of the Transfer policy's error** after
    /// twenty iterations: at this budget the Live policy ends up *below* its teacher.
    ///
    /// **That sign is not a finding about Live.** It says this budget cannot resolve the gap's
    /// sign, which is why the assertion is that both descend and that the gap is small beside
    /// the error, and not that it is positive. Twenty iterations is not convergence (the two
    /// descend 8.0 % and 10.3 %, against the 24 % thirty iterations of 256 steps buy in
    /// [`crate::train`]), the clip is procedural, the backend has no solver, and most of what
    /// either policy buys this early is a shrinking action noise (`init_log_std` is 0).
    ///
    /// It was fifteen iterations and a **+0.0049 rad** gap until `RL-12` corrected the contact
    /// slots: two more slots is a wider observation, so every figure in this table is a
    /// re-measurement rather than a change in the policies. Fifteen iterations no longer put
    /// the Transfer run reliably on the descending side of its own assertion — it rose, 0.3328
    /// to 0.3384 — so the budget went to twenty, where the descent holds at 20, 25 and 30. That
    /// fragility is the measurement's, not the layout's.
    ///
    /// The gap [modes](../../../docs/modes.md) defines is between the two *outputs* rather
    /// than between two error figures, so that is measured too: driving the Transfer policy
    /// over 40 steps of the same clip and asking both policies for their deterministic action
    /// at every step — the Live one through [`project_obs`], so both read the same step — the
    /// actions differ by **0.2106 per component on average and 1.0326 at worst**, on a
    /// +/-1 action box: the worst component differs by more than the box's half-width. Two
    /// independently trained policies at this budget are not each other, and that figure is the
    /// distance a distillation step (`RL-10`) is there to close. It was 0.1839 / 0.8776 before
    /// `RL-12`'s slot correction widened the observation.
    #[test]
    fn the_live_policy_trails_the_transfer_policy_by_a_measured_gap() {
        let body = Body::canonical();
        let clip = walk(&body, 4, 0.4);
        let mut runs = Vec::new();
        for mode in [narrowed_transfer(), ModeConfig::live()] {
            let (t, first, last) = train_mode(&body, &clip, &mode, ITERATIONS, STEPS);
            println!(
                "{:8}: window {:2}, hidden {:?}, envs {} -> {first:.4} rad to {last:.4} rad",
                mode.mode.name(),
                mode.window,
                mode.hidden,
                mode.envs
            );
            runs.push((mode, t, first, last));
        }
        let (tf, tl) = (runs[0].2, runs[0].3);
        let (lf, ll) = (runs[1].2, runs[1].3);
        assert!(tl < tf, "the transfer policy did not descend: {tf} to {tl}");
        assert!(ll < lf, "the live policy did not descend: {lf} to {ll}");
        let gap = ll - tl;
        println!(
            "live gap: {gap:.4} rad, {:.1}% of transfer",
            100.0 * gap / tl
        );
        assert!(gap.is_finite());
        assert!(
            gap < 0.5 * tl,
            "the live policy is not in the same place as its teacher: {ll} against {tl}"
        );

        // The gap [modes](../../../docs/modes.md) actually defines: the Live *output* against
        // the Transfer output on the same clip, with both policies reading the same step —
        // the Live one through `project_obs`, which is what makes "the same step" mean
        // something.
        let wide = runs[0].0.obs_layout(&body, true);
        let narrow = runs[1].0.obs_layout(&body, true);
        let cfg = runs[0].0.env_config(TrackingEnvConfig {
            reference_state_init: false,
            termination: Termination {
                max_steps: 1000,
                ..Termination::default()
            },
            ..TrackingEnvConfig::default()
        });
        let mut env = TrackingEnv::new(KinematicBackend::new(body.clone(), 1), clip.clone(), cfg)
            .expect("a valid env");
        let mut obs = env.reset().to_vec();
        let mut projected = vec![0.0f32; narrow.len()];
        let (mut sum, mut worst, mut n) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..40 {
            project_obs(&wide, &narrow, &obs, &mut projected).expect("projects");
            let teacher = runs[0].1.act_mean(&obs);
            let student = runs[1].1.act_mean(&projected);
            assert_eq!(teacher.len(), student.len());
            for (a, b) in teacher.iter().zip(&student) {
                sum += (a - b).abs();
                worst = worst.max((a - b).abs());
                n += 1.0;
            }
            let out = env.step(&teacher);
            obs.clear();
            obs.extend_from_slice(out.obs);
        }
        let output_gap = sum / n;
        println!(
            "live output gap over 40 steps: {output_gap:.4} mean, {worst:.4} worst, per \
             action component on a +/-1 box"
        );
        assert!(output_gap.is_finite() && output_gap > 0.0);
        assert!(
            worst <= 2.0,
            "an action component cannot differ by more than the box"
        );
    }

    /// **A Live student distilled from a Transfer teacher, measured where it was not fitted**
    /// (`RL-10`).
    ///
    /// The teacher is the one above: [`narrowed_transfer`] at seed 1, fifteen iterations of 96
    /// steps on `walk(body, 4, 0.4)`. Two rollouts of that clip are then driven by the
    /// teacher's own deterministic action — 120 steps at seed 11 to fit on, and 60 steps at
    /// seed 23, a **separate rollout**, to measure on. Two seeds rather than two stretches of
    /// one episode because this teacher loses the target's root after some tens of steps, so
    /// there is no 180-step episode to cut in half; the seed picks the episode start frames,
    /// so the held-out rollout is a different trajectory of the same teacher on the same clip.
    /// It is held out in the sense that no row of it was fitted on, not in the sense of a
    /// different motion: both rollouts walk the same 144-frame procedural clip. The student is
    /// `mocap-nn`'s `DistillLearner` on Live's [64, 64] stack, 300 full-batch Adam steps at
    /// 1e-3 against the teacher's deterministic action, `value_coef` at its default zero.
    ///
    /// **Three numbers, three different things.** They are not a series and must not be read
    /// as one:
    ///
    /// | | spans | mean | worst |
    /// |---|---|---|---|
    /// | `mocap-nn`'s same-architecture residual | neither | 0.0136 | 0.0612 |
    /// | distilled, here | the projection and the lookahead | **0.0101** | **0.3618** |
    /// | trained alongside (above) | those two, and a separate training run | 0.1834 | 0.8678 |
    ///
    /// all per action component on a +/-1 box, the last two on the held-out rollout. The first
    /// is `mocap-nn`'s own check that the regression step works at all, with the student the same architecture as the teacher and
    /// reading the same observation, so it spans *neither* of the two things a Live student
    /// faces. The second spans the observation projection and the 11-frame-to-1-frame
    /// lookahead difference, and nothing else: the architecture is the teacher's own and the
    /// student is fitted to it rather than trained. The third adds a separately trained policy
    /// — two runs that were never asked to be each other — which is why it is the one a
    /// distillation is supposed to beat. That figure is re-measured here on the held-out
    /// rollout rather than quoted, because `RL-4`'s 0.2106 / 1.0326 is over the first 40 steps
    /// of one deterministic episode, and a gap over one rollout is not a gap over another. It
    /// comes out at 0.1834 / 0.8678, which is close enough to say the held-out rollout is not
    /// an unusually easy one, and is still the same quantity measured twice rather than two
    /// quantities.
    ///
    /// **The distilled gap is 18x smaller in the mean and 2.4x smaller at worst**, so the
    /// design rule [modes](../../../docs/modes.md) states — a Live model is distilled from a
    /// Transfer one rather than trained on its own — is supported at this budget rather than
    /// contradicted. What the mean hides is that the worst component only falls by 2.4x and
    /// stays six times `mocap-nn`'s same-architecture 0.0612: the mean says a 1-frame student
    /// can follow an 11-frame teacher almost everywhere on this clip, and the worst says there
    /// are steps where it cannot, which is what the missing lookahead costs. The fit set reads
    /// 0.0054 / 0.0444 — half the held-out mean and an eighth of its worst — so most of that
    /// worst component is generalisation and not the regression failing to converge. A clip
    /// with less predictable intent would move both numbers and nothing here bounds by how
    /// much.
    ///
    /// What the student does **not** inherit: no usable critic (`value_coef` is zero and no
    /// value targets are supplied, so its value head is wherever initialisation put it), and
    /// not the teacher's exploration scale (the log standard deviation is a parameter rather
    /// than a function of the observation, so the student keeps its own `init_log_std`, which
    /// `ModeConfig::net` sets to 0). It does carry the teacher's observation normaliser, which
    /// is what `Row::student_obs` is projected through. So a student distilled this way is
    /// ready to *act* deterministically and is not ready to be fine-tuned with PPO or to be
    /// sampled from.
    ///
    /// The assertions are decreases and comparisons, never bars: the regression loss falls, the
    /// held-out gap falls from where initialisation put it, and the distilled gap is below the
    /// trained-alongside one. Every figure is this wiring at this budget on a procedural clip
    /// with no solver behind it, and none of it is a motion measurement.
    #[test]
    fn a_distilled_live_student_matches_its_teacher_closer_than_one_trained_alongside() {
        let body = Body::canonical();
        let clip = walk(&body, 4, 0.4);
        let transfer = narrowed_transfer();
        let live = ModeConfig::live();
        let (teacher, _, _) = train_mode(&body, &clip, &transfer, ITERATIONS, STEPS);
        let (alongside, _, _) = train_mode(&body, &clip, &live, ITERATIONS, STEPS);

        let (fit_steps, held_steps) = (120, 60);
        let fit = teacher_rollout(&body, &clip, &transfer, &teacher, 11, fit_steps);
        let held = teacher_rollout(&body, &clip, &transfer, &teacher, 23, held_steps);
        let (fit, held) = (&fit[..], &held[..]);

        let narrow = live.obs_layout(&body, true);
        let action_dim = fit[0].action.len();
        let mut net = live.net();
        net.obs = narrow.len();
        net.action = action_dim;
        let mut student = DistillLearner::new(
            DistillConfig {
                lr: 1e-3,
                seed: 1,
                ..DistillConfig::default()
            },
            net,
            DeviceKind::Cpu,
        )
        .expect("a valid student");

        let before = action_gap(held, |r| student.student().act_mean(&r.student_obs));
        let batch = DistillBatch {
            obs: fit
                .iter()
                .flat_map(|r| r.student_obs.iter().copied())
                .collect(),
            actions: fit.iter().flat_map(|r| r.action.iter().copied()).collect(),
            values: Vec::new(),
            obs_dim: narrow.len(),
            action_dim,
        };
        assert_eq!(batch.rows(), fit_steps);
        let (mut first, mut last) = (0.0f32, 0.0f32);
        for i in 0..300 {
            let m = student.step(&batch).expect("a regression step");
            if i == 0 {
                first = m.action_loss;
            }
            last = m.action_loss;
        }
        let after = action_gap(held, |r| student.student().act_mean(&r.student_obs));
        let fitted = action_gap(fit, |r| student.student().act_mean(&r.student_obs));
        let along = action_gap(held, |r| alongside.act_mean(&r.live_obs));

        println!(
            "distillation loss over 300 steps on {fit_steps} rows: {first:.4} to {last:.4} MSE"
        );
        println!(
            "held-out rollout ({held_steps} steps), per action component on a +/-1 box:\n  \
             distilled   {:.4} mean, {:.4} worst (spans the projection and the lookahead)\n  \
             alongside   {:.4} mean, {:.4} worst (and a separate training run)\n  \
             untrained   {:.4} mean, {:.4} worst (the student before any step)\n  \
             fit set     {:.4} mean, {:.4} worst (the rollout it was fitted on)",
            after.0, after.1, along.0, along.1, before.0, before.1, fitted.0, fitted.1
        );

        assert!(
            last < first,
            "the regression did not descend: {first} to {last}"
        );
        assert!(
            after.0 < before.0,
            "fitting the student did not bring it closer to its teacher: {} to {}",
            before.0,
            after.0
        );
        assert!(
            after.0 < along.0 && after.1 < along.1,
            "the distilled student is no closer to the teacher than one trained alongside it: \
             {:.4}/{:.4} against {:.4}/{:.4}",
            after.0,
            after.1,
            along.0,
            along.1
        );
    }

    /// A Live environment and a Live network, end to end: the configuration a daemon would
    /// hold at one tick, actually constructed and stepped.
    #[test]
    fn the_live_configuration_builds_an_environment_and_a_network_that_fit_each_other() {
        let body = Body::canonical();
        let live = ModeConfig::live();
        let cfg = live.env_config(TrackingEnvConfig::default());
        let mut env = TrackingEnv::new(
            KinematicBackend::new(body.clone(), live.envs),
            walk(&body, 1, 0.4),
            cfg,
        )
        .expect("a valid env");
        assert_eq!(env.envs(), 1);
        assert_eq!(env.obs_dim(), live.obs_layout(&body, true).len());
        let mut net = live.net();
        net.obs = env.obs_dim();
        net.action = env.action_dim();
        net.validate().expect("a valid network");
        let zeros = vec![0.0f32; env.action_dim()];
        let out = env.step(&zeros);
        assert!(out.rewards[0].is_finite());
        assert!(BodyState::rest(&body).is_finite());
    }
}
