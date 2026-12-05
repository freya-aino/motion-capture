//! The PPO training loop and its checkpoints.
//!
//! [`Trainer`] owns the three things one iteration needs — the environment, the learner and
//! the observation normaliser — and [`Trainer::iterate`] is one turn of the crank: collect a
//! rollout, estimate advantages, normalise them, update.
//!
//! A checkpoint carries [`mocap_physics::Body::desc_hash`], and [`Trainer::load`] refuses a
//! checkpoint whose hash does not match the body in hand. A policy is a function of the
//! skeleton's proportions, the segment masses and the actuator gains; replaying one on a
//! different body produces motion that looks like a bug in the policy and is not.
//!
//! **This loop has never trained anything worth keeping.** There is no mocap corpus here and
//! no usable GPU, so what it can be run on is the procedural clips of [`crate::clips`]. The
//! test below asserts that the mean tracking error *decreases*, which is a statement about
//! the loop being wired up correctly. It is not a quality bar and there is no quality result.

use crate::RlError;
use crate::env::{TrackingEnv, VecEnv};
use crate::rollout::{Collector, RolloutStats};
use mocap_data::rng::Rng;
use mocap_nn::backend::DeviceKind;
use mocap_nn::checkpoint;
use mocap_nn::norm::RunningNorm;
use mocap_nn::policy::ActorCriticConfig;
use mocap_nn::ppo::{PpoConfig, PpoLearner, PpoMetrics, Rollout};
use mocap_physics::PhysicsBackend;
use serde::{Deserialize, Serialize};

/// Checkpoint format version this module writes and the newest it reads.
pub const CHECKPOINT_VERSION: u32 = 1;

/// How the loop is run. The PPO knobs themselves live in [`PpoConfig`].
#[derive(Clone, Copy, Debug)]
pub struct TrainerConfig {
    /// Control steps per environment per iteration.
    pub steps: usize,
    pub gamma: f32,
    pub lambda: f32,
    /// Normalise observations with a running mean and variance that travels in the
    /// checkpoint. Leave it on: the observation mixes radians, metres and flags.
    pub normalise_obs: bool,
    /// Seeds the action sampling. The policy's own initialisation is seeded by
    /// [`PpoConfig::seed`].
    pub seed: u64,
}

impl Default for TrainerConfig {
    fn default() -> TrainerConfig {
        TrainerConfig {
            steps: 256,
            gamma: 0.99,
            lambda: 0.95,
            normalise_obs: true,
            seed: 0,
        }
    }
}

/// What one iteration did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterationMetrics {
    /// Iterations completed before this one.
    pub iteration: u64,
    pub rollout: RolloutStats,
    pub ppo: PpoMetrics,
}

/// The environment, the learner and the normaliser, plus one iteration of PPO over them.
pub struct Trainer<B: PhysicsBackend> {
    pub env: TrackingEnv<B>,
    pub learner: PpoLearner,
    pub norm: RunningNorm,
    cfg: TrainerConfig,
    collector: Collector,
    rng: Rng,
    iterations: u64,
}

impl<B: PhysicsBackend> Trainer<B> {
    /// Builds a trainer with a fresh policy of `net`'s shape on a device of `kind`.
    ///
    /// `net`'s observation and action widths are overwritten with the environment's, so a
    /// caller only chooses the hidden stack and the activation.
    pub fn new(
        env: TrackingEnv<B>,
        mut net: ActorCriticConfig,
        ppo: PpoConfig,
        cfg: TrainerConfig,
        kind: DeviceKind,
    ) -> Result<Trainer<B>, RlError> {
        if cfg.steps == 0 {
            return Err(RlError::Invalid {
                what: "steps",
                why: "an iteration needs at least one control step".into(),
            });
        }
        net.obs = env.obs_dim();
        net.action = env.action_dim();
        let norm = RunningNorm::new(net.obs);
        let learner = PpoLearner::new(ppo, net, kind)?;
        Ok(Trainer {
            collector: Collector::new(cfg.gamma, cfg.lambda),
            rng: Rng::from_parts(&[cfg.seed, 0x5253]),
            iterations: 0,
            cfg,
            norm,
            learner,
            env,
        })
    }

    pub fn config(&self) -> &TrainerConfig {
        &self.cfg
    }

    /// Iterations completed so far.
    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    /// One turn of the crank: collect, estimate, update.
    pub fn iterate(&mut self) -> Result<IterationMetrics, RlError> {
        let mut out = Rollout::default();
        let norm = if self.cfg.normalise_obs {
            Some(&mut self.norm)
        } else {
            None
        };
        let rollout = self.collector.collect(
            &mut self.env,
            self.learner.policy(),
            norm,
            &mut self.rng,
            self.cfg.steps,
            &mut out,
        )?;
        let ppo = self.learner.update(&out)?;
        let iteration = self.iterations;
        self.iterations += 1;
        Ok(IterationMetrics {
            iteration,
            rollout,
            ppo,
        })
    }

    /// The deterministic action of the current policy for one raw observation, normalised the
    /// way training normalises it. What an evaluation or a checkpoint comparison should use.
    pub fn act_mean(&self, obs: &[f32]) -> Vec<f32> {
        if self.cfg.normalise_obs {
            self.learner.policy().act_mean(&self.norm.normalise(obs))
        } else {
            self.learner.policy().act_mean(obs)
        }
    }

    /// The header plus the learner's own bytes, in two sections.
    pub fn save(&self) -> Result<Vec<u8>, RlError> {
        let header = CheckpointHeader {
            version: CHECKPOINT_VERSION,
            desc_hash: self.env.backend().body().desc_hash,
            obs_dim: self.env.obs_dim(),
            action_dim: self.env.action_dim(),
            iterations: self.iterations,
            norm: self.norm.clone(),
        };
        let json = serde_json::to_vec(&header)
            .map_err(|e| RlError::Checkpoint(format!("could not write the header: {e}")))?;
        let learner = self.learner.save()?;
        Ok(checkpoint::pack(&[&json, &learner]))
    }

    /// Restores what [`save`](Self::save) wrote.
    ///
    /// Fails with [`RlError::BodyMismatch`] when the checkpoint was trained on a different
    /// body, and with [`RlError::Width`] when the observation or action layout has changed.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), RlError> {
        let sections = checkpoint::unpack(bytes, 2)?;
        let header: CheckpointHeader = serde_json::from_slice(sections[0])
            .map_err(|e| RlError::Checkpoint(format!("could not read the header: {e}")))?;
        if header.version == 0 || header.version > CHECKPOINT_VERSION {
            return Err(RlError::Checkpoint(format!(
                "checkpoint version {} is not one this reader supports (1..={CHECKPOINT_VERSION})",
                header.version
            )));
        }
        let body = self.env.backend().body().desc_hash;
        if header.desc_hash != body {
            return Err(RlError::BodyMismatch {
                want: header.desc_hash,
                got: body,
            });
        }
        if header.obs_dim != self.env.obs_dim() {
            return Err(RlError::Width {
                what: "checkpoint observation",
                expected: self.env.obs_dim(),
                got: header.obs_dim,
            });
        }
        if header.action_dim != self.env.action_dim() {
            return Err(RlError::Width {
                what: "checkpoint action",
                expected: self.env.action_dim(),
                got: header.action_dim,
            });
        }
        if header.norm.dims() != self.env.obs_dim() {
            return Err(RlError::Width {
                what: "checkpoint normaliser",
                expected: self.env.obs_dim(),
                got: header.norm.dims(),
            });
        }
        self.learner.load(sections[1])?;
        self.norm = header.norm;
        self.iterations = header.iterations;
        self.collector.restart();
        Ok(())
    }
}

/// The checkpoint's first section: everything about the run that is not a tensor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointHeader {
    pub version: u32,
    /// [`mocap_physics::Body::desc_hash`] of the body this policy was trained on.
    pub desc_hash: u64,
    pub obs_dim: usize,
    pub action_dim: usize,
    pub iterations: u64,
    pub norm: RunningNorm,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::stand;
    use crate::env::TrackingEnvConfig;
    use crate::episode::Termination;
    use mocap_nn::mlp::Activation;
    use mocap_physics::{Body, BodyState, KinematicBackend};

    fn trainer(seed: u64, steps: usize) -> Trainer<KinematicBackend> {
        let body = Body::canonical();
        let clip = stand(&body.rig, 60);
        let cfg = TrackingEnvConfig {
            // One intent frame: `stand` has nothing to look ahead at, and a narrower
            // observation keeps the test's cost down.
            window: 1,
            termination: Termination {
                max_steps: 128,
                ..Termination::default()
            },
            seed,
            ..TrackingEnvConfig::default()
        };
        let env = TrackingEnv::new(KinematicBackend::new(body, 8), clip, cfg).expect("a valid env");
        let net = ActorCriticConfig {
            hidden: vec![64, 64],
            activation: Activation::Tanh,
            shared_trunk: false,
            init_log_std: 0.0,
            obs: 0,
            action: 0,
        };
        let ppo = PpoConfig {
            epochs: 10,
            minibatch: 256,
            lr: 1e-3,
            max_grad_norm: None,
            entropy_coef: 0.0,
            seed,
            ..PpoConfig::default()
        };
        let tcfg = TrainerConfig {
            steps,
            seed,
            gamma: 0.6,
            lambda: 0.8,
            ..TrainerConfig::default()
        };
        Trainer::new(env, net, ppo, tcfg, DeviceKind::Cpu).expect("a valid trainer")
    }

    /// The claim is a **decrease**, not a quality bar: 30 iterations of 256 steps on the
    /// `stand` clip must leave the mean tracking error at most 80% of what the first
    /// iteration measured. Nothing here says the resulting motion is good, and nothing
    /// could: the clip is a procedural rest pose and the backend is not a dynamics solver.
    ///
    /// Measured: 0.319 rad down to 0.225 rad, a 29% reduction, with the mean reward rising
    /// from 0.379 to 0.454; at seed 7 it is 0.312 down to 0.231, a 26% reduction. The
    /// descent is monotone over the thirty iterations in both runs.
    ///
    /// Two of the hyperparameters here are load-bearing, and finding that out cost most of
    /// the work on this step, so they are written down rather than left as magic.
    ///
    /// `gamma = 0.6` — short, for a reinforcement-learning discount. The reward is dense and
    /// per-step, and a PD joint reaches its target with a time constant of 0.1 s, so an
    /// action's consequences are five or six frames deep and no deeper. At `gamma = 0.95` the
    /// return sums twenty frames, the single action's contribution is a twentieth of the
    /// signal, and with a critic trained on a few thousand samples the advantage is noise:
    /// the run then sits flat for thirty iterations, which is what it did.
    ///
    /// `max_grad_norm = None` — the whole-model clip at 0.5 is shared across ninety thousand
    /// parameters, so the hundred and fifty-three `log_std` entries get a vanishing share of
    /// it and the policy's exploration never shrinks.
    ///
    /// One honest caveat about `stand` as a benchmark: its target is the rest pose, so the
    /// optimal action is all zeros, and an actor head initialised near zero already produces
    /// it. What a run on `stand` can learn is therefore mostly to stop thrashing, not to
    /// reach a pose. A clip whose targets move is a sterner test of the same loop.
    #[test]
    fn thirty_iterations_on_stand_reduce_the_mean_tracking_error_by_a_fifth() {
        let mut t = trainer(1, 256);
        let mut first = 0.0f32;
        let mut last = 0.0f32;
        for i in 0..30 {
            let m = t.iterate().expect("an iteration");
            assert!(m.rollout.tracking_error_mean.is_finite(), "iteration {i}");
            assert!(m.ppo.policy_loss.is_finite() && m.ppo.value_loss.is_finite());
            if i == 0 {
                first = m.rollout.tracking_error_mean;
            }
            last = m.rollout.tracking_error_mean;
        }
        assert!(first > 0.0, "nothing to improve on: {first}");
        assert!(
            last <= 0.8 * first,
            "tracking error went from {first} to {last}, a {:.1}% change",
            100.0 * (last / first - 1.0)
        );
        assert_eq!(t.iterations(), 30);
    }

    #[test]
    fn a_checkpoint_round_trip_gives_an_identical_deterministic_action() {
        let mut t = trainer(2, 32);
        t.iterate().expect("an iteration");
        t.iterate().expect("an iteration");
        let body = Body::canonical();
        let obs = {
            let layout = t.env.obs_layout();
            let state = BodyState::rest(&body);
            let style = mocap_style::StyleParams::default();
            let ctx = crate::obs::ObsContext {
                body: &body,
                state: &state,
                contacts: &[],
                intent: &[],
                confidence: &[],
                style: &style,
                phase: 0.0,
            };
            let mut v = vec![0.0f32; layout.len()];
            layout.encode(&ctx, &mut v);
            v
        };
        let before = t.act_mean(&obs);
        let bytes = t.save().expect("saves");

        // A different trainer, same shapes, then loaded: the action must come back exactly.
        let mut other = trainer(99, 32);
        other.iterate().expect("an iteration");
        assert_ne!(
            other.act_mean(&obs),
            before,
            "a fresh policy is not the same one"
        );
        other.load(&bytes).expect("loads");
        assert_eq!(other.act_mean(&obs), before);
        assert_eq!(other.iterations(), t.iterations());
        assert_eq!(other.norm.count(), t.norm.count());
        assert_eq!(other.norm.mean(), t.norm.mean());
    }

    #[test]
    fn a_desc_hash_mismatch_on_load_is_an_error() {
        let mut t = trainer(3, 16);
        t.iterate().expect("an iteration");
        let mut bytes = t.save().expect("saves");
        // Rewrite the hash in the header, which is the first section's JSON.
        let sections = checkpoint::unpack(&bytes, 2).expect("unpacks");
        let mut header: CheckpointHeader =
            serde_json::from_slice(sections[0]).expect("a readable header");
        assert_eq!(header.desc_hash, t.env.backend().body().desc_hash);
        header.desc_hash ^= 0xdead_beef;
        let json = serde_json::to_vec(&header).expect("writes");
        let learner = sections[1].to_vec();
        bytes = checkpoint::pack(&[&json, &learner]);

        match t.load(&bytes) {
            Err(RlError::BodyMismatch { want, got }) => {
                assert_eq!(want, header.desc_hash);
                assert_eq!(got, t.env.backend().body().desc_hash);
            }
            other => panic!("expected a body mismatch, got {other:?}"),
        }
    }

    #[test]
    fn a_truncated_or_foreign_checkpoint_is_an_error_rather_than_a_panic() {
        let mut t = trainer(4, 16);
        assert!(t.load(&[]).is_err());
        assert!(t.load(&[0u8; 4]).is_err());
        let bytes = t.save().expect("saves");
        assert!(t.load(&bytes[..bytes.len() / 2]).is_err());
    }

    #[test]
    fn a_zero_step_iteration_is_rejected_at_construction() {
        let body = Body::canonical();
        let clip = stand(&body.rig, 10);
        let env = TrackingEnv::new(
            KinematicBackend::new(body, 1),
            clip,
            TrackingEnvConfig::default(),
        )
        .expect("a valid env");
        let net = ActorCriticConfig::new(1, 1, 8);
        let cfg = TrainerConfig {
            steps: 0,
            ..TrainerConfig::default()
        };
        assert!(Trainer::new(env, net, PpoConfig::default(), cfg, DeviceKind::Cpu).is_err());
    }
}
