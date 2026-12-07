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
//! It carries a **second** hash for the same reason: [`crate::obs::ObsLayout::schema_hash`],
//! the observation layout's own meaning (`RL-9`). The body hash cannot speak for it — the
//! observation belongs to this crate, and nothing about it reaches the body description — and
//! the widths below cannot either, because a reordered contact block or a block that starts
//! carrying something else is the same width and a different observation. A checkpoint written
//! before the hash existed carries `0`, which is refused with a message of its own rather than
//! read as "no change".
//!
//! **This loop has never trained anything worth keeping.** There is no mocap corpus here and
//! no usable GPU, so what it can be run on is the procedural clips of [`crate::clips`]. The
//! tests below assert that the mean tracking error *decreases* — on a `walk`, which is a
//! target that moves, and on `stand` as a control — which is a statement about the loop being
//! wired up correctly. It is not a quality bar and there is no quality result.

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
            obs_schema: self.env.obs_layout().schema_hash(),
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
    /// body, with [`RlError::ObsLayoutMismatch`] when it was trained against a different
    /// observation layout — including an unhashed one, which is any checkpoint older than
    /// `RL-9` — and with [`RlError::Width`] when a width disagrees.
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
        // Before the widths, because it is the stronger statement: a layout can change
        // meaning without changing width, and a reader that reported the width first would
        // say nothing at all about the layout in that case.
        let obs_schema = self.env.obs_layout().schema_hash();
        if header.obs_schema != obs_schema {
            return Err(RlError::ObsLayoutMismatch {
                want: header.obs_schema,
                got: obs_schema,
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
    /// [`crate::obs::ObsLayout::schema_hash`] of the observation layout it was trained
    /// against. `0` — the serde default — means the checkpoint predates the hash and was
    /// written against the four-slot contact block `RL-9` replaced; [`Trainer::load`] refuses
    /// it with a message rather than letting the absence read as agreement.
    #[serde(default)]
    pub obs_schema: u64,
    pub obs_dim: usize,
    pub action_dim: usize,
    pub iterations: u64,
    pub norm: RunningNorm,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{Clip, stand, walk};
    use crate::env::TrackingEnvConfig;
    use crate::episode::Termination;
    use mocap_nn::mlp::Activation;
    use mocap_physics::{Body, BodyState, KinematicBackend};

    /// A trainer on `stand`, for the tests that are about checkpoints rather than learning.
    fn trainer(seed: u64, steps: usize) -> Trainer<KinematicBackend> {
        let body = Body::canonical();
        on(stand(&body, 60), seed, steps)
    }

    /// A trainer on `clip`, which is the only thing the learning tests vary.
    fn on(clip: Clip, seed: u64, steps: usize) -> Trainer<KinematicBackend> {
        let body = Body::canonical();
        let cfg = TrackingEnvConfig {
            // One intent frame. A wider window is a wider observation and a slower test, and
            // the lookahead is not what either learning test is about: a policy that tracks
            // the target it is *on* is the thing the loop has to be able to improve.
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

    /// Thirty iterations of 256 steps, and how far the mean tracking error fell: the figures
    /// the learning tests below assert a *decrease* on.
    fn descent(clip: Clip, seed: u64) -> (f32, f32) {
        let mut t = on(clip, seed, 256);
        let mut first = 0.0f32;
        let mut last = 0.0f32;
        let (mut first_reward, mut last_reward) = (0.0f32, 0.0f32);
        for i in 0..30 {
            let m = t.iterate().expect("an iteration");
            assert!(m.rollout.tracking_error_mean.is_finite(), "iteration {i}");
            assert!(m.ppo.policy_loss.is_finite() && m.ppo.value_loss.is_finite());
            if i == 0 {
                first = m.rollout.tracking_error_mean;
                first_reward = m.rollout.reward_mean;
            }
            last = m.rollout.tracking_error_mean;
            last_reward = m.rollout.reward_mean;
        }
        assert_eq!(t.iterations(), 30);
        assert!(first > 0.0, "nothing to improve on: {first}");
        // Printed rather than asserted: the figures in this module's documentation and in the
        // SPEC are re-read from here whenever something upstream of the policy's input
        // changes, which `RL-9`'s wider observation is the second instance of (`PHY-8` was
        // the first). The assertion is the decrease.
        println!(
            "{} at seed {seed}: {first:.4} rad -> {last:.4} rad, {:.1}%; \
             mean reward {first_reward:.3} -> {last_reward:.3}",
            t.env.clip().name,
            100.0 * (last / first - 1.0)
        );
        (first, last)
    }

    /// Why the benchmark had to move, asserted rather than argued (`RL-6`): the all-zero
    /// action asks every joint to hold the rest pose, which *is* `stand`'s target and is no
    /// frame of a `walk`.
    ///
    /// Measured by stepping sixty control steps with zeros and reading the reward's own
    /// rotation error back: **exactly 0 rad on `stand`**, and **0.0406 rad on a walk**. So
    /// `stand`'s optimum is reachable by the action an actor head initialised near zero
    /// already emits, and the walk's is not.
    ///
    /// The honest qualification, since the figures are right here: thirty iterations leave the
    /// walk at 0.2301 rad, which is still well above this 0.0406, so most of what the loop
    /// buys over thirty iterations on *either* clip is a shrinking sampled action noise —
    /// `init_log_std` is 0, a standard deviation of 1 on a ±1 action box. What the walk adds
    /// is that a perfectly quiet policy would still have 0.0406 rad left to close on it, and
    /// on `stand` it would have none.
    #[test]
    fn the_zero_action_tracks_stand_and_does_not_track_a_walk() {
        let body = Body::canonical();
        let mut err = Vec::new();
        for clip in [stand(&body, 60), walk(&body, 4, 0.4)] {
            let mut t = on(clip, 11, 16);
            let zeros = vec![0.0f32; t.env.envs() * t.env.action_dim()];
            t.env.reset();
            let mut sum = 0.0f32;
            let mut n = 0.0f32;
            for _ in 0..60 {
                let out = t.env.step(&zeros);
                for term in out.terms {
                    sum += term.rotation;
                    n += 1.0;
                }
            }
            err.push(sum / n);
        }
        assert!(err[0] < 1e-6, "zeros already track stand: {}", err[0]);
        assert!(err[1] > 0.03, "zeros already track a walk: {}", err[1]);
    }

    /// The claim is a **decrease**, not a quality bar: thirty iterations of 256 steps on a
    /// `walk` must leave the mean tracking error below nine tenths of what the first
    /// iteration measured. Nothing here says the resulting motion is good, and nothing
    /// could: the clip is a procedural trajectory and the backend is not a dynamics solver.
    ///
    /// **`walk`, not `stand`** (`RL-6`). `stand`'s target is the rest pose, so its optimal
    /// action is all zeros and an actor head initialised near zero already produces it: what
    /// a run on `stand` mostly learns is to stop thrashing, not to reach a pose. A `walk`
    /// gives the policy a target that moves under it, one the zero action does not track,
    /// and the loop has to close a gap it did not start inside.
    ///
    /// Measured, at 256 steps over 30 iterations of `walk(body, 4, 0.4)`: **0.3023 rad down
    /// to 0.2301 rad**, a 24 % reduction, with the mean reward rising from 0.322 to 0.363; at
    /// seed 7 (the test below), 0.2996 down to 0.2343, 22 %. The descent is **not** monotone
    /// — seed 1 ticks up ten times over the thirty iterations, the largest by 5 mrad and
    /// three of them by under half a milliradian, and seed 7 four times, the largest by
    /// 6 mrad — which is a sampled rollout and not a trend.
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
    #[test]
    fn thirty_iterations_on_a_walk_reduce_the_mean_tracking_error() {
        let body = Body::canonical();
        let (first, last) = descent(walk(&body, 4, 0.4), 1);
        assert!(
            last <= 0.9 * first,
            "tracking error went from {first} to {last}, a {:.1}% change",
            100.0 * (last / first - 1.0)
        );
    }

    /// And at a second seed, because one sampled run is not a result. Measured: 0.2996 rad
    /// down to 0.2343 rad, 22 %.
    #[test]
    fn the_same_thirty_iterations_reduce_it_at_another_seed() {
        let body = Body::canonical();
        let (first, last) = descent(walk(&body, 4, 0.4), 7);
        assert!(
            last <= 0.9 * first,
            "tracking error went from {first} to {last}, a {:.1}% change",
            100.0 * (last / first - 1.0)
        );
    }

    /// `stand` keeps a case of its own, and this is what it tests that a `walk` does not: the
    /// target never moves, so the mean tracking error measures only the policy's own
    /// deviation from a fixed optimum. There is no component of it that comes from the
    /// reference going somewhere, which makes it the one run where a *failure* to descend
    /// cannot be blamed on the clip. It is a control on the loop, not a benchmark of it —
    /// the optimal action is all zeros, and an actor initialised near zero starts near it.
    ///
    /// Measured: 0.3192 rad down to 0.2242 rad at seed 1, 0.3124 to 0.2216 at seed 7. Those
    /// figures used to read 0.3193 → 0.2212 and 0.3123 → 0.2213, which is what this crate's
    /// SPEC recorded after `PHY-1`; the first iteration reproduces and the thirtieth does
    /// not, because `PHY-8` has since rescaled the action box, so the same action means a
    /// slightly different target and the thirty runs diverge. Nothing was wrong with either
    /// figure; a learned number measured before a change to the action mapping is simply not
    /// the same measurement.
    #[test]
    fn thirty_iterations_on_stand_reduce_it_too_against_a_target_that_never_moves() {
        let body = Body::canonical();
        let (first, last) = descent(stand(&body, 60), 1);
        assert!(
            last <= 0.9 * first,
            "tracking error went from {first} to {last}, a {:.1}% change",
            100.0 * (last / first - 1.0)
        );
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

    /// `RL-9`'s invalidation mechanism, from the side that matters: a checkpoint written
    /// against the **old** observation layout is refused, with a message that says why.
    ///
    /// "Written against the old layout" is not simulated by flipping a bit — the old writer
    /// did not have the field at all, so the field is *removed* from the header JSON, which is
    /// byte-for-byte what a pre-`RL-9` `save` produced. The absence reads back as `0` and `0`
    /// is refused, so the layout change cannot be crossed silently.
    #[test]
    fn a_checkpoint_written_under_the_old_observation_layout_is_refused_with_a_message() {
        let mut t = trainer(5, 16);
        t.iterate().expect("an iteration");
        let bytes = t.save().expect("saves");
        let sections = checkpoint::unpack(&bytes, 2).expect("unpacks");
        let mut header: serde_json::Value =
            serde_json::from_slice(sections[0]).expect("a readable header");
        let hash = t.env.obs_layout().schema_hash();
        assert_eq!(
            header["obs_schema"].as_u64(),
            Some(hash),
            "a fresh checkpoint records the layout it was trained against"
        );
        assert!(
            header
                .as_object_mut()
                .expect("a JSON object")
                .remove("obs_schema")
                .is_some(),
            "there was no field to remove"
        );
        let old = checkpoint::pack(&[&serde_json::to_vec(&header).expect("writes"), sections[1]]);

        match t.load(&old) {
            Err(e @ RlError::ObsLayoutMismatch { want, got }) => {
                assert_eq!(want, 0, "an absent hash reads as zero");
                assert_eq!(got, hash);
                let msg = e.to_string();
                for part in [
                    "predates the observation-layout hash",
                    "four-slot contact block",
                    "retrain it",
                    &format!("{hash:#018x}"),
                ] {
                    assert!(
                        msg.contains(part),
                        "the message does not say {part:?}: {msg}"
                    );
                }
            }
            other => panic!("expected an observation-layout mismatch, got {other:?}"),
        }
    }

    /// And a checkpoint written against *some* other layout, which is the case a future
    /// change lands in: the hash is there, it disagrees, and the message names both.
    #[test]
    fn a_checkpoint_from_another_observation_layout_is_refused_naming_both_hashes() {
        let mut t = trainer(6, 16);
        t.iterate().expect("an iteration");
        let bytes = t.save().expect("saves");
        let sections = checkpoint::unpack(&bytes, 2).expect("unpacks");
        let mut header: CheckpointHeader =
            serde_json::from_slice(sections[0]).expect("a readable header");
        let mine = t.env.obs_layout().schema_hash();
        header.obs_schema ^= 0x0bad_5107;
        let theirs = header.obs_schema;
        let json = serde_json::to_vec(&header).expect("writes");
        let foreign = checkpoint::pack(&[&json, sections[1]]);

        match t.load(&foreign) {
            Err(e @ RlError::ObsLayoutMismatch { want, got }) => {
                assert_eq!((want, got), (theirs, mine));
                let msg = e.to_string();
                assert!(msg.contains(&format!("{theirs:#018x}")), "{msg}");
                assert!(msg.contains(&format!("{mine:#018x}")), "{msg}");
            }
            other => panic!("expected an observation-layout mismatch, got {other:?}"),
        }
        // The body hash is untouched, so this is the observation's own refusal and not the
        // body's wearing a different name.
        assert_eq!(header.desc_hash, t.env.backend().body().desc_hash);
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
        let clip = stand(&body, 10);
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
