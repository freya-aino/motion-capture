//! Proximal Policy Optimisation over a framework-free rollout.
//!
//! The split this module exists for: `mocap-rl` owns the environment, the sampling and the
//! advantage estimation, and hands the result over as a [`Rollout`] of flat `f32` vectors.
//! `mocap-nn` owns everything with a tensor in it. Neither side names a type from the other's
//! world, which is what keeps Burn behind this crate.
//!
//! Advantages are used as given. Whitening them is the caller's choice, because a rollout
//! whose advantages are already uniform (a shaped reward, a scripted test) has zero spread and
//! normalising it here would turn the whole update into `NaN`.

use crate::backend::{DeviceKind, train_device};
use crate::checkpoint;
use crate::error::NnError;
use crate::optim::OptimSpec;
use crate::policy::{ActorCritic, ActorCriticConfig};
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::store::ModuleRecord;
use mocap_data::rng::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Framework-free rollout: `mocap-rl` fills it, `mocap-nn` consumes it. Flat, row-major.
#[derive(Clone, Debug, Default)]
pub struct Rollout {
    /// `steps * obs_dim` observations.
    pub obs: Vec<f32>,
    /// `steps * action_dim` actions, as drawn.
    pub actions: Vec<f32>,
    /// Log density of each action under the policy that drew it.
    pub log_probs: Vec<f32>,
    /// One advantage estimate per step, used as given.
    pub advantages: Vec<f32>,
    /// One return (value target) per step.
    pub returns: Vec<f32>,
    pub obs_dim: usize,
    pub action_dim: usize,
}

impl Rollout {
    /// How many steps the observations hold. Zero for a rollout with no observation width.
    pub fn steps(&self) -> usize {
        self.obs.len().checked_div(self.obs_dim).unwrap_or(0)
    }

    /// Checks every length against the step count the observations imply.
    pub fn validate(&self) -> Result<(), NnError> {
        if self.obs_dim == 0 || self.action_dim == 0 {
            return Err(NnError::Shape(format!(
                "a rollout needs a nonzero observation and action width, got {} and {}",
                self.obs_dim, self.action_dim
            )));
        }
        if !self.obs.len().is_multiple_of(self.obs_dim) {
            return Err(NnError::Shape(format!(
                "{} observation values is not a whole number of {} wide steps",
                self.obs.len(),
                self.obs_dim
            )));
        }
        let steps = self.steps();
        if steps == 0 {
            return Err(NnError::Shape("a rollout with no steps".into()));
        }
        let check = |name: &str, len: usize, want: usize| {
            if len == want {
                Ok(())
            } else {
                Err(NnError::Shape(format!(
                    "{name} has {len} values, not the {want} that {steps} steps need"
                )))
            }
        };
        check("actions", self.actions.len(), steps * self.action_dim)?;
        check("log_probs", self.log_probs.len(), steps)?;
        check("advantages", self.advantages.len(), steps)?;
        check("returns", self.returns.len(), steps)?;
        Ok(())
    }
}

/// How one PPO update is run. The optimiser is Adam with its usual betas; `lr` and
/// `max_grad_norm` are the knobs worth turning.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PpoConfig {
    /// Half-width of the trust region on the likelihood ratio.
    pub clip: f32,
    /// Passes over the rollout.
    pub epochs: usize,
    /// Steps per gradient step; a rollout shorter than this is one minibatch.
    pub minibatch: usize,
    pub lr: f64,
    pub value_coef: f32,
    pub entropy_coef: f32,
    /// Clip every gradient tensor to this norm. `None` leaves gradients alone.
    pub max_grad_norm: Option<f32>,
    /// Seeds both the parameter initialisation and the minibatch shuffling.
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> PpoConfig {
        PpoConfig {
            clip: 0.2,
            epochs: 10,
            minibatch: 64,
            lr: 3e-4,
            value_coef: 0.5,
            entropy_coef: 0.0,
            max_grad_norm: Some(0.5),
            seed: 0,
        }
    }
}

impl PpoConfig {
    /// Rejects a configuration that cannot run an update.
    pub fn validate(&self) -> Result<(), NnError> {
        if !(self.clip > 0.0 && self.clip.is_finite()) {
            return Err(NnError::Config(format!(
                "clip must be positive and finite, got {}",
                self.clip
            )));
        }
        if self.epochs == 0 || self.minibatch == 0 {
            return Err(NnError::Config(format!(
                "epochs and minibatch must be nonzero, got {} and {}",
                self.epochs, self.minibatch
            )));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(NnError::Config(format!(
                "lr must be positive and finite, got {}",
                self.lr
            )));
        }
        Ok(())
    }
}

/// What one update did, averaged over every minibatch of every epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PpoMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    /// `mean(old log prob - new log prob)`, the cheap stand-in for the KL to the old policy.
    pub approx_kl: f32,
    /// Fraction of steps whose likelihood ratio left the trust region.
    pub clip_fraction: f32,
}

impl PpoMetrics {
    fn add(&mut self, other: &PpoMetrics) {
        self.policy_loss += other.policy_loss;
        self.value_loss += other.value_loss;
        self.entropy += other.entropy;
        self.approx_kl += other.approx_kl;
        self.clip_fraction += other.clip_fraction;
    }

    fn scale(&mut self, by: f32) {
        self.policy_loss *= by;
        self.value_loss *= by;
        self.entropy *= by;
        self.approx_kl *= by;
        self.clip_fraction *= by;
    }
}

/// A policy, its optimiser and the PPO update that joins them.
pub struct PpoLearner {
    cfg: PpoConfig,
    /// Burn's optimiser step is by-value, so the model is `take()`n around it.
    net: Option<ActorCritic>,
    optim: ModuleOptimizer,
    device: Device,
    /// Shuffles minibatches; advances across updates so epochs do not repeat an order.
    rng: Rng,
    obs_dim: usize,
    action_dim: usize,
}

impl PpoLearner {
    /// Builds the policy on a device of `kind` and seeds it from `cfg.seed`.
    pub fn new(
        cfg: PpoConfig,
        net: ActorCriticConfig,
        kind: DeviceKind,
    ) -> Result<PpoLearner, NnError> {
        cfg.validate()?;
        net.validate()?;
        let device = train_device(kind, cfg.seed);
        let optim = OptimSpec::default().init(cfg.max_grad_norm);
        Ok(PpoLearner {
            net: Some(ActorCritic::new(&net, &device)),
            optim,
            rng: Rng::from_parts(&[cfg.seed, 0x5050]),
            obs_dim: net.obs,
            action_dim: net.action,
            device,
            cfg,
        })
    }

    /// The policy being trained.
    pub fn policy(&self) -> &ActorCritic {
        self.net
            .as_ref()
            .expect("model is always present between steps")
    }

    /// The configuration in force.
    pub fn config(&self) -> &PpoConfig {
        &self.cfg
    }

    /// One PPO update: `epochs` shuffled passes over `r` in minibatches.
    pub fn update(&mut self, r: &Rollout) -> Result<PpoMetrics, NnError> {
        r.validate()?;
        if r.obs_dim != self.obs_dim || r.action_dim != self.action_dim {
            return Err(NnError::Shape(format!(
                "a {}x{} rollout in a {}x{} policy",
                r.obs_dim, r.action_dim, self.obs_dim, self.action_dim
            )));
        }
        let steps = r.steps();
        let size = self.cfg.minibatch.min(steps);
        let (clip, value_coef, entropy_coef) =
            (self.cfg.clip, self.cfg.value_coef, self.cfg.entropy_coef);
        let mut order: Vec<usize> = (0..steps).collect();
        let mut total = PpoMetrics::default();
        let mut batches = 0usize;

        for _ in 0..self.cfg.epochs {
            self.rng.shuffle(&mut order);
            for rows in order.chunks(size) {
                let obs = self.matrix(&r.obs, r.obs_dim, rows);
                let actions = self.matrix(&r.actions, r.action_dim, rows);
                let old_log_probs = self.matrix(&r.log_probs, 1, rows);
                let advantages = self.matrix(&r.advantages, 1, rows);
                let returns = self.matrix(&r.returns, 1, rows);

                let seen: RefCell<Option<PpoMetrics>> = RefCell::new(None);
                let loss = |net: &ActorCritic| {
                    let ev = net.evaluate(obs.clone(), actions.clone());
                    let ratio = (ev.log_prob.clone() - old_log_probs.clone()).exp();
                    let unclipped = ratio.clone() * advantages.clone();
                    let clipped = ratio.clone().clamp(1.0 - clip, 1.0 + clip) * advantages.clone();
                    let policy_loss = unclipped.min_pair(clipped).mean().neg();
                    let value_loss = (ev.value - returns.clone()).powi_scalar(2).mean();
                    let entropy = ev.entropy.mean();
                    if seen.borrow().is_none() {
                        *seen.borrow_mut() = Some(PpoMetrics {
                            policy_loss: policy_loss.clone().into_scalar::<f32>(),
                            value_loss: value_loss.clone().into_scalar::<f32>(),
                            entropy: entropy.clone().into_scalar::<f32>(),
                            approx_kl: (old_log_probs.clone() - ev.log_prob)
                                .mean()
                                .into_scalar::<f32>(),
                            clip_fraction: ratio
                                .sub_scalar(1.0)
                                .abs()
                                .greater_elem(clip)
                                .float()
                                .mean()
                                .into_scalar::<f32>(),
                        });
                    }
                    policy_loss + value_loss.mul_scalar(value_coef)
                        - entropy.mul_scalar(entropy_coef)
                };
                let model = self
                    .net
                    .take()
                    .expect("model is always present between steps");
                let (model, _) =
                    crate::optim::step(model, &mut self.optim, self.cfg.lr, None, loss);
                self.net = Some(model);
                total.add(&seen.borrow().expect("the loss closure ran"));
                batches += 1;
            }
        }
        if batches > 0 {
            total.scale(1.0 / batches as f32);
        }
        Ok(total)
    }

    /// `[rows.len(), dim]` of the rows `rows` of a flat `dim` wide table.
    fn matrix(&self, src: &[f32], dim: usize, rows: &[usize]) -> Tensor<2> {
        let mut data = Vec::with_capacity(rows.len() * dim);
        for row in rows {
            data.extend_from_slice(&src[row * dim..(row + 1) * dim]);
        }
        Tensor::from_data(TensorData::new(data, vec![rows.len(), dim]), &self.device)
    }

    /// The policy and the optimiser state, in that order, in one buffer.
    pub fn save(&self) -> Result<Vec<u8>, NnError> {
        let err = |e: burn::store::RecordError| NnError::Record(e.to_string());
        let model = self
            .policy()
            .clone()
            .valid()
            .into_record()
            .into_bytes()
            .map_err(err)?;
        let optim = self.optim.into_bytes().map_err(err)?;
        Ok(checkpoint::pack(&[&model, &optim]))
    }

    /// Restores what [`save`](Self::save) wrote into a learner of the same shape.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), NnError> {
        let err = |e: burn::store::RecordError| NnError::Record(e.to_string());
        let sections = checkpoint::unpack(bytes, 2)?;
        let record =
            ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(sections[0].to_vec()))
                .map_err(err)?;
        self.net = Some(
            self.net
                .take()
                .expect("model is always present between steps")
                .load_record(record)
                .train(),
        );
        let optim = std::mem::replace(
            &mut self.optim,
            OptimSpec::default().init(self.cfg.max_grad_norm),
        );
        self.optim = optim
            .from_bytes(burn::tensor::Bytes::from_bytes_vec(sections[1].to_vec()))
            .map_err(err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlp::Activation;
    use crate::policy::log_prob;
    use std::sync::Mutex;

    /// Burn's seed is per-device and global, so seeded tests must not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn rollout(steps: usize, obs_dim: usize, action_dim: usize) -> Rollout {
        Rollout {
            obs: vec![0.5; steps * obs_dim],
            actions: vec![1.0; steps * action_dim],
            log_probs: vec![-1.0; steps],
            advantages: vec![1.0; steps],
            returns: vec![0.0; steps],
            obs_dim,
            action_dim,
        }
    }

    fn net_cfg() -> ActorCriticConfig {
        ActorCriticConfig {
            obs: 1,
            action: 1,
            hidden: vec![16],
            activation: Activation::Tanh,
            shared_trunk: false,
            init_log_std: 0.0,
        }
    }

    /// No value or entropy term, so only the policy gradient can move the actor.
    fn policy_only() -> PpoConfig {
        PpoConfig {
            clip: 0.2,
            epochs: 4,
            minibatch: 8,
            lr: 0.01,
            value_coef: 0.0,
            entropy_coef: 0.0,
            max_grad_norm: None,
            seed: 1,
        }
    }

    #[test]
    fn steps_is_the_observation_count_over_the_observation_width() {
        assert_eq!(rollout(7, 3, 2).steps(), 7);
        assert_eq!(Rollout::default().steps(), 0);
    }

    #[test]
    fn validate_accepts_a_consistent_rollout() {
        rollout(5, 2, 3).validate().expect("consistent");
    }

    #[test]
    fn validate_rejects_a_zero_width() {
        let mut r = rollout(5, 2, 3);
        r.obs_dim = 0;
        assert!(r.validate().is_err());
        let mut r = rollout(5, 2, 3);
        r.action_dim = 0;
        assert!(r.validate().is_err());
    }

    #[test]
    fn validate_rejects_an_empty_rollout() {
        assert!(rollout(0, 2, 3).validate().is_err());
    }

    #[test]
    fn validate_rejects_an_obs_length_that_is_not_whole_steps() {
        let mut r = rollout(5, 2, 3);
        r.obs.push(0.0);
        assert!(r.validate().is_err());
    }

    #[test]
    fn validate_rejects_an_actions_length_mismatch() {
        let mut r = rollout(5, 2, 3);
        r.actions.push(0.0);
        assert!(r.validate().is_err());
    }

    #[test]
    fn validate_rejects_a_log_probs_length_mismatch() {
        let mut r = rollout(5, 2, 3);
        r.log_probs.push(0.0);
        assert!(r.validate().is_err());
    }

    #[test]
    fn validate_rejects_an_advantages_length_mismatch() {
        let mut r = rollout(5, 2, 3);
        r.advantages.push(0.0);
        assert!(r.validate().is_err());
    }

    #[test]
    fn validate_rejects_a_returns_length_mismatch() {
        let mut r = rollout(5, 2, 3);
        r.returns.push(0.0);
        assert!(r.validate().is_err());
    }

    #[test]
    fn update_rejects_a_rollout_of_the_wrong_width() {
        let _guard = SERIAL.lock().unwrap();
        let mut learner = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        assert!(learner.update(&rollout(4, 2, 1)).is_err());
        assert!(learner.update(&rollout(4, 1, 2)).is_err());
    }

    #[test]
    fn a_bad_configuration_is_rejected_before_anything_is_built() {
        let _guard = SERIAL.lock().unwrap();
        let mut cfg = policy_only();
        cfg.epochs = 0;
        assert!(PpoLearner::new(cfg, net_cfg(), DeviceKind::Cpu).is_err());
        let mut cfg = policy_only();
        cfg.clip = 0.0;
        assert!(PpoLearner::new(cfg, net_cfg(), DeviceKind::Cpu).is_err());
        let mut net = net_cfg();
        net.action = 0;
        assert!(PpoLearner::new(policy_only(), net, DeviceKind::Cpu).is_err());
    }

    /// A rollout whose every advantage favours the action `+1`, with the old log probabilities
    /// the current policy actually assigns, so every ratio starts inside the trust region.
    fn favouring_plus_one(learner: &PpoLearner, steps: usize) -> Rollout {
        let mut r = rollout(steps, 1, 1);
        let mean = learner.policy().act_mean(&[0.5]);
        let log_std = learner.policy().log_std();
        r.log_probs = vec![log_prob(&[1.0], &mean, &log_std); steps];
        r
    }

    #[test]
    fn an_update_on_advantages_favouring_plus_one_moves_the_mean_towards_plus_one() {
        let _guard = SERIAL.lock().unwrap();
        let mut learner = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let r = favouring_plus_one(&learner, 32);
        let before = learner.policy().act_mean(&[0.5])[0];
        let metrics = learner.update(&r).expect("an update");
        let after = learner.policy().act_mean(&[0.5])[0];
        assert!(after > before, "{before} -> {after}");
        assert!(metrics.clip_fraction < 1.0, "{metrics:?}");
        assert!(metrics.policy_loss.is_finite(), "{metrics:?}");
    }

    #[test]
    fn ratios_pinned_outside_the_clip_band_give_a_clip_fraction_of_one_and_no_movement() {
        let _guard = SERIAL.lock().unwrap();
        let mut learner = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        // Old log probabilities far below the current ones, so every ratio is enormous. With
        // positive advantages the clipped branch wins, and it is constant in the parameters.
        let mut r = rollout(16, 1, 1);
        r.log_probs = vec![-30.0; 16];
        let before = learner.policy().act_mean(&[0.5])[0];
        let metrics = learner.update(&r).expect("an update");
        let after = learner.policy().act_mean(&[0.5])[0];
        assert_eq!(metrics.clip_fraction, 1.0, "{metrics:?}");
        assert!((after - before).abs() < 1e-6, "{before} -> {after}");
    }

    #[test]
    fn save_and_load_round_trip_to_an_identical_mean() {
        let _guard = SERIAL.lock().unwrap();
        let mut trained = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let r = favouring_plus_one(&trained, 32);
        trained.update(&r).expect("an update");
        let bytes = trained.save().expect("a checkpoint");

        let mut restored = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        restored.load(&bytes).expect("the checkpoint loads");
        let (a, b) = (
            trained.policy().act_mean(&[0.5]),
            restored.policy().act_mean(&[0.5]),
        );
        assert_eq!(a, b);
        assert_eq!(
            trained.policy().log_std(),
            restored.policy().log_std(),
            "the log standard deviation travels too"
        );
    }

    #[test]
    fn a_truncated_checkpoint_is_an_error_not_a_panic() {
        let _guard = SERIAL.lock().unwrap();
        let mut learner = PpoLearner::new(policy_only(), net_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        assert!(learner.load(&[]).is_err());
        assert!(learner.load(&[0u8; 4]).is_err());
    }
}
