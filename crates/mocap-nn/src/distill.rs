//! Supervised regression of an [`ActorCritic`] onto a teacher's actions: the step a
//! distillation needs and PPO cannot provide.
//!
//! [`crate::ppo`] improves a policy against an advantage. A *student* policy is not improved
//! against anything — it is fitted to a target another network already produces, which is a
//! plain regression and needs a loss that takes that target. This module is that step and
//! nothing more: one optimiser step per call on a batch of observations and target actions,
//! with the same framework-free seam as the rest of the RL-facing API. The caller owns the
//! loop, the teacher and the observations; `mocap-rl` is the caller, and
//! `mocap_rl::modes::project_obs` is what lets it feed a Transfer observation to a Live
//! student.
//!
//! **What the target is.** The teacher's *deterministic action* — its Gaussian mean, i.e.
//! [`ActorCritic::act_mean`]. An `ActorCritic` is a diagonal-Gaussian actor with a
//! state-independent log standard deviation and a value critic, so "match the teacher" has
//! three readings and they are deliberately not treated alike:
//!
//! - **The mean action is the target, always.** It is the only part of a teacher that is a
//!   function of the observation, so it is the only part a student can be *fitted* to. It is
//!   also the thing the deployed policy emits: a Live controller runs deterministically.
//! - **The value head is an optional second target** ([`DistillConfig::value_coef`], `0.0` by
//!   default, which trains the actor alone). A critic is only useful to a student that will be
//!   fine-tuned with PPO afterwards; a student that only acts never calls it, and training it
//!   spends gradient — through a shared trunk, gradient that competes with the actions. So the
//!   caller says whether it wants one, and a student distilled at the default does **not**
//!   inherit a usable critic.
//! - **The log standard deviation is never a target.** It is a parameter, not a function of the
//!   observation, so regressing it would be copying one vector; and what it means is the
//!   *exploration* scale of the run that produced the teacher, which a student starting its own
//!   fine-tuning has no reason to adopt. A student keeps the
//!   [`crate::policy::ActorCriticConfig::init_log_std`] it was built with, and a caller that
//!   does want the teacher's spread sets that field to it, which is a configuration decision
//!   rather than a silent inheritance.
//!
//! **The loss** is mean squared error on the action, averaged over every component of every
//! row, plus `value_coef` times the same on the value. MSE is the right baseline here because
//! an action is now a meaningful target: the box is ±1 and `mocap-rl`'s action parameterisation
//! is injective over it (`PHY-8`), so two actions that differ are two different targets and the
//! squared distance between them is a distance between behaviours rather than between
//! coordinates of a many-to-one map. [`DistillMetrics::max_abs`] reports the worst single
//! component alongside the mean, which is the same pair of statistics `mocap-rl` measures its
//! Live gap with.

use crate::backend::{DeviceKind, train_device};
use crate::checkpoint;
use crate::error::NnError;
use crate::optim::OptimSpec;
use crate::policy::{ActorCritic, ActorCriticConfig};
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::store::ModuleRecord;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Framework-free supervision: the caller fills it, [`DistillLearner`] consumes it. Flat,
/// row-major, like [`crate::ppo::Rollout`].
#[derive(Clone, Debug, Default)]
pub struct DistillBatch {
    /// `rows * obs_dim` observations, as the *student* reads them.
    pub obs: Vec<f32>,
    /// `rows * action_dim` target actions — the teacher's deterministic action at each row.
    pub actions: Vec<f32>,
    /// One target value per row, or empty for no value target. Ignored when
    /// [`DistillConfig::value_coef`] is zero.
    pub values: Vec<f32>,
    pub obs_dim: usize,
    pub action_dim: usize,
}

impl DistillBatch {
    /// How many rows the observations hold. Zero for a batch with no observation width.
    pub fn rows(&self) -> usize {
        self.obs.len().checked_div(self.obs_dim).unwrap_or(0)
    }

    /// Whether a value target was supplied at all.
    pub fn has_values(&self) -> bool {
        !self.values.is_empty()
    }

    /// Checks every length against the row count the observations imply.
    pub fn validate(&self) -> Result<(), NnError> {
        if self.obs_dim == 0 || self.action_dim == 0 {
            return Err(NnError::Shape(format!(
                "a distillation batch needs a nonzero observation and action width, got {} and {}",
                self.obs_dim, self.action_dim
            )));
        }
        if !self.obs.len().is_multiple_of(self.obs_dim) {
            return Err(NnError::Shape(format!(
                "{} observation values is not a whole number of {} wide rows",
                self.obs.len(),
                self.obs_dim
            )));
        }
        let rows = self.rows();
        if rows == 0 {
            return Err(NnError::Shape("a distillation batch with no rows".into()));
        }
        if self.actions.len() != rows * self.action_dim {
            return Err(NnError::Shape(format!(
                "actions has {} values, not the {} that {rows} rows need",
                self.actions.len(),
                rows * self.action_dim
            )));
        }
        if self.has_values() && self.values.len() != rows {
            return Err(NnError::Shape(format!(
                "values has {} values, not the {rows} that {rows} rows need",
                self.values.len()
            )));
        }
        Ok(())
    }
}

/// How one regression step is run.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DistillConfig {
    pub lr: f64,
    pub optim: OptimSpec,
    /// Clip every gradient tensor to this norm. `None` leaves gradients alone.
    pub max_grad_norm: Option<f32>,
    /// Weight on the value target. `0.0` — the default — trains the actor alone and leaves the
    /// critic wherever initialisation put it.
    pub value_coef: f32,
    /// Seeds the student's parameters.
    pub seed: u64,
}

impl Default for DistillConfig {
    fn default() -> DistillConfig {
        DistillConfig {
            lr: 1e-3,
            optim: OptimSpec::default(),
            max_grad_norm: Some(1.0),
            value_coef: 0.0,
            seed: 0,
        }
    }
}

impl DistillConfig {
    /// Rejects a configuration that cannot run a step.
    pub fn validate(&self) -> Result<(), NnError> {
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(NnError::Config(format!(
                "lr must be finite and positive, got {}",
                self.lr
            )));
        }
        if !self.value_coef.is_finite() || self.value_coef < 0.0 {
            return Err(NnError::Config(format!(
                "value_coef must be finite and non-negative, got {}",
                self.value_coef
            )));
        }
        Ok(())
    }
}

/// What one regression step cost, measured **before** the step, like [`crate::optim::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DistillMetrics {
    /// Mean squared error on the action, over every component of every row.
    pub action_loss: f32,
    /// The same on the value, or `0.0` with no value target.
    pub value_loss: f32,
    /// `action_loss + value_coef * value_loss`, the quantity the step descends.
    pub total: f32,
    /// Worst single action component of any row, in absolute value: the statistic a tolerance
    /// on "the student matches the teacher" is actually about.
    pub max_abs: f32,
}

/// A student policy, its optimiser, and the regression step that fits it to a teacher.
pub struct DistillLearner {
    cfg: DistillConfig,
    /// Burn's optimiser step is by-value, so the model is `take()`n around it.
    net: Option<ActorCritic>,
    optim: ModuleOptimizer,
    device: Device,
    obs_dim: usize,
    action_dim: usize,
}

impl DistillLearner {
    /// Builds the student on a device of `kind` and seeds it from `cfg.seed`.
    pub fn new(
        cfg: DistillConfig,
        net: ActorCriticConfig,
        kind: DeviceKind,
    ) -> Result<DistillLearner, NnError> {
        cfg.validate()?;
        net.validate()?;
        let device = train_device(kind, cfg.seed);
        Ok(DistillLearner {
            net: Some(ActorCritic::new(&net, &device)),
            optim: cfg.optim.init(cfg.max_grad_norm),
            obs_dim: net.obs,
            action_dim: net.action,
            device,
            cfg,
        })
    }

    /// The student being fitted.
    pub fn student(&self) -> &ActorCritic {
        self.net
            .as_ref()
            .expect("model is always present between steps")
    }

    /// The configuration in force.
    pub fn config(&self) -> &DistillConfig {
        &self.cfg
    }

    /// One optimiser step minimising the regression loss on `batch`.
    pub fn step(&mut self, batch: &DistillBatch) -> Result<DistillMetrics, NnError> {
        batch.validate()?;
        if batch.obs_dim != self.obs_dim || batch.action_dim != self.action_dim {
            return Err(NnError::Shape(format!(
                "a {}x{} batch in a {}x{} student",
                batch.obs_dim, batch.action_dim, self.obs_dim, self.action_dim
            )));
        }
        let rows = batch.rows();
        let obs = self.matrix(&batch.obs, rows, batch.obs_dim);
        let targets = self.matrix(&batch.actions, rows, batch.action_dim);
        let value_coef = self.cfg.value_coef;
        let values =
            (value_coef != 0.0 && batch.has_values()).then(|| self.matrix(&batch.values, rows, 1));

        let seen: RefCell<Option<DistillMetrics>> = RefCell::new(None);
        let loss = |net: &ActorCritic| {
            let (mean, value) = net.forward(obs.clone());
            let residual = mean - targets.clone();
            let action_loss = residual.clone().powi_scalar(2).mean();
            let max_abs = residual.abs().max();
            let value_loss = match &values {
                Some(v) => (value - v.clone()).powi_scalar(2).mean(),
                None => action_loss.clone().mul_scalar(0.0),
            };
            let total = action_loss.clone() + value_loss.clone().mul_scalar(value_coef);
            if seen.borrow().is_none() {
                *seen.borrow_mut() = Some(DistillMetrics {
                    action_loss: action_loss.into_scalar::<f32>(),
                    value_loss: value_loss.into_scalar::<f32>(),
                    total: total.clone().into_scalar::<f32>(),
                    max_abs: max_abs.into_scalar::<f32>(),
                });
            }
            total
        };
        let model = self
            .net
            .take()
            .expect("model is always present between steps");
        let (model, _) = crate::optim::step(model, &mut self.optim, self.cfg.lr, None, loss);
        self.net = Some(model);
        Ok(seen.into_inner().expect("the loss closure ran"))
    }

    /// `[rows, dim]` from a flat, row-major table.
    fn matrix(&self, src: &[f32], rows: usize, dim: usize) -> Tensor<2> {
        Tensor::from_data(
            TensorData::new(src[..rows * dim].to_vec(), vec![rows, dim]),
            &self.device,
        )
    }

    /// The student and the optimiser state, in that order, in one buffer — the same
    /// [`checkpoint`] framing [`crate::ppo::PpoLearner`] and `mocap-burn`'s trainer write.
    pub fn save(&self) -> Result<Vec<u8>, NnError> {
        let err = |e: burn::store::RecordError| NnError::Record(e.to_string());
        let model = self
            .student()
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
        let optim = std::mem::replace(&mut self.optim, self.cfg.optim.init(self.cfg.max_grad_norm));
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
    use mocap_data::rng::Rng;

    const OBS: usize = 6;
    const ACTION: usize = 3;

    fn teacher_cfg() -> ActorCriticConfig {
        ActorCriticConfig {
            obs: OBS,
            action: ACTION,
            hidden: vec![16, 16],
            activation: Activation::Tanh,
            shared_trunk: false,
            init_log_std: -0.5,
        }
    }

    fn student_cfg() -> ActorCriticConfig {
        ActorCriticConfig {
            init_log_std: 0.25,
            ..teacher_cfg()
        }
    }

    fn train_cfg() -> DistillConfig {
        DistillConfig {
            lr: 3e-3,
            seed: 11,
            ..DistillConfig::default()
        }
    }

    /// `rows` observations from a fixed seed, uniform on the same range the policy tests use.
    fn observations(rows: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..rows * OBS).map(|_| rng.range_f32(-1.0, 1.0)).collect()
    }

    /// A target action per row that no network produced: three bounded functions of the
    /// observation, inside the ±1 action box.
    fn synthetic_targets(obs: &[f32]) -> Vec<f32> {
        obs.chunks(OBS)
            .flat_map(|row| {
                [
                    (row[0] + row[1]).tanh(),
                    (2.0 * row[2]).sin() * 0.5,
                    (row[3] * row[4] - row[5]).clamp(-1.0, 1.0),
                ]
            })
            .collect()
    }

    /// A batch whose targets are `teacher`'s deterministic action at each row — the real
    /// distillation target.
    fn teacher_batch(teacher: &ActorCritic, obs: &[f32], values: bool) -> DistillBatch {
        let mut actions = Vec::new();
        let mut vs = Vec::new();
        for row in obs.chunks(OBS) {
            actions.extend(teacher.act_mean(row));
            if values {
                vs.push(teacher.value(row));
            }
        }
        DistillBatch {
            obs: obs.to_vec(),
            actions,
            values: vs,
            obs_dim: OBS,
            action_dim: ACTION,
        }
    }

    #[test]
    fn rows_is_the_observation_count_over_the_observation_width() {
        let obs = observations(7, 1);
        let batch = DistillBatch {
            actions: synthetic_targets(&obs),
            obs,
            values: Vec::new(),
            obs_dim: OBS,
            action_dim: ACTION,
        };
        assert_eq!(batch.rows(), 7);
        assert!(!batch.has_values());
        batch.validate().expect("consistent");
        assert_eq!(DistillBatch::default().rows(), 0);
    }

    #[test]
    fn validate_rejects_every_inconsistent_batch() {
        let obs = observations(4, 2);
        let good = DistillBatch {
            actions: synthetic_targets(&obs),
            obs,
            values: vec![0.0; 4],
            obs_dim: OBS,
            action_dim: ACTION,
        };
        good.validate().expect("consistent");

        let mut b = good.clone();
        b.obs_dim = 0;
        assert!(b.validate().is_err());
        let mut b = good.clone();
        b.action_dim = 0;
        assert!(b.validate().is_err());
        let mut b = good.clone();
        b.obs.push(0.0);
        assert!(b.validate().is_err());
        let mut b = good.clone();
        b.obs.clear();
        assert!(b.validate().is_err());
        let mut b = good.clone();
        b.actions.push(0.0);
        assert!(b.validate().is_err());
        let mut b = good.clone();
        b.values.push(0.0);
        assert!(b.validate().is_err());
    }

    #[test]
    fn a_bad_configuration_is_rejected_before_anything_is_built() {
        let mut cfg = train_cfg();
        cfg.lr = 0.0;
        assert!(DistillLearner::new(cfg, student_cfg(), DeviceKind::Cpu).is_err());
        let mut cfg = train_cfg();
        cfg.value_coef = -1.0;
        assert!(DistillLearner::new(cfg, student_cfg(), DeviceKind::Cpu).is_err());
        let mut net = student_cfg();
        net.action = 0;
        assert!(DistillLearner::new(train_cfg(), net, DeviceKind::Cpu).is_err());
    }

    #[test]
    fn a_step_on_a_batch_of_the_wrong_width_is_an_error_not_a_panic() {
        let _guard = crate::seed_guard();
        let mut learner = DistillLearner::new(train_cfg(), student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let obs = observations(4, 3);
        let mut batch = DistillBatch {
            actions: synthetic_targets(&obs),
            obs,
            values: Vec::new(),
            obs_dim: OBS,
            action_dim: ACTION,
        };
        batch.action_dim = ACTION + 1;
        assert!(learner.step(&batch).is_err());
    }

    /// 400 steps of Adam (lr 3e-3) on 64 synthetic targets: the action loss goes 0.2888 ->
    /// 0.0022 and the worst single component 1.0031 -> 0.1884 on 2026-12-07. The assertion is
    /// the decrease, never an absolute bar.
    #[test]
    fn a_short_run_decreases_the_regression_loss_on_synthetic_targets() {
        let _guard = crate::seed_guard();
        let mut learner = DistillLearner::new(train_cfg(), student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let obs = observations(64, 5);
        let batch = DistillBatch {
            actions: synthetic_targets(&obs),
            obs,
            values: Vec::new(),
            obs_dim: OBS,
            action_dim: ACTION,
        };
        let mut first = None;
        let mut last = DistillMetrics::default();
        for _ in 0..400 {
            last = learner.step(&batch).expect("a step");
            first = first.or(Some(last));
        }
        let first = first.expect("four hundred steps");
        println!(
            "synthetic targets: action loss {} -> {}, worst component {} -> {}",
            first.action_loss, last.action_loss, first.max_abs, last.max_abs
        );
        assert!(
            last.action_loss < first.action_loss,
            "{} -> {}",
            first.action_loss,
            last.action_loss
        );
        assert!(last.max_abs < first.max_abs, "{first:?} -> {last:?}");
        assert_eq!(last.value_loss, 0.0, "no value target was given");
        assert_eq!(last.total, last.action_loss, "value_coef is zero");
    }

    /// A teacher with something to teach: a policy of [`teacher_cfg`]'s shape fitted to the
    /// synthetic targets, so its actions are spread over the action box rather than sitting at
    /// the near-zero output a freshly initialised actor head emits. An untrained student is
    /// then genuinely far from it, which is what makes the fit below a measurement.
    fn fitted_teacher() -> ActorCritic {
        let cfg = DistillConfig {
            lr: 3e-3,
            seed: 101,
            ..DistillConfig::default()
        };
        let mut learner =
            DistillLearner::new(cfg, teacher_cfg(), DeviceKind::Cpu).expect("a valid config");
        let obs = observations(64, 5);
        let batch = DistillBatch {
            actions: synthetic_targets(&obs),
            obs,
            values: Vec::new(),
            obs_dim: OBS,
            action_dim: ACTION,
        };
        for _ in 0..250 {
            learner.step(&batch).expect("a step");
        }
        learner.student().clone()
    }

    /// The analogue of `BURN-2`'s zero-self-gap for the detector: a student of the *same
    /// architecture* as a frozen teacher has the teacher's own function in its hypothesis
    /// class, so the regression loss has an exact zero and fitting must approach it. The
    /// assertions are the decrease and that the fitted student is far closer to the teacher
    /// than the untrained one; the figures measured on 2026-12-07 are printed and recorded in
    /// `README.md`.
    #[test]
    fn a_student_of_the_same_architecture_converges_on_a_frozen_teacher() {
        let _guard = crate::seed_guard();
        let teacher = fitted_teacher();
        let mut learner = DistillLearner::new(train_cfg(), student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let obs = observations(64, 7);
        let batch = teacher_batch(&teacher, &obs, false);

        let gap = |student: &ActorCritic| {
            let mut mean = 0.0f32;
            let mut worst = 0.0f32;
            let mut n = 0usize;
            for row in obs.chunks(OBS) {
                for (s, want) in student.act_mean(row).iter().zip(teacher.act_mean(row)) {
                    let d = (s - want).abs();
                    mean += d;
                    worst = worst.max(d);
                    n += 1;
                }
            }
            (mean / n as f32, worst)
        };

        let untrained = gap(learner.student());
        let mut first = None;
        let mut last = DistillMetrics::default();
        for _ in 0..600 {
            last = learner.step(&batch).expect("a step");
            first = first.or(Some(last));
        }
        let first = first.expect("six hundred steps");
        let fitted = gap(learner.student());
        println!(
            "frozen teacher: loss {} -> {}, worst component {} -> {}; action gap {} -> {} mean, \
             {} -> {} worst",
            first.action_loss,
            last.action_loss,
            first.max_abs,
            last.max_abs,
            untrained.0,
            fitted.0,
            untrained.1,
            fitted.1
        );
        assert!(
            last.action_loss < first.action_loss,
            "{} -> {}",
            first.action_loss,
            last.action_loss
        );
        assert!(fitted.0 < untrained.0, "{untrained:?} -> {fitted:?}");
        assert!(fitted.1 < untrained.1, "{untrained:?} -> {fitted:?}");
        // The teacher's own function is reachable, so what is left is a fitting residual
        // rather than a capacity one: it must be a small fraction of the gap it started from.
        assert!(
            fitted.1 < 0.1 * untrained.1,
            "the worst component did not close: {untrained:?} -> {fitted:?}"
        );
    }

    #[test]
    fn distillation_leaves_the_log_standard_deviation_exactly_where_it_was() {
        let _guard = crate::seed_guard();
        let teacher = fitted_teacher();
        let mut learner = DistillLearner::new(train_cfg(), student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let obs = observations(32, 9);
        let batch = teacher_batch(&teacher, &obs, false);
        let before = learner.student().log_std();
        for _ in 0..50 {
            learner.step(&batch).expect("a step");
        }
        assert_eq!(
            before,
            vec![0.25; ACTION],
            "the student's own configuration"
        );
        assert_eq!(
            learner.student().log_std(),
            before,
            "the exploration scale is not a regression target"
        );
        assert_ne!(
            teacher.log_std(),
            before,
            "the teacher's spread is a different number, and it does not travel"
        );
    }

    #[test]
    fn the_value_head_is_fitted_only_when_a_value_target_is_asked_for() {
        let _guard = crate::seed_guard();
        let teacher = fitted_teacher();
        let obs = observations(32, 13);
        let probe = &obs[..OBS];
        let want = teacher.value(probe);

        for value_coef in [0.0f32, 1.0] {
            let cfg = DistillConfig {
                value_coef,
                ..train_cfg()
            };
            let mut learner =
                DistillLearner::new(cfg, student_cfg(), DeviceKind::Cpu).expect("a valid config");
            let batch = teacher_batch(&teacher, &obs, true);
            let before = (learner.student().value(probe) - want).abs();
            let mut last = DistillMetrics::default();
            for _ in 0..200 {
                last = learner.step(&batch).expect("a step");
            }
            let after = (learner.student().value(probe) - want).abs();
            println!("value_coef {value_coef}: critic gap {before} -> {after} ({last:?})");
            if value_coef == 0.0 {
                assert_eq!(last.value_loss, 0.0, "the value term is switched off");
                assert_eq!(
                    after, before,
                    "with no value term the critic must not move at all"
                );
            } else {
                assert!(last.value_loss > 0.0, "a value loss was measured");
                assert!(after < before, "critic gap {before} -> {after}");
            }
        }
    }

    #[test]
    fn a_checkpoint_round_trips_bitwise() {
        let _guard = crate::seed_guard();
        let teacher = fitted_teacher();
        let obs = observations(32, 17);
        let batch = teacher_batch(&teacher, &obs, true);
        let cfg = DistillConfig {
            value_coef: 0.5,
            ..train_cfg()
        };
        let mut fitted = DistillLearner::new(cfg, student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        for _ in 0..40 {
            fitted.step(&batch).expect("a step");
        }
        let bytes = fitted.save().expect("a checkpoint");

        // A learner built on a different seed, so a restored equality is the checkpoint's
        // doing rather than two identical initialisations.
        let other = DistillConfig { seed: 404, ..cfg };
        let mut restored = DistillLearner::new(other, student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        let probe = &obs[..OBS];
        assert_ne!(
            fitted.student().act_mean(probe),
            restored.student().act_mean(probe),
            "the untrained student disagrees before loading"
        );
        restored.load(&bytes).expect("the checkpoint loads");
        assert_eq!(
            fitted.student().act_mean(probe),
            restored.student().act_mean(probe)
        );
        assert_eq!(
            fitted.student().value(probe),
            restored.student().value(probe)
        );
        assert_eq!(fitted.student().log_std(), restored.student().log_std());
        // And it keeps training identically from there, which is what the optimiser section is
        // in the buffer for.
        let a = fitted.step(&batch).expect("a step");
        let b = restored.step(&batch).expect("a step");
        assert_eq!(a, b);
        assert_eq!(
            fitted.student().act_mean(probe),
            restored.student().act_mean(probe)
        );
    }

    #[test]
    fn a_truncated_checkpoint_is_an_error_not_a_panic() {
        let _guard = crate::seed_guard();
        let mut learner = DistillLearner::new(train_cfg(), student_cfg(), DeviceKind::Cpu)
            .expect("a valid configuration");
        assert!(learner.load(&[]).is_err());
        assert!(learner.load(&[0u8; 4]).is_err());
    }
}
