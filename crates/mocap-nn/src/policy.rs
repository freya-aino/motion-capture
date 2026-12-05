//! Gaussian actor-critic networks: the policy shape the mapper's reinforcement learning uses.
//!
//! The actor produces the mean of a diagonal Gaussian over actions; its log standard deviation
//! is a state-independent parameter, as in the usual continuous-control PPO recipe. The critic
//! produces one value. With a shared trunk, both heads read the same hidden features, which
//! halves the forward cost per control step at the price of coupling their gradients.
//!
//! [`ActorCritic::act`], [`ActorCritic::act_mean`] and [`ActorCritic::value`] take and return
//! plain slices and draw from [`mocap_data::rng::Rng`], so a rollout is reproducible from a
//! seed and the mapper side never names a tensor type. The batched [`ActorCritic::evaluate`]
//! is the differentiable counterpart [`crate::ppo`] trains through.

use crate::error::NnError;
use crate::mlp::{Activation, Mlp, MlpConfig, to_vec};
use burn::module::Param;
use burn::prelude::*;
use mocap_data::rng::Rng;
use serde::{Deserialize, Serialize};

/// `ln(2 * pi)`, the constant in a Gaussian log density.
const LN_2PI: f32 = 1.837_877_1;

/// A policy head starts small so that an untrained actor sits near the centre of its action
/// space instead of saturated against an actuator limit.
const ACTOR_GAIN: f32 = 0.01;

/// The shape of an [`ActorCritic`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActorCriticConfig {
    pub obs: usize,
    pub action: usize,
    /// Hidden widths shared by both heads (or by the trunk, with `shared_trunk`).
    pub hidden: Vec<usize>,
    pub activation: Activation,
    /// Read both heads off one trunk. Ignored when `hidden` is empty, as there would be
    /// nothing to share.
    pub shared_trunk: bool,
    /// Initial log standard deviation of every action dimension.
    pub init_log_std: f32,
}

impl ActorCriticConfig {
    /// Two hidden layers of `width`, separate heads, a unit standard deviation.
    pub fn new(obs: usize, action: usize, width: usize) -> ActorCriticConfig {
        ActorCriticConfig {
            obs,
            action,
            hidden: vec![width, width],
            activation: Activation::Tanh,
            shared_trunk: false,
            init_log_std: 0.0,
        }
    }

    /// Rejects a shape that cannot be built.
    pub fn validate(&self) -> Result<(), NnError> {
        if self.obs == 0 || self.action == 0 {
            return Err(NnError::Config(format!(
                "a policy needs a nonzero observation and action width, got {} and {}",
                self.obs, self.action
            )));
        }
        if self.hidden.contains(&0) {
            return Err(NnError::Config(format!(
                "hidden widths must be nonzero, got {:?}",
                self.hidden
            )));
        }
        if !self.init_log_std.is_finite() {
            return Err(NnError::Config(format!(
                "init_log_std must be finite, got {}",
                self.init_log_std
            )));
        }
        Ok(())
    }

    /// Whether this shape actually gets a trunk.
    fn trunked(&self) -> bool {
        self.shared_trunk && !self.hidden.is_empty()
    }
}

/// Everything one action costs to produce: what the environment is given, and what a PPO
/// update later needs about the step.
#[derive(Clone, Debug, PartialEq)]
pub struct Act {
    /// The Gaussian mean, i.e. the deterministic action.
    pub mean: Vec<f32>,
    /// The drawn action.
    pub sample: Vec<f32>,
    /// Log density of `sample` under the policy that drew it.
    pub log_prob: f32,
    /// The critic's estimate for this observation.
    pub value: f32,
}

/// The batched, differentiable view of a policy at an observation/action pair. Every tensor is
/// `[batch, 1]` except `mean`, which is `[batch, action]`.
#[derive(Clone, Debug)]
pub struct Evaluated {
    pub mean: Tensor<2>,
    pub log_prob: Tensor<2>,
    pub entropy: Tensor<2>,
    pub value: Tensor<2>,
}

/// A Gaussian actor and a value critic, optionally over one shared trunk.
#[derive(Module, Debug)]
pub struct ActorCritic {
    /// Shared hidden layers, when configured. Its output is activated before the heads.
    trunk: Option<Mlp>,
    actor: Mlp,
    critic: Mlp,
    log_std: Param<Tensor<1>>,
    #[module(skip)]
    activation: Activation,
    #[module(skip)]
    obs: usize,
    #[module(skip)]
    action: usize,
}

impl ActorCritic {
    /// Builds the network.
    ///
    /// # Panics
    /// If `cfg` does not [`validate`](ActorCriticConfig::validate).
    pub fn new(cfg: &ActorCriticConfig, device: &Device) -> ActorCritic {
        cfg.validate().expect("a valid policy shape");
        let head = |input: usize, output: usize, gain: f32| MlpConfig {
            input,
            hidden: Vec::new(),
            output,
            activation: cfg.activation,
            layer_norm: false,
            output_gain: gain,
        };
        let body = |output: usize, gain: f32| MlpConfig {
            input: cfg.obs,
            hidden: cfg.hidden.clone(),
            output,
            activation: cfg.activation,
            layer_norm: false,
            output_gain: gain,
        };
        let (trunk, actor, critic) = if cfg.trunked() {
            let last = *cfg.hidden.last().expect("a nonempty hidden stack");
            let mut trunk = body(last, 1.0);
            trunk.hidden.pop();
            (
                Some(Mlp::new(&trunk, device)),
                Mlp::new(&head(last, cfg.action, ACTOR_GAIN), device),
                Mlp::new(&head(last, 1, 1.0), device),
            )
        } else {
            (
                None,
                Mlp::new(&body(cfg.action, ACTOR_GAIN), device),
                Mlp::new(&body(1, 1.0), device),
            )
        };
        ActorCritic {
            trunk,
            actor,
            critic,
            log_std: Param::from_tensor(Tensor::<1>::full([cfg.action], cfg.init_log_std, device)),
            activation: cfg.activation,
            obs: cfg.obs,
            action: cfg.action,
        }
    }

    /// Width of the expected observation vector.
    pub fn obs_dim(&self) -> usize {
        self.obs
    }

    /// Width of the produced action vector.
    pub fn action_dim(&self) -> usize {
        self.action
    }

    /// The log standard deviation of every action dimension.
    pub fn log_std(&self) -> Vec<f32> {
        to_vec(self.log_std.val())
    }

    /// The device the parameters live on, without its autodiff association.
    pub fn device(&self) -> Device {
        self.log_std.val().device().inner()
    }

    /// Hidden features for both heads: the trunk's activated output, or the observation itself.
    fn features(&self, obs: Tensor<2>) -> Tensor<2> {
        match &self.trunk {
            Some(trunk) => self.activation.apply(trunk.forward(obs)),
            None => obs,
        }
    }

    /// `[batch, obs]` to the action mean `[batch, action]` and the value `[batch, 1]`.
    pub fn forward(&self, obs: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let features = self.features(obs);
        (
            self.actor.forward(features.clone()),
            self.critic.forward(features),
        )
    }

    /// The differentiable view PPO trains through: the log density of `actions` under this
    /// policy, its entropy, and the critic's values.
    pub fn evaluate(&self, obs: Tensor<2>, actions: Tensor<2>) -> Evaluated {
        let batch = obs.dims()[0];
        let (mean, value) = self.forward(obs);
        let log_std = self
            .log_std
            .val()
            .unsqueeze_dim::<2>(0)
            .expand([batch, self.action]);
        let z = (actions - mean.clone()) / log_std.clone().exp();
        let log_prob = (z.powi_scalar(2).mul_scalar(-0.5) - log_std.clone())
            .sub_scalar(0.5 * LN_2PI)
            .sum_dim(1);
        let entropy = log_std.add_scalar(0.5 * (1.0 + LN_2PI)).sum_dim(1);
        Evaluated {
            mean,
            log_prob,
            entropy,
            value,
        }
    }

    /// The deterministic action: the Gaussian's mean.
    ///
    /// # Panics
    /// If `obs` is not [`obs_dim`](Self::obs_dim) long.
    pub fn act_mean(&self, obs: &[f32]) -> Vec<f32> {
        self.assert_obs(obs);
        let device = self.device();
        let x = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), vec![1, self.obs]), &device);
        let net = self.valid();
        to_vec(net.actor.forward(net.features(x)))
    }

    /// The critic's estimate for one observation.
    ///
    /// # Panics
    /// If `obs` is not [`obs_dim`](Self::obs_dim) long.
    pub fn value(&self, obs: &[f32]) -> f32 {
        self.assert_obs(obs);
        let device = self.device();
        let x = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), vec![1, self.obs]), &device);
        let net = self.valid();
        to_vec(net.critic.forward(net.features(x)))[0]
    }

    /// Draws one action, with everything a PPO rollout records about the step.
    ///
    /// # Panics
    /// If `obs` is not [`obs_dim`](Self::obs_dim) long.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Act {
        self.assert_obs(obs);
        let device = self.device();
        let x = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), vec![1, self.obs]), &device);
        let net = self.valid();
        let features = net.features(x);
        let mean = to_vec(net.actor.forward(features.clone()));
        let value = to_vec(net.critic.forward(features))[0];
        let log_std = net.log_std();
        let sample: Vec<f32> = mean
            .iter()
            .zip(&log_std)
            .map(|(m, ls)| m + ls.exp() * standard_normal(rng))
            .collect();
        Act {
            log_prob: log_prob(&sample, &mean, &log_std),
            mean,
            sample,
            value,
        }
    }

    fn assert_obs(&self, obs: &[f32]) {
        assert_eq!(
            obs.len(),
            self.obs,
            "a {} wide observation in a {} wide policy",
            obs.len(),
            self.obs
        );
    }
}

/// Log density of `x` under the diagonal Gaussian `(mean, exp(log_std))`.
pub fn log_prob(x: &[f32], mean: &[f32], log_std: &[f32]) -> f32 {
    x.iter()
        .zip(mean)
        .zip(log_std)
        .map(|((x, m), ls)| {
            let z = (x - m) / ls.exp();
            -0.5 * z * z - ls - 0.5 * LN_2PI
        })
        .sum()
}

/// One standard normal draw, Box-Muller from two uniforms.
///
/// `Rng` is uniform on `[0, 1)`, and zero would take the logarithm to minus infinity, so the
/// first uniform is floored just above it.
fn standard_normal(rng: &mut Rng) -> f32 {
    let u1 = rng.next_f32().max(1e-7);
    let u2 = rng.next_f32();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceKind, train_device};
    use std::sync::Mutex;

    /// Burn's seed is per-device and global, so seeded tests must not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn cfg(shared_trunk: bool, init_log_std: f32) -> ActorCriticConfig {
        ActorCriticConfig {
            obs: 4,
            action: 3,
            hidden: vec![8, 8],
            activation: Activation::Tanh,
            shared_trunk,
            init_log_std,
        }
    }

    #[test]
    fn act_mean_is_deterministic_and_is_the_gaussian_mean() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 1);
        for shared_trunk in [false, true] {
            let net = ActorCritic::new(&cfg(shared_trunk, 0.0), &device);
            let obs = [0.25f32, -1.0, 2.0, 0.5];
            let first = net.act_mean(&obs);
            assert_eq!(first.len(), 3);
            assert_eq!(first, net.act_mean(&obs));
            assert_eq!(first, net.act(&obs, &mut Rng::new(3)).mean);
        }
    }

    #[test]
    fn the_log_prob_of_the_mean_matches_the_closed_form() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 2);
        let net = ActorCritic::new(&cfg(false, -0.5), &device);
        let obs = [0.25f32, -1.0, 2.0, 0.5];
        let mean = net.act_mean(&obs);
        // At the mean the quadratic term vanishes: -sum(log_std + ln(2 pi) / 2).
        let expected: f32 = net.log_std().iter().map(|ls| -ls - 0.5 * LN_2PI).sum();
        let got = log_prob(&mean, &mean, &net.log_std());
        assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
    }

    #[test]
    fn the_flat_log_prob_agrees_with_the_batched_tensor_path() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 4);
        let net = ActorCritic::new(&cfg(true, 0.25), &device);
        let obs = [0.25f32, -1.0, 2.0, 0.5];
        let act = net.act(&obs, &mut Rng::new(9));
        let plain = net.valid();
        let x = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), vec![1, 4]), &device.inner());
        let a =
            Tensor::<2>::from_data(TensorData::new(act.sample.clone(), vec![1, 3]), &x.device());
        let batched = to_vec(plain.evaluate(x, a).log_prob)[0];
        assert!(
            (act.log_prob - batched).abs() < 1e-5,
            "{} vs {batched}",
            act.log_prob
        );
    }

    #[test]
    fn act_is_reproducible_from_a_seed_and_differs_between_seeds() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 6);
        let net = ActorCritic::new(&cfg(false, 0.0), &device);
        let obs = [0.25f32, -1.0, 2.0, 0.5];
        let a = net.act(&obs, &mut Rng::new(13));
        let b = net.act(&obs, &mut Rng::new(13));
        assert_eq!(a, b);
        assert_ne!(a.sample, net.act(&obs, &mut Rng::new(14)).sample);
        assert_ne!(a.sample, a.mean, "a draw at unit deviation is not the mean");
    }

    #[test]
    fn init_log_std_is_respected_and_sets_the_spread_of_the_draws() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 8);
        let obs = [0.25f32, -1.0, 2.0, 0.5];
        for init in [-2.0f32, 0.0, 0.5] {
            let net = ActorCritic::new(&cfg(false, init), &device);
            assert_eq!(net.log_std(), vec![init; 3]);
            let mut rng = Rng::new(21);
            let mean = net.act_mean(&obs);
            let draws: Vec<f32> = (0..2000)
                .map(|_| net.act(&obs, &mut rng).sample[0] - mean[0])
                .collect();
            let n = draws.len() as f32;
            let m = draws.iter().sum::<f32>() / n;
            let sd = (draws.iter().map(|d| (d - m).powi(2)).sum::<f32>() / n).sqrt();
            assert!(
                (sd - init.exp()).abs() < 0.1 * init.exp(),
                "init {init}: deviation {sd} vs {}",
                init.exp()
            );
        }
    }

    #[test]
    fn the_value_head_returns_one_finite_number_per_observation() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 10);
        for shared_trunk in [false, true] {
            let net = ActorCritic::new(&cfg(shared_trunk, 0.0), &device);
            let obs = [0.25f32, -1.0, 2.0, 0.5];
            let v = net.value(&obs);
            assert!(v.is_finite(), "{v}");
            assert_eq!(v, net.act(&obs, &mut Rng::new(1)).value);
        }
    }

    #[test]
    fn a_shared_trunk_has_fewer_parameters_than_separate_heads() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 12);
        let shared = ActorCritic::new(&cfg(true, 0.0), &device).num_params();
        let separate = ActorCritic::new(&cfg(false, 0.0), &device).num_params();
        assert!(shared < separate, "{shared} vs {separate}");
    }

    #[test]
    fn a_zero_width_policy_is_rejected() {
        let mut c = cfg(false, 0.0);
        c.action = 0;
        assert!(c.validate().is_err());
        c.action = 3;
        c.hidden = vec![0];
        assert!(c.validate().is_err());
        c.hidden = vec![8];
        c.init_log_std = f32::NAN;
        assert!(c.validate().is_err());
    }
}
