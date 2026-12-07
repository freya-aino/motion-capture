//! Rollout collection: generalised advantage estimation, and filling [`Rollout`].
//!
//! `mocap-nn` owns the tensors and this crate owns the sampling, so the hand-over is a
//! [`Rollout`] of flat `f32` vectors. One thing about that split has to be said out loud,
//! because getting it wrong is silent:
//!
//! **[`mocap_nn::ppo::PpoLearner::update`] uses advantages exactly as given.** There is no
//! per-minibatch whitening in it, deliberately: a rollout whose advantages have no spread
//! would divide by zero and turn the whole update into `NaN`. Normalising is therefore *this*
//! module's job, through [`normalise_advantages`], and that function leaves a zero-spread
//! vector alone instead of dividing by its standard deviation.

use crate::RlError;
use crate::env::VecEnv;
use mocap_data::rng::Rng;
use mocap_nn::norm::RunningNorm;
use mocap_nn::policy::ActorCritic;
use mocap_nn::ppo::Rollout;

/// Standard deviation below which [`normalise_advantages`] refuses to divide.
pub const MIN_STD: f32 = 1e-8;

/// Generalised advantage estimation, in place.
///
/// `rewards`, `dones` and `out` are one per step. `values` is one per step, optionally with
/// **one extra trailing value**: the critic's estimate for the observation after the last
/// step, which bootstraps the truncated tail. Without it the last step is treated as
/// terminal.
///
/// `delta_t = r_t + gamma * V_{t+1} * (1 - done_t) - V_t`, accumulated backwards with
/// `gamma * lambda`, and the accumulation is reset at every `done` so nothing leaks across an
/// episode boundary.
///
/// # Panics
/// If the slices disagree about how many steps there are.
pub fn gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[bool],
    gamma: f32,
    lambda: f32,
    out: &mut [f32],
) {
    let steps = rewards.len();
    assert_eq!(dones.len(), steps, "one done per step");
    assert_eq!(out.len(), steps, "one advantage per step");
    assert!(
        values.len() == steps || values.len() == steps + 1,
        "{} values for {steps} steps: expected {steps} or {}",
        values.len(),
        steps + 1
    );
    let mut acc = 0.0f32;
    for t in (0..steps).rev() {
        let next = if dones[t] {
            0.0
        } else {
            values.get(t + 1).copied().unwrap_or(0.0)
        };
        let delta = rewards[t] + gamma * next - values[t];
        if dones[t] {
            acc = delta;
        } else {
            acc = delta + gamma * lambda * acc;
        }
        out[t] = acc;
    }
}

/// Value targets for a critic: `advantages[t] + values[t]`.
///
/// # Panics
/// If `values` is shorter than `advantages`, or `out` is not as long as `advantages`.
pub fn returns(advantages: &[f32], values: &[f32], out: &mut [f32]) {
    assert!(values.len() >= advantages.len());
    assert_eq!(out.len(), advantages.len());
    for t in 0..advantages.len() {
        out[t] = advantages[t] + values[t];
    }
}

/// Shifts `a` to zero mean and scales it to unit variance, in place.
///
/// Returns the mean and the (population) standard deviation it measured. A vector whose
/// standard deviation is below [`MIN_STD`] is **only centred**, never divided: that is the
/// zero-spread case `PpoLearner` cannot normalise for itself, and dividing by it would hand
/// the learner a vector of `NaN`.
pub fn normalise_advantages(a: &mut [f32]) -> (f32, f32) {
    if a.is_empty() {
        return (0.0, 0.0);
    }
    let n = a.len() as f32;
    let mean = a.iter().sum::<f32>() / n;
    let variance = a.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let std = variance.max(0.0).sqrt();
    if std > MIN_STD {
        for v in a.iter_mut() {
            *v = (*v - mean) / std;
        }
    } else {
        for v in a.iter_mut() {
            *v -= mean;
        }
    }
    (mean, std)
}

/// What one rollout looked like, in the units a training log wants.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RolloutStats {
    pub steps: usize,
    /// Mean reward per environment step.
    pub reward_mean: f32,
    /// Mean of the reward's `rotation` error over every step, radians. This is the number the
    /// training test watches, because it is the one the task is about.
    pub tracking_error_mean: f32,
    /// Episodes that ended inside this rollout, for any reason.
    pub episodes: usize,
    /// Of those, the ones that ended in a fall. A **count of terminations**, not a rate: it
    /// is zero on a backend where a fall is unreachable, and the thing that must not be read
    /// as a measurement there is the *rate*, which is why
    /// [`crate::metrics::Evaluation::fall_rate`] is a [`crate::metrics::FallRate`] and this
    /// is a number of episodes (`RL-8`).
    pub falls: usize,
    /// Mean and standard deviation of the advantages before normalisation.
    pub advantage_mean: f32,
    pub advantage_std: f32,
}

/// Collects rollouts from a [`VecEnv`] with a policy, carrying the observation across calls so
/// successive rollouts continue the same episodes.
#[derive(Clone, Debug)]
pub struct Collector {
    pub gamma: f32,
    pub lambda: f32,
    /// Normalise the advantages before handing them over. Leave it on: see the module docs.
    pub normalise: bool,
    /// The observation the next step starts from; empty until the first collect resets.
    obs: Vec<f32>,
}

impl Default for Collector {
    fn default() -> Collector {
        Collector {
            gamma: 0.99,
            lambda: 0.95,
            normalise: true,
            obs: Vec::new(),
        }
    }
}

impl Collector {
    pub fn new(gamma: f32, lambda: f32) -> Collector {
        Collector {
            gamma,
            lambda,
            ..Collector::default()
        }
    }

    /// Forget the carried observation, so the next collect starts fresh episodes.
    pub fn restart(&mut self) {
        self.obs.clear();
    }

    /// Runs `steps` control steps in every environment and fills `out`.
    ///
    /// `norm` is the observation normaliser: when given, every observation updates its running
    /// statistics and the policy sees the normalised vector, which is also what is recorded in
    /// the rollout, so the update trains on what the policy actually saw.
    pub fn collect<E: VecEnv>(
        &mut self,
        env: &mut E,
        policy: &ActorCritic,
        mut norm: Option<&mut RunningNorm>,
        rng: &mut Rng,
        steps: usize,
        out: &mut Rollout,
    ) -> Result<RolloutStats, RlError> {
        let envs = env.envs();
        let obs_dim = env.obs_dim();
        let action_dim = env.action_dim();
        if steps == 0 || envs == 0 {
            return Err(RlError::Invalid {
                what: "rollout",
                why: format!("{steps} steps over {envs} environments"),
            });
        }
        if policy.obs_dim() != obs_dim {
            return Err(RlError::Width {
                what: "policy observation",
                expected: obs_dim,
                got: policy.obs_dim(),
            });
        }
        if policy.action_dim() != action_dim {
            return Err(RlError::Width {
                what: "policy action",
                expected: action_dim,
                got: policy.action_dim(),
            });
        }
        if let Some(n) = norm.as_deref()
            && n.dims() != obs_dim
        {
            return Err(RlError::Width {
                what: "observation normaliser",
                expected: obs_dim,
                got: n.dims(),
            });
        }
        if self.obs.len() != envs * obs_dim {
            self.obs.clear();
            self.obs.extend_from_slice(env.reset());
        }

        let rows = steps * envs;
        out.obs_dim = obs_dim;
        out.action_dim = action_dim;
        out.obs.clear();
        out.obs.resize(rows * obs_dim, 0.0);
        out.actions.clear();
        out.actions.resize(rows * action_dim, 0.0);
        out.log_probs.clear();
        out.log_probs.resize(rows, 0.0);
        out.advantages.clear();
        out.advantages.resize(rows, 0.0);
        out.returns.clear();
        out.returns.resize(rows, 0.0);

        // Step-major, like the rollout: row `step * envs + env`.
        let mut values = vec![0.0f32; rows];
        let mut rewards = vec![0.0f32; rows];
        let mut dones = vec![false; rows];
        let mut bootstrap = vec![0.0f32; envs];
        let mut actions = vec![0.0f32; envs * action_dim];
        let mut normalised = vec![0.0f32; obs_dim];
        let mut stats = RolloutStats {
            steps: rows,
            ..RolloutStats::default()
        };
        let mut tracking = 0.0f32;

        for step in 0..steps {
            for e in 0..envs {
                let row = step * envs + e;
                let raw = &self.obs[e * obs_dim..(e + 1) * obs_dim];
                let seen: &[f32] = match norm.as_deref_mut() {
                    Some(n) => {
                        n.observe(raw);
                        n.normalise_into(raw, &mut normalised);
                        &normalised
                    }
                    None => raw,
                };
                out.obs[row * obs_dim..(row + 1) * obs_dim].copy_from_slice(seen);
                let act = policy.act(seen, rng);
                out.actions[row * action_dim..(row + 1) * action_dim].copy_from_slice(&act.sample);
                out.log_probs[row] = act.log_prob;
                values[row] = act.value;
                actions[e * action_dim..(e + 1) * action_dim].copy_from_slice(&act.sample);
            }
            let outcome = env.step(&actions);
            for e in 0..envs {
                let row = step * envs + e;
                rewards[row] = outcome.rewards[e];
                dones[row] = outcome.dones[e];
                stats.reward_mean += outcome.rewards[e];
                tracking += outcome.terms[e].rotation;
                if outcome.dones[e] {
                    stats.episodes += 1;
                    if outcome.reasons[e] == Some(crate::episode::TerminationReason::Fall) {
                        stats.falls += 1;
                    }
                }
            }
            self.obs.clear();
            self.obs.extend_from_slice(outcome.obs);
        }

        // Bootstrap from the observation the rollout stopped on. A step that ended its
        // episode has its `next` masked out by `gae`, so the fact that this observation
        // already belongs to the next episode does not matter there.
        for (e, b) in bootstrap.iter_mut().enumerate() {
            let raw = &self.obs[e * obs_dim..(e + 1) * obs_dim];
            let seen: &[f32] = match norm.as_deref() {
                Some(n) => {
                    n.normalise_into(raw, &mut normalised);
                    &normalised
                }
                None => raw,
            };
            *b = policy.value(seen);
        }

        // GAE runs per environment: a rollout of several environments is several trajectories
        // interleaved, and discounting across the interleaving would be nonsense.
        let mut v = vec![0.0f32; steps + 1];
        let mut r = vec![0.0f32; steps];
        let mut d = vec![false; steps];
        let mut a = vec![0.0f32; steps];
        let mut ret = vec![0.0f32; steps];
        for (e, b) in bootstrap.iter().enumerate() {
            for step in 0..steps {
                let row = step * envs + e;
                v[step] = values[row];
                r[step] = rewards[row];
                d[step] = dones[row];
            }
            v[steps] = *b;
            gae(&r, &v, &d, self.gamma, self.lambda, &mut a);
            returns(&a, &v, &mut ret);
            for step in 0..steps {
                let row = step * envs + e;
                out.advantages[row] = a[step];
                out.returns[row] = ret[step];
            }
        }

        let (mean, std) = if self.normalise {
            normalise_advantages(&mut out.advantages)
        } else {
            let n = out.advantages.len() as f32;
            let mean = out.advantages.iter().sum::<f32>() / n;
            let var = out
                .advantages
                .iter()
                .map(|x| (x - mean) * (x - mean))
                .sum::<f32>()
                / n;
            (mean, var.max(0.0).sqrt())
        };
        stats.advantage_mean = mean;
        stats.advantage_std = std;
        stats.reward_mean /= rows as f32;
        stats.tracking_error_mean = tracking / rows as f32;
        out.validate()?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::stand;
    use crate::env::{TrackingEnv, TrackingEnvConfig};
    use mocap_nn::backend::DeviceKind;
    use mocap_nn::policy::ActorCriticConfig;
    use mocap_physics::{Body, KinematicBackend};

    #[test]
    fn gamma_and_lambda_of_zero_give_exactly_the_reward_minus_the_value() {
        let rewards = [1.0, -2.0, 0.5, 3.0];
        let values = [0.25, 0.5, -1.0, 2.0, 7.0];
        let dones = [false, false, false, false];
        let mut out = [0.0f32; 4];
        gae(&rewards, &values, &dones, 0.0, 0.0, &mut out);
        for t in 0..4 {
            assert_eq!(out[t], rewards[t] - values[t], "step {t}");
        }
    }

    #[test]
    fn gamma_and_lambda_of_one_without_dones_give_the_return_minus_the_value() {
        let rewards = [1.0f32, 2.0, 3.0, 4.0];
        let values = [0.5f32, 1.5, -0.5, 0.25, 0.0];
        let dones = [false; 4];
        let mut out = [0.0f32; 4];
        gae(&rewards, &values, &dones, 1.0, 1.0, &mut out);
        for t in 0..4 {
            let ret: f32 = rewards[t..].iter().sum();
            assert!(
                (out[t] - (ret - values[t])).abs() < 1e-5,
                "step {t}: {}",
                out[t]
            );
        }
    }

    #[test]
    fn a_trailing_bootstrap_value_is_what_discounts_the_truncated_tail() {
        let rewards = [1.0f32];
        let dones = [false];
        let mut with = [0.0f32];
        let mut without = [0.0f32];
        gae(&rewards, &[0.0, 10.0], &dones, 0.9, 0.5, &mut with);
        gae(&rewards, &[0.0], &dones, 0.9, 0.5, &mut without);
        assert_eq!(with[0], 1.0 + 0.9 * 10.0);
        assert_eq!(without[0], 1.0, "no bootstrap means the tail is terminal");
    }

    #[test]
    fn a_done_resets_the_accumulation_so_nothing_leaks_across_the_boundary() {
        // Two episodes of two steps each, with a huge reward after the boundary.
        let rewards = [1.0f32, 1.0, 1000.0, 1000.0];
        let values = [0.0f32; 5];
        let dones = [false, true, false, true];
        let mut out = [0.0f32; 4];
        gae(&rewards, &values, &dones, 1.0, 1.0, &mut out);
        // The first episode cannot see the second one's rewards.
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 2000.0);
        assert_eq!(out[3], 1000.0);
        // And the value at the boundary is masked out, however large it is.
        let values = [0.0f32, 0.0, 0.0, 0.0, 1e6];
        gae(&rewards, &values, &dones, 1.0, 1.0, &mut out);
        assert_eq!(out[3], 1000.0);
    }

    #[test]
    fn returns_are_the_advantage_plus_the_value() {
        let a = [1.0f32, -2.0, 0.5];
        let v = [0.25f32, 0.5, 1.0, 99.0];
        let mut out = [0.0f32; 3];
        returns(&a, &v, &mut out);
        assert_eq!(out, [1.25, -1.5, 1.5]);
    }

    #[test]
    fn normalisation_gives_zero_mean_and_unit_variance() {
        let mut a = [1.0f32, 2.0, 3.0, 10.0, -4.0];
        let (mean, std) = normalise_advantages(&mut a);
        assert!(std > 0.0 && mean.is_finite());
        let n = a.len() as f32;
        let m = a.iter().sum::<f32>() / n;
        let v = a.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n;
        assert!(m.abs() < 1e-5, "mean {m}");
        assert!((v - 1.0).abs() < 1e-4, "variance {v}");
    }

    #[test]
    fn a_zero_spread_advantage_vector_does_not_produce_nan() {
        for value in [0.0f32, 3.5, -7.25] {
            let mut a = [value; 8];
            let (mean, std) = normalise_advantages(&mut a);
            assert_eq!(mean, value);
            assert_eq!(std, 0.0);
            assert!(a.iter().all(|v| v.is_finite()), "{a:?}");
            // Centred, not divided: a vector with nothing to say says nothing.
            assert!(a.iter().all(|v| *v == 0.0), "{a:?}");
        }
        let mut empty: [f32; 0] = [];
        assert_eq!(normalise_advantages(&mut empty), (0.0, 0.0));
    }

    #[test]
    fn a_single_step_rollout_normalises_without_a_nan() {
        let mut a = [4.0f32];
        normalise_advantages(&mut a);
        assert_eq!(a, [0.0]);
    }

    fn tiny_env(envs: usize) -> TrackingEnv<KinematicBackend> {
        let body = Body::canonical();
        let clip = stand(&body, 30);
        let cfg = TrackingEnvConfig {
            window: 1,
            ..TrackingEnvConfig::default()
        };
        TrackingEnv::new(KinematicBackend::new(body, envs), clip, cfg).expect("a valid env")
    }

    #[test]
    fn a_collected_rollout_validates_and_is_all_finite() {
        let mut env = tiny_env(2);
        let net = ActorCriticConfig {
            hidden: vec![16],
            ..ActorCriticConfig::new(env.obs_dim(), env.action_dim(), 16)
        };
        let policy = ActorCritic::new(&net, &mocap_nn::backend::device(DeviceKind::Cpu));
        let mut rng = Rng::new(3);
        let mut out = Rollout::default();
        let mut c = Collector::default();
        let stats = c
            .collect(&mut env, &policy, None, &mut rng, 8, &mut out)
            .expect("collects");
        assert!(out.validate().is_ok());
        assert_eq!(out.steps(), 16);
        assert_eq!(stats.steps, 16);
        assert!(out.obs.iter().all(|v| v.is_finite()));
        assert!(out.actions.iter().all(|v| v.is_finite()));
        assert!(out.advantages.iter().all(|v| v.is_finite()));
        assert!(out.returns.iter().all(|v| v.is_finite()));
        assert!(stats.reward_mean.is_finite() && stats.tracking_error_mean.is_finite());
    }

    #[test]
    fn a_collected_rollouts_advantages_are_normalised_when_asked() {
        let mut env = tiny_env(2);
        let net = ActorCriticConfig::new(env.obs_dim(), env.action_dim(), 16);
        let policy = ActorCritic::new(&net, &mocap_nn::backend::device(DeviceKind::Cpu));
        let mut rng = Rng::new(5);
        let mut out = Rollout::default();
        let mut c = Collector::default();
        assert!(c.normalise);
        c.collect(&mut env, &policy, None, &mut rng, 8, &mut out)
            .expect("collects");
        let n = out.advantages.len() as f32;
        let m = out.advantages.iter().sum::<f32>() / n;
        assert!(m.abs() < 1e-4, "mean {m}");
    }

    #[test]
    fn a_normaliser_of_the_wrong_width_is_an_error_rather_than_a_panic() {
        let mut env = tiny_env(1);
        let net = ActorCriticConfig::new(env.obs_dim(), env.action_dim(), 8);
        let policy = ActorCritic::new(&net, &mocap_nn::backend::device(DeviceKind::Cpu));
        let mut rng = Rng::new(7);
        let mut out = Rollout::default();
        let mut c = Collector::default();
        let mut wrong = RunningNorm::new(env.obs_dim() + 1);
        assert!(
            c.collect(&mut env, &policy, Some(&mut wrong), &mut rng, 2, &mut out)
                .is_err()
        );
        assert!(
            c.collect(&mut env, &policy, None, &mut rng, 0, &mut out)
                .is_err()
        );
    }

    #[test]
    fn collecting_twice_continues_the_same_episodes() {
        let mut env = tiny_env(1);
        let net = ActorCriticConfig::new(env.obs_dim(), env.action_dim(), 8);
        let policy = ActorCritic::new(&net, &mocap_nn::backend::device(DeviceKind::Cpu));
        let mut rng = Rng::new(11);
        let mut out = Rollout::default();
        let mut c = Collector::default();
        c.collect(&mut env, &policy, None, &mut rng, 4, &mut out)
            .expect("collects");
        let frame = env.frame(0);
        c.collect(&mut env, &policy, None, &mut rng, 4, &mut out)
            .expect("collects");
        // Four more control steps on the same episode, unless it ended in between.
        assert!(env.frame(0) == frame + 4 || env.frame(0) < 4);
    }
}
