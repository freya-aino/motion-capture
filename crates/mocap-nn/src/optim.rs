//! One optimiser step, optionally wrapped in a Sharpness-Aware Minimisation double pass.
//!
//! [`step`] is the whole of it: evaluate the loss, take gradients, and hand the model to a
//! Burn optimiser. Burn's optimiser step is by-value, so a caller holding a model in a struct
//! keeps it in an `Option` and `take()`s it around the call, as `mocap_burn::trainer` does.
//!
//! `mocap_burn::trainer` deliberately does **not** go through this function. Its loss returns
//! `Ok(None)` for a batch with no valid target box, which does not fit the `Fn(&M) -> Tensor<1>`
//! shape here, and a little duplication is better than reshaping fifteen passing tests around
//! it.

use crate::sam;
use burn::module::Module;
use burn::optim::{
    AdamConfig, GradientsParams, ModuleOptimizer, SgdConfig, decay::WeightDecayConfig,
    grad_clipping::GradientClippingConfig, momentum::MomentumConfig,
};
use burn::prelude::*;
use serde::{Deserialize, Serialize};

/// Which optimiser to build, framework-free so it can sit in a serialised configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum OptimSpec {
    Sgd {
        momentum: f64,
        weight_decay: f64,
    },
    Adam {
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
    },
}

impl Default for OptimSpec {
    /// Adam with the usual defaults and no weight decay: what a policy wants.
    fn default() -> OptimSpec {
        OptimSpec::Adam {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

impl OptimSpec {
    /// Builds the optimiser, clipping every gradient tensor's norm when asked.
    ///
    /// A zero `momentum` or `weight_decay` means "off" rather than a configured zero, so that
    /// a default-constructed spec costs nothing.
    pub fn init(&self, max_grad_norm: Option<f32>) -> ModuleOptimizer {
        let clip = max_grad_norm.map(GradientClippingConfig::Norm);
        let decay = |d: f64| (d != 0.0).then(|| WeightDecayConfig::new(d as f32));
        match *self {
            OptimSpec::Sgd {
                momentum,
                weight_decay,
            } => {
                let mut cfg = SgdConfig::new()
                    .with_momentum(
                        (momentum != 0.0).then(|| MomentumConfig::new().with_momentum(momentum)),
                    )
                    .with_weight_decay(decay(weight_decay));
                cfg = cfg.with_gradient_clipping(clip);
                cfg.init()
            }
            OptimSpec::Adam {
                beta1,
                beta2,
                eps,
                weight_decay,
            } => AdamConfig::new()
                .with_beta_1(beta1 as f32)
                .with_beta_2(beta2 as f32)
                .with_epsilon(eps as f32)
                .with_weight_decay(decay(weight_decay))
                .with_grad_clipping(clip)
                .init(),
        }
    }
}

/// The SAM neighbourhood: one step is gradients at `w`, a step to `w + e(g)` with `|e| = rho`,
/// gradients there, a restore to `w`, and the optimiser step with the second gradients.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamSpec {
    pub rho: f32,
    /// Scale-invariant (ASAM) perturbation, as in the legacy `adaptive=True`.
    pub adaptive: bool,
}

impl SamSpec {
    pub fn new(rho: f32) -> SamSpec {
        SamSpec {
            rho,
            adaptive: true,
        }
    }
}

/// One optimiser step, optionally wrapped in a SAM double pass.
///
/// Returns the stepped model and the loss **before** the step — with SAM, the loss at the
/// unperturbed weights, so the number means the same thing either way and a caller can compare
/// runs with and without it.
pub fn step<M: Module>(
    model: M,
    optim: &mut ModuleOptimizer,
    lr: f64,
    sam: Option<SamSpec>,
    loss: impl Fn(&M) -> Tensor<1>,
) -> (M, f32) {
    let first = loss(&model);
    let value = first.clone().into_scalar::<f32>();
    let mut grads = GradientsParams::from_grads(first.backward(), &model);
    let mut model = model;
    if let Some(spec) = sam {
        let (perturbed, delta) = sam::perturb(model, &grads, spec.rho, spec.adaptive);
        let second = loss(&perturbed);
        grads = GradientsParams::from_grads(second.backward(), &perturbed);
        model = sam::restore(perturbed, delta);
    }
    (optim.step(lr, model, grads), value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceKind, train_device};
    use crate::mlp::{Activation, Mlp, MlpConfig, to_vec};
    use burn::module::Param;
    use mocap_data::rng::Rng;
    use std::sync::Mutex;

    /// Burn's seed is per-device and global, so seeded tests must not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// One scalar weight, so a step can be checked against hand arithmetic.
    #[derive(Module, Debug)]
    struct OneParam {
        w: Param<Tensor<1>>,
    }

    impl OneParam {
        fn new(value: f32, device: &Device) -> OneParam {
            OneParam {
                w: Param::from_tensor(Tensor::<1>::full([1], value, device)),
            }
        }

        fn value(&self) -> f32 {
            to_vec(self.w.val())[0]
        }

        /// `w^2`, whose gradient at `w` is `2w`.
        fn square(&self) -> Tensor<1> {
            self.w.val().powi_scalar(2)
        }
    }

    fn plain_sgd() -> ModuleOptimizer {
        OptimSpec::Sgd {
            momentum: 0.0,
            weight_decay: 0.0,
        }
        .init(None)
    }

    #[test]
    fn an_sgd_step_moves_a_single_weight_against_its_gradient() {
        let device = train_device(DeviceKind::Cpu, 0);
        let model = OneParam::new(3.0, &device);
        let (model, loss) = step(model, &mut plain_sgd(), 0.1, None, OneParam::square);
        assert!((loss - 9.0).abs() < 1e-6, "loss {loss}");
        // w - lr * 2w = 3 - 0.1 * 6
        assert!((model.value() - 2.4).abs() < 1e-5, "{}", model.value());
    }

    #[test]
    fn the_reported_loss_is_the_one_before_the_step() {
        let device = train_device(DeviceKind::Cpu, 0);
        let model = OneParam::new(-2.0, &device);
        let (_, loss) = step(model, &mut plain_sgd(), 0.5, None, OneParam::square);
        assert!((loss - 4.0).abs() < 1e-6, "loss {loss}");
    }

    #[test]
    fn sam_restores_the_weights_before_the_real_step() {
        let device = train_device(DeviceKind::Cpu, 0);
        let (w0, rho, lr) = (3.0f32, 0.25f32, 0.1f64);
        let model = OneParam::new(w0, &device);
        let sam = Some(SamSpec {
            rho,
            adaptive: false,
        });
        let (model, _) = step(model, &mut plain_sgd(), lr, sam, OneParam::square);
        // Gradient at w0 is positive, so the perturbation is +rho; the second gradient is
        // 2(w0 + rho) and the step starts from the restored w0.
        let expected = w0 - lr as f32 * 2.0 * (w0 + rho);
        let left_behind = expected + rho;
        assert!(
            (model.value() - expected).abs() < 1e-5,
            "{} is not the restored {expected}",
            model.value()
        );
        assert!(
            (model.value() - left_behind).abs() > 1e-3,
            "the perturbation was left behind"
        );
    }

    #[test]
    fn a_sam_step_uses_the_gradient_at_the_perturbed_point() {
        // Without SAM the step is lr * 2 * w0; with it, lr * 2 * (w0 + rho). The difference is
        // what the double pass buys, and it must show up in the weight.
        let device = train_device(DeviceKind::Cpu, 0);
        let plain = step(
            OneParam::new(3.0, &device),
            &mut plain_sgd(),
            0.1,
            None,
            OneParam::square,
        )
        .0
        .value();
        let sharp = step(
            OneParam::new(3.0, &device),
            &mut plain_sgd(),
            0.1,
            Some(SamSpec {
                rho: 0.25,
                adaptive: false,
            }),
            OneParam::square,
        )
        .0
        .value();
        assert!(sharp < plain - 1e-3, "{sharp} vs {plain}");
    }

    /// The `y = 2x + 1` fit, run through [`step`] with and without SAM.
    fn fit(sam: Option<SamSpec>, spec: OptimSpec) -> (f32, f32) {
        let device = train_device(DeviceKind::Cpu, 5);
        let mut rng = Rng::new(17);
        let xs: Vec<f32> = (0..64).map(|_| rng.range_f32(-1.0, 1.0)).collect();
        let ys: Vec<f32> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs, vec![64, 1]), &device);
        let y = Tensor::<2>::from_data(TensorData::new(ys, vec![64, 1]), &device);
        let mse = move |net: &Mlp| (net.forward(x.clone()) - y.clone()).powi_scalar(2).mean();

        let cfg = MlpConfig {
            input: 1,
            hidden: vec![16],
            output: 1,
            activation: Activation::Relu,
            layer_norm: false,
            output_gain: 1.0,
        };
        let mut net = Some(Mlp::new(&cfg, &device));
        let mut optim = spec.init(None);
        let mut first = None;
        let mut last = 0.0;
        for _ in 0..200 {
            let model = net.take().expect("model is always present between steps");
            let (model, loss) = step(model, &mut optim, 0.05, sam, &mse);
            first = first.or(Some(loss));
            last = loss;
            net = Some(model);
        }
        (first.expect("two hundred steps"), last)
    }

    #[test]
    fn both_with_and_without_sam_the_linear_fit_loses_ninety_percent_of_its_loss() {
        let _guard = SERIAL.lock().unwrap();
        for sam in [None, Some(SamSpec::new(0.05))] {
            let (first, last) = fit(sam, plain_spec());
            assert!(
                last <= first * 0.1,
                "sam {sam:?}: loss {first} -> {last} is not a 90% drop"
            );
        }
    }

    #[test]
    fn adam_also_fits_the_linear_target() {
        let _guard = SERIAL.lock().unwrap();
        let (first, last) = fit(None, OptimSpec::default());
        assert!(last <= first * 0.1, "loss {first} -> {last}");
    }

    fn plain_spec() -> OptimSpec {
        OptimSpec::Sgd {
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }

    #[test]
    fn every_spec_builds_an_optimiser_that_steps() {
        let device = train_device(DeviceKind::Cpu, 0);
        for spec in [
            plain_spec(),
            OptimSpec::Sgd {
                momentum: 0.9,
                weight_decay: 5e-4,
            },
            OptimSpec::default(),
        ] {
            for clip in [None, Some(0.5)] {
                let model = OneParam::new(3.0, &device);
                let (model, _) = step(model, &mut spec.init(clip), 0.1, None, OneParam::square);
                assert!(
                    model.value() < 3.0,
                    "{spec:?} with clip {clip:?} did not descend"
                );
            }
        }
    }
}
