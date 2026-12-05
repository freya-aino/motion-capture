//! Sharpness-Aware Minimisation (port of `davda54/sam`), as perturb/restore helpers around
//! any Burn optimiser step.
//!
//! One SAM step is: gradients `g` at `w`; perturb `w <- w + e(g)` with `|e| = rho`; gradients
//! `g'` at the perturbed point; restore `w`; optimiser step with `g'`. The helpers here do the
//! perturb and restore parts; [`crate::optim::step`] runs the two passes, as does
//! `mocap_burn::trainer::BurnTrainer` for the detector.
//!
//! `adaptive` follows the legacy flag: `e = p^2 * g * rho / ||p * g||` instead of
//! `e = g * rho / ||g||` (ASAM). BatchNorm running statistics are updated by both forward
//! passes; the legacy code disabled that for the second pass, here it is accepted.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::prelude::*;

const EPS: f32 = 1e-12;

/// The perturbation added to each parameter, keyed by parameter id.
pub struct Perturbation(GradientsParams);

struct NormVisitor<'a> {
    grads: &'a GradientsParams,
    adaptive: bool,
    sum_sq: f64,
}

impl ModuleVisitor for NormVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(g) = self.grads.get::<D>(param.id) else {
            return;
        };
        let scaled = if self.adaptive {
            param.val().inner().abs() * g.inner()
        } else {
            g.inner()
        };
        self.sum_sq += scaled.powi_scalar(2).sum().into_scalar::<f32>() as f64;
    }
}

struct Perturb<'a> {
    grads: &'a GradientsParams,
    adaptive: bool,
    scale: f32,
    out: GradientsParams,
}

impl ModuleMapper for Perturb<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let id = param.id;
        let Some(g) = self.grads.get::<D>(id) else {
            return param;
        };
        let (adaptive, scale) = (self.adaptive, self.scale);
        let mut e = None;
        let param = param.map(|p| {
            let (p, g) = (p.inner(), g.inner());
            let step = if adaptive {
                p.clone().powi_scalar(2) * g * scale
            } else {
                g * scale
            };
            e = Some(step.clone());
            Tensor::from_inner(p + step).require_grad()
        });
        if let Some(e) = e {
            self.out.register::<D>(id, e);
        }
        param
    }
}

struct Restore {
    perturbation: GradientsParams,
}

impl ModuleMapper for Restore {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        match self.perturbation.remove::<D>(param.id) {
            Some(e) => param.map(|p| Tensor::from_inner(p.inner() - e.inner()).require_grad()),
            None => param,
        }
    }
}

/// Move `model` to `w + e(grads)`. Returns the perturbed model and what is needed to undo it.
pub fn perturb<M: Module>(
    model: M,
    grads: &GradientsParams,
    rho: f32,
    adaptive: bool,
) -> (M, Perturbation) {
    let mut norm = NormVisitor {
        grads,
        adaptive,
        sum_sq: 0.0,
    };
    model.visit(&mut norm);
    let scale = rho / (norm.sum_sq.sqrt() as f32 + EPS);
    let mut mapper = Perturb {
        grads,
        adaptive,
        scale,
        out: GradientsParams::new(),
    };
    let model = model.map(&mut mapper);
    (model, Perturbation(mapper.out))
}

/// Undo [`perturb`].
pub fn restore<M: Module>(model: M, perturbation: Perturbation) -> M {
    model.map(&mut Restore {
        perturbation: perturbation.0,
    })
}
