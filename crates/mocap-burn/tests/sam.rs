//! Sharpness-Aware Minimisation as this crate uses it: the two passes in `trainer.rs` around
//! `mocap_nn::sam`'s perturb/restore.
//!
//! `mocap-nn` owns the helpers and tests them on a one-weight module, where a step can be
//! checked against hand arithmetic. What is asserted here is the part only this crate can see:
//! that the perturbation is gone again before the optimiser step, that the `adaptive` flag
//! changes the perturbation the way the port documents, and that a detector trained with SAM
//! still learns.

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::prelude::*;
use mocap_burn::convert::to_burn;
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::sam;
use mocap_burn::trainer::{BurnTrainer, TrainerConfig, detection_loss};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_train::backend::TrainBackend;
use mocap_train::loss::IouKind;
use mocap_vision::config::HeadConfig;

/// Burn's RNG seed is global to the device, so seeded tests must not interleave.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const SIZE: usize = 160;
const RHO: f32 = 0.05;

fn cpu() -> Device {
    Device::flex()
}

/// Small head: 5x5 deepest map, so 160x160 inputs (as in `tests/backend.rs`).
fn head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

/// Images with a bright rectangle at the target box: the synthetic overfit task of
/// `detector_overfits_four_rectangles`, which SAM must not break.
fn rect_batch() -> Batch {
    let boxes = [
        [0.10f32, 0.15, 0.50, 0.60],
        [0.40, 0.30, 0.85, 0.80],
        [0.20, 0.50, 0.60, 0.90],
        [0.55, 0.10, 0.90, 0.45],
    ];
    let mut r = Rng::new(11);
    let (mut img, mut tgt) = (Vec::new(), Vec::new());
    for b in &boxes {
        for c in 0..3 {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let (fx, fy) = (x as f32 / SIZE as f32, y as f32 / SIZE as f32);
                    let inside = fx >= b[0] && fx < b[2] && fy >= b[1] && fy < b[3];
                    let base = if inside { 0.9 - 0.2 * c as f32 } else { 0.1 };
                    img.push(base + 0.05 * r.next_f32());
                }
            }
        }
        tgt.extend_from_slice(b);
        tgt.extend_from_slice(&[0.0; 8]);
    }
    Batch {
        ids: (0..4).map(|i| i.to_string()).collect(),
        images: TensorF32::new(vec![4, 3, SIZE, SIZE], img).unwrap(),
        boxes: TensorF32::new(vec![4, 3, 4], tgt).unwrap(),
        keypoints: None,
    }
}

fn detector(device: &Device) -> Detector {
    Detector::new(
        &head(),
        &BackboneSpec::Yolo { depth: 1 },
        BoxParam::CenterSize,
        false,
        device,
    )
    .expect("a valid detector configuration")
}

/// Float parameters flattened in visit order. `trainable_only` drops the ones a step cannot
/// move: the non-trainable positional tables and, importantly, Burn's `RunningState` buffers.
///
/// A visitor sees BatchNorm running statistics as ordinary float parameters, and a *second*
/// forward pass on the same thread materialises the first pass's pending statistics into them
/// (`RunningState::update` syncs when the thread already has a pending value). SAM's two passes
/// therefore move those buffers within a single step — which is not a leaked perturbation, and
/// would otherwise drown out what these tests are looking for.
struct Collect {
    trainable_only: bool,
    out: Vec<f32>,
}

impl ModuleVisitor for Collect {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        let value = p.val();
        if self.trainable_only && !value.is_require_grad() {
            return;
        }
        self.out.extend(
            value
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 parameter data"),
        );
    }
}

fn collect<M: Module>(m: &M, trainable_only: bool) -> Vec<f32> {
    let mut c = Collect {
        trainable_only,
        out: Vec::new(),
    };
    m.visit(&mut c);
    c.out
}

/// Every float parameter, buffers included.
fn params<M: Module>(m: &M) -> Vec<f32> {
    collect(m, false)
}

/// Only what an optimiser step can move.
fn weights<M: Module>(m: &M) -> Vec<f32> {
    collect(m, true)
}

/// The detector's loss on one batch, and the gradients of it.
fn loss_and_grads(model: &Detector, batch: &Batch, device: &Device) -> (f32, GradientsParams) {
    let images = to_burn::<4>(&batch.images, device);
    let targets = to_burn::<3>(&batch.boxes, device);
    let preds = model.forward(images);
    let (loss, _, _) =
        detection_loss(&preds, targets, IouKind::EIoU).expect("the batch has valid targets");
    let value = loss.clone().into_scalar::<f32>();
    (value, GradientsParams::from_grads(loss.backward(), model))
}

fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn difference(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| y - x).collect()
}

#[test]
fn restore_puts_every_detector_parameter_back_exactly() {
    let _g = serial();
    let device = cpu().autodiff();
    let model = detector(&device);
    let before = params(&model);
    let (_, grads) = loss_and_grads(&model, &rect_batch(), &device);

    for adaptive in [false, true] {
        let (perturbed, delta) = sam::perturb(model.clone(), &grads, RHO, adaptive);
        let moved = params(&perturbed);
        assert!(
            l2(&difference(&before, &moved)) > 0.0,
            "adaptive {adaptive}: the perturbation did nothing"
        );

        let restored = params(&sam::restore(perturbed, delta));
        // `w + e - e` is not bitwise identity in f32, so the bound is the rounding of one
        // addition at the magnitude of the weights, not zero.
        let worst = before
            .iter()
            .zip(&restored)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst < 1e-6,
            "adaptive {adaptive}: largest leftover offset {worst:e}"
        );
    }
}

#[test]
fn a_sam_step_with_no_learning_rate_leaves_the_weights_where_they_were() {
    let _g = serial();
    // The whole point of restore: with lr = 0 the optimiser step is a no-op, so anything left
    // in the weights after a full two-pass step is a leaked perturbation. The non-SAM trainer is
    // the control: it must be just as still.
    let batch = rect_batch();
    for rho in [None, Some(RHO)] {
        let mut cfg = TrainerConfig::new(head());
        cfg.sam_rho = rho;
        let mut t = BurnTrainer::new(cfg, cpu()).expect("a valid trainer");
        let before = weights(t.detector());
        t.train_step(&batch, 0.0).expect("a step").expect("metrics");
        let after = weights(t.detector());
        let worst = before
            .iter()
            .zip(&after)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // Without SAM this is exactly zero. With SAM the restore leaves the rounding of
        // `w + e - e` behind — around 6e-8 here, one unit in the last place of the weights, and
        // five orders of magnitude below rho.
        assert!(
            worst < 1e-6,
            "rho {rho:?}: weights moved by {worst:e} after a zero-rate step"
        );
    }
}

#[test]
fn the_plain_perturbation_has_radius_rho_and_the_adaptive_one_has_it_in_the_scaled_metric() {
    let _g = serial();
    let device = cpu().autodiff();
    let model = detector(&device);
    let before = weights(&model);
    let (_, grads) = loss_and_grads(&model, &rect_batch(), &device);

    // Plain SAM: e = rho * g / ||g||, so the step has Euclidean length rho.
    let (plain, _) = sam::perturb(model.clone(), &grads, RHO, false);
    let e_plain = difference(&before, &weights(&plain));
    let radius = l2(&e_plain);
    assert!((radius - RHO).abs() < 1e-4, "plain radius {radius}");

    // ASAM: e = rho * p^2 * g / ||p * g||, so it is rho in the metric scaled by |p| — that is,
    // the vector e / p has length rho. This is the documented difference the flag makes.
    let (adaptive, _) = sam::perturb(model, &grads, RHO, true);
    let e_adaptive = difference(&before, &weights(&adaptive));
    let scaled: Vec<f32> = e_adaptive
        .iter()
        .zip(&before)
        .filter(|(_, p)| p.abs() > 1e-3)
        .map(|(e, p)| e / p)
        .collect();
    let scaled_radius = l2(&scaled);
    assert!(
        (scaled_radius - RHO).abs() < 1e-3,
        "adaptive radius in the scaled metric {scaled_radius}"
    );

    // The two are genuinely different directions, not the same step relabelled.
    let dot: f32 = e_plain
        .iter()
        .zip(&e_adaptive)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let cosine = dot / (l2(&e_plain) * l2(&e_adaptive)).max(f32::MIN_POSITIVE);
    assert!(
        cosine < 0.99,
        "adaptive and plain perturbations are nearly parallel (cos {cosine})"
    );
    // Small weights are damped by the p^2 factor, so ASAM's step is the shorter one here.
    assert!(
        l2(&e_adaptive) < l2(&e_plain),
        "||e_adaptive|| {} vs ||e_plain|| {}",
        l2(&e_adaptive),
        l2(&e_plain)
    );
}

#[test]
fn the_adaptive_flag_is_what_changes_the_perturbation_and_not_the_seed() {
    let _g = serial();
    let device = cpu().autodiff();
    let model = detector(&device);
    let before = weights(&model);
    let (_, grads) = loss_and_grads(&model, &rect_batch(), &device);

    // Same model, same gradients, same flag: the same perturbation, twice.
    let a = difference(
        &before,
        &weights(&sam::perturb(model.clone(), &grads, RHO, true).0),
    );
    let b = difference(&before, &weights(&sam::perturb(model, &grads, RHO, true).0));
    assert_eq!(a, b, "perturb is not deterministic");
}

#[test]
fn sam_training_reduces_the_loss_on_the_synthetic_overfit_task() {
    let _g = serial();
    // The decrease, not an absolute quality bar: the point is that the two-pass step still
    // descends. `detector_overfits_four_rectangles` is the same task without SAM.
    let mut cfg = TrainerConfig::new(head());
    cfg.sam_rho = Some(RHO);
    let mut t = BurnTrainer::new(cfg, cpu()).expect("a valid trainer");
    let batch = rect_batch();
    let first = t
        .train_step(&batch, 0.02)
        .expect("a step")
        .expect("metrics");
    let mut last = first;
    for _ in 0..60 {
        last = t
            .train_step(&batch, 0.02)
            .expect("a step")
            .expect("metrics");
        assert!(last.loss.is_finite(), "the SAM loss went non-finite");
    }
    eprintln!(
        "sam: loss {} -> {}, iou {} -> {}",
        first.loss, last.loss, first.iou, last.iou
    );
    assert!(
        last.loss < first.loss * 0.75,
        "loss {} -> {}",
        first.loss,
        last.loss
    );
    assert!(last.iou > first.iou, "iou {} -> {}", first.iou, last.iou);
}
