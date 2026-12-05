use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::iou::iou_loss;
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig, detection_loss};
use mocap_data::rng::Rng;
use mocap_data::{Batch, DataError, Dataset, Example, MemoryStore, ObjectStore, TensorF32};
use mocap_train::backend::TrainBackend;
use mocap_train::fit::{FitConfig, fit};
use mocap_train::loss::{IouKind, IouLoss};
use mocap_vision::config::HeadConfig;

/// Small head: 5x5 deepest map, so 160x160 inputs.
fn head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

const SIZE: usize = 160;

/// Burn's RNG seed is global to the device, so tests that seed and initialise models must not
/// interleave across threads (it made the loss-decrease assertions flaky).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cpu() -> Device {
    Device::flex()
}

fn images(n: usize, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    TensorF32::new(
        vec![n, 3, SIZE, SIZE],
        (0..n * 3 * SIZE * SIZE).map(|_| r.next_f32()).collect(),
    )
    .unwrap()
}

fn batch(n: usize, seed: u64) -> Batch {
    let mut boxes = vec![0.0f32; n * 3 * 4];
    for i in 0..n {
        boxes[i * 12..i * 12 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]); // slot 0 valid, the rest padding
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: images(n, seed),
        boxes: TensorF32::new(vec![n, 3, 4], boxes).unwrap(),
    }
}

#[test]
fn detector_outputs_four_refinements_with_expected_shape() {
    let _guard = serial();
    let model = Detector::new(
        &head(),
        &BackboneSpec::Yolo { depth: 1 },
        BoxParam::CenterSize,
        false,
        &cpu(),
    )
    .unwrap()
    .valid();
    let out = model.forward(to_burn::<4>(&images(2, 1), &cpu()));
    for o in &out {
        assert_eq!(o.dims(), [2, 3, 4]);
    }
}

#[test]
fn tensor_iou_losses_match_the_reference_oracle() {
    let mut r = Rng::new(3);
    let mut random_box = || {
        let (x, y) = (r.range_f32(0.0, 0.5), r.range_f32(0.0, 0.5));
        [x, y, x + r.range_f32(0.1, 0.5), y + r.range_f32(0.1, 0.5)]
    };
    let pred: Vec<[f32; 4]> = (0..16).map(|_| random_box()).collect();
    let target: Vec<[f32; 4]> = (0..16).map(|_| random_box()).collect();
    let flat =
        |v: &[[f32; 4]]| Tensor::<2>::from_data(TensorData::new(v.concat(), [v.len(), 4]), &cpu());

    for kind in [
        IouKind::IoU,
        IouKind::WIoU,
        IouKind::DIoU,
        IouKind::EIoU,
        IouKind::GIoU,
        IouKind::CIoU,
    ] {
        let want = IouLoss::new(kind, None).forward(&pred, &target, false);
        let (loss, iou) = iou_loss(kind, flat(&pred), flat(&target));
        let (loss, iou) = (from_burn(loss), from_burn(iou));
        for (i, (wl, wi)) in want.iter().enumerate() {
            assert!(
                (loss.data()[i] - wl).abs() < 1e-4,
                "{kind:?} loss[{i}]: {} vs {wl}",
                loss.data()[i]
            );
            assert!(
                (iou.data()[i] - wi).abs() < 1e-4,
                "{kind:?} 1-iou[{i}]: {} vs {wi}",
                iou.data()[i]
            );
        }
    }
}

#[test]
fn loss_ignores_padding_and_skips_all_padding_batches() {
    let preds = [(); 4].map(|_| {
        Tensor::<3>::from_data(
            TensorData::new([0.1f32, 0.1, 0.5, 0.5].repeat(3), [1, 3, 4]),
            &cpu(),
        )
    });
    let padded = Tensor::<3>::from_data(
        TensorData::new(
            vec![0.2f32, 0.2, 0.6, 0.6, 0., 0., 0., 0., 0., 0., 0., 0.],
            [1, 3, 4],
        ),
        &cpu(),
    );
    let (loss, iou, n) = detection_loss(&preds, padded, IouKind::EIoU).expect("one valid target");
    assert_eq!(n, 1);
    assert!(loss.into_scalar::<f32>().is_finite() && (0.0..1.0).contains(&iou));

    let empty = Tensor::<3>::zeros([1, 3, 4], &cpu());
    assert!(detection_loss(&preds, empty, IouKind::EIoU).is_none());
}

#[test]
fn degenerate_predictions_are_penalised_not_ignored() {
    let collapsed = [(); 4].map(|_| Tensor::<3>::zeros([1, 1, 4], &cpu()));
    let target = Tensor::<3>::from_data(
        TensorData::new(vec![0.2f32, 0.2, 0.6, 0.6], [1, 1, 4]),
        &cpu(),
    );
    let (loss, _, _) = detection_loss(&collapsed, target, IouKind::EIoU).unwrap();
    assert!(
        loss.into_scalar::<f32>() > 0.5,
        "a collapsed box must not escape the loss"
    );
}

#[test]
fn training_reduces_loss_on_a_fixed_batch() {
    let _guard = serial();
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).unwrap();
    let b = batch(4, 7);
    let first = t.train_step(&b, 0.01).unwrap().unwrap();
    let mut last = first;
    for _ in 0..25 {
        last = t.train_step(&b, 0.01).unwrap().unwrap();
        assert!(last.loss.is_finite());
    }
    assert!(
        last.loss < first.loss * 0.8,
        "loss {} -> {}",
        first.loss,
        last.loss
    );
}

#[test]
fn state_roundtrip_reproduces_predictions() {
    let _guard = serial();
    let mut a = BurnTrainer::new(TrainerConfig::new(head()), cpu()).unwrap();
    let b = batch(2, 5);
    a.train_step(&b, 0.01).unwrap();
    let state = a.save_state().unwrap();

    let mut cfg = TrainerConfig::new(head());
    cfg.seed = 99; // different init, state must overwrite it
    let mut c = BurnTrainer::new(cfg, cpu()).unwrap();
    c.load_state(&state).unwrap();

    let x = images(2, 11);
    assert_eq!(a.predict(&x).unwrap(), c.predict(&x).unwrap());
    // optimizer state travels too: the next step is identical
    let (sa, sc) = (
        a.train_step(&b, 0.01).unwrap().unwrap(),
        c.train_step(&b, 0.01).unwrap().unwrap(),
    );
    assert!(
        (sa.loss - sc.loss).abs() < 1e-6,
        "{} vs {}",
        sa.loss,
        sc.loss
    );
    assert!(c.load_state(&state[..4]).is_err());
}

struct Synthetic(usize);
impl Dataset for Synthetic {
    type Item = Example;
    fn len(&self) -> usize {
        self.0
    }
    fn get(&self, i: usize) -> Result<Example, DataError> {
        let mut r = Rng::from_parts(&[5, i as u64]);
        let d = |r: &mut Rng| r.range_f32(-0.02, 0.02);
        let b = [
            0.2 + d(&mut r),
            0.25 + d(&mut r),
            0.6 + d(&mut r),
            0.7 + d(&mut r),
        ];
        Ok(Example {
            id: i.to_string(),
            image: TensorF32::new(vec![3, SIZE, SIZE], images(1, i as u64).into_data())?,
            boxes: TensorF32::new(vec![3, 4], [b.to_vec(), vec![0.0; 8]].concat())?,
        })
    }
}

#[test]
fn fit_loop_runs_end_to_end_on_the_burn_backend() {
    let _guard = serial();
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).unwrap();
    let store = MemoryStore::new();
    let cfg = FitConfig {
        epochs: 3,
        batch_size: 4,
        num_workers: 1,
        lr: 0.01,
        lr_min: 0.001,
        run_prefix: "burn".into(),
        ..FitConfig::default()
    };
    let r = fit(&mut t, &Synthetic(8), &Synthetic(4), &store, &cfg).unwrap();
    assert_eq!(r.history.len(), 3);
    assert!(
        r.history
            .iter()
            .all(|e| e.train_loss.is_finite() && e.val_loss.is_finite())
    );
    assert!(
        r.history[2].train_loss < r.history[0].train_loss,
        "{:?}",
        r.history
    );
    assert!(store.get("burn/best.ckpt").is_ok() && store.get("burn/last.ckpt").is_ok());
}

#[test]
fn eval_mode_matches_train_mode_once_batchnorm_statistics_converge() {
    let _guard = serial();
    // With lr = 0 the weights are frozen; repeated train-mode passes only move the BatchNorm
    // running statistics towards the batch statistics. Eval-mode loss must then approach the
    // train-mode loss. A large gap would mean the eval path is broken, not merely immature.
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).unwrap();
    let b = batch(4, 21);
    let train_loss = t.train_step(&b, 0.0).unwrap().unwrap().loss;
    let immature = t.eval_step(&b).unwrap().unwrap().loss;
    for _ in 0..120 {
        t.train_step(&b, 0.0).unwrap();
    }
    let converged = t.eval_step(&b).unwrap().unwrap().loss;
    println!("train {train_loss}  eval immature {immature}  eval converged {converged}");
    assert!(
        (converged - train_loss).abs() < 0.1 * train_loss.abs().max(1.0),
        "train {train_loss} vs converged eval {converged}"
    );
}

/// Images with a bright rectangle at the target box: a detector that can localise must overfit
/// four of them.
fn rect_batch() -> Batch {
    let boxes = [
        [0.10f32, 0.15, 0.50, 0.60],
        [0.40, 0.30, 0.85, 0.80],
        [0.20, 0.50, 0.60, 0.90],
        [0.55, 0.10, 0.90, 0.45],
    ];
    let mut r = Rng::new(11);
    let mut img = Vec::new();
    let mut tgt = Vec::new();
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
    }
}

#[test]
fn detector_overfits_four_rectangles() {
    let _guard = serial();
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).unwrap();
    let b = rect_batch();
    let mut last = t.train_step(&b, 0.02).unwrap().unwrap();
    let first = last;
    for _ in 0..400 {
        last = t.train_step(&b, 0.02).unwrap().unwrap();
    }
    eprintln!(
        "loss {} -> {}, iou {} -> {}",
        first.loss, last.loss, first.iou, last.iou
    );
    assert!(last.iou > 0.5, "iou {} -> {}", first.iou, last.iou);
}

#[test]
fn sam_perturbation_has_radius_rho_and_restore_is_exact() {
    use burn::module::{Module, ModuleVisitor, Param};
    use burn::nn::{Linear, LinearConfig};
    use burn::optim::GradientsParams;
    use mocap_burn::sam;

    #[derive(Default)]
    struct Collect(Vec<f32>);
    impl ModuleVisitor for Collect {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            self.0
                .extend(p.val().into_data().try_into_vec::<f32>().unwrap());
        }
    }
    fn params(m: &Linear) -> Vec<f32> {
        let mut c = Collect::default();
        m.visit(&mut c);
        c.0
    }

    let _guard = serial();
    let device = cpu().autodiff();
    let model = LinearConfig::new(4, 3).init(&device);
    let before = params(&model);
    let x = Tensor::<2>::from_data(
        TensorData::new((0..8).map(|v| v as f32 * 0.3 - 1.0).collect(), [2, 4]),
        &device,
    );
    let grads =
        GradientsParams::from_grads(model.forward(x).powi_scalar(2).sum().backward(), &model);
    let (perturbed, delta) = sam::perturb(model, &grads, 0.05, false);
    let moved = params(&perturbed);
    let radius = before
        .iter()
        .zip(&moved)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!((radius - 0.05).abs() < 1e-5, "radius {radius}");
    let restored = params(&sam::restore(perturbed, delta));
    for (a, b) in before.iter().zip(&restored) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn sam_training_step_runs_and_reduces_loss() {
    let _guard = serial();
    let mut cfg = TrainerConfig::new(head());
    cfg.sam_rho = Some(0.05);
    let mut t = BurnTrainer::new(cfg, cpu()).unwrap();
    let b = batch(4, 7);
    let first = t.train_step(&b, 0.01).unwrap().unwrap();
    let mut last = first;
    for _ in 0..25 {
        last = t.train_step(&b, 0.01).unwrap().unwrap();
        assert!(last.loss.is_finite());
    }
    assert!(
        last.loss < first.loss * 0.9,
        "loss {} -> {}",
        first.loss,
        last.loss
    );
}
