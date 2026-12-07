//! Distillation losses: the soft-target and feature-matching terms, the mixing rule, the
//! refusal on a shape mismatch, and the zero self-gap.
//!
//! Both sides of every test here are this crate's own detector on synthetic batches. No
//! teacher is a real Transfer model and no batch is real data; what is asserted is that the
//! terms move the student towards whatever teacher it is given.

use burn::prelude::*;
use mocap_burn::convert::to_burn;
use mocap_burn::distill::{Mismatch, feature_match_loss, teacher_share};
use mocap_burn::trainer::{BurnError, BurnTrainer, TrainerConfig, detection_loss};
use mocap_data::rng::Rng;
use mocap_data::{Batch, DataError, Dataset, Example, MemoryStore, TensorF32};
use mocap_train::backend::TrainBackend;
use mocap_train::distill::{DistillBackend, DistillConfig, Teacher, TeacherOutput, distill};
use mocap_train::fit::FitConfig;
use mocap_train::gap::{GapConfig, live_gap};
use mocap_train::loss::IouKind;
use mocap_vision::config::HeadConfig;

/// Small head: 5x5 deepest map, so 160x160 inputs. Same shape as `tests/backend.rs`.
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

/// Burn's RNG seed is global to the device (see `tests/backend.rs`).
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
        boxes[i * 12..i * 12 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: images(n, seed),
        boxes: TensorF32::new(vec![n, 3, 4], boxes).unwrap(),
        keypoints: None,
    }
}

fn trainer(seed: u64) -> BurnTrainer {
    let mut cfg = TrainerConfig::new(head());
    cfg.seed = seed;
    BurnTrainer::new(cfg, cpu()).unwrap()
}

/// A teacher moved away from its initialisation, so agreeing with it means something, and a
/// fresh student with only one of the two teacher terms switched on.
fn pair(
    soft_target_scale: f32,
    feature_match_scale: f32,
    seed: u64,
) -> (BurnTrainer, Batch, TeacherOutput) {
    let mut teacher = trainer(1);
    let b = batch(2, seed);
    for _ in 0..10 {
        teacher.train_step(&b, 0.02).unwrap();
    }
    let out = teacher.teach(&b).unwrap();
    let mut cfg = TrainerConfig::new(head());
    cfg.seed = 2;
    cfg.soft_target_scale = soft_target_scale;
    cfg.feature_match_scale = feature_match_scale;
    (BurnTrainer::new(cfg, cpu()).unwrap(), b, out)
}

/// The student's disagreement with its teacher over a short run, as the mean of the first and
/// the last five steps. With a single term switched on and a teacher share of ~1 the step loss
/// *is* that disagreement: nothing else contributes to it.
///
/// Measured in training mode, deliberately. The eval path reads BatchNorm *running*
/// statistics, which over a few dozen passes are still converging towards the batch (the
/// 120-pass warm-up in `tests/backend.rs`), and that convergence moves an eval-mode
/// disagreement by more than thirty distillation steps do at any learning rate — it rises even
/// at lr 0.001, where the weights barely move. A measure dominated by immature statistics
/// would say nothing about the losses.
fn disagreement_over_a_short_run(
    student: &mut BurnTrainer,
    b: &Batch,
    out: &TeacherOutput,
    lr: f32,
) -> (f32, f32) {
    let mut losses = Vec::new();
    for _ in 0..30 {
        losses.push(student.distill_step(b, out, lr, 1e6).unwrap().unwrap().loss);
    }
    let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
    (mean(&losses[..5]), mean(&losses[25..]))
}

#[test]
fn the_mixing_rule_is_a_convex_share_of_the_relative_weight() {
    assert_eq!(teacher_share(0.0), 0.0);
    assert_eq!(teacher_share(1.0), 0.5);
    assert_eq!(teacher_share(3.0), 0.75);
    assert_eq!(teacher_share(f32::INFINITY), 1.0);
    // A weight that makes no sense is read as "no teacher" rather than scaling the loss by it.
    assert_eq!(teacher_share(-1.0), 0.0);
    assert_eq!(teacher_share(f32::NAN), 0.0);
}

#[test]
fn both_teacher_terms_vanish_against_an_identical_teacher() {
    let _guard = serial();
    let mut t = trainer(3);
    let b = batch(2, 31);
    t.train_step(&b, 0.01).unwrap();

    // Teacher and student are the same module read through the same (eval) path, so the
    // teacher's soft targets and maps are the student's own.
    let teacher = t.teach_batch(&b.images);
    let inner = cpu();
    let (preds, maps) = t
        .detector()
        .valid()
        .forward_with_features(to_burn::<4>(&b.images, &inner));
    let soft = to_burn::<3>(&teacher.boxes, &inner);

    // The feature term vanishes exactly.
    let feature = feature_match_loss(&maps, &teacher.features)
        .unwrap()
        .expect("the teacher offers three maps");
    assert_eq!(feature.into_scalar::<f32>(), 0.0);
    // A boxes-only teacher has no maps, and then there is no feature term at all.
    assert!(feature_match_loss(&maps, &[]).unwrap().is_none());

    // The soft term vanishes exactly where the teacher's output and the student's are the same
    // tensor: the final refinement stage.
    let (zero, iou, n) = detection_loss(
        &[(); 4].map(|_| preds[3].clone()),
        soft.clone(),
        IouKind::EIoU,
    )
    .expect("the teacher's own boxes are valid boxes");
    assert_eq!(zero.into_scalar::<f32>(), 0.0);
    assert_eq!(iou, 1.0);
    assert_eq!(n, preds[3].dims()[0] * preds[3].dims()[1]);

    // Over the real four stages it does not, and must not: soft targets go through the same
    // residual supervision as hard ones, so the three coarser stages are pulled towards the
    // teacher's final answer exactly as they are pulled towards a ground-truth box. The
    // final-stage agreement is still exact, which is what the Live gap measures.
    let (all, iou, _) = detection_loss(&preds, soft, IouKind::EIoU).unwrap();
    assert!(all.into_scalar::<f32>() > 0.0);
    assert_eq!(iou, 1.0);
}

#[test]
fn soft_targets_reduce_the_student_s_disagreement_with_its_teacher() {
    let _guard = serial();
    // Soft targets alone, and a relative weight of 1e6 is a share of ~1: the hard targets are
    // out of the way.
    let (mut student, b, out) = pair(1.0, 0.0, 41);
    let (before, after) = disagreement_over_a_short_run(&mut student, &b, &out, 0.02);
    eprintln!("soft-target disagreement {before} -> {after}");
    assert!(after < before, "disagreement {before} -> {after}");
}

#[test]
fn feature_matching_reduces_the_student_s_disagreement_with_its_teacher() {
    let _guard = serial();
    let (mut student, b, out) = pair(0.0, 1.0, 51); // feature matching alone
    let (before, after) = disagreement_over_a_short_run(&mut student, &b, &out, 0.02);
    eprintln!("feature-match disagreement {before} -> {after}");
    assert!(after < before, "disagreement {before} -> {after}");
}

#[test]
fn a_shape_mismatch_is_refused_and_leaves_the_student_usable() {
    let _guard = serial();
    let mut student = trainer(4);
    let b = batch(1, 61);
    let good = student.teach_batch(&b.images);

    // Fewer maps than the student has: refused rather than matched pairwise as far as it goes.
    let err = student
        .distill_step(
            &b,
            &TeacherOutput {
                boxes: good.boxes.clone(),
                features: vec![good.features[0].clone()],
            },
            0.01,
            1.0,
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            BurnError::Distill(Mismatch::FeatureCount {
                teacher: 1,
                student: 3
            })
        ),
        "{err:?}"
    );

    // Right number of maps, wrong shapes: refused, naming which map and both shapes.
    let wrong: Vec<TensorF32> = good
        .features
        .iter()
        .map(|f| {
            let mut s = f.shape().to_vec();
            s[1] += 1;
            TensorF32::zeros(s)
        })
        .collect();
    let err = student
        .distill_step(
            &b,
            &TeacherOutput {
                boxes: good.boxes.clone(),
                features: wrong,
            },
            0.01,
            1.0,
        )
        .unwrap_err();
    match &err {
        BurnError::Distill(Mismatch::FeatureShape {
            index,
            teacher,
            student,
        }) => {
            assert_eq!(*index, 0);
            assert_eq!(teacher[1], student[1] + 1);
        }
        other => panic!("{other:?}"),
    }
    assert!(
        err.to_string().contains("feature map 0"),
        "{}",
        err.to_string()
    );

    // Soft targets in the wrong slot layout are refused for the same reason, before anything
    // is broadcast into agreement.
    let err = student
        .distill_step(
            &b,
            &TeacherOutput::boxes_only(TensorF32::zeros(vec![1, 5, 4])),
            0.01,
            1.0,
        )
        .unwrap_err();
    assert!(
        matches!(err, BurnError::Distill(Mismatch::Boxes { .. })),
        "{err:?}"
    );

    // Three refusals, no half-finished step: the student still trains.
    assert!(student.train_step(&b, 0.01).unwrap().is_some());
    assert!(
        student
            .distill_step(&b, &good, 0.01, 1.0)
            .unwrap()
            .is_some()
    );
}

#[test]
fn a_teacher_weight_of_zero_is_a_plain_training_step() {
    let _guard = serial();
    let mut a = trainer(5);
    let b = batch(2, 71);
    let teacher = TeacherOutput {
        // Nonsense soft targets and maps, which a share of 0 must ignore completely.
        boxes: TensorF32::zeros(vec![2, 3, 4]),
        features: a
            .teach_batch(&b.images)
            .features
            .iter()
            .map(|f| TensorF32::zeros(f.shape().to_vec()))
            .collect(),
    };
    let start = a.save_state().unwrap();
    let plain = a.train_step(&b, 0.01).unwrap().unwrap();

    let mut c = trainer(9);
    c.load_state(&start).unwrap();
    let distilled = c.distill_step(&b, &teacher, 0.01, 0.0).unwrap().unwrap();
    assert_eq!(plain.loss, distilled.loss);
    assert_eq!(plain.iou, distilled.iou);
    assert_eq!(plain.samples, distilled.samples);
    let x = images(1, 73);
    assert_eq!(a.predict(&x).unwrap(), c.predict(&x).unwrap());

    // ... and with no teacher *and* no hard target there is nothing to learn from, where a
    // share above zero would still learn the teacher's boxes.
    let padding = Batch {
        boxes: TensorF32::zeros(vec![2, 3, 4]),
        ..batch(2, 71)
    };
    let real = c.teach_batch(&padding.images);
    assert!(
        c.distill_step(&padding, &real, 0.01, 0.0)
            .unwrap()
            .is_none()
    );
    assert!(
        c.distill_step(&padding, &real, 0.01, 1.0)
            .unwrap()
            .is_some()
    );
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
            keypoints: None,
        })
    }
}

#[test]
fn a_student_distilled_from_its_own_architecture_has_no_gap_against_itself() {
    let _guard = serial();
    let mut student = trainer(6);
    // The teacher is the same architecture carrying the same weights: distillation through the
    // real losses, not a stub, and the property the loop asserts for a trivial teacher.
    let mut teacher = trainer(7);
    teacher.load_state(&student.save_state().unwrap()).unwrap();

    let cfg = DistillConfig {
        fit: FitConfig {
            epochs: 2,
            batch_size: 2,
            num_workers: 1,
            lr: 0.01,
            lr_min: 0.01,
            run_prefix: "selfdistil".into(),
            ..FitConfig::default()
        },
        teacher_weight: 1.0,
    };
    let store = MemoryStore::new();
    let report = distill(
        &mut student,
        &mut teacher,
        &Synthetic(4),
        &Synthetic(2),
        &store,
        &cfg,
    )
    .unwrap();
    assert_eq!(report.history.len(), 2);
    assert!(
        report
            .history
            .iter()
            .all(|r| r.train_loss.is_finite() && r.val_loss.is_finite()),
        "{:?}",
        report.history
    );

    // The gap of the trained student against a teacher holding its own final state is zero in
    // every metric and agreement is exactly 1.0 — no tolerance, no threshold.
    let mut mirror = trainer(8);
    mirror.load_state(&student.save_state().unwrap()).unwrap();
    let gap = live_gap(
        &mut student,
        &mut mirror,
        &Synthetic(4),
        &GapConfig {
            batch_size: 2,
            num_workers: 1,
            ..GapConfig::default()
        },
    )
    .unwrap();
    eprintln!("self gap {:?}", gap.gap());
    assert!(gap.gap().is_zero(), "{:?}", gap.gap());
    assert_eq!(gap.agreement.values(), [1.0; 4]);
    assert_eq!(gap.student_failures, 0);
}
