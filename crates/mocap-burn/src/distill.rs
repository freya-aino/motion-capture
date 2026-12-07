//! Distillation losses: the student side of `mocap_train::distill`'s seam.
//!
//! `mocap-train` owns the loop ([`mocap_train::distill::distill`]) and hands the student one
//! [`TeacherOutput`] per batch; what to do with it is this crate's business. Two terms:
//!
//! * **Soft targets.** The teacher's final-stage boxes `[N, M, 4]` are box coordinates in the
//!   same normalised, slot-ordered space as the hard targets, so the soft-target loss is
//!   [`crate::trainer::detection_loss`] again with the teacher's boxes in place of the
//!   ground truth — the *same* slot-aligned pairing and the same degenerate-row masking. It
//!   reuses that pairing rather than growing its own: the pairing is a property of the
//!   detector's output layout, not of where the target came from, and a teacher box that is
//!   degenerate is exactly as unusable as a padding target. It also makes the two terms the
//!   same quantity in the same units, which is what lets them be mixed at all.
//!
//!   There is no temperature. Temperature flattens a *distribution*, and these soft targets
//!   are four regressed coordinates, not class logits; the detector has no classification
//!   output yet (one class, `BURN-5`'s heads would add more). When it does, temperature
//!   belongs on those logits and nowhere else.
//!
//! * **Feature matching.** Mean squared difference between the student's backbone maps
//!   (strides 8, 16, 32, the three maps the head consumes) and the teacher's, averaged within
//!   each map and then across maps so one large map does not dominate.
//!
//! **Shape mismatch is refused, not papered over.** A Transfer teacher and a smaller Live
//! student generally do *not* have matching map widths, and the three ways out — project the
//! student's map with a learned 1x1, match only the maps that happen to agree, or refuse —
//! are a modelling decision, not an implementation detail. This crate refuses: a map count
//! that is neither zero nor the student's, any map whose shape differs, and teacher boxes whose
//! slot layout is not the student's, are all a [`Mismatch`] error naming both shapes. A projection is the right answer eventually, but it
//! adds parameters that have to be configured, initialised, trained and exported, and there
//! is no Live student to configure them for yet (`BURN-5`, `VIS-7`); silently matching the
//! subset that agrees would make a typo in a config look like a working run. The loop treats
//! a training-step failure as fatal, so a mismatch stops the run on its first batch.
//!
//! The mixing rule is [`teacher_share`]: `teacher_weight` is *relative*, so the hard and soft
//! terms form a convex combination `(1 - w) * hard + w * soft` with `w = tw / (1 + tw)`. The
//! total loss therefore keeps the scale of a plain [`crate::trainer::detection_loss`]
//! whatever the weight is, and one learning rate works across weights; `tw = 0` is exactly
//! [`TrainBackend::train_step`](mocap_train::backend::TrainBackend::train_step) and
//! `tw -> infinity` is soft targets alone. The feature term is auxiliary and is added at
//! `w * feature_match_scale` rather than inside the convex part, so turning feature matching on
//! does not quietly shrink the soft-target term.

use crate::convert::to_burn;
use crate::model::Detector;
use crate::trainer::{BurnError, BurnTrainer, TrainerConfig, detection_loss};
use burn::optim::GradientsParams;
use burn::prelude::*;
use mocap_data::{Batch, TensorF32};
use mocap_nn::sam;
use mocap_train::backend::StepMetrics;
use mocap_train::distill::{DistillBackend, Teacher, TeacherOutput};

/// Why a teacher's output could not be matched against this student's. Refusing is the
/// decision; see the module docs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Mismatch {
    #[error("teacher offers {teacher} feature maps, the student has {student}")]
    FeatureCount { teacher: usize, student: usize },
    #[error("teacher feature map {index} has shape {teacher:?}, the student's has {student:?}")]
    FeatureShape {
        index: usize,
        teacher: Vec<usize>,
        student: Vec<usize>,
    },
    #[error("teacher boxes have shape {teacher:?}, the student predicts {student:?}")]
    Boxes {
        teacher: Vec<usize>,
        student: Vec<usize>,
    },
}

/// The teacher's share of the convex hard/soft mix for a relative `teacher_weight`.
///
/// `0 -> 0` (hard targets only, exactly a plain training step), `1 -> 0.5` (equal halves),
/// `+infinity -> 1` (soft targets only). A negative or NaN weight reads as 0: no teacher.
pub fn teacher_share(teacher_weight: f32) -> f32 {
    let w = teacher_weight.max(0.0);
    if w.is_finite() { w / (1.0 + w) } else { 1.0 }
}

/// Mean squared difference between the student's feature maps and the teacher's, averaged
/// within each map and then across maps.
///
/// `None` when the teacher offers no maps (a soft-target-only teacher, e.g.
/// [`mocap_train::distill::BoxTeacher`]). A map count or shape that does not agree with the
/// student's is refused.
pub fn feature_match_loss(
    student: &[Tensor<4>],
    teacher: &[TensorF32],
) -> Result<Option<Tensor<1>>, Mismatch> {
    if teacher.is_empty() {
        return Ok(None);
    }
    if teacher.len() != student.len() {
        return Err(Mismatch::FeatureCount {
            teacher: teacher.len(),
            student: student.len(),
        });
    }
    let mut total = None::<Tensor<1>>;
    for (index, (s, t)) in student.iter().zip(teacher).enumerate() {
        if t.shape() != s.dims() {
            return Err(Mismatch::FeatureShape {
                index,
                teacher: t.shape().to_vec(),
                student: s.dims().to_vec(),
            });
        }
        let t = to_burn::<4>(t, &s.device());
        let term = (s.clone() - t).powi_scalar(2).mean();
        total = Some(match total {
            Some(acc) => acc + term,
            None => term,
        });
    }
    Ok(total.map(|t| t / student.len() as f32))
}

/// One distillation loss over an already-converted batch: the mixed box terms plus the
/// feature term. `None` when neither the hard nor the soft targets hold a usable box.
///
/// Returns `(loss, IoU of the final stage, boxes the IoU was measured over)`; the metrics come
/// from the hard targets when there are any, so a distillation run's `train_iou` means the
/// same thing as a plain run's, and from the soft targets otherwise.
fn distill_loss(
    model: &Detector,
    images: Tensor<4>,
    hard: Tensor<3>,
    soft: Tensor<3>,
    features: &[TensorF32],
    share: f32,
    cfg: &TrainerConfig,
) -> Result<Option<(Tensor<1>, f32, usize)>, Mismatch> {
    let (preds, maps) = model.forward_with_features(images);
    if soft.dims() != preds[3].dims() {
        return Err(Mismatch::Boxes {
            teacher: soft.dims().to_vec(),
            student: preds[3].dims().to_vec(),
        });
    }
    let feature = feature_match_loss(&maps, features)?;

    let hard = detection_loss(&preds, hard, cfg.loss);
    let soft = detection_loss(&preds, soft, cfg.loss);
    // A side with no usable box forfeits its whole share to the other: a batch of pure padding
    // still learns from the teacher, and a teacher whose every box is degenerate still learns
    // the hard targets. A share of exactly zero is the exception — it means *no teacher*, so a
    // batch with no hard target has nothing to learn from rather than a soft-only step.
    let (hw, sw) = match (hard.is_some(), soft.is_some()) {
        (true, true) => (1.0 - share, share),
        (false, true) if share > 0.0 => (0.0, 1.0),
        (true, false) => (1.0, 0.0),
        _ => return Ok(None),
    };
    let mut total = None::<Tensor<1>>;
    let mut add = |t: Tensor<1>| {
        total = Some(match total.take() {
            Some(acc) => acc + t,
            None => t,
        })
    };
    let metrics = match (&hard, &soft) {
        (Some((_, iou, n)), _) => (*iou, *n),
        (None, Some((_, iou, n))) => (*iou, *n),
        (None, None) => unreachable!("the empty case returned above"),
    };
    if let Some((loss, _, _)) = hard {
        add(loss * hw);
    }
    if let Some((loss, _, _)) = soft {
        add(loss * (sw * cfg.soft_target_scale));
    }
    if let Some(loss) = feature {
        add(loss * (share * cfg.feature_match_scale));
    }
    Ok(total.map(|t| (t, metrics.0, metrics.1)))
}

/// A trainer as a teacher: eval-mode final-stage boxes and the three backbone maps.
///
/// Eval mode for the same reason `BurnTrainer::save_state` records `valid()`: a teacher is
/// evaluated, never trained, and its BatchNorm statistics must not move while it teaches.
impl Teacher for BurnTrainer {
    type Error = BurnError;

    fn teach(&mut self, batch: &Batch) -> Result<TeacherOutput, BurnError> {
        Ok(self.teach_batch(&batch.images))
    }
}

impl DistillBackend for BurnTrainer {
    fn distill_step(
        &mut self,
        batch: &Batch,
        teacher: &TeacherOutput,
        lr: f32,
        teacher_weight: f32,
    ) -> Result<Option<StepMetrics>, BurnError> {
        let share = teacher_share(teacher_weight);
        let (device, cfg) = (self.device.clone(), self.cfg.clone());
        let model = self
            .model
            .take()
            .expect("model is always present between steps");
        let images = to_burn::<4>(&batch.images, &device);
        let hard = to_burn::<3>(&batch.boxes, &device);
        let soft = to_burn::<3>(&teacher.boxes, &device);
        let terms = |model: &Detector| {
            distill_loss(
                model,
                images.clone(),
                hard.clone(),
                soft.clone(),
                &teacher.features,
                share,
                &cfg,
            )
        };
        let found = match terms(&model) {
            Ok(found) => found,
            Err(e) => {
                // Put the model back: a mismatch is the caller's configuration, not a
                // half-finished step.
                self.model = Some(model);
                return Err(BurnError::Distill(e));
            }
        };
        let Some((loss, iou, n)) = found else {
            self.model = Some(model);
            return Ok(None);
        };
        let loss_value = loss.clone().into_scalar::<f32>();
        let mut grads = GradientsParams::from_grads(loss.backward(), &model);
        let mut model = model;
        if let Some(rho) = cfg.sam_rho {
            let (perturbed, delta) = sam::perturb(model, &grads, rho, cfg.sam_adaptive);
            let (loss2, _, _) = terms(&perturbed)
                .expect("shapes already agreed")
                .expect("the batch already has usable targets");
            grads = GradientsParams::from_grads(loss2.backward(), &perturbed);
            model = sam::restore(perturbed, delta);
        }
        self.model = Some(self.optim.step(lr as f64, model, grads));
        Ok(Some(StepMetrics {
            loss: loss_value,
            iou,
            samples: n,
        }))
    }
}
