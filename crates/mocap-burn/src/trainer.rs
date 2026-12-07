//! [`TrainBackend`] implementation on Burn.
//!
//! Loss (port of `BBoxTrainingModule.compute_loss`, with documented deviations):
//! * All four refinement outputs are supervised, as in the legacy code.
//! * The legacy code compared every predicted row with **all** target rows (broadcasting a
//!   row against the whole target tensor). Targets are slot-ordered, so this port pairs slot `i`
//!   with slot `i`.
//! * Padding slots (target without positive width/height) are ignored. Rows whose *prediction*
//!   is degenerate or inverted are not dropped (the legacy code dropped them, which lets a model
//!   escape the loss by collapsing boxes); they receive an L1 penalty towards the target
//!   instead, which also gives a usable gradient while predictions are far from valid boxes.
//! * Shapes stay static (masking instead of boolean indexing), which suits GPU backends.

use crate::convert::{from_burn, to_burn};
use crate::fold::{Calibration, FoldedWeights};
use crate::iou::iou_loss;
use crate::model::{BackboneSpec, BoxParam, Detector};
use crate::sam;
use burn::module::Module;
use burn::optim::{
    GradientsParams, ModuleOptimizer, SgdConfig, decay::WeightDecayConfig, momentum::MomentumConfig,
};
use burn::prelude::*;
use burn::store::ModuleRecord;
use mocap_data::{Batch, TensorF32};
use mocap_train::backend::{StepMetrics, TrainBackend};
use mocap_train::loss::IouKind;
use mocap_vision::config::HeadConfig;

/// Minimum width and height (normalised units) for a box to count as a real box.
const MIN_SIDE: f32 = 1e-4;

#[derive(Debug, thiserror::Error)]
pub enum BurnError {
    #[error("state error: {0}")]
    State(String),
    /// A teacher's output does not fit this student. Refusing is `distill`'s decision, not an
    /// oversight; see [`crate::distill`].
    #[error("distillation: {0}")]
    Distill(#[from] crate::distill::Mismatch),
}

#[derive(Clone, Debug)]
pub struct TrainerConfig {
    pub head: HeadConfig,
    pub backbone: BackboneSpec,
    /// Train only the head (backbone outputs are detached).
    pub freeze_backbone: bool,
    pub box_param: BoxParam,
    pub loss: IouKind,
    /// SAM neighbourhood radius; `None` trains with plain SGD.
    pub sam_rho: Option<f32>,
    /// Adaptive (scale-invariant) SAM, as in the legacy `adaptive=True`.
    pub sam_adaptive: bool,
    pub momentum: f64,
    pub weight_decay: f64,
    pub seed: u64,
    /// Scale of the soft-target term inside the teacher's share of a distillation loss
    /// ([`crate::distill`]); 0 trains on hard targets and feature matching alone.
    pub soft_target_scale: f32,
    /// Scale of the feature-matching term, which is added at `teacher_share * this` beside the
    /// convex hard/soft mix; 0 turns feature matching off and ignores the teacher's maps.
    pub feature_match_scale: f32,
}

impl TrainerConfig {
    /// Legacy recipe values (`IOU_LOSS_TYPE = "EIoU"`, momentum 0.9, decay 5e-4).
    pub fn new(head: HeadConfig) -> TrainerConfig {
        TrainerConfig {
            head,
            backbone: BackboneSpec::Yolo { depth: 1 },
            freeze_backbone: false,
            box_param: BoxParam::default(),
            loss: IouKind::EIoU,
            sam_rho: None,
            sam_adaptive: true,
            momentum: 0.9,
            weight_decay: 5e-4,
            seed: 0,
            soft_target_scale: 1.0,
            feature_match_scale: 1.0,
        }
    }
}

pub struct BurnTrainer {
    pub(crate) model: Option<Detector>,
    pub(crate) optim: ModuleOptimizer,
    /// Autodiff-enabled device used for training steps.
    pub(crate) device: Device,
    pub(crate) cfg: TrainerConfig,
}

/// Positive width and height. Stricter than the legacy `|area| > eps`, which also accepted
/// inverted boxes (x1 < x0 and y1 < y0 give a positive area) and sent them through the IoU path.
fn is_valid(t: &Tensor<2>) -> Tensor<1, Bool> {
    let w = (t.clone().narrow(1, 2, 1) - t.clone().narrow(1, 0, 1)).squeeze_dim::<1>(1);
    let h = (t.clone().narrow(1, 3, 1) - t.clone().narrow(1, 1, 1)).squeeze_dim::<1>(1);
    w.greater_elem(MIN_SIDE).bool_and(h.greater_elem(MIN_SIDE))
}

/// Returns `(loss, mean IoU of the final stage, number of target boxes)` or `None` when the
/// batch has no valid target box.
pub fn detection_loss(
    preds: &[Tensor<3>; 4],
    targets: Tensor<3>,
    kind: IouKind,
) -> Option<(Tensor<1>, f32, usize)> {
    let t = targets.reshape([-1, 4]);
    let n = t.dims()[0];
    let device = t.device();
    let valid_t = is_valid(&t);
    let count_t = valid_t.clone().float().sum().into_scalar::<f32>() as usize;
    if count_t == 0 {
        return None;
    }
    let vt_f = valid_t.clone().float();
    let row_mask = |m: Tensor<1, Bool>| m.bool_not().unsqueeze_dim::<2>(1).expand([n, 4]);
    let dummy = Tensor::<2>::from_data(
        TensorData::new([0.0f32, 0.0, 1.0, 1.0].repeat(n), [n, 4]),
        &device,
    );
    let t_safe = t
        .clone()
        .mask_where(row_mask(valid_t.clone()), dummy.clone());

    let (mut total, mut last_iou) = (None::<Tensor<1>>, 0.0f32);
    for (stage, pred) in preds.iter().enumerate() {
        let p = pred.clone().reshape([-1, 4]);
        let valid_p = is_valid(&p);
        let both = valid_p.clone().bool_and(valid_t.clone());
        let both_f = both.clone().float();
        let p_safe = p.clone().mask_where(row_mask(both.clone()), dummy.clone());
        let t_pair = t.clone().mask_where(row_mask(both.clone()), dummy.clone());

        let (loss, one_minus_iou) = iou_loss(kind, p_safe, t_pair);
        let iou_part = (loss * both_f.clone()).sum();

        // Degenerate prediction on a real target: pull towards the target with L1.
        let degenerate = (vt_f.clone() * (both_f.clone().neg() + 1.0)).unsqueeze_dim::<2>(1);
        let l1_part = ((p - t_safe.clone()).abs() * degenerate).sum();

        let stage_loss = (iou_part + l1_part) / count_t as f32;
        total = Some(match total {
            Some(acc) => acc + stage_loss,
            None => stage_loss,
        });
        if stage == 3 {
            let n_both = both_f.clone().sum().into_scalar::<f32>();
            last_iou = if n_both > 0.0 {
                let iou = ((one_minus_iou.neg() + 1.0) * both_f)
                    .sum()
                    .into_scalar::<f32>();
                iou / n_both
            } else {
                0.0
            };
        }
    }
    total.map(|t| (t / 4.0, last_iou, count_t))
}

impl BurnTrainer {
    pub fn new(cfg: TrainerConfig, device: Device) -> Result<BurnTrainer, BurnError> {
        let device = device.autodiff();
        device.seed(cfg.seed);
        let model = Detector::new(
            &cfg.head,
            &cfg.backbone,
            cfg.box_param,
            cfg.freeze_backbone,
            &device,
        )
        .map_err(BurnError::State)?;
        let optim = SgdConfig::new()
            .with_momentum(Some(MomentumConfig::new().with_momentum(cfg.momentum)))
            .with_weight_decay(Some(WeightDecayConfig::new(cfg.weight_decay as f32)))
            .init();
        Ok(BurnTrainer {
            model: Some(model),
            optim,
            device,
            cfg,
        })
    }

    fn model(&self) -> &Detector {
        self.model
            .as_ref()
            .expect("model is always present between steps")
    }

    /// The model under training, for inspection: tests read its parameters to assert that a SAM
    /// step leaves no perturbation behind and that BatchNorm statistics really move.
    pub fn detector(&self) -> &Detector {
        self.model()
    }

    /// The inference-weight artefact: re-parameterised, inference-only parameters, which
    /// `mocap-train`'s export envelope carries as its opaque payload.
    ///
    /// Folds `valid()` for the same reason [`BurnTrainer::save_state`] records it: on an
    /// autodiff device BatchNorm running statistics are only materialised there, and folding
    /// reads those statistics. Folding the training module instead bakes the values from
    /// before the last forward pass, silently and with no error to catch — which is what
    /// `folding_the_training_module_bakes_different_numbers` in `tests/fold.rs` pins.
    pub fn export_weights(&self) -> FoldedWeights {
        FoldedWeights::fold(&self.model().valid())
    }

    /// One calibration pass for activation quantisation: `images` through the **folded f32**
    /// model, with every activation site recording what it saw.
    ///
    /// The folded model rather than the training module, because the folded model is what an
    /// int8 artefact runs: its activations are the ones whose ranges the artefact will carry.
    /// (The two agree to one ULP — `a_folded_detector_reproduces_the_unfolded_one` — but
    /// calibrating the model that is not shipped would be measuring the wrong thing on purpose.)
    ///
    /// Which statistic of the pass becomes a scale is [`Calibration::ranges`]'s argument, and
    /// [`FoldedWeights::with_activations`] is what puts the result in the artefact.
    pub fn calibrate(&self, images: &TensorF32) -> Result<Calibration, BurnError> {
        let device = self.device.clone().inner();
        let folded = self
            .export_weights()
            .apply(self.model().valid())
            .map_err(|e| BurnError::State(e.to_string()))?;
        let x = to_burn::<4>(images, &device);
        Ok(Calibration::observe(|| {
            folded.forward(x);
        }))
    }

    /// This trainer's contribution as a *teacher*: the final-stage boxes [`Self::predict`]
    /// returns, plus the backbone's three feature maps for feature matching.
    ///
    /// Eval mode (`valid()`), for the reason [`Self::save_state`] records it: a teacher is
    /// evaluated and never trained, so its BatchNorm statistics must not move while it teaches.
    /// [`Teacher`](mocap_train::distill::Teacher) is implemented on top of this.
    pub fn teach_batch(&self, images: &TensorF32) -> mocap_train::distill::TeacherOutput {
        let device = self.device.clone().inner();
        let (preds, maps) = self
            .model()
            .valid()
            .forward_with_features(to_burn(images, &device));
        mocap_train::distill::TeacherOutput {
            boxes: from_burn(preds[3].clone()),
            features: maps.into_iter().map(from_burn).collect(),
        }
    }

    fn forward_eval(&self, images: &TensorF32) -> [Tensor<3>; 4] {
        let valid = self.model().valid();
        valid.forward(to_burn::<4>(images, &self.device.clone().inner()))
    }
}

impl TrainBackend for BurnTrainer {
    type Error = BurnError;

    fn train_step(&mut self, batch: &Batch, lr: f32) -> Result<Option<StepMetrics>, BurnError> {
        let model = self
            .model
            .take()
            .expect("model is always present between steps");
        let images = to_burn::<4>(&batch.images, &self.device);
        let targets = to_burn::<3>(&batch.boxes, &self.device);
        let preds = model.forward(images.clone());
        let Some((loss, iou, n)) = detection_loss(&preds, targets.clone(), self.cfg.loss) else {
            self.model = Some(model);
            return Ok(None);
        };
        let loss_value = loss.clone().into_scalar::<f32>();
        let mut grads = GradientsParams::from_grads(loss.backward(), &model);
        let mut model = model;
        if let Some(rho) = self.cfg.sam_rho {
            let (perturbed, delta) = sam::perturb(model, &grads, rho, self.cfg.sam_adaptive);
            let preds = perturbed.forward(images);
            let (loss2, _, _) = detection_loss(&preds, targets, self.cfg.loss)
                .expect("the batch already has valid targets");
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

    fn eval_step(&mut self, batch: &Batch) -> Result<Option<StepMetrics>, BurnError> {
        let preds = self.forward_eval(&batch.images);
        let targets = to_burn::<3>(&batch.boxes, &self.device.clone().inner());
        Ok(
            detection_loss(&preds, targets, self.cfg.loss).map(|(loss, iou, n)| StepMetrics {
                loss: loss.into_scalar::<f32>(),
                iou,
                samples: n,
            }),
        )
    }

    fn predict(&mut self, images: &TensorF32) -> Result<TensorF32, BurnError> {
        let [_, _, _, finest] = self.forward_eval(images);
        Ok(from_burn(finest))
    }

    /// Layout: `u64 LE` length of the model record, model record, optimizer record.
    fn save_state(&self) -> Result<Vec<u8>, BurnError> {
        let err = |e: burn::store::RecordError| BurnError::State(e.to_string());
        // Record from `valid()`: on an autodiff device BatchNorm running statistics are only
        // materialised there; recording the training module would save stale statistics.
        let model = self
            .model()
            .valid()
            .into_record()
            .into_bytes()
            .map_err(err)?;
        let optim = self.optim.into_bytes().map_err(err)?;
        let mut out = Vec::with_capacity(8 + model.len() + optim.len());
        out.extend_from_slice(&(model.len() as u64).to_le_bytes());
        out.extend_from_slice(&model);
        out.extend_from_slice(&optim);
        Ok(out)
    }

    fn load_state(&mut self, bytes: &[u8]) -> Result<(), BurnError> {
        let err = |e: burn::store::RecordError| BurnError::State(e.to_string());
        if bytes.len() < 8 {
            return Err(BurnError::State("state too short".into()));
        }
        let split = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if split > bytes.len() {
            return Err(BurnError::State("model record length exceeds state".into()));
        }
        let model_record = ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(
            bytes[8..split].to_vec(),
        ))
        .map_err(err)?;
        let model = self
            .model
            .take()
            .expect("model is always present between steps")
            .load_record(model_record)
            .train();
        self.model = Some(model);
        let optim = std::mem::replace(&mut self.optim, SgdConfig::new().init());
        self.optim = optim
            .from_bytes(burn::tensor::Bytes::from_bytes_vec(bytes[split..].to_vec()))
            .map_err(err)?;
        Ok(())
    }
}
