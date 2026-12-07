//! The distillation loop: a Live student trained against a Transfer teacher
//! ([modes](../../../docs/modes.md), design rule 1).
//!
//! The loop is here and framework-free; the losses are not. Soft-target and feature-matching
//! losses are tensor arithmetic over a student's own activations, so they live in `mocap-burn`
//! (its SPEC: "Distillation losses … live in `mocap-burn`, the loop is in `mocap-train`").
//! This module defines the two halves of that seam:
//!
//! * [`Teacher`] — what the teacher contributes per batch: soft targets and, optionally,
//!   intermediate feature maps for feature matching. [`BoxTeacher`] adapts any
//!   [`TrainBackend`] into a soft-target-only teacher.
//! * [`DistillBackend`] — one student step given that contribution. The weighting of hard
//!   targets against the teacher's, the temperature and which feature maps to match are the
//!   backend's business; the loop only passes `teacher_weight` through.
//!
//! The teacher is evaluated, never trained, and a teacher failure is fatal: a loop that
//! silently carried on without its teacher would train a student on hard targets alone and
//! report an unrelated gap. Student failures during *validation* are tolerated and counted,
//! as in [`crate::gap`]; during training they are fatal, since that is the model being fitted.
//!
//! Checkpoints use the same envelope as [`crate::fit`], with the monitored metric set to the
//! Live gap in F1 (lower is better), so `best.ckpt` is the student that tracks its teacher
//! most closely rather than the one with the lowest absolute loss.

use crate::backend::{StepMetrics, TrainBackend};
use crate::checkpoint::{Checkpoint, CheckpointError};
use crate::fit::FitConfig;
use crate::gap::{GapAccumulator, LiveGap};
use crate::metrics::{MetricsError, MetricsLog, epoch_rows};
use crate::schedule::cosine_lr;
use mocap_data::{Batch, DataError, DataLoader, Dataset, Example, ObjectStore, TensorF32};

/// What a teacher hands the student for one batch.
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherOutput {
    /// Soft targets: final-stage boxes, `[N, M, 4]` normalised xyxy, as [`TrainBackend::predict`].
    pub boxes: TensorF32,
    /// Intermediate feature maps for feature matching, in a backend-agreed order. Empty when
    /// the teacher only offers soft targets.
    pub features: Vec<TensorF32>,
}

impl TeacherOutput {
    pub fn boxes_only(boxes: TensorF32) -> TeacherOutput {
        TeacherOutput {
            boxes,
            features: Vec::new(),
        }
    }
}

/// The teacher side of the seam.
pub trait Teacher {
    type Error: std::error::Error + Send + Sync + 'static;

    /// Teacher output for one batch. Called in inference mode; it must not update the teacher.
    fn teach(&mut self, batch: &Batch) -> Result<TeacherOutput, Self::Error>;
}

/// Any [`TrainBackend`] as a soft-target-only teacher.
pub struct BoxTeacher<B>(pub B);

impl<B: TrainBackend> Teacher for BoxTeacher<B> {
    type Error = B::Error;

    fn teach(&mut self, batch: &Batch) -> Result<TeacherOutput, B::Error> {
        Ok(TeacherOutput::boxes_only(self.0.predict(&batch.images)?))
    }
}

/// The student side of the seam: a backend that can take a teacher into account.
pub trait DistillBackend: TrainBackend {
    /// One optimisation step at learning rate `lr`, mixing the hard targets in `batch` with
    /// the teacher's contribution at relative weight `teacher_weight`. `None` means the batch
    /// had nothing to learn from, as in [`TrainBackend::train_step`].
    fn distill_step(
        &mut self,
        batch: &Batch,
        teacher: &TeacherOutput,
        lr: f32,
        teacher_weight: f32,
    ) -> Result<Option<StepMetrics>, Self::Error>;
}

#[derive(Clone, Debug)]
pub struct DistillConfig {
    /// Epochs, batching, seed, LR schedule, checkpoint prefix and resume, as for a plain fit.
    pub fit: FitConfig,
    /// Relative weight of the teacher's targets against the hard ones, passed to the backend.
    pub teacher_weight: f32,
}

impl Default for DistillConfig {
    fn default() -> DistillConfig {
        DistillConfig {
            fit: FitConfig::default(),
            teacher_weight: 1.0,
        }
    }
}

/// One epoch of distillation.
#[derive(Clone, Debug, PartialEq)]
pub struct DistillRecord {
    pub epoch: u64,
    pub lr: f32,
    pub train_loss: f32,
    pub train_iou: f32,
    pub val_loss: f32,
    /// Live gap of the student against its teacher after this epoch.
    pub gap: LiveGap,
}

impl DistillRecord {
    /// How far the student still is from agreeing with its teacher: `1 - agreement F1`.
    /// Distillation is working when this decreases.
    pub fn disagreement(&self) -> f32 {
        1.0 - self.gap.agreement.f1
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DistillReport {
    pub history: Vec<DistillRecord>,
    pub best_epoch: Option<u64>,
    /// Smallest Live gap in F1 seen, the metric `best.ckpt` is chosen by.
    pub best_gap: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum DistillError<S: std::error::Error + 'static, T: std::error::Error + 'static> {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    #[error("student failed: {0}")]
    Student(#[source] S),
    #[error("teacher failed: {0}")]
    Teacher(#[source] T),
    #[error("checkpoint error: {0}")]
    Checkpoint(#[from] CheckpointError),
    #[error("metrics error: {0}")]
    Metrics(#[from] MetricsError),
    #[error("{0} dataset is empty")]
    EmptyDataset(&'static str),
    #[error("the student produced no usable validation batch in epoch {0}")]
    NoValidationBatch(u64),
}

#[derive(Default)]
struct Mean {
    loss: f64,
    iou: f64,
    n: usize,
}

impl Mean {
    fn add(&mut self, m: StepMetrics) {
        self.loss += m.loss as f64 * m.samples as f64;
        self.iou += m.iou as f64 * m.samples as f64;
        self.n += m.samples;
    }

    fn mean(&self, total: f64) -> f32 {
        if self.n == 0 {
            f32::NAN
        } else {
            (total / self.n as f64) as f32
        }
    }

    fn loss(&self) -> f32 {
        self.mean(self.loss)
    }

    fn iou(&self) -> f32 {
        self.mean(self.iou)
    }
}

/// Distils `teacher` into `student`, reporting the Live gap every epoch.
///
/// Reproducible: for a fixed `cfg.fit.seed` the batch order, the steps and so the resulting
/// student are identical, because every source of randomness is the seeded loader.
pub fn distill<S, T, D, V>(
    student: &mut S,
    teacher: &mut T,
    train: &D,
    val: &V,
    store: &dyn ObjectStore,
    cfg: &DistillConfig,
) -> Result<DistillReport, DistillError<S::Error, T::Error>>
where
    S: DistillBackend,
    T: Teacher,
    D: Dataset<Item = Example>,
    V: Dataset<Item = Example>,
{
    if train.is_empty() {
        return Err(DistillError::EmptyDataset("train"));
    }
    if val.is_empty() {
        return Err(DistillError::EmptyDataset("validation"));
    }
    let fit = &cfg.fit;
    let last_key = format!("{}/last.ckpt", fit.run_prefix);
    let best_key = format!("{}/best.ckpt", fit.run_prefix);
    let log = MetricsLog::new(&fit.run_prefix);

    let (mut start_epoch, mut best_gap) = (0, f32::INFINITY);
    let mut best_epoch = None;
    if fit.resume {
        match store.get(&last_key) {
            Ok(bytes) => {
                let ck = Checkpoint::decode(&bytes)?;
                student
                    .load_state(&ck.state)
                    .map_err(DistillError::Student)?;
                start_epoch = ck.resume_epoch();
                best_gap = ck.best_or(f32::INFINITY);
            }
            Err(DataError::NotFound(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }

    let mut train_loader = DataLoader::new(train, fit.batch_size);
    train_loader.shuffle = true;
    train_loader.seed = fit.seed;
    train_loader.num_workers = fit.num_workers;
    let mut val_loader = DataLoader::new(val, fit.batch_size);
    val_loader.num_workers = fit.num_workers;

    let mut history = Vec::new();
    for epoch in start_epoch..fit.stop_at.unwrap_or(fit.epochs).min(fit.epochs) {
        let lr = cosine_lr(fit.lr, fit.lr_min, epoch as usize, fit.epochs as usize);

        let mut tr = Mean::default();
        for batch in train_loader.epoch(epoch) {
            let batch = batch?;
            let soft = teacher.teach(&batch).map_err(DistillError::Teacher)?;
            let step = student
                .distill_step(&batch, &soft, lr, cfg.teacher_weight)
                .map_err(DistillError::Student)?;
            if let Some(m) = step {
                tr.add(m);
            }
        }

        let mut vl = Mean::default();
        let mut acc = GapAccumulator::new(fit.match_threshold);
        for batch in val_loader.epoch(epoch) {
            let batch = batch?;
            let soft = teacher.teach(&batch).map_err(DistillError::Teacher)?;
            if let Some(m) = student.eval_step(&batch).map_err(DistillError::Student)? {
                vl.add(m);
            }
            match student.predict(&batch.images) {
                Ok(pred) => acc.add(&pred, &soft.boxes, &batch.boxes),
                Err(e) => {
                    tracing::warn!(error = %e, epoch, "student failed on a validation batch");
                    acc.note_student_failure();
                }
            }
        }
        let gap = acc.finish().ok_or(DistillError::NoValidationBatch(epoch))?;

        let record = DistillRecord {
            epoch,
            lr,
            train_loss: tr.loss(),
            train_iou: tr.iou(),
            val_loss: vl.loss(),
            gap,
        };
        tracing::info!(
            epoch,
            lr,
            train_loss = record.train_loss,
            gap_f1 = gap.f1_gap(),
            agreement_f1 = gap.agreement.f1,
            "distillation epoch"
        );

        let mut rows = epoch_rows(
            &fit.run_prefix,
            epoch,
            &[
                ("lr", lr),
                ("train_loss", record.train_loss),
                ("train_iou", record.train_iou),
                ("val_loss", record.val_loss),
                ("disagreement", record.disagreement()),
            ],
        );
        rows.extend(gap.metric_rows(&fit.run_prefix, epoch));
        log.append(store, &rows)?;

        // Lower gap is better; a NaN gap never improves on a finite one.
        let improved = gap.f1_gap() < best_gap;
        if improved {
            best_gap = gap.f1_gap();
            best_epoch = Some(epoch);
        }
        let bytes = Checkpoint {
            epoch,
            best_val_loss: best_gap,
            state: student.save_state().map_err(DistillError::Student)?,
        }
        .encode();
        if improved {
            store.put(&best_key, &bytes)?;
        }
        store.put(&last_key, &bytes)?;
        history.push(record);
    }

    Ok(DistillReport {
        history,
        best_epoch,
        best_gap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_data::MemoryStore;

    #[derive(Debug, thiserror::Error)]
    #[error("stub error: {0}")]
    struct StubError(String);

    /// Deterministic box model: predicts each target box displaced by `offset`. The teacher is
    /// one with `offset = 0`; the student starts displaced and is pulled towards whatever the
    /// teacher says, so agreement is the only thing distillation can improve here.
    ///
    /// The target of a sample travels in the first four values of its image, so a stub needs
    /// no weights to predict from (see `Boxes`).
    #[derive(Clone, Debug)]
    struct StubModel {
        offset: f32,
        /// Fails on this call of `teach`/`predict` and every multiple of it.
        fail_every: Option<usize>,
        calls: usize,
        distill_calls: usize,
        features_seen: usize,
    }

    impl StubModel {
        fn new(offset: f32) -> StubModel {
            StubModel {
                offset,
                fail_every: None,
                calls: 0,
                distill_calls: 0,
                features_seen: 0,
            }
        }

        fn boxes(&mut self, images: &TensorF32) -> Result<TensorF32, StubError> {
            self.calls += 1;
            if self
                .fail_every
                .is_some_and(|n| self.calls.is_multiple_of(n))
            {
                return Err(StubError(format!("refusing call {}", self.calls)));
            }
            let n = images.shape()[0];
            let mut out = vec![0.0; n * 4];
            for i in 0..n {
                let r = images.row(i);
                for k in 0..4 {
                    out[i * 4 + k] = r[k] + self.offset;
                }
            }
            TensorF32::new(vec![n, 1, 4], out).map_err(|e| StubError(e.to_string()))
        }
    }

    impl TrainBackend for StubModel {
        type Error = StubError;

        fn train_step(&mut self, b: &Batch, _lr: f32) -> Result<Option<StepMetrics>, StubError> {
            Ok(Some(StepMetrics {
                loss: self.offset.abs(),
                iou: 1.0 - self.offset.abs(),
                samples: b.len(),
            }))
        }

        fn eval_step(&mut self, b: &Batch) -> Result<Option<StepMetrics>, StubError> {
            Ok(Some(StepMetrics {
                loss: self.offset.abs(),
                iou: 1.0 - self.offset.abs(),
                samples: b.len(),
            }))
        }

        fn predict(&mut self, images: &TensorF32) -> Result<TensorF32, StubError> {
            self.boxes(images)
        }

        fn save_state(&self) -> Result<Vec<u8>, StubError> {
            Ok(self.offset.to_le_bytes().to_vec())
        }

        fn load_state(&mut self, bytes: &[u8]) -> Result<(), StubError> {
            let c: [u8; 4] = bytes
                .try_into()
                .map_err(|_| StubError("bad state".into()))?;
            self.offset = f32::from_le_bytes(c);
            Ok(())
        }
    }

    impl Teacher for StubModel {
        type Error = StubError;

        fn teach(&mut self, batch: &Batch) -> Result<TeacherOutput, StubError> {
            let boxes = self.boxes(&batch.images)?;
            // One "feature map" per batch, so the seam is exercised end to end.
            Ok(TeacherOutput {
                features: vec![TensorF32::zeros(vec![batch.len(), 2])],
                boxes,
            })
        }
    }

    impl DistillBackend for StubModel {
        fn distill_step(
            &mut self,
            batch: &Batch,
            teacher: &TeacherOutput,
            lr: f32,
            teacher_weight: f32,
        ) -> Result<Option<StepMetrics>, StubError> {
            self.distill_calls += 1;
            self.features_seen += teacher.features.len();
            // Mean signed disagreement with the teacher's boxes, which for this model is
            // exactly the remaining offset; one gradient step shrinks it geometrically.
            let own = self.boxes(&batch.images)?;
            let (mut sum, mut n) = (0.0f32, 0usize);
            for i in 0..batch.len() {
                let (o, t) = (own.row(i), teacher.boxes.row(i));
                for k in 0..4 {
                    sum += o[k] - t[k];
                    n += 1;
                }
            }
            let grad = sum / n as f32;
            self.offset -= lr * teacher_weight * grad;
            Ok(Some(StepMetrics {
                loss: grad.abs(),
                iou: 1.0 - grad.abs(),
                samples: batch.len(),
            }))
        }
    }

    struct Boxes(usize);

    impl Dataset for Boxes {
        type Item = Example;

        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, i: usize) -> Result<Example, DataError> {
            let x = 0.1 + 0.004 * i as f32;
            let b = [x, x, x + 0.4, x + 0.5];
            Ok(Example {
                id: i.to_string(),
                image: TensorF32::new(vec![3, 2, 2], [b.to_vec(), vec![0.0; 8]].concat())?,
                boxes: TensorF32::new(vec![1, 4], b.to_vec())?,
                keypoints: None,
            })
        }
    }

    fn cfg(run: &str) -> DistillConfig {
        DistillConfig {
            fit: FitConfig {
                epochs: 8,
                batch_size: 8,
                num_workers: 1,
                lr: 0.1,
                lr_min: 0.05,
                run_prefix: run.into(),
                ..FitConfig::default()
            },
            teacher_weight: 1.0,
        }
    }

    fn run(run: &str, store: &dyn ObjectStore) -> (StubModel, DistillReport) {
        let mut student = StubModel::new(0.3);
        let mut teacher = StubModel::new(0.0);
        let report = distill(
            &mut student,
            &mut teacher,
            &Boxes(32),
            &Boxes(16),
            store,
            &cfg(run),
        )
        .unwrap();
        (student, report)
    }

    #[test]
    fn distillation_runs_and_closes_the_gap_to_the_teacher() {
        let store = MemoryStore::new();
        let (student, report) = run("distil", &store);
        assert_eq!(report.history.len(), 8);
        let (first, last) = (&report.history[0], report.history.last().unwrap());
        assert!(
            last.disagreement() < first.disagreement(),
            "disagreement did not fall: {} -> {}",
            first.disagreement(),
            last.disagreement()
        );
        assert!(
            last.gap.f1_gap() < first.gap.f1_gap(),
            "gap did not fall: {} -> {}",
            first.gap.f1_gap(),
            last.gap.f1_gap()
        );
        assert!(student.offset.abs() < 0.3, "{}", student.offset);
        assert_eq!(report.best_gap, 0.0);
        assert!(report.best_epoch.is_some());
        for k in ["distil/best.ckpt", "distil/last.ckpt", "distil/metrics.csv"] {
            assert!(store.get(k).is_ok(), "{k}");
        }
    }

    #[test]
    fn every_epoch_reaches_the_metrics_log_once() {
        let store = MemoryStore::new();
        run("distil", &store);
        let rows = MetricsLog::new("distil").read(&store).unwrap();
        assert_eq!(
            MetricsLog::new("distil")
                .last_epoch(&store, "distil")
                .unwrap(),
            Some(7)
        );
        let disagreement: Vec<f32> = rows
            .iter()
            .filter(|r| r.metric == "disagreement")
            .map(|r| r.value)
            .collect();
        assert_eq!(disagreement.len(), 8);
        assert!(disagreement.last().unwrap() < &disagreement[0]);
    }

    #[test]
    fn feature_maps_reach_the_student() {
        let store = MemoryStore::new();
        let (student, _) = run("distil", &store);
        assert_eq!(student.distill_calls, 8 * 4);
        assert_eq!(student.features_seen, student.distill_calls);
    }

    #[test]
    fn distillation_is_reproducible_for_a_fixed_seed() {
        let (a, ra) = run("a", &MemoryStore::new());
        let (b, rb) = run("b", &MemoryStore::new());
        assert_eq!(ra.history, rb.history);
        assert_eq!(a.offset, b.offset);
        assert_eq!(a.save_state().unwrap(), b.save_state().unwrap());
    }

    #[test]
    fn a_teacher_failure_surfaces_as_an_error() {
        let mut student = StubModel::new(0.3);
        let mut teacher = StubModel {
            fail_every: Some(3),
            ..StubModel::new(0.0)
        };
        let r = distill(
            &mut student,
            &mut teacher,
            &Boxes(32),
            &Boxes(16),
            &MemoryStore::new(),
            &cfg("broken"),
        );
        assert!(matches!(r, Err(DistillError::Teacher(_))), "{r:?}");
    }

    #[test]
    fn a_resumed_run_continues_from_the_last_checkpoint() {
        let store = MemoryStore::new();
        let mut c = cfg("r");
        c.fit.stop_at = Some(3);
        let mut student = StubModel::new(0.3);
        let mut teacher = StubModel::new(0.0);
        distill(
            &mut student,
            &mut teacher,
            &Boxes(32),
            &Boxes(16),
            &store,
            &c,
        )
        .unwrap();

        c.fit.stop_at = None;
        c.fit.resume = true;
        let mut resumed = StubModel::new(99.0);
        let report = distill(
            &mut resumed,
            &mut teacher,
            &Boxes(32),
            &Boxes(16),
            &store,
            &c,
        )
        .unwrap();
        assert_eq!(report.history.first().unwrap().epoch, 3);
        assert_eq!(report.history.len(), 5);
        let straight = run("straight", &MemoryStore::new()).0;
        assert!((resumed.offset - straight.offset).abs() < 1e-6);
        // The resumed epochs appended to the same log rather than replacing it.
        assert_eq!(
            MetricsLog::new("r").read(&store).unwrap().len(),
            8 * (5 + 17)
        );
    }

    #[test]
    fn empty_datasets_are_rejected() {
        let r = distill(
            &mut StubModel::new(0.3),
            &mut StubModel::new(0.0),
            &Boxes(0),
            &Boxes(4),
            &MemoryStore::new(),
            &cfg("r"),
        );
        assert!(
            matches!(r, Err(DistillError::EmptyDataset("train"))),
            "{r:?}"
        );
    }
}
