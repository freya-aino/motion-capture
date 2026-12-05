//! The **Live gap**: a distilled Live student measured against its Transfer teacher on the
//! same data ([modes](../../../docs/modes.md), "Live gap is tracked as a metric").
//!
//! Two things are reported side by side, because they answer different questions:
//!
//! * the **gap** per metric, teacher minus student against the ground truth. This is what the
//!   benchmark gate watches: a change that widens it fails.
//! * the **agreement**, the student's predictions matched against the teacher's own
//!   predictions instead of the ground truth. It is what distillation directly optimises, and
//!   it is defined even where there is no ground truth at all (an unlabelled Take).
//!
//! Both are plain CPU arithmetic over the boxes the two backends predict, so the same code
//! measures any pair of [`TrainBackend`] implementations.

use crate::backend::TrainBackend;
use crate::eval::{DetectionMetrics, evaluate_batch};
use crate::metrics::MetricRow;
use mocap_data::{DataError, DataLoader, Dataset, Example, TensorF32};

/// The scalar metrics of a [`DetectionMetrics`], so that a difference can be taken per metric.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MetricSet {
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    pub matched_iou: f32,
}

/// Metric names in the order [`MetricSet::values`] returns them.
pub const METRIC_NAMES: [&str; 4] = ["precision", "recall", "f1", "matched_iou"];

impl MetricSet {
    pub fn of(m: &DetectionMetrics) -> MetricSet {
        MetricSet {
            precision: m.precision(),
            recall: m.recall(),
            f1: m.f1(),
            matched_iou: m.mean_matched_iou(),
        }
    }

    pub fn values(&self) -> [f32; 4] {
        [self.precision, self.recall, self.f1, self.matched_iou]
    }

    /// `self - other`, per metric.
    pub fn difference(&self, other: &MetricSet) -> MetricSet {
        MetricSet {
            precision: self.precision - other.precision,
            recall: self.recall - other.recall,
            f1: self.f1 - other.f1,
            matched_iou: self.matched_iou - other.matched_iou,
        }
    }

    /// True when every metric is exactly equal, which is what "no gap" means.
    pub fn is_zero(&self) -> bool {
        self.values() == [0.0; 4]
    }
}

/// The Live gap of one student/teacher pair over one evaluation set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveGap {
    /// Teacher against the ground truth, over the batches that counted.
    pub teacher: MetricSet,
    /// Student against the ground truth, over the same batches.
    pub student: MetricSet,
    /// Student against the teacher's predictions: 1.0 everywhere means they agree exactly.
    pub agreement: MetricSet,
    /// Batches both backends produced predictions for.
    pub batches: usize,
    /// Batches skipped because the student failed on them.
    pub student_failures: usize,
}

impl LiveGap {
    /// Per-metric gap, teacher minus student. Positive means the student is behind.
    pub fn gap(&self) -> MetricSet {
        self.teacher.difference(&self.student)
    }

    /// The single number the benchmark gate compares across revisions.
    pub fn f1_gap(&self) -> f32 {
        self.gap().f1
    }

    /// Rows for [`crate::metrics::MetricsLog`], reported next to the usual metrics.
    pub fn metric_rows(&self, run: &str, epoch: u64) -> Vec<MetricRow> {
        let groups = [
            ("teacher", self.teacher),
            ("student", self.student),
            ("gap", self.gap()),
            ("agreement", self.agreement),
        ];
        let mut out: Vec<MetricRow> = groups
            .iter()
            .flat_map(|(prefix, set)| {
                METRIC_NAMES
                    .iter()
                    .zip(set.values())
                    .map(move |(name, v)| MetricRow::new(run, epoch, format!("{prefix}_{name}"), v))
            })
            .collect();
        out.push(MetricRow::new(
            run,
            epoch,
            "student_failed_batches",
            self.student_failures as f32,
        ));
        out
    }
}

#[derive(Clone, Debug)]
pub struct GapConfig {
    /// IoU threshold for matching, both against the ground truth and against the teacher.
    pub match_threshold: f32,
    pub batch_size: usize,
    pub num_workers: usize,
}

impl Default for GapConfig {
    fn default() -> GapConfig {
        GapConfig {
            match_threshold: 0.5,
            batch_size: 64,
            num_workers: 2,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GapError<S: std::error::Error + 'static, T: std::error::Error + 'static> {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    /// A teacher that cannot predict makes the measurement meaningless, so it is fatal.
    #[error("teacher failed: {0}")]
    Teacher(#[source] T),
    /// Individual student failures are counted and skipped; losing every batch is fatal.
    #[error("the student failed on every batch: {0}")]
    Student(#[source] S),
    #[error("evaluation dataset is empty")]
    EmptyDataset,
}

/// Accumulates a Live gap batch by batch, so the distillation loop
/// ([`crate::distill`]) can report it per epoch without re-running the data.
#[derive(Clone, Debug)]
pub struct GapAccumulator {
    threshold: f32,
    teacher: DetectionMetrics,
    student: DetectionMetrics,
    agreement: DetectionMetrics,
    batches: usize,
    student_failures: usize,
}

impl GapAccumulator {
    pub fn new(match_threshold: f32) -> GapAccumulator {
        GapAccumulator {
            threshold: match_threshold,
            teacher: DetectionMetrics::default(),
            student: DetectionMetrics::default(),
            agreement: DetectionMetrics::default(),
            batches: 0,
            student_failures: 0,
        }
    }

    /// One batch both sides predicted: `[N, M, 4]` student boxes, teacher boxes and targets.
    pub fn add(&mut self, student: &TensorF32, teacher: &TensorF32, target: &TensorF32) {
        self.teacher
            .merge(evaluate_batch(teacher, target, self.threshold));
        self.student
            .merge(evaluate_batch(student, target, self.threshold));
        self.agreement
            .merge(evaluate_batch(student, teacher, self.threshold));
        self.batches += 1;
    }

    /// A batch dropped because the student failed on it. Dropped for both sides, so the
    /// difference stays a comparison on identical data.
    pub fn note_student_failure(&mut self) {
        self.student_failures += 1;
    }

    /// `None` when no batch made it through.
    pub fn finish(&self) -> Option<LiveGap> {
        (self.batches > 0).then(|| LiveGap {
            teacher: MetricSet::of(&self.teacher),
            student: MetricSet::of(&self.student),
            agreement: MetricSet::of(&self.agreement),
            batches: self.batches,
            student_failures: self.student_failures,
        })
    }
}

/// Runs the same data through both backends and reports the Live gap.
///
/// A student that fails on some batches is tolerated: those batches are dropped for *both*
/// sides, so the difference stays a comparison on identical data, and the count is reported.
pub fn live_gap<S, T, D>(
    student: &mut S,
    teacher: &mut T,
    data: &D,
    cfg: &GapConfig,
) -> Result<LiveGap, GapError<S::Error, T::Error>>
where
    S: TrainBackend,
    T: TrainBackend,
    D: Dataset<Item = Example>,
{
    if data.is_empty() {
        return Err(GapError::EmptyDataset);
    }
    let mut loader = DataLoader::new(data, cfg.batch_size);
    loader.num_workers = cfg.num_workers;

    let mut acc = GapAccumulator::new(cfg.match_threshold);
    let mut last_student_error = None;

    for batch in loader.epoch(0) {
        let batch = batch?;
        let t_pred = teacher
            .predict(&batch.images)
            .map_err(GapError::<S::Error, T::Error>::Teacher)?;
        match student.predict(&batch.images) {
            Ok(s_pred) => acc.add(&s_pred, &t_pred, &batch.boxes),
            Err(e) => {
                tracing::warn!(error = %e, "student failed on a batch; skipped on both sides");
                last_student_error = Some(e);
                acc.note_student_failure();
            }
        }
    }

    acc.finish().ok_or(match last_student_error {
        Some(e) => GapError::Student(e),
        None => GapError::EmptyDataset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::StepMetrics;
    use mocap_data::Batch;

    #[derive(Debug, thiserror::Error)]
    #[error("stub backend error: {0}")]
    struct StubError(String);

    /// Predicts one box per sample: the target box shifted by `offset` and shrunk by `shrink`,
    /// so the student can be degraded by a known amount. Fails on every `fail_every`-th call.
    #[derive(Clone)]
    struct StubModel {
        offset: f32,
        shrink: f32,
        fail_every: Option<usize>,
        calls: usize,
    }

    impl StubModel {
        fn exact() -> StubModel {
            StubModel {
                offset: 0.0,
                shrink: 0.0,
                fail_every: None,
                calls: 0,
            }
        }

        fn degraded(offset: f32) -> StubModel {
            StubModel {
                offset,
                ..StubModel::exact()
            }
        }
    }

    /// The stub predicts from the *targets*, which the loop hands it through the images: each
    /// synthetic image carries its box in its first four pixels (see `boxed_image`).
    fn boxed_image(b: [f32; 4]) -> TensorF32 {
        TensorF32::new(vec![3, 2, 2], [b.to_vec(), vec![0.0; 8]].concat()).unwrap()
    }

    fn read_box(row: &[f32]) -> [f32; 4] {
        [row[0], row[1], row[2], row[3]]
    }

    impl TrainBackend for StubModel {
        type Error = StubError;

        fn train_step(&mut self, b: &Batch, _lr: f32) -> Result<Option<StepMetrics>, StubError> {
            // Each step halves the remaining offset: agreement with a teacher improves.
            self.offset *= 0.5;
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
                let b = read_box(images.row(i));
                let s = self.shrink;
                out[i * 4..i * 4 + 4].copy_from_slice(&[
                    b[0] + self.offset + s,
                    b[1] + self.offset + s,
                    b[2] + self.offset - s,
                    b[3] + self.offset - s,
                ]);
            }
            TensorF32::new(vec![n, 1, 4], out).map_err(|e| StubError(e.to_string()))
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

    struct Boxes(usize);

    impl Dataset for Boxes {
        type Item = Example;

        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, i: usize) -> Result<Example, DataError> {
            let x = 0.1 + 0.01 * i as f32;
            let b = [x, x, x + 0.4, x + 0.5];
            Ok(Example {
                id: i.to_string(),
                image: boxed_image(b),
                boxes: TensorF32::new(vec![1, 4], b.to_vec())?,
            })
        }
    }

    fn cfg() -> GapConfig {
        GapConfig {
            batch_size: 4,
            num_workers: 1,
            ..GapConfig::default()
        }
    }

    #[test]
    fn the_gap_is_exactly_zero_for_the_same_backend() {
        let (mut s, mut t) = (StubModel::exact(), StubModel::exact());
        let g = live_gap(&mut s, &mut t, &Boxes(16), &cfg()).unwrap();
        assert!(g.gap().is_zero(), "{:?}", g.gap());
        assert_eq!(g.f1_gap(), 0.0);
        assert_eq!(g.agreement.values(), [1.0; 4]);
        assert_eq!((g.batches, g.student_failures), (4, 0));
    }

    #[test]
    fn the_gap_grows_as_the_student_is_degraded() {
        let mut t = StubModel::exact();
        let mut gaps = Vec::new();
        for offset in [0.0, 0.1, 0.25, 0.4] {
            let mut s = StubModel::degraded(offset);
            let g = live_gap(&mut s, &mut t, &Boxes(16), &cfg()).unwrap();
            gaps.push((g.f1_gap(), g.agreement.f1));
        }
        assert!(
            gaps.windows(2).all(|w| w[1].0 >= w[0].0),
            "gap not monotone: {gaps:?}"
        );
        assert!(gaps[0].0 == 0.0 && gaps.last().unwrap().0 > 0.0, "{gaps:?}");
        assert!(
            gaps.windows(2).all(|w| w[1].1 <= w[0].1),
            "agreement not falling: {gaps:?}"
        );
    }

    #[test]
    fn a_student_that_fails_on_some_batches_is_counted_not_fatal() {
        let mut s = StubModel {
            fail_every: Some(2),
            ..StubModel::exact()
        };
        let mut t = StubModel::exact();
        let g = live_gap(&mut s, &mut t, &Boxes(16), &cfg()).unwrap();
        assert_eq!((g.batches, g.student_failures), (2, 2));
        // The surviving batches are still a fair comparison.
        assert!(g.gap().is_zero());
    }

    #[test]
    fn a_student_that_fails_on_every_batch_is_an_error() {
        let mut s = StubModel {
            fail_every: Some(1),
            ..StubModel::exact()
        };
        let mut t = StubModel::exact();
        let r = live_gap(&mut s, &mut t, &Boxes(8), &cfg());
        assert!(matches!(r, Err(GapError::Student(_))), "{r:?}");
    }

    #[test]
    fn a_teacher_failure_is_fatal() {
        let mut s = StubModel::exact();
        let mut t = StubModel {
            fail_every: Some(1),
            ..StubModel::exact()
        };
        let r = live_gap(&mut s, &mut t, &Boxes(8), &cfg());
        assert!(matches!(r, Err(GapError::Teacher(_))), "{r:?}");
    }

    #[test]
    fn an_empty_dataset_is_rejected() {
        let r = live_gap(
            &mut StubModel::exact(),
            &mut StubModel::exact(),
            &Boxes(0),
            &cfg(),
        );
        assert!(matches!(r, Err(GapError::EmptyDataset)), "{r:?}");
    }

    #[test]
    fn metric_rows_name_every_reported_number() {
        let g = live_gap(
            &mut StubModel::exact(),
            &mut StubModel::exact(),
            &Boxes(8),
            &cfg(),
        )
        .unwrap();
        let rows = g.metric_rows("live-s", 3);
        assert_eq!(rows.len(), 17);
        assert!(rows.iter().all(|r| r.run == "live-s" && r.epoch == 3));
        assert!(rows.iter().any(|r| r.metric == "gap_f1" && r.value == 0.0));
        assert!(rows.iter().any(|r| r.metric == "agreement_matched_iou"));
    }
}
