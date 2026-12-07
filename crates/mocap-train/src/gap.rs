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
//! Both are plain CPU arithmetic over what the two backends predict, so the same code measures
//! any pair of [`TrainBackend`] implementations ([`live_gap`], detection boxes) or any pair of
//! [`PoseBackend`] implementations ([`live_pose_gap`], keypoints).
//!
//! # Scope: what of the benchmark gate lives here
//!
//! [modes](../../../docs/modes.md) gates distillation quality on "Live vs Transfer metrics
//! (OKS-AP, tracking error, foot skate) per tier". Exactly one of those three is here — OKS-AP
//! — and with it PCKh and NME, which the list does not name but which are the published
//! metrics of the other two keypoint topologies this project reads ([`crate::pose`]).
//! **Tracking error and foot skate are not
//! and cannot be**: tracking error is a temporal metric over an identity's trajectory and
//! belongs with `mocap-rl`, foot skate is defined over a solved skeleton's contacts in
//! `mocap-physics`' ground model, and this crate may depend on neither (`core, data, io,
//! vision`, enforced by `tools/check_deps.py`). Reimplementing either here would be a second
//! definition of another crate's metric. The full gate is assembled by the one crate that can
//! depend on all of them, the benchmark harness in `mocap-cli`.

use crate::backend::{PoseBackend, TrainBackend};
use crate::eval::{DetectionMetrics, evaluate_batch};
use crate::metrics::MetricRow;
use crate::pose::{self, COCO_OKS_THRESHOLDS, PoseError, PoseMatches, PoseProtocol, PoseTarget};
use mocap_data::{DataError, DataLoader, Dataset, Example, Keypoint, TensorF32};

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

// ---------------------------------------------------------------------------------------
// The same gap over pose metrics
// ---------------------------------------------------------------------------------------

/// The scalar pose metrics of one side, so a difference can be taken per metric.
///
/// Every field is an `Option` because a [`PoseProtocol`] reports only what its own benchmark
/// publishes: a `mpii16` head has no OKS sigmas and a `coco17` head has no head segment, and a
/// metric computed with the other benchmark's normaliser is a different number wearing the
/// name. `None` is "not reported", never "zero".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseMetricSet {
    /// Mean precision over [`pose::COCO_OKS_THRESHOLDS`] — COCO's threshold averaging, not an
    /// integrated PR curve (the slots are unranked; see [`crate::pose`]).
    pub oks_ap: Option<f32>,
    /// The same averaging over recall.
    pub oks_ar: Option<f32>,
    /// Mean OKS over the pairs matched at the **lowest** threshold, `0.50` — the loosest
    /// matching, so it is the mean similarity of every pair that matched at all. The analogue
    /// of [`MetricSet::matched_iou`].
    pub mean_oks: Option<f32>,
    /// Correct points over labelled points, micro-averaged.
    pub pckh: Option<f32>,
    /// Mean per-object NME, macro-averaged. An **error**: lower is better and `0.0` is exact.
    pub nme: Option<f32>,
}

/// Metric names in the order [`PoseMetricSet::values`] returns them.
pub const POSE_METRIC_NAMES: [&str; 5] = ["oks_ap", "oks_ar", "mean_oks", "pckh", "nme"];

/// Which of [`POSE_METRIC_NAMES`] is an **error** term rather than a similarity. NME is the
/// only one, and it is why the gap cannot be a plain subtraction in one direction.
pub const POSE_METRIC_IS_ERROR: [bool; 5] = [false, false, false, false, true];

impl PoseMetricSet {
    /// What the agreement term reads when the two sides predict identically.
    ///
    /// The box gap's property is "agreement is `1.0`"; over pose metrics that generalises to
    /// "every similarity metric is `1.0` and every error metric is `0.0`", because a perfect
    /// NME is no error at all. Four `1.0`s and a `0.0` is the whole of the difference.
    pub const PERFECT_AGREEMENT: PoseMetricSet = PoseMetricSet {
        oks_ap: Some(1.0),
        oks_ar: Some(1.0),
        mean_oks: Some(1.0),
        pckh: Some(1.0),
        nme: Some(0.0),
    };

    pub fn values(&self) -> [Option<f32>; 5] {
        [self.oks_ap, self.oks_ar, self.mean_oks, self.pckh, self.nme]
    }

    fn from_values(v: [Option<f32>; 5]) -> PoseMetricSet {
        PoseMetricSet {
            oks_ap: v[0],
            oks_ar: v[1],
            mean_oks: v[2],
            pckh: v[3],
            nme: v[4],
        }
    }

    /// The gap of `self` (the teacher) against a student, per metric.
    ///
    /// Positive always means **the student is behind**, which for the similarity metrics is
    /// `teacher - student` and for NME is `student - teacher`. A metric either side does not
    /// report is `None` here too.
    pub fn gap_to(&self, student: &PoseMetricSet) -> PoseMetricSet {
        let (t, s) = (self.values(), student.values());
        let mut out = [None; 5];
        for i in 0..5 {
            out[i] = match (t[i], s[i]) {
                (Some(t), Some(s)) if POSE_METRIC_IS_ERROR[i] => Some(s - t),
                (Some(t), Some(s)) => Some(t - s),
                _ => None,
            };
        }
        PoseMetricSet::from_values(out)
    }

    /// True when every *reported* metric is exactly zero, which is what "no gap" means.
    pub fn is_zero(&self) -> bool {
        self.values().iter().flatten().all(|v| *v == 0.0)
    }

    /// How many metrics this set reports.
    pub fn reported(&self) -> usize {
        self.values().iter().flatten().count()
    }
}

/// Accumulates the pose metrics of one side, batch by batch, under one [`PoseProtocol`].
#[derive(Clone, Debug)]
pub struct PoseAccumulator {
    protocol: PoseProtocol,
    /// One matching per [`pose::COCO_OKS_THRESHOLDS`] entry over the same similarity table.
    oks: [PoseMatches; COCO_OKS_THRESHOLDS.len()],
    pckh_correct: usize,
    pckh_points: usize,
    /// NME is macro-averaged over objects, as WFLW reports it.
    nme_sum: f64,
    nme_objects: usize,
    /// Objects whose PCKh head segment, or whose NME normaliser, was not labelled. Skipped as
    /// the published evaluations skip them, and reported rather than absorbed.
    pub pckh_skipped: usize,
    pub nme_skipped: usize,
    pub objects: usize,
}

impl PoseAccumulator {
    pub fn new(protocol: PoseProtocol) -> PoseAccumulator {
        PoseAccumulator {
            protocol,
            oks: [PoseMatches::default(); COCO_OKS_THRESHOLDS.len()],
            pckh_correct: 0,
            pckh_points: 0,
            nme_sum: 0.0,
            nme_objects: 0,
            pckh_skipped: 0,
            nme_skipped: 0,
            objects: 0,
        }
    }

    /// One sample: slot-aligned predictions and targets, as [`pose::predicted_poses`] and
    /// [`pose::annotated_targets`] produce them.
    ///
    /// OKS-AP matches the non-padding poses against the targets as a detection problem. PCKh
    /// and NME are landmark-accuracy metrics of a *corresponding* pair, and the correspondence
    /// used here is the **slot index** — slot `m` of the head against slot `m` of the
    /// annotation — not the OKS matching, so that they are defined for a protocol with no
    /// sigmas at all.
    pub fn add(
        &mut self,
        predicted: &[Option<Vec<Keypoint>>],
        targets: &[Option<PoseTarget>],
    ) -> Result<(), PoseError> {
        self.objects += targets.iter().flatten().count();

        if let Some(oks) = &self.protocol.oks {
            let preds: Vec<Vec<Keypoint>> = predicted.iter().flatten().cloned().collect();
            let gts: Vec<PoseTarget> = targets.iter().flatten().cloned().collect();
            let table = pose::oks_table(&preds, &gts, oks)?;
            for (acc, &threshold) in self.oks.iter_mut().zip(COCO_OKS_THRESHOLDS.iter()) {
                acc.merge(pose::match_oks_table(&table, gts.len(), threshold));
            }
        }

        for (p, t) in predicted.iter().zip(targets.iter()) {
            let (Some(p), Some(t)) = (p, t) else { continue };
            if let Some(pckh) = &self.protocol.pckh {
                match pose::pckh_counts(p, t, pckh) {
                    Ok((correct, points)) => {
                        self.pckh_correct += correct;
                        self.pckh_points += points;
                    }
                    Err(e) if is_unnormalisable(&e) => self.pckh_skipped += 1,
                    Err(e) => return Err(e),
                }
            }
            if let Some(norm) = self.protocol.nme {
                match pose::nme(p, t, norm) {
                    Ok(v) => {
                        self.nme_sum += v as f64;
                        self.nme_objects += 1;
                    }
                    Err(e) if is_unnormalisable(&e) => self.nme_skipped += 1,
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// The metrics so far. A metric the protocol reports but nothing could be measured for
    /// (every object's normaliser unlabelled) is `None`, not `0.0`.
    pub fn metrics(&self) -> PoseMetricSet {
        let n = COCO_OKS_THRESHOLDS.len() as f32;
        let oks = self.protocol.oks.is_some();
        PoseMetricSet {
            // COCO's threshold averaging; see `pose`'s docs for what it is *not* (no score
            // ranking, so no curve is integrated).
            oks_ap: oks.then(|| self.oks.iter().map(|m| m.precision()).sum::<f32>() / n),
            oks_ar: oks.then(|| self.oks.iter().map(|m| m.recall()).sum::<f32>() / n),
            mean_oks: oks.then(|| self.oks[0].mean_matched_oks()),
            pckh: (self.protocol.pckh.is_some() && self.pckh_points > 0)
                .then(|| self.pckh_correct as f32 / self.pckh_points as f32),
            nme: (self.protocol.nme.is_some() && self.nme_objects > 0)
                .then(|| (self.nme_sum / self.nme_objects as f64) as f32),
        }
    }
}

/// A missing or degenerate normaliser: the object is skipped, as the published evaluations
/// skip an unlabelled head or an unlabelled eye corner. A length or index error is **not** one
/// of these — that means the points are not the topology the protocol is for, and it is fatal.
fn is_unnormalisable(e: &PoseError) -> bool {
    matches!(
        e,
        PoseError::NoLabelledPoints { .. } | PoseError::Normaliser { .. }
    )
}

/// The Live gap of one student/teacher pose head pair, the same three sides as [`LiveGap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LivePoseGap {
    pub teacher: PoseMetricSet,
    pub student: PoseMetricSet,
    /// Student against the teacher's own predictions: [`PoseMetricSet::PERFECT_AGREEMENT`]
    /// means they agree exactly.
    pub agreement: PoseMetricSet,
    /// Samples both backends produced predictions for.
    pub samples: usize,
    /// Annotated objects those samples held.
    pub objects: usize,
    /// Batches skipped because the student failed on them.
    pub student_failures: usize,
}

impl LivePoseGap {
    /// Per-metric gap; positive means the student is behind
    /// ([`PoseMetricSet::gap_to`] for the sign of the error term).
    pub fn gap(&self) -> PoseMetricSet {
        self.teacher.gap_to(&self.student)
    }

    /// Rows for [`crate::metrics::MetricsLog`], next to the box gap's.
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
                POSE_METRIC_NAMES
                    .iter()
                    .zip(set.values())
                    // A metric this protocol does not report has no row at all: a `0.0` row
                    // would read as a measurement.
                    .filter_map(move |(name, v)| {
                        v.map(|v| MetricRow::new(run, epoch, format!("{prefix}_{name}"), v))
                    })
            })
            .collect();
        out.push(MetricRow::new(
            run,
            epoch,
            "pose_student_failed_batches",
            self.student_failures as f32,
        ));
        out
    }
}

#[derive(Clone, Debug)]
pub struct PoseGapConfig {
    /// Which metrics are reported and how each one normalises.
    pub protocol: PoseProtocol,
    pub batch_size: usize,
}

impl PoseGapConfig {
    pub fn new(protocol: PoseProtocol) -> PoseGapConfig {
        PoseGapConfig {
            protocol,
            batch_size: 64,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PoseGapError<S: std::error::Error + 'static, T: std::error::Error + 'static> {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    /// A metric that cannot be computed on the topology it was handed, which means the
    /// protocol does not describe this head. Never silently skipped.
    #[error("pose metric error: {0}")]
    Metric(#[from] PoseError),
    #[error("teacher failed: {0}")]
    Teacher(#[source] T),
    #[error("the student failed on every batch: {0}")]
    Student(#[source] S),
    #[error("evaluation dataset is empty")]
    EmptyDataset,
    /// A batch must carry keypoints in the protocol's topology; one that does not is the wrong
    /// dataset for this measurement, not a sample to drop. A batch is one keypoint tensor, so
    /// the topology is the batch's and `id` names the example it starts at.
    ///
    /// This is the **last** of three refusals of the same mistake, and the one that fires for
    /// a dataset that declares nothing: [`DataLoader::checked`] refuses a dataset that
    /// *declares* two topologies before an example is read, [`mocap_data::Batch::collate`]
    /// refuses a batch that straddles two of them, and this one refuses a batch whose single
    /// topology is not the one the protocol normalises for.
    #[error("the batch at example {id} has {found}, not keypoints in `{want}`")]
    Topology {
        id: String,
        want: &'static str,
        found: String,
    },
}

/// The pose counterpart of [`live_gap`]: the same data through both heads, the same three
/// sides reported.
///
/// It reads batches through [`DataLoader`], as [`live_gap`] does: `mocap_data::Batch` now
/// collates landmarks too, into a `BatchKeypoints` carrying the topology, `[N, M, K, 3]` and
/// the same per-point accessor this metric reads off an `Example`. A student failure drops the
/// whole batch, for both sides, and is counted.
///
/// Two consequences of reading through the loader, both deliberate:
///
/// * an example from a **landmark-free** dataset arrives inside a mixed batch as a block of
///   [`Absent`](mocap_data::Visibility::Absent) points, which
///   [`pose::annotated_targets`]' unlabelled-point filter drops to `None`: it contributes no
///   object and no metric, where reading `Example`s refused the whole run over it. A batch in
///   which *nothing* is annotated has no keypoints at all and is still refused, because there
///   is nothing there to score against;
/// * the topology is the **batch's**, not the example's, so a dataset that mixes two cannot
///   reach a metric by any path: [`DataLoader::checked`] refuses one that declares the mixture
///   before an example is read, and `Batch::collate` refuses a batch that straddles it.
///
/// The measurement is taken through the **prediction** path on both sides and nothing is
/// trained here. That is deliberate: `mocap-burn`'s `BURN-2` found that reading a
/// student/teacher disagreement through the *eval* path reads whatever the two models'
/// BatchNorm running statistics have converged to, which moved the number more than thirty
/// distillation steps did. A gap read through `predict` on a model that is not being updated
/// cannot drift that way.
pub fn live_pose_gap<S, T, D>(
    student: &mut S,
    teacher: &mut T,
    data: &D,
    cfg: &PoseGapConfig,
) -> Result<LivePoseGap, PoseGapError<S::Error, T::Error>>
where
    S: PoseBackend,
    T: PoseBackend,
    D: Dataset<Item = Example>,
{
    if data.is_empty() {
        return Err(PoseGapError::EmptyDataset);
    }
    let factor = cfg.protocol.area_factor();
    let mut teacher_acc = PoseAccumulator::new(cfg.protocol.clone());
    let mut student_acc = PoseAccumulator::new(cfg.protocol.clone());
    let mut agreement_acc = PoseAccumulator::new(cfg.protocol.clone());
    let (mut samples, mut student_failures) = (0usize, 0usize);
    let mut last_student_error = None;
    // The earliest of the three topology refusals: a dataset that *declares* two of them
    // fails here, before an example is read.
    let loader = DataLoader::checked(data, cfg.batch_size.max(1))?;

    for batch in loader.epoch(0) {
        let batch = batch?;
        let t_pred = teacher
            .predict_keypoints(&batch.images)
            .map_err(PoseGapError::<S::Error, T::Error>::Teacher)?;
        let s_pred = match student.predict_keypoints(&batch.images) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, "student failed on a batch; skipped on both sides");
                last_student_error = Some(e);
                student_failures += 1;
                continue;
            }
        };

        // A backend that answered with the wrong rank, the wrong batch, or two different
        // point counts on the two sides is refused: every metric below indexes by point, and a
        // mis-chunked row would score coordinates against each other in the wrong order and
        // still produce a number.
        for (side, p) in [("teacher", &t_pred), ("student", &s_pred)] {
            if p.shape().len() != 4 || p.shape()[0] != batch.len() || p.shape()[3] != 3 {
                return Err(PoseGapError::Data(DataError::Shape(format!(
                    "{side} predicted {:?}, not [{}, M, K, 3]",
                    p.shape(),
                    batch.len()
                ))));
            }
        }
        if t_pred.shape()[2] != s_pred.shape()[2] {
            return Err(PoseGapError::Data(DataError::Shape(format!(
                "teacher predicted {} points per pose and the student {}",
                t_pred.shape()[2],
                s_pred.shape()[2]
            ))));
        }
        let points = t_pred.shape()[2];
        // One tensor, one topology, one point count for the whole batch.
        let kp = batch
            .keypoints
            .as_ref()
            .filter(|k| k.topology == cfg.protocol.topology && k.points_per_slot() == points);
        let kp = kp.ok_or_else(|| PoseGapError::Topology {
            id: batch.ids.first().cloned().unwrap_or_default(),
            want: cfg.protocol.topology,
            found: match &batch.keypoints {
                None => "no keypoints".to_string(),
                Some(k) => format!("`{}` with {} points", k.topology, k.points_per_slot()),
            },
        })?;
        for i in 0..batch.len() {
            // An example the batch carried no landmarks for is a block of `Absent` points
            // here, and `annotated_targets` drops it to `None`.
            let targets =
                pose::annotated_targets(kp.points.row(i), batch.boxes.row(i), points, factor)?;
            let s = pose::predicted_poses(s_pred.row(i), points);
            let t = pose::predicted_poses(t_pred.row(i), points);
            let as_targets: Vec<Option<PoseTarget>> = t
                .iter()
                .map(|p| p.clone().map(|p| PoseTarget::predicted(p, factor)))
                .collect();

            teacher_acc.add(&t, &targets)?;
            student_acc.add(&s, &targets)?;
            agreement_acc.add(&s, &as_targets)?;
            samples += 1;
        }
    }

    if samples == 0 {
        return Err(match last_student_error {
            Some(e) => PoseGapError::Student(e),
            None => PoseGapError::EmptyDataset,
        });
    }
    Ok(LivePoseGap {
        teacher: teacher_acc.metrics(),
        student: student_acc.metrics(),
        agreement: agreement_acc.metrics(),
        samples,
        objects: teacher_acc.objects,
        student_failures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::StepMetrics;
    use crate::pose::NmeNormaliser;
    use mocap_data::{Batch, Visibility};

    #[derive(Debug, thiserror::Error)]
    #[error("stub backend error: {0}")]
    struct StubError(String);

    /// Predicts one box per sample: the target box displaced by `offset`, so a student can be
    /// degraded by a known amount. Fails on every `fail_every`-th prediction.
    #[derive(Clone)]
    struct StubModel {
        offset: f32,
        fail_every: Option<usize>,
        calls: usize,
    }

    impl StubModel {
        fn exact() -> StubModel {
            StubModel::degraded(0.0)
        }

        fn degraded(offset: f32) -> StubModel {
            StubModel {
                offset,
                fail_every: None,
                calls: 0,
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

        // The gap only ever predicts; the two step methods are here to satisfy the trait.
        fn train_step(&mut self, b: &Batch, _lr: f32) -> Result<Option<StepMetrics>, StubError> {
            self.eval_step(b)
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
                out[i * 4..i * 4 + 4].copy_from_slice(&b.map(|v| v + self.offset));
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
                keypoints: None,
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

    // -----------------------------------------------------------------------------------
    // The same gap over pose metrics
    // -----------------------------------------------------------------------------------

    /// The toy topology the pose stubs below annotate: three points, so a hand-readable
    /// protocol can report all three metrics at once. The gap is topology-agnostic — the
    /// protocol only has to agree with what the examples declare.
    const TOY: &str = "toy3";
    const TOY_POINTS: usize = 3;

    /// A protocol reporting **all three** metrics, so the identical-backend property is
    /// asserted over every field at once. No real benchmark publishes all three for one
    /// topology ([`PoseProtocol`]'s presets each report one); this is a fixture.
    fn toy_protocol() -> PoseProtocol {
        PoseProtocol {
            topology: TOY,
            oks: Some(crate::pose::OksProtocol {
                sigmas: vec![0.05; TOY_POINTS],
                area_factor: crate::pose::COCO_BBOX_AREA_FACTOR,
            }),
            pckh: Some(crate::pose::PckhProtocol {
                head_segment: [0, 1],
                threshold: crate::pose::PCKH_THRESHOLD,
            }),
            nme: Some(NmeNormaliser::InterPoint { from: 0, to: 1 }),
        }
    }

    /// The three points of sample `i`, and the box they came with.
    fn toy_points(i: usize) -> ([f32; 9], mocap_data::BBox) {
        let x = 0.1 + 0.01 * i as f32;
        (
            [
                x,
                x,
                Visibility::Visible.code(),
                x + 0.3,
                x,
                Visibility::Visible.code(),
                x + 0.1,
                x + 0.2,
                Visibility::Visible.code(),
            ],
            mocap_data::BBox::from_xywh(x, x, 0.3, 0.2),
        )
    }

    /// Like the box stubs, the pose stub predicts from the *targets*, which it reads out of the
    /// synthetic image: the image of a pose example is its own `[K, 3]` row laid out as
    /// `[3, 1, K]`, which is exactly `3 * K` values.
    #[derive(Clone)]
    struct StubPose {
        offset: f32,
        fail_every: Option<usize>,
        calls: usize,
    }

    impl StubPose {
        fn degraded(offset: f32) -> StubPose {
            StubPose {
                offset,
                fail_every: None,
                calls: 0,
            }
        }

        fn exact() -> StubPose {
            StubPose::degraded(0.0)
        }
    }

    impl PoseBackend for StubPose {
        type Error = StubError;

        fn predict_keypoints(&mut self, images: &TensorF32) -> Result<TensorF32, StubError> {
            self.calls += 1;
            if self
                .fail_every
                .is_some_and(|n| self.calls.is_multiple_of(n))
            {
                return Err(StubError(format!("refusing call {}", self.calls)));
            }
            let n = images.shape()[0];
            let mut out = Vec::with_capacity(n * TOY_POINTS * 3);
            for i in 0..n {
                for p in images.row(i).as_chunks::<3>().0 {
                    // x, y displaced by a known amount; the third channel is a confidence and
                    // no metric reads it.
                    out.extend_from_slice(&[p[0] + self.offset, p[1] + self.offset, 1.0]);
                }
            }
            TensorF32::new(vec![n, 1, TOY_POINTS, 3], out).map_err(|e| StubError(e.to_string()))
        }
    }

    /// One slot, three labelled points, a box that contains them.
    struct ToyPoses {
        len: usize,
        topology: &'static str,
    }

    impl ToyPoses {
        fn new(len: usize) -> ToyPoses {
            ToyPoses { len, topology: TOY }
        }
    }

    impl Dataset for ToyPoses {
        type Item = Example;

        fn len(&self) -> usize {
            self.len
        }

        fn get(&self, i: usize) -> Result<Example, DataError> {
            let (row, b) = toy_points(i);
            Ok(Example {
                id: i.to_string(),
                image: TensorF32::new(vec![3, 1, TOY_POINTS], row.to_vec())?,
                boxes: TensorF32::new(vec![1, 4], b.to_array().to_vec())?,
                keypoints: Some(mocap_data::ExampleKeypoints {
                    topology: self.topology,
                    points: TensorF32::new(vec![1, TOY_POINTS, 3], row.to_vec())?,
                }),
            })
        }
    }

    fn pose_cfg() -> PoseGapConfig {
        PoseGapConfig {
            protocol: toy_protocol(),
            batch_size: 4,
        }
    }

    /// The property that matters, carried over from the box gap exactly: identical backends
    /// have no gap in *any* metric, and agree perfectly.
    ///
    /// "Perfectly" is four `1.0`s and a `0.0`, because NME is an error term
    /// ([`PoseMetricSet::PERFECT_AGREEMENT`]). Nothing here trains, and both sides are read
    /// through `predict_keypoints` — `mocap-burn`'s `BURN-2` found an eval-path reading of the
    /// same disagreement moves with converging BatchNorm statistics.
    #[test]
    fn the_pose_gap_is_exactly_zero_for_the_same_backend() {
        let (mut s, mut t) = (StubPose::exact(), StubPose::exact());
        let g = live_pose_gap(&mut s, &mut t, &ToyPoses::new(16), &pose_cfg()).unwrap();
        assert_eq!(
            g.gap(),
            PoseMetricSet {
                oks_ap: Some(0.0),
                oks_ar: Some(0.0),
                mean_oks: Some(0.0),
                pckh: Some(0.0),
                nme: Some(0.0),
            }
        );
        assert!(g.gap().is_zero());
        assert_eq!(g.agreement, PoseMetricSet::PERFECT_AGREEMENT);
        assert_eq!(g.teacher, g.student);
        assert_eq!(g.teacher.reported(), 5);
        assert_eq!(
            (g.samples, g.objects, g.student_failures),
            (16, 16, 0),
            "{g:?}"
        );
    }

    #[test]
    fn the_pose_gap_grows_as_the_student_is_degraded() {
        let mut t = StubPose::exact();
        let mut rows = Vec::new();
        // The head segment is 0.3 long, so PCKh's tolerance is 0.15 and a diagonal
        // displacement has to pass 0.106 before a point counts as wrong at all.
        for offset in [0.0, 0.05, 0.12, 0.2] {
            let mut s = StubPose::degraded(offset);
            let g = live_pose_gap(&mut s, &mut t, &ToyPoses::new(16), &pose_cfg()).unwrap();
            let (gap, agree) = (g.gap(), g.agreement);
            rows.push((
                gap.mean_oks.unwrap(),
                gap.pckh.unwrap(),
                gap.nme.unwrap(),
                agree.mean_oks.unwrap(),
                agree.nme.unwrap(),
            ));
        }
        // Every gap term rises (the student is behind), and the agreement moves away from
        // perfect on both a similarity and the error term.
        for (k, name) in [(0, "mean_oks"), (1, "pckh"), (2, "nme")] {
            let series: Vec<f32> = rows.iter().map(|r| [r.0, r.1, r.2, r.3, r.4][k]).collect();
            assert!(
                series.windows(2).all(|w| w[1] >= w[0]),
                "{name} gap is not monotone: {series:?}"
            );
            assert!(series[0] == 0.0 && *series.last().unwrap() > 0.0, "{name}");
        }
        assert!(rows.windows(2).all(|w| w[1].3 <= w[0].3), "{rows:?}");
        assert!(rows.windows(2).all(|w| w[1].4 >= w[0].4), "{rows:?}");
    }

    /// A protocol that reports one metric reports exactly one: the others are absent, not zero,
    /// and they have no row in the metrics log either.
    #[test]
    fn a_protocol_reports_only_the_metrics_it_defines() {
        let cfg = PoseGapConfig {
            protocol: PoseProtocol {
                topology: TOY,
                oks: None,
                pckh: None,
                nme: Some(NmeNormaliser::InterPoint { from: 0, to: 1 }),
            },
            batch_size: 4,
        };
        let g = live_pose_gap(
            &mut StubPose::degraded(0.01),
            &mut StubPose::exact(),
            &ToyPoses::new(8),
            &cfg,
        )
        .unwrap();
        assert_eq!(g.student.reported(), 1);
        assert!(g.student.nme.unwrap() > 0.0);
        assert_eq!(g.student.oks_ap, None);
        assert_eq!(g.gap().reported(), 1);

        let rows = g.metric_rows("live-pose", 2);
        assert_eq!(rows.len(), 5, "{rows:?}");
        assert!(
            rows.iter()
                .all(|r| r.metric.ends_with("_nme") || r.metric == "pose_student_failed_batches")
        );
    }

    #[test]
    fn pose_metric_rows_name_every_reported_number() {
        let g = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &ToyPoses::new(8),
            &pose_cfg(),
        )
        .unwrap();
        let rows = g.metric_rows("live-pose", 3);
        assert_eq!(rows.len(), 4 * POSE_METRIC_NAMES.len() + 1);
        assert!(rows.iter().all(|r| r.run == "live-pose" && r.epoch == 3));
        assert!(
            rows.iter()
                .any(|r| r.metric == "gap_oks_ap" && r.value == 0.0)
        );
        assert!(
            rows.iter()
                .any(|r| r.metric == "agreement_nme" && r.value == 0.0)
        );
        assert!(
            rows.iter()
                .any(|r| r.metric == "pose_student_failed_batches")
        );
    }

    #[test]
    fn a_pose_student_that_fails_on_some_batches_is_counted_not_fatal() {
        let mut s = StubPose {
            fail_every: Some(2),
            ..StubPose::exact()
        };
        let g = live_pose_gap(
            &mut s,
            &mut StubPose::exact(),
            &ToyPoses::new(16),
            &pose_cfg(),
        )
        .unwrap();
        assert_eq!((g.samples, g.student_failures), (8, 2));
        assert!(g.gap().is_zero());
    }

    #[test]
    fn a_pose_student_that_fails_on_every_batch_is_an_error() {
        let mut s = StubPose {
            fail_every: Some(1),
            ..StubPose::exact()
        };
        let r = live_pose_gap(
            &mut s,
            &mut StubPose::exact(),
            &ToyPoses::new(8),
            &pose_cfg(),
        );
        assert!(matches!(r, Err(PoseGapError::Student(_))), "{r:?}");
    }

    #[test]
    fn a_pose_teacher_failure_is_fatal() {
        let mut t = StubPose {
            fail_every: Some(1),
            ..StubPose::exact()
        };
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut t,
            &ToyPoses::new(8),
            &pose_cfg(),
        );
        assert!(matches!(r, Err(PoseGapError::Teacher(_))), "{r:?}");
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &ToyPoses::new(0),
            &pose_cfg(),
        );
        assert!(matches!(r, Err(PoseGapError::EmptyDataset)), "{r:?}");
    }

    /// Measuring a `coco17` protocol against `toy3` annotations would produce a number with
    /// another topology's normalisers, so it is refused by name instead.
    #[test]
    fn a_dataset_in_another_topology_is_refused_by_name() {
        let data = ToyPoses {
            len: 8,
            topology: "coco17",
        };
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &data,
            &pose_cfg(),
        );
        match r {
            Err(PoseGapError::Topology { want, found, .. }) => {
                assert_eq!(want, TOY);
                assert!(found.contains("coco17"), "{found}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// A detection corpus combined with a landmark one, `DATA-7`'s ordinary case: every second
    /// example carries no landmarks at all, so collation gives it a block of `Absent` points.
    struct HalfAnnotated(usize);

    impl Dataset for HalfAnnotated {
        type Item = Example;

        fn len(&self) -> usize {
            self.0
        }

        fn get(&self, i: usize) -> Result<Example, DataError> {
            let mut ex = ToyPoses::new(self.0).get(i)?;
            if !i.is_multiple_of(2) {
                ex.keypoints = None;
            }
            Ok(ex)
        }
    }

    /// The first of the two behaviour changes reading through the loader buys: an example from
    /// a landmark-free dataset is a block of `Absent` points, which the unlabelled-point
    /// filter drops to `None` — where reading `Example`s refused the whole run over it.
    ///
    /// What it costs is asserted too, because it is not nothing: an unannotated example is
    /// invisible to the correspondence metrics (PCKh, NME, read off a slot that has both a
    /// prediction and a target), but it is a *false positive* to OKS, which is a detection
    /// metric and counts a prediction with no ground truth against the predictor. So the
    /// absolute OKS-AP of a half-annotated corpus is lower than the same annotations alone —
    /// exactly halved here, for a side that was matching everything. The gap stays a fair
    /// comparison, because both sides collect the same unmatched detections, but the absolute
    /// OKS is not comparable across corpus mixtures. PCKh and NME are untouched: they are read
    /// off a slot that has both a prediction and a target, and an `Absent` block has neither.
    #[test]
    fn an_unannotated_example_arrives_as_absent_points_and_is_skipped() {
        let g = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &HalfAnnotated(16),
            &pose_cfg(),
        )
        .unwrap();
        // Every example is still a sample; only the annotated half is an object.
        assert_eq!(
            (g.samples, g.objects, g.student_failures),
            (16, 8, 0),
            "{g:?}"
        );
        assert!(g.gap().is_zero(), "{:?}", g.gap());
        assert_eq!(g.agreement, PoseMetricSet::PERFECT_AGREEMENT);

        // Degraded by a fixed offset, against the same eight annotations with nothing beside
        // them. `toy_points` gives every object the same 0.3 head segment, so a constant
        // offset scores every object identically and the two runs are comparable.
        let mixed = live_pose_gap(
            &mut StubPose::degraded(0.05),
            &mut StubPose::exact(),
            &HalfAnnotated(16),
            &pose_cfg(),
        )
        .unwrap();
        let all = live_pose_gap(
            &mut StubPose::degraded(0.05),
            &mut StubPose::exact(),
            &ToyPoses::new(16),
            &pose_cfg(),
        )
        .unwrap();
        assert_eq!(
            (mixed.student.pckh, mixed.student.nme),
            (all.student.pckh, all.student.nme),
            "the unannotated half is skipped, not scored as a miss"
        );
        assert_eq!(
            (mixed.teacher.pckh, mixed.teacher.nme),
            (all.teacher.pckh, all.teacher.nme)
        );
        // Half the examples are annotated, so the exact teacher's OKS precision is exactly
        // halved: every pose it predicts on an unannotated example is an unmatched detection.
        assert_eq!(
            (mixed.teacher.oks_ap, all.teacher.oks_ap),
            (Some(0.5), Some(1.0))
        );
        // At this offset the student matches nothing either way, so there is no drop left to
        // take: a corpus mixture can only lower an OKS that had matches to lose.
        assert_eq!(
            (mixed.student.oks_ap, all.student.oks_ap),
            (Some(0.0), Some(0.0))
        );
    }

    /// The second behaviour change, and the earliest of the three refusals: a dataset that
    /// *declares* two keypoint topologies is refused where the loader is built, before a
    /// single example is read, rather than on whichever batch first straddles the two members.
    #[test]
    fn a_dataset_declaring_two_topologies_is_refused_before_anything_is_read() {
        struct Declared {
            inner: ToyPoses,
            reads: std::sync::atomic::AtomicUsize,
        }

        impl Dataset for Declared {
            type Item = Example;

            fn len(&self) -> usize {
                self.inner.len()
            }

            fn keypoint_topologies(&self) -> Vec<&'static str> {
                vec![TOY, "coco17"]
            }

            fn get(&self, i: usize) -> Result<Example, DataError> {
                self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.inner.get(i)
            }
        }

        let data = Declared {
            inner: ToyPoses::new(16),
            reads: std::sync::atomic::AtomicUsize::new(0),
        };
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &data,
            &pose_cfg(),
        );
        match r {
            Err(PoseGapError::Data(DataError::Shape(m))) => {
                assert!(m.contains(TOY) && m.contains("coco17"), "{m}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            data.reads.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the declaration is refused before anything is read"
        );
    }

    /// A dataset that declares nothing — the default — cannot be refused at the loader, so
    /// collation is the backstop: the first batch that straddles two topologies fails there.
    #[test]
    fn a_batch_straddling_two_topologies_is_refused_at_collation() {
        struct Silent(usize);

        impl Dataset for Silent {
            type Item = Example;

            fn len(&self) -> usize {
                self.0
            }

            fn get(&self, i: usize) -> Result<Example, DataError> {
                let mut ex = ToyPoses::new(self.0).get(i)?;
                if !i.is_multiple_of(2) {
                    ex.keypoints.as_mut().unwrap().topology = "coco17";
                }
                Ok(ex)
            }
        }

        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &Silent(8),
            &pose_cfg(),
        );
        match r {
            Err(PoseGapError::Data(DataError::Shape(m))) => {
                assert!(m.contains(TOY) && m.contains("coco17"), "{m}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// Nothing annotated anywhere means no keypoints on the batch at all, and there is nothing
    /// to score a pose metric against. Refused, not skipped.
    #[test]
    fn a_dataset_with_no_landmarks_at_all_is_refused() {
        struct NoLandmarks(usize);

        impl Dataset for NoLandmarks {
            type Item = Example;

            fn len(&self) -> usize {
                self.0
            }

            fn get(&self, i: usize) -> Result<Example, DataError> {
                let mut ex = ToyPoses::new(self.0).get(i)?;
                ex.keypoints = None;
                Ok(ex)
            }
        }

        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut StubPose::exact(),
            &NoLandmarks(8),
            &pose_cfg(),
        );
        match r {
            Err(PoseGapError::Topology { found, .. }) => assert_eq!(found, "no keypoints"),
            other => panic!("{other:?}"),
        }
    }

    /// A backend whose output is not `[N, M, K, 3]` — or whose point count disagrees with the
    /// other side's — is refused, because a mis-chunked row still produces a number.
    #[test]
    fn a_pose_prediction_of_the_wrong_shape_is_refused() {
        struct WrongShape(usize);
        impl PoseBackend for WrongShape {
            type Error = StubError;
            fn predict_keypoints(&mut self, images: &TensorF32) -> Result<TensorF32, StubError> {
                let n = images.shape()[0];
                TensorF32::new(vec![n, 1, self.0, 3], vec![0.5; n * self.0 * 3])
                    .map_err(|e| StubError(e.to_string()))
            }
        }
        // Four points against the three the examples annotate.
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut WrongShape(4),
            &ToyPoses::new(8),
            &pose_cfg(),
        );
        assert!(matches!(r, Err(PoseGapError::Data(_))), "{r:?}");

        struct WrongRank;
        impl PoseBackend for WrongRank {
            type Error = StubError;
            fn predict_keypoints(&mut self, images: &TensorF32) -> Result<TensorF32, StubError> {
                let n = images.shape()[0];
                TensorF32::new(vec![n, TOY_POINTS, 3], vec![0.5; n * TOY_POINTS * 3])
                    .map_err(|e| StubError(e.to_string()))
            }
        }
        let r = live_pose_gap(
            &mut StubPose::exact(),
            &mut WrongRank,
            &ToyPoses::new(8),
            &pose_cfg(),
        );
        assert!(matches!(r, Err(PoseGapError::Data(_))), "{r:?}");
    }

    /// An object whose head segment is unlabelled is skipped, as MPII's own evaluation skips
    /// it, and the skip is counted rather than absorbed into the score.
    #[test]
    fn an_object_with_no_normaliser_is_skipped_and_counted() {
        let mut acc = PoseAccumulator::new(toy_protocol());
        let (row, b) = toy_points(0);
        let mut targets =
            crate::pose::annotated_targets(&row, &b.to_array(), TOY_POINTS, 0.53).unwrap();
        let points = targets[0].as_ref().unwrap().points.clone();
        targets[0].as_mut().unwrap().points[1].visibility = Visibility::Absent;

        acc.add(&[Some(points)], &targets).unwrap();
        assert_eq!((acc.pckh_skipped, acc.nme_skipped), (1, 1));
        let m = acc.metrics();
        assert_eq!((m.pckh, m.nme), (None, None));
        // OKS still has a normaliser of its own, so it is still reported.
        assert_eq!(m.mean_oks, Some(1.0));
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
