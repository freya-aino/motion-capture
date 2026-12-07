//! Keypoint metrics on plain points, independent of any framework: **OKS-AP**, **PCKh** and
//! **NME**.
//!
//! # Every normaliser is stated, because the normaliser *is* the metric
//!
//! All three numbers are a distance divided by a scale, and the scale is a convention of the
//! benchmark that publishes them. A metric computed with a different scale is not a worse
//! measurement of the same thing, it is a different number that happens to live in the same
//! range — plausible, monotone in the right direction, and not comparable to any published
//! figure. So each normaliser below is named, its source is named, and where this workspace
//! cannot reproduce the published one that is said outright rather than approximated silently.
//!
//! | Metric | Benchmark | Distance | Normaliser used here |
//! | --- | --- | --- | --- |
//! | OKS-AP | COCO keypoints | per-point Euclidean | per-keypoint `k_i = 2 σ_i` ([`COCO17_SIGMAS`]) and the object scale `s²` ([`OksProtocol::scale_sq`]) |
//! | PCKh | MPII Human Pose | per-point Euclidean | the **head segment**, `upper_neck`→`head_top` ([`PckhProtocol::mpii16`]) |
//! | NME | WFLW (and 300W) | mean per-point Euclidean | **inter-ocular**, the outer eye corners ([`WFLW_OUTER_EYE_CORNERS`]) |
//!
//! Three deviations from the published protocols, each deliberate:
//!
//! * **OKS object scale.** COCO's `s²` is the *segmentation* area of the person. No reader in
//!   this workspace produces segmentation masks, so `s²` is taken from the annotated box as
//!   `area * 0.53` ([`COCO_BBOX_AREA_FACTOR`]), the factor the common keypoint toolkits use for
//!   exactly this substitution. It is a substitution: an OKS-AP from here is not a COCO
//!   leaderboard number.
//! * **"AP" with no scores.** The detector emits unranked slots (`crate::eval` says the same
//!   about boxes), so there is no precision/recall curve to integrate. The AP that
//!   [`crate::gap::PoseAccumulator`] reports is the *mean over COCO's ten OKS thresholds*
//!   `0.50:0.05:0.95` ([`COCO_OKS_THRESHOLDS`]) of the precision at that threshold, and AR the
//!   same over recall. That is COCO's threshold averaging without
//!   COCO's score integration, and it is the part that is not comparable even once the scale
//!   is right.
//! * **PCKh head size.** MPII's own evaluation normalises by `0.6 ×` the diagonal of the
//!   annotated **head rectangle**. `mocap_data::mpii` reads no head rectangle (its records are
//!   16 joints, `joints_vis`, and optionally `center`/`scale`), so the normaliser here is the
//!   head *segment* — the distance from `upper_neck` to `head_top`, both of which the joint
//!   list does carry. [`head_size_from_head_rect`] is there for a caller that has the
//!   rectangle; nothing in this workspace does yet.
//!
//! # What is accumulated over what
//!
//! * OKS-AP and AR accumulate true/false positives per threshold over every object in the
//!   evaluation set, so they are micro-averaged, as COCO's are.
//! * PCKh accumulates correct points over labelled points, micro-averaged over points — the
//!   per-joint table MPII publishes is the same counts split by index.
//! * NME is the mean of the *per-object* NME, macro-averaged over objects, which is how WFLW
//!   and 300W report it. A per-point micro-average is a different number whenever objects have
//!   different numbers of labelled points: it weights the objects by how much of them was
//!   annotated, and the published figures do not.

use mocap_data::{BBox, DataError, Keypoint, Visibility};

/// COCO's published per-keypoint standard deviations, in `mocap_core::topology::COCO_17`
/// order. The OKS falloff uses `k_i = 2 σ_i`, which is COCO's own definition.
pub const COCO17_SIGMAS: [f32; 17] = [
    0.026, // nose
    0.025, // left_eye
    0.025, // right_eye
    0.035, // left_ear
    0.035, // right_ear
    0.079, // left_shoulder
    0.079, // right_shoulder
    0.072, // left_elbow
    0.072, // right_elbow
    0.062, // left_wrist
    0.062, // right_wrist
    0.107, // left_hip
    0.107, // right_hip
    0.087, // left_knee
    0.087, // right_knee
    0.089, // left_ankle
    0.089, // right_ankle
];

/// Box area to OKS object scale `s²`. See the module docs: COCO's `s²` is a segmentation
/// area, this workspace has only boxes, and `0.53` is the substitution factor.
pub const COCO_BBOX_AREA_FACTOR: f32 = 0.53;

/// COCO's ten OKS thresholds, `0.50:0.05:0.95`.
pub const COCO_OKS_THRESHOLDS: [f32; 10] =
    [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];

/// `upper_neck` in `mocap_core::flip::MPII16_NAMES`, the lower end of the head segment.
pub const MPII_UPPER_NECK: usize = 8;
/// `head_top` in `mocap_core::flip::MPII16_NAMES`, the upper end of the head segment.
pub const MPII_HEAD_TOP: usize = 9;
/// MPII's own head size: this times the head rectangle's diagonal. Used by
/// [`head_size_from_head_rect`] only; no reader here produces the rectangle.
pub const MPII_HEAD_RECT_FACTOR: f32 = 0.6;
/// PCKh's conventional tolerance: a point is correct within half a head.
pub const PCKH_THRESHOLD: f32 = 0.5;

/// The outer eye corners of `wflw98`, which is what WFLW's inter-ocular NME divides by.
///
/// They are the two ends of one mirrored pair: `mocap_core::flip`'s `wflw98` map sends 60 to
/// 72, so these are the same landmark on the two sides of the face. The test
/// `wflw_eye_corners_are_a_mirrored_pair` pins that against the map rather than trusting the
/// two numbers typed here.
pub const WFLW_OUTER_EYE_CORNERS: [usize; 2] = [60, 72];
/// WFLW's two pupil centres, the inter-pupil normaliser's ends.
pub const WFLW_PUPILS: [usize; 2] = [96, 97];

/// Anything that makes a keypoint metric undefined rather than merely bad.
///
/// Every variant is a case where returning a number would be the failure: a length mismatch
/// means the points are not the topology the sigmas are for, and a zero normaliser means the
/// scale the metric divides by does not exist on this object.
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
pub enum PoseError {
    #[error(
        "{what}: {predicted} predicted points against {target} target points and {expected} \
         per-point parameters — all three must be the same topology"
    )]
    Length {
        what: &'static str,
        predicted: usize,
        target: usize,
        expected: usize,
    },
    #[error("{what}: no labelled target point, so there is nothing to score")]
    NoLabelledPoints { what: &'static str },
    #[error("{what}: normaliser is {value}, which is not a positive scale")]
    Normaliser { what: &'static str, value: f32 },
    #[error("{what}: point index {index} is out of range for {points} points")]
    Index {
        what: &'static str,
        index: usize,
        points: usize,
    },
}

fn distance(a: Keypoint, b: Keypoint) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn point(what: &'static str, points: &[Keypoint], index: usize) -> Result<Keypoint, PoseError> {
    points.get(index).copied().ok_or(PoseError::Index {
        what,
        index,
        points: points.len(),
    })
}

/// One object a prediction is scored against: its points plus the scales the three metrics
/// divide by, all of which are properties of the *object*, not of whoever predicted it.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseTarget {
    /// Points in the protocol's topology order; an unlabelled point is skipped by every metric.
    pub points: Vec<Keypoint>,
    /// OKS object scale `s²`.
    pub scale_sq: f32,
    /// The box the points came with, for [`NmeNormaliser::BoxSize`].
    pub bounds: BBox,
}

impl PoseTarget {
    /// A ground-truth object: the scale comes from its annotated box.
    pub fn annotated(points: Vec<Keypoint>, bounds: BBox, area_factor: f32) -> PoseTarget {
        PoseTarget {
            points,
            scale_sq: bounds.area() * area_factor,
            bounds,
        }
    }

    /// A *predicted* object used as the target — what the agreement term of the Live gap
    /// scores a student against. There is no annotation, so the box is the tight bounds of the
    /// predicted points and every point counts as labelled. This is what makes the agreement
    /// defined on a Take with no ground truth at all, exactly as the box agreement is; it also
    /// means an agreement scale is not the gap's scale and the two OKS numbers are not the
    /// same measurement.
    pub fn predicted(points: Vec<Keypoint>, area_factor: f32) -> PoseTarget {
        let points: Vec<Keypoint> = points
            .into_iter()
            .map(|k| Keypoint::new(k.x, k.y, Visibility::Visible))
            .collect();
        let bounds = Keypoint::bounds(&points).unwrap_or_default();
        PoseTarget {
            points,
            scale_sq: bounds.area() * area_factor,
            bounds,
        }
    }

    fn labelled(&self) -> impl Iterator<Item = (usize, Keypoint)> + '_ {
        self.points
            .iter()
            .enumerate()
            .filter(|(_, k)| k.visibility.is_labelled())
            .map(|(i, k)| (i, *k))
    }
}

/// How OKS is computed: the per-keypoint sigmas and where the object scale comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct OksProtocol {
    /// One `σ` per point of the topology; the falloff uses `k = 2σ`.
    pub sigmas: Vec<f32>,
    /// Box area to object scale `s²` (see [`COCO_BBOX_AREA_FACTOR`]).
    pub area_factor: f32,
}

impl OksProtocol {
    /// COCO's own sigmas with the box-area substitution for `s²`.
    pub fn coco17() -> OksProtocol {
        OksProtocol {
            sigmas: COCO17_SIGMAS.to_vec(),
            area_factor: COCO_BBOX_AREA_FACTOR,
        }
    }

    /// The object scale `s²` of a box under this protocol.
    pub fn scale_sq(&self, b: BBox) -> f32 {
        b.area() * self.area_factor
    }
}

/// Object keypoint similarity of one predicted pose against one target, in `[0, 1]`.
///
/// `OKS = mean over labelled target points of exp(-d² / (2 s² k²))`, `k = 2σ` — COCO's
/// definition, with the unlabelled points skipped rather than scored as misses.
pub fn oks(
    predicted: &[Keypoint],
    target: &PoseTarget,
    protocol: &OksProtocol,
) -> Result<f32, PoseError> {
    if predicted.len() != target.points.len() || predicted.len() != protocol.sigmas.len() {
        return Err(PoseError::Length {
            what: "oks",
            predicted: predicted.len(),
            target: target.points.len(),
            expected: protocol.sigmas.len(),
        });
    }
    // Zero, negative and NaN all mean the same thing here: there is no scale.
    if !target.scale_sq.is_finite() || target.scale_sq <= 0.0 {
        return Err(PoseError::Normaliser {
            what: "oks object scale",
            value: target.scale_sq,
        });
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (i, g) in target.labelled() {
        let k = 2.0 * protocol.sigmas[i];
        // A zero sigma is a per-point normaliser that does not exist; left to the arithmetic it
        // would divide by zero and read back as a *perfect* miss-free score of 0 or NaN.
        if !k.is_finite() || k <= 0.0 {
            return Err(PoseError::Normaliser {
                what: "oks keypoint sigma",
                value: protocol.sigmas[i],
            });
        }
        let d2 = (predicted[i].x - g.x).powi(2) + (predicted[i].y - g.y).powi(2);
        sum += (-(d2 as f64) / (2.0 * target.scale_sq as f64 * (k as f64).powi(2))).exp();
        count += 1;
    }
    if count == 0 {
        return Err(PoseError::NoLabelledPoints { what: "oks" });
    }
    Ok((sum / count as f64) as f32)
}

/// Greedy one-to-one matching of predicted poses against targets by descending OKS, at one
/// threshold. The same scheme [`crate::eval::match_boxes`] uses on boxes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseMatches {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
    oks_sum: f64,
}

impl PoseMatches {
    pub fn precision(&self) -> f32 {
        ratio(self.tp, self.tp + self.fp)
    }

    pub fn recall(&self) -> f32 {
        ratio(self.tp, self.tp + self.fn_)
    }

    /// Mean OKS over matched pairs.
    pub fn mean_matched_oks(&self) -> f32 {
        if self.tp == 0 {
            0.0
        } else {
            (self.oks_sum / self.tp as f64) as f32
        }
    }

    pub fn merge(&mut self, other: PoseMatches) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fn_ += other.fn_;
        self.oks_sum += other.oks_sum;
    }
}

fn ratio(a: usize, b: usize) -> f32 {
    if b == 0 { 0.0 } else { a as f32 / b as f32 }
}

/// Every pairwise OKS between the predictions and the targets of one sample, `[pred][target]`.
///
/// Computed once and matched at every threshold, because the ten thresholds of
/// [`COCO_OKS_THRESHOLDS`] are ten matchings over the same similarity table.
pub fn oks_table(
    predicted: &[Vec<Keypoint>],
    targets: &[PoseTarget],
    protocol: &OksProtocol,
) -> Result<Vec<Vec<f32>>, PoseError> {
    predicted
        .iter()
        .map(|p| targets.iter().map(|t| oks(p, t, protocol)).collect())
        .collect()
}

/// Matches an [`oks_table`] at one threshold.
pub fn match_oks_table(table: &[Vec<f32>], targets: usize, threshold: f32) -> PoseMatches {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (i, row) in table.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v >= threshold {
                pairs.push((v, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut used_p, mut used_t) = (vec![false; table.len()], vec![false; targets]);
    let mut m = PoseMatches::default();
    for (v, i, j) in pairs {
        if !used_p[i] && !used_t[j] {
            used_p[i] = true;
            used_t[j] = true;
            m.tp += 1;
            m.oks_sum += v as f64;
        }
    }
    m.fp = table.len() - m.tp;
    m.fn_ = targets - m.tp;
    m
}

/// How PCKh normalises: the head segment and the tolerance as a fraction of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PckhProtocol {
    /// The two point indices whose distance is the head size.
    pub head_segment: [usize; 2],
    /// A point is correct within `threshold * head_size`.
    pub threshold: f32,
}

impl PckhProtocol {
    /// MPII's joints with the `upper_neck`→`head_top` segment at the conventional `0.5`.
    pub fn mpii16() -> PckhProtocol {
        PckhProtocol {
            head_segment: [MPII_UPPER_NECK, MPII_HEAD_TOP],
            threshold: PCKH_THRESHOLD,
        }
    }

    /// The head size of one target: the length of its head segment. Both ends must be
    /// labelled — a head size guessed from an unlabelled point is the normaliser being wrong.
    pub fn head_size(&self, target: &PoseTarget) -> Result<f32, PoseError> {
        let [a, b] = self.head_segment;
        let (pa, pb) = (
            point("pckh head segment", &target.points, a)?,
            point("pckh head segment", &target.points, b)?,
        );
        if !pa.visibility.is_labelled() || !pb.visibility.is_labelled() {
            return Err(PoseError::NoLabelledPoints {
                what: "pckh head segment",
            });
        }
        let d = distance(pa, pb);
        if !d.is_finite() || d <= 0.0 {
            return Err(PoseError::Normaliser {
                what: "pckh head size",
                value: d,
            });
        }
        Ok(d)
    }
}

/// MPII's published head size for a caller that has the head rectangle:
/// [`MPII_HEAD_RECT_FACTOR`] times its diagonal. No reader in this workspace produces the
/// rectangle, which is why [`PckhProtocol::mpii16`] uses the head segment instead.
pub fn head_size_from_head_rect(rect: BBox) -> f32 {
    MPII_HEAD_RECT_FACTOR * (rect.width().powi(2) + rect.height().powi(2)).sqrt()
}

/// Correct labelled points and the labelled points there were, for one pose.
///
/// A point is correct when `d <= threshold * head_size`; the boundary counts, as MPII's own
/// evaluation does.
pub fn pckh_counts(
    predicted: &[Keypoint],
    target: &PoseTarget,
    protocol: &PckhProtocol,
) -> Result<(usize, usize), PoseError> {
    if predicted.len() != target.points.len() {
        return Err(PoseError::Length {
            what: "pckh",
            predicted: predicted.len(),
            target: target.points.len(),
            expected: target.points.len(),
        });
    }
    let tolerance = protocol.threshold * protocol.head_size(target)?;
    let mut correct = 0usize;
    let mut total = 0usize;
    for (i, g) in target.labelled() {
        if distance(predicted[i], g) <= tolerance {
            correct += 1;
        }
        total += 1;
    }
    if total == 0 {
        return Err(PoseError::NoLabelledPoints { what: "pckh" });
    }
    Ok((correct, total))
}

/// PCKh of one pose: the fraction of its labelled points that are correct.
pub fn pckh(
    predicted: &[Keypoint],
    target: &PoseTarget,
    protocol: &PckhProtocol,
) -> Result<f32, PoseError> {
    let (correct, total) = pckh_counts(predicted, target, protocol)?;
    Ok(correct as f32 / total as f32)
}

/// What NME divides the mean point error by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NmeNormaliser {
    /// The distance between two target points. WFLW's **inter-ocular** normaliser is the outer
    /// eye corners ([`WFLW_OUTER_EYE_CORNERS`]); its inter-pupil variant is [`WFLW_PUPILS`],
    /// and the two give different numbers for the same predictions, so which one a figure used
    /// has to be stated with it.
    InterPoint { from: usize, to: usize },
    /// `sqrt(w * h)` of the target's box — the "bounding box" normaliser reported where a
    /// topology has no eye corners. For an annotated target that box is the annotation's; for a
    /// predicted one (the Live gap's agreement term) it is the bounds of the predicted points,
    /// which is a different scale and makes the two NME numbers different measurements.
    BoxSize,
}

impl NmeNormaliser {
    /// WFLW's inter-ocular normaliser.
    pub fn wflw_inter_ocular() -> NmeNormaliser {
        let [from, to] = WFLW_OUTER_EYE_CORNERS;
        NmeNormaliser::InterPoint { from, to }
    }

    /// WFLW's inter-pupil normaliser.
    pub fn wflw_inter_pupil() -> NmeNormaliser {
        let [from, to] = WFLW_PUPILS;
        NmeNormaliser::InterPoint { from, to }
    }

    /// The scale itself, for one target.
    pub fn scale(&self, target: &PoseTarget) -> Result<f32, PoseError> {
        let value = match *self {
            NmeNormaliser::InterPoint { from, to } => {
                let (a, b) = (
                    point("nme normaliser", &target.points, from)?,
                    point("nme normaliser", &target.points, to)?,
                );
                if !a.visibility.is_labelled() || !b.visibility.is_labelled() {
                    return Err(PoseError::NoLabelledPoints {
                        what: "nme normaliser",
                    });
                }
                distance(a, b)
            }
            NmeNormaliser::BoxSize => {
                (target.bounds.width().max(0.0) * target.bounds.height().max(0.0)).sqrt()
            }
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(PoseError::Normaliser {
                what: "nme normaliser",
                value,
            });
        }
        Ok(value)
    }
}

/// Normalised mean error of one pose: the mean Euclidean error over its labelled points,
/// divided by the normaliser. Lower is better and `0.0` is exact — it is an **error**, not a
/// similarity, which is why the Live gap subtracts it the other way round.
pub fn nme(
    predicted: &[Keypoint],
    target: &PoseTarget,
    normaliser: NmeNormaliser,
) -> Result<f32, PoseError> {
    if predicted.len() != target.points.len() {
        return Err(PoseError::Length {
            what: "nme",
            predicted: predicted.len(),
            target: target.points.len(),
            expected: target.points.len(),
        });
    }
    let scale = normaliser.scale(target)?;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (i, g) in target.labelled() {
        sum += distance(predicted[i], g) as f64;
        count += 1;
    }
    if count == 0 {
        return Err(PoseError::NoLabelledPoints { what: "nme" });
    }
    Ok((sum / count as f64) as f32 / scale)
}

/// Which of the three metrics a head is scored by, and how each one normalises.
///
/// Every part is optional and a part that is `None` is **not reported**, rather than reported
/// with a substituted normaliser. That is the point of the type: `coco17` has published
/// sigmas and no head segment, `mpii16` has a head segment and no published sigmas, `wflw98`
/// has eye corners and neither of the other two. Filling a gap by reusing another benchmark's
/// convention is exactly the failure this module is written to avoid.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseProtocol {
    /// The topology the points are in, as a `mocap_core::flip` id.
    pub topology: &'static str,
    pub oks: Option<OksProtocol>,
    pub pckh: Option<PckhProtocol>,
    pub nme: Option<NmeNormaliser>,
}

impl PoseProtocol {
    /// COCO's 17 body keypoints: OKS-AP only.
    pub fn coco17() -> PoseProtocol {
        PoseProtocol {
            topology: mocap_core::topology::COCO_17,
            oks: Some(OksProtocol::coco17()),
            pckh: None,
            nme: None,
        }
    }

    /// MPII's 16 body joints: PCKh only. MPII publishes no per-keypoint sigmas, so there is no
    /// OKS here, and "the COCO sigmas reindexed" would be a different metric wearing the name.
    pub fn mpii16() -> PoseProtocol {
        PoseProtocol {
            topology: mocap_core::flip::MPII_16,
            oks: None,
            pckh: Some(PckhProtocol::mpii16()),
            nme: None,
        }
    }

    /// WFLW's 98 facial landmarks: inter-ocular NME only.
    pub fn wflw98() -> PoseProtocol {
        PoseProtocol {
            topology: mocap_core::flip::WFLW_98,
            oks: None,
            pckh: None,
            nme: Some(NmeNormaliser::wflw_inter_ocular()),
        }
    }

    /// Box area to OKS object scale, or `0.0` when this protocol reports no OKS.
    pub fn area_factor(&self) -> f32 {
        self.oks.as_ref().map_or(0.0, |o| o.area_factor)
    }
}

/// Poses of one `[M, K, 3]` sample row of a [`crate::backend::PoseBackend`]'s output, slot by
/// slot. A slot whose `3 * K` values are all zero is padding and reads back as `None`, the same
/// "no annotation" a zero-area box slot means.
///
/// The result is **slot-aligned**: index `m` is slot `m`, not the `m`-th non-padding pose, which
/// is what lets PCKh and NME pair a prediction with the annotation of the same slot.
pub fn predicted_poses(row: &[f32], points: usize) -> Vec<Option<Vec<Keypoint>>> {
    row.chunks_exact(points * 3)
        .map(|slot| {
            if slot.iter().all(|v| *v == 0.0) {
                return None;
            }
            Some(
                slot.as_chunks::<3>()
                    .0
                    .iter()
                    // The third channel is a confidence, not a visibility code, and no metric
                    // here reads it: a predicted point is a coordinate and nothing else.
                    .map(|p| Keypoint::new(p[0], p[1], Visibility::Visible))
                    .collect(),
            )
        })
        .collect()
}

/// Targets of one sample from its `[M, K, 3]` keypoint row and `[M, 4]` box row, slot-aligned
/// like [`predicted_poses`].
///
/// A slot is a target only if its box has area (the same `MIN_AREA` rule
/// [`crate::eval::slots_to_boxes`] uses) **and** at least one of its points is labelled: a
/// padded slot and a boxed object with no keypoint annotation are both "nothing to score here",
/// and scoring either would count a prediction wrong for matching an absent annotation.
pub fn annotated_targets(
    points_row: &[f32],
    boxes_row: &[f32],
    points: usize,
    area_factor: f32,
) -> Result<Vec<Option<PoseTarget>>, DataError> {
    let slots = boxes_row.len() / 4;
    if points_row.len() != slots * points * 3 {
        return Err(DataError::Shape(format!(
            "keypoint row of {} values is not {slots} slots of {points} points",
            points_row.len()
        )));
    }
    let mut out = Vec::with_capacity(slots);
    for (m, slot) in points_row.chunks_exact(points * 3).enumerate() {
        let b = BBox::from_array([
            boxes_row[m * 4],
            boxes_row[m * 4 + 1],
            boxes_row[m * 4 + 2],
            boxes_row[m * 4 + 3],
        ]);
        let mut decoded = Vec::with_capacity(points);
        for p in slot.as_chunks::<3>().0 {
            decoded.push(Keypoint::new(p[0], p[1], Visibility::from_coco(p[2])?));
        }
        let labelled = decoded.iter().any(|k| k.visibility.is_labelled());
        out.push(
            (b.area() > crate::eval::MIN_AREA && labelled)
                .then(|| PoseTarget::annotated(decoded, b, area_factor)),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visible(points: &[(f32, f32)]) -> Vec<Keypoint> {
        points
            .iter()
            .map(|&(x, y)| Keypoint::new(x, y, Visibility::Visible))
            .collect()
    }

    fn target(points: &[(f32, f32)], scale_sq: f32) -> PoseTarget {
        PoseTarget {
            points: visible(points),
            scale_sq,
            bounds: Keypoint::bounds(&visible(points)).unwrap(),
        }
    }

    fn two_point_oks() -> OksProtocol {
        OksProtocol {
            sigmas: vec![0.05, 0.05],
            area_factor: COCO_BBOX_AREA_FACTOR,
        }
    }

    /// Hand-computed. `σ = 0.05` so `k = 2σ = 0.1`; `s² = 1`. Point 0 is exact, so its term is
    /// `exp(0) = 1`. Point 1 is displaced by `d = 0.1` in `x` alone, so its exponent is
    /// `-d² / (2 s² k²) = -0.01 / (2 · 1 · 0.01) = -0.5` and its term is
    /// `exp(-0.5) = 0.6065306597`. OKS is their mean, `(1 + 0.6065306597) / 2 = 0.8032653299`.
    #[test]
    fn oks_of_a_hand_computed_displacement() {
        let t = target(&[(0.2, 0.3), (0.6, 0.3)], 1.0);
        let p = visible(&[(0.2, 0.3), (0.7, 0.3)]);
        let got = oks(&p, &t, &two_point_oks()).unwrap();
        assert!(
            (got - 0.803_265_3).abs() < 1e-6,
            "{got} is not the hand-computed 0.8032653"
        );
    }

    /// Hand-computed against COCO's *own* numbers, which is what pins the sigma table, the
    /// `k = 2σ` convention and the `0.53` area substitution together.
    ///
    /// The target is a 100 × 100 box, so `s² = 10000 · 0.53 = 5300` and `s = 72.8010989`. Only
    /// the nose is labelled, `σ₀ = 0.026`, so `k₀ = 0.052` and the displacement that puts the
    /// exponent at exactly `-0.5` is `d = s · k₀ = 72.8010989 · 0.052 = 3.785657`. OKS over a
    /// single labelled point is then `exp(-0.5) = 0.6065306597`.
    #[test]
    fn oks_with_cocos_own_sigmas_and_scale() {
        let protocol = OksProtocol::coco17();
        let box_ = BBox::from_xywh(10.0, 20.0, 100.0, 100.0);
        assert!((protocol.scale_sq(box_) - 5300.0).abs() < 1e-2);

        let mut points = vec![Keypoint::new(50.0, 60.0, Visibility::Absent); 17];
        points[0] = Keypoint::new(50.0, 60.0, Visibility::Visible);
        let t = PoseTarget::annotated(points, box_, protocol.area_factor);

        let d = 5300.0f32.sqrt() * 0.052;
        assert!((d - 3.785_657).abs() < 1e-5, "{d}");
        let mut p = vec![Keypoint::new(50.0, 60.0, Visibility::Visible); 17];
        p[0] = Keypoint::new(50.0 + d, 60.0, Visibility::Visible);

        let got = oks(&p, &t, &protocol).unwrap();
        assert!(
            (got - 0.606_530_7).abs() < 1e-6,
            "{got} is not the hand-computed exp(-0.5)"
        );
    }

    #[test]
    fn a_zero_sigma_is_an_error_not_a_perfect_score() {
        let protocol = OksProtocol {
            sigmas: vec![0.05, 0.0],
            area_factor: COCO_BBOX_AREA_FACTOR,
        };
        let t = target(&[(0.2, 0.3), (0.6, 0.3)], 1.0);
        assert_eq!(
            oks(&t.points, &t, &protocol),
            Err(PoseError::Normaliser {
                what: "oks keypoint sigma",
                value: 0.0
            })
        );
    }

    #[test]
    fn oks_is_one_for_an_exact_prediction_and_falls_with_distance() {
        let t = target(&[(0.2, 0.3), (0.6, 0.3)], 1.0);
        assert_eq!(oks(&t.points, &t, &two_point_oks()).unwrap(), 1.0);
        let mut last = 1.0;
        for d in [0.05, 0.1, 0.2, 0.4] {
            let v = oks(
                &visible(&[(0.2 + d, 0.3), (0.6, 0.3)]),
                &t,
                &two_point_oks(),
            )
            .unwrap();
            assert!(v < last, "{v} did not fall below {last}");
            last = v;
        }
    }

    #[test]
    fn oks_skips_unlabelled_points_rather_than_scoring_them() {
        let protocol = two_point_oks();
        let mut t = target(&[(0.2, 0.3), (0.6, 0.3)], 1.0);
        t.points[1].visibility = Visibility::Absent;
        // Point 1 is wrong by a mile and does not count, so the OKS is point 0's alone.
        let p = visible(&[(0.2, 0.3), (9.0, 9.0)]);
        assert_eq!(oks(&p, &t, &protocol).unwrap(), 1.0);

        t.points[0].visibility = Visibility::Absent;
        assert_eq!(
            oks(&p, &t, &protocol),
            Err(PoseError::NoLabelledPoints { what: "oks" })
        );
    }

    #[test]
    fn a_wrong_length_or_a_zero_scale_is_an_error_not_a_number() {
        let protocol = two_point_oks();
        let t = target(&[(0.2, 0.3), (0.6, 0.3)], 1.0);
        assert!(matches!(
            oks(&visible(&[(0.2, 0.3)]), &t, &protocol),
            Err(PoseError::Length { .. })
        ));
        let flat = target(&[(0.2, 0.3), (0.6, 0.3)], 0.0);
        assert!(matches!(
            oks(&flat.points, &flat, &protocol),
            Err(PoseError::Normaliser { .. })
        ));
    }

    /// Hand-computed. Two predictions, two targets, both at `s² = 1` with `k = 0.1`.
    /// Prediction 0 is exact against target 0 (OKS 1.0) and far from target 1. Prediction 1 is
    /// the `0.8032653` case against target 1. So at threshold `0.50` both match: `tp = 2`,
    /// `fp = 0`, `fn = 0`, mean OKS `(1 + 0.8032653) / 2 = 0.9016327`. At `0.85` only the
    /// exact pair survives: `tp = 1`, `fp = 1`, `fn = 1`.
    #[test]
    fn oks_matching_is_one_to_one_at_a_hand_computed_threshold() {
        let protocol = two_point_oks();
        let targets = vec![
            target(&[(0.2, 0.3), (0.6, 0.3)], 1.0),
            target(&[(5.2, 5.3), (5.6, 5.3)], 1.0),
        ];
        let predicted = vec![
            visible(&[(0.2, 0.3), (0.6, 0.3)]),
            visible(&[(5.2, 5.3), (5.7, 5.3)]),
        ];
        let table = oks_table(&predicted, &targets, &protocol).unwrap();

        let m = match_oks_table(&table, targets.len(), 0.50);
        assert_eq!((m.tp, m.fp, m.fn_), (2, 0, 0));
        assert!((m.mean_matched_oks() - 0.901_632_7).abs() < 1e-6);
        assert_eq!((m.precision(), m.recall()), (1.0, 1.0));

        let m = match_oks_table(&table, targets.len(), 0.85);
        assert_eq!((m.tp, m.fp, m.fn_), (1, 1, 1));
        assert_eq!((m.precision(), m.recall()), (0.5, 0.5));
    }

    /// Hand-computed. The head segment runs from `upper_neck` `(0.5, 0.5)` to `head_top`
    /// `(0.5, 0.25)`, so the head size is `0.25` and the tolerance at `0.5` is `0.125`. Of the
    /// four labelled points the errors are `0.0`, `0.0625`, `0.125` (exactly on the boundary,
    /// which counts) and `0.25`, so PCKh is `3 / 4 = 0.75`. Every coordinate is an exact binary
    /// fraction, so the boundary case is the boundary and not a rounding of it.
    #[test]
    fn pckh_against_a_hand_computed_head_segment() {
        let protocol = PckhProtocol {
            head_segment: [0, 1],
            threshold: PCKH_THRESHOLD,
        };
        let t = target(
            &[(0.5, 0.5), (0.5, 0.25), (0.25, 0.75), (0.75, 0.75)],
            1.0, // unused: PCKh does not read the object scale
        );
        assert_eq!(protocol.head_size(&t).unwrap(), 0.25);

        let p = visible(&[
            (0.5, 0.5),     // error 0.0000
            (0.5625, 0.25), // error 0.0625
            (0.375, 0.75),  // error 0.1250, exactly the tolerance
            (0.75, 1.0),    // error 0.2500
        ]);
        assert_eq!(pckh_counts(&p, &t, &protocol).unwrap(), (3, 4));
        assert_eq!(pckh(&p, &t, &protocol).unwrap(), 0.75);
    }

    #[test]
    fn mpiis_head_segment_is_upper_neck_to_head_top() {
        let names = mocap_core::flip::MPII16_NAMES;
        let [a, b] = PckhProtocol::mpii16().head_segment;
        assert_eq!((names[a], names[b]), ("upper_neck", "head_top"));
    }

    /// The published MPII normaliser, kept as a function for a caller that has the rectangle.
    /// A 30 × 40 head rectangle has a 50-unit diagonal, so the head size is `0.6 · 50 = 30`.
    #[test]
    fn the_published_head_rect_normaliser_is_six_tenths_of_the_diagonal() {
        let size = head_size_from_head_rect(BBox::from_xywh(0.0, 0.0, 30.0, 40.0));
        assert!((size - 30.0).abs() < 1e-5, "{size}");
    }

    #[test]
    fn an_unlabelled_or_degenerate_head_segment_is_an_error() {
        let protocol = PckhProtocol {
            head_segment: [0, 1],
            threshold: PCKH_THRESHOLD,
        };
        let mut t = target(&[(0.5, 0.5), (0.5, 0.25)], 1.0);
        t.points[1].visibility = Visibility::Absent;
        assert_eq!(
            protocol.head_size(&t),
            Err(PoseError::NoLabelledPoints {
                what: "pckh head segment"
            })
        );

        let flat = target(&[(0.5, 0.5), (0.5, 0.5)], 1.0);
        assert!(matches!(
            protocol.head_size(&flat),
            Err(PoseError::Normaliser { .. })
        ));

        let short = target(&[(0.5, 0.5)], 1.0);
        assert!(matches!(
            protocol.head_size(&short),
            Err(PoseError::Index { index: 1, .. })
        ));
    }

    /// Hand-computed. The normaliser is the distance between target points 0 and 1,
    /// `(0.0, 0.0)` to `(0.5, 0.0)`, which is `0.5`. The four point errors are `0.0`, `0.0`,
    /// `0.05` (a 3-4-5 displacement of `(0.03, 0.04)`) and `0.1`, so the mean error is
    /// `0.15 / 4 = 0.0375` and NME is `0.0375 / 0.5 = 0.075`.
    #[test]
    fn nme_against_a_hand_computed_inter_point_normaliser() {
        let t = target(&[(0.0, 0.0), (0.5, 0.0), (0.2, 0.4), (0.3, 0.6)], 1.0);
        let norm = NmeNormaliser::InterPoint { from: 0, to: 1 };
        assert_eq!(norm.scale(&t).unwrap(), 0.5);

        let p = visible(&[(0.0, 0.0), (0.5, 0.0), (0.23, 0.44), (0.3, 0.7)]);
        let got = nme(&p, &t, norm).unwrap();
        assert!((got - 0.075).abs() < 1e-6, "{got} is not 0.075");
        assert_eq!(nme(&t.points, &t, norm).unwrap(), 0.0);
    }

    /// The box normaliser is `sqrt(w · h)`: a 2 × 8 box normalises by 4.
    #[test]
    fn the_box_normaliser_is_the_geometric_mean_of_the_sides() {
        let t = PoseTarget::annotated(
            visible(&[(1.0, 2.0), (3.0, 10.0)]),
            BBox::from_xywh(1.0, 2.0, 2.0, 8.0),
            COCO_BBOX_AREA_FACTOR,
        );
        assert_eq!(NmeNormaliser::BoxSize.scale(&t).unwrap(), 4.0);
        // One point out by 2.0, one exact: mean error 1.0, NME 1.0 / 4.0.
        let p = visible(&[(1.0, 4.0), (3.0, 10.0)]);
        assert_eq!(nme(&p, &t, NmeNormaliser::BoxSize).unwrap(), 0.25);
    }

    /// The two indices in [`WFLW_OUTER_EYE_CORNERS`] are not two typed numbers to be trusted:
    /// `wflw98`'s own flip map sends 60 to 72, so they are the same landmark mirrored, which is
    /// what makes them the *outer* corners of the two eyes.
    #[test]
    fn wflw_eye_corners_are_a_mirrored_pair() {
        let map = mocap_core::flip::flip_map(mocap_core::flip::WFLW_98).unwrap();
        let [left, right] = WFLW_OUTER_EYE_CORNERS;
        assert_eq!(map.mirror_of(left), Some(right));
        assert_eq!(map.mirror_of(right), Some(left));

        let [pl, pr] = WFLW_PUPILS;
        assert_eq!(map.mirror_of(pl), Some(pr));
        assert!(pl < mocap_core::flip::WFLW_98_POINTS);
        assert!(pr < mocap_core::flip::WFLW_98_POINTS);
    }

    /// Each preset reports what its benchmark publishes and nothing else. The `None`s are the
    /// deliverable: a `mpii16` OKS or a `coco17` PCKh would be a number with a borrowed
    /// normaliser.
    #[test]
    fn each_preset_reports_only_its_own_benchmarks_metric() {
        let coco = PoseProtocol::coco17();
        assert_eq!(coco.topology, "coco17");
        assert_eq!(coco.oks.as_ref().unwrap().sigmas.len(), 17);
        assert_eq!(
            mocap_core::topology::topology(coco.topology).unwrap().len(),
            coco.oks.as_ref().unwrap().sigmas.len()
        );
        assert!(coco.pckh.is_none() && coco.nme.is_none());

        let mpii = PoseProtocol::mpii16();
        assert_eq!(mpii.topology, "mpii16");
        assert!(mpii.pckh.is_some());
        assert!(mpii.oks.is_none() && mpii.nme.is_none());

        let wflw = PoseProtocol::wflw98();
        assert_eq!(wflw.topology, "wflw98");
        assert_eq!(wflw.nme, Some(NmeNormaliser::wflw_inter_ocular()));
        assert!(wflw.oks.is_none() && wflw.pckh.is_none());
    }

    #[test]
    fn a_predicted_target_takes_its_scales_from_its_own_points() {
        let points = visible(&[(0.0, 0.0), (2.0, 8.0)]);
        let t = PoseTarget::predicted(points.clone(), COCO_BBOX_AREA_FACTOR);
        assert_eq!(t.bounds, Keypoint::bounds(&points).unwrap());
        assert_eq!(t.scale_sq, 16.0 * COCO_BBOX_AREA_FACTOR);
        assert!(t.points.iter().all(|k| k.visibility.is_labelled()));
    }
}
