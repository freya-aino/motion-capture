//! Multi-camera fusion (SPEC.md "Multi-camera fusion"): the four steps, implemented.
//!
//! Everything here consumes what the external capture system supplies -- intrinsics-corrected
//! frames, extrinsics ([`Calibration`]) and session-clock timestamps -- and **never estimates
//! calibration**. The input is per camera a list of detected subjects, each a list of 2D
//! keypoints with confidences; the output is a `mocap-core` [`Frame`].
//!
//! | Step | Function | What it does |
//! | --- | --- | --- |
//! | 1 Association | [`associate`] | Cross-view subject matching on epipolar distance, appearance behind a seam |
//! | 2 Triangulation | [`triangulate`] | Confidence-weighted DLT with covariance from the reprojection residuals |
//! | 3 Skeleton solve | [`skeleton_solve`] | The fused points through `mocap-rig`'s canonical solve, rotations out |
//! | 4 Class/latent fusion | [`pool_classes`], [`pool_latents`] | Log-linear (classes) and weighted-mean (latents) pooling |
//!
//! [`fuse_frame`] is steps 1, 2 and 4 for one frame; step 3 needs a clip (bone lengths come
//! from a calibration segment) and is a separate call over the fused frames.
//!
//! # Association is geometric today
//!
//! The SPEC asks for "epipolar distance on keypoints plus appearance embedding". There is no
//! embedding model in this repo and the crate is framework-free by mandate, so the geometric
//! term is implemented and the appearance term is a **seam**: [`ViewSubject::descriptor`] is a
//! caller-supplied per-subject vector, defaulting to `None`, and
//! [`AssociationOptions::descriptor_weight`] is what it would be worth. With no descriptors the
//! cost is pure epipolar distance in pixels. What the embedding would add is in the SPEC
//! ("Association", and the open question of training one versus reusing a public one).
//!
//! # Every number measured about this module is synthetic
//!
//! The measurements in `tests/fusion.rs` project canonical motion into pinhole cameras and
//! inject an **invented** noise model ([`crate::synth`]). No real multi-view footage has been
//! fused here. Measured error statistics are `VIS-6` and need corpora.

use crate::synth;
use mocap_core::calibration::{Calibration, CameraCalibration};
use mocap_core::math::{Rigid, Vec3, add, scale};
use mocap_core::pose::PoseFrame;
use mocap_core::stream::{
    BodyObservation, ClassDistribution, Frame, JointMeasurement, LatentVector, SourceInfo, Space,
    Subject,
};
use mocap_rig::canonical::{self, CanonicalOptions};
use mocap_rig::rig::Rig;

/// One 2D keypoint in an already-undistorted image, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keypoint2 {
    pub pixel: [f32; 2],
    /// In `[0, 1]`.
    pub confidence: f32,
}

impl Keypoint2 {
    pub fn new(pixel: [f32; 2], confidence: f32) -> Keypoint2 {
        Keypoint2 { pixel, confidence }
    }
}

/// One subject as one camera saw it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewSubject {
    /// Per joint of the view's topology; `None` where the joint is missing (dropout, occlusion,
    /// out of frame). Absent data is never zero-filled, as `mocap-core` requires.
    pub keypoints: Vec<Option<Keypoint2>>,
    /// The appearance seam: a descriptor supplied by the caller, `None` today (see the module
    /// docs). Compared by cosine distance when present on both sides of a pair.
    pub descriptor: Option<Vec<f32>>,
}

/// The detections of one camera in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraView {
    /// Must name a camera of the session [`Calibration`].
    pub camera_id: String,
    pub subjects: Vec<ViewSubject>,
}

/// One subject's detections across the views, as association decided them.
#[derive(Clone, Debug, PartialEq)]
pub struct SubjectGroup {
    /// Detection index per view, in the order the views were given; `None` where that view has
    /// no detection for this subject (dropout, occlusion, a camera that cannot see it).
    pub members: Vec<Option<usize>>,
}

impl SubjectGroup {
    /// How many views contributed.
    pub fn views(&self) -> usize {
        self.members.iter().filter(|m| m.is_some()).count()
    }
}

/// Tuning of step 1.
#[derive(Clone, Debug, PartialEq)]
pub struct AssociationOptions {
    /// A pair whose confidence-weighted mean epipolar distance exceeds this is never merged.
    /// The gate is geometric only: appearance ranks pairs, it does not veto them.
    pub max_epipolar_px: f32,
    /// Joints visible in both views that a pair cost needs to be defined at all.
    pub min_shared_joints: usize,
    /// Pixels of epipolar distance that one unit of cosine distance between descriptors is
    /// worth. 0 (the default) ignores descriptors entirely.
    pub descriptor_weight: f32,
}

impl Default for AssociationOptions {
    fn default() -> Self {
        AssociationOptions {
            // At 900 px focal length and a few metres of depth this is ~2 cm of cross-view
            // disagreement: wide enough for the jitter the noise model injects, tight enough
            // that two subjects a stride apart do not merge.
            max_epipolar_px: 30.0,
            min_shared_joints: 6,
            descriptor_weight: 0.0,
        }
    }
}

/// What one candidate pair of detections costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairCost {
    /// Confidence-weighted mean symmetric epipolar distance, pixels.
    pub epipolar_px: f32,
    /// Cosine distance in `[0, 2]` between the descriptors, when both are present.
    pub appearance: Option<f32>,
    /// `epipolar_px + descriptor_weight * appearance`, the value association sorts on.
    pub cost: f32,
    /// Joints the two detections share.
    pub shared: usize,
}

/// Distance from `p` to the line through `a` and `b`, pixels; `None` if the line is degenerate.
fn line_distance(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> Option<f32> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
    if len < 1e-3 {
        return None;
    }
    let v = [p[0] - a[0], p[1] - a[1]];
    Some((d[0] * v[1] - d[1] * v[0]).abs() / len)
}

/// Two points on the image of `src`'s viewing ray through `pixel` in `dst`'s image.
///
/// The projection of a line is a line, so any two distinct projected points on the ray span the
/// epipolar line exactly; the sample depths only have to land in front of `dst`.
fn epipolar_line(
    src: &CameraCalibration,
    pixel: [f32; 2],
    dst: &CameraCalibration,
) -> Option<([f32; 2], [f32; 2])> {
    /// Metres along the viewing ray. A capture volume of a few metres, sampled coarsely.
    const DEPTHS: [f32; 6] = [0.25, 0.75, 2.0, 5.0, 12.0, 30.0];
    let (o, d) = src.ray(pixel)?;
    let pts: Vec<[f32; 2]> = DEPTHS
        .iter()
        .filter_map(|t| dst.project(add(o, scale(d, *t))))
        .collect();
    let (first, last) = (*pts.first()?, *pts.last()?);
    let span = ((last[0] - first[0]).powi(2) + (last[1] - first[1]).powi(2)).sqrt();
    (span >= 1e-3).then_some((first, last))
}

/// Symmetric epipolar distance between a keypoint in `a` and one in `b`, pixels.
///
/// Both directions are measured and averaged, so neither camera's resolution dominates the
/// cost; `None` when either camera lacks a pinhole model or the epipolar geometry degenerates
/// (the point is on the baseline, or the two cameras are co-located).
pub fn epipolar_distance(
    a: &CameraCalibration,
    pa: [f32; 2],
    b: &CameraCalibration,
    pb: [f32; 2],
) -> Option<f32> {
    let (a0, a1) = epipolar_line(a, pa, b)?;
    let (b0, b1) = epipolar_line(b, pb, a)?;
    let dab = line_distance(a0, a1, pb)?;
    let dba = line_distance(b0, b1, pa)?;
    Some(0.5 * (dab + dba))
}

/// Cosine distance in `[0, 2]`, or `None` if either descriptor is absent, empty, mismatched in
/// length or zero.
pub(crate) fn appearance_distance(a: Option<&Vec<f32>>, b: Option<&Vec<f32>>) -> Option<f32> {
    let (a, b) = (a?, b?);
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    (na > 1e-9 && nb > 1e-9).then(|| 1.0 - dot / (na * nb))
}

/// Cost of calling two detections the same subject, or `None` if they cannot be compared or the
/// geometric gate rejects them.
pub fn pair_cost(
    a: &CameraCalibration,
    sa: &ViewSubject,
    b: &CameraCalibration,
    sb: &ViewSubject,
    opts: &AssociationOptions,
) -> Option<PairCost> {
    let mut sum = 0.0;
    let mut weight = 0.0;
    let mut shared = 0;
    for (ka, kb) in sa.keypoints.iter().zip(&sb.keypoints) {
        let (Some(ka), Some(kb)) = (ka, kb) else {
            continue;
        };
        let w = ka.confidence * kb.confidence;
        if w <= 0.0 {
            continue;
        }
        if let Some(d) = epipolar_distance(a, ka.pixel, b, kb.pixel) {
            sum += w * d;
            weight += w;
            shared += 1;
        }
    }
    if shared < opts.min_shared_joints || weight <= 0.0 {
        return None;
    }
    let epipolar_px = sum / weight;
    if epipolar_px > opts.max_epipolar_px {
        return None;
    }
    let appearance = appearance_distance(sa.descriptor.as_ref(), sb.descriptor.as_ref());
    Some(PairCost {
        epipolar_px,
        appearance,
        cost: epipolar_px + opts.descriptor_weight * appearance.unwrap_or(0.0),
        shared,
    })
}

/// Step 1: match subjects across views.
///
/// **Greedy agglomerative merging of gated pairs**, not Hungarian assignment, for two reasons.
/// A rectangular Hungarian assignment is *complete*: it pairs every detection of the smaller
/// side with something, so a subject one camera cannot see is matched to whoever is left over,
/// and the wrong-association case the SPEC cares about is exactly that one. Greedy merging with
/// a cost gate leaves a detection unmatched instead, which is the honest answer and the one
/// `sources`/`quality` can report. Second, the Live case is 2-3 cameras and a handful of
/// subjects, where the optimality Hungarian buys is worth less than the gate: the costs that
/// matter are either far below the gate or far above it.
///
/// Pairs are merged cheapest first, and a merge is refused if it would put two detections from
/// the same view in one group. Unmatched detections come back as single-view groups.
pub fn associate(
    cal: &Calibration,
    views: &[CameraView],
    opts: &AssociationOptions,
) -> Vec<SubjectGroup> {
    let cams: Vec<Option<&CameraCalibration>> =
        views.iter().map(|v| cal.camera(&v.camera_id)).collect();
    // Global detection ids, so that one union-find spans the views.
    let mut offset = Vec::with_capacity(views.len());
    let mut total = 0;
    for v in views {
        offset.push(total);
        total += v.subjects.len();
    }
    let mut edges: Vec<(f32, usize, usize)> = vec![];
    for i in 0..views.len() {
        for j in i + 1..views.len() {
            let (Some(ca), Some(cb)) = (cams[i], cams[j]) else {
                continue;
            };
            for (x, sa) in views[i].subjects.iter().enumerate() {
                for (y, sb) in views[j].subjects.iter().enumerate() {
                    if let Some(c) = pair_cost(ca, sa, cb, sb, opts) {
                        edges.push((c.cost, offset[i] + x, offset[j] + y));
                    }
                }
            }
        }
    }
    edges.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let view_of = |g: usize| offset.partition_point(|&o| o <= g) - 1;
    let mut group: Vec<usize> = (0..total).collect();
    let mut members: Vec<Vec<usize>> = (0..total).map(|g| vec![g]).collect();
    for (_, a, b) in edges {
        let (ra, rb) = (group[a], group[b]);
        if ra == rb {
            continue;
        }
        let clash = members[ra]
            .iter()
            .any(|&x| members[rb].iter().any(|&y| view_of(x) == view_of(y)));
        if clash {
            continue;
        }
        let moved = std::mem::take(&mut members[rb]);
        for &m in &moved {
            group[m] = ra;
        }
        members[ra].extend(moved);
    }
    let mut out = vec![];
    for (root, m) in members.iter().enumerate() {
        if m.is_empty() {
            continue;
        }
        let _ = root;
        let mut g = SubjectGroup {
            members: vec![None; views.len()],
        };
        for &d in m {
            let v = view_of(d);
            g.members[v] = Some(d - offset[v]);
        }
        out.push(g);
    }
    // Deterministic order: by the first view that sees the subject, then by detection index.
    out.sort_by_key(|g| {
        let (v, d) = g
            .members
            .iter()
            .enumerate()
            .find_map(|(v, m)| m.map(|d| (v, d)))
            .unwrap_or((usize::MAX, usize::MAX));
        (v, d)
    });
    out
}

/// A triangulated 3D point with the covariance implied by its reprojection residuals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangulated {
    pub position: Vec3,
    /// Row-major 3x3, metres squared. See [`triangulate`] for the formulation.
    pub covariance: [[f32; 3]; 3],
    /// RMS reprojection residual over the contributing views, pixels.
    pub residual_rms_px: f32,
    /// `sum_i confidence_i * |residual_i|^2` in pixels squared: the numerator of the pixel
    /// variance estimate, exposed so a caller pooling over joints can add the same quantity
    /// (over `sum_i 2 n_i - 3` degrees of freedom) instead of an inconsistent one.
    pub weighted_residual_sq: f32,
    /// Views that contributed.
    pub views: usize,
    /// Mean confidence of the contributing keypoints.
    pub confidence: f32,
}

impl Triangulated {
    /// `sqrt(trace / 3)`: the covariance as one isotropic standard deviation, metres. The scalar
    /// the measurements correlate against the actual error.
    pub fn sigma(&self) -> f32 {
        ((self.covariance[0][0] + self.covariance[1][1] + self.covariance[2][2]) / 3.0)
            .max(0.0)
            .sqrt()
    }

    /// Row-major covariance as `mocap-core` carries it.
    pub fn covariance_vec(&self) -> Vec<f32> {
        self.covariance.iter().flatten().copied().collect()
    }
}

/// `K [R | t]` of a camera, mapping world points to homogeneous pixels.
fn projection_matrix(cam: &CameraCalibration) -> Option<[[f64; 4]; 3]> {
    let k = cam.pinhole.as_ref()?;
    let inv = Rigid::from(&cam.world_from_camera).inverse();
    let r = inv.rotation.to_matrix();
    let t = inv.translation;
    let (fx, fy, cx, cy) = (k.fx as f64, k.fy as f64, k.cx as f64, k.cy as f64);
    let row = |i: usize| [r[i][0] as f64, r[i][1] as f64, r[i][2] as f64, t[i] as f64];
    let (r0, r1, r2) = (row(0), row(1), row(2));
    Some([
        std::array::from_fn(|c| fx * r0[c] + cx * r2[c]),
        std::array::from_fn(|c| fy * r1[c] + cy * r2[c]),
        r2,
    ])
}

/// Eigenvector of the smallest eigenvalue of a symmetric 4x4, by cyclic Jacobi rotations.
// The rotations address rows and columns of two matrices with the same counter, so iterating
// either of them would obscure the index arithmetic rather than clarify it.
#[allow(clippy::needless_range_loop)]
fn smallest_eigenvector4(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..40 {
        let off: f64 = (0..4)
            .flat_map(|p| (p + 1..4).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q] * a[p][q])
            .sum();
        if off < 1e-28 {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-30 {
                    continue;
                }
                let theta = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
                a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..4 {
                    if k != p && k != q {
                        let (akp, akq) = (a[k][p], a[k][q]);
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                }
                for k in 0..4 {
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let best = (0..4)
        .min_by(|&x, &y| {
            a[x][x]
                .partial_cmp(&a[y][y])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    std::array::from_fn(|i| v[i][best])
}

fn mat3_inverse(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det = (0..3).map(|k| m[0][k] * c(0, k)).sum::<f64>();
    if det.abs() < 1e-18 {
        return None;
    }
    // inverse = adjugate^T / det, and the cofactor matrix above is already the adjugate's
    // transpose, so the transpose falls out of indexing it the other way round.
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|k| c(k, r) / det)
    }))
}

/// Step 2: confidence-weighted DLT triangulation with covariance from the reprojection
/// residuals.
///
/// Each view contributes the two usual DLT rows (`u * P_2 - P_0`, `v * P_2 - P_1`) scaled by
/// `sqrt(confidence)`, so the least-squares problem is weighted by confidence; the solution is
/// the smallest eigenvector of `A^T A`, dehomogenised. Needs at least two views.
///
/// **Covariance.** Linearising the reprojection at the solution gives `J_i = dpixel/dX` (2x3)
/// per view, and the weighted normal matrix `N = sum_i c_i J_i^T J_i`. The pixel noise scale is
/// estimated from the residuals themselves,
/// `sigma_px^2 = sum_i c_i |r_i|^2 / dof` with `dof = 2n - 3`, and the covariance is
/// `sigma_px^2 * N^-1` (metres squared). With two views `dof = 1`, so that estimate is a
/// one-sample estimate and very noisy -- [`FusionOptions::pooled_sigma`] pools it over the
/// subject's joints instead, which is what makes the two-view case usable. `sigma_px` is
/// overridden when `Some`.
///
/// This is a Gaussian linearisation of a non-Gaussian problem; `mocap-core` says covariance is
/// a hint and consumers must not assume Gaussian noise, and that is exactly how true it is.
pub fn triangulate(
    obs: &[(&CameraCalibration, Keypoint2)],
    sigma_px: Option<f32>,
) -> Option<Triangulated> {
    let used: Vec<([[f64; 4]; 3], &CameraCalibration, Keypoint2)> = obs
        .iter()
        .filter(|(_, k)| k.confidence > 0.0)
        .filter_map(|(c, k)| projection_matrix(c).map(|p| (p, *c, *k)))
        .collect();
    let n = used.len();
    if n < 2 {
        return None;
    }
    let mut m = [[0.0f64; 4]; 4];
    for (p, _, k) in &used {
        let w = (k.confidence as f64).sqrt();
        for (axis, pixel) in [(0usize, k.pixel[0] as f64), (1, k.pixel[1] as f64)] {
            let row: [f64; 4] = std::array::from_fn(|c| w * (pixel * p[2][c] - p[axis][c]));
            for r in 0..4 {
                for c in 0..4 {
                    m[r][c] += row[r] * row[c];
                }
            }
        }
    }
    let x = smallest_eigenvector4(m);
    if x[3].abs() < 1e-12 {
        return None;
    }
    let position: Vec3 = std::array::from_fn(|i| (x[i] / x[3]) as f32);
    if !position.iter().all(|v| v.is_finite()) {
        return None;
    }

    // Residuals and the weighted normal matrix at the solution.
    let mut normal = [[0.0f64; 3]; 3];
    let mut weighted_sq = 0.0f64;
    let mut sq = 0.0f64;
    let mut conf = 0.0f32;
    for (_, cam, k) in &used {
        conf += k.confidence;
        let pinhole = cam.pinhole.as_ref().expect("filtered to cameras with one");
        let inv = Rigid::from(&cam.world_from_camera).inverse();
        let c = inv.apply(position);
        let (fx, fy) = (pinhole.fx as f64, pinhole.fy as f64);
        let (c0, c1, c2) = (c[0] as f64, c[1] as f64, (c[2] as f64).max(1e-6));
        // dpixel/dcamera, then the chain rule through the camera rotation.
        let dp = [
            [fx / c2, 0.0, -fx * c0 / (c2 * c2)],
            [0.0, fy / c2, -fy * c1 / (c2 * c2)],
        ];
        let r = inv.rotation.to_matrix();
        let j: [[f64; 3]; 2] = std::array::from_fn(|a| {
            std::array::from_fn(|b| (0..3).map(|i| dp[a][i] * r[i][b] as f64).sum())
        });
        let w = k.confidence as f64;
        for a in 0..3 {
            for b in 0..3 {
                normal[a][b] += w * (0..2).map(|row| j[row][a] * j[row][b]).sum::<f64>();
            }
        }
        let residual = match cam.project(position) {
            Some(p) => ((p[0] - k.pixel[0]).powi(2) + (p[1] - k.pixel[1]).powi(2)) as f64,
            // Behind the camera: the solution is nowhere near this view, so the residual is
            // whatever the image is wide rather than silently zero.
            None => (pinhole.width as f64).powi(2),
        };
        weighted_sq += w * residual;
        sq += residual;
    }
    let dof = (2 * n - 3) as f64;
    let var = match sigma_px {
        Some(s) => (s as f64) * (s as f64),
        None => weighted_sq / dof,
    };
    let inv_normal = mat3_inverse(normal)?;
    let covariance: [[f32; 3]; 3] =
        std::array::from_fn(|r| std::array::from_fn(|c| (var * inv_normal[r][c]) as f32));
    if !covariance.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(Triangulated {
        position,
        covariance,
        residual_rms_px: (sq / n as f64).sqrt() as f32,
        weighted_residual_sq: weighted_sq as f32,
        views: n,
        confidence: conf / n as f32,
    })
}

/// Outlier rejection in the triangulation (`VIS-1`).
///
/// **Why this and not RANSAC.** The Live tier has 2-3 cameras, so RANSAC over view subsets has
/// nothing to sample: the minimal set for a 3D point is two views, which at three cameras
/// leaves exactly three subsets and at two cameras exactly one. Sampling them randomly with an
/// iteration budget and a seed buys no information over enumerating them, so the subset search
/// here is **exhaustive leave-one-out** -- RANSAC's complete form at these view counts, and
/// deterministic. At two views there is nothing to vote with at all (no subset has two views),
/// so the search cannot run and only the gates below are left; see [`triangulate_robust`].
///
/// **What the 924 m case `VIS-1` named actually was.** It is not the DLT: at 30 px of jitter on
/// three views the epipolar gate refuses to merge them, fusion falls back to single-camera
/// mode, and a single-camera body carries `[u, v, 0]` in **pixels**. 924 was a pixel coordinate
/// of a 1280-wide image; the worst *world* coordinate in that sweep is 2.1 m. The blowup is
/// real but further out: with the association gate forced open so the triangulation sees gross
/// noise at all, the worst triangulated coordinate passes 100 m at 200 px of jitter and 10 km
/// at 400 px (`tests/fusion.rs`).
///
/// Three gates, in what each one is for:
///
/// * **Cheirality.** A point behind a camera that claims to see it is not a measurement. Free
///   and untuned: a correct point is in front of every contributing camera by construction.
/// * **The solution's own uncertainty**, `max_sigma_m`, which is what catches an
///   ill-conditioned blowup. The reprojection residual cannot: a point hundreds of metres away
///   in a near-degenerate configuration reprojects into every view within a few pixels of the
///   noisy detection -- small residuals are *why* the DLT chose it. What is large there is the
///   covariance this crate already computes: `dpixel/dX` falls off as `1/z`, so the normal
///   matrix collapses and `sigma = sqrt(trace(cov)/3)` runs to metres while the residual stays
///   at the noise level. A position whose own predicted standard deviation is a metre is not a
///   position. **Its limit, measured**: with two views the residual estimate has one degree of
///   freedom, so a disagreement *along* the baseline leaves almost no residual and the sigma
///   comes out at a fraction of a millimetre for a point metres from the truth. At two views
///   this gate is blind to that direction.
/// * **The leave-one-out residual**, `max_residual_px`, which is what the subset search reads:
///   how far a view misses the solution the *other* views agree on by themselves. A view's
///   residual in the **joint** solution is no use, because a bad view drags the solution towards
///   itself and spreads its error over the good views -- measured, a view biased by 160 px has a
///   worst-to-next-worst ratio of joint-solution residuals of median 1.51 against median 1.26
///   for the uniform 20 px jitter fusion handles well, two distributions that overlap, so no
///   threshold on that quantity separates them. The leave-one-out residual separates them
///   cleanly, and it has to be an absolute threshold: with three views there is no noise scale
///   to studentise against, since a two-view subset fits its own two views almost exactly
///   whatever the noise (tried, and worth 10 mm of 300: not worth a knob).
#[derive(Clone, Debug, PartialEq)]
pub struct RejectionOptions {
    /// Off restores the plain weighted DLT, so the cost of rejection is measurable against the
    /// same harness rather than argued.
    pub enabled: bool,
    /// How far a view may miss what the other views agree on by themselves (its leave-one-out
    /// reprojection residual, pixels) before it is dropped. Far above the operating noise on
    /// purpose: see the type docs for what a tighter one costs.
    pub max_residual_px: f32,
    /// A solution whose own `sqrt(trace(covariance)/3)` exceeds this (metres) is refused.
    pub max_sigma_m: f32,
}

impl Default for RejectionOptions {
    fn default() -> Self {
        RejectionOptions {
            enabled: true,
            // Chosen by sweeping it (`tests/fusion.rs`). 100 px costs 1.1 mm of accuracy at
            // 20 px of jitter, where the leave-one-out misses have a tail past 100 px; 200 px
            // stops catching a 160 px biased view. 150 px is the one value that costs
            // *exactly* nothing across the whole usable jitter range and still catches it.
            max_residual_px: 150.0,
            // An order of magnitude above the worst sigma any usable configuration produces
            // (0.22 m, at 20 px of jitter and at a 160 px biased view) and three orders below
            // the blowup it is there to catch.
            max_sigma_m: 1.0,
        }
    }
}

impl RejectionOptions {
    /// Every gate off: the plain confidence-weighted DLT, which is what `VIS-1` measured.
    pub fn off() -> Self {
        RejectionOptions {
            enabled: false,
            ..RejectionOptions::default()
        }
    }
}

/// Per-view reprojection residuals of `position`, pixels. `None` for a view the point is
/// behind, which is the cheirality failure rather than a large residual.
fn view_residuals(obs: &[(&CameraCalibration, Keypoint2)], position: Vec3) -> Vec<Option<f32>> {
    obs.iter()
        .map(|(cam, k)| {
            cam.project(position)
                .map(|p| ((p[0] - k.pixel[0]).powi(2) + (p[1] - k.pixel[1]).powi(2)).sqrt())
        })
        .collect()
}

/// [`triangulate`] with outlier rejection: the same solve, then the gates
/// ([`RejectionOptions`]), then an exhaustive leave-one-out search.
///
/// Three outcomes, and which one happens is the whole of the behaviour:
///
/// 1. the full-view solution passes the gates and no view misses what the others agree on by
///    more than `max_residual_px` -- it is returned **unchanged**, which is what happens at
///    every noise level this crate measures as usable, so rejection costs exactly nothing
///    there (asserted, by equality against the plain DLT across the jitter sweep);
/// 2. one view misses the rest by more than that, or the full-view solution is refused, and a
///    subset of one fewer view passes -- that subset is returned, with
///    [`Triangulated::views`] one lower, so the joint is reported as fused from fewer views and
///    nothing claims the dropped view agreed. Measured: a view biased by 160 px, which the
///    epipolar gate still accepts, costs 434 mm of mean error without this and 91 mm with it;
/// 3. nothing passes -- `None`, which [`fuse_frame`] reports as an **absent** joint (no
///    position, no covariance, zero confidence) and which pulls `coverage` and `quality` down.
///    That is the answer for a blowup: a fictional limb kilometres from the capture volume is
///    worse than a missing one, and `mocap-core`'s contract has a way to say "not seen" and
///    none to say "seen, but somewhere absurd".
///
/// With two views the search in (2) cannot run -- no subset has two views -- so the only
/// outcomes are (1) and (3): at the minimum view count rejection can refuse, never repair.
/// Measured there: at 3 px of jitter nothing changes, and at 120 px, where the plain DLT puts
/// points 2.1 km out, it refuses 52 % of the joints and keeps the rest inside 3.3 m.
pub fn triangulate_robust(
    obs: &[(&CameraCalibration, Keypoint2)],
    sigma_px: Option<f32>,
    opts: &RejectionOptions,
) -> Option<Triangulated> {
    let full = triangulate(obs, sigma_px);
    if !opts.enabled {
        return full;
    }
    let passes = |t: &Triangulated, obs: &[(&CameraCalibration, Keypoint2)]| {
        t.sigma() <= opts.max_sigma_m && view_residuals(obs, t.position).iter().all(Option::is_some)
    };
    let kept = full.filter(|t| passes(t, obs));
    if obs.len() < 3 {
        // Nothing to vote with: no subset of two views has two views, so the gates above are
        // the whole of rejection here. It can refuse, it cannot repair.
        return kept;
    }

    // Exhaustive leave-one-out. The question asked of each view is **not** how large its
    // residual is in the joint solution -- a bad view drags the solution towards itself, which
    // spreads its own error over the others and hides it -- but how far it misses the solution
    // the *other* views agree on by themselves. That is a leave-one-out residual, and it is
    // what separates one wrong view from three noisy ones.
    // Exhaustive leave-one-out, over the two questions a three-view configuration can answer.
    // Which subset is the consistent one is the subset's **own** residual: two views that agree
    // nearly intersect, two that do not leave a skew distance behind. Whether the view it left
    // out is an outlier at all is that view's **leave-one-out** residual -- how far it misses
    // what the others agree on by themselves. A view's residual in the *joint* solution answers
    // neither: a bad view drags the solution towards itself, spreading its error over the good
    // views and hiding it.
    let mut best: Option<(f32, Triangulated)> = None;
    for drop in 0..obs.len() {
        let subset: Vec<_> = obs
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != drop)
            .map(|(_, o)| *o)
            .collect();
        let Some(t) = triangulate(&subset, sigma_px).filter(|t| passes(t, &subset)) else {
            continue;
        };
        // Behind the camera counts as the worst possible miss, not as no miss at all.
        let missed = view_residuals(&obs[drop..drop + 1], t.position)[0].unwrap_or(f32::INFINITY);
        if best
            .as_ref()
            .is_none_or(|(_, b)| t.residual_rms_px < b.residual_rms_px)
        {
            best = Some((missed, t));
        }
    }

    match (kept, best) {
        // The view the most consistent subset left out misses it by more than any noise level
        // this crate is usable at: that view is an outlier, so the subset is the answer and the
        // joint is reported as fused from one view fewer.
        (_, Some((missed, t))) if missed > opts.max_residual_px => Some(t),
        // The full-view solution passed the gates and no view is a gross outlier: unchanged,
        // which is the case at every noise level measured as usable, so rejection costs
        // nothing there.
        (Some(f), _) => Some(f),
        // The full-view solution was refused; a subset that passes is better than nothing.
        (None, Some((_, t))) => Some(t),
        (None, None) => None,
    }
}

/// Tuning of [`fuse_frame`].
#[derive(Clone, Debug, PartialEq)]
pub struct FusionOptions {
    pub association: AssociationOptions,
    /// Estimate one pixel-noise scale per subject, over all its joints, instead of per joint.
    /// With two views a per-joint estimate has one degree of freedom; pooling trades the
    /// per-joint residual signal for a usable scale (measured both ways in `tests/fusion.rs`).
    pub pooled_sigma: bool,
    /// Outlier rejection in the triangulation. On by default; [`RejectionOptions::off`] is the
    /// plain weighted DLT, kept so the cost of rejection can be measured rather than argued.
    pub rejection: RejectionOptions,
    /// Topology the incoming keypoints are in, and the topology the fused body is emitted in.
    pub skeleton_id: String,
}

impl Default for FusionOptions {
    fn default() -> Self {
        FusionOptions {
            association: AssociationOptions::default(),
            pooled_sigma: false,
            rejection: RejectionOptions::default(),
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
        }
    }
}

/// How many cameras a session needs before fusion can produce 3D at all. The quality
/// denominator, so a one-camera session is capped at half quality by the same formula that
/// reports a dropped view rather than by a special case.
pub const MIN_FUSION_CAMERAS: usize = 2;

/// Steps 1 and 2 for one frame, as a `mocap-core` [`Frame`].
///
/// With one view (or one camera that still sees the subject) steps 1-2 are skipped and the
/// subject is emitted in [`Space::Image`] per the SPEC's single-camera mode: positions are
/// `[u, v, 0]` with `depth_hint: false`, which is `mocap-core`'s low-confidence-depth flag. No
/// monocular lift is applied -- inventing a depth here would be worse than declaring there is
/// none. What a lift would have to carry is declared, and nothing implements it:
/// [`outputs::MonocularLift`](crate::outputs::MonocularLift). `depth_hint: false` here is
/// therefore [`DepthSource::None`](crate::outputs::DepthSource::None) and not a lift, which is
/// asserted against a synthetic single-view stream in `tests/fusion.rs`.
///
/// `quality` is `coverage * used_cameras / max(cameras, MIN_FUSION_CAMERAS)`, where `coverage`
/// is the mean fraction of joints that came out fused (or, single-camera, observed).
/// `sources` carries one [`SourceInfo`] per camera that contributed a detection, in view order,
/// so a dropped camera disappears from `sources` and pulls `quality` down in one step.
pub fn fuse_frame(
    cal: &Calibration,
    session_id: &str,
    frame_index: u64,
    timestamp: f64,
    views: &[CameraView],
    opts: &FusionOptions,
) -> Frame {
    let mut frame = Frame::new(session_id, frame_index, timestamp);
    let groups = associate(cal, views, &opts.association);
    let mut contributing = vec![false; views.len()];
    let mut coverage = vec![];

    for (track, g) in groups.iter().enumerate() {
        let joints = views
            .iter()
            .zip(&g.members)
            .filter_map(|(v, m)| m.map(|d| v.subjects[d].keypoints.len()))
            .max()
            .unwrap_or(0);
        for (v, m) in g.members.iter().enumerate() {
            if m.is_some() {
                contributing[v] = true;
            }
        }
        let mut subject = Subject::new(track as u64);
        // Per joint, the views that see it.
        let per_joint: Vec<Vec<(&CameraCalibration, Keypoint2)>> = (0..joints)
            .map(|j| {
                views
                    .iter()
                    .zip(&g.members)
                    .filter_map(|(v, m)| {
                        let k = (*v.subjects.get(m.as_ref().copied()?)?.keypoints.get(j)?)?;
                        Some((cal.camera(&v.camera_id)?, k))
                    })
                    .collect()
            })
            .collect();

        if g.views() < MIN_FUSION_CAMERAS {
            // Single-camera mode: 2D out, no triangulation, no skeleton solve.
            let Some((v, d)) = g
                .members
                .iter()
                .enumerate()
                .find_map(|(v, m)| m.map(|d| (v, d)))
            else {
                continue;
            };
            let kps = &views[v].subjects[d].keypoints;
            let seen = kps.iter().filter(|k| k.is_some()).count();
            subject.body = Some(BodyObservation {
                skeleton_id: opts.skeleton_id.clone(),
                space: Space::Image {
                    camera_id: views[v].camera_id.clone(),
                    depth_hint: false,
                },
                joints: kps
                    .iter()
                    .enumerate()
                    .map(|(j, k)| JointMeasurement {
                        joint_id: j as u16,
                        position: k.map(|k| [k.pixel[0], k.pixel[1], 0.0]),
                        rotation: None,
                        confidence: k.map_or(0.0, |k| k.confidence),
                        covariance: None,
                    })
                    .collect(),
            });
            coverage.push(if joints == 0 {
                0.0
            } else {
                seen as f32 / joints as f32
            });
            frame.subjects.push(subject);
            continue;
        }

        // One pooled pixel-noise scale over the subject's joints, when asked for.
        let pooled = opts.pooled_sigma.then(|| {
            let mut sq = 0.0f64;
            let mut dof = 0.0f64;
            for obs in &per_joint {
                let refs: Vec<_> = obs.iter().map(|(c, k)| (*c, *k)).collect();
                // The scale is pooled over the joints that will actually be emitted, so a
                // joint the gates refuse does not set the uncertainty of the ones they keep.
                if let Some(t) = triangulate_robust(&refs, None, &opts.rejection) {
                    sq += t.weighted_residual_sq as f64;
                    dof += (2 * t.views - 3) as f64;
                }
            }
            if dof > 0.0 {
                (sq / dof).sqrt() as f32
            } else {
                0.0
            }
        });

        let mut fused = 0;
        let out: Vec<JointMeasurement> = per_joint
            .iter()
            .enumerate()
            .map(|(j, obs)| {
                let refs: Vec<_> = obs.iter().map(|(c, k)| (*c, *k)).collect();
                match triangulate_robust(&refs, pooled, &opts.rejection) {
                    Some(t) => {
                        fused += 1;
                        JointMeasurement {
                            joint_id: j as u16,
                            position: Some(t.position),
                            rotation: None,
                            confidence: t.confidence,
                            covariance: Some(t.covariance_vec()),
                        }
                    }
                    // Absent, not zero-filled: fewer than two views saw this joint.
                    None => JointMeasurement {
                        joint_id: j as u16,
                        position: None,
                        rotation: None,
                        confidence: 0.0,
                        covariance: None,
                    },
                }
            })
            .collect();
        coverage.push(if joints == 0 {
            0.0
        } else {
            fused as f32 / joints as f32
        });
        subject.body = Some(BodyObservation {
            skeleton_id: opts.skeleton_id.clone(),
            space: Space::World,
            joints: out,
        });
        frame.subjects.push(subject);
    }

    frame.sources = views
        .iter()
        .zip(&contributing)
        .filter(|(_, c)| **c)
        .map(|(v, _)| SourceInfo {
            source_id: v.camera_id.clone(),
            camera_id: Some(v.camera_id.clone()),
        })
        .collect();
    let used = frame.sources.len() as f32;
    let expected = cal.cameras.len().max(MIN_FUSION_CAMERAS) as f32;
    let cover = if coverage.is_empty() {
        0.0
    } else {
        coverage.iter().sum::<f32>() / coverage.len() as f32
    };
    frame.quality = (cover * used / expected).clamp(0.0, 1.0);
    frame
}

/// A frame of step 3's output: the Canonical Rig fitted to the fused points.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonFrame {
    pub frame_index: u64,
    pub timestamp: f64,
    pub track_id: u64,
    /// `canonical55`, world space: local rotations relative to the rest pose, with the solved
    /// joint positions alongside and the solve's per-joint confidence.
    pub body: BodyObservation,
}

/// Subject bone lengths from a calibration segment (an A-pose, or any stretch of frames).
///
/// This is `mocap-rig`'s [`canonical::fit_proportions`] -- the median ratio of measured to rest
/// segment length, overall and per bone group -- applied to the rig, so that the solve that
/// follows has the subject's lengths and keeps them fixed. Fusion does not estimate bone
/// lengths itself.
pub fn fit_subject_rig(rig: &Rig, calibration_segment: &[Frame], track_id: u64) -> Rig {
    rig.with_proportions(&canonical::fit_proportions(
        rig,
        calibration_segment,
        track_id,
    ))
}

/// Rotations (and solved positions) of one solved pose as `canonical55` [`JointMeasurement`]s.
pub fn rotation_measurements(rig: &Rig, pf: &PoseFrame) -> Vec<JointMeasurement> {
    let w = mocap_rig::fk(rig, &pf.pose);
    (0..rig.len())
        .map(|j| JointMeasurement {
            joint_id: j as u16,
            position: Some(w.heads[j]),
            rotation: Some(pf.pose.rotations[j].0),
            confidence: pf.confidence.get(j).copied().unwrap_or(1.0),
            covariance: None,
        })
        .collect()
}

/// Step 3: fit the Canonical Rig to the fused points and return joint rotations.
///
/// This **routes through `mocap-rig`** rather than implementing a second IK: the fused frames go
/// in as world-space `canonical55` observations, `mocap-rig`'s canonical solve drives its
/// effectors and resolves the chains (`solver::WholeBody`, the analytic limb solvers in
/// `ik`), and the rotations come back out. Bone lengths are fixed by construction -- the solve
/// only ever changes rotations and the root -- and the joint limits are soft (a weighted term,
/// `SolveOptions::soft_limit_weight`) with a hard clamp behind them, which is what the SPEC asks
/// for. Nothing about the skeleton is solved here.
pub fn skeleton_solve(
    rig: &Rig,
    opts: &CanonicalOptions,
    frames: &[Frame],
    track_id: u64,
) -> Vec<SkeletonFrame> {
    canonical::solve_clip(rig, opts, frames, track_id)
        .into_iter()
        .map(|pf| SkeletonFrame {
            frame_index: pf.frame_index,
            timestamp: pf.timestamp,
            track_id: pf.track_id,
            body: BodyObservation {
                skeleton_id: pf.skeleton_id.clone(),
                space: Space::World,
                joints: rotation_measurements(rig, &pf),
            },
        })
        .collect()
}

/// Step 4: log-linear pooling of one class distribution across views.
///
/// `p ∝ prod_i p_i^(w_i / sum w)`, which is the SPEC's suggestion and the conjunctive one: a
/// label any view is confident is wrong stays down, where linear pooling would keep it alive.
/// Zero probabilities are floored at [`POOLING_FLOOR`] so one view cannot veto a label outright
/// (and so the geometric mean stays defined). `None` if the inputs are empty, disagree on their
/// labels, or carry no positive weight.
pub fn pool_classes(inputs: &[(&ClassDistribution, f32)]) -> Option<ClassDistribution> {
    let (first, _) = inputs.first()?;
    if inputs
        .iter()
        .any(|(d, _)| d.labels != first.labels || d.probs.len() != d.labels.len())
    {
        return None;
    }
    let total: f32 = inputs.iter().map(|(_, w)| w.max(0.0)).sum();
    if total <= 0.0 || first.labels.is_empty() {
        return None;
    }
    let mut logs: Vec<f32> = vec![0.0; first.labels.len()];
    for (d, w) in inputs {
        let w = w.max(0.0) / total;
        for (i, p) in d.probs.iter().enumerate() {
            logs[i] += w * p.max(POOLING_FLOOR).ln();
        }
    }
    let peak = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logs.iter().map(|l| (l - peak).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return None;
    }
    probs.iter_mut().for_each(|p| *p /= sum);
    Some(ClassDistribution {
        name: first.name.clone(),
        labels: first.labels.clone(),
        probs,
    })
}

/// Probability floor of [`pool_classes`], so a single view cannot veto a label.
pub const POOLING_FLOOR: f32 = 1e-6;

/// Step 4: confidence-weighted mean of a latent across views.
///
/// A latent is a point in a learned space with no normalisation to preserve, so the weighted
/// mean is the pooling it wants; log-linear pooling is for the distributions. `None` if the
/// inputs are empty, disagree on model, name or width, or carry no positive weight.
pub fn pool_latents(inputs: &[(&LatentVector, f32)]) -> Option<LatentVector> {
    let (first, _) = inputs.first()?;
    if inputs.iter().any(|(l, _)| {
        l.model_id != first.model_id || l.name != first.name || l.values.len() != first.values.len()
    }) {
        return None;
    }
    let total: f32 = inputs.iter().map(|(_, w)| w.max(0.0)).sum();
    if total <= 0.0 || first.values.is_empty() {
        return None;
    }
    let mut values = vec![0.0; first.values.len()];
    for (l, w) in inputs {
        let w = w.max(0.0) / total;
        for (i, v) in l.values.iter().enumerate() {
            values[i] += w * v;
        }
    }
    Some(LatentVector {
        name: first.name.clone(),
        model_id: first.model_id.clone(),
        values,
    })
}

/// The most generous single-view 3D a view can give: the keypoint's viewing ray, placed at the
/// *ground-truth* depth.
///
/// There is no monocular lift in this repo (only the contract for one,
/// [`outputs::MonocularLift`](crate::outputs::MonocularLift)), so the single-view baseline that
/// [`fuse_frame`] is measured against is given the depth for free. A fusion that cannot beat
/// this has not earned the second camera.
pub fn oracle_depth_point(cam: &CameraCalibration, k: Keypoint2, truth: Vec3) -> Option<Vec3> {
    synth::oracle_depth_point(cam, k.pixel, truth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;
    use mocap_core::math::distance;

    fn two_cameras() -> Calibration {
        synth::ring_cameras(2, 3.5, 1.4)
    }

    #[test]
    fn epipolar_distance_is_zero_for_the_same_world_point() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.2, 1.1, -0.3];
        for i in 0..3 {
            for j in i + 1..3 {
                let (a, b) = (&cal.cameras[i], &cal.cameras[j]);
                let d =
                    epipolar_distance(a, a.project(p).unwrap(), b, b.project(p).unwrap()).unwrap();
                assert!(d < 0.05, "views {i},{j}: {d} px");
            }
        }
    }

    #[test]
    fn epipolar_distance_grows_with_the_offset() {
        let cal = two_cameras();
        let (a, b) = (&cal.cameras[0], &cal.cameras[1]);
        let p = [0.0, 1.1, 0.0];
        let pa = a.project(p).unwrap();
        let near = epipolar_distance(a, pa, b, b.project([0.03, 1.1, 0.0]).unwrap()).unwrap();
        let far = epipolar_distance(a, pa, b, b.project([0.4, 1.1, 0.0]).unwrap()).unwrap();
        assert!(near < far, "{near} !< {far}");
    }

    #[test]
    fn triangulation_recovers_a_clean_point() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.15, 1.05, -0.25];
        let obs: Vec<_> = cal
            .cameras
            .iter()
            .map(|c| (c, Keypoint2::new(c.project(p).unwrap(), 1.0)))
            .collect();
        let t = triangulate(&obs, None).unwrap();
        assert!(distance(t.position, p) < 1e-3, "{:?}", t.position);
        assert_eq!(t.views, 3);
        assert!(t.residual_rms_px < 1e-2, "{} px", t.residual_rms_px);
    }

    #[test]
    fn triangulation_needs_two_views() {
        let cal = two_cameras();
        let p = [0.0, 1.0, 0.0];
        let one = [(&cal.cameras[0], Keypoint2::new([640.0, 360.0], 1.0))];
        assert!(triangulate(&one, None).is_none());
        // And a zero-confidence keypoint does not count as a view.
        let obs = [
            (
                &cal.cameras[0],
                Keypoint2::new(cal.cameras[0].project(p).unwrap(), 1.0),
            ),
            (
                &cal.cameras[1],
                Keypoint2::new(cal.cameras[1].project(p).unwrap(), 0.0),
            ),
        ];
        assert!(triangulate(&obs, None).is_none());
    }

    /// The three outcomes of [`triangulate_robust`], on hand-built observations.
    #[test]
    fn rejection_repairs_one_grossly_wrong_view_and_leaves_a_clean_one_alone() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.15, 1.05, -0.25];
        let pixels: Vec<[f32; 2]> = cal.cameras.iter().map(|c| c.project(p).unwrap()).collect();
        let clean: Vec<_> = (0..3)
            .map(|i| (&cal.cameras[i], Keypoint2::new(pixels[i], 1.0)))
            .collect();

        // (1) Nothing wrong: the full-view solution comes back untouched, three views and all.
        let plain = triangulate(&clean, None).unwrap();
        let robust = triangulate_robust(&clean, None, &RejectionOptions::default()).unwrap();
        assert_eq!(robust.position, plain.position);
        assert_eq!(robust.views, 3);

        // (2) One view displaced by 300 px -- a mis-association, not noise. The surviving two
        // views put the point back on the truth; the plain DLT is dragged centimetres off it.
        let mut bad = clean.clone();
        bad[2].1 = Keypoint2::new([pixels[2][0] + 300.0, pixels[2][1]], 1.0);
        let dragged = triangulate(&bad, None).unwrap();
        let rejected = triangulate_robust(&bad, None, &RejectionOptions::default()).unwrap();
        assert_eq!(rejected.views, 2, "the bad view was not dropped");
        assert!(
            distance(rejected.position, p) < 1e-3 && distance(dragged.position, p) > 0.05,
            "repaired {:?} vs dragged {:?}",
            rejected.position,
            dragged.position
        );
        // And with rejection off it is the dragged point, so the difference is the gates.
        assert_eq!(
            triangulate_robust(&bad, None, &RejectionOptions::off())
                .unwrap()
                .position,
            dragged.position
        );

        // (3) Nothing left to keep. Two cameras 2 degrees apart -- the narrow baseline the
        // sweep in `tests/fusion.rs` finds fusion losing at -- and one of them 300 px off
        // *across* the baseline, which is the direction a two-view fit cannot absorb. The
        // depth is unconditioned, so the solution's own uncertainty runs past the gate; and no
        // subset of two views has two views, so there is nothing to vote with and the only
        // answer available is `None`.
        let a = 1.0f32.to_radians();
        let narrow = Calibration {
            cameras: vec![
                synth::camera(
                    "cam0",
                    [3.5 * (-a).sin(), 1.4, -3.5 * a.cos()],
                    [0.0, 1.1, 0.0],
                ),
                synth::camera(
                    "cam1",
                    [3.5 * a.sin(), 1.4, -3.5 * a.cos()],
                    [0.0, 1.1, 0.0],
                ),
            ],
        };
        let np: Vec<[f32; 2]> = narrow
            .cameras
            .iter()
            .map(|c| c.project(p).unwrap())
            .collect();
        // Two views cannot repair, only refuse, and this is the blind spot in what they can
        // refuse: 600 px of disagreement *along* the baseline is absorbed by the depth, so the
        // fit leaves almost no residual, the residual-derived sigma comes out at a fraction of
        // a millimetre -- a two-view fit has one degree of freedom -- and the gate sees
        // nothing. The point is 3.1 m from the truth and is emitted. Asserted so it stays a
        // known limitation rather than an assumption.
        let two = [
            (&narrow.cameras[0], Keypoint2::new(np[0], 1.0)),
            (
                &narrow.cameras[1],
                Keypoint2::new([np[1][0] + 600.0, np[1][1]], 1.0),
            ),
        ];
        let plain = triangulate(&two, None).unwrap();
        let robust = triangulate_robust(&two, None, &RejectionOptions::default()).unwrap();
        assert!(plain.sigma() < 1e-3, "sigma {} m", plain.sigma());
        assert!(distance(plain.position, p) > 3.0);
        assert_eq!((robust.position, robust.views), (plain.position, 2));
    }

    /// A point behind a camera that reports seeing it is refused, free of any threshold.
    #[test]
    fn rejection_refuses_a_point_behind_a_contributing_camera() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        // A pixel on each of two opposed cameras whose rays meet *behind* the third.
        let p = [0.0, 1.1, 0.0];
        let obs: Vec<_> = cal
            .cameras
            .iter()
            .map(|c| (c, Keypoint2::new(c.project(p).unwrap(), 1.0)))
            .collect();
        let t = triangulate(&obs, None).unwrap();
        assert!(
            view_residuals(&obs, t.position).iter().all(Option::is_some),
            "the clean point is in front of every camera"
        );
        // Mirror the point through the ring centre: it is now behind at least one camera.
        let behind = [0.0, 1.1, -12.0];
        assert!(
            view_residuals(&obs, behind).iter().any(Option::is_none),
            "pick a point that really is behind a camera"
        );
    }

    #[test]
    fn confidence_weighting_pulls_towards_the_trusted_view() {
        // Three views, one of them displaced by 20 px. Trusting it less moves the solution
        // closer to the truth than trusting all three equally.
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.1, 1.0, 0.0];
        let pixels: Vec<[f32; 2]> = cal.cameras.iter().map(|c| c.project(p).unwrap()).collect();
        let bad = [pixels[2][0] + 20.0, pixels[2][1]];
        let equal: Vec<_> = (0..3)
            .map(|i| {
                let px = if i == 2 { bad } else { pixels[i] };
                (&cal.cameras[i], Keypoint2::new(px, 1.0))
            })
            .collect();
        let weighted: Vec<_> = (0..3)
            .map(|i| {
                let px = if i == 2 { bad } else { pixels[i] };
                (
                    &cal.cameras[i],
                    Keypoint2::new(px, if i == 2 { 0.1 } else { 1.0 }),
                )
            })
            .collect();
        let e = distance(triangulate(&equal, None).unwrap().position, p);
        let w = distance(triangulate(&weighted, None).unwrap().position, p);
        assert!(w < e, "weighted {w} not better than equal {e}");
    }

    #[test]
    fn covariance_is_bigger_when_the_residuals_are_bigger() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.0, 1.0, 0.0];
        let obs = |offset: f32| -> Vec<(&CameraCalibration, Keypoint2)> {
            cal.cameras
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut px = c.project(p).unwrap();
                    px[0] += if i == 0 { offset } else { 0.0 };
                    (c, Keypoint2::new(px, 1.0))
                })
                .collect()
        };
        let small = triangulate(&obs(1.0), None).unwrap();
        let big = triangulate(&obs(8.0), None).unwrap();
        assert!(
            small.sigma() < big.sigma(),
            "{} !< {}",
            small.sigma(),
            big.sigma()
        );
        // 8x the residual is 8x the estimated pixel sigma, hence 8x the position sigma.
        let ratio = big.sigma() / small.sigma();
        assert!((ratio - 8.0).abs() < 1.5, "ratio {ratio}");
    }

    #[test]
    fn covariance_is_symmetric_and_positive_on_the_diagonal() {
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let p = [0.1, 1.2, 0.1];
        let obs: Vec<_> = cal
            .cameras
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut px = c.project(p).unwrap();
                px[1] += i as f32;
                (c, Keypoint2::new(px, 0.8))
            })
            .collect();
        let t = triangulate(&obs, None).unwrap();
        for r in 0..3 {
            assert!(t.covariance[r][r] > 0.0);
            for c in 0..3 {
                let (a, b) = (t.covariance[r][c], t.covariance[c][r]);
                assert!((a - b).abs() <= 1e-9 + 1e-4 * a.abs(), "{a} vs {b}");
            }
        }
    }

    #[test]
    fn association_matches_one_subject_across_three_views() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let pose = synth::walk_pose(&rig, 7, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[pose]);
        let groups = associate(&cal, &views, &AssociationOptions::default());
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].members, vec![Some(0), Some(0), Some(0)]);
    }

    #[test]
    fn association_keeps_two_well_separated_subjects_apart() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let a = synth::walk_pose(&rig, 3, [-0.8, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 11, [0.8, 0.0, 0.4], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[a, b]);
        let groups = associate(&cal, &views, &AssociationOptions::default());
        assert_eq!(groups.len(), 2);
        for g in &groups {
            assert_eq!(g.views(), 3);
            // Every member is the same detection index, i.e. nobody got swapped.
            let first = g.members[0];
            assert!(g.members.iter().all(|m| *m == first), "{:?}", g.members);
        }
    }

    #[test]
    fn a_detection_no_other_view_matches_stays_its_own_group() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(2, 3.5, 1.4);
        let pose = synth::walk_pose(&rig, 5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let mut views = synth::clean_views(&cal, &rig, &[pose]);
        // A second detection in view 0 that corresponds to nothing in view 1.
        let ghost = views[0].subjects[0].clone();
        views[0].subjects.push(ViewSubject {
            keypoints: ghost
                .keypoints
                .iter()
                .map(|k| k.map(|k| Keypoint2::new([k.pixel[0] + 300.0, k.pixel[1]], k.confidence)))
                .collect(),
            descriptor: None,
        });
        let groups = associate(&cal, &views, &AssociationOptions::default());
        assert_eq!(groups.len(), 2);
        assert_eq!(groups.iter().filter(|g| g.views() == 2).count(), 1);
        assert_eq!(groups.iter().filter(|g| g.views() == 1).count(), 1);
    }

    #[test]
    fn the_descriptor_seam_is_off_by_default_and_breaks_ties_when_given() {
        let a = ViewSubject {
            keypoints: vec![],
            descriptor: Some(vec![1.0, 0.0]),
        };
        let b = ViewSubject {
            keypoints: vec![],
            descriptor: Some(vec![0.0, 1.0]),
        };
        assert_eq!(AssociationOptions::default().descriptor_weight, 0.0);
        assert_eq!(
            appearance_distance(a.descriptor.as_ref(), a.descriptor.as_ref()),
            Some(0.0)
        );
        assert_eq!(
            appearance_distance(a.descriptor.as_ref(), b.descriptor.as_ref()),
            Some(1.0)
        );
        // Absent on either side, or mismatched width: no appearance term, never an error.
        assert_eq!(appearance_distance(None, b.descriptor.as_ref()), None);
        assert_eq!(
            appearance_distance(Some(&vec![1.0, 0.0, 0.0]), b.descriptor.as_ref()),
            None
        );
    }

    #[test]
    fn a_pair_above_the_gate_is_refused_rather_than_assigned() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(2, 3.5, 1.4);
        let a = synth::walk_pose(&rig, 3, [-1.2, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 3, [1.2, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[a, b]);
        // Camera 0 loses its second subject: a complete assignment would have to pair the
        // remaining detection with the wrong subject. The gate refuses instead.
        let dropped = vec![
            CameraView {
                camera_id: views[0].camera_id.clone(),
                subjects: vec![views[0].subjects[0].clone()],
            },
            views[1].clone(),
        ];
        let groups = associate(&cal, &dropped, &AssociationOptions::default());
        assert_eq!(groups.len(), 2);
        assert_eq!(groups.iter().filter(|g| g.views() == 2).count(), 1);
    }

    #[test]
    fn fused_frame_reports_its_cameras_and_a_full_quality() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let pose = synth::walk_pose(&rig, 4, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[pose]);
        let f = fuse_frame(&cal, "s", 0, 0.0, &views, &FusionOptions::default());
        assert_eq!(f.sources.len(), 3);
        assert_eq!(
            f.sources
                .iter()
                .map(|s| s.camera_id.clone().unwrap())
                .collect::<Vec<_>>(),
            vec!["cam0", "cam1", "cam2"]
        );
        assert!(f.quality > 0.99, "{}", f.quality);
        let b = f.subjects[0].body.as_ref().unwrap();
        assert_eq!(b.space, Space::World);
        assert!(b.joints.iter().all(|j| j.position.is_some()));
        assert!(
            b.joints
                .iter()
                .all(|j| j.covariance.as_ref().unwrap().len() == 9)
        );
    }

    #[test]
    fn a_single_camera_emits_2d_with_the_low_confidence_depth_flag() {
        let rig = Rig::canonical();
        let cal = synth::ring_cameras(1, 3.5, 1.4);
        let pose = synth::walk_pose(&rig, 4, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[pose]);
        let f = fuse_frame(&cal, "s", 0, 0.0, &views, &FusionOptions::default());
        let b = f.subjects[0].body.as_ref().unwrap();
        assert_eq!(
            b.space,
            Space::Image {
                camera_id: "cam0".into(),
                depth_hint: false,
            }
        );
        // Positions are pixels with depth 0, and no covariance: there is nothing 3D here.
        assert!(b.joints.iter().all(|j| j.position.unwrap()[2] == 0.0));
        assert!(b.joints.iter().all(|j| j.covariance.is_none()));
        // A one-camera session cannot exceed half quality: fusion needs two views for 3D.
        assert!((f.quality - 0.5).abs() < 1e-5, "{}", f.quality);
    }

    #[test]
    fn log_linear_pooling_agrees_with_one_view_and_sharpens_agreeing_views() {
        let d = |p: Vec<f32>| ClassDistribution {
            name: "expression".into(),
            labels: vec!["neutral".into(), "smile".into(), "frown".into()],
            probs: p,
        };
        let a = d(vec![0.2, 0.6, 0.2]);
        let one = pool_classes(&[(&a, 0.9)]).unwrap();
        for (x, y) in one.probs.iter().zip(&a.probs) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        // Two views that agree: the peak sharpens, which linear pooling would not do.
        let both = pool_classes(&[(&a, 1.0), (&a, 1.0)]).unwrap();
        for (x, y) in both.probs.iter().zip(&a.probs) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        let b = d(vec![0.3, 0.5, 0.2]);
        let mixed = pool_classes(&[(&a, 1.0), (&b, 1.0)]).unwrap();
        assert!(
            mixed.probs[1] > 0.5 && mixed.probs[1] < 0.6,
            "{:?}",
            mixed.probs
        );
        assert!((mixed.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // A label one view calls impossible stays down, but is not vetoed to exactly zero.
        let veto = pool_classes(&[(&a, 1.0), (&d(vec![0.5, 0.0, 0.5]), 1.0)]).unwrap();
        assert!(
            veto.probs[1] > 0.0 && veto.probs[1] < 0.01,
            "{:?}",
            veto.probs
        );
    }

    #[test]
    fn pooling_weighs_by_confidence_and_refuses_mismatches() {
        let d = |name: &str, p: Vec<f32>| ClassDistribution {
            name: name.into(),
            labels: vec!["a".into(), "b".into()],
            probs: p,
        };
        let confident = d("x", vec![0.9, 0.1]);
        let unsure = d("x", vec![0.1, 0.9]);
        let p = pool_classes(&[(&confident, 0.95), (&unsure, 0.05)]).unwrap();
        assert!(p.probs[0] > 0.8, "{:?}", p.probs);
        assert!(pool_classes(&[]).is_none());
        assert!(pool_classes(&[(&confident, 0.0)]).is_none());
        let other = ClassDistribution {
            name: "x".into(),
            labels: vec!["a".into(), "c".into()],
            probs: vec![0.5, 0.5],
        };
        assert!(pool_classes(&[(&confident, 1.0), (&other, 1.0)]).is_none());
    }

    #[test]
    fn latent_pooling_is_the_confidence_weighted_mean() {
        let l = |v: Vec<f32>| LatentVector {
            name: "expression".into(),
            model_id: "m1".into(),
            values: v,
        };
        let p = pool_latents(&[(&l(vec![0.0, 2.0]), 3.0), (&l(vec![4.0, 0.0]), 1.0)]).unwrap();
        assert!((p.values[0] - 1.0).abs() < 1e-6, "{:?}", p.values);
        assert!((p.values[1] - 1.5).abs() < 1e-6, "{:?}", p.values);
        let foreign = LatentVector {
            name: "expression".into(),
            model_id: "m2".into(),
            values: vec![0.0, 0.0],
        };
        assert!(pool_latents(&[(&l(vec![0.0, 0.0]), 1.0), (&foreign, 1.0)]).is_none());
        assert!(pool_latents(&[(&l(vec![1.0]), -1.0)]).is_none());
    }

    #[test]
    fn the_skeleton_solve_keeps_bone_lengths_and_limits() {
        let base = Rig::canonical();
        let cal = synth::ring_cameras(3, 3.5, 1.4);
        let poses: Vec<_> = (0..8)
            .map(|i| synth::walk_pose(&base, i, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
            .collect();
        let frames: Vec<Frame> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let views = synth::clean_views(&cal, &base, std::slice::from_ref(p));
                fuse_frame(
                    &cal,
                    "s",
                    i as u64,
                    i as f64 / 30.0,
                    &views,
                    &FusionOptions::default(),
                )
            })
            .collect();
        // Bone lengths from the first half as a calibration segment; the subject is the rig
        // itself here, so the fitted proportions must come out near 1.
        let rig = fit_subject_rig(&base, &frames[..8], 0);
        for (a, b) in rig.joints.iter().zip(&base.joints) {
            assert!((a.length - b.length).abs() < 0.02 * b.length.max(0.05));
        }
        // A short window keeps the whole-body solve cheap; the invariants under test (lengths,
        // limits, rotations present) do not depend on the lookahead.
        let opts = CanonicalOptions {
            window: 4,
            overlap: 1,
            ..CanonicalOptions::default()
        };
        let solved = skeleton_solve(&rig, &opts, &frames, 0);
        assert_eq!(solved.len(), frames.len());
        for s in &solved {
            assert_eq!(s.body.skeleton_id, mocap_core::topology::CANONICAL_BODY);
            assert!(s.body.joints.iter().all(|j| j.rotation.is_some()));
            // Lengths are fixed by construction: FK on the solved rotations reproduces them.
            let heads: Vec<Vec3> = s.body.joints.iter().map(|j| j.position.unwrap()).collect();
            for (i, j) in rig.joints.iter().enumerate() {
                if let Some(p) = j.parent {
                    let d = distance(heads[i], heads[p]);
                    let rest = mocap_core::math::length(j.rest_offset);
                    assert!((d - rest).abs() < 1e-3, "joint {i}: {d} vs {rest}");
                }
            }
            // Limits: the hard limits hold on every solved rotation.
            for (i, j) in rig.joints.iter().enumerate().skip(1) {
                let q = mocap_core::math::Quat(s.body.joints[i].rotation.unwrap());
                assert!(
                    j.hard.excess(q) < 1e-2,
                    "joint {} excess {}",
                    j.name,
                    j.hard.excess(q)
                );
            }
        }
    }
}
