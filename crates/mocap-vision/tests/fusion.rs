//! The multi-camera fusion measurements (SPEC.md "Multi-camera fusion", `VIS-1`).
//!
//! Every number this file prints or asserts comes from **synthetic projections of canonical
//! motion with an invented noise model** ([`mocap_vision::synth`]), not from cameras. No real
//! multi-view footage has been fused in this repo. The point of the file is that the claims
//! about fusion are measurements with stated conditions, and that the conditions under which
//! fusion *stops* winning are found here rather than in the field.
//!
//! Run with `cargo test -p mocap-vision --test fusion -- --nocapture` to see the numbers.

use mocap_core::calibration::Calibration;
use mocap_core::math::{Vec3, distance};
use mocap_core::stream::{BodyObservation, Frame, Space};
use mocap_rig::rig::Rig;
use mocap_vision::fusion::{
    AssociationOptions, FusionOptions, RejectionOptions, associate, fuse_frame, oracle_depth_point,
};
use mocap_vision::outputs::{DepthSource, LiftError, LiftedJoint, MonocularLift, OutputSet};
use mocap_vision::synth::{self, ErrorModel, Renderer};

const FRAMES: usize = 40;

/// One sweep of the harness: a walk rendered into `cal` with `models`, fused, and compared
/// against each single view.
struct Run {
    /// Mean per-joint fused 3D error, metres.
    fused_mean: f32,
    /// Mean per-joint error of each view's back-projection at the *joint's* true depth: the
    /// oracle baseline, which is given the one thing a monocular view cannot have.
    oracle_mean: Vec<f32>,
    /// Mean per-joint error of each view's back-projection at the *subject's* true depth (one
    /// depth for the whole body): the plausible monocular baseline, since a single global depth
    /// is roughly what scale gives a monocular lift.
    plane_mean: Vec<f32>,
    /// `(predicted sqrt(trace(cov)), actual |error|)` per fused joint, metres.
    calibration: Vec<(f32, f32)>,
    /// The same pairs, tagged with the joint they came from.
    per_joint: Vec<(usize, (f32, f32))>,
    /// Mean fraction of joints that came out fused.
    coverage: f32,
    /// Mean frame quality.
    quality: f32,
    frames: Vec<Frame>,
}

impl Run {
    /// The best single view under the oracle-depth baseline.
    fn best_oracle_view(&self) -> f32 {
        self.oracle_mean
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
    }

    /// The best single view under the one-depth-per-subject baseline.
    fn best_plane_view(&self) -> f32 {
        self.plane_mean
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
    }

    /// Pearson correlation of the predicted standard deviation with the actual error.
    fn correlation(&self) -> f32 {
        pearson(&self.calibration)
    }

    /// Median of `|error| / predicted std`: 1 is a perfectly calibrated covariance.
    fn calibration_ratio(&self) -> f32 {
        let mut r: Vec<f32> = self
            .calibration
            .iter()
            .filter(|(s, _)| *s > 0.0)
            .map(|(s, e)| e / s)
            .collect();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        r.get(r.len() / 2).copied().unwrap_or(f32::NAN)
    }

    /// Correlation of the per-joint *mean* prediction with the per-joint mean error, over the
    /// run. Averaging out each joint's own sampling noise leaves the part of the covariance that
    /// is geometry rather than one frame's residuals.
    fn correlation_by_joint(&self, joints: usize) -> f32 {
        let mut acc = vec![(0.0f32, 0.0f32, 0usize); joints];
        for (j, (s, e)) in self.per_joint.iter().copied() {
            acc[j].0 += s;
            acc[j].1 += e;
            acc[j].2 += 1;
        }
        let means: Vec<(f32, f32)> = acc
            .iter()
            .filter(|a| a.2 > 0)
            .map(|a| (a.0 / a.2 as f32, a.1 / a.2 as f32))
            .collect();
        pearson(&means)
    }

    /// The largest absolute coordinate any emitted joint carries, over every body in every
    /// space -- which is the measure `VIS-1` quoted its 924 m by, and **its units are not
    /// metres**: a single-camera body is `Space::Image` and its positions are pixels. Kept
    /// because that is the number the SPEC used to report; read
    /// [`Run::worst_world_coordinate`] for the one that is in metres.
    fn worst_coordinate(&self) -> f32 {
        self.bodies()
            .flat_map(|b| b.joints.iter())
            .filter_map(|j| {
                j.position
                    .map(|p| p.iter().map(|v| v.abs()).fold(0.0, f32::max))
            })
            .fold(0.0f32, f32::max)
    }

    /// The largest absolute world coordinate any **triangulated** joint was placed at, metres:
    /// the question "did the DLT put a point outside the capture volume" asks this one.
    fn worst_world_coordinate(&self) -> f32 {
        self.bodies()
            .filter(|b| matches!(b.space, Space::World))
            .flat_map(|b| b.joints.iter())
            .filter_map(|j| {
                j.position
                    .map(|p| p.iter().map(|v| v.abs()).fold(0.0, f32::max))
            })
            .fold(0.0f32, f32::max)
    }

    fn bodies(&self) -> impl Iterator<Item = &BodyObservation> {
        self.frames
            .iter()
            .flat_map(|f| f.subjects.iter().filter_map(|s| s.body.as_ref()))
    }

    /// Bodies emitted as triangulated 3D, and bodies emitted as one camera's 2D.
    fn spaces(&self) -> (usize, usize) {
        let world = self
            .bodies()
            .filter(|b| matches!(b.space, Space::World))
            .count();
        (world, self.bodies().count() - world)
    }

    /// Fraction of joints whose error is within `k` predicted standard deviations.
    fn coverage_within(&self, k: f32) -> f32 {
        let n = self.calibration.len() as f32;
        self.calibration
            .iter()
            .filter(|(s, e)| *e <= k * *s)
            .count() as f32
            / n.max(1.0)
    }
}

fn pearson(pairs: &[(f32, f32)]) -> f32 {
    let n = pairs.len() as f32;
    if n < 2.0 {
        return f32::NAN;
    }
    let mx = pairs.iter().map(|p| p.0).sum::<f32>() / n;
    let my = pairs.iter().map(|p| p.1).sum::<f32>() / n;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (x, y) in pairs {
        cov += (x - mx) * (y - my);
        vx += (x - mx) * (x - mx);
        vy += (y - my) * (y - my);
    }
    cov / (vx.sqrt() * vy.sqrt()).max(1e-20)
}

fn run(cal: &Calibration, rig: &Rig, models: Vec<ErrorModel>, seed: u64, pooled: bool) -> Run {
    run_with(cal, rig, models, seed, pooled, RejectionOptions::default())
}

fn run_with(
    cal: &Calibration,
    rig: &Rig,
    models: Vec<ErrorModel>,
    seed: u64,
    pooled: bool,
    rejection: RejectionOptions,
) -> Run {
    run_opts(
        cal,
        rig,
        models,
        seed,
        FusionOptions {
            pooled_sigma: pooled,
            rejection,
            ..FusionOptions::default()
        },
    )
}

fn run_opts(
    cal: &Calibration,
    rig: &Rig,
    models: Vec<ErrorModel>,
    seed: u64,
    opts: FusionOptions,
) -> Run {
    let mut r = Renderer::new(models, seed);
    let mut fused_err = (0.0f64, 0usize);
    let mut oracle_err = vec![(0.0f64, 0usize); cal.cameras.len()];
    let mut plane_err = vec![(0.0f64, 0usize); cal.cameras.len()];
    let mut calibration = vec![];
    let mut per_joint = vec![];
    let mut coverage = 0.0f64;
    let mut quality = 0.0f64;
    let mut frames = vec![];
    for i in 0..FRAMES {
        let pose = synth::walk_pose(rig, i, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let truth: Vec<Vec3> = synth::truth(rig, &pose);
        let views = r.frame(cal, rig, &[pose]);
        // The two single-view baselines, from the very same keypoints: the joint's own true
        // depth, and one true depth for the whole subject (its root).
        for (v, cam) in views.iter().enumerate() {
            let c = cal.camera(&cam.camera_id).unwrap();
            for (j, k) in cam.subjects[0].keypoints.iter().enumerate() {
                let Some(k) = k else { continue };
                if let Some(p) = oracle_depth_point(c, *k, truth[j]) {
                    oracle_err[v].0 += distance(p, truth[j]) as f64;
                    oracle_err[v].1 += 1;
                }
                if let Some(p) = oracle_depth_point(c, *k, truth[0]) {
                    plane_err[v].0 += distance(p, truth[j]) as f64;
                    plane_err[v].1 += 1;
                }
            }
        }
        let f = fuse_frame(cal, "synthetic", i as u64, i as f64 / 30.0, &views, &opts);
        quality += f.quality as f64;
        if let Some(b) = f.subjects.first().and_then(|s| s.body.as_ref()) {
            let mut fused = 0;
            for j in &b.joints {
                let Some(p) = j.position else { continue };
                fused += 1;
                let e = distance(p, truth[j.joint_id as usize]);
                fused_err.0 += e as f64;
                fused_err.1 += 1;
                if let Some(c) = &j.covariance {
                    let trace = c[0] + c[4] + c[8];
                    calibration.push((trace.max(0.0).sqrt(), e));
                    per_joint.push((j.joint_id as usize, (trace.max(0.0).sqrt(), e)));
                }
            }
            coverage += fused as f64 / b.joints.len() as f64;
        }
        frames.push(f);
    }
    Run {
        fused_mean: (fused_err.0 / fused_err.1.max(1) as f64) as f32,
        oracle_mean: oracle_err
            .iter()
            .map(|(s, n)| (s / (*n).max(1) as f64) as f32)
            .collect(),
        plane_mean: plane_err
            .iter()
            .map(|(s, n)| (s / (*n).max(1) as f64) as f32)
            .collect(),
        calibration,
        per_joint,
        coverage: (coverage / FRAMES as f64) as f32,
        quality: (quality / FRAMES as f64) as f32,
        frames,
    }
}

/// The headline claim, and the conditions it is measured under: three cameras on a 3.5 m ring
/// at 1.4 m aimed at chest height, 1280x720 at f = 900 px, a 40-frame 1 Hz walk at the ring
/// centre, 3 px of jitter on every camera, no dropout or occlusion.
///
/// **Two single-view baselines**, because the generous one is almost unbeatable and saying so
/// is the point:
/// - *plane depth*: the keypoint's ray placed at the subject's true root depth, one depth for
///   the whole body. This is about what a monocular lift can hope for from scale, and it is the
///   baseline the claim "fused 3D beats the best single view" is worth asserting against.
/// - *oracle depth*: the ray placed at each joint's own true depth. Nothing in this repo can do
///   that -- it is handed the quantity a single view fundamentally lacks -- so it leaves only
///   the two in-image error components, and fusion only just beats it.
#[test]
fn fused_3d_beats_the_best_single_view() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let r = run(&cal, &rig, vec![ErrorModel::jitter(3.0); 3], 2026, false);
    let (plane, oracle) = (r.best_plane_view(), r.best_oracle_view());
    eprintln!(
        "3 cameras, 3 px jitter: fused {:.4} m | best single view: plane depth {plane:.4} m \
         ({:.1}x), oracle depth {oracle:.4} m ({:.2}x) | per view plane {:?}",
        r.fused_mean,
        plane / r.fused_mean,
        oracle / r.fused_mean,
        r.plane_mean
            .iter()
            .map(|e| (e * 1e4).round() / 1e4)
            .collect::<Vec<_>>(),
    );
    assert!(
        r.fused_mean < plane,
        "fused {} vs plane-depth {plane}",
        r.fused_mean
    );
    assert!(
        r.fused_mean < oracle,
        "fused {} vs oracle-depth {oracle}",
        r.fused_mean
    );
    // The margins measured at this noise level and geometry, with slack for the seed.
    assert!(
        plane / r.fused_mean > 8.0,
        "plane margin {}",
        plane / r.fused_mean
    );
    assert!(
        oracle / r.fused_mean > 1.01,
        "oracle margin {}",
        oracle / r.fused_mean
    );
    assert!(r.coverage > 0.99, "coverage {}", r.coverage);
}

/// The same claim across a jitter sweep: it is not a property of one noise level.
#[test]
fn fusion_wins_across_the_jitter_sweep() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    for px in [0.5f32, 1.0, 3.0, 8.0, 20.0] {
        let r = run(&cal, &rig, vec![ErrorModel::jitter(px); 3], 7, false);
        let (plane, oracle) = (r.best_plane_view(), r.best_oracle_view());
        eprintln!(
            "jitter {px:>4} px: fused {:.4} m, best single view plane {plane:.4} m ({:.1}x), \
             oracle {oracle:.4} m ({:.2}x)",
            r.fused_mean,
            plane / r.fused_mean,
            oracle / r.fused_mean
        );
        assert!(
            r.fused_mean < plane,
            "jitter {px} px: fused {} vs plane {plane}",
            r.fused_mean
        );
        assert!(
            r.fused_mean < oracle,
            "jitter {px} px: fused {} vs oracle {oracle}",
            r.fused_mean
        );
    }
}

/// Where fusion stops winning. A fusion that never loses has not been tested, so three failure
/// directions are swept and the crossing points are reported.
///
/// 1. **One good camera, two bad ones.** Fusion weights by confidence, and the synthetic
///    confidence is a declared function of the jitter, but the weighting is not a rejection:
///    past some ratio the bad cameras drag the solution off the good camera's ray.
/// 2. **A narrow baseline.** Triangulation's depth conditioning dies with the baseline, so
///    below some camera separation even the plane-depth single view wins.
/// 3. **Gross noise.** Past about 30 px of jitter on every camera the views stop merging at
///    all: association's epipolar gate refuses them and every subject comes out as
///    single-camera 2D. The triangulation itself stays inside the capture volume here, which
///    is a correction to what this test used to report -- see the comment on that sweep and
///    `outlier_rejection_bounds_the_triangulated_point` for the case where the DLT really does
///    blow up.
#[test]
fn where_fusion_stops_winning() {
    let rig = Rig::canonical();

    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let mut asymmetric_crossing = None;
    let mut asymmetric_oracle_crossing = None;
    for bad in [3.0f32, 10.0, 30.0, 90.0] {
        let models = vec![
            ErrorModel::jitter(0.5),
            ErrorModel::jitter(bad),
            ErrorModel::jitter(bad),
        ];
        let r = run(&cal, &rig, models, 11, false);
        let (plane, oracle) = (r.best_plane_view(), r.best_oracle_view());
        let won = r.fused_mean < plane;
        let (world, image) = r.spaces();
        eprintln!(
            "one camera at 0.5 px, two at {bad:>5} px: fused {:.4} m, best single plane \
             {plane:.4} m, oracle {oracle:.4} m -> {} ({world} bodies fused, {image} \
             single-camera, worst world coordinate {:.1} m)",
            r.fused_mean,
            if won { "fusion wins" } else { "FUSION LOSES" },
            r.worst_world_coordinate(),
        );
        // Which failure it is matters, and the `fused_mean` alone does not say: once
        // association refuses to merge, what it averages is single-camera `[u, v, 0]` in
        // **pixels** against a metric truth. The triangulation stays inside the volume.
        assert!(
            r.worst_world_coordinate() < 5.0,
            "a triangulated point left the volume at {bad} px: {:.1} m",
            r.worst_world_coordinate()
        );
        if !won && asymmetric_crossing.is_none() {
            asymmetric_crossing = Some(bad);
        }
        if r.fused_mean > oracle && asymmetric_oracle_crossing.is_none() {
            asymmetric_oracle_crossing = Some(bad);
        }
    }

    let mut baseline_crossing = None;
    for degrees in [60.0f32, 30.0, 15.0, 8.0, 4.0, 2.0] {
        // Two cameras `degrees` apart on the same 3.5 m ring: a shrinking baseline.
        let a = degrees.to_radians() * 0.5;
        let cal = Calibration {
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
        let r = run(&cal, &rig, vec![ErrorModel::jitter(3.0); 2], 13, false);
        let (plane, oracle) = (r.best_plane_view(), r.best_oracle_view());
        let won = r.fused_mean < plane;
        eprintln!(
            "baseline {degrees:>5} deg: fused {:.4} m, best single plane {plane:.4} m, oracle \
             {oracle:.4} m -> {}",
            r.fused_mean,
            if won { "fusion wins" } else { "FUSION LOSES" }
        );
        if !won && baseline_crossing.is_none() {
            baseline_crossing = Some(degrees);
        }
    }

    // Gross noise on every camera, at the **default** association gate. This is where
    // `VIS-1` reported "the DLT emits points up to 924 m out", and that reading was wrong:
    // past the 30 px epipolar gate association refuses to merge the views (which the
    // association section already measures), fusion falls back to single-camera mode, and a
    // single-camera body carries `[u, v, 0]` in **pixels**. The 924 was a pixel coordinate of
    // a 1280-wide image, and the "mean error" was a pixel-to-metre distance. What the
    // triangulation actually did is the world coordinate, and it stays inside the volume.
    let mut refused_to_merge = None;
    for px in [10.0f32, 30.0, 60.0, 120.0] {
        let r = run(&cal, &rig, vec![ErrorModel::jitter(px); 3], 17, false);
        let (world, image) = r.spaces();
        eprintln!(
            "jitter {px:>5} px on all three: worst world coordinate {:.1} m, worst coordinate \
             in any space {:.1} (pixels where the body is 2D), {world} bodies fused, {image} \
             single-camera",
            r.worst_world_coordinate(),
            r.worst_coordinate(),
        );
        assert!(
            r.worst_world_coordinate() < 5.0,
            "a triangulated point left the capture volume at {px} px: {:.1} m",
            r.worst_world_coordinate()
        );
        if image > world && refused_to_merge.is_none() {
            refused_to_merge = Some(px);
        }
    }
    assert!(
        refused_to_merge.is_some(),
        "association never refused; this sweep is not measuring what it claims"
    );

    // Every failure direction must actually be reachable in its sweep: a sweep in which
    // nothing loses has not tested anything.
    assert!(
        baseline_crossing.is_some(),
        "no baseline narrow enough to lose; widen the sweep"
    );
    assert!(
        asymmetric_crossing.is_some(),
        "no camera bad enough to lose; widen the sweep"
    );
    assert!(
        asymmetric_oracle_crossing.is_some(),
        "the one good camera never beat the fusion; widen the sweep"
    );
    eprintln!(
        "crossings: asymmetric from {asymmetric_crossing:?} px on the two bad cameras (and from \
         {asymmetric_oracle_crossing:?} px against that camera's own oracle depth), narrow \
         baseline from {baseline_crossing:?} degrees and below, and association refusing to \
         merge from {refused_to_merge:?} px of jitter"
    );
}

/// Outlier rejection in the triangulation, the half of `VIS-1` that was missing.
///
/// **What the case `VIS-1` named turned out to be.** It reported the DLT emitting points "up to
/// 924 m out" at 30 px of jitter on three views. That is not what happens: at 30 px the
/// epipolar gate refuses to merge the views (the association sweep measures the same refusal),
/// fusion falls back to single-camera mode, and a single-camera body carries `[u, v, 0]` in
/// **pixels**. 924 was a pixel coordinate of a 1280-wide image, and the "636 m mean error" was
/// a pixel-to-metre distance. The worst *world* coordinate in that sweep is 2.1 m, inside the
/// capture volume (asserted in `where_fusion_stops_winning`).
///
/// **The blowup is real, it is just further out.** To make the triangulation see gross noise at
/// all the association gate has to be opened, which this test does deliberately -- it is the
/// only way to ask what the DLT does with views that disagree, rather than what association
/// does with them. Then, with no rejection, the worst triangulated coordinate passes 100 m at
/// 200 px of jitter and 10 km at 400 px. With rejection it stays inside a few metres at every
/// level, the mean error is no worse, and the joints that cannot be saved come out **absent** --
/// no position, no covariance, zero confidence -- which is what `coverage` falling reports. A
/// missing joint is better than a fictional one 10 km from the volume, and `mocap-core`'s
/// contract has a way to say "not seen" and none to say "seen, somewhere absurd".
#[test]
fn outlier_rejection_bounds_the_triangulated_point() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    // The gate opened so the views merge and the question reaches the triangulation.
    let opts = |rejection| FusionOptions {
        association: AssociationOptions {
            max_epipolar_px: 1.0e6,
            ..AssociationOptions::default()
        },
        rejection,
        ..FusionOptions::default()
    };

    let mut unbounded = None;
    for px in [30.0f32, 60.0, 120.0, 200.0, 400.0] {
        let models = vec![ErrorModel::jitter(px); 3];
        let off = run_opts(
            &cal,
            &rig,
            models.clone(),
            17,
            opts(RejectionOptions::off()),
        );
        let on = run_opts(&cal, &rig, models, 17, opts(RejectionOptions::default()));
        eprintln!(
            "jitter {px:>5} px, gate open: no rejection worst {:>9.1} m mean {:>8.3} m \
             coverage {:.3} | rejection worst {:>6.1} m mean {:>6.3} m coverage {:.3}",
            off.worst_world_coordinate(),
            off.fused_mean,
            off.coverage,
            on.worst_world_coordinate(),
            on.fused_mean,
            on.coverage,
        );
        if off.worst_world_coordinate() > 100.0 && unbounded.is_none() {
            unbounded = Some(px);
        }
        // The whole point: whatever the noise, no point lands outside a volume a room could
        // hold, and rejecting is never paid for with a worse mean.
        assert!(
            on.worst_world_coordinate() < 10.0,
            "{px} px: rejection still placed a point {:.1} m out",
            on.worst_world_coordinate()
        );
        // What rejection costs in this regime, which is where it costs anything at all: the
        // leave-one-out misses of uniformly gross noise have a tail past the 150 px threshold,
        // so some joints lose a view they did not have to -- 2 % of the mean at 30 px, 21 % at
        // 60 px, where the worst point was inside the volume anyway. It is bought back from
        // 120 px up and overwhelmingly at 400 px (16.6 m of mean error becomes 2.2 m, and a
        // 10 km point becomes a 7.8 m one). **Every level here is a regime association refuses
        // to merge at all** -- the gate had to be forced open to reach it -- and inside the
        // usable range the cost is exactly zero
        // (`rejection_costs_nothing_when_there_is_no_outlier`).
        assert!(
            on.fused_mean <= off.fused_mean * 1.25,
            "{px} px: rejection made the mean error worse ({:.4} vs {:.4})",
            on.fused_mean,
            off.fused_mean
        );
        // Every surviving joint is still fully reported, and a refused one is absent rather
        // than zero-filled.
        for b in on.bodies() {
            for j in &b.joints {
                match j.position {
                    Some(_) => assert!(j.covariance.is_some() && j.confidence > 0.0),
                    None => assert!(j.covariance.is_none() && j.confidence == 0.0),
                }
            }
        }
    }
    assert!(
        unbounded.is_some(),
        "no jitter gross enough to blow the triangulation up; widen the sweep"
    );
    eprintln!("unbounded without rejection from {unbounded:?} px of jitter");
}

/// What rejection costs when there is no outlier, which is the measurement that decides whether
/// it is worth having: a method that discards a good view at low noise would trade a rare
/// catastrophe for a loss on every joint of every frame.
///
/// It costs **nothing, exactly**: across the jitter sweep the fused error with rejection is
/// bit-identical to the fused error without it, because the gates never engage. That is by
/// construction -- the full-view solution is returned unchanged unless it fails a gate or one
/// view's residual stands `outlier_ratio` above its peers -- and it is asserted rather than
/// argued, including `VIS-1`'s headline figures: 14.1 mm at 3 px and 9.7x the plane-depth
/// baseline, unchanged.
///
/// The threshold that makes this true is the *relative* one. An absolute residual gate was
/// measured first and rejected: at 20 px of jitter on every view the residuals are all around
/// 20 px, a 20 px absolute threshold fires on nearly every joint, and the fused error gets
/// **worse** -- 94.6 mm becomes 122.8 mm. An outlier is a view that disagrees with its peers.
#[test]
fn rejection_costs_nothing_when_there_is_no_outlier() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    for px in [0.5f32, 1.0, 3.0, 8.0, 20.0] {
        let models = vec![ErrorModel::jitter(px); 3];
        let off = run_with(
            &cal,
            &rig,
            models.clone(),
            7,
            false,
            RejectionOptions::off(),
        );
        let on = run_with(&cal, &rig, models, 7, false, RejectionOptions::default());
        eprintln!(
            "jitter {px:>4} px: fused {:.4} m without rejection, {:.4} m with, coverage \
             {:.3} vs {:.3}",
            off.fused_mean, on.fused_mean, off.coverage, on.coverage
        );
        assert_eq!(
            on.fused_mean, off.fused_mean,
            "rejection moved the fused error at {px} px of jitter"
        );
        assert_eq!(
            on.coverage, off.coverage,
            "rejection dropped a joint at {px} px"
        );
        assert_eq!(on.worst_world_coordinate(), off.worst_world_coordinate());
        if px == 3.0 {
            // `VIS-1`'s headline pair, unchanged by rejection.
            assert!(
                (on.fused_mean - 0.0141).abs() < 0.0005,
                "fused at 3 px is {:.4} m, not the 14.1 mm the SPEC reports",
                on.fused_mean
            );
            assert!(
                on.best_plane_view() / on.fused_mean >= 9.7,
                "the plane-depth margin fell to {:.2}x",
                on.best_plane_view() / on.fused_mean
            );
        }
    }
}

/// The minimum-view case: with two views there is nothing to vote with.
///
/// No subset of two views has two views, so the leave-one-out search cannot run at all and
/// rejection has only the gates that need no vote -- cheirality, and the solution's own
/// predicted uncertainty. So at two cameras rejection can **refuse, never repair**: at 3 px of
/// jitter it changes nothing (the gates never fire, and the dropped-view figure stands), and at
/// 120 px, where the plain DLT puts points two kilometres out, it refuses half the joints
/// instead of placing them. Half a skeleton with honest absences is the only answer available
/// at two views; the alternative is the two-kilometre one.
#[test]
fn at_two_views_rejection_can_only_refuse() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(2, 3.5, 1.4);
    let opts = |rejection| FusionOptions {
        association: AssociationOptions {
            max_epipolar_px: 1.0e6,
            ..AssociationOptions::default()
        },
        rejection,
        ..FusionOptions::default()
    };

    let clean_off = run_opts(
        &cal,
        &rig,
        vec![ErrorModel::jitter(3.0); 2],
        29,
        opts(RejectionOptions::off()),
    );
    let clean_on = run_opts(
        &cal,
        &rig,
        vec![ErrorModel::jitter(3.0); 2],
        29,
        opts(RejectionOptions::default()),
    );
    assert_eq!(clean_on.fused_mean, clean_off.fused_mean);
    assert_eq!(clean_on.coverage, 1.0);

    let gross_off = run_opts(
        &cal,
        &rig,
        vec![ErrorModel::jitter(120.0); 2],
        29,
        opts(RejectionOptions::off()),
    );
    let gross_on = run_opts(
        &cal,
        &rig,
        vec![ErrorModel::jitter(120.0); 2],
        29,
        opts(RejectionOptions::default()),
    );
    eprintln!(
        "two views: 3 px {:.4} m (coverage {:.3}) either way; 120 px {:.3} m worst {:.1} m \
         without rejection, {:.3} m worst {:.1} m coverage {:.3} with",
        clean_on.fused_mean,
        clean_on.coverage,
        gross_off.fused_mean,
        gross_off.worst_world_coordinate(),
        gross_on.fused_mean,
        gross_on.worst_world_coordinate(),
        gross_on.coverage,
    );
    assert!(
        gross_off.worst_world_coordinate() > 100.0 && gross_off.coverage == 1.0,
        "the two-view blowup is not reachable here; the rest of this test proves nothing"
    );
    // Refusal, not repair: coverage falls, and nothing is placed outside the volume.
    assert!(gross_on.coverage < 0.75, "{:.3}", gross_on.coverage);
    assert!(gross_on.worst_world_coordinate() < 10.0);
    assert!(gross_on.fused_mean < gross_off.fused_mean);
}

/// The mode a *residual* can see only once it is gross enough, and the one it cannot see at
/// all: a view whose keypoints are **consistently** offset.
///
/// A constant per-camera bias is the obvious bad view -- and the noise model reports full
/// confidence for it, since confidence here is a function of jitter alone, so confidence
/// weighting cannot attenuate it. It is also the case that decides which residual rejection
/// should read. In the *joint* solution it is invisible: the DLT moves the point until the error
/// is spread over all three views, and the biased view's residual ends up in the same ratio to
/// its peers' as ordinary noise does -- measured over 55 joints x 40 frames, a 160 px biased
/// view has a worst-to-next-worst residual ratio of median 1.51 and maximum 2.42, against median
/// 1.26 and maximum 3.02 for uniform 20 px jitter that fusion handles well, so the two
/// distributions overlap and no threshold on that quantity separates them. Against the solution
/// the *other two* views agree on by themselves, it is plainly visible, which is why
/// [`RejectionOptions`] gates on the leave-one-out residual.
///
/// What that buys and what it does not, measured: at 20 and 80 px of bias the view misses the
/// other two by less than the 150 px threshold and passes straight through, so fusion is dragged
/// exactly as far as it was before rejection existed; at 160 and 320 px it is dropped and the
/// error falls by 4.8x and 23x. The uncaught band is the honest cost of a threshold set where it
/// costs nothing at 20 px of jitter, and a bias is a calibration or detector failure rather than
/// an outlier -- calibration belongs to the external capture system.
#[test]
fn a_consistently_offset_view_is_caught_once_it_misses_what_the_others_agree_on() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let mut rows = vec![];
    for bias in [0.0f32, 20.0, 80.0, 160.0, 320.0] {
        let models = || {
            vec![
                ErrorModel::jitter(3.0),
                ErrorModel::jitter(3.0),
                ErrorModel {
                    bias_px: [bias, 0.0],
                    ..ErrorModel::jitter(3.0)
                },
            ]
        };
        let off = run_with(&cal, &rig, models(), 23, false, RejectionOptions::off());
        let on = run_with(&cal, &rig, models(), 23, false, RejectionOptions::default());
        let (world, image) = on.spaces();
        eprintln!(
            "one view biased {bias:>5} px: fused {:.4} m without rejection, {:.4} m with, \
             {world} bodies fused and {image} left over as single-camera",
            off.fused_mean, on.fused_mean,
        );
        assert_eq!(world, FRAMES);
        rows.push((bias, off.fused_mean, on.fused_mean, image));
    }
    // Up to 80 px the view is still inside the epipolar gate *and* inside the leave-one-out
    // threshold: association keeps it, rejection does not see it, and the result is identical
    // to no rejection at all.
    for (bias, off, on, image) in rows.iter().take(3) {
        assert_eq!(
            on, off,
            "{bias} px of bias was rejected, or partly rejected"
        );
        assert_eq!(
            *image, 0,
            "association refused the view at {bias} px of bias"
        );
    }
    // And the uncaught band really does cost something, which is why it is named.
    assert!(rows[2].2 > rows[0].2 * 5.0, "{rows:?}");
    // At 160 px association still merges all three views, so the drop is rejection's own.
    let (_, off, on, image) = rows[3];
    assert_eq!(image, 0);
    assert!(
        off / on > 4.0,
        "{off:.4} m became {on:.4} m, not a rejection"
    );
    // At 320 px the *earlier* refusal wins and rejection has nothing left to do: the epipolar
    // gate drops the biased view before the triangulation ever sees it, so the error is back
    // near the clean two-view figure with or without rejection, and the refused detection shows
    // up as a left-over single-camera body. Same ordering the association section reports --
    // this method's failures are refusals.
    let (_, off, on, image) = rows[4];
    assert!(image > 0, "the epipolar gate kept a 320 px biased view");
    assert_eq!(on, off);
    assert!(
        on < rows[0].2 * 2.0,
        "{on:.4} m against {:.4} m clean",
        rows[0].2
    );
}

/// The covariance is not merely finite: its *scale* matches the error it predicts, and the
/// part of it that is geometry correlates with which joints come out worse. Measured over
/// 3 cameras x 55 joints x 40 frames at 4 px of jitter.
///
/// The honest shape of the result, which the assertions follow: the covariance gets the error
/// scale right to within a few percent and keeps most joints inside two predicted standard
/// deviations, but the *per-frame per-joint* prediction barely correlates with that frame's
/// error -- with three views the residual estimate has 3 degrees of freedom, so it is mostly
/// its own sampling noise. Averaged per joint over the run, the geometric part shows up.
#[test]
fn covariance_tracks_the_residuals() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let mut by_joint_correlation = vec![];
    for pooled in [false, true] {
        let r = run(&cal, &rig, vec![ErrorModel::jitter(4.0); 3], 29, pooled);
        eprintln!(
            "{} sigma: n = {}, median |e|/sigma = {:.2}, within 1 sigma {:.2}, within 2 sigma \
             {:.2}, correlation per sample {:.3}, per joint {:.3}",
            if pooled { "pooled   " } else { "per-joint" },
            r.calibration.len(),
            r.calibration_ratio(),
            r.coverage_within(1.0),
            r.coverage_within(2.0),
            r.correlation(),
            r.correlation_by_joint(rig.len())
        );
        // The scale is right to within a quarter, both ways.
        assert!(
            (0.75..1.33).contains(&r.calibration_ratio()),
            "median |e|/sigma {}",
            r.calibration_ratio()
        );
        // Most joints fall inside two predicted standard deviations.
        assert!(
            r.coverage_within(2.0) > 0.8,
            "within 2 sigma {}",
            r.coverage_within(2.0)
        );
        by_joint_correlation.push(r.correlation_by_joint(rig.len()));
    }
    // The per-joint estimator predicts *which* joints come out worse; that is the claim that
    // makes a per-joint covariance worth carrying at all.
    assert!(
        by_joint_correlation[0] > 0.3,
        "per-joint correlation {}",
        by_joint_correlation[0]
    );
    // And the trade-off, measured rather than assumed: pooling the pixel-noise scale over the
    // subject's joints keeps the scale (the ratio above) but throws most of that signal away,
    // because what is left varies only with the geometry.
    assert!(
        by_joint_correlation[1] < by_joint_correlation[0],
        "pooling did not cost the per-joint signal: {by_joint_correlation:?}"
    );
}

/// A dropped camera degrades the output the way `mocap-core` says `sources` and `quality` mean:
/// `sources` lists only the cameras that contributed, and `quality` falls with the fraction of
/// the session's cameras that are still in.
#[test]
fn a_dropped_view_degrades_as_declared() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let models = vec![ErrorModel::jitter(3.0); 3];
    let mut r = Renderer::new(models, 31);
    let pose = synth::walk_pose(&rig, 9, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let truth = synth::truth(&rig, &pose);
    let views = r.frame(&cal, &rig, &[pose]);
    let opts = FusionOptions::default();

    let mut previous = 0.0f32;
    let mut previous_quality = f32::INFINITY;
    for keep in [3usize, 2, 1] {
        let kept = views[..keep].to_vec();
        let f = fuse_frame(&cal, "synthetic", 0, 0.0, &kept, &opts);
        let b = f.subjects[0].body.as_ref().unwrap();
        let err = {
            let e: Vec<f32> = b
                .joints
                .iter()
                .filter_map(|j| j.position.map(|p| distance(p, truth[j.joint_id as usize])))
                .collect();
            e.iter().sum::<f32>() / e.len().max(1) as f32
        };
        eprintln!(
            "{keep} of 3 cameras: quality {:.3}, sources {:?}, space {:?}, mean 3D error {}",
            f.quality,
            f.sources
                .iter()
                .map(|s| s.source_id.as_str())
                .collect::<Vec<_>>(),
            b.space,
            if keep > 1 {
                format!("{err:.4} m")
            } else {
                "n/a (2D)".into()
            }
        );
        assert_eq!(
            f.sources.len(),
            keep,
            "sources must name the cameras that contributed"
        );
        assert!(
            f.quality < previous_quality,
            "quality did not fall at {keep} cameras"
        );
        previous_quality = f.quality;
        // Declared: quality = coverage * used / max(cameras, 2). Three cameras are
        // calibrated here, so the denominator is 3 at every step, including the last.
        assert!(
            (f.quality - keep as f32 / 3.0).abs() < 0.02,
            "{} at {keep}",
            f.quality
        );
        if keep > 1 {
            assert_eq!(b.space, Space::World);
            assert!(
                err > previous,
                "error did not rise as views dropped: {err} vs {previous}"
            );
            previous = err;
        } else {
            // One view left: 2D with the low-confidence depth flag, no 3D claimed.
            assert!(matches!(
                b.space,
                Space::Image {
                    depth_hint: false,
                    ..
                }
            ));
            assert!(b.joints.iter().all(|j| j.covariance.is_none()));
        }
    }
}

/// Association against its failure case: two subjects that the geometry cannot keep apart.
///
/// Three tempters, reported with the separation at which each breaks:
/// 1. **Crossing walkers**, each on its own stride phase. Reported, not asserted to fail: the
///    differing limb configuration is itself a cue, and the geometric cost keeps them apart all
///    the way to a shared root position.
/// 2. **Identical poses, shrinking lateral gap.** With nothing but position to tell them apart,
///    the cross pairings get cheap and greedy merging starts swapping.
/// 3. **One behind the other.** Two subjects on one camera's viewing axis project almost on top
///    of each other in that camera, which is where epipolar matching is weakest.
#[test]
fn association_against_two_crossing_subjects() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let opts = AssociationOptions::default();

    // Correct: two groups, each holding the same detection index in every view that sees it.
    let correct = |groups: &[mocap_vision::fusion::SubjectGroup], views: usize| {
        groups.len() == 2
            && groups.iter().all(|g| {
                let first = g.members.iter().find_map(|m| *m);
                g.members.iter().all(|m| m.is_none() || *m == first) && g.views() == views
            })
    };

    let mut crossing_failure = None;
    for i in 0..41 {
        let t = (i as f32 - 20.0) / 20.0;
        let separation = (2.0 * t).abs();
        let a = synth::walk_pose(&rig, i, [-t, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, i + 15, [t, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = synth::clean_views(&cal, &rig, &[a, b]);
        if !correct(&associate(&cal, &views, &opts), 3)
            && crossing_failure.is_none_or(|s: f32| separation > s)
        {
            crossing_failure = Some(separation);
        }
    }
    eprintln!(
        "crossing walkers on different stride phases: first mis-association at {crossing_failure:?} \
         m of lateral separation (None = correct at every separation, down to a shared root)"
    );

    // How much keypoint noise it takes to break a *small* separation: the cost of a cross
    // pairing scales with the separation in pixels, so the method fails when the jitter is
    // comparable to it. "swapped" is a mis-association; "refused" is the gate rejecting the
    // pair instead, which leaves single-view groups rather than wrong 3D.
    let classify = |groups: &[mocap_vision::fusion::SubjectGroup], views: usize| -> &'static str {
        let swapped = groups.iter().any(|g| {
            let first = g.members.iter().find_map(|m| *m);
            g.members.iter().any(|m| m.is_some() && *m != first)
        });
        if swapped {
            "swapped"
        } else if correct(groups, views) {
            "ok"
        } else {
            "refused"
        }
    };
    for (gap, px) in [
        (0.1f32, 3.0f32),
        (0.1, 10.0),
        (0.1, 30.0),
        (0.1, 60.0),
        (0.3, 60.0),
    ] {
        let a = synth::walk_pose(&rig, 6, [-gap * 0.5, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 6, [gap * 0.5, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let mut r = Renderer::uniform(3, ErrorModel::jitter(px), 61);
        let views = r.frame(&cal, &rig, &[a, b]);
        eprintln!(
            "identical poses {gap} m apart at {px:>4} px jitter: {}",
            classify(&associate(&cal, &views, &opts), 3)
        );
    }

    // Identical poses: position is the only cue left.
    let mut same_pose_failure = None;
    for d in [1.0f32, 0.5, 0.25, 0.1, 0.05, 0.02, 0.0] {
        let a = synth::walk_pose(&rig, 6, [-d * 0.5, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 6, [d * 0.5, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let mut r = Renderer::uniform(3, ErrorModel::jitter(3.0), 53);
        let views = r.frame(&cal, &rig, &[a, b]);
        let ok = correct(&associate(&cal, &views, &opts), 3);
        eprintln!(
            "identical poses {d:>4} m apart, 3 px jitter: {}",
            if ok { "ok" } else { "MIS-ASSOCIATED" }
        );
        if !ok && same_pose_failure.is_none() {
            same_pose_failure = Some(d);
        }
    }

    // One behind the other on camera 0's axis, which is where epipolar matching is weakest:
    // in that view the two subjects are the same pixels.
    let pair = Calibration {
        cameras: vec![
            synth::camera("cam0", [0.0, 1.4, -3.5], [0.0, 1.1, 0.0]),
            synth::camera("cam1", [3.5, 1.4, 0.0], [0.0, 1.1, 0.0]),
        ],
    };
    let mut depth_failure = None;
    for d in [2.0f32, 1.0, 0.5, 0.25, 0.1, 0.0] {
        let a = synth::walk_pose(&rig, 6, [0.0, 0.0, -d * 0.5], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 6, [0.0, 0.0, d * 0.5], [0.0, 0.0, 0.0]);
        let mut r = Renderer::uniform(2, ErrorModel::jitter(3.0), 59);
        let views = r.frame(&pair, &rig, &[a, b]);
        let groups = associate(&pair, &views, &opts);
        let ok = correct(&groups, 2);
        eprintln!(
            "one behind the other, {d:>4} m apart along camera 0's axis: {} ({} group(s))",
            if ok { "ok" } else { "MIS-ASSOCIATED" },
            groups.len()
        );
        if !ok && depth_failure.is_none() {
            depth_failure = Some(d);
        }
    }
    eprintln!(
        "association fails below: {same_pose_failure:?} m (identical poses, side by side), \
         {depth_failure:?} m (one behind the other). Note which failure it is: a *swap* needs \
         two subjects at the same place, and once the jitter exceeds the gate the method \
         refuses the pair instead, which costs views rather than producing wrong 3D"
    );

    // What is asserted. Apart, it is right:
    let far = {
        let a = synth::walk_pose(&rig, 0, [-0.75, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 15, [0.75, 0.0, 0.0], [0.0, 0.0, 0.0]);
        associate(&cal, &synth::clean_views(&cal, &rig, &[a, b]), &opts)
    };
    assert!(
        correct(&far, 3),
        "1.5 m apart must not be confused: {far:?}"
    );
    // The failure case exists and is found, not left for someone else:
    assert!(
        same_pose_failure.is_some() || depth_failure.is_some(),
        "no arrangement of two subjects fooled the association; the tempters are too easy"
    );
    // And whatever it does, it never puts two detections from one view in one group, which is
    // the invariant the rest of the pipeline relies on.
    let coincident = {
        let a = synth::walk_pose(&rig, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let b = synth::walk_pose(&rig, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        associate(&cal, &synth::clean_views(&cal, &rig, &[a, b]), &opts)
    };
    for g in &coincident {
        assert_eq!(g.members.len(), 3);
        assert!(g.views() <= 3);
    }
    eprintln!(
        "two exactly coincident subjects: {} group(s) -- geometry cannot separate them at all, \
         which is what the appearance embedding would be for",
        coincident.len()
    );
}

/// Dropout and occlusion: joints nobody sees twice come back absent, never zero-filled, and the
/// frame's coverage and quality say so.
#[test]
fn dropout_and_occlusion_are_reported_as_absence() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let models = vec![
        ErrorModel {
            jitter_px: 3.0,
            dropout_prob: 0.15,
            occlusion_prob: 0.02,
            occlusion_mean_frames: 10.0,
            ..ErrorModel::clean()
        };
        3
    ];
    let r = run(&cal, &rig, models, 37, false);
    let absent: usize = r
        .frames
        .iter()
        .flat_map(|f| f.subjects.iter().filter_map(|s| s.body.as_ref()))
        .flat_map(|b| b.joints.iter())
        .filter(|j| j.position.is_none())
        .count();
    eprintln!(
        "15% dropout + occlusion runs: coverage {:.3}, mean quality {:.3}, {absent} absent \
         joint slots, fused error {:.4} m vs best single view plane {:.4} m, oracle {:.4} m",
        r.coverage,
        r.quality,
        r.fused_mean,
        r.best_plane_view(),
        r.best_oracle_view()
    );
    assert!(absent > 0, "the error model dropped nothing");
    assert!(
        r.coverage < 1.0 && r.coverage > 0.8,
        "coverage {}",
        r.coverage
    );
    // Absent means absent: no position, no covariance, zero confidence.
    for f in &r.frames {
        for b in f.subjects.iter().filter_map(|s| s.body.as_ref()) {
            for j in b.joints.iter().filter(|j| j.position.is_none()) {
                assert_eq!(j.confidence, 0.0);
                assert!(j.covariance.is_none());
            }
        }
    }
    assert!(
        r.fused_mean < r.best_plane_view(),
        "dropout must not cost fusion the win against a plausible single view"
    );
    // Found, not assumed: with 15 % of keypoints dropped, fusion no longer beats the
    // *oracle*-depth single view. The joints that lose a view lose the averaging that the
    // thin oracle margin depended on.
    assert!(
        r.fused_mean > r.best_oracle_view(),
        "fusion now beats the oracle baseline under dropout too; update the SPEC"
    );
}

/// Step 3 end to end on the noisy synthetic set: bone lengths from a calibration segment, then
/// `mocap-rig`'s canonical solve, and the result is closer to the truth than the fused points
/// it was fitted to -- the skeleton is a constraint, and it pays.
#[test]
fn the_skeleton_solve_improves_on_the_fused_points() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(3, 3.5, 1.4);
    let r = run(&cal, &rig, vec![ErrorModel::jitter(8.0); 3], 41, false);
    // The first half is the calibration segment the bone lengths come from; the solve runs on a
    // 12-frame clip of it with a short window, which is enough to measure and keeps the test to
    // a few seconds in a debug build.
    let subject_rig = mocap_vision::fusion::fit_subject_rig(&rig, &r.frames[..20], 0);
    let clip = &r.frames[..12];
    let opts = mocap_rig::canonical::CanonicalOptions {
        window: 6,
        overlap: 2,
        ..mocap_rig::canonical::CanonicalOptions::default()
    };
    let solved = mocap_vision::fusion::skeleton_solve(&subject_rig, &opts, clip, 0);
    assert_eq!(solved.len(), clip.len());
    let mut err = (0.0f64, 0usize);
    let mut fused_on_clip = (0.0f64, 0usize);
    for (i, s) in solved.iter().enumerate() {
        let pose = synth::walk_pose(&rig, i, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let truth = synth::truth(&rig, &pose);
        for j in &s.body.joints {
            if let Some(p) = j.position {
                err.0 += distance(p, truth[j.joint_id as usize]) as f64;
                err.1 += 1;
            }
        }
        // The fused points on the same window, so the comparison is like for like.
        for j in clip[i].subjects[0].body.as_ref().unwrap().joints.iter() {
            if let Some(p) = j.position {
                fused_on_clip.0 += distance(p, truth[j.joint_id as usize]) as f64;
                fused_on_clip.1 += 1;
            }
        }
    }
    let solved_mean = (err.0 / err.1 as f64) as f32;
    let fused_mean = (fused_on_clip.0 / fused_on_clip.1 as f64) as f32;
    eprintln!(
        "8 px jitter: fused points {:.4} m, after the canonical solve {:.4} m, best single view \
         plane {:.4} m, oracle {:.4} m",
        fused_mean,
        solved_mean,
        r.best_plane_view(),
        r.best_oracle_view()
    );
    assert!(
        solved
            .iter()
            .all(|s| s.body.joints.iter().all(|j| j.rotation.is_some()))
    );
    assert!(
        solved_mean < fused_mean,
        "the skeleton solve made it worse: {solved_mean} vs {fused_mean}"
    );
}

/// `VIS-4`: the monocular-lift contract, against a synthetic single-view stream.
///
/// Two assertions in one, and the second is the point. What single-camera mode emits today is
/// **not** a lift and the contract refuses it as one, naming which part is missing. And an
/// observation that *does* satisfy the contract is one this test has to build by hand, out of
/// the harness's pixels and a depth the test supplies as a constant — because nothing in this
/// repository can produce a depth from one view. That is `BURN-5`, and `mocap-vision`
/// implements no model by mandate. The constant below is a placeholder, not an estimate: it is
/// not the subject's depth, it is not measured, and no claim about accuracy is made or could be.
#[test]
fn a_single_view_stream_is_not_a_lift_and_the_contract_says_which_part_is_missing() {
    let rig = Rig::canonical();
    let cal = synth::ring_cameras(1, 3.5, 1.4);
    let pose = synth::walk_pose(&rig, 7, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let views = synth::clean_views(&cal, &rig, &[pose]);
    let frame = fuse_frame(&cal, "s", 0, 0.0, &views, &FusionOptions::default());
    let body = frame.subjects[0].body.as_ref().unwrap();

    let lift = MonocularLift::new(OutputSet::BodyCanonical).expect("canonical55 is keypoints");
    assert_eq!(lift.topology_id(), body.skeleton_id, "the same topology");

    // What the stream carries: 2D, no depth at all, and the contract says exactly that.
    assert_eq!(DepthSource::of(&body.space), DepthSource::None);
    assert_eq!(
        lift.check_body(body),
        Err(LiftError::WrongSpace {
            found: DepthSource::None
        }),
        "single-camera mode must not be mistaken for a lift"
    );
    assert!(body.joints.iter().all(|j| j.covariance.is_none()));

    // What a lift would have to emit, from the same pixels. Every number that is not a pixel
    // is supplied here, by a test, with no model behind it.
    const PLACEHOLDER_DEPTH_M: f32 = 3.0;
    const PLACEHOLDER_DEPTH_SIGMA_M: f32 = 1.0; // a third of the depth
    const PLACEHOLDER_PIXEL_SIGMA_PX: f32 = 2.0;
    let joints: Vec<_> = body
        .joints
        .iter()
        .map(|j| match j.position {
            Some(p) => lift
                .measure(&LiftedJoint {
                    joint_id: j.joint_id,
                    pixel: [p[0], p[1]],
                    pixel_confidence: j.confidence,
                    pixel_sigma: PLACEHOLDER_PIXEL_SIGMA_PX,
                    depth: PLACEHOLDER_DEPTH_M,
                    depth_confidence: lift.max_depth_confidence,
                    depth_sigma: PLACEHOLDER_DEPTH_SIGMA_M,
                })
                .expect("the placeholders satisfy the contract"),
            None => MonocularLift::unobserved(j.joint_id),
        })
        .collect();
    let lifted = BodyObservation {
        skeleton_id: body.skeleton_id.clone(),
        space: lift.space(frame.camera_ids().first().expect("one camera").clone()),
        joints,
    };
    assert_eq!(lift.check_body(&lifted), Ok(()));
    assert_eq!(DepthSource::of(&lifted.space), DepthSource::Lifted);
    assert_ne!(
        DepthSource::of(&lifted.space),
        DepthSource::of(&body.space),
        "a lift and a 2D emission must not be indistinguishable to a consumer"
    );
    // Every observed joint says the depth is the uncertain component, and none of them claims
    // the 2D head's confidence for it.
    for (a, b) in lifted.joints.iter().zip(&body.joints) {
        if b.position.is_none() {
            continue;
        }
        let cov = a.covariance.as_ref().expect("a lifted position has one");
        // The depth is declared uncertain in scale, which is what one view cannot pin down.
        assert!(
            cov[8].sqrt() >= lift.min_depth_sigma_fraction * PLACEHOLDER_DEPTH_M,
            "{cov:?}"
        );
        assert!(a.confidence <= lift.max_depth_confidence);
        assert!(
            a.confidence <= b.confidence,
            "a lift cannot gain confidence"
        );
    }
}
