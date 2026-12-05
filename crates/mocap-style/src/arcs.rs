//! Arcs and smoothing: pull the motion onto smooth arcs and take out jitter the physics would
//! not have produced (SPEC.md, "Arcs and smoothing").
//!
//! The smoothing runs on the *local rotations* and the root path, not on world effector
//! positions: a smoothed world path would have to be solved back onto the skeleton and would
//! stretch the bones doing it, whereas smoothing the rotations cannot change a bone length at
//! all. Each series is the solution of
//!
//! ```text
//! minimise  sum_i w_i (x_i - y_i)^2  +  lambda sum_i (x_{i-1} - 2 x_i + x_{i+1})^2
//! ```
//!
//! which is a symmetric positive definite band system with half-bandwidth 2, solved with
//! [`Banded`] from the rig's own linear algebra. The first and last frames carry a large data
//! weight, so the window's ends stay where the rest of the pipeline put them.
//!
//! What goes back into the pose is `(x - y) * s`, an offset, which is bitwise zero at `s = 0`.

use mocap_core::math::{Vec3, add, scale, sub};
use mocap_rig::Rig;
use mocap_rig::linalg::Banded;

use crate::params::{Operator, OperatorContext, Window, offset_rotation};

/// Bending stiffness at full strength. The blend to `s` is done on the result, so this is the
/// shape of the smoothing rather than its amount.
pub const DEFAULT_SMOOTHING: f32 = 8.0;

/// Data weight on the first and last frame, which pins them: the residual at an end is the
/// bending force divided by this, so about 1e-6 of the signal.
const PIN: f64 = 1.0e6;

/// Build and factor the smoothing system for `n` frames. `None` if it is not solvable, which
/// cannot happen for a positive `lambda` but is not worth asserting on the hot path.
fn factored_system(n: usize, lambda: f64) -> Option<Banded> {
    let mut m = Banded::new(n, 2);
    for i in 0..n {
        let w = if i == 0 || i == n - 1 { PIN } else { 1.0 };
        m.add(i, i, w);
    }
    // lambda * D^T D for the second-difference rows, lower triangle only.
    for k in 1..n - 1 {
        let idx = [k - 1, k, k + 1];
        let d = [1.0, -2.0, 1.0];
        for a in 0..3 {
            for b in 0..3 {
                if idx[a] >= idx[b] {
                    m.add(idx[a], idx[b], lambda * d[a] * d[b]);
                }
            }
        }
    }
    m.factor().then_some(m)
}

/// The right-hand side `w_i y_i` for one series.
fn rhs(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    y.iter()
        .enumerate()
        .map(|(i, v)| if i == 0 || i == n - 1 { PIN * v } else { *v })
        .collect()
}

/// Smooth `y` with the factored system; returns the solution in place.
fn smooth_series(system: &Banded, y: &[f64]) -> Vec<f64> {
    let mut b = rhs(y);
    system.solve(&mut b);
    b
}

/// Smooth the window's arcs at strength `s`, with `lambda` as the bending stiffness.
///
/// Rotations are smoothed as axis-angle vectors relative to the window's first frame, which
/// assumes no joint turns more than half a turn across the window — true of any window short
/// enough for the style layer to hold.
pub fn smooth_arcs(rig: &Rig, w: &mut Window, lambda: f32, s: f32) {
    let n = w.len();
    // Fewer than three frames has no interior frame to bend, so there is nothing to smooth.
    if n < 3 {
        return;
    }
    let Some(system) = factored_system(n, lambda.max(0.0) as f64) else {
        return;
    };
    let joints = w
        .frames
        .iter()
        .map(|f| f.pose.rotations.len())
        .min()
        .unwrap_or(0)
        .min(rig.len());

    // The root path.
    for c in 0..3 {
        let y: Vec<f64> = w
            .frames
            .iter()
            .map(|f| f.pose.root_position[c] as f64)
            .collect();
        let x = smooth_series(&system, &y);
        for (f, (xi, yi)) in w.frames.iter_mut().zip(x.iter().zip(&y)) {
            f.pose.root_position[c] += ((xi - yi) as f32) * s;
        }
    }

    // One rotation series per joint, measured against the window's first frame.
    let mut y = vec![[0.0f64; 3]; n];
    for j in 0..joints {
        let reference = w.frames[0].pose.rotations[j].inverse();
        for (slot, f) in y.iter_mut().zip(&w.frames) {
            let v = (f.pose.rotations[j] * reference)
                .canonical()
                .to_rotation_vector();
            *slot = [v[0] as f64, v[1] as f64, v[2] as f64];
        }
        let mut offsets = vec![[0.0f32; 3]; n];
        for c in 0..3 {
            let series: Vec<f64> = y.iter().map(|v| v[c]).collect();
            let x = smooth_series(&system, &series);
            for (o, (xi, yi)) in offsets.iter_mut().zip(x.iter().zip(&series)) {
                o[c] = ((xi - yi) as f32) * s;
            }
        }
        for (f, o) in w.frames.iter_mut().zip(&offsets) {
            // Nothing to write means nothing to clamp either: re-clamping a pose this operator
            // did not touch would quietly move someone else's rotation.
            if *o == [0.0; 3] {
                continue;
            }
            let q = offset_rotation(f.pose.rotations[j], *o);
            f.pose.rotations[j] = rig.joints[j].hard.clamp(q);
        }
    }
}

/// Arc smoothing as a stack operator.
#[derive(Clone, Copy, Debug)]
pub struct Arcs {
    pub smoothing: f32,
}

impl Default for Arcs {
    fn default() -> Self {
        Arcs {
            smoothing: DEFAULT_SMOOTHING,
        }
    }
}

impl Operator for Arcs {
    fn name(&self) -> &str {
        "arcs"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        smooth_arcs(ctx.rig, w, self.smoothing, s);
    }
}

/// Mean discrete curvature of a path: the average second difference, which for an evenly sampled
/// path is proportional to the curvature times the speed squared.
pub fn mean_curvature(path: &[Vec3]) -> f32 {
    if path.len() < 3 {
        return 0.0;
    }
    let total: f32 = path
        .windows(3)
        .map(|p| mocap_core::math::length(add(sub(p[0], scale(p[1], 2.0)), p[2])))
        .sum();
    total / (path.len() - 2) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testwin::random_window;
    use mocap_core::math::{distance, length};
    use mocap_core::pose::PoseFrame;
    use mocap_rig::kinematics::{fk, rest_pose};
    use mocap_rig::linalg::{cholesky, cholesky_solve};
    use mocap_rig::testutil::Lcg;

    /// A straight-line body path with jitter on the root and on every joint rotation.
    fn jittery_line(rig: &Rig, n: usize, rng: &mut Lcg, jitter: f32) -> Window {
        let base = rest_pose(rig);
        let frames = (0..n)
            .map(|i| {
                let mut pose = base.clone();
                pose.root_position = [
                    i as f32 * 0.05 + rng.range(-jitter, jitter),
                    1.0 + rng.range(-jitter, jitter),
                    rng.range(-jitter, jitter),
                ];
                for q in pose.rotations.iter_mut() {
                    let o = [
                        rng.range(-jitter, jitter),
                        rng.range(-jitter, jitter),
                        rng.range(-jitter, jitter),
                    ];
                    *q = offset_rotation(*q, o);
                }
                PoseFrame {
                    track_id: 1,
                    frame_index: i as u64,
                    timestamp: i as f64 / 60.0,
                    skeleton_id: rig.name.clone(),
                    face_set: None,
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        Window::new(frames)
    }

    fn effector_path(rig: &Rig, w: &Window, joint: usize) -> Vec<Vec3> {
        w.frames
            .iter()
            .map(|f| fk(rig, &f.pose).heads[joint])
            .collect()
    }

    #[test]
    fn arc_smoothing_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..20u64 {
            for len in [2usize, 3, 9, 15] {
                let input = random_window(&rig, &mut Lcg(seed * 19 + 5), len);
                let mut w = input.clone();
                Arcs::default().apply(&ctx, &mut w, 0.0);
                assert_eq!(w, input, "seed {seed}, {len} frames");
                // And on a jittery window, where there is plenty to smooth.
                let noisy = jittery_line(&rig, len, &mut Lcg(seed + 7), 0.02);
                let mut w = noisy.clone();
                smooth_arcs(&rig, &mut w, DEFAULT_SMOOTHING, 0.0);
                assert_eq!(w, noisy, "jittery seed {seed}, {len} frames");
            }
        }
    }

    #[test]
    fn smoothing_halves_the_curvature_of_a_jittery_path_without_moving_its_ends() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let hand = rig.idx("hand_l");
        for seed in 0..5u64 {
            let input = jittery_line(&rig, 15, &mut Lcg(seed * 101 + 3), 0.02);
            let before = effector_path(&rig, &input, hand);
            let mut w = input.clone();
            Arcs::default().apply(&ctx, &mut w, 1.0);
            let after = effector_path(&rig, &w, hand);
            let (c0, c1) = (mean_curvature(&before), mean_curvature(&after));
            assert!(c1 <= c0 * 0.5, "curvature {c0} -> {c1} (seed {seed})");
            let last = before.len() - 1;
            assert!(
                distance(before[0], after[0]) <= 1e-3,
                "first frame moved {} m",
                distance(before[0], after[0])
            );
            assert!(
                distance(before[last], after[last]) <= 1e-3,
                "last frame moved {} m",
                distance(before[last], after[last])
            );
        }
    }

    #[test]
    fn smoothing_preserves_every_bone_length() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..5u64 {
            let mut w = jittery_line(&rig, 15, &mut Lcg(seed + 61), 0.03);
            Arcs::default().apply(&ctx, &mut w, 1.0);
            for f in &w.frames {
                let world = fk(&rig, &f.pose);
                for (i, j) in rig.joints.iter().enumerate() {
                    let Some(parent) = j.parent else { continue };
                    let d = distance(world.heads[i], world.heads[parent]);
                    assert!(
                        (d - length(j.rest_offset)).abs() < 1e-5,
                        "{}: {d} vs {}",
                        j.name,
                        length(j.rest_offset)
                    );
                }
            }
        }
    }

    /// The banded assembly is the thing most likely to be wrong, so it is cross-checked against
    /// the dense solver on the same system.
    #[test]
    fn the_banded_system_agrees_with_the_dense_solver() {
        let n = 9;
        let lambda = DEFAULT_SMOOTHING as f64;
        let band = factored_system(n, lambda).expect("positive definite");
        let unfactored = {
            let mut m = Banded::new(n, 2);
            for i in 0..n {
                m.add(i, i, if i == 0 || i == n - 1 { PIN } else { 1.0 });
            }
            for k in 1..n - 1 {
                let idx = [k - 1, k, k + 1];
                let d = [1.0, -2.0, 1.0];
                for a in 0..3 {
                    for b in 0..3 {
                        if idx[a] >= idx[b] {
                            m.add(idx[a], idx[b], lambda * d[a] * d[b]);
                        }
                    }
                }
            }
            m
        };
        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                dense[i * n + j] = unfactored.get(i, j);
            }
        }
        assert!(cholesky(&mut dense, n), "the dense system must be SPD too");
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let banded = smooth_series(&band, &y);
        let mut expected = rhs(&y);
        cholesky_solve(&dense, n, &mut expected);
        for i in 0..n {
            assert!(
                (banded[i] - expected[i]).abs() < 1e-9,
                "row {i}: {} vs {}",
                banded[i],
                expected[i]
            );
        }
    }

    #[test]
    fn smoothing_a_straight_series_leaves_it_straight() {
        let n = 11;
        let system = factored_system(n, DEFAULT_SMOOTHING as f64).expect("SPD");
        let y: Vec<f64> = (0..n).map(|i| i as f64 * 2.0 - 3.0).collect();
        for (got, want) in smooth_series(&system, &y).iter().zip(&y) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn smoothed_rotations_stay_inside_the_hard_limits() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let mut w = jittery_line(&rig, 15, &mut Lcg(99), 0.05);
        Arcs::default().apply(&ctx, &mut w, 1.0);
        for f in &w.frames {
            for (i, j) in rig.joints.iter().enumerate() {
                assert!(j.hard.contains(f.pose.rotations[i]), "{}", j.name);
            }
        }
    }

    #[test]
    fn a_window_with_no_interior_frame_is_left_alone() {
        let rig = Rig::canonical();
        for len in [0usize, 1, 2] {
            let input = random_window(&rig, &mut Lcg(3), len);
            let mut w = input.clone();
            smooth_arcs(&rig, &mut w, DEFAULT_SMOOTHING, 1.0);
            assert_eq!(w, input, "{len} frames");
        }
    }

    #[test]
    fn mean_curvature_is_zero_on_a_straight_path() {
        let path: Vec<Vec3> = (0..6).map(|i| [i as f32, 2.0 * i as f32, 0.0]).collect();
        assert!(mean_curvature(&path) < 1e-6);
        assert_eq!(mean_curvature(&path[..2]), 0.0);
        assert!(mean_curvature(&[[0.0; 3], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]]) > 0.5);
    }
}
