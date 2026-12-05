//! Per-chain IK solvers (SPEC.md, "Chains and solvers"): analytic two-bone limbs with a pole,
//! foot locking and roll, the spine/neck chain, coupled finger curl and eye aim.
//!
//! All solvers edit a [`Pose`] (local rotations) and keep the matching [`WorldPose`] current.
//! Bone lengths never change and results are clamped to the hard joint limits. `weight` in
//! `[0, 1]` (normally the effector confidence) blends from the input rotation to the solution,
//! so low-confidence effectors are followed loosely.

use crate::kinematics::{WorldPose, fk_into, local_rotation};
use crate::rig::Rig;
use mocap_core::math::{Quat, Vec3, add, cross, distance, dot, length, normalize, scale, sub};
use mocap_core::pose::Pose;

const Y: Vec3 = [0.0, 1.0, 0.0];
const X: Vec3 = [1.0, 0.0, 0.0];

/// Set joint `i` to world rotation `world` (blended by `weight`, limited) and refresh FK.
pub fn set_world_rotation(
    rig: &Rig,
    pose: &mut Pose,
    w: &mut WorldPose,
    i: usize,
    world: Quat,
    weight: f32,
) {
    let parent_world = rig.joints[i]
        .parent
        .map_or(Quat::IDENTITY, |p| w.rotations[p]);
    let target = local_rotation(rig, i, parent_world, world);
    let q = pose.rotations[i].slerp(target, weight.clamp(0.0, 1.0));
    pose.rotations[i] = rig.joints[i].hard.clamp(q);
    fk_into(rig, pose, w);
}

/// Rotation taking the orthonormal frame `(u, n)` onto `(u2, n2)`.
pub fn frame_rotation(u: Vec3, n: Vec3, u2: Vec3, n2: Vec3) -> Quat {
    let b = [u, n, cross(u, n)];
    let b2 = [u2, n2, cross(u2, n2)];
    // M = B2 * B^T, with the basis vectors as columns.
    let m: [[f32; 3]; 3] =
        std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| b2[k][r] * b[k][c]).sum()));
    Quat::from_matrix(m)
}

/// Analytic two-bone IK: `upper` (e.g. upper arm) and its child `lower` (forearm) so that the
/// end of `lower` reaches `target`, with the middle joint bending towards `pole` (or keeping its
/// current side). The lower joint only rotates about its hinge (local X, the flexion axis), so
/// its swing and twist from the input are kept; reach is clamped to what the hinge allows.
#[allow(clippy::too_many_arguments)]
pub fn two_bone(
    rig: &Rig,
    pose: &mut Pose,
    w: &mut WorldPose,
    upper: usize,
    lower: usize,
    target: Vec3,
    pole: Option<Vec3>,
    weight: f32,
) {
    let a = w.heads[upper];
    let b = w.heads[lower];
    let l2 = rig.joints[lower].length;
    let to_t = sub(target, a);
    let reach = length(to_t);
    if reach < 1e-6 || l2 < 1e-6 {
        return;
    }
    let dir = scale(to_t, 1.0 / reach);

    // 1. Hinge angle: |c(phi) - a| = d with c(phi) = b + Wb Rx(phi) (0, l2, 0). In the lower
    //    bone's frame, with v = Wb^-1 (b - a): v_y cos(phi) + v_z sin(phi) = k.
    let wb = w.rotations[lower];
    let v = wb.inverse().rotate(sub(b, a));
    let r = (v[1] * v[1] + v[2] * v[2]).sqrt();
    let base = dot(v, v) + l2 * l2;
    let (d_min, d_max) = (
        (base - 2.0 * l2 * r).max(0.0).sqrt(),
        (base + 2.0 * l2 * r).sqrt(),
    );
    let d = reach.clamp(d_min + 1e-5, d_max - 1e-5);
    let k = ((d * d - base) / (2.0 * l2 * r.max(1e-9))).clamp(-1.0, 1.0);
    let psi = v[2].atan2(v[1]);
    let limits = rig.joints[lower].hard;
    let x_now = crate::limits::decompose(pose.rotations[lower])[0];
    let pick = |phi: f32| {
        let x = x_now + phi;
        let outside = (limits.x[0] - x).max(x - limits.x[1]).max(0.0);
        (outside, phi.abs())
    };
    let c1 = wrap(psi + k.acos());
    let c2 = wrap(psi - k.acos());
    let phi = if pick(c1) <= pick(c2) { c1 } else { c2 };
    let wb2 = wb * Quat::from_axis_angle(X, phi);
    let c = add(b, wb2.rotate([0.0, l2, 0.0]));

    // 2. Swing the whole chain about `a` so the end points at the target, with the middle
    //    joint on the pole side of the a-target line.
    let u = normalize(sub(c, a));
    let mid = sub(b, a);
    let n = sub(mid, scale(u, dot(mid, u)));
    let bend = match pole {
        Some(p) => {
            let q = sub(p, a);
            sub(q, scale(dir, dot(q, dir)))
        }
        None => {
            let cur = crate::kinematics::bend_direction(rig, w, lower);
            sub(cur, scale(dir, dot(cur, dir)))
        }
    };
    let swing = if length(n) < 1e-6 || length(bend) < 1e-6 {
        Quat::between(u, dir)
    } else {
        frame_rotation(u, normalize(n), dir, normalize(bend))
    };
    let wa = swing * w.rotations[upper];
    let wb = swing * wb2;
    set_world_rotation(rig, pose, w, upper, wa, weight);
    set_world_rotation(rig, pose, w, lower, wb, weight);
}

fn wrap(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let a = a.rem_euclid(tau);
    if a > std::f32::consts::PI { a - tau } else { a }
}

/// Ankle position that keeps the foot's locked contact pivots where they are locked.
///
/// `pivots` are `(point in the foot bone frame relative to its head, locked world position)`;
/// with several, the translation is averaged. The foot rotation is kept, so the foot rolls
/// about its contact instead of sliding.
pub fn locked_ankle(foot_rotation: Quat, pivots: &[(Vec3, Vec3)]) -> Option<Vec3> {
    if pivots.is_empty() {
        return None;
    }
    let mut sum = [0.0; 3];
    for (local, locked) in pivots {
        sum = add(sum, sub(*locked, foot_rotation.rotate(*local)));
    }
    Some(scale(sum, 1.0 / pivots.len() as f32))
}

/// Lift an ankle so no foot pivot (heel, ball, toe) is below `ground_y`.
pub fn ground_clamp(ankle: Vec3, foot_rotation: Quat, pivots: &[Vec3], ground_y: f32) -> Vec3 {
    let lowest = pivots
        .iter()
        .map(|p| ankle[1] + foot_rotation.rotate(*p)[1])
        .fold(f32::INFINITY, f32::min);
    if lowest < ground_y {
        [ankle[0], ankle[1] + ground_y - lowest, ankle[2]]
    } else {
        ankle
    }
}

/// Spine/neck chain solve: damped least squares on the chain's joint rotations with a
/// per-joint stiffness distribution.
///
/// `chain` lists bones from the base to the last segment; the end effector is the last
/// segment's tail (e.g. the head joint). Joint `k` moves in proportion to `1 - stiffness[k]`,
/// which spreads the bend over the flexible segments and keeps the curvature plausible.
pub fn spine_chain(
    rig: &Rig,
    pose: &mut Pose,
    w: &mut WorldPose,
    chain: &[usize],
    stiffness: &[f32],
    target: Vec3,
    weight: f32,
) {
    const LAMBDA: f32 = 1e-3;
    let Some(&last) = chain.last() else {
        return;
    };
    let goal = mocap_core::math::lerp(w.tail(rig, last), target, weight.clamp(0.0, 1.0));
    for _ in 0..20 {
        let end = w.tail(rig, last);
        let e = sub(goal, end);
        if length(e) < 1e-5 {
            break;
        }
        // A = J M J^T + lambda I with M = diag(1 - stiffness); 3x3.
        let mut m = [[0.0f32; 3]; 3];
        for (k, &j) in chain.iter().enumerate() {
            let wk = 1.0 - stiffness.get(k).copied().unwrap_or(0.0).clamp(0.0, 0.99);
            let arm = sub(end, w.heads[j]);
            for ax in 0..3 {
                let mut unit = [0.0; 3];
                unit[ax] = 1.0;
                let col = cross(w.rotations[j].rotate(unit), arm);
                for r in 0..3 {
                    for c in 0..3 {
                        m[r][c] += wk * col[r] * col[c];
                    }
                }
            }
        }
        for (i, row) in m.iter_mut().enumerate() {
            row[i] += LAMBDA;
        }
        let Some(y) = solve3(m, e) else {
            break;
        };
        for (k, &j) in chain.iter().enumerate() {
            let wk = 1.0 - stiffness.get(k).copied().unwrap_or(0.0).clamp(0.0, 0.99);
            let arm = sub(end, w.heads[j]);
            let mut delta = [0.0; 3];
            for (ax, d) in delta.iter_mut().enumerate() {
                let mut unit = [0.0; 3];
                unit[ax] = 1.0;
                *d = wk * dot(cross(w.rotations[j].rotate(unit), arm), y);
            }
            let q = pose.rotations[j] * Quat::from_rotation_vector(delta);
            pose.rotations[j] = rig.joints[j].hard.clamp(q.normalized());
        }
        fk_into(rig, pose, w);
    }
}

/// Solve a 3x3 system (Cramer's rule); `None` if singular.
fn solve3(m: [[f32; 3]; 3], b: Vec3) -> Option<Vec3> {
    let det = |m: &[[f32; 3]; 3]| dot(m[0], cross(m[1], m[2]));
    let d = det(&m);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut out = [0.0; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let mut mc = m;
        for r in 0..3 {
            mc[r][c] = b[r];
        }
        *o = det(&mc) / d;
    }
    Some(out)
}

/// Curl coupling of the three phalanges (MCP, PIP, DIP) per unit curl.
const FINGER_COUPLING: [f32; 3] = [0.7, 1.0, 0.67];
const THUMB_COUPLING: [f32; 3] = [0.5, 1.0, 0.8];
const MAX_CURL: f32 = 1.6;

fn digit_tip_from_base(rig: &Rig, digit: [usize; 3], coupling: [f32; 3], curl: f32) -> Vec3 {
    // Positions relative to the first phalanx, in its frame; its own rotation does not change
    // the base-to-tip distance.
    let j2 = &rig.joints[digit[1]];
    let j3 = &rig.joints[digit[2]];
    let r2 = j2.rest_local * Quat::from_axis_angle(X, coupling[1] * curl);
    let r3 = j3.rest_local * Quat::from_axis_angle(X, coupling[2] * curl);
    let head3 = add(j2.rest_offset, r2.rotate(j3.rest_offset));
    add(head3, (r2 * r3).rotate([0.0, j3.length, 0.0]))
}

/// Finger IK: one curl parameter drives all three phalanges (coupled), then the first phalanx
/// aims the curled finger at `target` (its tip). `digit` lists the phalanges base to tip.
pub fn finger(
    rig: &Rig,
    pose: &mut Pose,
    w: &mut WorldPose,
    digit: [usize; 3],
    thumb: bool,
    target: Vec3,
    weight: f32,
) {
    let coupling = if thumb {
        THUMB_COUPLING
    } else {
        FINGER_COUPLING
    };
    let base = w.heads[digit[0]];
    let want = distance(base, target);
    // Base-to-tip distance shrinks monotonically with curl on [0, MAX_CURL]: bisect.
    let dist = |c: f32| length(digit_tip_from_base(rig, digit, coupling, c));
    let (mut lo, mut hi) = (-0.1f32, MAX_CURL);
    let curl = if want >= dist(lo) {
        lo
    } else if want <= dist(hi) {
        hi
    } else {
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if dist(mid) > want { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    };
    let saved = pose.rotations[digit[0]];
    for (k, &j) in digit.iter().enumerate() {
        let q = Quat::from_axis_angle(X, coupling[k] * curl);
        pose.rotations[j] = rig.joints[j].hard.clamp(pose.rotations[j].slerp(q, weight));
    }
    // Aim: rotate the first phalanx so the curled tip points at the target.
    fk_into(rig, pose, w);
    let tip = w.tail(rig, digit[2]);
    let aim = Quat::between(sub(tip, base), sub(target, base));
    let world = aim * w.rotations[digit[0]];
    pose.rotations[digit[0]] = saved;
    fk_into(rig, pose, w);
    set_world_rotation(rig, pose, w, digit[0], world, weight);
}

/// Aim a bone's axis (local +Y, e.g. an eye) at a world point.
pub fn look_at(
    rig: &Rig,
    pose: &mut Pose,
    w: &mut WorldPose,
    bone: usize,
    target: Vec3,
    weight: f32,
) {
    let dir = sub(target, w.heads[bone]);
    if length(dir) < 1e-6 {
        return;
    }
    let world = Quat::between(w.rotations[bone].rotate(Y), dir) * w.rotations[bone];
    set_world_rotation(rig, pose, w, bone, world, weight);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::{fk, rest_pose};
    use crate::testutil::{Lcg, random_pose};

    #[test]
    fn two_bone_reaches_reachable_targets_and_keeps_lengths() {
        let rig = Rig::canonical();
        let (ua, fa) = (rig.idx("upper_arm_l"), rig.idx("forearm_l"));
        let mut rng = Lcg(5);
        for _ in 0..20 {
            // Targets produced by a random arm pose are reachable and within limits.
            let src = random_pose(&rig, &mut rng, 0.7);
            let ws = fk(&rig, &src);
            let target = ws.tail(&rig, fa);
            let pole = add(
                ws.heads[fa],
                scale(crate::kinematics::bend_direction(&rig, &ws, fa), 0.5),
            );
            let mut pose = src.clone();
            pose.rotations[ua] = Quat::IDENTITY;
            pose.rotations[fa] = Quat::IDENTITY;
            let mut w = fk(&rig, &pose);
            two_bone(&rig, &mut pose, &mut w, ua, fa, target, Some(pole), 1.0);
            assert!(
                distance(w.tail(&rig, fa), target) < 5e-3,
                "missed by {}",
                distance(w.tail(&rig, fa), target)
            );
            assert!((distance(w.heads[ua], w.heads[fa]) - rig.joints[ua].length).abs() < 1e-3);
        }
    }

    #[test]
    fn two_bone_out_of_reach_points_straight_at_target() {
        let rig = Rig::canonical();
        let (th, sh) = (rig.idx("thigh_l"), rig.idx("shin_l"));
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        let hip = w.heads[th];
        let target = add(hip, [0.0, -5.0, 0.3]);
        two_bone(&rig, &mut pose, &mut w, th, sh, target, None, 1.0);
        let reach = rig.joints[th].length + rig.joints[sh].length;
        let end = w.tail(&rig, sh);
        assert!(distance(end, hip) > reach - 0.02);
        assert!(dot(normalize(sub(end, hip)), normalize(sub(target, hip))) > 0.999);
    }

    #[test]
    fn zero_weight_changes_nothing() {
        let rig = Rig::canonical();
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        let before = pose.clone();
        let (ua, fa) = (rig.idx("upper_arm_r"), rig.idx("forearm_r"));
        two_bone(&rig, &mut pose, &mut w, ua, fa, [0.0, 1.0, 0.5], None, 0.0);
        assert_eq!(pose, before);
    }

    #[test]
    fn foot_lock_keeps_pivot_and_ground_clamp_lifts() {
        let q = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.3);
        let pivot = [0.0, 0.1, 0.05];
        let locked = [0.2, 0.0, 0.4];
        let ankle = locked_ankle(q, &[(pivot, locked)]).unwrap();
        assert!(distance(add(ankle, q.rotate(pivot)), locked) < 1e-6);
        let a = ground_clamp([0.0, 0.05, 0.0], Quat::IDENTITY, &[[0.0, -0.08, 0.0]], 0.0);
        assert!((a[1] - 0.08).abs() < 1e-6);
        assert_eq!(
            ground_clamp([0.0, 0.5, 0.0], Quat::IDENTITY, &[[0.0, -0.08, 0.0]], 0.0)[1],
            0.5
        );
    }

    #[test]
    fn spine_chain_moves_head_towards_target() {
        let rig = Rig::canonical();
        let chain: Vec<usize> = ["spine", "chest", "upper_chest", "neck"]
            .iter()
            .map(|n| rig.idx(n))
            .collect();
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        let head = rig.idx("head");
        let start = w.heads[head];
        let target = add(start, [0.0, -0.05, 0.15]);
        spine_chain(
            &rig,
            &mut pose,
            &mut w,
            &chain,
            &[0.3, 0.4, 0.5, 0.2],
            target,
            1.0,
        );
        assert!(
            distance(w.heads[head], target) < 0.03,
            "{}",
            distance(w.heads[head], target)
        );
        // Spread over the chain: no single joint takes all the bend.
        for &j in &chain {
            assert!(pose.rotations[j].angle_to(Quat::IDENTITY) < 0.4);
        }
    }

    #[test]
    fn finger_reaches_curled_tip() {
        let rig = Rig::canonical();
        let digit = [
            rig.idx("index_1_l"),
            rig.idx("index_2_l"),
            rig.idx("index_3_l"),
        ];
        let mut src = rest_pose(&rig);
        for (k, &j) in digit.iter().enumerate() {
            src.rotations[j] = Quat::from_axis_angle(X, FINGER_COUPLING[k] * 0.9);
        }
        src.rotations[digit[0]] =
            Quat::from_axis_angle([0.0, 0.0, 1.0], 0.15) * src.rotations[digit[0]];
        let target = fk(&rig, &src).tail(&rig, digit[2]);
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        finger(&rig, &mut pose, &mut w, digit, false, target, 1.0);
        assert!(distance(w.tail(&rig, digit[2]), target) < 2e-3);
    }

    #[test]
    fn eye_looks_at_target() {
        let rig = Rig::canonical();
        let eye = rig.idx("eye_l");
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        let target = add(w.heads[eye], [0.3, 0.1, 1.0]);
        look_at(&rig, &mut pose, &mut w, eye, target, 1.0);
        let axis = w.rotations[eye].rotate(Y);
        assert!(dot(axis, normalize(sub(target, w.heads[eye]))) > 0.999);
    }
}
