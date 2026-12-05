//! Deformation layer (SPEC.md, "Deformation layer"): channels on top of the deform skeleton that
//! rigid bodies cannot produce. This module defines how channel values become bone scales,
//! rotations and root compensation; *computing* the values (from velocity, impacts and style)
//! is post-processing in mocap-retarget / mocap-style.
//!
//! Invariants: every channel is bounded by the rig file, and all channels at 0 (as at `s = 0`)
//! leave the pose exactly unchanged.

use crate::kinematics::{WorldPose, fk};
use crate::rig::{ChannelKind, Rig};
use mocap_core::math::{Quat, Vec3, add, scale, sub};
use mocap_core::pose::Pose;

const X: Vec3 = [1.0, 0.0, 0.0];
const Z: Vec3 = [0.0, 0.0, 1.0];

/// Clamp every channel to its range and drop unknown ones.
pub fn clamp_channels(rig: &Rig, pose: &mut Pose) {
    pose.channels.retain(|k, _| rig.channel(k).is_some());
    for (k, v) in pose.channels.iter_mut() {
        let c = rig.channel(k).expect("retained above");
        *v = v.clamp(c.min, c.max);
    }
}

/// Scale all channels by the style temperature `s` in `[0, 1]` (exactly zero at `s = 0`).
pub fn scale_channels(pose: &mut Pose, s: f32) {
    for v in pose.channels.values_mut() {
        *v *= s.clamp(0.0, 1.0);
    }
}

/// Per-joint bone-local scale `(x, y, z)`, Y along the bone, from axial and limb channels.
/// Axial: `y = 1 + v`, `x = z = 1 / sqrt(1 + v)` (volume preserving). Limb: `y *= 1 + v` on each
/// segment of the chain (the chain length factor distributed over its segments).
pub fn bone_scales(rig: &Rig, pose: &Pose) -> Vec<Vec3> {
    let mut s = vec![[1.0f32; 3]; rig.len()];
    for c in &rig.channels {
        let v = pose
            .channels
            .get(&c.name)
            .copied()
            .unwrap_or(0.0)
            .clamp(c.min, c.max);
        if v == 0.0 {
            continue;
        }
        for b in &c.bones {
            let j = rig.idx(b);
            match c.kind {
                ChannelKind::Axial => {
                    let sa = 1.0 + v;
                    let sp = 1.0 / sa.sqrt();
                    s[j] = [s[j][0] * sp, s[j][1] * sa, s[j][2] * sp];
                }
                ChannelKind::Limb => s[j][1] *= 1.0 + v,
                _ => {}
            }
        }
    }
    s
}

/// Fold the spine-curve channels into rotations: the total forward (about local X, flexion)
/// and lateral (about local Z) bend is distributed evenly over the chain.
pub fn apply_spine_curve(rig: &Rig, pose: &mut Pose) {
    for c in rig
        .channels
        .iter()
        .filter(|c| c.kind == ChannelKind::SpineCurve)
    {
        let v = pose
            .channels
            .get(&c.name)
            .copied()
            .unwrap_or(0.0)
            .clamp(c.min, c.max);
        if v == 0.0 || c.bones.is_empty() {
            continue;
        }
        let axis = if c.name.ends_with("lateral") { Z } else { X };
        let per = Quat::from_axis_angle(axis, v / c.bones.len() as f32);
        for b in &c.bones {
            let j = rig.idx(b);
            pose.rotations[j] = (pose.rotations[j] * per).normalized();
        }
    }
}

/// FK with bone scales: a child's head offset is scaled in its parent's bone frame, and each
/// bone's length by its own Y scale.
pub fn fk_scaled(rig: &Rig, pose: &Pose, scales: &[Vec3]) -> WorldPose {
    let mut w = fk(rig, pose);
    for (i, j) in rig.joints.iter().enumerate() {
        if let Some(p) = j.parent {
            let s = scales[p];
            let o = j.rest_offset;
            let scaled = [o[0] * s[0], o[1] * s[1], o[2] * s[2]];
            let wp = w.rotations[p];
            w.heads[i] = add(w.heads[p], wp.rotate(scaled));
        }
    }
    w
}

/// What a squash keeps fixed (SPEC.md, "Squash pivot").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pivot {
    /// A world contact point (e.g. a locked foot), given as a joint and a local point.
    Contact {
        joint: usize,
        local: Vec3,
    },
    Pelvis,
    Head,
}

/// Root translation that keeps the pivot where it is without scales, once scales are applied.
pub fn pivot_compensation(rig: &Rig, pose: &Pose, scales: &[Vec3], pivot: Pivot) -> Vec3 {
    let plain = fk(rig, pose);
    let scaled = fk_scaled(rig, pose, scales);
    let (before, after) = match pivot {
        Pivot::Contact { joint, local } => {
            let s = scales[joint];
            let l = [local[0] * s[0], local[1] * s[1], local[2] * s[2]];
            (plain.point(joint, local), scaled.point(joint, l))
        }
        Pivot::Pelvis => (plain.heads[0], scaled.heads[0]),
        Pivot::Head => {
            let h = rig.idx("head");
            (plain.heads[h], scaled.heads[h])
        }
    };
    sub(before, after)
}

/// Smear vector from the root velocity (m/s), scaled by `gain` and bounded to the rig's range.
pub fn smear_from_velocity(rig: &Rig, velocity: Vec3, gain: f32) -> [(String, f32); 3] {
    let v = scale(velocity, gain);
    ["smear_x", "smear_y", "smear_z"]
        .iter()
        .zip(v)
        .map(|(n, x)| {
            let c = rig.channel(n);
            let x = c.map_or(x, |c| x.clamp(c.min, c.max));
            (n.to_string(), x)
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("three components")
}

/// Overlap (follow-through): spring-damper rotation offsets that lag behind the motion of the
/// chain's parent, per the rig's overlap chains. Causal; one state per performer.
#[derive(Clone, Debug, Default)]
pub struct OverlapState {
    /// Per chain: offset rotation vector and its angular velocity, plus the parent's previous
    /// world rotation.
    chains: Vec<(Vec3, Vec3, Option<Quat>)>,
}

impl OverlapState {
    /// Advance by `dt` and apply the offsets (scaled by `amount`, 0 = off) to `pose`.
    pub fn step(&mut self, rig: &Rig, pose: &mut Pose, dt: f32, amount: f32) {
        if self.chains.len() != rig.overlap.len() {
            self.chains = vec![([0.0; 3], [0.0; 3], None); rig.overlap.len()];
        }
        if dt <= 0.0 {
            return;
        }
        let w = fk(rig, pose);
        for (o, state) in rig.overlap.iter().zip(self.chains.iter_mut()) {
            let first = rig.idx(&o.chain[0]);
            let parent_world = rig.joints[first]
                .parent
                .map_or(w.rotations[0], |p| w.rotations[p]);
            // The parent's angular velocity drives the lagging offset (opposite direction).
            let omega = match state.2 {
                Some(prev) => scale(
                    (parent_world * prev.inverse())
                        .canonical()
                        .to_rotation_vector(),
                    1.0 / dt,
                ),
                None => [0.0; 3],
            };
            state.2 = Some(parent_world);
            let (x, v) = (state.0, state.1);
            // x'' = -k x - c x' - omega' (drag): semi-implicit Euler, impulse from the parent's motion.
            let acc = sub(scale(x, -o.stiffness), scale(v, o.damping));
            let v = add(
                add(v, scale(acc, dt)),
                scale(omega, -1.0 / o.chain.len() as f32 * 0.5),
            );
            let x = add(x, scale(v, dt));
            state.0 = x;
            state.1 = v;
            if amount == 0.0 {
                continue;
            }
            let per = scale(x, amount / o.chain.len() as f32);
            for b in &o.chain {
                let j = rig.idx(b);
                // World-space offset expressed in the joint's local frame.
                let local = w.rotations[j].inverse().rotate(per);
                pose.rotations[j] = rig.joints[j]
                    .hard
                    .clamp((pose.rotations[j] * Quat::from_rotation_vector(local)).normalized());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::rest_pose;
    use mocap_core::math::distance;

    /// The `s = 0` invariant, asserted bitwise and for a pose that carries no channel entries
    /// at all (not just entries that happen to be zero).
    #[test]
    fn a_pose_without_channels_is_left_exactly_unchanged() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        assert!(p.channels.is_empty());
        let before = p.clone();
        clamp_channels(&rig, &mut p);
        assert_eq!(p, before);
        scale_channels(&mut p, 1.0);
        assert_eq!(p, before);
        apply_spine_curve(&rig, &mut p);
        assert_eq!(p, before);
        let s = bone_scales(&rig, &p);
        assert!(s.iter().all(|v| *v == [1.0; 3]));
        // Unit scales are bit-identical to plain FK, and need no pivot compensation.
        assert_eq!(fk_scaled(&rig, &p, &s), fk(&rig, &p));
        for pivot in [
            Pivot::Pelvis,
            Pivot::Head,
            Pivot::Contact {
                joint: rig.idx("foot_l"),
                local: [0.01, 0.02, 0.03],
            },
        ] {
            assert_eq!(
                pivot_compensation(&rig, &p, &s, pivot),
                [0.0; 3],
                "{pivot:?}"
            );
        }
    }

    /// Every pivot choice keeps its own point fixed once the compensation is applied.
    #[test]
    fn pivot_compensation_keeps_each_pivot_choice_fixed() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_torso".into(), 0.25);
        p.channels.insert("stretch_leg_l".into(), -0.2);
        p.channels.insert("stretch_leg_r".into(), -0.2);
        clamp_channels(&rig, &mut p);
        let s = bone_scales(&rig, &p);
        let plain = fk(&rig, &p);
        let head = rig.idx("head");
        let foot = rig.idx("foot_r");
        let local = [0.0, 0.0, 0.05];
        for pivot in [
            Pivot::Pelvis,
            Pivot::Head,
            Pivot::Contact { joint: foot, local },
        ] {
            let comp = pivot_compensation(&rig, &p, &s, pivot);
            let mut q = p.clone();
            q.root_position = add(q.root_position, comp);
            let scaled = fk_scaled(&rig, &q, &s);
            let (before, after) = match pivot {
                Pivot::Pelvis => (plain.heads[0], scaled.heads[0]),
                Pivot::Head => (plain.heads[head], scaled.heads[head]),
                Pivot::Contact { joint, local } => {
                    let sj = s[joint];
                    (
                        plain.point(joint, local),
                        scaled.point(
                            joint,
                            [local[0] * sj[0], local[1] * sj[1], local[2] * sj[2]],
                        ),
                    )
                }
            };
            assert!(distance(before, after) < 1e-4, "{pivot:?}: {comp:?}");
        }
        // The pelvis pivot is the degenerate one: the root is the thing being moved.
        assert_eq!(pivot_compensation(&rig, &p, &s, Pivot::Pelvis), [0.0; 3]);
    }

    #[test]
    fn a_non_positive_dt_leaves_the_pose_and_the_overlap_state_unchanged() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let mut p = rest_pose(&rig);
        p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.6);
        let before = p.clone();
        for dt in [0.0, -1.0 / 60.0] {
            o.step(&rig, &mut p, dt, 1.0);
            assert_eq!(p, before, "dt {dt}");
        }
        // The state is still cold, so the first real step sees no parent velocity and the
        // pose comes through untouched.
        o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
        assert_eq!(p, before);
    }

    #[test]
    fn overlap_offsets_decay_once_the_parent_stops() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let head = rig.idx("head");
        let drive = |o: &mut OverlapState, i: usize| {
            let mut p = rest_pose(&rig);
            let yaw = (i as f32 / 15.0).min(1.0) * 0.8;
            p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
            let before = p.rotations[head];
            o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
            p.rotations[head].angle_to(before)
        };
        // Turn for a quarter second, then hold still and watch the lag come back to zero.
        let mut lags = vec![];
        for i in 0..180 {
            let lag = drive(&mut o, i);
            if i >= 15 {
                lags.push(lag);
            }
        }
        let peak = lags[0];
        assert!(peak > 0.01, "no follow-through to decay ({peak})");
        // The spring is underdamped, so the lag crosses zero once and rebounds before it
        // settles; what has to hold is that the *envelope* shrinks window after window.
        let window = |a: usize, b: usize| lags[a..b].iter().cloned().fold(0.0f32, f32::max);
        let env: Vec<f32> = [(0, 8), (8, 18), (18, 30), (30, 60), (60, 165)]
            .iter()
            .map(|&(a, b)| window(a, b))
            .collect();
        for w in env.windows(2) {
            assert!(w[0] > w[1], "envelope did not shrink: {env:?}");
        }
        assert!(env[4] < 0.01 * env[0], "did not decay: {env:?}");
        assert!(lags.last().copied().unwrap() < 1e-3);
    }

    /// `amount` scales the applied offset linearly and 0 applies none, while the spring state
    /// advances the same way regardless.
    #[test]
    fn the_overlap_amount_scales_the_offset_linearly() {
        let rig = Rig::canonical();
        let head = rig.idx("head");
        let run = |amount: f32| {
            let mut o = OverlapState::default();
            let mut peak = 0.0f32;
            for i in 0..60 {
                let mut p = rest_pose(&rig);
                p.rotations[0] =
                    Quat::from_axis_angle([0.0, 1.0, 0.0], (i as f32 / 15.0).min(1.0) * 0.8);
                let before = p.rotations[head];
                o.step(&rig, &mut p, 1.0 / 60.0, amount);
                peak = peak.max(p.rotations[head].angle_to(before));
            }
            peak
        };
        let full = run(1.0);
        let half = run(0.5);
        assert!(full > 0.01, "no follow-through ({full})");
        assert_eq!(run(0.0), 0.0, "amount 0 must apply nothing");
        assert!(
            (half / full - 0.5).abs() < 0.05,
            "not linear in amount: {half} vs {full}"
        );
    }

    #[test]
    fn zero_channels_are_identity() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        for c in &rig.channels {
            p.channels.insert(c.name.clone(), 0.0);
        }
        let before = p.clone();
        apply_spine_curve(&rig, &mut p);
        assert_eq!(p, before);
        assert!(bone_scales(&rig, &p).iter().all(|s| *s == [1.0; 3]));
        let mut o = OverlapState::default();
        o.step(&rig, &mut p, 1.0 / 60.0, 0.0);
        assert_eq!(p, before);
    }

    #[test]
    fn style_temperature_zero_zeroes_every_channel() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_torso".into(), 0.3);
        p.channels.insert("unknown".into(), 5.0);
        clamp_channels(&rig, &mut p);
        assert!(!p.channels.contains_key("unknown"));
        scale_channels(&mut p, 0.0);
        assert!(p.channels.values().all(|v| *v == 0.0));
    }

    #[test]
    fn axial_stretch_preserves_volume_and_is_bounded() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_head".into(), 10.0);
        clamp_channels(&rig, &mut p);
        let s = bone_scales(&rig, &p)[rig.idx("head")];
        assert!((s[0] * s[1] * s[2] - 1.0).abs() < 1e-5);
        assert!((s[1] - 1.4).abs() < 1e-5);
    }

    #[test]
    fn limb_stretch_extends_reach() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("limb_arm_l".into(), 0.2);
        let s = bone_scales(&rig, &p);
        let w = fk_scaled(&rig, &p, &s);
        let (sh, hand) = (rig.idx("upper_arm_l"), rig.idx("hand_l"));
        let w0 = fk(&rig, &p);
        let ratio = distance(w.heads[sh], w.heads[hand]) / distance(w0.heads[sh], w0.heads[hand]);
        assert!((ratio - 1.2).abs() < 0.02, "{ratio}");
    }

    #[test]
    fn spine_curve_bends_forward() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        let head = rig.idx("head");
        let z0 = fk(&rig, &p).heads[head][2];
        p.channels.insert("spine_bend_forward".into(), 0.5);
        apply_spine_curve(&rig, &mut p);
        assert!(fk(&rig, &p).heads[head][2] > z0 + 0.05);
    }

    #[test]
    fn squash_pivot_keeps_the_foot_planted() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_leg_l".into(), -0.3);
        p.channels.insert("stretch_leg_r".into(), -0.3);
        let s = bone_scales(&rig, &p);
        let foot = rig.idx("foot_l");
        let comp = pivot_compensation(
            &rig,
            &p,
            &s,
            Pivot::Contact {
                joint: foot,
                local: [0.0; 3],
            },
        );
        assert!(
            comp[1] < -0.1,
            "body must drop when the legs squash: {comp:?}"
        );
        let mut q = p.clone();
        q.root_position = add(q.root_position, comp);
        let before = fk(&rig, &p).heads[foot];
        let after = fk_scaled(&rig, &q, &s).heads[foot];
        assert!(distance(before, after) < 1e-4);
    }

    #[test]
    fn overlap_lags_then_settles() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let mut peak = 0.0f32;
        let head = rig.idx("head");
        for i in 0..240 {
            let mut p = rest_pose(&rig);
            // Turn the torso quickly for a quarter second, then hold.
            let yaw = (i as f32 / 15.0).min(1.0) * 0.8;
            p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
            let before = p.rotations[head];
            o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
            let lag = p.rotations[head].angle_to(before);
            peak = peak.max(lag);
            if i == 239 {
                assert!(lag < 1e-3, "overlap must settle, still {lag}");
            }
        }
        assert!(peak > 0.01, "no follow-through ({peak})");
    }
}
