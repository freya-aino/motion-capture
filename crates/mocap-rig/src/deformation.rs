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
