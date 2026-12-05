//! Pose exaggeration: amplify each joint's deviation from a neutral pose, per joint group,
//! bounded by the rig's hard limits (SPEC.md, "Pose exaggeration").
//!
//! The deviation is measured as a rotation vector, `log(current * neutral^-1)`, scaled by
//! `gain * s` and composed back on. Writing it as an *offset* rather than a rescaled absolute
//! rotation is what makes the identity exact: at `s = 0` the offset is bitwise zero, and a zero
//! offset is left alone rather than put through the exp map, which would perturb the stored bits.

use mocap_core::math::{length, scale};
use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::{Group, Rig};
use std::f32::consts::PI;

use crate::params::{Operator, OperatorContext, Window, offset_rotation};

/// Per-group exaggeration gain: how much of the deviation from neutral is added again at `s = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupGains {
    pub torso: f32,
    pub head: f32,
    pub face: f32,
    pub arm: f32,
    pub hand: f32,
    pub finger: f32,
    pub leg: f32,
    pub foot: f32,
}

impl Default for GroupGains {
    /// Extremities read most clearly and carry the least weight, so they are pushed hardest;
    /// the torso least, because it is what the physics has to keep standing up.
    fn default() -> Self {
        GroupGains {
            torso: 0.25,
            head: 0.4,
            // Face weights are not joint rotations; the face is exaggerated elsewhere.
            face: 0.0,
            arm: 0.6,
            hand: 0.5,
            finger: 0.4,
            leg: 0.4,
            foot: 0.3,
        }
    }
}

impl GroupGains {
    pub fn uniform(gain: f32) -> GroupGains {
        GroupGains {
            torso: gain,
            head: gain,
            face: gain,
            arm: gain,
            hand: gain,
            finger: gain,
            leg: gain,
            foot: gain,
        }
    }

    pub fn get(&self, g: Group) -> f32 {
        match g {
            Group::Torso => self.torso,
            Group::Head => self.head,
            Group::Face => self.face,
            Group::Arm => self.arm,
            Group::Hand => self.hand,
            Group::Finger => self.finger,
            Group::Leg => self.leg,
            Group::Foot => self.foot,
        }
    }
}

/// Amplify `pose`'s deviation from `neutral` by `1 + gain(group) * s`, per joint, then clamp to
/// the joint's hard limits.
///
/// Joints the two poses do not share are left alone, as are the root position and the face.
pub fn exaggerate(rig: &Rig, pose: &mut Pose, neutral: &Pose, gain: impl Fn(Group) -> f32, s: f32) {
    let n = rig
        .len()
        .min(pose.rotations.len())
        .min(neutral.rotations.len());
    for i in 0..n {
        let joint = &rig.joints[i];
        // The deviation from neutral, as an axis-angle vector, scaled to what is being added.
        let deviation = (pose.rotations[i] * neutral.rotations[i].inverse())
            .canonical()
            .to_rotation_vector();
        let angle = length(deviation);
        // Exaggeration saturates at half a turn instead of folding back round: past `pi` the
        // shortest arc starts shrinking again, which would make more style read as less.
        let headroom = if angle > 1e-6 {
            (PI / angle - 1.0).max(0.0)
        } else {
            0.0
        };
        let k = (gain(joint.group) * s).min(headroom);
        let offset = scale(deviation, k);
        // Nothing to add means nothing to clamp either: re-clamping a joint this pass did not
        // touch would quietly move a rotation the caller put there deliberately.
        if offset == [0.0; 3] {
            continue;
        }
        pose.rotations[i] = joint.hard.clamp(offset_rotation(pose.rotations[i], offset));
    }
}

/// The window's average pose, the neutral the operator exaggerates away from.
///
/// A running interpolation: after `k` frames the accumulator is pulled `1 / (k + 1)` of the way
/// to the next one. For rotations that is an approximation of the Karcher mean, which is all a
/// style operator needs from "average".
pub fn mean_pose(frames: &[PoseFrame]) -> Option<Pose> {
    let mut it = frames.iter();
    let mut mean = it.next()?.pose.clone();
    for (k, f) in it.enumerate() {
        mean = mean.interpolate(&f.pose, 1.0 / (k + 2) as f32);
    }
    Some(mean)
}

/// Pose exaggeration as a stack operator, measured against the window's own average pose.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exaggerate {
    pub gains: GroupGains,
}

impl Operator for Exaggerate {
    fn name(&self) -> &str {
        "exaggerate"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        let Some(neutral) = mean_pose(&w.frames) else {
            return;
        };
        let gains = self.gains;
        for f in &mut w.frames {
            exaggerate(ctx.rig, &mut f.pose, &neutral, |g| gains.get(g), s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testwin::random_window;
    use mocap_core::math::Quat;
    use mocap_rig::kinematics::{mirror, rest_pose};
    use mocap_rig::testutil::{Lcg, random_pose};

    fn grid() -> impl Iterator<Item = f32> {
        (0..=10).map(|i| i as f32 / 10.0)
    }

    #[test]
    fn exaggeration_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let neutral = rest_pose(&rig);
        let mut rng = Lcg(21);
        for _ in 0..20 {
            let pose = random_pose(&rig, &mut rng, 0.8);
            let mut out = pose.clone();
            exaggerate(&rig, &mut out, &neutral, |_| 1.0, 0.0);
            assert_eq!(out, pose);
            // And against a neutral that is itself a random pose, not just the rest pose.
            let other = random_pose(&rig, &mut rng, 0.5);
            let mut out = pose.clone();
            exaggerate(&rig, &mut out, &other, |_| 2.0, 0.0);
            assert_eq!(out, pose);
            // A pose the limits do not contain must come back untouched too: at `s = 0` this
            // pass writes nothing, so it must not clamp anything either.
            let mut wild = pose.clone();
            for q in wild.rotations.iter_mut() {
                let v = [
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                ];
                *q = (Quat::from_rotation_vector(v) * *q).normalized();
            }
            let mut out = wild.clone();
            exaggerate(&rig, &mut out, &neutral, |_| 1.0, 0.0);
            assert_eq!(out, wild);
        }
    }

    #[test]
    fn the_operator_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..20u64 {
            let input = random_window(&rig, &mut Lcg(seed * 7 + 3), 9);
            let mut w = input.clone();
            Exaggerate::default().apply(&ctx, &mut w, 0.0);
            assert_eq!(w, input, "seed {seed}");
        }
    }

    #[test]
    fn every_exaggerated_rotation_stays_inside_its_hard_limits() {
        let rig = Rig::canonical();
        let neutral = rest_pose(&rig);
        let mut rng = Lcg(33);
        for _ in 0..20 {
            let pose = random_pose(&rig, &mut rng, 0.95);
            for s in grid() {
                let mut out = pose.clone();
                exaggerate(&rig, &mut out, &neutral, |_| 1.5, s);
                for (i, j) in rig.joints.iter().enumerate() {
                    assert!(j.hard.contains(out.rotations[i]), "{}", j.name);
                }
            }
        }
    }

    #[test]
    fn deviation_from_neutral_never_shrinks_as_the_temperature_rises() {
        let rig = Rig::canonical();
        let neutral = rest_pose(&rig);
        let mut rng = Lcg(44);
        for _ in 0..20 {
            let pose = random_pose(&rig, &mut rng, 0.5);
            let mut previous = vec![0.0f32; rig.len()];
            for s in grid() {
                let mut out = pose.clone();
                exaggerate(&rig, &mut out, &neutral, |_| 0.5, s);
                for (i, j) in rig.joints.iter().enumerate() {
                    let angle = out.rotations[i].angle_to(neutral.rotations[i]);
                    assert!(angle >= previous[i] - 1e-3, "{} at s = {s}", j.name);
                    previous[i] = angle;
                }
            }
        }
    }

    /// Exaggeration adds no left/right asymmetry of its own: mirroring before or after it gives
    /// the same pose, to within the gain times `mirror`'s own numerical error.
    ///
    /// The bound is expressed against that error rather than as a flat tolerance because
    /// `mirror` round-trips through FK and is itself only good to about 1e-3 rad (mocap-rig's
    /// own `mirror_is_an_involution_and_reflects_positions`), and exaggeration amplifies
    /// whatever it is handed by `1 + gain * s`.
    #[test]
    fn exaggeration_commutes_with_mirroring() {
        const GAIN: f32 = 0.7;
        let rig = Rig::canonical();
        let neutral = rest_pose(&rig);
        let mut rng = Lcg(55);
        for _ in 0..20 {
            let pose = random_pose(&rig, &mut rng, 0.6);
            // How much `mirror` alone loses, measured on this pose.
            let there_and_back = mirror(&rig, &mirror(&rig, &pose));
            let mirror_error = pose
                .rotations
                .iter()
                .zip(&there_and_back.rotations)
                .map(|(a, b)| a.angle_to(*b))
                .fold(0.0f32, f32::max);
            for s in [0.1f32, 0.5, 1.0] {
                let mut exaggerated = pose.clone();
                exaggerate(&rig, &mut exaggerated, &neutral, |_| GAIN, s);
                let then_mirrored = mirror(&rig, &exaggerated);
                let mut mirrored_then = mirror(&rig, &pose);
                exaggerate(&rig, &mut mirrored_then, &neutral, |_| GAIN, s);
                // The 1e-3 term is the house rotation tolerance, which is also roughly the
                // resolution of `angle_to` between two nearly equal rotations.
                let budget = (1.0 + GAIN * s) * mirror_error + 1e-3;
                for (i, j) in rig.joints.iter().enumerate() {
                    let d = then_mirrored.rotations[i].angle_to(mirrored_then.rotations[i]);
                    assert!(d <= budget, "{} at s = {s}: {d} over {budget}", j.name);
                    assert!(d < 2e-3, "{} at s = {s}: {d}", j.name);
                }
            }
        }
    }

    #[test]
    fn the_mean_pose_sits_between_the_frames_it_averages() {
        let rig = Rig::canonical();
        let w = random_window(&rig, &mut Lcg(66), 9);
        let mean = mean_pose(&w.frames).expect("non-empty");
        let first = &w.frames[0].pose;
        let last = &w.frames[w.len() - 1].pose;
        let span = mocap_core::math::distance(first.root_position, last.root_position);
        let to_mean = mocap_core::math::distance(first.root_position, mean.root_position);
        assert!(to_mean <= span + 1e-5, "{to_mean} vs {span}");
        assert_eq!(mean_pose(&[]), None);
    }

    #[test]
    fn a_zero_gain_group_is_left_untouched_at_any_temperature() {
        let rig = Rig::canonical();
        let neutral = rest_pose(&rig);
        let pose = random_pose(&rig, &mut Lcg(77), 0.7);
        let mut out = pose.clone();
        exaggerate(
            &rig,
            &mut out,
            &neutral,
            |g| f32::from(g != Group::Arm),
            1.0,
        );
        for (i, j) in rig.joints.iter().enumerate() {
            if j.group == Group::Arm {
                assert_eq!(out.rotations[i], pose.rotations[i], "{}", j.name);
            }
        }
    }
}
