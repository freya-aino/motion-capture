//! Pose exaggeration: amplify each joint's deviation from a neutral pose, per joint group,
//! bounded by the rig's hard limits (SPEC.md, "Pose exaggeration").
//!
//! The deviation is measured as a rotation vector, `log(current * neutral^-1)`, scaled by
//! `gain * s` and composed back on. Writing it as an *offset* rather than a rescaled absolute
//! rotation is what makes the identity exact: at `s = 0` the offset is bitwise zero, and a zero
//! offset is left alone rather than put through the exp map, which would perturb the stored bits.
//!
//! The amplification **saturates at half a turn**, and that is intended rather than a limitation
//! worked around; [`SATURATION`] and the tests below are where it is recorded and bounded.

use mocap_core::math::{length, scale};
use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::{Group, Rig};
use std::f32::consts::PI;

use crate::params::{Operator, OperatorContext, Window, offset_rotation};

/// The angle the amplified deviation saturates at: half a turn.
///
/// The deviation is a *shortest-arc* quantity — `Quat::canonical().to_rotation_vector()` is
/// never longer than `pi` — so there is no "more than half a turn" in the input to fold back to:
/// a joint that went the long way round is indistinguishable from one that went the short way.
/// Folding back would therefore reverse the amplified offset, so more style would read as the
/// *opposite* pose; saturating keeps the direction and keeps the result monotone in `s`, which
/// is what `deviation_from_neutral_never_shrinks_as_the_temperature_rises` asserts.
///
/// The consequence, asserted by `exaggeration_is_faithful_up_to_the_saturation_angle`: the gain
/// is applied in full only while the input deviation is at most `SATURATION / (1 + gain * s)`.
/// At the default arm gain of 0.6 and `s = 1` that is 1.9635 rad (112.5 deg), and the measured
/// boundary is faithful at 1.9630 rad and saturated at 1.9700 rad. It is not a corner case: 23
/// of the canonical rig's 55 joints have hard limits wide enough to reach it, and on random
/// in-limit pose pairs the saturation binds before the gain does on 4.1% of the joints that
/// carry a gain (423 of 10400).
pub const SATURATION: f32 = PI;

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
        // Exaggeration saturates at [`SATURATION`] instead of folding back round: past half a
        // turn the shortest arc starts shrinking again, which would make more style read as
        // less — or, worse, as the opposite pose. Recorded as intended, not worked around.
        let headroom = if angle > 1e-6 {
            (SATURATION / angle - 1.0).max(0.0)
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

    /// `STY-5`: the input range the gain is applied over in full, and the boundary of it.
    ///
    /// Measured on `pelvis`, the one canonical joint whose hard limits are unlimited, so the
    /// limit projection cannot be mistaken for the saturation. Below the boundary the output
    /// deviation is exactly `angle * (1 + gain * s)`; above it, it is `SATURATION`.
    #[test]
    fn exaggeration_is_faithful_up_to_the_saturation_angle() {
        const GAIN: f32 = 0.6;
        let rig = Rig::canonical();
        let i = rig.idx("pelvis");
        assert!(
            rig.joints[i].hard.is_unlimited(),
            "the boundary has to be measured where the limits do not bite first"
        );
        let neutral = rest_pose(&rig);
        let at = |angle: f32, s: f32| {
            let mut pose = neutral.clone();
            pose.rotations[i] = Quat::from_axis_angle([0.0, 0.0, 1.0], angle);
            let mut out = pose.clone();
            exaggerate(&rig, &mut out, &neutral, |_| GAIN, s);
            out.rotations[i].angle_to(neutral.rotations[i])
        };
        for s in grid() {
            let boundary = SATURATION / (1.0 + GAIN * s);
            // Faithful below the boundary.
            for frac in [0.1f32, 0.5, 0.9, 0.999] {
                let angle = boundary * frac;
                let want = angle * (1.0 + GAIN * s);
                assert!(
                    (at(angle, s) - want).abs() < 1e-3,
                    "s = {s}, angle {angle}: {} not {want}",
                    at(angle, s)
                );
            }
            // Saturated above it, right up to half a turn of input. At `s = 0` the boundary is
            // half a turn itself and there is nothing above it to reach: the gain is zero, so
            // the pass is the identity and there is no amplification to saturate.
            for angle in [boundary * 1.004, (boundary * 1.5).min(PI), PI] {
                if angle <= boundary || angle > PI {
                    continue;
                }
                assert!(
                    (at(angle, s) - SATURATION).abs() < 1e-3,
                    "s = {s}, angle {angle}: {} not {SATURATION}",
                    at(angle, s)
                );
            }
        }
        // The boundary itself, as the SPEC records it: faithful at 1.9630, saturated at 1.9700.
        assert!((at(1.9630, 1.0) - 1.9630 * 1.6).abs() < 1e-3);
        assert!((at(1.9700, 1.0) - SATURATION).abs() < 1e-3);
    }

    /// `STY-5`: the clamp is a saturation, not a fold-back. Past the boundary more style must
    /// never read as *less* style, and never as the opposite pose: the output deviation is
    /// non-decreasing in the input deviation, never exceeds half a turn, and always points the
    /// same way as the deviation it amplified.
    #[test]
    fn exaggeration_saturates_rather_than_folding_back() {
        const GAIN: f32 = 0.6;
        let rig = Rig::canonical();
        let i = rig.idx("pelvis");
        let neutral = rest_pose(&rig);
        let axis = mocap_core::math::normalize([0.3, -0.7, 0.5]);
        let mut previous = 0.0f32;
        for step in 0..=120 {
            let angle = PI * step as f32 / 120.0;
            let mut pose = neutral.clone();
            pose.rotations[i] = Quat::from_axis_angle(axis, angle);
            let mut out = pose.clone();
            exaggerate(&rig, &mut out, &neutral, |_| GAIN, 1.0);
            let got = out.rotations[i].angle_to(neutral.rotations[i]);
            assert!(got <= SATURATION + 1e-4, "angle {angle}: {got}");
            assert!(
                got >= previous - 1e-4,
                "angle {angle}: {got} after {previous}"
            );
            previous = got;
            // Same direction: the amplified rotation is a further turn about the same axis, not
            // a turn back the other way.
            if angle > 1e-3 {
                let turned = (out.rotations[i] * pose.rotations[i].inverse())
                    .canonical()
                    .to_rotation_vector();
                assert!(
                    mocap_core::math::dot(turned, axis) >= -1e-4,
                    "angle {angle}: the offset reversed ({turned:?})"
                );
            }
        }
        // Non-vacuous: the sweep really did reach the saturation.
        assert!(
            (previous - SATURATION).abs() < 1e-3,
            "the sweep never saturated: {previous}"
        );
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
