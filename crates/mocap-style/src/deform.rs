//! Squash, stretch and smear: the style operators that need deformation write to the Canonical
//! Rig's deformation layer rather than to rotations (SPEC.md, "Animation methods and the rig").
//!
//! Everything here goes through mocap-rig's own channel semantics —
//! [`smear_from_velocity`] for the smear vector, [`scale_channels`] for the temperature and
//! [`clamp_channels`] for the bounds — so the rig stays the single authority on what a channel
//! means and how far it may go.
//!
//! The channels are computed on a scratch pose and only the non-zero ones are merged in. That
//! keeps two promises at once: a channel this pass has nothing to say about is left absent
//! (which the rig reads as rest), and at `s = 0` every value is exactly zero, so the pose comes
//! back bitwise unchanged rather than gaining a map full of zeros.

use mocap_core::math::{Vec3, length, scale, sub};
use mocap_core::pose::Pose;
use mocap_rig::Rig;
use mocap_rig::deformation::{clamp_channels, scale_channels, smear_from_velocity};
use mocap_rig::kinematics::{WorldPose, fk};

use crate::params::{Operator, OperatorContext, Window};

/// Smear per metre per second of root travel.
pub const SMEAR_GAIN: f32 = 0.08;

/// Axial stretch per metre per second of vertical root travel.
pub const STRETCH_GAIN: f32 = 0.05;

/// The channels this module writes, which is also the set the tests hold it to.
pub const WRITTEN_CHANNELS: [&str; 8] = [
    "smear_x",
    "smear_y",
    "smear_z",
    "stretch_torso",
    "stretch_leg_l",
    "stretch_leg_r",
    "body_squash",
    "body_stretch",
];

/// Write squash, stretch and smear channels from how the body is moving.
///
/// `prev` and `cur` are the world poses of two consecutive frames, `dt` the interval between
/// them. The body stretches along the direction it is travelling and squashes against it: rising
/// fast lengthens the torso and the legs, dropping fast shortens them, and the smear vector
/// follows the root velocity. Nothing is written for a body that is not moving.
pub fn squash_from_motion(
    rig: &Rig,
    prev: &WorldPose,
    cur: &WorldPose,
    dt: f32,
    s: f32,
    pose: &mut Pose,
) {
    if dt <= 0.0 || prev.heads.is_empty() || cur.heads.is_empty() {
        return;
    }
    let velocity: Vec3 = scale(sub(cur.heads[0], prev.heads[0]), 1.0 / dt);
    if !velocity.iter().all(|v| v.is_finite()) || length(velocity) == 0.0 {
        return;
    }
    let rise = velocity[1] * STRETCH_GAIN;

    // A scratch pose so that `scale_channels` scales this pass's contribution and nothing else:
    // channels the caller already set are not ours to turn down.
    let mut scratch = Pose::rest(0, [0.0; 3]);
    for (name, value) in smear_from_velocity(rig, velocity, SMEAR_GAIN) {
        scratch.channels.insert(name, value);
    }
    for name in ["stretch_torso", "stretch_leg_l", "stretch_leg_r"] {
        scratch.channels.insert(name.to_string(), rise);
    }
    // The shape channels are one-sided morph weights, so the two directions are separate.
    scratch
        .channels
        .insert("body_stretch".into(), rise.max(0.0));
    scratch
        .channels
        .insert("body_squash".into(), (-rise).max(0.0));

    scale_channels(&mut scratch, s);
    clamp_channels(rig, &mut scratch);
    for (name, value) in scratch.channels {
        if value != 0.0 {
            pose.channels.insert(name, value);
        }
    }
}

/// Squash and stretch as a stack operator, read from the window's own motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Squash;

impl Operator for Squash {
    fn name(&self) -> &str {
        "squash"
    }

    fn writes_deformation(&self) -> bool {
        true
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        if w.len() < 2 {
            return;
        }
        let world: Vec<WorldPose> = w.frames.iter().map(|f| fk(ctx.rig, &f.pose)).collect();
        for i in 1..w.len() {
            let measured = (w.frames[i].timestamp - w.frames[i - 1].timestamp) as f32;
            let dt = if measured > 0.0 { measured } else { ctx.dt };
            squash_from_motion(
                ctx.rig,
                &world[i - 1],
                &world[i],
                dt,
                s,
                &mut w.frames[i].pose,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testwin::{extreme_window, random_window};
    use mocap_core::pose::PoseFrame;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::Lcg;

    fn grid() -> impl Iterator<Item = f32> {
        (0..=10).map(|i| i as f32 / 10.0)
    }

    /// A window whose root rises at `speed` metres per second, the rest of the body at rest.
    fn rising(rig: &Rig, n: usize, speed: f32) -> Window {
        let frames = (0..n)
            .map(|i| {
                let mut pose = rest_pose(rig);
                pose.root_position[1] += speed * i as f32 / 60.0;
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

    #[test]
    fn the_pose_is_exactly_unchanged_at_zero_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..20u64 {
            for input in [
                random_window(&rig, &mut Lcg(seed * 23 + 9), 9),
                extreme_window(&rig, &mut Lcg(seed * 23 + 9), 9),
                rising(&rig, 9, 3.0),
            ] {
                let mut w = input.clone();
                Squash.apply(&ctx, &mut w, 0.0);
                assert_eq!(w, input, "seed {seed}");
            }
        }
    }

    /// A channel the caller already set is not this pass's to scale down.
    #[test]
    fn channels_the_caller_already_set_survive_at_zero_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let mut input = rising(&rig, 9, 3.0);
        for f in &mut input.frames {
            f.pose.channels.insert("stretch_torso".into(), 0.21);
            f.pose.channels.insert("limb_arm_l".into(), 0.1);
        }
        let mut w = input.clone();
        Squash.apply(&ctx, &mut w, 0.0);
        assert_eq!(w, input);
        // And at full strength the foreign channel is still left as it was.
        let mut w = input.clone();
        Squash.apply(&ctx, &mut w, 1.0);
        for f in &w.frames {
            assert_eq!(f.pose.channels["limb_arm_l"], 0.1);
        }
    }

    #[test]
    fn every_written_value_is_inside_its_channel_range() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        // Fast enough that every channel would overshoot its range unclamped.
        for speed in [-40.0f32, -3.0, 3.0, 40.0] {
            let input = rising(&rig, 9, speed);
            for s in grid() {
                let mut w = input.clone();
                Squash.apply(&ctx, &mut w, s);
                for f in &w.frames {
                    for (name, value) in &f.pose.channels {
                        let c = rig.channel(name).expect("only known channels are written");
                        assert!(
                            *value >= c.min && *value <= c.max,
                            "{name} = {value} outside [{}, {}] at s = {s}",
                            c.min,
                            c.max
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_stationary_body_writes_zeros() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = rising(&rig, 9, 0.0);
        for s in grid() {
            let mut w = input.clone();
            Squash.apply(&ctx, &mut w, s);
            for f in &w.frames {
                for name in WRITTEN_CHANNELS {
                    let v = f.pose.channels.get(name).copied().unwrap_or(0.0);
                    assert_eq!(v, 0.0, "{name} at s = {s}");
                }
            }
            assert_eq!(w, input, "a stationary body changes nothing at s = {s}");
        }
    }

    #[test]
    fn a_rising_body_stretches_and_a_falling_one_squashes() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let get = |speed: f32, name: &str| {
            let mut w = rising(&rig, 9, speed);
            Squash.apply(&ctx, &mut w, 1.0);
            w.frames[4].pose.channels.get(name).copied().unwrap_or(0.0)
        };
        assert!(get(4.0, "stretch_torso") > 0.0);
        assert!(get(4.0, "body_stretch") > 0.0);
        assert_eq!(get(4.0, "body_squash"), 0.0);
        assert!(get(-4.0, "stretch_leg_l") < 0.0);
        assert!(get(-4.0, "body_squash") > 0.0);
        assert!(get(4.0, "smear_y") > 0.0);
        assert!(get(-4.0, "smear_y") < 0.0);
    }

    #[test]
    fn the_written_amount_grows_with_the_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let mut previous = 0.0f32;
        for s in grid() {
            let mut w = rising(&rig, 9, 2.0);
            Squash.apply(&ctx, &mut w, s);
            let v = w.frames[4]
                .pose
                .channels
                .get("stretch_torso")
                .copied()
                .unwrap_or(0.0);
            assert!(v >= previous, "{v} after {previous} at s = {s}");
            previous = v;
        }
        assert!(previous > 0.0, "nothing was ever written");
    }

    #[test]
    fn a_frame_without_a_predecessor_or_an_interval_is_left_alone() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        // The first frame of the window has nothing to measure against.
        let mut w = rising(&rig, 9, 3.0);
        let first = w.frames[0].clone();
        Squash.apply(&ctx, &mut w, 1.0);
        assert_eq!(w.frames[0], first);
        // A single frame, and a zero interval, write nothing.
        let one = rising(&rig, 1, 3.0);
        let mut w = one.clone();
        Squash.apply(&ctx, &mut w, 1.0);
        assert_eq!(w, one);
        let world = fk(&rig, &rest_pose(&rig));
        let mut pose = rest_pose(&rig);
        let before = pose.clone();
        squash_from_motion(&rig, &world, &world, 0.0, 1.0, &mut pose);
        assert_eq!(pose, before);
    }
}
