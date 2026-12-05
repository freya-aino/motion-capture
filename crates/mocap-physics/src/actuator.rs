//! The default actuator: a PD controller on the joint rotation, saturated at a torque limit
//! (SPEC.md, "Per joint"). Muscle models are out of scope, and direct torque control is left
//! to the policy's own choice of gains.

use mocap_core::math::{Quat, Vec3, length, scale, sub};

/// Rotation error below which a joint counts as on target. Under it the error quaternion is
/// not distinguishable from the identity in f32, so a controller that still chased it would
/// inject noise torque into a body that is exactly where it was asked to be.
pub const DEADBAND: f32 = 1e-6;

/// Torque a PD actuator applies to pull `current` towards `target`, in the joint's parent
/// frame: `kp * error - kd * velocity`, saturated so its magnitude never exceeds `limit`.
///
/// The error is the rotation vector of `target * current^-1` taken on the shortest arc, so it
/// is the axis-angle that would carry the joint onto its target in one go.
/// ([`mocap_core::math::Quat::between`] is the shortest arc between two *directions*, not two
/// rotations, so it is not what this needs.)
pub fn pd_torque(
    current: Quat,
    velocity: Vec3,
    target: Quat,
    kp: f32,
    kd: f32,
    limit: f32,
) -> Vec3 {
    let mut error = (target * current.inverse())
        .normalized()
        .canonical()
        .to_rotation_vector();
    if length(error) < DEADBAND {
        error = [0.0; 3];
    }
    saturate(sub(scale(error, kp), scale(velocity, kd)), limit)
}

/// `t` with its magnitude capped at `limit` and its direction kept.
pub fn saturate(t: Vec3, limit: f32) -> Vec3 {
    let n = length(t);
    if n > limit && n > 0.0 {
        scale(t, limit / n)
    } else {
        t
    }
}

/// The derivative gain that makes a one-degree-of-freedom joint of moment of inertia `inertia`
/// critically damped under proportional gain `kp`: `2 sqrt(kp * inertia)`.
pub fn critical_damping(kp: f32, inertia: f32) -> f32 {
    2.0 * (kp * inertia).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::normalize;

    #[test]
    fn on_target_and_at_rest_the_torque_is_exactly_zero() {
        let q = Quat::from_axis_angle(normalize([0.3, -1.0, 0.7]), 0.9);
        assert_eq!(pd_torque(q, [0.0; 3], q, 400.0, 40.0, 200.0), [0.0; 3]);
        assert_eq!(
            pd_torque(Quat::IDENTITY, [0.0; 3], Quat::IDENTITY, 400.0, 40.0, 200.0),
            [0.0; 3]
        );
    }

    #[test]
    fn the_torque_turns_the_joint_the_way_the_target_lies() {
        let axis = [1.0, 0.0, 0.0];
        let t = pd_torque(
            Quat::IDENTITY,
            [0.0; 3],
            Quat::from_axis_angle(axis, 0.3),
            100.0,
            0.0,
            1e6,
        );
        assert!((t[0] - 30.0).abs() < 1e-3, "{t:?}");
        assert!(t[1].abs() < 1e-4 && t[2].abs() < 1e-4, "{t:?}");
        // The opposite target gives the opposite torque.
        let o = pd_torque(
            Quat::IDENTITY,
            [0.0; 3],
            Quat::from_axis_angle(axis, -0.3),
            100.0,
            0.0,
            1e6,
        );
        assert!((o[0] + 30.0).abs() < 1e-3, "{o:?}");
    }

    #[test]
    fn saturation_reaches_the_limit_and_keeps_the_direction() {
        let limit = 50.0f32;
        let target = Quat::from_axis_angle(normalize([1.0, 2.0, -1.0]), 1.2);
        let t = pd_torque(Quat::IDENTITY, [0.0; 3], target, 1000.0, 0.0, limit);
        assert!((length(t) - limit).abs() < 1e-4, "{}", length(t));
        let free = pd_torque(Quat::IDENTITY, [0.0; 3], target, 1000.0, 0.0, 1e9);
        let (a, b) = (normalize(t), normalize(free));
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn damping_opposes_the_velocity() {
        let t = pd_torque(
            Quat::IDENTITY,
            [0.0, 2.0, 0.0],
            Quat::IDENTITY,
            100.0,
            10.0,
            1e6,
        );
        assert!((t[1] + 20.0).abs() < 1e-4, "{t:?}");
    }

    #[test]
    fn a_critically_damped_step_response_overshoots_less_than_five_percent() {
        // One degree of freedom about X with unit inertia, stepped onto a 1 rad target.
        let (kp, inertia, dt) = (100.0f32, 1.0f32, 0.002f32);
        let kd = critical_damping(kp, inertia);
        let axis = [1.0, 0.0, 0.0];
        let target = Quat::from_axis_angle(axis, 1.0);
        let mut angle = 0.0f32;
        let mut omega = 0.0f32;
        let mut peak = 0.0f32;
        for _ in 0..200 {
            let t = pd_torque(
                Quat::from_axis_angle(axis, angle),
                [omega, 0.0, 0.0],
                target,
                kp,
                kd,
                1e6,
            );
            omega += t[0] / inertia * dt;
            angle += omega * dt;
            peak = peak.max(angle);
        }
        assert!(peak < 1.05, "overshoot to {peak}");
        // 200 steps is 0.4 s, about four time constants of a 10 rad/s joint: on the way up
        // and nearly there, which is what rules out a response that never arrives.
        assert!(angle > 0.9, "settled at {angle}");
    }

    #[test]
    fn a_torque_under_the_limit_is_left_alone() {
        let t = [1.0, -2.0, 0.5];
        assert_eq!(saturate(t, 10.0), t);
        assert_eq!(saturate([0.0; 3], 10.0), [0.0; 3]);
    }
}
