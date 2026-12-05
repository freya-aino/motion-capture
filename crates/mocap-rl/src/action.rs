//! The action layout: a flat, bounded box of PD targets, and the oracle that fills it.
//!
//! One triple per actuated joint, in the order of [`Body::joints`], each component normalised
//! to `[-1, 1]` of that joint's **hard** limit — exactly the convention
//! [`mocap_physics::Action`] already uses, so the layout is a flattening of it and nothing is
//! reinterpreted on the way into the simulator.
//!
//! [`ActionLayout::encode_target`] is the **oracle policy**: the action that asks a joint to
//! hold the rotation a reference pose gives it. It is what [`crate::env`]'s decisive test
//! drives the environment with, because a layout, a reward and a backend that disagree about
//! the action convention cannot track a clip they are handed verbatim.

use mocap_core::math::Quat;
use mocap_core::pose::Pose;
use mocap_physics::state::normalise;
use mocap_physics::{Action, Body};

/// The width of one actuated joint's action: swing x, swing z, twist.
pub const PER_JOINT: usize = 3;

/// How many actuated joints an action covers. Frozen with the body: a change here is a
/// change to every checkpoint's input shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionLayout {
    pub joints: usize,
}

impl ActionLayout {
    /// The layout of `body`: one triple per actuated joint.
    pub fn canonical(body: &Body) -> ActionLayout {
        ActionLayout {
            joints: body.joints.len(),
        }
    }

    /// Flat width of an action vector.
    pub fn len(&self) -> usize {
        PER_JOINT * self.joints
    }

    pub fn is_empty(&self) -> bool {
        self.joints == 0
    }

    /// A flat policy output into the [`Action`] the backend takes.
    ///
    /// Every component is clamped into `[-1, 1]`, and a non-finite one becomes `0` (the rest
    /// rotation) rather than poisoning the simulator: a policy that has just diverged should
    /// end the episode through [`crate::episode`], not through a `NaN` in the state. Short
    /// input is read as zero, so a truncated vector holds the rest pose.
    ///
    /// The decoded targets always satisfy the joints' hard limits, because that is what
    /// [`mocap_physics::state::denormalise`] guarantees for an in-box action.
    pub fn decode(&self, a: &[f32], body: &Body, out: &mut Action) {
        let n = body.joints.len();
        out.0.clear();
        out.0.reserve(n);
        for k in 0..n {
            out.0.push(std::array::from_fn(|c| {
                let v = a.get(k * PER_JOINT + c).copied().unwrap_or(0.0);
                if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }));
        }
    }

    /// The oracle policy: the action whose PD targets are `pose`'s own local rotations.
    ///
    /// `out` must be [`len`](Self::len) long; a longer slice has its tail left alone.
    ///
    /// # Panics
    /// If `out` is shorter than [`len`](Self::len).
    pub fn encode_target(&self, body: &Body, pose: &Pose, out: &mut [f32]) {
        assert!(
            out.len() >= self.len(),
            "an action buffer of at least {} values, got {}",
            self.len(),
            out.len()
        );
        for (k, j) in body.joints.iter().enumerate() {
            let q = pose
                .rotations
                .get(j.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let t = normalise(&body.rig.joints[j.joint].hard, q);
            out[k * PER_JOINT..k * PER_JOINT + PER_JOINT].copy_from_slice(&t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    /// The canonical body welds 52 links (55 rig joints less the three kinematic face bones)
    /// and actuates all but the free root.
    const CANONICAL_JOINTS: usize = 51;

    #[test]
    fn the_canonical_action_width_is_the_golden_literal() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        assert_eq!(layout.joints, CANONICAL_JOINTS);
        assert_eq!(layout.len(), 153);
        assert!(!layout.is_empty());
    }

    #[test]
    fn a_decoded_action_always_satisfies_the_hard_limits() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let mut rng = Lcg(11);
        let mut out = Action::rest(&body);
        for _ in 0..20 {
            // Deliberately outside the box, so the clamp is what keeps the target legal.
            let a: Vec<f32> = (0..layout.len()).map(|_| rng.range(-4.0, 4.0)).collect();
            layout.decode(&a, &body, &mut out);
            assert_eq!(out.len(), body.joints.len());
            for (k, j) in body.joints.iter().enumerate() {
                assert!(out.0[k].iter().all(|v| (-1.0..=1.0).contains(v)));
                let hard = body.rig.joints[j.joint].hard;
                // 2e-3 rad, not zero: the residue is `limits::decompose`'s own round trip,
                // not slack in the limit. `denormalise` builds the target from in-range
                // components, so the box itself is respected exactly.
                assert!(
                    hard.excess(out.target(&body, k)) < 2e-3,
                    "{}: {}",
                    body.rig.joints[j.joint].name,
                    hard.excess(out.target(&body, k))
                );
            }
        }
    }

    #[test]
    fn decode_turns_a_non_finite_component_into_the_rest_target() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let mut a = vec![0.5f32; layout.len()];
        a[0] = f32::NAN;
        a[1] = f32::INFINITY;
        a[2] = f32::NEG_INFINITY;
        let mut out = Action::rest(&body);
        layout.decode(&a, &body, &mut out);
        assert_eq!(out.0[0], [0.0, 0.0, 0.0]);
        assert!(out.0.iter().all(|t| t.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn decode_reads_a_short_vector_as_the_rest_pose() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let mut out = Action::rest(&body);
        layout.decode(&[], &body, &mut out);
        assert_eq!(out, Action::rest(&body));
    }

    #[test]
    fn encode_target_agrees_with_the_physics_crates_own_action() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let mut rng = Lcg(23);
        let p = random_pose(&body.rig, &mut rng, 0.8);
        let mut flat = vec![f32::NAN; layout.len()];
        layout.encode_target(&body, &p, &mut flat);
        let want = Action::from_pose(&body, &p);
        for (k, t) in want.0.iter().enumerate() {
            assert_eq!(
                &flat[k * PER_JOINT..k * PER_JOINT + PER_JOINT],
                t.as_slice()
            );
        }
    }

    #[test]
    fn encode_target_then_decode_round_trips_a_pose_inside_the_swing_ball_exactly() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let mut rng = Lcg(29);
        let mut flat = vec![0.0f32; layout.len()];
        let mut out = Action::rest(&body);
        let mut worst = 0.0f32;
        for _ in 0..20 {
            // `amount = 0.8`: inside every joint's hard limits *and* inside the swing ball
            // `limits::compose`/`decompose` actually invert on. See the next test for what
            // happens at the full limits.
            let p = random_pose(&body.rig, &mut rng, 0.8);
            layout.encode_target(&body, &p, &mut flat);
            layout.decode(&flat, &body, &mut out);
            for (k, j) in body.joints.iter().enumerate() {
                let d = component_error(out.target(&body, k), p.rotations[j.joint]);
                worst = worst.max(d);
                assert!(d < 1e-6, "{}: {d}", body.rig.joints[j.joint].name);
            }
        }
        // Measured, not asserted loosely: the worst quaternion component is out by 1.2e-7,
        // which is f32 rounding and nothing else. Inside the swing ball the round trip is
        // exact in the sense that matters, and that is the *only* place it is — see the next
        // test.
        assert!(worst < 2e-7, "worst component error {worst}");
    }

    /// Hazard: `limits::compose` and `decompose` are not inverses outside the swing ball of
    /// radius pi, and some hard-limit boxes (the shoulder's, `x` in `[-60, 170]` degrees with
    /// `z` in `+-90`) have corners past it. `denormalise` pulls such a target back to
    /// `MAX_SWING`, so the action is still legal — but it is a *different* rotation, and the
    /// round trip there is wrong by radians rather than milliradians. This test pins the
    /// measurement so nobody later assumes a clean round trip at the full limits.
    #[test]
    fn the_round_trip_at_the_full_limits_is_wrong_by_radians_on_the_shoulder() {
        let body = Body::canonical();
        let layout = ActionLayout::canonical(&body);
        let shoulder = body.rig.idx("upper_arm_l");
        let k = body
            .joints
            .iter()
            .position(|j| j.joint == shoulder)
            .expect("the left shoulder is actuated");
        let hard = body.rig.joints[shoulder].hard;
        let mut p = rest_pose(&body.rig);
        // The far corner of the box, beyond `|swing| = pi`.
        p.rotations[shoulder] = mocap_rig::limits::compose([hard.x[1], hard.z[1], 0.0]);
        let mut flat = vec![0.0f32; layout.len()];
        let mut out = Action::rest(&body);
        layout.encode_target(&body, &p, &mut flat);
        layout.decode(&flat, &body, &mut out);
        let d = component_error(out.target(&body, k), p.rotations[shoulder]);
        assert!(d > 0.5, "the hazard is real and this is its size: {d}");
        // What is still true, and what the policy relies on: the decoded target is legal.
        assert!(hard.excess(out.target(&body, k)) < 2e-3);
    }

    /// Largest absolute difference between two quaternions' components, with the sign
    /// ambiguity resolved. Used instead of `Quat::angle_to`, which is `2 * acos` of an f32
    /// dot and has a noise floor near 9e-4 rad.
    pub(crate) fn component_error(a: Quat, b: Quat) -> f32 {
        let (a, b) = (a.normalized().canonical(), b.normalized().canonical());
        (0..4)
            .map(|i| (a.0[i] - b.0[i]).abs())
            .fold(0.0f32, f32::max)
    }
}
