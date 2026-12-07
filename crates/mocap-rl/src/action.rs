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
        // exact in the sense that matters; the two tests below are where it is not, and what
        // each of them is really about.
        assert!(worst < 2e-7, "worst component error {worst}");
    }

    /// What the shoulder's far *corner* is: not a rotation.
    ///
    /// `x` in `[-60, 170]` degrees with `z` in `+-90` puts the corner at a swing radius of
    /// 192.4 degrees, outside the ball `mocap_rig::limits::compose` and `decompose` invert on
    /// (that domain is `mocap-rig`'s own, pinned there). So `compose([x_max, z_max, 0])` is
    /// *not* the corner: it is the rotation at `(-148.2, -78.4)` degrees, which is 1.539 rad
    /// **outside** the very box those bounds describe. The round trip cannot return it, and
    /// should not: what comes back is its projection into the box, 1.4282 rad away.
    ///
    /// This test used to be read as a defect in the round trip (D4, and it still carried
    /// `denormalise` pulling the target back to the swing limit as the cause — which is not
    /// what happens here: this target's swing radius is 98.7 degrees, well inside the ball,
    /// and no rescaling fires).
    /// `RIG-2` settled it: the projection is right, the input was illegal. The remaining half
    /// of D4 is the *action box's* corner, and the test below is the one that pins that.
    #[test]
    fn the_shoulders_far_corner_is_not_a_rotation_and_the_round_trip_returns_its_projection() {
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
        // The corner's coordinates, composed: a rotation outside the box, not the corner.
        p.rotations[shoulder] = mocap_rig::limits::compose([hard.x[1], hard.z[1], 0.0]);
        assert!(
            (hard.excess(p.rotations[shoulder]) - 1.539).abs() < 1e-2,
            "{}",
            hard.excess(p.rotations[shoulder])
        );
        let mut flat = vec![0.0f32; layout.len()];
        let mut out = Action::rest(&body);
        layout.encode_target(&body, &p, &mut flat);
        layout.decode(&flat, &body, &mut out);
        let got = out.target(&body, k);
        // Measured: 0.5435 per quaternion component, 1.4282 rad of rotation, which is the
        // distance from that illegal rotation to the box and not an error in the round trip.
        let d = component_error(got, p.rotations[shoulder]);
        assert!((d - 0.5435).abs() < 1e-3, "{d}");
        assert!(
            (p.rotations[shoulder].angle_to(got) - 1.4282).abs() < 1e-3,
            "{}",
            p.rotations[shoulder].angle_to(got)
        );
        // And it is the projection: `x` saturated at its bound, `z` untouched.
        let a = mocap_rig::limits::decompose(got).map(f32::to_degrees);
        assert!((a[0] - hard.x[0].to_degrees()).abs() < 1e-3, "{a:?}");
        assert!((a[1] + 78.44).abs() < 1e-2, "{a:?}");
        assert!(hard.excess(got) < 2e-3);
        // The attainable boundary in the corner's direction, for the record: the hard limits
        // over-promise 12.4 degrees of swing radius there.
        let attainable = hard
            .project_components([hard.x[1], hard.z[1], 0.0])
            .map(f32::to_degrees);
        assert!((attainable[0] - 159.08).abs() < 0.1, "{attainable:?}");
        assert!((attainable[1] - 84.22).abs() < 0.1, "{attainable:?}");
    }

    /// The action box's corner at the shoulder is **attainable**, and distinct actions near it
    /// decode to distinct targets.
    ///
    /// This test was `the_action_boxs_corner_at_the_shoulder_decodes_to_the_same_target_as_its_neighbour`,
    /// and it pinned the surviving half of D4: `denormalise` mapped a normalised triple onto
    /// the **raw** bounds — `[1, 1, 0]` asked for a swing of `(170°, 90°)`, radius 192.4°,
    /// which is not a rotation — and then shrank anything past its own coarser `MAX_SWING`
    /// radially, so every action outside that circle decoded onto one arc. `[1, 1, 0]` and
    /// `[0.95, 0.95, 0]` were the same target to the last bit (component difference 0e0),
    /// `normalise` of it read back `[0.933, 0.933, 0]` — a 0.067 gap of the action range — and
    /// the defect reached 2 of the 51 actuated joints.
    ///
    /// `PHY-8` reparameterised it: `±1` on a swing axis is now the furthest coordinate inside
    /// `mocap_rig::limits::project_components`' image (the range box intersected with the
    /// swing disc) along that ray, reached by rescaling the ray radially rather than clipping
    /// it. The corner is (159.08°, 84.22°), the attainable boundary `mocap-rig`'s SPEC quotes
    /// in that direction, and the two actions above are now 7.8e-2 per quaternion component
    /// apart. The round trip over every joint's whole box is pinned in `mocap-physics`
    /// (worst 1.73e-6, against 0.0672 before); what this test keeps is the consumer-side
    /// statement that the *action layout* decodes injectively where it used to collapse.
    #[test]
    fn the_action_boxs_corner_at_the_shoulder_is_attainable_and_decodes_injectively() {
        use mocap_physics::state::{denormalise, normalise};
        let body = Body::canonical();
        let hard = body.rig.joints[body.rig.idx("upper_arm_l")].hard;
        let corner = denormalise(&hard, [1.0, 1.0, 0.0]);
        let inside = denormalise(&hard, [0.95, 0.95, 0.0]);
        // Distinct, and by a margin a policy can act on rather than by f32 luck.
        let d = component_error(corner, inside);
        assert!((d - 0.0785).abs() < 1e-3, "{d}");
        // The arc the old mapping collapsed onto was (158.58°, 83.95°); the corner is the
        // attainable bound itself.
        let a = mocap_rig::limits::decompose(corner).map(f32::to_degrees);
        assert!(
            (a[0] - 159.08).abs() < 0.1 && (a[1] - 84.22).abs() < 0.1,
            "{a:?}"
        );
        // And the action round trips, where it used to come back 0.067 short.
        let back = normalise(&hard, corner);
        let gap = (0..3)
            .map(|i| ([1.0f32, 1.0, 0.0][i] - back[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(gap < 1e-4, "{back:?}");
        assert!(hard.excess(corner) < 2e-3);
        // Through the layout itself, not only through `mocap_physics`: the corner action
        // decodes to that same target and the neighbouring one does not.
        let layout = ActionLayout::canonical(&body);
        let k = body
            .joints
            .iter()
            .position(|j| j.joint == body.rig.idx("upper_arm_l"))
            .expect("the left shoulder is actuated");
        let mut flat = vec![0.0f32; layout.len()];
        let mut out = Action::rest(&body);
        flat[k * PER_JOINT] = 1.0;
        flat[k * PER_JOINT + 1] = 1.0;
        layout.decode(&flat, &body, &mut out);
        assert!(component_error(out.target(&body, k), corner) < 1e-6);
        flat[k * PER_JOINT] = 0.95;
        flat[k * PER_JOINT + 1] = 0.95;
        layout.decode(&flat, &body, &mut out);
        assert!(component_error(out.target(&body, k), corner) > 1e-2);
        // A joint whose box fits inside the ball round trips the action exactly, as it always
        // did: the defect was the two shoulders' boxes, and the fix did not disturb the rest.
        let elbow = body.rig.joints[body.rig.idx("forearm_l")].hard;
        let n = [1.0, 1.0, 1.0];
        let back = normalise(&elbow, denormalise(&elbow, n));
        for i in 0..3 {
            assert!((back[i] - n[i]).abs() < 1e-4, "{back:?}");
        }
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
