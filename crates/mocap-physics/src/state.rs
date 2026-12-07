//! Simulation state, policy actions and contacts: what a [`crate::PhysicsBackend`] reads and writes.
//!
//! A [`BodyState`] is a [`mocap_core::pose::Pose`] plus velocities and a clock. Rotations are
//! local and rest-relative, exactly as in a pose, so a state converts to Canonical Motion
//! without a mapping step. The face is not part of the state: it is kinematic (SPEC.md).

use crate::Body;
use mocap_core::math::{Quat, Rigid, Vec3};
use mocap_core::pose::Pose;
use mocap_rig::kinematics::{WorldPose, fk};
use mocap_rig::limits::{self, Limits};
use std::collections::BTreeMap;

pub use crate::body::ActuatedJoint;

/// The simulated body at one instant.
///
/// Invariant kept by every constructor and backend: `root.rotation` is the *world* rotation of
/// the root link, equal to `rig.joints[0].rest_local * rotations[0]`, and `root.translation` is
/// the root joint's world head. It is a cache of `rotations[0]`, kept because the free-floating
/// base is integrated in world space; write it through [`BodyState::set_root_world`] or restore
/// it with [`BodyState::sync_root`] rather than by hand.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyState {
    /// World frame of the root link (the pelvis).
    pub root: Rigid,
    /// Local, rest-relative rotation per rig joint, in topology order (as in a `Pose`).
    pub rotations: Vec<Quat>,
    /// World linear velocity of the root, m/s.
    pub root_velocity: Vec3,
    /// World angular velocity of the root, rad/s.
    pub root_angular: Vec3,
    /// Angular velocity per rig joint in its parent's frame, rad/s. `[0]` is unused: the root
    /// is free rather than actuated, and its angular velocity is `root_angular`.
    pub joint_velocity: Vec<Vec3>,
    /// Seconds since the episode was reset.
    pub time: f64,
}

impl BodyState {
    /// A state at rest in `p`, with zero velocity and `time = 0`.
    pub fn from_pose(body: &Body, p: &Pose) -> BodyState {
        let n = body.rig.len();
        let mut rotations = p.rotations.clone();
        rotations.resize(n, Quat::IDENTITY);
        let root = Rigid::new(
            (body.rig.joints[0].rest_local * rotations[0]).normalized(),
            p.root_position,
        );
        BodyState {
            root,
            rotations,
            root_velocity: [0.0; 3],
            root_angular: [0.0; 3],
            joint_velocity: vec![[0.0; 3]; n],
            time: 0.0,
        }
    }

    /// The rest pose of the body, at rest.
    pub fn rest(body: &Body) -> BodyState {
        BodyState::from_pose(body, &mocap_rig::kinematics::rest_pose(&body.rig))
    }

    /// The pose this state holds: a copy, so `to_pose(from_pose(p)) == p` exactly. The face is
    /// left empty, since it is solved kinematically rather than simulated.
    pub fn to_pose(&self, body: &Body) -> Pose {
        let mut rotations = self.rotations.clone();
        rotations.resize(body.rig.len(), Quat::IDENTITY);
        Pose {
            root_position: self.root.translation,
            rotations,
            face: vec![],
            channels: BTreeMap::new(),
        }
    }

    /// Set the root link's world rotation, keeping `rotations[0]` in step with it.
    pub fn set_root_world(&mut self, body: &Body, world: Quat) {
        self.root.rotation = world.normalized();
        self.rotations[0] = (body.rig.joints[0].rest_local.inverse() * self.root.rotation)
            .normalized()
            .canonical();
    }

    /// Recompute `root.rotation` from `rotations[0]`, restoring the invariant after a caller
    /// has written the local rotations directly.
    pub fn sync_root(&mut self, body: &Body) {
        self.root.rotation = (body.rig.joints[0].rest_local * self.rotations[0]).normalized();
    }

    /// Forward kinematics of this state.
    pub fn world(&self, body: &Body) -> WorldPose {
        fk(&body.rig, &self.to_pose(body))
    }

    pub fn is_finite(&self) -> bool {
        let v = |a: Vec3| a.iter().all(|x| x.is_finite());
        self.time.is_finite()
            && v(self.root.translation)
            && self.root.rotation.0.iter().all(|x| x.is_finite())
            && v(self.root_velocity)
            && v(self.root_angular)
            && self
                .rotations
                .iter()
                .all(|q| q.0.iter().all(|x| x.is_finite()))
            && self.joint_velocity.iter().copied().all(v)
    }
}

/// PD targets per actuated joint, in the order of [`Body::joints`].
///
/// Each triple is `(swing x, swing z, twist)` normalised to `[-1, 1]` of that joint's **hard**
/// limit, so the action space is a bounded box (what PPO needs) and a target outside the
/// joint's limits is unrepresentable. The mapping is exact at `0` (the rest rotation) and at
/// `±1` (the furthest *attainable* coordinate in that direction — see [`normalise`]), and
/// linear along each swing ray in between; [`limits::compose`] turns it back into a rotation.
#[derive(Clone, Debug, PartialEq)]
pub struct Action(pub Vec<[f32; 3]>);

impl Action {
    /// Hold the rest pose: every target zero.
    pub fn rest(body: &Body) -> Action {
        Action(vec![[0.0; 3]; body.joints.len()])
    }

    /// The action whose targets are the local rotations of `p`, clamped into the hard limits.
    pub fn from_pose(body: &Body, p: &Pose) -> Action {
        Action(
            body.joints
                .iter()
                .map(|a| {
                    let q = p.rotations.get(a.joint).copied().unwrap_or(Quat::IDENTITY);
                    normalise(&body.rig.joints[a.joint].hard, q)
                })
                .collect(),
        )
    }

    /// The action whose targets are the current rotations of `s`: a null action, in the sense
    /// that a PD controller tracking it sees zero error.
    pub fn from_state(body: &Body, s: &BodyState) -> Action {
        Action(
            body.joints
                .iter()
                .map(|a| {
                    let q = s.rotations.get(a.joint).copied().unwrap_or(Quat::IDENTITY);
                    normalise(&body.rig.joints[a.joint].hard, q)
                })
                .collect(),
        )
    }

    /// Target local rotation of the `k`-th actuated joint. Always inside the hard limits.
    pub fn target(&self, body: &Body, k: usize) -> Quat {
        let a = self.0.get(k).copied().unwrap_or([0.0; 3]);
        denormalise(&body.rig.joints[body.joints[k].joint].hard, a)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// `a` as a fraction of the range `r`, measured from zero towards the bound it lies on.
fn normalise_component(a: f32, r: [f32; 2]) -> f32 {
    if a >= 0.0 {
        if r[1] > 1e-6 {
            (a / r[1]).min(1.0)
        } else {
            0.0
        }
    } else if r[0] < -1e-6 {
        (a / -r[0]).max(-1.0)
    } else {
        0.0
    }
}

fn denormalise_component(n: f32, r: [f32; 2]) -> f32 {
    let n = n.clamp(-1.0, 1.0);
    if n >= 0.0 { n * r[1] } else { -n * r[0] }
}

/// How far the swing ray through `d` reaches inside the raw range box, as a swing radius.
///
/// Every limit range contains zero (`mocap_rig::rig` enforces it for the channels, and the
/// ranges are written about the rest pose), so the box is star-shaped about the origin of the
/// chart and the ray through any point leaves it exactly once. `0` for `d` at the origin,
/// where there is no direction to ask about.
fn box_reach(d: [f32; 2], x: [f32; 2], z: [f32; 2]) -> f32 {
    let r = (d[0] * d[0] + d[1] * d[1]).sqrt();
    if r <= 0.0 {
        return 0.0;
    }
    let mut reach = f32::INFINITY;
    for (c, range) in [(d[0] / r, x), (d[1] / r, z)] {
        if c > 0.0 {
            reach = reach.min(range[1] / c);
        } else if c < 0.0 {
            reach = reach.min(range[0] / c);
        }
    }
    reach
}

/// The factor taking the raw box's swing ray onto the **attainable** one, so that `±1` on a
/// swing axis means the furthest legal coordinate in that direction rather than a raw bound
/// that may not be a rotation at all.
///
/// The legal swing set is the range box intersected with the disc of radius
/// [`limits::MAX_SWING`] — the image of [`Limits::project_components`]. Both sets are
/// star-shaped about the origin, so along a ray the intersection ends at
/// `min(box_reach, MAX_SWING)` and rescaling radially by this factor is a *bijection* from the
/// raw box onto it. That is the whole of the reparameterisation: nothing is clipped, so
/// distinct actions keep distinct targets (`PHY-8`).
fn attainable_scale(d: [f32; 2], x: [f32; 2], z: [f32; 2]) -> f32 {
    let reach = box_reach(d, x, z);
    if reach > limits::MAX_SWING {
        limits::MAX_SWING / reach
    } else {
        1.0
    }
}

/// Swing/twist components of `q` normalised to the **attainable** part of `limits`.
pub fn normalise(limits: &Limits, q: Quat) -> [f32; 3] {
    let mut a = limits::decompose(q);
    // Undo the radial squeeze `denormalise` applies, so that the two are inverses over the
    // whole action box and not only where the box already fits inside the swing disc.
    let s = attainable_scale([a[0], a[1]], limits.x, limits.z);
    a[0] /= s;
    a[1] /= s;
    let r = [limits.x, limits.z, limits.twist];
    std::array::from_fn(|i| normalise_component(a[i], r[i]))
}

/// Inverse of [`normalise`]: the rotation a normalised target stands for. Always decomposes
/// back inside `limits`, so an action outside the joint's range is unrepresentable.
pub fn denormalise(limits: &Limits, n: [f32; 3]) -> Quat {
    let r = [limits.x, limits.z, limits.twist];
    let mut a: [f32; 3] = std::array::from_fn(|i| denormalise_component(n[i], r[i]));
    // Radially onto the attainable set. Shrinking the swing towards zero keeps each component
    // inside its own range, because every range contains zero.
    let s = attainable_scale([a[0], a[1]], limits.x, limits.z);
    a[0] *= s;
    a[1] *= s;
    limits::compose(a)
}

/// One contact between a link and the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// Index into [`Body::links`].
    pub link: usize,
    /// World contact point.
    pub position: Vec3,
    /// World contact normal, pointing out of the obstacle and into the link.
    pub normal: Vec3,
    /// Normal force magnitude, N.
    pub force: f32,
    /// Penetration along the normal, m; zero when the contact is just touching.
    pub depth: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::distance;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    #[test]
    fn pose_round_trips_through_the_state() {
        let body = Body::canonical();
        let mut rng = Lcg(7);
        for _ in 0..20 {
            let p = random_pose(&body.rig, &mut rng, 0.8);
            let back = BodyState::from_pose(&body, &p).to_pose(&body);
            assert!(distance(p.root_position, back.root_position) < 1e-6);
            for (i, j) in body.rig.joints.iter().enumerate() {
                // Compared component-wise, not with `angle_to`: the round trip is a copy and
                // so exact, while `angle_to` of a quaternion with itself has an f32 noise
                // floor near 1e-3 rad and could not show that.
                let (a, b) = (p.rotations[i].0, back.rotations[i].0);
                let d = (0..4).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max);
                assert!(d < 1e-6, "{}", j.name);
            }
        }
    }

    #[test]
    fn the_root_frame_matches_forward_kinematics() {
        let body = Body::canonical();
        let mut rng = Lcg(3);
        let p = random_pose(&body.rig, &mut rng, 0.9);
        let s = BodyState::from_pose(&body, &p);
        let w = s.world(&body);
        assert!(distance(w.heads[0], s.root.translation) < 1e-6);
        assert!(w.rotations[0].angle_to(s.root.rotation) < 1e-6);
    }

    #[test]
    fn a_rest_state_is_finite_and_still() {
        let body = Body::canonical();
        let s = BodyState::rest(&body);
        assert!(s.is_finite());
        assert_eq!(s.time, 0.0);
        assert!(s.joint_velocity.iter().all(|v| *v == [0.0; 3]));
        assert_eq!(s.rotations.len(), body.rig.len());
    }

    #[test]
    fn an_action_round_trips_the_rotations_it_was_built_from() {
        let body = Body::canonical();
        let mut rng = Lcg(5);
        for _ in 0..20 {
            let p = random_pose(&body.rig, &mut rng, 0.8);
            let a = Action::from_pose(&body, &p);
            assert_eq!(a.len(), body.joints.len());
            for (k, j) in body.joints.iter().enumerate() {
                let name = &body.rig.joints[j.joint].name;
                assert!(
                    a.0[k].iter().all(|v| (-1.0..=1.0).contains(v)),
                    "{name}: {:?}",
                    a.0[k]
                );
                // 2e-3 rad, not 1e-6: the residue is `limits::decompose`'s own round trip
                // plus the f32 noise floor of `angle_to` near the identity.
                assert!(
                    a.target(&body, k).angle_to(p.rotations[j.joint]) < 2e-3,
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn every_action_in_the_box_stays_inside_the_hard_limits() {
        let body = Body::canonical();
        let mut rng = Lcg(13);
        for _ in 0..20 {
            let a = Action(
                (0..body.joints.len())
                    .map(|_| {
                        [
                            rng.range(-3.0, 3.0),
                            rng.range(-3.0, 3.0),
                            rng.range(-3.0, 3.0),
                        ]
                    })
                    .collect(),
            );
            for (k, j) in body.joints.iter().enumerate() {
                let hard = body.rig.joints[j.joint].hard;
                // The tolerance is `limits::decompose`'s round-trip error, not slack in the
                // limit: `denormalise` builds the target from in-range components.
                assert!(
                    hard.excess(a.target(&body, k)) < 2e-3,
                    "{}: {}",
                    body.rig.joints[j.joint].name,
                    hard.excess(a.target(&body, k))
                );
            }
        }
    }

    /// `normalise`/`denormalise` are inverses over the **whole** action box, which before
    /// `PHY-8` they were not: `±1` meant the raw limit bound, the shoulders' box corner is at
    /// a swing radius of 192.4° and so not a rotation at all, and the radial squeeze onto the
    /// old `MAX_SWING` threw away which action it had been handed.
    ///
    /// Measured over a 21³ grid of the full box at every one of the 51 actuated joints
    /// (486 081 round trips): worst **0.0672** of the action range before, at `upper_arm_l`
    /// and `upper_arm_r` and nowhere else (2 joints of 51 over 1e-4), **1.73e-6** after. The
    /// residue is `limits::compose`/`decompose`'s own f32 round trip — it is the same 1.73e-6
    /// on `forearm_l`, whose box fits inside the ball, before and after — and not the mapping.
    #[test]
    fn the_action_round_trips_over_every_joints_whole_box() {
        let body = Body::canonical();
        let grid: Vec<f32> = (0..21).map(|i| -1.0 + i as f32 * 0.1).collect();
        let mut worst = 0.0f32;
        let mut worst_shoulder = 0.0f32;
        for j in &body.joints {
            let hard = body.rig.joints[j.joint].hard;
            let name = &body.rig.joints[j.joint].name;
            let shoulder = name == "upper_arm_l" || name == "upper_arm_r";
            for &x in &grid {
                for &z in &grid {
                    for &t in &grid {
                        let n = [x, z, t];
                        let back = normalise(&hard, denormalise(&hard, n));
                        let d = (0..3).map(|i| (back[i] - n[i]).abs()).fold(0.0, f32::max);
                        assert!(d < 1e-4, "{name} {n:?} -> {back:?}");
                        worst = worst.max(d);
                        if shoulder {
                            worst_shoulder = worst_shoulder.max(d);
                        }
                    }
                }
            }
        }
        // The two numbers the SPEC quotes, pinned so they move by failing.
        assert!(worst < 2e-6, "worst over the box {worst}");
        assert!(
            worst_shoulder < 1e-6,
            "worst at the shoulders {worst_shoulder}"
        );
    }

    /// The corners that used to collide: `[1, 1, 0]` and `[0.95, 0.95, 0]` at the shoulder
    /// were the *same* rotation to the last bit (component difference 0e0), because both were
    /// shrunk radially onto one arc. Now they are 7.8e-2 per quaternion component apart, and
    /// the mapping is strictly monotone along that ray: no two actions 0.001 apart on it
    /// decode closer than 1.6e-3 per component.
    #[test]
    fn distinct_actions_decode_to_distinct_targets_at_the_shoulders_corner() {
        let body = Body::canonical();
        for name in ["upper_arm_l", "upper_arm_r"] {
            let hard = body.rig.joints[body.rig.idx(name)].hard;
            let corner = denormalise(&hard, [1.0, 1.0, 0.0]);
            let inside = denormalise(&hard, [0.95, 0.95, 0.0]);
            let d = component_error(corner, inside);
            assert!((d - 0.0785).abs() < 1e-3, "{name}: {d}");
            // Monotone, not merely distinct at one pair: the separation never collapses.
            let mut min_step = f32::INFINITY;
            let mut prev = denormalise(&hard, [0.9, 0.9, 0.0]);
            for i in 1..=100 {
                let t = 0.9 + 0.001 * i as f32;
                let q = denormalise(&hard, [t, t, 0.0]);
                min_step = min_step.min(component_error(prev, q));
                prev = q;
            }
            assert!(min_step > 1e-3, "{name}: {min_step}");
            // And the target is still legal, which is what the policy relies on.
            assert!(hard.excess(corner) < 2e-3, "{name}");
        }
    }

    /// `±1` on a swing axis is the furthest **attainable** coordinate in that direction: the
    /// point where the ray leaves `limits::project_components`' image, the range box
    /// intersected with the swing disc. At the shoulder's corner direction that is
    /// (159.08°, 84.22°) — the figure `mocap-rig`'s SPEC quotes for the same boundary — and
    /// it is a fixed point of `project_components`, which is what makes it attainable rather
    /// than merely nearby.
    #[test]
    fn plus_one_on_a_swing_axis_is_the_furthest_attainable_coordinate() {
        let body = Body::canonical();
        let hard = body.rig.joints[body.rig.idx("upper_arm_l")].hard;
        let a = limits::decompose(denormalise(&hard, [1.0, 1.0, 0.0]));
        let deg = [a[0].to_degrees(), a[1].to_degrees()];
        assert!((deg[0] - 159.08).abs() < 0.1, "{deg:?}");
        assert!((deg[1] - 84.22).abs() < 0.1, "{deg:?}");
        let p = hard.project_components(a);
        let d = (0..3).map(|i| (a[i] - p[i]).abs()).fold(0.0, f32::max);
        assert!(
            d == 0.0,
            "the attainable bound is not fixed by the projection: {d}"
        );
        // A joint whose own box fits inside the ball is not rescaled at all: there `±1` is
        // the raw bound, as it always was.
        let elbow = body.rig.joints[body.rig.idx("forearm_l")].hard;
        let e = limits::decompose(denormalise(&elbow, [1.0, 1.0, 1.0]));
        for (v, r) in e.iter().zip([elbow.x, elbow.z, elbow.twist]) {
            assert!((v - r[1]).abs() < 1e-4, "{e:?}");
        }
    }

    /// One swing limit in the workspace. `state` used to carry its own copy at π − 0.01,
    /// 0.01 rad coarser than `mocap_rig::limits::MAX_SWING` (π − 1e-5); the saturated swing
    /// radius is now the rig's constant, which is 1e-3 beyond anything the old copy could
    /// produce and so would fail if a second one came back.
    #[test]
    fn the_only_swing_limit_is_the_rigs_own() {
        let body = Body::canonical();
        let hard = body.rig.joints[body.rig.idx("upper_arm_l")].hard;
        let a = limits::decompose(denormalise(&hard, [1.0, 1.0, 0.0]));
        let radius = (a[0] * a[0] + a[1] * a[1]).sqrt();
        assert!(
            (radius - mocap_rig::limits::MAX_SWING).abs() < 1e-4,
            "{radius} against {}",
            mocap_rig::limits::MAX_SWING
        );
    }

    /// Largest absolute difference between two quaternions' components, with the sign
    /// ambiguity resolved: `Quat::angle_to` is `2 * acos` of an f32 dot and has a noise floor
    /// near 9e-4 rad, which is coarser than what is being measured here.
    fn component_error(a: Quat, b: Quat) -> f32 {
        let (a, b) = (a.normalized().canonical(), b.normalized().canonical());
        (0..4)
            .map(|i| (a.0[i] - b.0[i]).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn a_zero_action_is_the_rest_rotation() {
        let body = Body::canonical();
        let a = Action::rest(&body);
        for k in 0..body.joints.len() {
            assert!(
                a.target(&body, k).angle_to(Quat::IDENTITY) < 1e-6,
                "{}",
                body.rig.joints[body.joints[k].joint].name
            );
        }
    }

    #[test]
    fn an_action_from_a_state_asks_for_that_state() {
        let body = Body::canonical();
        let s = BodyState::from_pose(&body, &rest_pose(&body.rig));
        assert_eq!(Action::from_state(&body, &s), Action::rest(&body));
    }
}
