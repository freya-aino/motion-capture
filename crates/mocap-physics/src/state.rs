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
/// `±1` (the limit), and linear in between; [`limits::compose`] turns it back into a rotation.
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

/// Swing/twist components of `q` normalised to `limits`.
pub fn normalise(limits: &Limits, q: Quat) -> [f32; 3] {
    let a = limits::decompose(q);
    let r = [limits.x, limits.z, limits.twist];
    std::array::from_fn(|i| normalise_component(a[i], r[i]))
}

/// Largest swing [`limits::compose`] and [`limits::decompose`] still invert: beyond a rotation
/// vector of π the swing wraps to the opposite sign, so a target there would decode as a
/// *different* rotation, outside the joint's limits. Some limit boxes (the shoulder, say) have
/// corners past it; a target aimed at one is pulled back along the swing direction.
pub const MAX_SWING: f32 = std::f32::consts::PI - 0.01;

/// Inverse of [`normalise`]: the rotation a normalised target stands for. Always decomposes
/// back inside `limits`, so an action outside the joint's range is unrepresentable.
pub fn denormalise(limits: &Limits, n: [f32; 3]) -> Quat {
    let r = [limits.x, limits.z, limits.twist];
    let mut a: [f32; 3] = std::array::from_fn(|i| denormalise_component(n[i], r[i]));
    // Shrinking the swing towards zero keeps each component inside its own range, because
    // every range contains zero (mocap_rig::rig enforces that for the channels and the
    // limits are symmetric about the rest pose).
    let swing = (a[0] * a[0] + a[1] * a[1]).sqrt();
    if swing > MAX_SWING {
        let s = MAX_SWING / swing;
        a[0] *= s;
        a[1] *= s;
    }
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
