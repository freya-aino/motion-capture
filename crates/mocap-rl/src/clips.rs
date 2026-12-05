//! Procedural reference clips: the whole "dataset", and the curriculum stages with it.
//!
//! There are no mocap corpora in this repository, so every clip here is generated from
//! analytic trajectories: a root height curve, a weight-shift curve and a pair of foot
//! trajectories, resolved onto the rig with `mocap_rig::ik::two_bone` and
//! `mocap_rig::solver::WholeBody`. They are enough to exercise the environment, the reward
//! and the training loop end to end, and they are not motion capture. A policy trained on
//! them has learned these curves and nothing else.
//!
//! The four stages double as the curriculum of the SPEC: [`stand`], [`sway`],
//! [`step_in_place`], [`walk`].

use mocap_core::math::{Quat, Vec3};
use mocap_core::pose::Pose;
use mocap_rig::Rig;

/// A reference motion: poses at a fixed rate, with per-frame contact flags.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub name: String,
    pub fps: f32,
    /// One pose per frame, at least one.
    pub frames: Vec<Pose>,
    /// Which of [`crate::obs::CONTACT_BONES`] is planted on each frame.
    pub contacts: Vec<[bool; crate::obs::CONTACTS]>,
    /// Whether the clip is periodic, so frame `len()` is frame `0` again.
    pub periodic: bool,
}

impl Clip {
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Seconds per frame.
    pub fn dt(&self) -> f32 {
        if self.fps > 0.0 {
            1.0 / self.fps
        } else {
            1.0 / 30.0
        }
    }

    /// The pose at frame `i`: wrapped for a periodic clip, clamped to the last frame
    /// otherwise. Panics only on an empty clip, which no constructor here produces.
    pub fn pose(&self, i: usize) -> &Pose {
        &self.frames[self.index(i)]
    }

    /// Which of the stored frames frame `i` resolves to.
    pub fn index(&self, i: usize) -> usize {
        let n = self.frames.len();
        assert!(n > 0, "an empty clip has no frames");
        if self.periodic { i % n } else { i.min(n - 1) }
    }

    /// Contact flags at frame `i`, all clear when the clip carries none.
    pub fn contacts_at(&self, i: usize) -> [bool; crate::obs::CONTACTS] {
        self.contacts
            .get(self.index(i))
            .copied()
            .unwrap_or([false; crate::obs::CONTACTS])
    }

    /// Central-difference angular velocity per rig joint at frame `i`, rad/s.
    ///
    /// The ends use the one-sided difference, so a non-periodic clip's first and last frames
    /// are not given a velocity that reaches outside it.
    pub fn joint_velocity(&self, i: usize) -> Vec<Vec3> {
        let dt = self.dt();
        let (a, b, span) = self.window(i);
        let (prev, next) = (&self.frames[a], &self.frames[b]);
        let n = prev.rotations.len().max(next.rotations.len());
        (0..n)
            .map(|j| {
                let p = prev.rotations.get(j).copied().unwrap_or(Quat::IDENTITY);
                let q = next.rotations.get(j).copied().unwrap_or(Quat::IDENTITY);
                let d = (q * p.inverse())
                    .normalized()
                    .canonical()
                    .to_rotation_vector();
                mocap_core::math::scale(d, 1.0 / (span as f32 * dt))
            })
            .collect()
    }

    /// Central-difference root linear velocity at frame `i`, m/s.
    pub fn root_velocity(&self, i: usize) -> Vec3 {
        let (a, b, span) = self.window(i);
        let d = mocap_core::math::sub(self.frames[b].root_position, self.frames[a].root_position);
        mocap_core::math::scale(d, 1.0 / (span as f32 * self.dt()))
    }

    /// `(previous frame, next frame, frames between them)` for a central difference at `i`.
    fn window(&self, i: usize) -> (usize, usize, usize) {
        let n = self.frames.len();
        let i = self.index(i);
        if n == 1 {
            return (0, 0, 1);
        }
        if self.periodic {
            ((i + n - 1) % n, (i + 1) % n, 2)
        } else if i == 0 {
            (0, 1, 1)
        } else if i + 1 == n {
            (n - 2, n - 1, 1)
        } else {
            (i - 1, i + 1, 2)
        }
    }
}

/// A clip of `frames` identical rest poses with both feet planted: the first curriculum
/// stage, and the only one the training test uses.
pub fn stand(rig: &Rig, frames: usize) -> Clip {
    let pose = grounded_rest(rig);
    let frames = frames.max(1);
    Clip {
        name: "stand".into(),
        fps: 30.0,
        frames: vec![pose; frames],
        contacts: vec![[true; crate::obs::CONTACTS]; frames],
        periodic: true,
    }
}

/// The rest pose, lifted so that the lowest point of the body sits on `y = 0`.
pub fn grounded_rest(rig: &Rig) -> Pose {
    let mut p = mocap_rig::kinematics::rest_pose(rig);
    ground(rig, &mut p);
    p
}

/// Raises or lowers `p`'s root so that the lowest joint head or tail sits on `y = 0`.
///
/// Every clip here does this per frame. A reference whose root height ignores what the legs
/// are doing is not a motion a body on a floor could have, and a policy judged against one is
/// charged for the gap between the clip and the ground rather than for its own tracking.
pub fn ground(rig: &Rig, p: &mut Pose) {
    let w = mocap_rig::fk(rig, p);
    let mut floor = f32::INFINITY;
    for j in 0..rig.len() {
        floor = floor.min(w.heads[j][1]).min(w.tail(rig, j)[1]);
    }
    if floor.is_finite() {
        p.root_position[1] -= floor;
    }
}

/// Raises or lowers `p`'s root so the lowest point of `body`'s **collision spheres** sits on
/// `y = 0`.
///
/// Not the same thing as [`ground`], and the difference is not small. [`ground`] puts the
/// lowest joint head or tail on the floor, because a clip generator only has a rig. A
/// physics body stands on its collision shapes, and those do not reach as low as the lowest
/// joint: measured on the canonical body, a rig-grounded rest pose has its lowest collision
/// sphere 6.2 cm *above* the plane, so the body that pose describes is 6.2 cm underground. A
/// policy tracking such a clip is charged for the gap on every frame, which is why
/// [`crate::env::TrackingEnvConfig::ground_clip_to_body`] re-grounds a clip by default.
pub fn ground_to_body(body: &mocap_physics::Body, p: &mut Pose) {
    let w = mocap_rig::fk(&body.rig, p);
    let floor = body
        .contact_spheres(&w)
        .into_iter()
        .map(|(_, c, r)| c[1] - r)
        .fold(f32::INFINITY, f32::min);
    if floor.is_finite() {
        p.root_position[1] -= floor;
    }
}

impl Clip {
    /// Re-grounds every frame to `body` with [`ground_to_body`].
    pub fn ground_to_body(&mut self, body: &mocap_physics::Body) {
        for f in &mut self.frames {
            ground_to_body(body, f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_standing_clip_is_periodic_still_and_planted() {
        let rig = Rig::canonical();
        let c = stand(&rig, 10);
        assert_eq!(c.len(), 10);
        assert!(c.periodic);
        assert_eq!(c.pose(0), c.pose(10), "a periodic clip wraps");
        assert!(c.contacts_at(3).iter().all(|f| *f));
        assert_eq!(c.root_velocity(4), [0.0; 3]);
        assert!(c.joint_velocity(4).iter().all(|v| *v == [0.0; 3]));
    }

    #[test]
    fn the_grounded_rest_pose_stands_on_the_ground_plane() {
        let rig = Rig::canonical();
        let p = grounded_rest(&rig);
        let w = mocap_rig::fk(&rig, &p);
        let mut floor = f32::INFINITY;
        for j in 0..rig.len() {
            floor = floor.min(w.heads[j][1]).min(w.tail(&rig, j)[1]);
        }
        assert!(floor.abs() < 1e-5, "{floor}");
    }

    #[test]
    fn grounding_to_the_body_is_six_centimetres_off_grounding_to_the_rig() {
        let body = mocap_physics::Body::canonical();
        let rig_grounded = grounded_rest(&body.rig);
        let lowest = |p: &Pose| {
            let w = mocap_rig::fk(&body.rig, p);
            body.contact_spheres(&w)
                .into_iter()
                .map(|(_, c, r)| c[1] - r)
                .fold(f32::INFINITY, f32::min)
        };
        // A rig-grounded pose puts the lowest *joint* on the plane, and the collision
        // spheres end up well above it: the body it describes stands 6.2 cm underground.
        let before = lowest(&rig_grounded);
        assert!(before < -0.05, "{before}");

        let mut body_grounded = rig_grounded.clone();
        ground_to_body(&body, &mut body_grounded);
        let after = lowest(&body_grounded);
        assert!(after.abs() < 1e-5, "{after}");
        let lift = body_grounded.root_position[1] - rig_grounded.root_position[1];
        assert!(
            (lift + before).abs() < 1e-5,
            "the lift is exactly the gap: {lift}"
        );
    }

    #[test]
    fn a_non_periodic_clips_ends_use_the_one_sided_difference() {
        let rig = Rig::canonical();
        let mut c = stand(&rig, 4);
        c.periodic = false;
        for (i, f) in c.frames.iter_mut().enumerate() {
            f.root_position[0] = i as f32 * 0.1;
        }
        let dt = c.dt();
        // Ends: one frame of travel over one frame of time.
        assert!((c.root_velocity(0)[0] - 0.1 / dt).abs() < 1e-3);
        assert!((c.root_velocity(3)[0] - 0.1 / dt).abs() < 1e-3);
        // Middle: two frames of travel over two frames of time, the same speed.
        assert!((c.root_velocity(1)[0] - 0.1 / dt).abs() < 1e-3);
    }
}
