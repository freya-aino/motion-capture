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

use mocap_core::math::{Quat, Vec3, add, cross, scale};
use mocap_core::pose::Pose;
use mocap_rig::Rig;
use mocap_rig::ik::{set_world_rotation, two_bone};
use mocap_rig::kinematics::{WorldPose, fk_into};
use mocap_rig::solver::{Point, Prior, SolveOptions, Task, WholeBody};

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

/// Frames in one full gait cycle (two steps): 1.2 s at [`FPS`], a comfortable cadence.
pub const CYCLE_FRAMES: usize = 36;

/// Frame rate every clip here is generated at.
pub const FPS: f32 = 30.0;

/// Peak height of a swing foot above its planted height, metres.
const SWING_LIFT: f32 = 0.06;

/// How far the hands swing along the heading, metres.
const ARM_SWING: f32 = 0.12;

/// How far the pelvis sits below its rest height while stepping, metres. A little slack in
/// the legs, so a swing foot's ankle stays inside the leg's reach.
const CROUCH: f32 = 0.04;

/// Largest half-stride [`walk`] resolves before `two_bone` has to shorten the reach, metres.
///
/// The canonical rig's leg is about 0.87 m and its hip sits about 0.81 m above the ankle, so
/// an ankle much more than a quarter of a metre fore or aft of the hip is out of reach. Above
/// the speed that implies — about 0.42 m/s at [`CYCLE_FRAMES`] — the clip is still produced
/// and every pose is still legal, but it is no longer a faithful walk: the IK shortens the
/// reach, and the foot does not arrive where the trajectory asked.
pub const MAX_HALF_STRIDE: f32 = 0.25;

/// One leg's rig joints.
struct Leg {
    thigh: usize,
    shin: usize,
    foot: usize,
}

impl Leg {
    fn of(rig: &Rig, suffix: &str) -> Leg {
        Leg {
            thigh: rig.idx(&format!("thigh{suffix}")),
            shin: rig.idx(&format!("shin{suffix}")),
            foot: rig.idx(&format!("foot{suffix}")),
        }
    }
}

/// Smooth 0-to-1 ramp with zero slope at both ends, so a swing foot touches down with no
/// horizontal speed and the frame it is planted on does not slide.
fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Where one foot is along the heading, how high it is, and whether it is planted, at phase
/// `t` of the cycle.
///
/// `offset` is the phase this leg leads by: 0 for the left, 0.5 for the right. A leg is
/// planted through the first half of its own phase and swings through the second.
fn foot_phase(t: f32, offset: f32, stride: f32) -> (f32, f32, bool) {
    let local = (t - offset).rem_euclid(1.0);
    // Strides this leg has already finished, counted in its own phase, so the two legs stay
    // a half cycle apart without either of them jumping at a cycle boundary.
    let done = (t - offset).div_euclid(1.0) * stride;
    if local < 0.5 {
        (done, 0.0, true)
    } else {
        let u = (local - 0.5) * 2.0;
        (
            done + stride * smoothstep(u),
            SWING_LIFT * (std::f32::consts::PI * u).sin(),
            false,
        )
    }
}

/// The common gait builder: analytic root and ankle trajectories resolved with
/// [`mocap_rig::ik::two_bone`] for the legs and [`mocap_rig::solver::WholeBody`] for the arms.
///
/// `stride` is how far each foot — and the body — advances per cycle, `sway_amplitude` the
/// lateral swing of the pelvis, `crouch` how far the pelvis sits below its rest height.
fn gait(
    rig: &Rig,
    name: &str,
    cycles: usize,
    stride: f32,
    sway_amplitude: f32,
    crouch: f32,
) -> Clip {
    let cycles = cycles.max(1);
    let frames = cycles * CYCLE_FRAMES;
    let base = grounded_rest(rig);
    let w0 = mocap_rig::fk(rig, &base);
    let forward = mocap_rig::kinematics::heading(rig, &w0);
    let lateral = cross([0.0, 1.0, 0.0], forward);
    let left = Leg::of(rig, "_l");
    let right = Leg::of(rig, "_r");
    let hand_l = rig.idx("hand_l");
    let hand_r = rig.idx("hand_r");
    let rest_foot_world = [w0.rotations[left.foot], w0.rotations[right.foot]];

    let mut solver = WholeBody::new(rig);
    let opts = SolveOptions {
        // The root is analytic here, so the solver must not wander off with it.
        root_prior_weight: 1.0e3,
        // `live()` rather than `transfer()`: four iterations already place a hand task to
        // well under a millimetre here, and twelve made generating the clips three times as
        // slow for no measurable difference.
        ..SolveOptions::live()
    };

    let mut poses = Vec::with_capacity(frames);
    let mut contacts = Vec::with_capacity(frames);
    let mut w = WorldPose::new(rig.len());
    for i in 0..frames {
        let t = (i % CYCLE_FRAMES) as f32 / CYCLE_FRAMES as f32;
        let cycle = (i / CYCLE_FRAMES) as f32;
        let (along_l, lift_l, planted_l) = foot_phase(t, 0.0, stride);
        let (along_r, lift_r, planted_r) = foot_phase(t, 0.5, stride);
        // Centred between the feet: the mean foot position runs from a half stride behind
        // this cycle's origin to a half stride ahead of it, so the hip sits over neither.
        let root_along = (cycle + t - 0.5) * stride;
        let sway = sway_amplitude * (std::f32::consts::TAU * t).sin();

        let mut p = base.clone();
        p.root_position = add(
            add(base.root_position, scale(forward, root_along)),
            scale(lateral, sway),
        );
        p.root_position[1] -= crouch;
        let root_position = p.root_position;

        // Arms first: the solver may touch any chain, and the legs are placed after it.
        let swing = (std::f32::consts::TAU * t).sin() * ARM_SWING;
        let hand_target = |j: usize, offset: f32| {
            add(
                add(w0.heads[j], scale(forward, root_along + offset)),
                scale(lateral, sway),
            )
        };
        let tasks = [
            Task::position(hand_l, Point::Head, hand_target(hand_l, -swing), 1.0),
            Task::position(hand_r, Point::Head, hand_target(hand_r, swing), 1.0),
        ];
        let prior_pose = p.clone();
        let prior = Prior {
            pose: &prior_pose,
            confidence: &[],
        };
        solver.solve(rig, &mut p, &tasks, Some(&prior), &opts);
        // The solver carries the root translation as an unknown; here the trajectory owns it.
        p.root_position = root_position;

        fk_into(rig, &p, &mut w);
        for (leg, along, lift, rest_world) in [
            (&left, along_l, lift_l, rest_foot_world[0]),
            (&right, along_r, lift_r, rest_foot_world[1]),
        ] {
            let target = add(
                add(w0.heads[leg.foot], scale(forward, cycle * stride + along)),
                [0.0, lift, 0.0],
            );
            let pole = add(w.heads[leg.thigh], scale(forward, 0.5));
            two_bone(
                rig,
                &mut p,
                &mut w,
                leg.thigh,
                leg.shin,
                target,
                Some(pole),
                1.0,
            );
            // Level the foot. `set_world_rotation` clamps into the hard limits and refreshes
            // FK, so a planted foot's whole bone frame — ankle position and orientation — is
            // identical from one planted frame to the next, which is what makes the skate on
            // a planted frame exactly zero rather than merely small.
            set_world_rotation(rig, &mut p, &mut w, leg.foot, rest_world, 1.0);
        }

        for (j, q) in p.rotations.iter_mut().enumerate() {
            *q = rig.joints[j].hard.clamp(*q);
        }
        poses.push(p);
        contacts.push([planted_l, planted_l, planted_r, planted_r]);
    }

    Clip {
        name: name.into(),
        fps: FPS,
        frames: poses,
        contacts,
        // Only a clip that stays put repeats: a walk's last frame is a stride downrange.
        periodic: stride == 0.0,
    }
}

/// Weight shifting from side to side with both feet planted: the second curriculum stage.
pub fn sway(rig: &Rig, cycles: usize) -> Clip {
    let mut clip = gait(rig, "sway", cycles, 0.0, 0.04, 0.0);
    clip.contacts
        .iter_mut()
        .for_each(|c| *c = [true; crate::obs::CONTACTS]);
    clip
}

/// Stepping without going anywhere: the third curriculum stage, and the first clip whose
/// contacts alternate.
pub fn step_in_place(rig: &Rig, cycles: usize) -> Clip {
    gait(rig, "step_in_place", cycles, 0.0, 0.03, CROUCH)
}

/// Walking forward at `speed` metres per second: the fourth curriculum stage.
///
/// One cycle is [`CYCLE_FRAMES`] frames, so each foot advances `speed * CYCLE_FRAMES / FPS`
/// per cycle and the half-stride is half of that. Past [`MAX_HALF_STRIDE`] the ankle leaves
/// the leg's reach and the clip stops being a faithful walk; see that constant.
pub fn walk(rig: &Rig, cycles: usize, speed: f32) -> Clip {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    let stride = speed * CYCLE_FRAMES as f32 / FPS;
    gait(rig, "walk", cycles, stride, 0.02, CROUCH)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every generator, on the body's own rig so the physics tests can reuse them.
    fn all(rig: &Rig) -> Vec<Clip> {
        vec![
            stand(rig, CYCLE_FRAMES),
            sway(rig, 1),
            step_in_place(rig, 1),
            walk(rig, 1, 0.4),
        ]
    }

    #[test]
    fn every_pose_of_every_clip_is_inside_the_hard_limits() {
        let rig = Rig::canonical();
        for c in all(&rig) {
            for (i, f) in c.frames.iter().enumerate() {
                for (j, q) in f.rotations.iter().enumerate() {
                    let excess = rig.joints[j].hard.excess(*q);
                    assert!(
                        excess < 1e-3,
                        "{} frame {i} {}: excess {excess}",
                        c.name,
                        rig.joints[j].name
                    );
                }
            }
        }
    }

    #[test]
    fn no_joint_of_any_clip_goes_below_the_ground_plane() {
        let rig = Rig::canonical();
        for c in all(&rig) {
            let mut lowest = f32::INFINITY;
            for f in &c.frames {
                let w = mocap_rig::fk(&rig, f);
                for j in 0..rig.len() {
                    lowest = lowest.min(w.heads[j][1]).min(w.tail(&rig, j)[1]);
                }
            }
            assert!(lowest > -1e-4, "{} reaches {lowest}", c.name);
        }
    }

    #[test]
    fn every_clip_is_deterministic() {
        let rig = Rig::canonical();
        assert_eq!(all(&rig), all(&rig));
    }

    #[test]
    fn walk_and_step_in_place_alternate_their_foot_contacts_periodically() {
        let rig = Rig::canonical();
        for c in [step_in_place(&rig, 2), walk(&rig, 2, 0.4)] {
            // Exactly one foot is planted at any time, and never neither.
            for i in 0..c.len() {
                let f = c.contacts_at(i);
                assert_ne!(f[0], f[2], "{} frame {i}: {f:?}", c.name);
                assert_eq!(f[0], f[1], "a foot and its toe are planted together");
                assert_eq!(f[2], f[3]);
            }
            // And the pattern repeats with the cycle.
            for i in 0..c.len() - CYCLE_FRAMES {
                assert_eq!(
                    c.contacts_at(i),
                    c.contacts_at(i + CYCLE_FRAMES),
                    "{}",
                    c.name
                );
            }
            // Each foot is planted for half of each cycle.
            let planted = (0..CYCLE_FRAMES).filter(|i| c.contacts_at(*i)[0]).count();
            assert_eq!(planted, CYCLE_FRAMES / 2, "{}", c.name);
        }
    }

    #[test]
    fn a_swaying_clip_keeps_both_feet_planted_and_repeats() {
        let rig = Rig::canonical();
        let c = sway(&rig, 1);
        assert!(c.periodic);
        assert!(c.contacts.iter().all(|f| f.iter().all(|p| *p)));
        assert_eq!(c.pose(0), c.pose(CYCLE_FRAMES), "a periodic clip wraps");
    }

    #[test]
    fn walking_advances_one_stride_per_cycle_and_does_not_repeat() {
        let rig = Rig::canonical();
        let speed = 0.4f32;
        let c = walk(&rig, 2, speed);
        assert!(!c.periodic);
        let stride = speed * CYCLE_FRAMES as f32 / FPS;
        assert!(stride / 2.0 <= MAX_HALF_STRIDE, "{stride}");
        let travelled = mocap_core::math::distance(
            c.frames[0].root_position,
            c.frames[CYCLE_FRAMES].root_position,
        );
        assert!((travelled - stride).abs() < 1e-3, "{travelled} vs {stride}");
    }

    /// A planted foot must not slide. Measured with the physics crate's own
    /// `foot_skate` over contacts synthesised from the pose, so this is the same number the
    /// evaluation harness reports.
    #[test]
    fn a_planted_foot_of_a_walk_does_not_skate() {
        let body = mocap_physics::Body::canonical();
        let clip = walk(&body.rig, 2, 0.4);
        let links = crate::obs::contact_links(&body);
        let mut worst = 0.0f32;
        for i in 1..clip.len() {
            let before = mocap_physics::BodyState::from_pose(&body, clip.pose(i - 1));
            let now = mocap_physics::BodyState::from_pose(&body, clip.pose(i));
            for (k, link) in links.iter().enumerate() {
                // Only a foot planted on *both* frames is one that should not have moved.
                if !(clip.contacts_at(i - 1)[k] && clip.contacts_at(i)[k]) {
                    continue;
                }
                let link = link.expect("every contact bone is a link");
                let contacts = mocap_physics::metrics::ground_contacts(&body, &now, link, 400.0);
                worst = worst.max(mocap_physics::foot_skate(&body, &before, &now, &contacts));
            }
        }
        // Measured: 6.6e-7 m, which is f32 rounding in the local-to-world round trip and
        // not motion. A planted foot's ankle target and world rotation are both held fixed,
        // so its bone frame is the same between planted frames; 10 micrometres is the
        // threshold, and anything a policy or a generator actually slides is orders above it.
        assert!(worst < 1e-5, "worst planted-frame skate {worst}");
    }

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
