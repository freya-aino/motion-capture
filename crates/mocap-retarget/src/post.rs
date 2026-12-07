//! Animation post-processing (SPEC.md, "Animation post-processing").
//!
//! This runs on the **Canonical Rig**, after physics alignment and before retarget-out, so it
//! is done once for a take rather than once per character. In order:
//!
//! 1. **Re-apply IK** to the physically aligned pose: foot locks, remaining skate and hand
//!    contacts, as strict tasks on the canonical rig's own system-bone effectors. A contact
//!    that was already down last frame is pinned to where it was *then*, which is what takes
//!    the residual skate out rather than merely measuring it.
//! 2. **Temporal cleanup**: residual jitter (exponential smoothing against the previous
//!    processed frame), pops (a slew-rate limit on each joint), joint-limit hits (clamped to
//!    the canonical rig's limits), and the ground and self-penetration *checks*, which are
//!    recorded in [`PostReport`] rather than corrected - correcting them is stage 6's job, on
//!    the character, where the proportions that caused them live. Being measurement only, they
//!    are the one part a caller can switch off without changing the output
//!    ([`PostOptions::checks`]), which is what a Live session does.
//! 3. **Deformation channels** from physical signals and the style temperature `s`: axial
//!    stretch and squash from root velocity and acceleration, impact squash from a contact
//!    landing, the smear vector (`mocap_rig::deformation::smear_from_velocity`), and
//!    overlap/follow-through as spring-damper offsets (`deformation::OverlapState`).
//!
//! Every step is skippable by its own option and each is the identity when switched off, so
//! the whole pass is a no-op at its zero settings. The one that must be exact is the style
//! temperature: at `s = 0` the channels are *exactly* zero and the rotations and root are
//! bitwise untouched, which `mocap_rig::deformation`'s all-channels-zero invariant then carries
//! through to the bone scales.
//!
//! # The style temperature is per call, not per construction
//!
//! `s` is an argument of [`Post::process`] rather than a field of [`PostOptions`] (`DMN-11`).
//! A bake sets it once for a take, but a *session* changes it per frame over the protocol's
//! `Style` message, and a pass whose temperature was fixed when it was built could only write
//! deformation channels at the `s` it happened to be constructed with — which is why the
//! daemon could not run this pass at all until the temperature moved here. Nothing else about
//! the pass depends on `s`: steps 1 and 2 are the same at every temperature, so the IK
//! re-application and the temporal cleanup are not a function of it and the whole state the
//! pass carries stays comparable from frame to frame however `s` moves.

use crate::collision;
use mocap_core::math::{Vec3, add, length, scale, sub};
use mocap_core::pose::{Contact, Pose, PoseFrame};
use mocap_physics::state::ContactPoint;
use mocap_physics::{Body, BodyState};
use mocap_rig::deformation::{self, OverlapState};
use mocap_rig::kinematics::fk;
use mocap_rig::rig::{ChannelKind, Rig};
use mocap_rig::solver::{Prior, SolveOptions, SolveReport, Task, WholeBody};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct PostOptions {
    pub ground_y: f32,
    /// Frame step used when the timestamps do not give one (seconds).
    pub dt: f32,
    /// Smoothing gain towards the previous processed frame, in `[0, 1)`; 0 is off.
    pub jitter: f32,
    /// Largest rotation step allowed in one frame, in radians; 0 is off.
    pub pop: f32,
    /// Clamp to the canonical rig's limits (hard, and soft when [`PostOptions::soft`]).
    pub clamp_limits: bool,
    /// Measure ground and self-penetration into [`PostReport`]. On by default.
    ///
    /// These two are the only steps that *report* rather than change the pose, and the
    /// self-penetration measure walks every collidable sphere pair of the body per frame, so a
    /// caller that reads neither number can switch them off and the output is bitwise the same
    /// (asserted below). A Live session is that caller (`DMN-11`).
    pub checks: bool,
    pub soft: bool,
    /// Pin a contact that was already down to where it was, rather than where this frame says.
    pub lock_contacts: bool,
    /// Run step 1 at all: the contact re-lock and the strict IK re-solve. On by default.
    ///
    /// Off, the contacts pass through as they arrived and no rotation is written by step 1; the
    /// skate is still *measured*, so a caller can see what it is not correcting. It is the
    /// expensive step by a wide margin — one `solver::WholeBody` solve per frame on every frame
    /// that carries a contact — and `DMN-11` measured it at **415 ms per frame** in a debug
    /// build against **1.2 ms** for the whole of the rest of a daemon mapper, which is why a
    /// Live session switches it off.
    pub reapply_ik: bool,
    /// Axial stretch per unit of vertical acceleration, in `1 / (m/s^2)`.
    pub stretch_gain: f32,
    /// Smear vector per unit of root velocity, in `1 / (m/s)`.
    pub smear_gain: f32,
    /// Overlap (follow-through) amount; 0 is off.
    pub overlap: f32,
    pub solve: SolveOptions,
}

impl Default for PostOptions {
    fn default() -> PostOptions {
        PostOptions {
            ground_y: 0.0,
            dt: 1.0 / 60.0,
            jitter: 0.25,
            pop: 0.35,
            clamp_limits: true,
            checks: true,
            soft: false,
            lock_contacts: true,
            reapply_ik: true,
            stretch_gain: 0.01,
            smear_gain: 0.05,
            overlap: 1.0,
            solve: SolveOptions::transfer(),
        }
    }
}

/// Transfer mode: the converging IK re-solve and the full cleanup.
pub fn transfer_options() -> PostOptions {
    PostOptions::default()
}

/// Live mode: causal, at the smaller iteration budget, and at a lighter smoothing gain
/// (0.1 rather than 0.25 — less lag, not none).
pub fn live_options() -> PostOptions {
    PostOptions {
        jitter: 0.1,
        solve: SolveOptions::live(),
        ..PostOptions::default()
    }
}

/// Everything the pass measured on the frame it last processed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PostReport {
    /// Worst contact slide against the previous frame, before and after the IK re-solve.
    pub skate_before: f32,
    pub skate: f32,
    /// Largest angle the smoothing moved any joint, in radians.
    pub jitter_removed: f32,
    /// Joints whose step the pop limiter had to shorten.
    pub pops: usize,
    /// Joints the limit clamp had to move.
    pub limit_hits: usize,
    pub ground_penetration: f32,
    pub self_penetration: f32,
    pub solve: SolveReport,
}

/// The post-processing pass, with the state the causal steps need (previous frame, contact
/// locks, overlap springs). One per performer; [`Post::reset`] starts a new take.
pub struct Post {
    rig: Rig,
    opts: PostOptions,
    solver: WholeBody,
    body: Body,
    pairs: Vec<(usize, usize)>,
    overlap: OverlapState,
    previous: Option<PoseFrame>,
    /// Root velocity of the previous frame, for the acceleration the axial channels ride on.
    velocity: Vec3,
    /// Where each contact that is currently down was first planted.
    locks: BTreeMap<String, Vec3>,
    report: PostReport,
}

impl Post {
    pub fn new(rig: Rig, opts: PostOptions) -> Post {
        let solver = WholeBody::new(&rig);
        let body = collision::source_body(&rig);
        let pairs = collision::collidable_pairs(&body);
        Post {
            rig,
            opts,
            solver,
            body,
            pairs,
            overlap: OverlapState::default(),
            previous: None,
            velocity: [0.0; 3],
            locks: BTreeMap::new(),
            report: PostReport::default(),
        }
    }

    pub fn transfer(rig: Rig) -> Post {
        Post::new(rig, transfer_options())
    }

    pub fn live(rig: Rig) -> Post {
        Post::new(rig, live_options())
    }

    pub fn options(&self) -> &PostOptions {
        &self.opts
    }

    pub fn report(&self) -> &PostReport {
        &self.report
    }

    /// The collision stand-in the penetration checks measure against.
    pub fn body(&self) -> &Body {
        &self.body
    }

    /// Forget the take: no previous frame, no locks, no overlap momentum.
    pub fn reset(&mut self) {
        self.previous = None;
        self.velocity = [0.0; 3];
        self.locks.clear();
        self.overlap = OverlapState::default();
        self.report = PostReport::default();
    }

    /// Post-process one frame of Canonical Motion at style temperature `style`.
    ///
    /// `style` is per call: see this module's note. At `style = 0` step 3 is exactly off and
    /// steps 1 and 2 run unchanged, so the pass is the *unstyled* post-processed frame rather
    /// than a no-op.
    pub fn process(&mut self, f: &PoseFrame, style: f32) -> PoseFrame {
        let dt = self
            .previous
            .as_ref()
            .map(|p| (f.timestamp - p.timestamp) as f32)
            .filter(|d| *d > 1e-6)
            .unwrap_or(self.opts.dt);
        let mut out = f.clone();
        let mut report = PostReport::default();

        // 1. Re-apply IK: foot locks, remaining skate, hand contacts.
        if self.opts.reapply_ik {
            self.relock(&mut out);
        }
        let points = contact_points(&self.rig, &self.body, &out.contacts);
        if let Some(prev) = &self.previous {
            report.skate_before = skate(&self.body, &prev.pose, &out.pose, &points);
        }
        if self.opts.reapply_ik {
            report.solve = self.reapply_ik(&out.contacts.clone(), &mut out.pose);
        }

        // 2. Temporal cleanup.
        if let Some(prev) = self.previous.clone() {
            report.jitter_removed = smooth(&prev.pose, &mut out.pose, self.opts.jitter);
            report.pops = limit_steps(&prev.pose, &mut out.pose, self.opts.pop);
            report.skate = skate(&self.body, &prev.pose, &out.pose, &points);
        }
        if self.opts.clamp_limits {
            report.limit_hits = clamp_limits(&self.rig, self.opts.soft, &mut out.pose);
        }
        if self.opts.checks {
            report.ground_penetration =
                collision::ground_penetration(&self.body, &out.pose, self.opts.ground_y);
            report.self_penetration =
                collision::self_penetration(&self.body, &out.pose, &self.pairs);
        }

        // 3. Deformation channels, including overlap as spring-damper offsets.
        let velocity = self.previous.as_ref().map_or([0.0; 3], |p| {
            scale(sub(out.pose.root_position, p.pose.root_position), 1.0 / dt)
        });
        self.deform(&mut out.pose, velocity, dt, style);
        self.velocity = velocity;

        self.report = report;
        self.previous = Some(out.clone());
        out
    }

    /// Replace each contact position with the point it was first planted at, and forget the
    /// locks of the contacts that have lifted.
    fn relock(&mut self, out: &mut PoseFrame) {
        if !self.opts.lock_contacts {
            self.locks.clear();
            return;
        }
        let down: Vec<String> = out.contacts.iter().map(|c| c.effector.clone()).collect();
        self.locks.retain(|k, _| down.contains(k));
        for c in out.contacts.iter_mut() {
            match self.locks.get(&c.effector) {
                Some(p) => c.position = *p,
                None => {
                    self.locks.insert(c.effector.clone(), c.position);
                }
            }
        }
    }

    /// Strict IK on the canonical rig's effectors, with the incoming pose as warm start and
    /// prior. No contacts means nothing to re-apply, so the pose is left untouched.
    fn reapply_ik(&mut self, contacts: &[Contact], pose: &mut Pose) -> SolveReport {
        let mut tasks = Vec::with_capacity(contacts.len());
        for c in contacts {
            if let Some((j, point)) = crate::effectors::source_point(&self.rig, &c.effector) {
                tasks.push(Task::contact(j, point, c.position));
            }
        }
        if tasks.is_empty() {
            return SolveReport::default();
        }
        let prior = pose.clone();
        self.solver.solve(
            &self.rig,
            pose,
            &tasks,
            Some(&Prior {
                pose: &prior,
                confidence: &[],
            }),
            &self.opts.solve,
        )
    }

    /// The style-dependent deformation channels (SPEC.md, "Squash and stretch").
    ///
    /// At `s = 0` the incoming channels are scaled to exactly zero and nothing else is
    /// touched: no channel is added, no rotation is written, and the overlap springs are left
    /// to integrate without applying themselves.
    fn deform(&mut self, pose: &mut Pose, velocity: Vec3, dt: f32, style: f32) {
        let s = style.clamp(0.0, 1.0);
        if s == 0.0 {
            deformation::scale_channels(pose, 0.0);
            self.overlap.step(&self.rig, pose, dt, 0.0);
            return;
        }
        // Vertical acceleration drives the axial channels: pushing up squashes the legs and
        // torso, falling stretches them. Volume preservation is the channel's own business
        // (`mocap_rig::deformation::bone_scales`).
        let accel = (velocity[1] - self.velocity[1]) / dt.max(1e-6);
        let axial = -accel * self.opts.stretch_gain;
        for c in &self.rig.channels {
            let v = match c.kind {
                ChannelKind::Axial if c.name.starts_with("stretch_leg") => axial,
                ChannelKind::Axial if c.name == "stretch_torso" => 0.5 * axial,
                ChannelKind::Shape if c.name == "body_squash" => (-axial).max(0.0),
                ChannelKind::Shape if c.name == "body_stretch" => axial.max(0.0),
                _ => continue,
            };
            if v != 0.0 {
                pose.channels.insert(c.name.clone(), v);
            }
        }
        let speed = length(velocity);
        if speed > 1e-6 {
            for (name, v) in
                deformation::smear_from_velocity(&self.rig, velocity, self.opts.smear_gain)
            {
                if v != 0.0 {
                    pose.channels.insert(name, v);
                }
            }
        }
        deformation::scale_channels(pose, s);
        deformation::clamp_channels(&self.rig, pose);
        deformation::apply_spine_curve(&self.rig, pose);
        self.overlap
            .step(&self.rig, pose, dt, s * self.opts.overlap);
    }
}

/// Exponential smoothing of `cur` towards `prev`; returns the largest angle it moved.
///
/// `gain` 0 is off and returns with `cur` bitwise untouched.
pub fn smooth(prev: &Pose, cur: &mut Pose, gain: f32) -> f32 {
    let g = gain.clamp(0.0, 1.0);
    if g == 0.0 || prev.rotations.len() != cur.rotations.len() {
        return 0.0;
    }
    let mut worst = 0.0f32;
    for i in 0..cur.rotations.len() {
        let q = cur.rotations[i].slerp(prev.rotations[i], g);
        worst = worst.max(q.angle_to(cur.rotations[i]));
        cur.rotations[i] = q;
    }
    cur.root_position = mocap_core::math::lerp(cur.root_position, prev.root_position, g);
    worst
}

/// Slew-rate limit: no joint may turn more than `max` radians in one frame.
///
/// This is the pop filter. `max` 0 is off and leaves `cur` bitwise untouched.
pub fn limit_steps(prev: &Pose, cur: &mut Pose, max: f32) -> usize {
    if max <= 0.0 || prev.rotations.len() != cur.rotations.len() {
        return 0;
    }
    let mut n = 0;
    for i in 0..cur.rotations.len() {
        let a = prev.rotations[i].angle_to(cur.rotations[i]);
        if a > max {
            // Step back along the arc until exactly `max` is left.
            cur.rotations[i] = cur.rotations[i].slerp(prev.rotations[i], 1.0 - max / a);
            n += 1;
        }
    }
    n
}

/// Clamp every non-root joint into the rig's limits; returns how many it moved.
pub fn clamp_limits(rig: &Rig, soft: bool, pose: &mut Pose) -> usize {
    let mut n = 0;
    for (i, j) in rig.joints.iter().enumerate() {
        if j.parent.is_none() || i >= pose.rotations.len() {
            continue;
        }
        let q = pose.rotations[i];
        let c = if soft {
            j.soft.clamp(j.hard.clamp(q))
        } else {
            j.hard.clamp(q)
        };
        if c != q {
            pose.rotations[i] = c;
            n += 1;
        }
    }
    n
}

/// A contact track as `mocap_physics` contact points, for the skate and support measures.
///
/// A contact whose effector is not bone-attached, or whose bone carries no link, is dropped.
pub fn contact_points(rig: &Rig, body: &Body, contacts: &[Contact]) -> Vec<ContactPoint> {
    contacts
        .iter()
        .filter_map(|c| {
            let (j, _) = crate::effectors::source_point(rig, &c.effector)?;
            let link = body.links.iter().position(|l| l.joint == j)?;
            Some(ContactPoint {
                link,
                position: c.position,
                normal: [0.0, 1.0, 0.0],
                force: 1.0,
                depth: 0.0,
            })
        })
        .collect()
}

/// Worst contact slide between two poses, through `mocap_physics::metrics::foot_skate`.
pub fn skate(body: &Body, previous: &Pose, current: &Pose, points: &[ContactPoint]) -> f32 {
    mocap_physics::metrics::foot_skate(
        body,
        &BodyState::from_pose(body, previous),
        &BodyState::from_pose(body, current),
        points,
    )
}

/// Centre of mass of a posed canonical rig, and its support margin against `points`.
pub fn support_margin(body: &Body, pose: &Pose, points: &[ContactPoint]) -> f32 {
    let w = fk(&body.rig, pose);
    mocap_physics::metrics::support_polygon_margin(body.centre_of_mass(&w), points)
}

/// Root translation that keeps `pivot` fixed once the pose's channels are applied as scales.
pub fn pivot_compensation(rig: &Rig, pose: &Pose, pivot: deformation::Pivot) -> Vec3 {
    let scales = deformation::bone_scales(rig, pose);
    deformation::pivot_compensation(rig, pose, &scales, pivot)
}

/// `pose` with the pivot compensation applied to its root, so a squash keeps the feet planted.
pub fn compensate(rig: &Rig, pose: &mut Pose, pivot: deformation::Pivot) {
    pose.root_position = add(pose.root_position, pivot_compensation(rig, pose, pivot));
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::{Quat, distance};
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn frame(rig: &Rig, pose: Pose, index: u64, dt: f64) -> PoseFrame {
        PoseFrame {
            track_id: 1,
            frame_index: index,
            timestamp: index as f64 * dt,
            skeleton_id: rig.name.clone(),
            face_set: None,
            pose,
            confidence: vec![],
            contacts: vec![],
        }
    }

    fn planted(rig: &Rig, pose: &Pose) -> Vec<Contact> {
        let w = fk(rig, pose);
        ["ik_foot_l", "ik_foot_r"]
            .iter()
            .filter_map(|e| {
                let (j, _) = crate::effectors::source_point(rig, e)?;
                Some(Contact {
                    effector: (*e).into(),
                    position: w.heads[j],
                    confidence: 1.0,
                })
            })
            .collect()
    }

    /// The `s = 0` guarantee: exactly zero channels, and a bitwise untouched pose.
    #[test]
    fn at_style_zero_the_deformation_step_is_exactly_off() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let mut rng = Lcg(11);
        for i in 0..6 {
            let mut pose = random_pose(&rig, &mut rng, 0.3);
            // Incoming channels at full value: they must come out at exactly zero.
            pose.channels.insert("stretch_torso".into(), 0.4);
            pose.channels.insert("smear_x".into(), -0.7);
            let mut out = pose.clone();
            // Only the deformation step, so nothing else can be blamed for a difference.
            post.deform(&mut out, [1.0, -3.0, 0.5], 1.0 / 60.0, 0.0);
            assert_eq!(out.rotations, pose.rotations, "rotations, frame {i}");
            assert_eq!(out.root_position, pose.root_position, "root, frame {i}");
            for (k, v) in &out.channels {
                assert_eq!(*v, 0.0, "{k} must be exactly zero, not merely small");
            }
            // And `mocap_rig`'s all-channels-zero invariant then gives unit bone scales.
            assert!(
                deformation::bone_scales(&rig, &out)
                    .iter()
                    .all(|s| *s == [1.0; 3])
            );
        }
    }

    #[test]
    fn at_style_zero_the_whole_pass_leaves_the_channels_zero() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let mut f = frame(&rig, rest_pose(&rig), 0, 1.0 / 60.0);
        f.pose.channels.insert("body_squash".into(), 1.0);
        let out = post.process(&f, 0.0);
        assert!(
            out.pose.channels.values().all(|v| *v == 0.0),
            "{:?}",
            out.pose.channels
        );
    }

    #[test]
    fn a_positive_style_writes_channels_that_scale_with_it() {
        let rig = Rig::canonical();
        let mut full = Post::transfer(rig.clone());
        let mut half = Post::transfer(rig.clone());
        // Two frames, so there is a velocity to deform from.
        let mut a = frame(&rig, rest_pose(&rig), 0, 1.0 / 60.0);
        let mut b = a.clone();
        b.frame_index = 1;
        b.timestamp = 1.0 / 60.0;
        // A small step: large accelerations saturate the channels at their rig bounds, and a
        // saturated channel cannot scale linearly with `s`.
        b.pose.root_position = add(a.pose.root_position, [0.0003, -0.0005, 0.0]);
        full.process(&a, 1.0);
        half.process(&a, 0.5);
        let (x, y) = (full.process(&b, 1.0), half.process(&b, 0.5));
        assert!(!x.pose.channels.is_empty(), "nothing was written");
        for (k, v) in &x.pose.channels {
            let w = y.pose.channels.get(k).copied().unwrap_or(0.0);
            assert!((w - 0.5 * v).abs() < 1e-6, "{k}: {v} vs {w}");
        }
        a.pose.channels.clear();
    }

    /// Step 1's guarantee, at every temperature: a contact that was down is pinned where it
    /// was, which is what takes the residual skate out. Run at `s = 0` and `s = 1` because the
    /// style is now per call (`DMN-11`) — the IK re-application is not a function of it, and a
    /// pass that only de-skated when it was styling would be useless to the realism path.
    #[test]
    fn foot_skate_does_not_increase() {
        let rig = Rig::canonical();
        for style in [0.0, 1.0] {
            let mut post = Post::transfer(rig.clone());
            let mut rng = Lcg(2024);
            let base = random_pose(&rig, &mut rng, 0.25);
            let contacts = planted(&rig, &base);
            let mut a = frame(&rig, base.clone(), 0, 1.0 / 60.0);
            a.contacts = contacts.clone();
            post.process(&a, style);
            // The next frame drifts the whole body sideways while still claiming the feet are
            // planted where they were: exactly the residual skate this step exists to remove.
            let mut drifted = base.clone();
            drifted.root_position = add(drifted.root_position, [0.04, 0.0, 0.03]);
            let mut b = frame(&rig, drifted, 1, 1.0 / 60.0);
            b.contacts = contacts.clone();
            let out = post.process(&b, style);
            let r = post.report().clone();
            assert!(
                r.skate_before > 0.02,
                "the fixture must skate: {r:?} at {style}"
            );
            assert!(r.skate <= r.skate_before, "{r:?} at {style}");
            assert!(r.skate < 0.5 * r.skate_before, "{r:?} at {style}");
            // The locked point is where the first frame planted it, not where frame 2 said.
            for (a, b) in out.contacts.iter().zip(&contacts) {
                assert_eq!(a.position, b.position, "{} at {style}", a.effector);
            }
        }
    }

    /// The pass at `s = 0` is the *unstyled post-processed* frame, not a no-op: steps 1 and 2
    /// still run. This is what the daemon's `s = 0` baseline is (`DMN-11`), so it has to be
    /// something rather than nothing.
    #[test]
    fn at_style_zero_the_pass_still_locks_contacts_and_cleans_up() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let mut rng = Lcg(4242);
        let base = random_pose(&rig, &mut rng, 0.25);
        let contacts = planted(&rig, &base);
        let mut a = frame(&rig, base.clone(), 0, 1.0 / 60.0);
        a.contacts = contacts.clone();
        post.process(&a, 0.0);
        let mut drifted = base.clone();
        drifted.root_position = add(drifted.root_position, [0.04, 0.0, 0.03]);
        let mut b = frame(&rig, drifted.clone(), 1, 1.0 / 60.0);
        b.contacts = contacts.clone();
        let out = post.process(&b, 0.0);
        assert_ne!(
            out.pose, drifted,
            "at s = 0 the IK re-apply and the cleanup must still have done something"
        );
        assert!(post.report().skate < post.report().skate_before);
        // And nothing it did was a deformation channel.
        assert!(
            out.pose.channels.values().all(|v| *v == 0.0),
            "{:?}",
            out.pose.channels
        );
    }

    /// The API change itself: one `Post`, a style that moves between frames. A temperature
    /// fixed at construction could not do this, which is why the daemon had no post pass.
    #[test]
    fn one_post_follows_a_style_that_changes_between_frames() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let mut hot = 0;
        for i in 0..6u64 {
            let mut f = frame(&rig, rest_pose(&rig), i, 1.0 / 60.0);
            // A small, steady drop, so there is an acceleration for the axial channels.
            f.pose.root_position[1] -= 0.0004 * i as f32;
            f.pose.root_position[0] += 0.0003 * i as f32;
            let style = if i % 2 == 0 { 0.0 } else { 1.0 };
            let out = post.process(&f, style);
            if style == 0.0 {
                for (k, v) in &out.pose.channels {
                    assert_eq!(*v, 0.0, "{k} at frame {i}: exactly zero, not merely small");
                }
            } else if out.pose.channels.values().any(|v| *v != 0.0) {
                hot += 1;
            }
        }
        assert!(
            hot > 0,
            "no frame was ever styled, so the test proves nothing"
        );
    }

    #[test]
    fn a_lifted_contact_drops_its_lock() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let pose = rest_pose(&rig);
        let contacts = planted(&rig, &pose);
        let mut a = frame(&rig, pose.clone(), 0, 1.0 / 60.0);
        a.contacts = contacts.clone();
        post.process(&a, 1.0);
        // Frame 2: nothing is down.
        let b = frame(&rig, pose.clone(), 1, 1.0 / 60.0);
        post.process(&b, 1.0);
        assert!(post.locks.is_empty(), "{:?}", post.locks);
        // Frame 3 plants it somewhere else, and that is where it locks.
        let mut moved = contacts.clone();
        moved[0].position = add(moved[0].position, [0.3, 0.0, 0.0]);
        let mut c = frame(&rig, pose, 2, 1.0 / 60.0);
        c.contacts = moved.clone();
        let out = post.process(&c, 1.0);
        assert_eq!(out.contacts[0].position, moved[0].position);
    }

    #[test]
    fn smoothing_and_the_pop_limiter_are_the_identity_when_switched_off() {
        let rig = Rig::canonical();
        let mut rng = Lcg(7);
        let a = random_pose(&rig, &mut rng, 0.4);
        let b = random_pose(&rig, &mut rng, 0.4);
        let mut out = b.clone();
        assert_eq!(smooth(&a, &mut out, 0.0), 0.0);
        assert_eq!(out, b, "gain 0 must be bitwise identity");
        assert_eq!(limit_steps(&a, &mut out, 0.0), 0);
        assert_eq!(out, b, "no pop limit must be bitwise identity");
    }

    #[test]
    fn smoothing_moves_towards_the_previous_frame_and_the_limiter_caps_the_step() {
        let rig = Rig::canonical();
        let mut rng = Lcg(13);
        let a = random_pose(&rig, &mut rng, 0.4);
        let b = random_pose(&rig, &mut rng, 0.4);
        let i = rig.idx("forearm_l");
        let full = a.rotations[i].angle_to(b.rotations[i]);
        assert!(full > 0.1, "the fixture must differ");
        let mut out = b.clone();
        let moved = smooth(&a, &mut out, 0.5);
        assert!(moved > 0.0);
        let half = a.rotations[i].angle_to(out.rotations[i]);
        assert!((half - 0.5 * full).abs() < 1e-3, "{half} vs {full}");
        // Lerped, not jumped: the root lands halfway too.
        let want = mocap_core::math::lerp(b.root_position, a.root_position, 0.5);
        assert!(distance(out.root_position, want) < 1e-6);
        // The limiter caps every joint at its bound.
        let mut out = b.clone();
        let n = limit_steps(&a, &mut out, 0.05);
        assert!(n > 0, "something must have popped");
        for j in 0..rig.len() {
            assert!(
                a.rotations[j].angle_to(out.rotations[j]) < 0.05 + 1e-3,
                "{}",
                rig.joints[j].name
            );
        }
    }

    #[test]
    fn limit_hits_are_clamped_and_counted_and_the_root_is_left_free() {
        let rig = Rig::canonical();
        let mut pose = rest_pose(&rig);
        let knee = rig.idx("shin_l");
        pose.rotations[knee] = Quat::from_rotation_vector([-2.5, 0.0, 0.0]);
        pose.rotations[0] = Quat::from_rotation_vector([0.0, 3.0, 0.0]);
        let root = pose.rotations[0];
        let n = clamp_limits(&rig, false, &mut pose);
        assert_eq!(n, 1, "shin_l");
        assert!(rig.joints[knee].hard.contains(pose.rotations[knee]));
        assert_eq!(pose.rotations[0], root, "the root is never clamped");
    }

    #[test]
    fn the_penetration_checks_report_rather_than_correct() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let mut pose = rest_pose(&rig);
        pose.root_position[1] -= 0.4;
        let f = frame(&rig, pose.clone(), 0, 1.0 / 60.0);
        let out = post.process(&f, 0.0);
        assert!(
            post.report().ground_penetration > 0.35,
            "{:?}",
            post.report()
        );
        // Reported, not fixed: the pose is still where it was (no contacts, no IK, no style).
        assert!(
            (out.pose.root_position[1] - pose.root_position[1]).abs() < 1e-6,
            "the check must not move the body"
        );
    }

    /// The checks are measurement: switching them off changes no pose, bitwise, and only
    /// empties the two numbers they fill. This is what lets a Live session skip the per-frame
    /// walk over every collidable pair (`DMN-11`).
    #[test]
    fn the_penetration_checks_cost_the_output_nothing_when_switched_off() {
        let rig = Rig::canonical();
        let mut checked = Post::transfer(rig.clone());
        let mut unchecked = Post::new(
            rig.clone(),
            PostOptions {
                checks: false,
                ..transfer_options()
            },
        );
        let mut rng = Lcg(606);
        for i in 0..3u64 {
            let pose = random_pose(&rig, &mut rng, 0.25);
            let mut f = frame(&rig, pose, i, 1.0 / 60.0);
            // Sunk into the ground, with the feet claimed where they now are: a pose with
            // something for both checks to read, and contacts so the IK re-solve runs too.
            f.pose.root_position[1] -= 0.3;
            f.contacts = planted(&rig, &f.pose);
            assert_eq!(
                checked.process(&f, 1.0),
                unchecked.process(&f, 1.0),
                "frame {i} must be bit-identical, not merely close"
            );
        }
        assert!(checked.report().ground_penetration > 0.0);
        assert_eq!(unchecked.report().ground_penetration, 0.0);
        assert_eq!(unchecked.report().self_penetration, 0.0);
    }

    /// Step 1 switched off: no rotation is written by it, the contacts arrive untouched, and
    /// the skate is still measured — so a caller that cannot afford the solve can see the
    /// residual it is leaving in (`DMN-11`: a Live session is that caller).
    #[test]
    fn step_one_switched_off_leaves_the_contacts_and_measures_the_skate_anyway() {
        let rig = Rig::canonical();
        let mut post = Post::new(
            rig.clone(),
            PostOptions {
                reapply_ik: false,
                jitter: 0.0,
                pop: 0.0,
                clamp_limits: false,
                ..transfer_options()
            },
        );
        let mut rng = Lcg(77);
        let base = random_pose(&rig, &mut rng, 0.25);
        let contacts = planted(&rig, &base);
        let mut a = frame(&rig, base.clone(), 0, 1.0 / 60.0);
        a.contacts = contacts.clone();
        post.process(&a, 0.0);
        let mut drifted = base.clone();
        drifted.root_position = add(drifted.root_position, [0.04, 0.0, 0.03]);
        let mut b = frame(&rig, drifted.clone(), 1, 1.0 / 60.0);
        b.contacts = contacts.clone();
        let out = post.process(&b, 0.0);
        // With every other pose-changing step off too, the frame comes through untouched.
        assert_eq!(out.pose.rotations, drifted.rotations);
        assert_eq!(out.pose.root_position, drifted.root_position);
        for (x, y) in out.contacts.iter().zip(&contacts) {
            assert_eq!(x.position, y.position, "contacts must arrive as they were");
        }
        assert_eq!(post.report().solve, SolveReport::default(), "no solve ran");
        assert!(
            post.report().skate_before > 0.02,
            "the skate is still measured: {:?}",
            post.report()
        );
    }

    #[test]
    fn reset_forgets_the_take() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let pose = rest_pose(&rig);
        let mut a = frame(&rig, pose.clone(), 0, 1.0 / 60.0);
        a.contacts = planted(&rig, &pose);
        post.process(&a, 1.0);
        assert!(post.previous.is_some());
        assert!(!post.locks.is_empty());
        post.reset();
        assert!(post.previous.is_none());
        assert!(post.locks.is_empty());
        assert_eq!(post.report(), &PostReport::default());
    }

    #[test]
    fn a_single_frame_take_survives() {
        let rig = Rig::canonical();
        let mut post = Post::transfer(rig.clone());
        let pose = rest_pose(&rig);
        let mut f = frame(&rig, pose, 0, 1.0 / 60.0);
        f.contacts = planted(&rig, &f.pose);
        let out = post.process(&f, 1.0);
        assert_eq!(out.frame_index, 0);
        assert_eq!(
            post.report().skate_before,
            0.0,
            "no previous frame to skate"
        );
        assert_eq!(post.report().jitter_removed, 0.0);
        assert_eq!(post.report().pops, 0);
    }

    #[test]
    fn support_margin_is_positive_standing_and_negative_once_the_body_leans_out() {
        let rig = Rig::canonical();
        let body = collision::source_body(&rig);
        let pose = rest_pose(&rig);
        // The polygon has to be a polygon: two locked ankle points span no area, so the
        // margin would be negative however well balanced the body is. The physics crate
        // exposes `ground_contacts` for exactly this, a retargeter measuring a pose.
        let state = BodyState::from_pose(&body, &pose);
        let points: Vec<ContactPoint> = ["foot_l", "foot_r", "toe_l", "toe_r"]
            .iter()
            .filter_map(|n| body.links.iter().position(|l| l.joint == rig.idx(n)))
            .flat_map(|l| mocap_physics::metrics::ground_contacts(&body, &state, l, 1.0))
            .collect();
        assert!(points.len() > 2, "{}", points.len());
        assert!(support_margin(&body, &pose, &points) > 0.0, "standing");
        let mut out = pose.clone();
        out.root_position = add(out.root_position, [1.5, 0.0, 0.0]);
        assert!(support_margin(&body, &out, &points) < 0.0, "leaning out");
        // And a single locked point supports nothing, however upright the body is.
        let one = contact_points(&rig, &body, &planted(&rig, &pose)[..1]);
        assert_eq!(one.len(), 1);
        assert!(
            support_margin(&body, &pose, &one) < 0.0,
            "one point spans no area"
        );
    }

    #[test]
    fn the_live_budget_is_smaller_than_the_transfer_one() {
        assert!(live_options().solve.iterations < transfer_options().solve.iterations);
        assert!(live_options().jitter < transfer_options().jitter);
    }
}
