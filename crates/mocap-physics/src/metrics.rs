//! Physical-plausibility measures over a simulated body.
//!
//! These are the numbers the RL reward and the retargeter's quality gate are written in
//! (`mocap-rl`, `mocap-retarget`), so they live here, next to the body they measure, and not
//! in either consumer. All of them are pure functions of a body and one or two states.

use crate::Body;
use crate::state::{BodyState, ContactPoint};
use mocap_core::math::{Quat, Vec3, add, dot, length, scale, sub};
use mocap_rig::kinematics::WorldPose;

/// When a body counts as having fallen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallOptions {
    pub ground_y: f32,
    /// Root height below this fraction of its rest height counts as down.
    pub min_root_height: f32,
    /// Tilt of the root away from its rest orientation, in radians, that counts as down.
    pub max_tilt: f32,
}

impl Default for FallOptions {
    fn default() -> FallOptions {
        FallOptions {
            ground_y: 0.0,
            min_root_height: 0.5,
            max_tilt: 1.2,
        }
    }
}

/// Greatest horizontal movement of a contact point between two states, in metres.
///
/// A contact that is planted should not move: this is how much the worst one slid. The point
/// is identified in the bone frame of its link at `current` and followed back to `previous`,
/// so it measures the link's motion under the contact rather than the contact's own drift.
pub fn foot_skate(
    body: &Body,
    previous: &BodyState,
    current: &BodyState,
    contacts: &[ContactPoint],
) -> f32 {
    if contacts.is_empty() {
        return 0.0;
    }
    let before = previous.world(body);
    let after = current.world(body);
    let mut worst = 0.0f32;
    for c in contacts {
        let joint = body.links[c.link].joint;
        let local = after.rotations[joint]
            .inverse()
            .rotate(sub(c.position, after.heads[joint]));
        // Both ends go through the same local-to-world step, so a body that did not move
        // reads exactly zero rather than the round-trip error of one of them.
        let now = after.point(joint, local);
        let was = before.point(joint, local);
        let slide = [now[0] - was[0], 0.0, now[2] - was[2]];
        worst = worst.max(length(slide));
    }
    worst
}

/// Deepest overlap of any link with the ground plane, in metres; zero when nothing touches.
///
/// Uses the same sphere stand-ins as the contact query, so a box's faces are only sampled at
/// its corners — which is to say it is [`crate::grounding::ground_offset`] clamped at zero:
/// a pose penetrates the ground by exactly as much as grounding it would have to lift it, and
/// there is one definition of grounded rather than two.
pub fn penetration_depth(body: &Body, state: &BodyState, ground_y: f32) -> f32 {
    crate::grounding::ground_offset_state(body, state, ground_y).max(0.0)
}

/// Depth below which an overlap of two collision spheres is stand-in noise rather than a
/// penetration, in metres.
pub const SELF_PENETRATION_TOLERANCE: f32 = 1e-4;

/// The link pairs [`self_penetration`] measures: those whose shapes do not already overlap in
/// the rest pose.
///
/// The spheres are coarse stand-ins, so a link and its neighbour in the kinematic tree
/// generally overlap at rest by construction (upper arm and forearm, chest and neck), and so do
/// 21 pairs that are not neighbours at all: the two thighs at the hip, the spine and chest
/// capsules against the thighs, the two clavicles against each other, adjacent fingers.
/// Excluding exactly the pairs that already overlap at rest is what makes the rest pose read
/// zero, and it is a property of the body rather than of a pose, so the pairs are computed once
/// per body and handed to the metric.
///
/// Adjacency is therefore *not* the criterion, and it would not do: of the canonical body's 51
/// parent/child link pairs, 42 overlap at rest and are excluded, while 9 — the pelvis box
/// against the spine and the two thighs, the foot box against the toe box, the hand box
/// against the thumb and the pinky — do not, and stay measurable. `PHY-1`'s smaller foot box
/// moved two pairs the *other* way: a foot's corners now sit inside the shin capsule's ankle
/// sphere, so `shin_x` against `foot_x` overlaps at rest and is excluded where it used to be
/// measurable, and the canonical body's collidable set is 1263 pairs rather than 1265.
///
/// This is the same exclusion `mocap-retarget`'s `collision::collidable_pairs` makes, over the
/// same stand-ins, so the two crates measure one number (SPEC.md, `PHY-3`).
pub fn collidable_pairs(body: &Body) -> Vec<(usize, usize)> {
    let w = BodyState::rest(body).world(body);
    let mut pairs = Vec::new();
    for a in 0..body.links.len() {
        for b in (a + 1)..body.links.len() {
            if deepest_overlap(body, &w, a, b) == 0.0 {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// Deepest overlap between the collision shapes of any link pair in `pairs`, in metres; zero
/// when nothing overlaps.
///
/// The body against itself, as [`penetration_depth`] is the body against the ground, and over
/// the same `Shape::contact_spheres` stand-ins, so the two numbers are commensurable: a capsule
/// is only sampled at its two end spheres and a box only at its eight corners, which carry no
/// radius at all. `pairs` comes from [`collidable_pairs`] — a pose therefore reads only the
/// overlap it added on top of the rest pose, which is why the parent/child pairs that overlap
/// at rest are not in it. The measure is symmetric: it is a maximum over sphere pairs, so
/// neither the order within a pair nor the order of the pairs can move it.
///
/// A figure this returns is **not** a claim that a legal pose is penetration-free, and
/// `RIG-8` settled that it never will be: the shipped shapes read up to 0.1342 m over the 30 %
/// in-limit sweep (D2) and **0.17220 m over the whole legal box**, where the deepest pair is a
/// torso box against a thigh capsule rather than the legs. One named legal pose — a
/// knees-to-chest tuck, every component at its own documented bound and no adduction in it —
/// reads 0.11526 m. `PHY-2` had settled which half of D2 is wrong (the limits, not the
/// anthropometric capsules); `RIG-8` measured both candidate fixes and took neither, because
/// neither a per-joint adduction bound nor an inter-limb one holds over the legal set. So this
/// is a comparative measure, usable for "no worse than", and an absolute gate on it is not a
/// property of this body (SPEC.md, and `mocap-rig`'s).
/// `PHY-1`'s foot and toe boxes did not move it either; it is a leg-capsule measurement.
pub fn self_penetration(body: &Body, state: &BodyState, pairs: &[(usize, usize)]) -> f32 {
    let w = state.world(body);
    pairs
        .iter()
        .map(|(a, b)| deepest_overlap(body, &w, *a, *b))
        .fold(0.0, f32::max)
}

/// Deepest overlap between the spheres of links `a` and `b`, or zero when none of them overlaps
/// by more than [`SELF_PENETRATION_TOLERANCE`].
fn deepest_overlap(body: &Body, w: &WorldPose, a: usize, b: usize) -> f32 {
    let (la, lb) = (&body.links[a], &body.links[b]);
    let mut worst = 0.0f32;
    for (ca, ra) in la.contact_spheres() {
        let pa = w.point(la.joint, ca);
        for (cb, rb) in lb.contact_spheres() {
            let depth = ra + rb - length(sub(pa, w.point(lb.joint, cb)));
            if depth > SELF_PENETRATION_TOLERANCE {
                worst = worst.max(depth);
            }
        }
    }
    worst
}

/// Signed horizontal distance from `com` to the edge of the polygon its contacts span:
/// positive inside, negative outside, in metres.
///
/// With no contacts nothing supports the body and the margin is [`f32::NEG_INFINITY`]. One or
/// two contacts span no area, so the margin is minus the distance to that point or segment.
pub fn support_polygon_margin(com: Vec3, contacts: &[ContactPoint]) -> f32 {
    let pts: Vec<[f32; 2]> = contacts
        .iter()
        .map(|c| [c.position[0], c.position[2]])
        .collect();
    let p = [com[0], com[2]];
    let hull = convex_hull(&pts);
    match hull.len() {
        0 => f32::NEG_INFINITY,
        1 => -distance2(p, hull[0]),
        2 => -segment_distance(p, hull[0], hull[1]),
        _ => {
            let inside = hull.iter().enumerate().all(|(i, a)| {
                let b = hull[(i + 1) % hull.len()];
                cross2(sub2(b, *a), sub2(p, *a)) >= 0.0
            });
            let edge = hull
                .iter()
                .enumerate()
                .map(|(i, a)| segment_distance(p, *a, hull[(i + 1) % hull.len()]))
                .fold(f32::INFINITY, f32::min);
            if inside { edge } else { -edge }
        }
    }
}

/// Has the body gone down? Either its root sank below `min_root_height` of its rest height, or
/// it tilted further than `max_tilt` from its rest orientation.
pub fn fallen(body: &Body, state: &BodyState, opts: &FallOptions) -> bool {
    let height = state.root.translation[1] - opts.ground_y;
    if height < opts.min_root_height * rest_root_height(body) {
        return true;
    }
    root_tilt(body, state) > opts.max_tilt
}

/// Angle between the root link's bone axis now and at rest, in radians.
pub fn root_tilt(body: &Body, state: &BodyState) -> f32 {
    let up: Vec3 = [0.0, 1.0, 0.0];
    let rest = body.rig.joints[0].rest_rotation.rotate(up);
    let now = state.root.rotation.rotate(up);
    let c = dot(rest, now).clamp(-1.0, 1.0);
    c.acos()
}

/// Height of the root above the ground the rest pose stands on.
pub fn rest_root_height(body: &Body) -> f32 {
    let mut floor = f32::INFINITY;
    for j in &body.rig.joints {
        let tail = add(j.rest_head, j.rest_rotation.rotate([0.0, j.length, 0.0]));
        floor = floor.min(j.rest_head[1]).min(tail[1]);
    }
    body.rig.joints[0].rest_head[1] - floor
}

/// World centre of pressure: the contact positions weighted by their normal force.
pub fn centre_of_pressure(contacts: &[ContactPoint]) -> Option<Vec3> {
    let total: f32 = contacts.iter().map(|c| c.force).sum();
    if contacts.is_empty() || total <= 0.0 {
        return None;
    }
    let mut sum = [0.0f32; 3];
    for c in contacts {
        sum = add(sum, scale(c.position, c.force));
    }
    Some(scale(sum, 1.0 / total))
}

/// Largest angle by which any joint exceeds its hard limit, in radians.
pub fn limit_excess(body: &Body, state: &BodyState) -> f32 {
    body.rig
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            j.hard
                .excess(state.rotations.get(i).copied().unwrap_or(Quat::IDENTITY))
        })
        .fold(0.0, f32::max)
}

fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn distance2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = sub2(a, b);
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = sub2(b, a);
    let len = ab[0] * ab[0] + ab[1] * ab[1];
    if len < 1e-12 {
        return distance2(p, a);
    }
    let ap = sub2(p, a);
    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / len).clamp(0.0, 1.0);
    distance2(p, [a[0] + ab[0] * t, a[1] + ab[1] * t])
}

/// Counter-clockwise convex hull by Andrew's monotone chain. Collinear points are dropped, so
/// a degenerate set comes back as one or two points.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p: Vec<[f32; 2]> = points.to_vec();
    p.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    p.dedup_by(|a, b| distance2(*a, *b) < 1e-6);
    if p.len() < 3 {
        return p;
    }
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(p.len() + 1);
    for pass in 0..2 {
        let lower = hull.len();
        let it: Box<dyn Iterator<Item = &[f32; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for q in it {
            while hull.len() > lower + 1
                && cross2(
                    sub2(hull[hull.len() - 1], hull[hull.len() - 2]),
                    sub2(*q, hull[hull.len() - 2]),
                ) <= 1e-9
            {
                hull.pop();
            }
            hull.push(*q);
        }
        hull.pop();
    }
    if hull.len() < 3 { p } else { hull }
}

/// Ground contacts under every collision sphere of `link`, sharing `force` between them, as
/// the backends would report them. Exposed so a retargeter — which has poses but no simulation
/// — can measure skate and support against contacts synthesised from a pose.
pub fn ground_contacts(
    body: &Body,
    state: &BodyState,
    link: usize,
    force: f32,
) -> Vec<ContactPoint> {
    let w = state.world(body);
    let l = &body.links[link];
    let spheres = l.contact_spheres();
    let share = force / spheres.len().max(1) as f32;
    spheres
        .into_iter()
        .map(|(c, r)| {
            let p = w.point(l.joint, c);
            ContactPoint {
                link,
                position: [p[0], p[1] - r, p[2]],
                normal: [0.0, 1.0, 0.0],
                force: share,
                depth: 0.0,
            }
        })
        .collect()
}

/// Is `n` a unit vector, as every contact normal must be?
pub fn is_unit(n: Vec3) -> bool {
    (length(n) - 1.0).abs() < 1e-3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::rig_height;
    use crate::{Shape, Subject};
    use mocap_core::math::distance;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn standing() -> (Body, BodyState) {
        let body = Body::canonical();
        let s = BodyState::from_pose(&body, &rest_pose(&body.rig));
        (body, s)
    }

    fn foot_contacts(body: &Body, state: &BodyState) -> Vec<ContactPoint> {
        let weight = body.total_mass * 9.81 / 2.0;
        ["foot_l", "foot_r"]
            .iter()
            .flat_map(|n| {
                let joint = body.rig.idx(n);
                let link = body
                    .links
                    .iter()
                    .position(|l| l.joint == joint)
                    .expect("the feet are links");
                ground_contacts(body, state, link, weight)
            })
            .collect()
    }

    fn link_of(body: &Body, bone: &str) -> usize {
        let joint = body.rig.idx(bone);
        body.links
            .iter()
            .position(|l| l.joint == joint)
            .expect("a link of its own")
    }

    /// The body `mocap-retarget`'s collision fixtures measure: the shipped description on the
    /// *unscaled* canonical rig. The retargeter derives it by scaling the canonical body's
    /// shapes back by the bone-length ratio, which is the same thing as building it for a
    /// subject as tall as `Rig::canonical()` — so this is the body its numbers are measured on.
    fn retarget_fixture_body() -> Body {
        let rig = mocap_rig::Rig::canonical();
        Body::build(
            &rig,
            &crate::BodyDesc::canonical(),
            &Subject {
                height_m: rig_height(&rig),
                ..Subject::default()
            },
        )
        .expect("builds")
    }

    /// The in-limit sweep every `PHY-2` figure below is measured over: `poses` random poses
    /// with each joint component inside 30 % of its hard limit, from one seed, with the
    /// deepest pair of `pairs` named. The limits come from `rig` rather than from `body.rig`,
    /// so a variant limit box can be measured against an unchanged body — which is what
    /// settled `PHY-2` (SPEC.md, "D2 is a rig-limits question").
    fn in_limit_sweep(
        body: &Body,
        rig: &mocap_rig::Rig,
        poses: usize,
        pairs: &[(usize, usize)],
    ) -> (f32, String) {
        let mut rng = Lcg(97);
        let (mut worst, mut deepest_pair) = (0.0f32, String::new());
        for _ in 0..poses {
            let state = BodyState::from_pose(body, &random_pose(rig, &mut rng, 0.3));
            let d = self_penetration(body, &state, pairs);
            if d > worst {
                worst = d;
                // Which pair it was, measured one pair at a time: the metric is a maximum
                // over the pairs, so exactly one of them reads the whole figure.
                let p = pairs
                    .iter()
                    .find(|p| self_penetration(body, &state, &[**p]) == d)
                    .expect("one pair carries the maximum");
                deepest_pair = pair_name(body, *p);
            }
        }
        (worst, deepest_pair)
    }

    /// The four leg capsules, the pair of which carries every figure D2 is about.
    const LEG_BONES: [&str; 4] = ["thigh_l", "thigh_r", "shin_l", "shin_r"];

    /// Those of `pairs` whose two links are both leg capsules.
    fn leg_pairs(body: &Body, pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let legs: Vec<usize> = LEG_BONES.iter().map(|n| link_of(body, n)).collect();
        pairs
            .iter()
            .copied()
            .filter(|(a, b)| legs.contains(a) && legs.contains(b))
            .collect()
    }

    /// The canonical rig with the hips' adduction/abduction — `thigh_x`'s swing about local Z
    /// — bounded to `±degrees` instead of the shipped ±45°. Nothing else moves, so the sweep
    /// still draws every other component from the shipped box. This is the bound `RIG-8`
    /// weighed and did not take, and the rig description itself is unchanged.
    fn hips_bounded_to(degrees: f32) -> mocap_rig::Rig {
        let mut rig = mocap_rig::Rig::canonical();
        for n in ["thigh_l", "thigh_r"] {
            let i = rig.idx(n);
            rig.joints[i].hard.z = [-degrees.to_radians(), degrees.to_radians()];
        }
        rig
    }

    /// `"a x b"` for a measured pair, by the bone names of its two links.
    fn pair_name(body: &Body, p: (usize, usize)) -> String {
        format!(
            "{} x {}",
            body.rig.joints[body.links[p.0].joint].name,
            body.rig.joints[body.links[p.1].joint].name
        )
    }

    /// Every joint projected onto its own hard box, so that "legal" is a fact about the pose
    /// rather than an assumption about the generator: `random_pose` composes box coordinates
    /// straight through `limits::compose`, and at the full amount the two shoulders' corner is
    /// outside the swing ball, where `compose` is the antipodal map (`RIG-2`). At 30 % nothing
    /// moves; this is what makes the whole-box sweep below a sweep over *legal* poses.
    fn legalise(rig: &mocap_rig::Rig, pose: &mut mocap_core::pose::Pose) {
        for (i, j) in rig.joints.iter().enumerate().skip(1) {
            pose.rotations[i] = j.hard.project(pose.rotations[i]);
            assert!(j.hard.contains(pose.rotations[i]), "{} is legal", j.name);
        }
    }

    /// The two hips' summed adduction, radians: the scalar the contralateral leg actually
    /// bounds. Adduction is `+z` on the left hip and `-z` on the right (measured: a `+z` swing
    /// of `thigh_l` carries its knee from x = +0.087 m across the midline to x = -0.076 m),
    /// so the two legs approach each other by exactly this much however it is divided between
    /// them. `RIG-8` measured a bound on it and did not take it.
    fn closure(rig: &mocap_rig::Rig, pose: &mocap_core::pose::Pose) -> f32 {
        let a = |n: &str| mocap_rig::limits::decompose(pose.rotations[rig.idx(n)])[1];
        a("thigh_l") - a("thigh_r")
    }

    /// `pose` projected onto `closure(..) <= theta`, half the excess off each hip and then back
    /// onto each hip's own box. The nearest point of the half-space in the two hips' adduction
    /// coordinates, which is the inter-limb constraint `RIG-8` weighed as its option two.
    fn bound_closure(rig: &mocap_rig::Rig, pose: &mut mocap_core::pose::Pose, theta: f32) -> bool {
        let c = closure(rig, pose);
        if c <= theta {
            return false;
        }
        for (n, s) in [("thigh_l", -1.0f32), ("thigh_r", 1.0)] {
            let i = rig.idx(n);
            let mut a = mocap_rig::limits::decompose(pose.rotations[i]);
            a[1] += s * (c - theta) / 2.0;
            pose.rotations[i] =
                mocap_rig::limits::compose(rig.joints[i].hard.project_components(a));
        }
        true
    }

    /// The canonical rig with each hip's *adduction* bounded to `degrees` and its abduction left
    /// at the shipped 45°: `z = [-45, d]` on the left and `[-d, 45]` on the right. The
    /// asymmetric half of [`hips_bounded_to`], and the better per-joint bound of the two —
    /// `PHY-2`'s symmetric narrowing also took away the abduction that holds the legs apart.
    fn hips_adduction_bounded_to(degrees: f32) -> mocap_rig::Rig {
        let mut rig = mocap_rig::Rig::canonical();
        let (d, wide) = (degrees.to_radians(), 45f32.to_radians());
        for (n, r) in [("thigh_l", [-wide, d]), ("thigh_r", [-d, wide])] {
            let i = rig.idx(n);
            rig.joints[i].hard.z = r;
        }
        rig
    }

    /// [`in_limit_sweep`] over the **whole** hard box rather than 30 % of it, every pose
    /// legalised, and optionally projected onto a `closure` bound first. The 30 % slice is a
    /// sample of the legal set; this is the legal set, and `RIG-8` turns on the difference.
    fn whole_box_sweep(
        body: &Body,
        rig: &mocap_rig::Rig,
        poses: usize,
        pairs: &[(usize, usize)],
        closure_bound: Option<f32>,
    ) -> (f32, String) {
        let mut rng = Lcg(97);
        let (mut worst, mut deepest_pair) = (0.0f32, String::new());
        for _ in 0..poses {
            let mut pose = random_pose(rig, &mut rng, 1.0);
            legalise(rig, &mut pose);
            if let Some(theta) = closure_bound {
                bound_closure(rig, &mut pose, theta);
                legalise(rig, &mut pose);
            }
            let state = BodyState::from_pose(body, &pose);
            let d = self_penetration(body, &state, pairs);
            if d > worst {
                worst = d;
                let p = pairs
                    .iter()
                    .find(|p| self_penetration(body, &state, &[**p]) == d)
                    .expect("one pair carries the maximum");
                deepest_pair = pair_name(body, *p);
            }
        }
        (worst, deepest_pair)
    }

    /// `body` with every leg capsule's radius scaled by `factor`: the shape-side `PHY-2`
    /// DEC-2 recommended, applied to the built body rather than to `data/body.toml` so that
    /// the shipped description stays the one the rest of the suite measures.
    fn with_leg_radii_scaled(body: &Body, factor: f32) -> Body {
        let mut b = body.clone();
        for n in LEG_BONES {
            let i = link_of(&b, n);
            if let Shape::Capsule { radius, length } = b.links[i].shape {
                b.links[i].shape = Shape::Capsule {
                    radius: radius * factor,
                    length,
                };
            }
        }
        b
    }

    /// Radius of a link's capsule, in metres.
    fn capsule_radius(body: &Body, bone: &str) -> f32 {
        match body.links[link_of(body, bone)].shape {
            Shape::Capsule { radius, .. } => radius,
            other => panic!("{bone} is {other:?}, not a capsule"),
        }
    }

    #[test]
    fn a_pose_that_overlaps_nothing_reads_no_self_penetration() {
        let (body, mut state) = standing();
        let pairs = collidable_pairs(&body);
        assert!(!pairs.is_empty(), "some pairs must be collidable");
        assert_eq!(self_penetration(&body, &state, &pairs), 0.0);
        // Moving the whole body cannot move it against itself.
        state.root.translation[1] += 1.0;
        assert_eq!(self_penetration(&body, &state, &pairs), 0.0);
        assert_eq!(self_penetration(&body, &state, &[]), 0.0);
    }

    #[test]
    fn two_spheres_overlapping_by_five_centimetres_read_five_centimetres() {
        let (mut body, state) = standing();
        let (a, b) = (link_of(&body, "hand_l"), link_of(&body, "hand_r"));
        // A sphere's one stand-in sits on the link's centre of mass, so the depth is
        // `ra + rb - |pa - pb|` over two points this test computes for itself.
        let w = state.world(&body);
        let pa = w.point(body.links[a].joint, body.links[a].com_local);
        let pb = w.point(body.links[b].joint, body.links[b].com_local);
        let d = distance(pa, pb);
        assert!(d > 0.1, "the hands are apart at rest: {d}");
        for overlap in [-0.05f32, 0.05] {
            let radius = 0.5 * (d + overlap);
            for l in [a, b] {
                body.links[l].shape = Shape::Sphere { radius };
            }
            let got = self_penetration(&body, &state, &[(a, b)]);
            assert!(
                (got - overlap.max(0.0)).abs() < 1e-6,
                "{overlap} apart/overlapping read as {got}"
            );
        }
    }

    /// The exclusion is the point: two links that share a joint touch there by construction,
    /// and a metric that counted it would read a pose's own skeleton rather than its overlap.
    #[test]
    fn links_that_touch_at_a_joint_are_excluded_and_the_rest_pose_reads_zero() {
        let (body, state) = standing();
        let pairs = collidable_pairs(&body);
        let (a, b) = (link_of(&body, "upper_arm_l"), link_of(&body, "forearm_l"));
        assert_eq!(
            body.rig.joints[body.links[b].joint].parent,
            Some(body.links[a].joint),
            "the forearm hangs off the upper arm"
        );
        // On its own the pair reads centimetres: the two capsules share the elbow sphere.
        let touching = self_penetration(&body, &state, &[(a, b)]);
        assert!(touching > 0.01, "{touching}");
        assert!(!pairs.contains(&(a, b)) && !pairs.contains(&(b, a)));
        assert_eq!(self_penetration(&body, &state, &pairs), 0.0);
    }

    #[test]
    fn self_penetration_is_symmetric_in_the_pair_order() {
        let body = Body::canonical();
        let pairs = collidable_pairs(&body);
        let flipped: Vec<(usize, usize)> = pairs.iter().rev().map(|(a, b)| (*b, *a)).collect();
        let mut rng = Lcg(5);
        for _ in 0..8 {
            let state = BodyState::from_pose(&body, &random_pose(&body.rig, &mut rng, 0.3));
            let d = self_penetration(&body, &state, &pairs);
            assert_eq!(d, self_penetration(&body, &state, &flipped));
        }
    }

    /// Measurement, not a bound: over this sweep the shipped shapes read **0.13422 m** of
    /// self-penetration in a pose that breaks no limit, all of it the two sides' thigh and shin
    /// capsules. `PHY-2` settled what admits it, and it is not the shapes: the figure stands
    /// unchanged, and the four tests below say which limit produces it and what it would take
    /// on either side to remove it (SPEC.md, "D2 is a rig-limits question").
    ///
    /// It is a figure about the **sample**, and `RIG-8` measured how much: over the whole hard
    /// box the same measure reads 0.17220 m, carried by `upper_chest x thigh_r` rather than by
    /// the legs. The slice is what this test draws, and it is kept because every `PHY-2` figure
    /// is measured over it.
    ///
    /// `PHY-1` shrank the foot and toe boxes and left this figure where it was, to every digit
    /// f32 resolves: the deepest pair is `thigh_l x shin_r` and neither capsule changed. What it
    /// did move is the *pair count* — 1265 collidable pairs became 1263, because each foot's
    /// corners now fall inside its shin capsule's ankle sphere and that pair overlaps at rest.
    #[test]
    fn the_in_limit_sweep_reads_the_shipped_shapes_at_zero_point_one_three_four_metres() {
        let body = Body::canonical();
        let pairs = collidable_pairs(&body);
        let (worst, deepest_pair) = in_limit_sweep(&body, &body.rig, 200, &pairs);
        assert_eq!(pairs.len(), 1263);
        assert!((worst - 0.13422).abs() < 1e-4, "{worst} ({deepest_pair})");
        let (a, b) = deepest_pair.split_once(" x ").expect("a pair");
        assert!(
            LEG_BONES.contains(&a) && LEG_BONES.contains(&b),
            "{deepest_pair}"
        );
    }

    /// Agreement with `mocap-retarget`, which still carries its own copy of this measure until
    /// `RET-6`: its `collision` fixtures read **0.136 m** over 40 in-limit poses of the body
    /// below, from the same seed and the same generator. This test reproduces that fixture here
    /// and reads 0.13576 m, over 1263 collidable pairs since `PHY-1` (1265 before it: the two
    /// shin-against-foot pairs now overlap at rest and are excluded). The depth itself did not
    /// move — it is the legs, which `PHY-1` did not touch, and `PHY-2` did not touch either.
    #[test]
    fn the_retargeters_own_fixture_reads_the_same_number_here() {
        let body = retarget_fixture_body();
        let pairs = collidable_pairs(&body);
        assert_eq!(pairs.len(), 1263);
        let rig = mocap_rig::Rig::canonical();
        let (worst, _) = in_limit_sweep(&body, &rig, 40, &pairs);
        assert!((worst - 0.13576).abs() < 1e-4, "{worst}");
    }

    /// The exclusion counts `collidable_pairs` documents, pinned rather than only written down:
    /// 1263 collidable pairs, and of the 51 parent/child link pairs, 42 overlap at rest and are
    /// excluded while 9 stay measurable. `PHY-2` changed no shape, so this is a re-measurement
    /// that reads what `PHY-1` left; it exists so that the next shape change has to say so.
    #[test]
    fn the_parent_child_exclusion_counts_are_forty_two_of_fifty_one() {
        let body = Body::canonical();
        let pairs = collidable_pairs(&body);
        assert_eq!(pairs.len(), 1263);
        let adjacent: Vec<(usize, usize)> = (0..body.links.len())
            .flat_map(|a| ((a + 1)..body.links.len()).map(move |b| (a, b)))
            .filter(|(a, b)| {
                let (ja, jb) = (body.links[*a].joint, body.links[*b].joint);
                body.rig.joints[ja].parent == Some(jb) || body.rig.joints[jb].parent == Some(ja)
            })
            .collect();
        assert_eq!(adjacent.len(), 51);
        let measurable = adjacent.iter().filter(|p| pairs.contains(p)).count();
        assert_eq!((adjacent.len() - measurable, measurable), (42, 9));
    }

    /// `PHY-2`, half one of two: the leg capsules are not too fat, because over the sweep the
    /// two sides' capsule end spheres pass within **12.57 mm** of each other (29.74 mm on the
    /// retargeter's taller fixture body, which sees 40 poses rather than 200). A pair reads
    /// `ra + rb - d`, so reading ≤ 1 mm at that separation needs the thigh and shin radii to
    /// sum to no more than 13.57 mm, against the shipped **146.79 mm** — a factor of 10.8.
    ///
    /// At the shipped 0.19-and-0.14-of-bone-length ratio that is a 8.36 mm thigh radius on a
    /// 1.741 m adult: a 5.3 cm thigh circumference where an adult male's is about 55 cm, and
    /// within a fifth of this body's own index-finger phalanx capsule (7.01 mm) — a thigh as
    /// thick as a finger. That is why DEC-2's recommendation is not taken: it is reachable only
    /// as geometric fiction.
    #[test]
    fn the_legs_pass_within_thirteen_millimetres_so_no_defensible_radius_clears_them() {
        for (body, poses, expect) in [
            (Body::canonical(), 200usize, 0.012570f32),
            (retarget_fixture_body(), 40, 0.029740),
        ] {
            let pairs = leg_pairs(&body, &collidable_pairs(&body));
            assert_eq!(pairs.len(), 3, "thigh x shin both ways, and shin x shin");
            let mut rng = Lcg(97);
            let mut closest = f32::INFINITY;
            for _ in 0..poses {
                let state = BodyState::from_pose(&body, &random_pose(&body.rig, &mut rng, 0.3));
                let w = state.world(&body);
                for (a, b) in &pairs {
                    let (la, lb) = (&body.links[*a], &body.links[*b]);
                    for (ca, _) in la.contact_spheres() {
                        let pa = w.point(la.joint, ca);
                        for (cb, _) in lb.contact_spheres() {
                            closest = closest.min(distance(pa, w.point(lb.joint, cb)));
                        }
                    }
                }
            }
            assert!((closest - expect).abs() < 1e-5, "{closest} ({expect})");
        }
        // The radii the criterion would demand of the reference body, against the shipped ones.
        let body = Body::canonical();
        let shipped = capsule_radius(&body, "thigh_l") + capsule_radius(&body, "shin_l");
        assert!((shipped - 0.14679).abs() < 1e-5, "{shipped}");
        let factor = (0.012570 + 0.001) / shipped;
        assert!((factor - 0.09244).abs() < 1e-5, "{factor}");
        let thigh = capsule_radius(&body, "thigh_l") * factor;
        assert!((thigh - 0.008356).abs() < 1e-6, "{thigh}");
        let finger = capsule_radius(&body, "index_2_r");
        assert!(
            thigh < 1.2 * finger,
            "a thigh as thick as a finger bone: {thigh} against {finger}"
        );
    }

    /// And shrinking them that far still does not meet the criterion, for a reason that has
    /// nothing to do with the legs: at a 0.09244 scale the sweep reads **8.48 mm**, carried by
    /// `index_3_r x middle_3_r`, two adjacent finger phalanges.
    ///
    /// Nor do the legs reach 1 mm, because shrinking moves pairs *into* the measured set — the
    /// direction `PHY-1` warned about from the other side. 1263 pairs become 1270: seven pairs
    /// that the fat capsules overlapped at rest stop overlapping and become measurable — the
    /// spine and chest boxes against each thigh, each shin against its own foot box, and
    /// `thigh_l x thigh_r`, which overlaps at rest by 6.9 mm at the shipped radius because the
    /// two radii sum to 0.1808 m across a 0.1738 m hip separation. That last one then reads
    /// **4.14 mm** over the sweep, so the fiction geometry does not even buy a smaller leg
    /// figure than a defensible bound on the hip does.
    #[test]
    fn shrinking_the_legs_to_that_radius_still_does_not_reach_one_millimetre() {
        let body = Body::canonical();
        let thin = with_leg_radii_scaled(&body, 0.09244);
        let pairs = collidable_pairs(&thin);
        assert_eq!(pairs.len(), 1270);
        assert_eq!(collidable_pairs(&body).len(), 1263);
        let (worst, deepest_pair) = in_limit_sweep(&thin, &thin.rig, 200, &pairs);
        // Since `PHY-11` the two heel pads carry it, at 9.64 mm, over the 8.48 mm the finger
        // phalanges read (and still read): the sweep's ±13.5° of hip adduction swings one heel
        // through the other. Either way the fiction does not reach 1 mm.
        assert!((worst - 0.00964).abs() < 1e-5, "{worst} ({deepest_pair})");
        assert_eq!(deepest_pair, "foot_l x foot_r");
        let thin_legs = leg_pairs(&thin, &pairs);
        assert_eq!(
            thin_legs.len(),
            4,
            "thigh x thigh is measurable once they are thin"
        );
        let (legs, legs_pair) = in_limit_sweep(&thin, &thin.rig, 200, &thin_legs);
        assert!((legs - 0.00414).abs() < 1e-5, "{legs} ({legs_pair})");
        assert_eq!(legs_pair, "thigh_l x thigh_r");
    }

    /// `PHY-2`, half two of two, and the half that carries it: of the six limit components on
    /// the hip and the knee, exactly one admits the crossing — the hip's swing about local Z,
    /// which is adduction/abduction. Bounding it to zero takes the leg figure from 0.13422 m to
    /// **exactly zero**; bounding the hip's X (flexion/extension) to zero makes it *worse*
    /// (0.13902 m), its twist changes nothing, and neither do all three of the knee's.
    ///
    /// The shipped hip bound is ±45°, a free-leg range: the sweep draws 30 % of it, ±13.5°, and
    /// the two legs swing through each other. What stops a standing human adducting that far is
    /// the other leg, not the joint, and a per-joint limit box cannot say so — which is what
    /// `RIG-8` then weighed, and did not bound (SPEC.md).
    #[test]
    fn the_hips_adduction_limit_is_the_only_one_that_admits_the_crossing() {
        let body = Body::canonical();
        let legs = leg_pairs(&body, &collidable_pairs(&body));
        let (base, _) = in_limit_sweep(&body, &body.rig, 200, &legs);
        assert!((base - 0.13422).abs() < 1e-4, "{base}");

        for (bones, component, expect) in [
            (["thigh_l", "thigh_r"], "z", 0.0f32),
            (["thigh_l", "thigh_r"], "x", 0.13902),
            (["thigh_l", "thigh_r"], "twist", 0.13422),
            (["shin_l", "shin_r"], "x", 0.13422),
            (["shin_l", "shin_r"], "z", 0.13422),
            (["shin_l", "shin_r"], "twist", 0.13422),
        ] {
            let mut rig = mocap_rig::Rig::canonical();
            for n in bones {
                let i = rig.idx(n);
                let j = &mut rig.joints[i].hard;
                match component {
                    "x" => j.x = [0.0, 0.0],
                    "z" => j.z = [0.0, 0.0],
                    _ => j.twist = [0.0, 0.0],
                }
            }
            let (got, pair) = in_limit_sweep(&body, &rig, 200, &legs);
            assert!(
                (got - expect).abs() < 1e-4,
                "{} {component} = 0 read {got}, expected {expect} ({pair})",
                bones[0]
            );
        }
    }

    /// What bound would fix it, and what is left when it does. A hip adduction hard limit of
    /// **±3.5°** takes the leg figure to exactly zero on both bodies; ±4° leaves 1.81 mm on the
    /// reference body (and zero on the taller fixture, whose hips are 2.2 cm further apart);
    /// ±5° leaves 8.67 mm; the shipped ±45° leaves 134.22 mm. So the bound that satisfies a
    /// 1 mm criterion **over this slice** is ±3.5°, which is not a defensible hip range either —
    /// the shapes and the limits are each defensible alone and contradict each other together.
    ///
    /// `RIG-8` took this no further, for two measured reasons. The narrowing is symmetric, so it
    /// also removes the *abduction* that holds the legs apart: bounding adduction alone to 5° and
    /// leaving abduction at 45° reads 0 where this symmetric ±5° reads 8.67 mm
    /// (`a_per_joint_adduction_bound_holds_over_the_slice_and_not_over_the_box`). And none of
    /// these bounds holds over the legal box rather than this 30 % slice of it — not even 0.75°.
    ///
    /// Below the legs there is a floor neither half touches **over this slice**: **8.48 mm** on
    /// the reference body and **7.66 mm** on the fixture, both of it adjacent finger phalanges,
    /// whose capsules are 0.40 of a 20 mm bone against about the same spacing. `PHY-2` read that
    /// as the bound an absolute gate (`RET-2`) could then carry; `RIG-8` measured the legal box
    /// at 0.17220 m and closed the gate as unreachable instead, so 8.48 mm is a slice figure and
    /// not a floor.
    #[test]
    fn a_hip_adduction_bound_of_three_and_a_half_degrees_leaves_only_the_fingers() {
        for degrees in [45.0f32, 5.0, 4.0, 3.5] {
            let rig = hips_bounded_to(degrees);
            let expect: [f32; 2] = match degrees as i32 {
                45 => [0.13422, 0.13576],
                5 => [0.00867, 0.0],
                4 => [0.00181, 0.0],
                _ => [0.0, 0.0],
            };
            for (k, (body, poses)) in [(Body::canonical(), 200usize), (retarget_fixture_body(), 40)]
                .into_iter()
                .enumerate()
            {
                let legs = leg_pairs(&body, &collidable_pairs(&body));
                let (got, pair) = in_limit_sweep(&body, &rig, poses, &legs);
                assert!(
                    (got - expect[k]).abs() < 1e-4,
                    "±{degrees}° body {k} read {got}, expected {} ({pair})",
                    expect[k]
                );
            }
        }
        // The residual at the bound that zeroes the legs, over every pair rather than the legs.
        let rig = hips_bounded_to(3.5);
        for (body, poses, floor, pair) in [
            (
                Body::canonical(),
                200usize,
                0.00848f32,
                "index_3_r x middle_3_r",
            ),
            (
                retarget_fixture_body(),
                40,
                0.00766,
                "index_3_l x middle_3_l",
            ),
        ] {
            let (got, deepest) = in_limit_sweep(&body, &rig, poses, &collidable_pairs(&body));
            assert!((got - floor).abs() < 1e-5, "{got} ({deepest})");
            assert_eq!(deepest, pair);
        }
    }

    /// The crossing as pure geometry, with every joint but the two hips at rest and the two
    /// adducting by equal and opposite angles. Nothing overlaps at 1.5°; 2° reads 6.15 mm; the
    /// depth peaks at **0.13817 m** around 10° and then *falls*, and at 20° and beyond it reads
    /// zero again — which is not the legs coming apart but the sphere stand-ins losing sight of
    /// them: the capsules have swung so far through each other that their end spheres are past
    /// each other, while the shafts still cross. The stand-ins under-report a deep crossing,
    /// so 0.13422 m is a floor on the real overlap and not a measure of the worst in-limit pose.
    #[test]
    fn mirrored_hip_adduction_alone_measures_the_band_and_the_stand_ins_lose_it() {
        let body = Body::canonical();
        let legs = leg_pairs(&body, &collidable_pairs(&body));
        let rig = &body.rig;
        let mut by_angle = Vec::new();
        for degrees in [0.0f32, 1.5, 2.0, 3.0, 5.0, 10.0, 13.5, 20.0, 45.0] {
            let mut pose = rest_pose(rig);
            for (n, sign) in [("thigh_l", 1.0f32), ("thigh_r", -1.0)] {
                pose.rotations[rig.idx(n)] =
                    mocap_rig::limits::compose([0.0, sign * degrees.to_radians(), 0.0]);
            }
            let state = BodyState::from_pose(&body, &pose);
            by_angle.push(self_penetration(&body, &state, &legs));
        }
        let expect = [
            0.0, 0.0, 0.00615, 0.03028, 0.09103, 0.13817, 0.09852, 0.0, 0.0,
        ];
        for (got, want) in by_angle.iter().zip(expect) {
            assert!((got - want).abs() < 1e-4, "{by_angle:?}");
        }
    }

    /// `RIG-8`, measurement one of five: **the 30 % slice is not the legal set, and the legs are
    /// not the worst of it.** Over the whole hard box, every joint projected onto its own limits
    /// so that legality is a fact, the same measure reads **0.17220 m** on the reference body and
    /// **0.19142 m** on the retargeter's fixture — carried by `upper_chest x thigh_r` and
    /// `head x thigh_r`, a torso or head box against a thigh capsule at full hip flexion, which
    /// is sitting and tucking. The legs themselves read 0.10429 m and 0.11758 m there, *less*
    /// than the 0.13422 m the slice draws, because the stand-ins lose a deep crossing.
    ///
    /// So 0.13422 m is a figure about a sample, not a bound on a legal pose, and no hip bound
    /// reaches the pair that carries the legal set's maximum. This is why `RIG-8` narrowed
    /// nothing (`mocap-rig`'s SPEC.md).
    #[test]
    fn the_whole_legal_box_is_deeper_than_the_slice_and_the_torso_carries_it() {
        for (body, poses, legs_expect, all_expect, pair) in [
            (
                Body::canonical(),
                200usize,
                0.10429f32,
                0.17220f32,
                "upper_chest x thigh_r",
            ),
            (
                retarget_fixture_body(),
                40,
                0.11758,
                0.19142,
                "head x thigh_r",
            ),
        ] {
            let rig = mocap_rig::Rig::canonical();
            let all = collidable_pairs(&body);
            let legs = leg_pairs(&body, &all);
            let (got, deepest) = whole_box_sweep(&body, &rig, poses, &all, None);
            assert!((got - all_expect).abs() < 1e-4, "{got} ({deepest})");
            assert_eq!(deepest, pair);
            let (got, deepest) = whole_box_sweep(&body, &rig, poses, &legs, None);
            assert!((got - legs_expect).abs() < 1e-4, "{got} ({deepest})");
            assert_eq!(deepest, "shin_l x thigh_r");
        }
    }

    /// `RIG-8`, measurement two of five, and the one that settles it: **one named legal pose, no
    /// adduction in it at all, reads 0.11526 m.** Spine +45°, chest +35°, both hips -125° and
    /// both knees +150° — every component exactly at the bound `data/canonical_rig.toml`
    /// documents for it, which is a knees-to-chest tuck and a pose a human sits in. The measure
    /// reads **0.11526 m** on the reference body and **0.12996 m** on the fixture, carried by
    /// `upper_chest x thigh_l`, while the four leg capsules read **exactly 0**.
    ///
    /// That is 86 % of the 0.13422 m D2 is about, from a pose no hip adduction bound and no
    /// inter-limb constraint can touch: the torso box and the thigh capsule are soft-tissue
    /// envelopes on a body built of boxes and capsules, and a legal pose that folds flesh
    /// against flesh reads as penetration because the stand-ins do not fold. The leg crossing is
    /// one instance of that, not a separate defect.
    #[test]
    fn a_knees_to_chest_tuck_is_legal_and_reads_eleven_centimetres_without_adduction() {
        for (body, expect) in [
            (Body::canonical(), 0.11526f32),
            (retarget_fixture_body(), 0.12996),
        ] {
            let rig = mocap_rig::Rig::canonical();
            let mut pose = rest_pose(&rig);
            for (bone, degrees) in [
                ("spine", 45.0f32),
                ("chest", 35.0),
                ("thigh_l", -125.0),
                ("thigh_r", -125.0),
                ("shin_l", 150.0),
                ("shin_r", 150.0),
            ] {
                let i = rig.idx(bone);
                // The bound itself, composed directly: each is one component of a box well
                // inside the swing ball, so this is the rotation and not an approximation.
                pose.rotations[i] = mocap_rig::limits::compose([degrees.to_radians(), 0.0, 0.0]);
                assert!(rig.joints[i].hard.contains(pose.rotations[i]), "{bone}");
            }
            let state = BodyState::from_pose(&body, &pose);
            let all = collidable_pairs(&body);
            let got = self_penetration(&body, &state, &all);
            assert!((got - expect).abs() < 1e-4, "{got}");
            let deepest = all
                .iter()
                .find(|p| self_penetration(&body, &state, &[**p]) == got)
                .map(|p| pair_name(&body, *p))
                .expect("one pair carries the maximum");
            assert_eq!(deepest, "upper_chest x thigh_l");
            assert_eq!(
                self_penetration(&body, &state, &leg_pairs(&body, &all)),
                0.0
            );
        }
    }

    /// `RIG-8`, measurement three of five: **`RIG-8` option one, and the hole in it.** A
    /// per-joint bound on *adduction only*, abduction left at the shipped 45°, is strictly
    /// better than `PHY-2`'s symmetric ±3.5°: at 5° of adduction it takes the legs to zero over
    /// the slice on both bodies, where symmetric ±5° left 8.67 mm. `PHY-2`'s narrowing was in
    /// the wrong direction as well as too tight — it also took away the abduction that holds the
    /// legs apart, which is the whole of that 8.67 mm.
    ///
    /// The hole is that it holds over the slice and not over the box. At 6° of adduction the
    /// whole-box sweep reads **13.18 mm** on the reference body; at **0.75°**, which is
    /// adduction all but forbidden and far past anything anatomy would defend, it still reads
    /// **71.41 mm** — because with flexion and twist at range the legs cross in the sagittal
    /// plane with no adduction in the pose at all. A per-joint adduction bound that holds over
    /// the legal set does not exist.
    #[test]
    fn a_per_joint_adduction_bound_holds_over_the_slice_and_not_over_the_box() {
        // Over the slice: the asymmetric bound zeroes the legs on both bodies where the
        // symmetric one of the same size does not.
        for degrees in [6.0f32, 5.0] {
            let rig = hips_adduction_bounded_to(degrees);
            for (body, poses) in [(Body::canonical(), 200usize), (retarget_fixture_body(), 40)] {
                let legs = leg_pairs(&body, &collidable_pairs(&body));
                let (got, pair) = in_limit_sweep(&body, &rig, poses, &legs);
                assert_eq!(got, 0.0, "±{degrees}° of adduction ({pair})");
            }
        }
        let body = Body::canonical();
        let legs = leg_pairs(&body, &collidable_pairs(&body));
        let (symmetric, _) = in_limit_sweep(&body, &hips_bounded_to(5.0), 200, &legs);
        assert!((symmetric - 0.00867).abs() < 1e-5, "{symmetric}");

        // Over the box: it does not hold at any bound, including one anatomy would not accept.
        for (degrees, expect) in [(6.0f32, 0.013176f32), (5.0, 0.025222), (0.75, 0.071413)] {
            let rig = hips_adduction_bounded_to(degrees);
            let (got, pair) = whole_box_sweep(&body, &rig, 200, &legs, None);
            assert!(
                (got - expect).abs() < 1e-5,
                "±{degrees}° read {got} ({pair})"
            );
        }
    }

    /// `RIG-8`, measurement four of five: **`RIG-8` option two, measured, and it has the same
    /// hole.** The contralateral leg bounds one scalar — the two hips' summed adduction, which
    /// is what [`closure`] reads — and that is the one constraint a per-joint box cannot express:
    /// it lets one hip adduct the full 45° when the other abducts out of the way, and forbids the
    /// two approaching each other, which is the anatomy.
    ///
    /// It buys exactly what the per-joint bound buys and no more. Projected onto `closure ≤ 1.5°`
    /// the slice reads **0** on both bodies (89 of 200 poses and 18 of 40 are moved by the
    /// projection, so the sweep is testing the constraint and not avoiding it). Over the whole
    /// box the same bound reads **69.70 mm** on the reference body and 23.27 mm on the fixture,
    /// and bounding the closure to **zero** — the legs may not approach each other at all —
    /// still reads **59.85 mm**. Same reason as the per-joint bound: the crossing that survives
    /// has no adduction in it.
    ///
    /// So the concept that is right about the anatomy is not right about the number, and it would
    /// cost a constraint `limits::project` and `mocap-rl`'s per-joint action box cannot represent.
    /// That is why `RIG-8` did not take it either.
    #[test]
    fn the_inter_limb_closure_bound_has_the_same_hole_as_the_per_joint_one() {
        let rig = mocap_rig::Rig::canonical();
        for (body, poses, moved, whole) in [
            (Body::canonical(), 200usize, 89, 0.069696f32),
            (retarget_fixture_body(), 40, 18, 0.023271),
        ] {
            let legs = leg_pairs(&body, &collidable_pairs(&body));
            let theta = 1.5f32.to_radians();

            // Over the slice the bound holds, and it is doing work: count the poses it moves.
            let mut rng = Lcg(97);
            let (mut worst, mut touched) = (0.0f32, 0);
            for _ in 0..poses {
                let mut pose = random_pose(&rig, &mut rng, 0.3);
                if bound_closure(&rig, &mut pose, theta) {
                    touched += 1;
                }
                let state = BodyState::from_pose(&body, &pose);
                worst = worst.max(self_penetration(&body, &state, &legs));
            }
            assert_eq!((worst, touched), (0.0, moved));

            // Over the box it does not, and bounding the closure to zero does not either.
            let (got, pair) = whole_box_sweep(&body, &rig, poses, &legs, Some(theta));
            assert!((got - whole).abs() < 1e-5, "{got} ({pair})");
            let (got, pair) = whole_box_sweep(&body, &rig, poses, &legs, Some(0.0));
            let zeroed = if poses == 200 { 0.059851 } else { 0.023271 };
            assert!((got - zeroed).abs() < 1e-5, "{got} ({pair})");
        }
    }

    /// `RIG-8`, measurement five of five: **the rest pose is not penetration-free either, and
    /// `collidable_pairs` reads zero at rest by excluding what overlaps there.** Of the body's
    /// 1326 link pairs, **63** overlap in the rest pose and are excluded, leaving the 1263 the
    /// measure uses; the deepest of the 63 is `chest x upper_chest` at **0.29174 m** (0.32892 m
    /// on the fixture), and the two thighs overlap by **6.94 mm** (7.82 mm) standing still.
    ///
    /// That is the convention the measure rests on, written down as a number: "absolute
    /// self-penetration" is a figure about a chosen pair set, not a geometric fact about the
    /// body, and the deepest overlap this body carries is one it carries at rest. An absolute
    /// gate (`RET-2`) that admitted a legal tuck would have to sit above 0.19142 m, which
    /// excludes nothing it was raised to catch — so the gate is closed as unreachable rather
    /// than set at the 8.48 mm `PHY-2` measured for a bound that is not being taken.
    #[test]
    fn the_rest_pose_overlaps_sixty_three_of_its_own_link_pairs() {
        for (body, deepest_expect, thighs_expect) in [
            (Body::canonical(), 0.29174f32, 0.006936f32),
            (retarget_fixture_body(), 0.32892, 0.007820),
        ] {
            let all: Vec<(usize, usize)> = (0..body.links.len())
                .flat_map(|a| ((a + 1)..body.links.len()).map(move |b| (a, b)))
                .collect();
            assert_eq!(all.len(), 1326);
            assert_eq!(collidable_pairs(&body).len(), 1263);
            let state = BodyState::from_pose(&body, &rest_pose(&body.rig));
            let overlapping: Vec<(f32, String)> = all
                .iter()
                .map(|p| (self_penetration(&body, &state, &[*p]), pair_name(&body, *p)))
                .filter(|(d, _)| *d > 0.0)
                .collect();
            assert_eq!(overlapping.len(), 63);
            assert_eq!(all.len() - overlapping.len(), 1263);
            let (deepest, pair) = overlapping
                .iter()
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .expect("63 of them");
            assert!(
                (deepest - deepest_expect).abs() < 1e-4,
                "{deepest} ({pair})"
            );
            assert_eq!(pair, "chest x upper_chest");
            let thighs = (link_of(&body, "thigh_l"), link_of(&body, "thigh_r"));
            let got = self_penetration(&body, &state, &[thighs]);
            assert!((got - thighs_expect).abs() < 1e-5, "{got}");
            // And the rest pose still reads exactly zero over the set the measure uses.
            assert_eq!(
                self_penetration(&body, &state, &collidable_pairs(&body)),
                0.0
            );
        }
    }

    #[test]
    fn a_planted_foot_does_not_skate() {
        let (body, state) = standing();
        let c = foot_contacts(&body, &state);
        assert_eq!(foot_skate(&body, &state, &state, &c), 0.0);
        assert_eq!(foot_skate(&body, &state, &state, &[]), 0.0);
    }

    #[test]
    fn a_one_centimetre_slide_is_one_centimetre_of_skate() {
        let (body, state) = standing();
        let mut moved = state.clone();
        moved.root.translation[0] += 0.01;
        let c = foot_contacts(&body, &moved);
        let skate = foot_skate(&body, &state, &moved, &c);
        assert!((skate - 0.01).abs() < 1e-5, "{skate}");
    }

    #[test]
    fn vertical_movement_is_not_skate() {
        let (body, state) = standing();
        let mut moved = state.clone();
        moved.root.translation[1] += 0.05;
        let c = foot_contacts(&body, &moved);
        assert!(foot_skate(&body, &state, &moved, &c) < 1e-5);
    }

    #[test]
    fn a_body_above_the_ground_does_not_penetrate_it() {
        let (body, mut state) = standing();
        state.root.translation[1] += 1.0;
        assert_eq!(penetration_depth(&body, &state, 0.0), 0.0);
    }

    /// Since `PHY-1` the rest pose stands *on* the plane rather than 4.7 cm inside it. Since
    /// `PHY-11` its lowest point is the **heel pad**, whose lowest point at rest is the rig's heel
    /// marker by construction -- and Rigify places that marker 0.33 µm *under* `y = 0`, so the
    /// base reads **3.2e-7 m** rather than the 13 µm of toe-box clearance it read before. That is
    /// the marker's own floating-point error, inherited on purpose: the pad is where the rig says
    /// the heel is, not where a round number would put it. Sinking the body 2 cm then reads 2 cm
    /// plus that hair.
    #[test]
    fn sinking_a_body_into_the_ground_shows_up_as_penetration() {
        let (body, mut state) = standing();
        let base = penetration_depth(&body, &state, 0.0);
        assert!(
            base > 0.0 && base < 1e-6,
            "the heel's sub-micron dip: {base}"
        );
        let offset = crate::grounding::ground_offset_state(&body, &state, 0.0);
        assert!(
            (offset - base).abs() < 1e-9,
            "offset {offset} is the lift that grounds it"
        );
        state.root.translation[1] -= 0.02;
        let deeper = penetration_depth(&body, &state, 0.0);
        assert!((deeper - (0.02 + base)).abs() < 1e-5, "{base} -> {deeper}");
    }

    #[test]
    fn a_centre_of_mass_over_the_feet_has_a_positive_margin() {
        let (body, state) = standing();
        let com = body.centre_of_mass(&state.world(&body));
        let c = foot_contacts(&body, &state);
        // Two feet are eight box corners: enough for a polygon with area.
        let m = support_polygon_margin(com, &c);
        assert!(m > 0.0, "{m}");
    }

    #[test]
    fn a_centre_of_mass_outside_the_support_polygon_has_a_negative_margin() {
        let (body, state) = standing();
        let com = body.centre_of_mass(&state.world(&body));
        let c = foot_contacts(&body, &state);
        let out = [com[0] + 1.0, com[1], com[2]];
        let m = support_polygon_margin(out, &c);
        assert!(m < 0.0, "{m}");
        // The margin is a distance: a metre out of a polygon tens of centimetres wide.
        assert!(m > -1.2 && m < -0.5, "{m}");
    }

    #[test]
    fn with_no_contacts_nothing_supports_the_body() {
        assert_eq!(support_polygon_margin([0.0; 3], &[]), f32::NEG_INFINITY);
    }

    #[test]
    fn a_single_contact_supports_only_the_point_under_it() {
        let c = [ContactPoint {
            link: 0,
            position: [1.0, 0.0, 2.0],
            normal: [0.0, 1.0, 0.0],
            force: 1.0,
            depth: 0.0,
        }];
        assert!((support_polygon_margin([1.0, 1.0, 2.0], &c) - 0.0).abs() < 1e-6);
        assert!((support_polygon_margin([1.3, 1.0, 2.0], &c) + 0.3).abs() < 1e-5);
    }

    #[test]
    fn the_rest_pose_has_not_fallen() {
        let (body, state) = standing();
        assert!(!fallen(&body, &state, &FallOptions::default()));
        for h in [1.5f32, 1.9] {
            let b = Body::build(
                &mocap_rig::Rig::canonical(),
                &crate::BodyDesc::canonical(),
                &Subject {
                    height_m: h,
                    ..Subject::default()
                },
            )
            .expect("builds");
            let s = BodyState::from_pose(&b, &rest_pose(&b.rig));
            assert!(!fallen(&b, &s, &FallOptions::default()), "{h}");
        }
    }

    #[test]
    fn a_root_on_the_floor_has_fallen() {
        let (body, mut state) = standing();
        state.root.translation[1] = 0.05;
        assert!(fallen(&body, &state, &FallOptions::default()));
    }

    #[test]
    fn a_body_tipped_past_the_tilt_limit_has_fallen() {
        let (body, mut state) = standing();
        let tipped = Quat::from_axis_angle([1.0, 0.0, 0.0], 1.4) * state.root.rotation;
        state.set_root_world(&body, tipped);
        assert!((root_tilt(&body, &state) - 1.4).abs() < 1e-3);
        assert!(fallen(&body, &state, &FallOptions::default()));
        // The same tilt is fine when the options allow it.
        let lenient = FallOptions {
            max_tilt: 2.0,
            ..FallOptions::default()
        };
        assert!(!fallen(&body, &state, &lenient));
    }

    #[test]
    fn the_centre_of_pressure_sits_between_evenly_loaded_feet() {
        let (body, state) = standing();
        let c = foot_contacts(&body, &state);
        let cop = centre_of_pressure(&c).expect("there are contacts");
        assert!(cop[0].abs() < 1e-3, "{cop:?}");
        assert_eq!(centre_of_pressure(&[]), None);
    }

    #[test]
    fn the_rest_pose_exceeds_no_limit() {
        let (body, state) = standing();
        assert!(limit_excess(&body, &state) < 1e-4);
    }

    #[test]
    fn a_contact_normal_is_a_unit_vector() {
        let (body, state) = standing();
        for c in foot_contacts(&body, &state) {
            assert!(is_unit(c.normal));
        }
        assert!(!is_unit([0.0, 2.0, 0.0]));
    }

    #[test]
    fn the_rest_root_height_is_about_half_the_subject() {
        let body = Body::canonical();
        let h = rest_root_height(&body);
        let subject = Subject::default().height_m;
        assert!(h > 0.4 * subject && h < 0.65 * subject, "{h}");
        let w = body.centre_of_mass(&BodyState::rest(&body).world(&body));
        assert!(distance(w, [0.0; 3]) > 0.0);
    }
}
