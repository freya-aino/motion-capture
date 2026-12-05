//! The collision stand-in for a target skeleton, and the self-penetration measure stage 6
//! works against.
//!
//! `mocap_physics::Body::build` resolves the shipped segment table by *canonical* bone name
//! through `Rig::index`, which a target rig must never be asked (see the index note in the
//! crate docs: a renamed target keeps a stale lookup table). A target's body is therefore
//! *derived* rather than built: [`target_body`] remaps the canonical body's links onto the
//! target's joints through the bone mapping and scales each link's shape by the mapped bone's
//! length ratio. The result is an ordinary [`Body`], so `mocap_physics::metrics` -
//! [`penetration_depth`](mocap_physics::metrics::penetration_depth), `foot_skate`,
//! `support_polygon_margin` - applies to a target pose unchanged.
//!
//! Self-penetration is the one measure `mocap_physics` does not have: its `penetration_depth`
//! is the ground plane only. [`self_penetration`] therefore lives here, over the very same
//! `Shape::contact_spheres` stand-ins the physics crate measures the ground with, so the two
//! numbers are commensurable.
//!
//! Which link pairs may collide is decided once, in the rest pose ([`collidable_pairs`]): the
//! spheres are coarse, and neighbouring links (upper arm and forearm, the two thighs at the
//! hip) overlap at rest by construction. Excluding exactly the pairs that already overlap at
//! rest makes the rest pose read zero.
//!
//! That is *not* the same as the rest pose being penetration-free, and two measurements say so
//! (see SPEC.md, "Measurement notes"). A legal canonical pose can still read several
//! centimetres of self-penetration - crossed legs put the thigh and shin capsules of the two
//! sides through each other, up to 0.136 m over in-limit random poses - and the canonical body
//! reads 0.053 m of *ground* penetration standing at rest, because the foot capsule's radius
//! is larger than the ankle's height. Neither is the retarget's doing. So depth is only ever
//! compared *against the source*: [`source_body`] measures the same quantity on the canonical
//! rig with the same stand-ins, and stage 6 relaxes only what the retarget added on top of it.

use crate::TargetRig;
use mocap_core::math::{Vec3, add, distance, length, scale, sub};
use mocap_physics::body::{ActuatedJoint, Link, Shape};
use mocap_physics::{Body, BodyState};
use mocap_rig::kinematics::{WorldPose, fk, rest_pose};
use mocap_rig::rig::Rig;

/// Depth below which an overlap is noise rather than a penetration, in metres.
pub const TOLERANCE: f32 = 1e-4;

/// One overlapping pair of collision spheres, as stage 6 needs it to push them apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overlap {
    pub joint_a: usize,
    /// Centre of `a`'s sphere in `joint_a`'s bone frame.
    pub local_a: Vec3,
    pub joint_b: usize,
    pub local_b: Vec3,
    /// Unit separation axis, pointing from `b` to `a`.
    pub axis: Vec3,
    /// How far the two spheres overlap, in metres.
    pub depth: f32,
}

/// The canonical body's links on the target's joints, shapes scaled by the bone-length ratio.
///
/// Links whose bone the mapping does not reach are dropped, so a target that maps only part of
/// the skeleton gets a partial body rather than a wrong one. The derived body carries
/// `desc_hash = 0`: it was not built from a description and a subject, so it must never be
/// used to decide whether an RL policy may be replayed on it.
pub fn target_body(target: &TargetRig) -> Body {
    derived_body(&target.rig, |s| target.target(s))
}

/// The same derivation for the *source* side: the canonical body on `canonical`'s own joints.
///
/// Built the same way as [`target_body`] rather than with `Body::canonical()` directly, so the
/// two are scaled against the same reference and their depths are comparable even when the
/// incoming canonical rig carries proportions of its own.
pub fn source_body(canonical: &Rig) -> Body {
    derived_body(canonical, Some)
}

/// `Body::canonical()`'s links remapped onto `rig` through `joint_of`, shapes scaled by the
/// mapped bone's length ratio.
pub fn derived_body(rig: &Rig, joint_of: impl Fn(usize) -> Option<usize>) -> Body {
    let src = Body::canonical();
    let mut links = Vec::with_capacity(src.links.len());
    for l in &src.links {
        let Some(t) = joint_of(l.joint) else {
            continue;
        };
        // `src.rig` is the canonical rig rescaled to the reference subject, so the ratio is
        // measured against it rather than against `Rig::canonical()`.
        let (sl, tl) = (src.rig.joints[l.joint].length, rig.joints[t].length);
        let r = if sl > 1e-6 { tl / sl } else { 1.0 };
        links.push(Link {
            joint: t,
            mass: l.mass * r * r * r,
            com_local: scale(l.com_local, r),
            inertia: l.inertia.map(|i| i * r.powi(5)),
            shape: scaled_shape(l.shape, r),
            bones: l.bones.iter().filter_map(|b| joint_of(*b)).collect(),
        });
    }
    let mut joints = Vec::with_capacity(links.len());
    for l in &links {
        if rig.joints[l.joint].parent.is_none() {
            continue;
        }
        if let Some(a) = src
            .joints
            .iter()
            .find(|a| joint_of(a.joint) == Some(l.joint))
        {
            joints.push(ActuatedJoint {
                joint: l.joint,
                ..*a
            });
        }
    }
    Body {
        rig: rig.clone(),
        total_mass: links.iter().map(|l| l.mass).sum(),
        links,
        joints,
        desc_hash: 0,
    }
}

fn scaled_shape(s: Shape, r: f32) -> Shape {
    match s {
        Shape::Capsule { radius, length } => Shape::Capsule {
            radius: radius * r,
            length: length * r,
        },
        Shape::Sphere { radius } => Shape::Sphere { radius: radius * r },
        Shape::Box { half } => Shape::Box {
            half: half.map(|h| h * r),
        },
    }
}

/// Link pairs whose shapes do not already overlap in `body`'s rest pose (see the module docs).
pub fn collidable_pairs(body: &Body) -> Vec<(usize, usize)> {
    let w = fk(&body.rig, &rest_pose(&body.rig));
    let mut pairs = Vec::new();
    for a in 0..body.links.len() {
        for b in (a + 1)..body.links.len() {
            if deepest(body, &w, a, b).is_none() {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// Deepest overlap between the spheres of links `a` and `b`, if they overlap at all.
fn deepest(body: &Body, w: &WorldPose, a: usize, b: usize) -> Option<Overlap> {
    let (la, lb) = (&body.links[a], &body.links[b]);
    let mut worst: Option<Overlap> = None;
    for (ca, ra) in la.shape.contact_spheres(la.com_local) {
        let pa = w.point(la.joint, ca);
        for (cb, rb) in lb.shape.contact_spheres(lb.com_local) {
            let pb = w.point(lb.joint, cb);
            let d = distance(pa, pb);
            let depth = ra + rb - d;
            if depth <= TOLERANCE {
                continue;
            }
            // Coincident centres have no separation axis; push along +Y so a pass still moves.
            let axis = if d > 1e-6 {
                scale(sub(pa, pb), 1.0 / d)
            } else {
                [0.0, 1.0, 0.0]
            };
            if worst.is_none_or(|o| depth > o.depth) {
                worst = Some(Overlap {
                    joint_a: la.joint,
                    local_a: ca,
                    joint_b: lb.joint,
                    local_b: cb,
                    axis,
                    depth,
                });
            }
        }
    }
    worst
}

/// Every overlapping pair in `pairs`, deepest sphere pair per link pair, into `out`.
pub fn overlaps(body: &Body, w: &WorldPose, pairs: &[(usize, usize)], out: &mut Vec<Overlap>) {
    out.clear();
    out.extend(pairs.iter().filter_map(|(a, b)| deepest(body, w, *a, *b)));
}

/// Deepest self-penetration over `pairs`, in metres; zero when nothing overlaps.
pub fn self_penetration(body: &Body, w: &WorldPose, pairs: &[(usize, usize)]) -> f32 {
    pairs
        .iter()
        .filter_map(|(a, b)| deepest(body, w, *a, *b))
        .map(|o| o.depth)
        .fold(0.0, f32::max)
}

/// Ground penetration of a pose, through `mocap_physics::metrics::penetration_depth`.
pub fn ground_penetration(body: &Body, pose: &mocap_core::pose::Pose, ground_y: f32) -> f32 {
    mocap_physics::metrics::penetration_depth(body, &BodyState::from_pose(body, pose), ground_y)
}

/// Where `o`'s two spheres want to be to clear each other, given a relief fraction in `[0, 1]`:
/// `(joint, local point, world goal)` for each side.
pub fn relieved(o: &Overlap, w: &WorldPose, relief: f32) -> [(usize, Vec3, Vec3); 2] {
    let push = scale(o.axis, 0.5 * relief * o.depth);
    [
        (
            o.joint_a,
            o.local_a,
            add(w.point(o.joint_a, o.local_a), push),
        ),
        (
            o.joint_b,
            o.local_b,
            sub(w.point(o.joint_b, o.local_b), push),
        ),
    ]
}

/// Is `axis` a unit vector, as every [`Overlap`] axis is?
pub fn is_unit(axis: Vec3) -> bool {
    (length(axis) - 1.0).abs() < 1e-3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use mocap_rig::Group;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn setup(armature: Rig) -> (Rig, TargetRig, Body, Vec<(usize, usize)>) {
        let rig = Rig::canonical();
        let t = TargetRig::automapped(&rig, armature).expect("a clone conforms");
        let body = target_body(&t);
        let pairs = collidable_pairs(&body);
        (rig, t, body, pairs)
    }

    #[test]
    fn the_derived_body_lands_on_the_targets_own_joints_and_scales_with_its_bones() {
        let rig = Rig::canonical();
        let (_, t, body, _) = setup(fixture::proportioned(&rig, Group::Leg, 1.2));
        assert_eq!(body.rig.name, t.rig.name);
        assert_eq!(
            body.desc_hash, 0,
            "a derived body is not description-backed"
        );
        assert!(body.total_mass > 0.0);
        let plain = target_body(&TargetRig::automapped(&rig, rig.clone()).expect("id"));
        let thigh = t.bone("thigh_l").expect("thigh_l");
        let a = body.link_of_joint(thigh).expect("a thigh link");
        let b = plain.link_of_joint(thigh).expect("a thigh link");
        match (a.shape, b.shape) {
            (Shape::Capsule { length: la, .. }, Shape::Capsule { length: lb, .. }) => {
                assert!((la - 1.2 * lb).abs() < 1e-4, "{la} vs {lb}");
            }
            (x, y) => panic!("expected capsules, got {x:?} and {y:?}"),
        }
        // Every link joint is a target index, and every link is reachable through the mapping.
        for l in &body.links {
            assert!(l.joint < t.len(), "link joint out of range");
            assert!(t.source(l.joint).is_some(), "an undriven link");
        }
    }

    #[test]
    fn a_renamed_target_gets_the_same_body_as_the_canonical_one() {
        let rig = Rig::canonical();
        let (_, _, plain, pp) = setup(rig.clone());
        let (_, _, mixamo, mp) = setup(fixture::mixamo(&rig));
        assert_eq!(plain.links.len(), mixamo.links.len());
        assert_eq!(
            pp, mp,
            "the pairs are structural: renaming cannot move them"
        );
        for (a, b) in plain.links.iter().zip(&mixamo.links) {
            assert_eq!(a.joint, b.joint);
            assert_eq!(a.shape, b.shape);
        }
    }

    #[test]
    fn the_rest_pose_reads_exactly_zero_self_penetration() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::proportioned(&rig, Group::Arm, 0.8)] {
            let (_, t, body, pairs) = setup(armature);
            assert!(!pairs.is_empty(), "some pairs must be collidable");
            let w = fk(&t.rig, &rest_pose(&t.rig));
            assert_eq!(self_penetration(&body, &w, &pairs), 0.0);
            let mut v = Vec::new();
            overlaps(&body, &w, &pairs, &mut v);
            assert!(v.is_empty(), "{v:?}");
        }
    }

    #[test]
    fn an_overlap_reports_a_unit_axis_and_a_relief_that_clears_it() {
        let rig = Rig::canonical();
        let (_, t, body, pairs) = setup(rig.clone());
        // Fold both arms in across the chest until something overlaps.
        let mut pose = rest_pose(&t.rig);
        let mut found = None;
        for k in 1..24 {
            for side in ["l", "r"] {
                let i = t.bone(&format!("upper_arm_{side}")).expect("upper arm");
                let s = if side == "l" { -0.08 } else { 0.08 };
                pose.rotations[i] =
                    mocap_core::math::Quat::from_rotation_vector([0.0, 0.0, s * k as f32]);
            }
            let w = fk(&t.rig, &pose);
            let mut v = Vec::new();
            overlaps(&body, &w, &pairs, &mut v);
            if let Some(o) = v.first() {
                found = Some((*o, w));
                break;
            }
        }
        let (o, w) = found.expect("folding the arms in must overlap something");
        assert!(is_unit(o.axis), "{:?}", o.axis);
        assert!(o.depth > TOLERANCE);
        // Full relief moves the two spheres exactly far enough apart to touch.
        let [(_, _, ga), (_, _, gb)] = relieved(&o, &w, 1.0);
        let before = distance(w.point(o.joint_a, o.local_a), w.point(o.joint_b, o.local_b));
        assert!((distance(ga, gb) - (before + o.depth)).abs() < 1e-5);
    }

    #[test]
    fn ground_penetration_goes_through_the_physics_metric() {
        let rig = Rig::canonical();
        let (_, t, body, _) = setup(rig.clone());
        let mut pose = rest_pose(&t.rig);
        assert_eq!(
            ground_penetration(&body, &pose, -0.2),
            0.0,
            "a rest pose well above the floor"
        );
        // Sink the whole skeleton: the deepest sphere is the one that reports.
        pose.root_position[1] -= 0.3;
        let sunk = ground_penetration(&body, &pose, 0.0);
        assert!(sunk > 0.25, "{sunk}");
    }

    /// The property stage 6 rests on: an equal-proportion target measures *exactly* the same
    /// depth as the source, so there is nothing for it to relieve and the identity survives.
    #[test]
    fn an_equal_proportion_target_measures_the_same_depth_as_the_source() {
        let rig = Rig::canonical();
        let src = source_body(&rig);
        let src_pairs = collidable_pairs(&src);
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let (rig, t, body, pairs) = setup(armature);
            assert_eq!(pairs, src_pairs, "the same links, so the same pairs");
            let mut rng = Lcg(97);
            for _ in 0..20 {
                let pose = random_pose(&rig, &mut rng, 0.3);
                let a = self_penetration(&src, &fk(&rig, &pose), &src_pairs);
                let b = self_penetration(&body, &fk(&t.rig, &pose), &pairs);
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    /// Measurement note: a *legal* canonical pose is not penetration-free. Crossed legs put
    /// the two sides' capsules through each other by as much as 0.136 m over in-limit random
    /// poses, which is why depth is only ever compared against the source.
    #[test]
    fn in_limit_poses_already_self_penetrate_and_it_is_the_legs() {
        let rig = Rig::canonical();
        let (rig, t, body, pairs) = setup(rig.clone());
        let mut rng = Lcg(97);
        let (mut worst, mut deepest_pair) = (0.0f32, String::new());
        let mut v = Vec::new();
        for _ in 0..40 {
            let pose = random_pose(&rig, &mut rng, 0.3);
            overlaps(&body, &fk(&t.rig, &pose), &pairs, &mut v);
            for o in &v {
                if o.depth > worst {
                    worst = o.depth;
                    deepest_pair = format!(
                        "{} x {}",
                        t.rig.joints[o.joint_a].name, t.rig.joints[o.joint_b].name
                    );
                }
            }
        }
        assert!(
            worst > 0.1,
            "the measurement note says 0.136 m, got {worst}"
        );
        assert!(worst < 0.2, "{worst} ({deepest_pair})");
        let legs = ["thigh_l", "thigh_r", "shin_l", "shin_r"];
        let (a, b) = deepest_pair.split_once(" x ").expect("a pair");
        assert!(legs.contains(&a) && legs.contains(&b), "{deepest_pair}");
    }

    /// Measurement note: the canonical body stands 0.053 m *inside* the floor at rest, because
    /// the foot capsule's radius exceeds the ankle's height. Ground penetration can therefore
    /// only be asserted as non-increasing, never as zero.
    #[test]
    fn the_canonical_body_already_penetrates_the_ground_standing_at_rest() {
        let rig = Rig::canonical();
        let body = source_body(&rig);
        let d = ground_penetration(&body, &rest_pose(&rig), 0.0);
        assert!((d - 0.053).abs() < 0.01, "the note says 0.053 m, got {d}");
    }
}
