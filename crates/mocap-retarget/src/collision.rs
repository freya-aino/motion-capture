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
//! Self-penetration used to be the one measure `mocap_physics` did not have, so this module
//! defined it. `PHY-3` promoted it, and [`self_penetration`] is now one line onto
//! `mocap_physics::metrics::self_penetration` exactly as [`ground_penetration`] is one line
//! onto `penetration_depth` - the measure lives next to the body it measures, and the
//! workspace has one definition of it. The agreement was asserted before the local copy went:
//! over five bodies (the source body, an equal-proportion clone, the Mixamo fixture and 1.2x
//! legs / 0.8x arms) and 41 poses each, the two read **bit-identical** depths and identical
//! pair sets (SPEC.md, "Measurement notes").
//!
//! Which link pairs may collide is decided once, in the rest pose
//! ([`mocap_physics::metrics::collidable_pairs`], re-exported here as [`collidable_pairs`] so
//! the stage's own call sites read in one vocabulary): the spheres are coarse, and
//! neighbouring links (upper arm and forearm, the two thighs at the hip) overlap at rest by
//! construction. Excluding exactly the pairs that already overlap at rest makes the rest pose
//! read zero. The set is a property of the *body*, not of the rig: the canonical, clone and
//! Mixamo bodies all carry 1263 pairs, while 1.2x legs carry 1261 and 0.8x arms 1267.
//!
//! What stays here is stage 6's machinery, which the metric is not: [`Overlap`] carries the
//! separation axis and the two local sphere centres a pass needs to push a pair apart,
//! [`overlaps`] enumerates every overlapping pair rather than reducing them to a maximum, and
//! [`relieved`] turns one into solver goals. A test pins that arithmetic to the shared metric,
//! so the depth stage 6 acts on cannot drift from the depth it is judged by.
//!
//! That is *not* the same as the rest pose being penetration-free (see SPEC.md, "Measurement
//! notes"). A legal canonical pose can still read several centimetres of self-penetration -
//! crossed legs put the thigh and shin capsules of the two sides through each other, up to
//! 0.136 m over in-limit random poses - which is `PHY-2`, and not the retarget's doing. So
//! depth is only ever compared *against the source*: [`source_body`] measures the same
//! quantity on the canonical rig with the same stand-ins, and stage 6 relaxes only what the
//! retarget added on top of it.
//!
//! The stand-ins are weaker than that number makes them look, and `PHY-2` measured how:
//! `Shape::contact_spheres` samples a capsule only at its two ends, so once the legs are
//! mirrored past about 15 degrees of hip adduction the end spheres pass each other while the
//! shafts still cross, and the measure reads **zero** on a pose that visibly interpenetrates.
//! 0.136 m is therefore a *floor* on the worst in-limit overlap, not a measure of it. Every
//! penetration figure in this crate rests on that stand-in, stage 6's accept/reject decisions
//! included: the stage can promise that the number it measures does not get worse, not that
//! the character does not interpenetrate.
//!
//! *Ground* penetration used to be the other half of that note: the canonical body read
//! 0.053 m standing at rest, because the foot box reached further below the ankle than the
//! ankle stood above the floor. `PHY-1` fixed the body and gave the workspace one definition
//! of grounded, in `mocap_physics::grounding`; this crate has never carried its own, and the
//! rest-pose figure is now zero, with 1.49e-5 m of clearance under the toe box. The absolute
//! gate that bought is in [`crate::cleanup`] and is `RET-2`'s ground half, the whole of what
//! was left of it: a legal, grounded pose on a conformant target comes out of stage 6 within a
//! millimetre of the floor, measured 1.17346644e-7 m. `RIG-8` closed the self half as
//! unreachable, having measured that no limit box makes a legal pose penetration-free (whole
//! legal box 0.17220 m on the canonical body and 0.19142 m on this crate's fixture, a named
//! legal tuck 0.11526 m / 0.12996 m, 63 of 1326 link pairs overlapping at rest), and the
//! stand-in above reads zero on a deep crossing in any case. So in self-penetration this stage
//! asserts non-increasing depth not until something lands, but because that is the strongest
//! thing the measure supports.

use crate::TargetRig;
use mocap_core::math::{Vec3, add, distance, scale, sub};
use mocap_physics::body::{ActuatedJoint, Link, Shape};
use mocap_physics::{Body, BodyState};
use mocap_rig::kinematics::WorldPose;
use mocap_rig::rig::Rig;

/// Depth below which an overlap is noise rather than a penetration, in metres.
///
/// The shared metric's own threshold, not a second copy of it: stage 6 discards the same
/// overlaps the number it is judged by discards.
pub const TOLERANCE: f32 = mocap_physics::metrics::SELF_PENETRATION_TOLERANCE;

/// Which link pairs the metric measures, from `mocap_physics` (see the module docs).
pub use mocap_physics::metrics::collidable_pairs;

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
            pads: l
                .pads
                .iter()
                .map(|(c, pr)| (scale(*c, r), pr * r))
                .collect(),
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

/// Deepest overlap between the spheres of links `a` and `b`, if they overlap at all.
///
/// Stage 6 needs the axis and the two local centres, which a maximum over depths cannot carry,
/// so the pairwise arithmetic is here; the *measure* is `mocap_physics`'. The two are pinned
/// together by `the_overlaps_stage_6_acts_on_are_the_depth_it_is_judged_by`.
fn deepest(body: &Body, w: &WorldPose, a: usize, b: usize) -> Option<Overlap> {
    let (la, lb) = (&body.links[a], &body.links[b]);
    let mut worst: Option<Overlap> = None;
    for (ca, ra) in la.contact_spheres() {
        let pa = w.point(la.joint, ca);
        for (cb, rb) in lb.contact_spheres() {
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

/// Self-penetration of a pose, through `mocap_physics::metrics::self_penetration`.
///
/// Takes the pose rather than its [`WorldPose`] so that it reads like [`ground_penetration`]
/// beside it; the shared metric does its own forward kinematics, which costs stage 6 one extra
/// `fk` per candidate it measures.
pub fn self_penetration(
    body: &Body,
    pose: &mocap_core::pose::Pose,
    pairs: &[(usize, usize)],
) -> f32 {
    mocap_physics::metrics::self_penetration(body, &BodyState::from_pose(body, pose), pairs)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use mocap_rig::Group;
    use mocap_rig::kinematics::{fk, rest_pose};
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
            let pose = rest_pose(&t.rig);
            assert_eq!(self_penetration(&body, &pose, &pairs), 0.0);
            let w = fk(&t.rig, &pose);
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
        assert!(mocap_physics::metrics::is_unit(o.axis), "{:?}", o.axis);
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
            let (rig, _t, body, pairs) = setup(armature);
            assert_eq!(pairs, src_pairs, "the same links, so the same pairs");
            let mut rng = Lcg(97);
            for _ in 0..20 {
                let pose = random_pose(&rig, &mut rng, 0.3);
                let a = self_penetration(&src, &pose, &src_pairs);
                let b = self_penetration(&body, &pose, &pairs);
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

    /// Measurement note, re-measured for `PHY-1`: the source body no longer stands inside the
    /// floor at rest. It read **0.053 m** of ground penetration on the old foot and toe boxes;
    /// with the boxes that fit it reads **exactly 0**, and grounding it would *drop* it by
    /// 1.49e-5 m — the clearance of the toe box's lowest corner, not a tolerance anyone chose.
    /// What stage 6 can assert of *self*-penetration is still only *non-increasing*: `RIG-8`
    /// closed that half of `RET-2` as unreachable. The ground half is this figure, and reachable.
    #[test]
    fn the_source_body_stands_on_the_floor_at_rest_rather_than_inside_it() {
        let rig = Rig::canonical();
        let body = source_body(&rig);
        let pose = rest_pose(&rig);
        // Since `PHY-11` the lowest point is the heel pad, resting on the rig's heel marker --
        // which Rigify places 0.33 µm under the plane; scaled onto this body, 0.38 µm. So the
        // figure is no longer exactly 0 but the marker's own float error, and grounding would
        // *lift* by it rather than drop by the toe box's 1.49e-5 m.
        let depth = ground_penetration(&body, &pose, 0.0);
        assert!(
            depth > 0.0 && depth < 1e-6,
            "the heel's sub-micron dip, got {depth}"
        );
        let offset = mocap_physics::grounding::ground_offset(&body, &pose, 0.0);
        assert!(
            (offset - depth).abs() < 1e-9,
            "the note says +3.8e-7 m, got {offset}"
        );
    }

    /// The agreement `PHY-1` is for: this crate's own fixtures ground to exactly the offset
    /// `mocap_physics::grounding` returns, because there is one definition and this crate does
    /// not carry a second one. The offset is also what ground penetration is, clamped at zero.
    #[test]
    fn this_crates_bodies_ground_through_the_physics_definition() {
        let rig = Rig::canonical();
        let mut bodies = vec![(source_body(&rig), rig.clone())];
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let (_, t, body, _) = setup(armature);
            bodies.push((body, t.rig.clone()));
        }
        for (body, rig) in &bodies {
            let mut pose = rest_pose(rig);
            pose.root_position[1] -= 0.11;
            let offset = mocap_physics::grounding::ground_offset(body, &pose, 0.0);
            assert!((offset - 0.11).abs() < 1e-3, "{offset}");
            assert_eq!(ground_penetration(body, &pose, 0.0), offset.max(0.0));
            let applied = mocap_physics::grounding::ground(body, &mut pose, 0.0);
            assert_eq!(applied, offset);
            let after = ground_penetration(body, &pose, 0.0);
            assert!(after < 1e-3, "{after}");
        }
    }

    /// `RET-6`: the depth stage 6 acts on and the depth it is judged by are one number. The
    /// metric is `mocap_physics`', but [`overlaps`] keeps its own pairwise arithmetic for the
    /// separation axis, so the maximum over its overlaps is asserted to be exactly the metric.
    /// This is the agreement test the local copy was deleted behind: before the deletion the
    /// two definitions read **bit-identical** depths (difference exactly 0.0, not merely within
    /// a last bit) over the source body, an equal-proportion clone, the Mixamo fixture and the
    /// 1.2x-leg and 0.8x-arm bodies, 41 poses each, with identical pair sets.
    #[test]
    fn the_overlaps_stage_6_acts_on_are_the_depth_it_is_judged_by() {
        let rig = Rig::canonical();
        let mut bodies = vec![source_body(&rig)];
        for armature in [
            rig.clone(),
            fixture::mixamo(&rig),
            fixture::proportioned(&rig, Group::Leg, 1.2),
            fixture::proportioned(&rig, Group::Arm, 0.8),
        ] {
            let t = TargetRig::automapped(&rig, armature).expect("a clone conforms");
            bodies.push(target_body(&t));
        }
        let mut v = Vec::new();
        for body in &bodies {
            let pairs = collidable_pairs(body);
            let brig = body.rig.clone();
            let mut rng = Lcg(97);
            for i in 0..41 {
                let pose = if i == 0 {
                    rest_pose(&brig)
                } else {
                    random_pose(&brig, &mut rng, 0.3)
                };
                overlaps(body, &fk(&brig, &pose), &pairs, &mut v);
                let mine = v.iter().map(|o| o.depth).fold(0.0, f32::max);
                assert_eq!(mine, self_penetration(body, &pose, &pairs), "{i}");
            }
        }
    }

    /// The pair set is a property of the *body*, so a reproportioned target has its own: the
    /// figures `mocap-physics` records for the canonical and the fixture body (1263 pairs,
    /// 0.13576 m over the in-limit sweep) are this crate's figures too, and the pinned counts
    /// are what would fail if a shape moved under either crate.
    #[test]
    fn the_shared_metric_reads_this_crates_recorded_figures() {
        let rig = Rig::canonical();
        let src = source_body(&rig);
        assert_eq!(collidable_pairs(&src).len(), 1263);
        for (armature, want) in [
            (rig.clone(), 1263),
            (fixture::mixamo(&rig), 1263),
            (fixture::proportioned(&rig, Group::Leg, 1.2), 1261),
            (fixture::proportioned(&rig, Group::Arm, 0.8), 1267),
        ] {
            let (_, _, body, pairs) = setup(armature);
            assert_eq!(pairs.len(), want, "{}", body.rig.name);
        }
        // The in-limit sweep maximum `mocap-physics` records against this crate's fixture.
        let pairs = collidable_pairs(&src);
        let mut rng = Lcg(97);
        let mut worst = 0.0f32;
        for _ in 0..40 {
            worst = worst.max(self_penetration(
                &src,
                &random_pose(&rig, &mut rng, 0.3),
                &pairs,
            ));
        }
        assert!((worst - 0.13576).abs() < 1e-5, "{worst}");
    }
}
