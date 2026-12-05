//! Root and scale (SPEC.md, "Solve" stage 2).
//!
//! Root height and translation are scaled by the leg-length ratio (hip height as a fallback),
//! and the contact track is scaled with them so the world the target stands in is the same
//! world, just resized. Stride is *not* produced by this scaling: it comes out of the effector
//! re-solve (stage 3), which this stage only has to leave consistent.

use crate::TargetRig;
use mocap_core::math::scale;
use mocap_core::pose::{Contact, Pose};
use mocap_rig::rig::Rig;

/// Bones whose rest lengths make up one leg, hip to ankle.
const LEG: [&str; 2] = ["thigh_l", "shin_l"];
const LEG_R: [&str; 2] = ["thigh_r", "shin_r"];

/// Rest leg length (hip to ankle), averaged over the sides that exist.
pub fn leg_length(rig: &Rig) -> f32 {
    let side = |names: &[&str; 2]| -> Option<f32> {
        let v: f32 = names
            .iter()
            .filter_map(|n| crate::joint_index(rig, n))
            .map(|i| rig.joints[i].length)
            .sum();
        (v > 1e-6).then_some(v)
    };
    let sides: Vec<f32> = [LEG, LEG_R].iter().filter_map(side).collect();
    if sides.is_empty() {
        0.0
    } else {
        sides.iter().sum::<f32>() / sides.len() as f32
    }
}

/// Rest hip height: the root joint's rest head above the ground.
pub fn hip_height(rig: &Rig) -> f32 {
    rig.joints.first().map_or(0.0, |j| j.rest_head[1])
}

/// Target-to-source scale: the leg-length ratio, falling back to hip height when the target's
/// legs are not mapped. 1 when neither can be measured.
pub fn root_scale(canonical: &Rig, target: &TargetRig) -> f32 {
    let src = leg_length(canonical);
    let sides: Vec<f32> = [LEG, LEG_R]
        .iter()
        .map(|n| target.chain_length(n))
        .filter(|v| *v > 1e-6)
        .collect();
    let dst = if sides.is_empty() {
        0.0
    } else {
        sides.iter().sum::<f32>() / sides.len() as f32
    };
    if src > 1e-6 && dst > 1e-6 {
        return dst / src;
    }
    let (sh, dh) = (hip_height(canonical), hip_height(&target.rig));
    if sh > 1e-6 && dh > 1e-6 { dh / sh } else { 1.0 }
}

/// Scale the root translation of `out` (already carrying `pose`'s root) by [`root_scale`].
///
/// The whole translation is scaled, not just the height: a target with 1.2x legs stands 1.2x
/// higher *and* covers 1.2x the ground per step, which is what keeps a walk looking the same.
pub fn scale_root(canonical: &Rig, target: &TargetRig, pose: &Pose, out: &mut Pose) {
    let s = root_scale(canonical, target);
    out.root_position = scale(pose.root_position, s);
}

/// The source contact track in the target's world: positions scaled by the same factor.
pub fn scale_contacts(s: f32, contacts: &[Contact]) -> Vec<Contact> {
    contacts
        .iter()
        .map(|c| Contact {
            effector: c.effector.clone(),
            position: scale(c.position, s),
            confidence: c.confidence,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::rotation::transfer_rotations;
    use mocap_core::math::distance;
    use mocap_rig::Group;
    use mocap_rig::kinematics::{fk, rest_pose};
    use mocap_rig::testutil::{Lcg, random_pose};

    fn target(armature: Rig) -> (Rig, TargetRig) {
        let rig = Rig::canonical();
        let t = TargetRig::automapped(&rig, armature).expect("a clone conforms");
        (rig, t)
    }

    #[test]
    fn equal_proportions_leave_the_root_exactly_where_it_was() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let (rig, dst) = target(armature);
            assert_eq!(root_scale(&rig, &dst), 1.0);
            let mut rng = Lcg(31);
            let mut out = rest_pose(&dst.rig);
            for _ in 0..20 {
                let pose = random_pose(&rig, &mut rng, 0.6);
                transfer_rotations(&rig, &dst, &pose, &mut out);
                scale_root(&rig, &dst, &pose, &mut out);
                assert_eq!(out.root_position, pose.root_position, "pelvis");
            }
        }
    }

    #[test]
    fn a_longer_legged_target_sits_at_the_same_multiple_of_the_rest_root_height() {
        let rig = Rig::canonical();
        let (rig, dst) = target(fixture::proportioned(&rig, Group::Leg, 1.2));
        assert!((root_scale(&rig, &dst) - 1.2).abs() < 1e-5, "leg ratio");
        let pose = rest_pose(&rig);
        let mut out = rest_pose(&dst.rig);
        scale_root(&rig, &dst, &pose, &mut out);
        let rest_height = hip_height(&rig);
        assert!(
            (out.root_position[1] - 1.2 * rest_height).abs() < 1e-5,
            "pelvis"
        );
        // Horizontal translation scales with it, so stride stays proportional.
        let mut walked = pose.clone();
        walked.root_position = [0.5, rest_height, -1.0];
        scale_root(&rig, &dst, &walked, &mut out);
        assert!(
            distance(out.root_position, [0.6, 1.2 * rest_height, -1.2]) < 1e-5,
            "pelvis"
        );
    }

    #[test]
    fn contacts_scale_by_the_same_factor_as_the_root() {
        let rig = Rig::canonical();
        let (rig, dst) = target(fixture::proportioned(&rig, Group::Leg, 1.2));
        let s = root_scale(&rig, &dst);
        let pose = rest_pose(&rig);
        let w = fk(&rig, &pose);
        let foot = rig.idx("foot_l");
        let contacts = vec![Contact {
            effector: "ik_foot_l".into(),
            position: w.heads[foot],
            confidence: 1.0,
        }];
        let scaled = scale_contacts(s, &contacts);
        let mut out = rest_pose(&dst.rig);
        scale_root(&rig, &dst, &pose, &mut out);
        // The foot-to-root offset keeps its proportion, so a planted foot stays planted
        // relative to the body rather than drifting under it.
        let before = distance(contacts[0].position, pose.root_position);
        let after = distance(scaled[0].position, out.root_position);
        assert!((after - s * before).abs() < 1e-5, "ik_foot_l");
        assert_eq!(scaled[0].effector, "ik_foot_l");
        assert_eq!(scaled[0].confidence, 1.0);
    }

    #[test]
    fn hip_height_is_the_fallback_when_the_legs_are_not_mapped() {
        let rig = Rig::canonical();
        // A legless armature is not conformant, so measure the fallback directly.
        assert!(
            (hip_height(&rig) - rig.joints[0].rest_head[1]).abs() < 1e-6,
            "pelvis"
        );
        let short = rig.with_proportions(&mocap_rig::rig::Proportions {
            scale: 0.5,
            ..Default::default()
        });
        assert!(hip_height(&short) < hip_height(&rig), "pelvis");
        assert_eq!(
            leg_length(&fixture::without(
                &rig,
                &["thigh_l", "shin_l", "thigh_r", "shin_r"]
            )),
            0.0
        );
    }

    #[test]
    fn leg_length_averages_the_two_sides() {
        let rig = Rig::canonical();
        let want =
            rig.joint("thigh_l").expect("thigh").length + rig.joint("shin_l").expect("shin").length;
        assert!((leg_length(&rig) - want).abs() < 1e-5, "thigh_l");
    }
}
