//! Rotation transfer (SPEC.md, "Solve" stage 1).
//!
//! Transfer happens in the aligned rest frame and in *world* rotations: a driven target bone is
//! given the world rotation `W_s * O_t` of its source bone (with `O_t` the rest offset from
//! [`crate::align`]), and its local rotation falls out of its own parent chain.
//!
//! That is what distributes a bend across differing chain counts for free. If the target has no
//! `upper_chest`, the canonical `upper_chest` bend still shows up in the target, because the
//! *world* rotation of the target's `neck` is pinned to the canonical `neck`'s and the local
//! rotation needed to reach it is computed against the target's actual parent (`chest`). No
//! canonical rotation is dropped, and the total bend over a chain is preserved exactly.
//!
//! Bones the mapping does not drive (twist, roll, tweak helpers) keep their rest rotation, since
//! game engines do not accept them.
//!
//! Joint limits are *not* applied here: stage 1 must be lossless so that the identity case is
//! exact. Clamping is stage 6's job (see SPEC.md, "Limits and cleanup").

use crate::TargetRig;
use mocap_core::math::Quat;
use mocap_core::pose::Pose;
use mocap_rig::kinematics::{WorldPose, fk, local_rotation};
use mocap_rig::rig::Rig;

/// Transfer the local rotations of `pose` (on `src`) onto `out` (on `dst.rig`).
///
/// `out` is resized to the target and its root position is copied across unchanged; scaling the
/// root is [`crate::root::scale_root`]'s job (stage 2).
pub fn transfer_rotations(src: &Rig, dst: &TargetRig, pose: &Pose, out: &mut Pose) {
    let w = fk(src, pose);
    transfer_from_world(dst, &w, pose.root_position, out);
}

/// [`transfer_rotations`] from an already-computed source world pose.
pub fn transfer_from_world(
    dst: &TargetRig,
    w: &WorldPose,
    root_position: [f32; 3],
    out: &mut Pose,
) {
    let n = dst.len();
    out.root_position = root_position;
    out.rotations.clear();
    out.rotations.resize(n, Quat::IDENTITY);
    // Parents precede children, so one forward sweep gives both the world and the local
    // rotation of every target bone.
    let mut world = vec![Quat::IDENTITY; n];
    for t in 0..n {
        let j = &dst.rig.joints[t];
        let parent_world = j.parent.map_or(Quat::IDENTITY, |p| world[p]);
        world[t] = match dst.source(t) {
            Some(s) => (w.rotations[s] * dst.rest_offsets[t]).normalized(),
            // Undriven: hold the rest frame relative to the parent.
            None => (parent_world * j.rest_local).normalized(),
        };
        out.rotations[t] = local_rotation(&dst.rig, t, parent_world, world[t]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    /// Rest-relative world rotation accumulated from `base` to `tip`, i.e. the chain's total bend.
    fn chain_bend(rig: &Rig, w: &WorldPose, base: usize, tip: usize) -> Quat {
        (w.rotations[tip]
            * rig.joints[tip].rest_rotation.inverse()
            * (w.rotations[base] * rig.joints[base].rest_rotation.inverse()).inverse())
        .normalized()
    }

    /// THE identity test (SPEC.md, "Verification"): a same-proportion target reproduces the
    /// input exactly.
    #[test]
    fn a_same_proportion_clone_target_reproduces_every_rotation_exactly() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::mixamo(&rig), fixture::scrambled(&rig)] {
            let dst = TargetRig::automapped(&rig, armature).expect("a clone conforms");
            let mut rng = Lcg(2026);
            let mut out = rest_pose(&dst.rig);
            for _ in 0..20 {
                let pose = random_pose(&rig, &mut rng, 0.6);
                transfer_rotations(&rig, &dst, &pose, &mut out);
                assert_eq!(out.root_position, pose.root_position);
                for (s, t) in dst.pairs() {
                    let name = &rig.joints[s].name;
                    let (got, want) = (out.rotations[t], pose.rotations[s]);
                    assert!(got.angle_to(want) < 1e-3, "{name}");
                    assert!(fixture::angle_between(got, want) < 1e-6, "{name}");
                }
            }
        }
    }

    #[test]
    fn a_renamed_clone_puts_every_bone_in_the_same_world_place() {
        let rig = Rig::canonical();
        let dst = TargetRig::automapped(&rig, fixture::mixamo(&rig)).expect("conforms");
        let mut rng = Lcg(5);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..5 {
            let pose = random_pose(&rig, &mut rng, 0.6);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            let (a, b) = (fk(&rig, &pose), fk(&dst.rig, &out));
            for (s, t) in dst.pairs() {
                assert!(
                    mocap_core::math::distance(a.heads[s], b.heads[t]) < 1e-5,
                    "{}",
                    rig.joints[s].name
                );
            }
        }
    }

    /// Chain redistribution: the canonical three-bone spine's total bend lands in a target that
    /// only has two spine bones.
    #[test]
    fn a_two_bone_spine_target_receives_the_three_bone_spines_total_bend() {
        let rig = Rig::canonical();
        let armature = fixture::without(&rig, &["upper_chest"]);
        let mut mapping = crate::automap(&rig, &armature);
        mapping.retain(|c, t| c == t);
        let dst = TargetRig::new(&rig, armature, mapping, crate::FaceMap::arkit_identity())
            .expect("a two-bone spine is conformant: upper_chest is optional");
        assert!(dst.bone("upper_chest").is_none(), "upper_chest is absent");
        let mut rng = Lcg(77);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..20 {
            let pose = random_pose(&rig, &mut rng, 0.6);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            let (a, b) = (fk(&rig, &pose), fk(&dst.rig, &out));
            let want = chain_bend(&rig, &a, rig.idx("pelvis"), rig.idx("neck"));
            let got = chain_bend(
                &dst.rig,
                &b,
                dst.bone("pelvis").expect("pelvis"),
                dst.bone("neck").expect("neck"),
            );
            assert!(fixture::angle_between(got, want) < 1e-4, "spine");
            // The bend the missing bone used to carry is now in `chest`, not lost.
            let chest = dst.bone("chest").expect("chest");
            let total = pose.rotations[rig.idx("chest")]
                .angle_to(Quat::IDENTITY)
                .max(pose.rotations[rig.idx("upper_chest")].angle_to(Quat::IDENTITY));
            if total > 0.05 {
                assert!(
                    out.rotations[chest].angle_to(Quat::IDENTITY) > 1e-3,
                    "chest"
                );
            }
        }
    }

    #[test]
    fn undriven_helper_bones_keep_their_rest_rotation() {
        let rig = Rig::canonical();
        let armature = fixture::with_helper(&rig, "twist_forearm_l", "forearm_l");
        let dst = TargetRig::automapped(&rig, armature).expect("conforms");
        let helper = crate::joint_index(&dst.rig, "twist_forearm_l").expect("helper");
        let mut rng = Lcg(9);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..5 {
            let pose = random_pose(&rig, &mut rng, 0.6);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            assert!(
                out.rotations[helper].angle_to(Quat::IDENTITY) < 1e-6,
                "twist_forearm_l"
            );
        }
    }

    #[test]
    fn a_rest_rotated_target_bone_is_corrected_by_its_rest_offset() {
        let rig = Rig::canonical();
        let mut armature = rig.clone();
        let i = crate::joint_index(&armature, "upper_arm_l").expect("bone");
        let turn = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5);
        armature.joints[i].rest_rotation = (turn * armature.joints[i].rest_rotation).normalized();
        let dst = TargetRig::automapped(&rig, armature).expect("conforms");
        let mut rng = Lcg(13);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..5 {
            let pose = random_pose(&rig, &mut rng, 0.6);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            let (a, b) = (fk(&rig, &pose), fk(&dst.rig, &out));
            let s = rig.idx("upper_arm_l");
            // Same rest-relative orientation, despite the different rest frame.
            assert!(
                a.delta(&rig, s).angle_to(b.delta(&dst.rig, i)) < 1e-5,
                "upper_arm_l"
            );
            // And the local rotation is *not* the input, so the offset really did something.
            assert!(
                out.rotations[i].angle_to(pose.rotations[s]) > 1e-3,
                "upper_arm_l"
            );
        }
    }
}
