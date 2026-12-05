//! Rest-pose alignment (SPEC.md, "Rest-pose alignment"): the per-bone rotation offsets from the
//! target rest pose to the canonical rest pose, computed once at setup.
//!
//! For a canonical bone `s` mapped to target bone `t`, the offset is
//! `O_t = R_s^-1 * R_t` with `R` the world rest rotation of the bone. A target world rotation of
//! `W_s * O_t` therefore puts the target bone at the same *rest-relative* orientation as the
//! source bone: at rest (`W_s = R_s`) it gives exactly `R_t`, the target's own rest frame.
//! This is the shortest-arc idea behind `Quat::between`, with the rest frames' roll included.

use crate::joint_index;
use mocap_core::math::Quat;
use mocap_rig::rig::Rig;
use std::collections::BTreeMap;

/// Rest offsets per *target* joint; identity for the bones the mapping does not drive.
pub fn rest_alignment(canonical: &Rig, target: &Rig, m: &BTreeMap<String, String>) -> Vec<Quat> {
    let mut out = vec![Quat::IDENTITY; target.len()];
    for (c, t) in m {
        let (Some(s), Some(i)) = (canonical.index(c), joint_index(target, t)) else {
            continue;
        };
        out[i] = (canonical.joints[s].rest_rotation.inverse() * target.joints[i].rest_rotation)
            .normalized();
    }
    out
}

/// Canonical joint index per target joint (`None` where the target bone is not driven).
pub fn source_of(
    canonical: &Rig,
    target: &Rig,
    m: &BTreeMap<String, String>,
) -> Vec<Option<usize>> {
    let mut out = vec![None; target.len()];
    for (c, t) in m {
        if let (Some(s), Some(i)) = (canonical.index(c), joint_index(target, t)) {
            out[i] = Some(s);
        }
    }
    out
}

/// Target joint index per canonical joint (`None` where the canonical bone has no target).
pub fn target_of(
    canonical: &Rig,
    target: &Rig,
    m: &BTreeMap<String, String>,
) -> Vec<Option<usize>> {
    let mut out = vec![None; canonical.len()];
    for (c, t) in m {
        if let (Some(s), Some(i)) = (canonical.index(c), joint_index(target, t)) {
            out[s] = Some(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::mapping::automap;
    use mocap_rig::kinematics::{fk, rest_pose};

    #[test]
    fn a_clone_target_has_identity_rest_offsets() {
        let rig = Rig::canonical();
        for target in [rig.clone(), fixture::mixamo(&rig)] {
            let o = rest_alignment(&rig, &target, &automap(&rig, &target));
            for (i, q) in o.iter().enumerate() {
                assert!(
                    q.angle_to(Quat::IDENTITY) < 1e-6,
                    "{}",
                    target.joints[i].name
                );
            }
        }
    }

    #[test]
    fn the_offset_takes_the_canonical_rest_frame_onto_the_target_rest_frame() {
        let rig = Rig::canonical();
        let mut target = rig.clone();
        let i = crate::joint_index(&target, "upper_arm_l").expect("bone");
        let turn = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.7);
        target.joints[i].rest_rotation = turn * target.joints[i].rest_rotation;
        let o = rest_alignment(&rig, &target, &automap(&rig, &target));
        let s = rig.idx("upper_arm_l");
        let got = rig.joints[s].rest_rotation * o[i];
        assert!(
            got.angle_to(target.joints[i].rest_rotation) < 1e-5,
            "upper_arm_l"
        );
        // Every other bone is untouched.
        for (k, q) in o.iter().enumerate() {
            if k != i {
                assert!(
                    q.angle_to(Quat::IDENTITY) < 1e-6,
                    "{}",
                    target.joints[k].name
                );
            }
        }
    }

    #[test]
    fn unmapped_target_bones_keep_an_identity_offset() {
        let rig = Rig::canonical();
        let target = fixture::with_helper(&rig, "twist_forearm_l", "forearm_l");
        let o = rest_alignment(&rig, &target, &automap(&rig, &target));
        let i = crate::joint_index(&target, "twist_forearm_l").expect("helper");
        assert_eq!(o[i], Quat::IDENTITY, "twist_forearm_l");
    }

    #[test]
    fn source_and_target_index_maps_are_inverses_of_each_other() {
        let rig = Rig::canonical();
        let target = fixture::mixamo(&rig);
        let m = automap(&rig, &target);
        let (src, tgt) = (source_of(&rig, &target, &m), target_of(&rig, &target, &m));
        for (s, t) in tgt.iter().enumerate() {
            match t {
                Some(t_i) => assert_eq!(src[*t_i], Some(s), "{}", rig.joints[s].name),
                None => panic!("{} unmapped", rig.joints[s].name),
            }
        }
    }

    #[test]
    fn rest_offsets_reproduce_the_target_rest_pose_from_the_canonical_one() {
        let rig = Rig::canonical();
        let target = fixture::mixamo(&rig);
        let m = automap(&rig, &target);
        let o = rest_alignment(&rig, &target, &m);
        let src = source_of(&rig, &target, &m);
        let w = fk(&rig, &rest_pose(&rig));
        for (t, j) in target.joints.iter().enumerate() {
            let Some(s) = src[t] else { continue };
            let want = w.rotations[s] * o[t];
            assert!(want.angle_to(j.rest_rotation) < 1e-5, "{}", j.name);
        }
    }
}
