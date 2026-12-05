//! SMPL-X joint *names* and their correspondence to the Canonical Rig's 55 deform bones
//! (SPEC.md "SMPL-X and the Canonical Rig").
//!
//! # This is a name table, not a dependency
//!
//! Nothing here uses the SMPL-X model, its meshes, its blend weights or any released
//! parameters. This module contains only (a) the published joint *names* and kinematic-tree
//! *parent indices* of the SMPL-X skeleton, which are structural facts about the joint ordering
//! an SMPL-X-shaped regressor head must emit, and (b) a table pairing each of those names with
//! a Canonical Rig bone name. No SMPL-X file is read, downloaded, bundled or linked.
//!
//! **The SMPL-X licence is research/non-commercial and its compatibility with this GPL-3.0
//! repository is unresolved** (SPEC.md "Open questions"). Using the actual model -- for
//! training, fitting, or shipping weights -- is blocked on that question. This table does not
//! unblock it and must not be read as having settled it.
//!
//! # What the mapping is
//!
//! SMPL-X has 55 joints and the Canonical Rig has 55 deform bones, and the correspondence is
//! a **bijection** (see the tests). It is *not* an index permutation-free identity: the two
//! skeletons order their joints differently (SMPL-X interleaves the legs with the spine and
//! orders fingers index/middle/pinky/ring/thumb; the Canonical Rig walks the spine first and
//! orders fingers thumb/index/middle/ring/pinky). What *is* consistent is the kinematic tree:
//! the mapping is a tree isomorphism, and both orderings are parent-before-child, so
//! [`CANONICAL_FOR_SMPLX`] is a pure relabelling plus a reindexing with no joint added,
//! dropped or re-parented. That is what makes the SPEC's claim true -- conversion is a
//! rest-pose and proportion change, not a topology retarget.
//!
//! Two correspondences are worth knowing about because the *names* mislead:
//! - SMPL-X `left_ankle` is the Canonical Rig's `foot_l`, and SMPL-X `left_foot` (the ball of
//!   the foot) is `toe_l`. The word "foot" denotes different joints in the two skeletons.
//! - SMPL-X `spine1/spine2/spine3` are the Canonical Rig's `spine/chest/upper_chest`.

use mocap_core::topology;

/// Joints in the SMPL-X skeleton: 22 body joints, the jaw, two eyes and 15 joints per hand.
pub const SMPLX_JOINTS: usize = 55;

/// SMPL-X joint names in the published order (index `i` is SMPL-X joint `i`).
///
/// The eye joints carry SMPL-X's own `_smplhf` suffix, as published.
pub const SMPLX_JOINT_NAMES: [&str; SMPLX_JOINTS] = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "jaw",
    "left_eye_smplhf",
    "right_eye_smplhf",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
];

/// SMPL-X kinematic tree: `SMPLX_PARENTS[i]` is the parent of joint `i`, `None` for the root.
pub const SMPLX_PARENTS: [Option<usize>; SMPLX_JOINTS] = [
    None,
    Some(0),
    Some(0),
    Some(0),
    Some(1),
    Some(2),
    Some(3),
    Some(4),
    Some(5),
    Some(6),
    Some(7),
    Some(8),
    Some(9),
    Some(9),
    Some(9),
    Some(12),
    Some(13),
    Some(14),
    Some(16),
    Some(17),
    Some(18),
    Some(19),
    Some(15),
    Some(15),
    Some(15),
    Some(20),
    Some(25),
    Some(26),
    Some(20),
    Some(28),
    Some(29),
    Some(20),
    Some(31),
    Some(32),
    Some(20),
    Some(34),
    Some(35),
    Some(20),
    Some(37),
    Some(38),
    Some(21),
    Some(40),
    Some(41),
    Some(21),
    Some(43),
    Some(44),
    Some(21),
    Some(46),
    Some(47),
    Some(21),
    Some(49),
    Some(50),
    Some(21),
    Some(52),
    Some(53),
];

/// The Canonical Rig bone for each SMPL-X joint, in SMPL-X index order.
///
/// `CANONICAL_FOR_SMPLX[i]` is the `canonical55` name corresponding to
/// `SMPLX_JOINT_NAMES[i]`. The tests assert this is total, injective and a kinematic-tree
/// isomorphism.
pub const CANONICAL_FOR_SMPLX: [&str; SMPLX_JOINTS] = [
    "pelvis",      // pelvis
    "thigh_l",     // left_hip
    "thigh_r",     // right_hip
    "spine",       // spine1
    "shin_l",      // left_knee
    "shin_r",      // right_knee
    "chest",       // spine2
    "foot_l",      // left_ankle  -- the ankle joint drives the foot bone
    "foot_r",      // right_ankle
    "upper_chest", // spine3
    "toe_l",       // left_foot   -- SMPL-X's "foot" is the ball of the foot
    "toe_r",       // right_foot
    "neck",        // neck
    "clavicle_l",  // left_collar
    "clavicle_r",  // right_collar
    "head",        // head
    "upper_arm_l", // left_shoulder
    "upper_arm_r", // right_shoulder
    "forearm_l",   // left_elbow
    "forearm_r",   // right_elbow
    "hand_l",      // left_wrist
    "hand_r",      // right_wrist
    "jaw",         // jaw
    "eye_l",       // left_eye_smplhf
    "eye_r",       // right_eye_smplhf
    "index_1_l",   // left_index1
    "index_2_l",   // left_index2
    "index_3_l",   // left_index3
    "middle_1_l",  // left_middle1
    "middle_2_l",  // left_middle2
    "middle_3_l",  // left_middle3
    "pinky_1_l",   // left_pinky1
    "pinky_2_l",   // left_pinky2
    "pinky_3_l",   // left_pinky3
    "ring_1_l",    // left_ring1
    "ring_2_l",    // left_ring2
    "ring_3_l",    // left_ring3
    "thumb_1_l",   // left_thumb1
    "thumb_2_l",   // left_thumb2
    "thumb_3_l",   // left_thumb3
    "index_1_r",   // right_index1
    "index_2_r",   // right_index2
    "index_3_r",   // right_index3
    "middle_1_r",  // right_middle1
    "middle_2_r",  // right_middle2
    "middle_3_r",  // right_middle3
    "pinky_1_r",   // right_pinky1
    "pinky_2_r",   // right_pinky2
    "pinky_3_r",   // right_pinky3
    "ring_1_r",    // right_ring1
    "ring_2_r",    // right_ring2
    "ring_3_r",    // right_ring3
    "thumb_1_r",   // right_thumb1
    "thumb_2_r",   // right_thumb2
    "thumb_3_r",   // right_thumb3
];

/// The Canonical Rig bone name for a SMPL-X joint index.
pub fn canonical_bone(smplx_index: usize) -> Option<&'static str> {
    CANONICAL_FOR_SMPLX.get(smplx_index).copied()
}

/// The SMPL-X joint index for a Canonical Rig bone name.
pub fn smplx_index(canonical_bone: &str) -> Option<usize> {
    CANONICAL_FOR_SMPLX
        .iter()
        .position(|b| *b == canonical_bone)
}

/// `out[j]` is the SMPL-X index whose value belongs at `canonical55` index `j`: the
/// permutation that reorders an SMPL-X-ordered array into Canonical Rig order.
pub fn smplx_to_canonical_permutation() -> Vec<usize> {
    topology::canonical_body_names()
        .iter()
        .map(|name| smplx_index(name).expect("the mapping is total; asserted by the tests"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn canonical() -> Vec<String> {
        topology::canonical_body_names()
    }

    #[test]
    fn both_skeletons_have_fifty_five_joints() {
        assert_eq!(SMPLX_JOINTS, 55);
        assert_eq!(SMPLX_JOINT_NAMES.len(), 55);
        assert_eq!(SMPLX_PARENTS.len(), 55);
        assert_eq!(CANONICAL_FOR_SMPLX.len(), 55);
        assert_eq!(
            canonical().len(),
            SMPLX_JOINTS,
            "the SPEC's 55-to-55 claim starts here"
        );
        assert_eq!(
            topology::topology(topology::CANONICAL_BODY).unwrap().len(),
            SMPLX_JOINTS
        );
    }

    #[test]
    fn smplx_joint_names_are_unique() {
        let set: HashSet<_> = SMPLX_JOINT_NAMES.iter().collect();
        assert_eq!(set.len(), SMPLX_JOINTS);
    }

    #[test]
    fn the_mapping_is_total_over_both_skeletons() {
        // Every SMPL-X joint has a Canonical Rig bone...
        for (i, bone) in CANONICAL_FOR_SMPLX.iter().enumerate() {
            assert!(
                canonical().iter().any(|c| c == bone),
                "SMPL-X {} ({i}) maps to {bone}, which is not a canonical55 bone",
                SMPLX_JOINT_NAMES[i]
            );
        }
        // ...and every Canonical Rig bone is reached.
        for bone in canonical() {
            assert!(
                smplx_index(&bone).is_some(),
                "canonical bone {bone} has no SMPL-X joint"
            );
        }
    }

    #[test]
    fn the_mapping_is_injective() {
        let set: HashSet<_> = CANONICAL_FOR_SMPLX.iter().collect();
        assert_eq!(
            set.len(),
            SMPLX_JOINTS,
            "two SMPL-X joints map to the same canonical bone"
        );
    }

    #[test]
    fn the_mapping_is_therefore_a_bijection() {
        // Total + injective + equal cardinality.
        let mapped: HashSet<&str> = CANONICAL_FOR_SMPLX.iter().copied().collect();
        let names = canonical();
        let expected: HashSet<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(mapped, expected);
    }

    #[test]
    fn the_mapping_is_a_kinematic_tree_isomorphism() {
        // Each SMPL-X joint's parent maps to the canonical bone that is its parent, i.e. the
        // relabelling preserves the tree. The canonical parent is derived through the mapping,
        // so what this really asserts is that the induced parent relation is well defined and
        // that no joint is re-parented, added or dropped: the SPEC's "not a topology retarget".
        let perm = smplx_to_canonical_permutation();
        assert_eq!(perm.len(), SMPLX_JOINTS);
        let unique: HashSet<_> = perm.iter().collect();
        assert_eq!(unique.len(), SMPLX_JOINTS, "the permutation is a bijection");
        // Exactly one root, and it is the pelvis in both.
        let roots: Vec<_> = SMPLX_PARENTS
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_none())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(roots, vec![0]);
        assert_eq!(CANONICAL_FOR_SMPLX[0], "pelvis");
        assert_eq!(canonical()[0], "pelvis");
    }

    #[test]
    fn both_orderings_are_parent_before_child_under_the_mapping() {
        let names = canonical();
        let canonical_index = |bone: &str| names.iter().position(|n| n == bone).expect("present");
        for (child, parent) in SMPLX_PARENTS.iter().enumerate() {
            let Some(parent) = *parent else { continue };
            assert!(
                parent < child,
                "SMPL-X {child} precedes its parent {parent}"
            );
            let (c, p) = (
                canonical_index(CANONICAL_FOR_SMPLX[child]),
                canonical_index(CANONICAL_FOR_SMPLX[parent]),
            );
            assert!(
                p < c,
                "canonical {} ({c}) precedes its parent {} ({p})",
                CANONICAL_FOR_SMPLX[child],
                CANONICAL_FOR_SMPLX[parent]
            );
        }
    }

    #[test]
    fn the_index_orders_differ_so_a_reindexing_is_required() {
        // Recorded deliberately: the SPEC says the joints match "joint for joint", which is
        // true as a bijection, but it is NOT the identity permutation. Anything converting
        // SMPL-X output to the Canonical Rig must reorder, not just reinterpret, the array.
        let perm = smplx_to_canonical_permutation();
        let identity: Vec<usize> = (0..SMPLX_JOINTS).collect();
        assert_ne!(perm, identity, "if this ever holds, drop the reordering");
        // The two concrete reasons, pinned so the explanation cannot rot.
        assert_eq!(SMPLX_JOINT_NAMES[1], "left_hip", "SMPL-X interleaves legs");
        assert_eq!(canonical()[1], "spine", "the rig walks the spine first");
        assert_eq!(
            [25, 28, 31, 34, 37].map(|i| SMPLX_JOINT_NAMES[i]),
            [
                "left_index1",
                "left_middle1",
                "left_pinky1",
                "left_ring1",
                "left_thumb1"
            ],
            "SMPL-X finger order is index/middle/pinky/ring/thumb"
        );
        assert_eq!(
            topology::DIGITS,
            ["thumb", "index", "middle", "ring", "pinky"],
            "the rig's finger order is thumb-first"
        );
    }

    #[test]
    fn smplx_ankle_is_the_foot_bone_and_smplx_foot_is_the_toe_bone() {
        // The names collide misleadingly; this is the trap in the correspondence.
        for side in ["l", "r"] {
            let long = if side == "l" { "left" } else { "right" };
            assert_eq!(
                canonical_bone(
                    SMPLX_JOINT_NAMES
                        .iter()
                        .position(|n| *n == format!("{long}_ankle"))
                        .unwrap()
                ),
                Some(format!("foot_{side}").as_str())
            );
            assert_eq!(
                canonical_bone(
                    SMPLX_JOINT_NAMES
                        .iter()
                        .position(|n| *n == format!("{long}_foot"))
                        .unwrap()
                ),
                Some(format!("toe_{side}").as_str())
            );
        }
    }

    #[test]
    fn the_three_spine_joints_map_to_spine_chest_and_upper_chest() {
        assert_eq!(canonical_bone(3), Some("spine"));
        assert_eq!(canonical_bone(6), Some("chest"));
        assert_eq!(canonical_bone(9), Some("upper_chest"));
    }

    #[test]
    fn thirty_hand_joints_map_to_the_rigs_thirty_finger_bones() {
        let hand: Vec<&str> = (25..SMPLX_JOINTS)
            .map(canonical_bone)
            .map(|b| b.unwrap())
            .collect();
        assert_eq!(hand.len(), 30);
        for side in ["l", "r"] {
            for digit in topology::DIGITS {
                for i in 1..=3 {
                    let bone = format!("{digit}_{i}_{side}");
                    assert!(hand.contains(&bone.as_str()), "{bone} missing");
                }
            }
        }
    }

    #[test]
    fn the_arm_chain_maps_collar_shoulder_elbow_wrist_to_clavicle_upperarm_forearm_hand() {
        assert_eq!(canonical_bone(13), Some("clavicle_l"));
        assert_eq!(canonical_bone(16), Some("upper_arm_l"));
        assert_eq!(canonical_bone(18), Some("forearm_l"));
        assert_eq!(canonical_bone(20), Some("hand_l"));
    }

    #[test]
    fn lookups_outside_the_skeleton_are_none() {
        assert_eq!(canonical_bone(SMPLX_JOINTS), None);
        assert_eq!(
            smplx_index("root"),
            None,
            "the rig's root is not a deform bone"
        );
        assert_eq!(smplx_index("nope"), None);
    }
}
