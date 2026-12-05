//! Registry consistency for `src/topology.rs`.
//!
//! Kept in `tests/` alongside the other new coverage this wave rather than inline.
//!
//! Joint ids in the Perception Stream are indices into these name lists, and `Pose.rotations`
//! is indexed by `canonical_body_names()`. Reordering a list silently reinterprets every pose
//! and every recorded Take, so the order is pinned against a golden list below.

use mocap_core::topology::{
    ARKIT_52, ARKIT52_NAMES, CANONICAL_BODY, COCO_17, COCO_WHOLEBODY, DIGITS, FACE_68, HAND_21,
    SIDES, TopologyKind, canonical_body_names, ids, topology,
};
use std::collections::BTreeSet;

/// The Canonical Rig's 55 deform bones, in order. `Pose.rotations[i]` is this list's `i`th bone.
const CANONICAL_55_GOLDEN: [&str; 55] = [
    "pelvis",
    "spine",
    "chest",
    "upper_chest",
    "neck",
    "head",
    "jaw",
    "eye_l",
    "eye_r",
    "clavicle_l",
    "upper_arm_l",
    "forearm_l",
    "hand_l",
    "thumb_1_l",
    "thumb_2_l",
    "thumb_3_l",
    "index_1_l",
    "index_2_l",
    "index_3_l",
    "middle_1_l",
    "middle_2_l",
    "middle_3_l",
    "ring_1_l",
    "ring_2_l",
    "ring_3_l",
    "pinky_1_l",
    "pinky_2_l",
    "pinky_3_l",
    "clavicle_r",
    "upper_arm_r",
    "forearm_r",
    "hand_r",
    "thumb_1_r",
    "thumb_2_r",
    "thumb_3_r",
    "index_1_r",
    "index_2_r",
    "index_3_r",
    "middle_1_r",
    "middle_2_r",
    "middle_3_r",
    "ring_1_r",
    "ring_2_r",
    "ring_3_r",
    "pinky_1_r",
    "pinky_2_r",
    "pinky_3_r",
    "thigh_l",
    "shin_l",
    "foot_l",
    "toe_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "toe_r",
];

// --------------------------------------------------------------------------------------------
// Registry consistency
// --------------------------------------------------------------------------------------------

#[test]
fn every_advertised_id_resolves_to_a_topology_with_that_id() {
    let listed: Vec<&str> = ids().collect();
    assert!(!listed.is_empty());
    for id in &listed {
        let t = topology(id).unwrap_or_else(|| panic!("ids() advertised unresolvable '{id}'"));
        assert_eq!(t.id, *id, "topology('{id}') returned '{}'", t.id);
        assert!(!t.is_empty(), "'{id}' has no names");
        assert_eq!(t.len(), t.names.len());
    }
}

#[test]
fn the_advertised_ids_are_unique_and_include_every_named_constant() {
    let listed: Vec<&str> = ids().collect();
    let unique: BTreeSet<&str> = listed.iter().copied().collect();
    assert_eq!(unique.len(), listed.len(), "duplicate id in the registry");
    for want in [
        CANONICAL_BODY,
        COCO_17,
        COCO_WHOLEBODY,
        HAND_21,
        FACE_68,
        ARKIT_52,
    ] {
        assert!(unique.contains(want), "'{want}' is not in ids()");
    }
}

#[test]
fn topology_ids_are_the_stable_wire_strings() {
    // These strings appear in Take headers and in `skeleton_id` / `landmark_set` /
    // `blendshape_set` on the wire; renaming one is a schema break.
    assert_eq!(CANONICAL_BODY, "canonical55");
    assert_eq!(COCO_17, "coco17");
    assert_eq!(COCO_WHOLEBODY, "coco_wholebody133");
    assert_eq!(HAND_21, "hand21");
    assert_eq!(FACE_68, "face68");
    assert_eq!(ARKIT_52, "arkit52");
}

#[test]
fn each_topology_has_the_kind_its_consumers_expect() {
    assert_eq!(topology(CANONICAL_BODY).unwrap().kind, TopologyKind::Body);
    assert_eq!(topology(COCO_17).unwrap().kind, TopologyKind::Body);
    assert_eq!(topology(COCO_WHOLEBODY).unwrap().kind, TopologyKind::Body);
    assert_eq!(topology(HAND_21).unwrap().kind, TopologyKind::Hand);
    assert_eq!(topology(FACE_68).unwrap().kind, TopologyKind::FaceLandmarks);
    assert_eq!(topology(ARKIT_52).unwrap().kind, TopologyKind::Blendshapes);
}

#[test]
fn an_unknown_id_resolves_to_none() {
    for id in ["", "canonical", "canonical55 ", "CANONICAL55", "coco18"] {
        assert!(topology(id).is_none(), "'{id}' must not resolve");
    }
}

#[test]
fn topology_lookups_return_the_same_static_instance() {
    let a = topology(CANONICAL_BODY).unwrap();
    let b = topology(CANONICAL_BODY).unwrap();
    assert!(std::ptr::eq(a, b), "the registry must be built once");
}

#[test]
fn names_are_unique_within_each_topology() {
    for id in ids() {
        let t = topology(id).unwrap();
        let unique: BTreeSet<&String> = t.names.iter().collect();
        assert_eq!(unique.len(), t.len(), "'{id}' has a duplicate name");
        assert!(
            t.names.iter().all(|n| !n.is_empty()),
            "'{id}' has an empty name"
        );
    }
}

#[test]
fn index_of_agrees_with_the_name_list_ordering() {
    for id in ids() {
        let t = topology(id).unwrap();
        for (i, name) in t.names.iter().enumerate() {
            assert_eq!(
                t.index_of(name),
                Some(i),
                "'{id}': index_of({name}) disagrees with position {i}"
            );
        }
        assert_eq!(t.index_of("definitely not a joint"), None, "'{id}'");
        assert_eq!(t.index_of(""), None, "'{id}'");
    }
}

// --------------------------------------------------------------------------------------------
// Sizes
// --------------------------------------------------------------------------------------------

#[test]
fn the_canonical_body_has_fifty_five_bones() {
    assert_eq!(canonical_body_names().len(), 55);
    assert_eq!(topology(CANONICAL_BODY).unwrap().len(), 55);
}

#[test]
fn the_arkit_baseline_has_fifty_two_shapes() {
    assert_eq!(ARKIT52_NAMES.len(), 52);
    assert_eq!(topology(ARKIT_52).unwrap().len(), 52);
    assert_eq!(
        topology(ARKIT_52).unwrap().names,
        ARKIT52_NAMES.map(String::from).to_vec(),
        "the registry must expose the ARKit list verbatim and in order"
    );
}

#[test]
fn the_remaining_topologies_have_their_documented_sizes() {
    assert_eq!(topology(COCO_17).unwrap().len(), 17);
    assert_eq!(topology(COCO_WHOLEBODY).unwrap().len(), 133);
    assert_eq!(topology(HAND_21).unwrap().len(), 21);
    assert_eq!(topology(FACE_68).unwrap().len(), 68);
    // 17 body + 6 feet + 68 face + 2 x 21 hand = 133.
    assert_eq!(17 + 6 + 68 + 2 * 21, 133);
}

#[test]
fn the_hand_has_a_wrist_plus_four_joints_per_digit() {
    assert_eq!(DIGITS.len(), 5);
    assert_eq!(SIDES, ["l", "r"]);
    assert_eq!(1 + DIGITS.len() * 4, topology(HAND_21).unwrap().len());
}

// --------------------------------------------------------------------------------------------
// Order: the part that silently corrupts data if it changes
// --------------------------------------------------------------------------------------------

#[test]
fn the_canonical_body_order_matches_the_golden_list() {
    let names = canonical_body_names();
    assert_eq!(
        names,
        CANONICAL_55_GOLDEN.map(String::from).to_vec(),
        "reordering canonical_body_names() reinterprets every Pose.rotations and every Take"
    );
    assert_eq!(topology(CANONICAL_BODY).unwrap().names, names);
}

#[test]
fn the_canonical_body_order_is_parent_before_child() {
    let t = topology(CANONICAL_BODY).unwrap();
    let before = |parent: &str, child: &str| {
        let p = t.index_of(parent).unwrap_or_else(|| panic!("{parent}"));
        let c = t.index_of(child).unwrap_or_else(|| panic!("{child}"));
        assert!(p < c, "{parent} ({p}) must precede {child} ({c})");
    };
    before("pelvis", "spine");
    before("spine", "chest");
    before("chest", "upper_chest");
    before("upper_chest", "neck");
    before("neck", "head");
    before("head", "jaw");
    before("head", "eye_l");
    for s in SIDES {
        before("upper_chest", &format!("clavicle_{s}"));
        before(&format!("clavicle_{s}"), &format!("upper_arm_{s}"));
        before(&format!("upper_arm_{s}"), &format!("forearm_{s}"));
        before(&format!("forearm_{s}"), &format!("hand_{s}"));
        for d in DIGITS {
            before(&format!("hand_{s}"), &format!("{d}_1_{s}"));
            before(&format!("{d}_1_{s}"), &format!("{d}_2_{s}"));
            before(&format!("{d}_2_{s}"), &format!("{d}_3_{s}"));
        }
        before("pelvis", &format!("thigh_{s}"));
        before(&format!("thigh_{s}"), &format!("shin_{s}"));
        before(&format!("shin_{s}"), &format!("foot_{s}"));
        before(&format!("foot_{s}"), &format!("toe_{s}"));
    }
    assert_eq!(t.index_of("pelvis"), Some(0), "the root must be index 0");
}

#[test]
fn the_canonical_body_is_left_right_symmetric() {
    let t = topology(CANONICAL_BODY).unwrap();
    let sided: Vec<&String> = t.names.iter().filter(|n| n.ends_with("_l")).collect();
    assert_eq!(sided.len(), 24, "arms, hands, digits, legs and one eye");
    for name in sided {
        let mirrored = format!("{}_r", name.trim_end_matches("_l"));
        assert!(
            t.index_of(&mirrored).is_some(),
            "'{name}' has no mirror '{mirrored}'"
        );
    }
}

#[test]
fn the_hand_order_is_mediapipe_compatible() {
    let h = topology(HAND_21).unwrap();
    let golden = [
        "wrist",
        "thumb_cmc",
        "thumb_mcp",
        "thumb_ip",
        "thumb_tip",
        "index_mcp",
        "index_pip",
        "index_dip",
        "index_tip",
        "middle_mcp",
        "middle_pip",
        "middle_dip",
        "middle_tip",
        "ring_mcp",
        "ring_pip",
        "ring_dip",
        "ring_tip",
        "pinky_mcp",
        "pinky_pip",
        "pinky_dip",
        "pinky_tip",
    ];
    assert_eq!(h.names, golden.map(String::from).to_vec());
}

#[test]
fn coco_wholebody_starts_with_coco17_so_the_ids_agree() {
    let small = topology(COCO_17).unwrap();
    let big = topology(COCO_WHOLEBODY).unwrap();
    assert_eq!(
        &big.names[..17],
        &small.names[..],
        "a coco17 joint id must mean the same joint in coco_wholebody133"
    );
}

#[test]
fn face68_landmarks_are_indexed_from_zero() {
    let t = topology(FACE_68).unwrap();
    assert_eq!(t.index_of("face_0"), Some(0));
    assert_eq!(t.index_of("face_67"), Some(67));
    assert!(t.index_of("face_68").is_none());
}

#[test]
fn the_arkit_order_starts_with_the_left_eye_group_and_ends_with_the_tongue() {
    // A handful of anchors from Apple's documented order; the full list is pinned by the
    // verbatim comparison above.
    assert_eq!(ARKIT52_NAMES[0], "eyeBlinkLeft");
    assert_eq!(ARKIT52_NAMES[7], "eyeBlinkRight");
    assert_eq!(ARKIT52_NAMES[17], "jawOpen");
    assert_eq!(ARKIT52_NAMES[51], "tongueOut");
    let t = topology(ARKIT_52).unwrap();
    assert_eq!(t.index_of("jawOpen"), Some(17));
    assert_eq!(
        t.index_of("jawopen"),
        None,
        "blendshape names are case sensitive"
    );
}
