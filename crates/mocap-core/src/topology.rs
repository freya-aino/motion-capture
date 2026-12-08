//! Named topologies referenced by `skeleton_id`, `landmark_set` and `blendshape_set` (see README.md).
//!
//! Joint ids in the stream are indices into these name lists. New topologies are additive;
//! an existing list never changes order (that would be a schema major bump).

use std::sync::OnceLock;

/// What a topology describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyKind {
    /// Skeleton joints (positions and/or rotations).
    Body,
    /// The 21-joint five-digit hand.
    Hand,
    /// Face landmarks (positions only).
    FaceLandmarks,
    /// Named blendshape weights in `[0, 1]`.
    Blendshapes,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Topology {
    pub id: &'static str,
    pub kind: TopologyKind,
    pub names: Vec<String>,
}

impl Topology {
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}

/// The Canonical Rig's 55 deform bones (mocap-rig); rotations are local, relative to the rest pose.
pub const CANONICAL_BODY: &str = "canonical55";
pub const COCO_17: &str = "coco17";
pub const COCO_WHOLEBODY: &str = "coco_wholebody133";
/// MediaPipe-compatible ordering: wrist, then thumb CMC/MCP/IP/tip, then MCP/PIP/DIP/tip per finger.
pub const HAND_21: &str = "hand21";
pub const ARKIT_52: &str = "arkit52";
pub const FACE_68: &str = "face68";

pub const DIGITS: [&str; 5] = ["thumb", "index", "middle", "ring", "pinky"];
pub const SIDES: [&str; 2] = ["l", "r"];

/// Canonical bone names in parent-before-child order (mocap-rig defines the hierarchy).
pub fn canonical_body_names() -> Vec<String> {
    let mut b: Vec<String> = [
        "pelvis",
        "spine",
        "chest",
        "upper_chest",
        "neck",
        "head",
        "jaw",
    ]
    .map(String::from)
    .into();
    for s in SIDES {
        b.push(format!("eye_{s}"));
    }
    for s in SIDES {
        for part in ["clavicle", "upper_arm", "forearm", "hand"] {
            b.push(format!("{part}_{s}"));
        }
        for d in DIGITS {
            for i in 1..=3 {
                b.push(format!("{d}_{i}_{s}"));
            }
        }
    }
    for s in SIDES {
        for part in ["thigh", "shin", "foot", "toe"] {
            b.push(format!("{part}_{s}"));
        }
    }
    b
}

const COCO17_NAMES: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

fn hand21_names() -> Vec<String> {
    let mut n = vec!["wrist".to_string()];
    for j in ["cmc", "mcp", "ip", "tip"] {
        n.push(format!("thumb_{j}"));
    }
    for d in ["index", "middle", "ring", "pinky"] {
        for j in ["mcp", "pip", "dip", "tip"] {
            n.push(format!("{d}_{j}"));
        }
    }
    n
}

/// Apple ARKit blendshape names in ARKit's documented order (the Faceit baseline).
pub const ARKIT52_NAMES: [&str; 52] = [
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

fn wholebody_names() -> Vec<String> {
    let mut n: Vec<String> = COCO17_NAMES.map(String::from).into();
    for s in ["left", "right"] {
        for p in ["big_toe", "small_toe", "heel"] {
            n.push(format!("{s}_{p}"));
        }
    }
    n.extend((0..68).map(|i| format!("face_{i}")));
    for s in ["left", "right"] {
        n.extend(hand21_names().into_iter().map(|h| format!("{s}_hand_{h}")));
    }
    n
}

fn all() -> &'static [Topology] {
    static ALL: OnceLock<Vec<Topology>> = OnceLock::new();
    ALL.get_or_init(|| {
        vec![
            Topology {
                id: CANONICAL_BODY,
                kind: TopologyKind::Body,
                names: canonical_body_names(),
            },
            Topology {
                id: COCO_17,
                kind: TopologyKind::Body,
                names: COCO17_NAMES.map(String::from).into(),
            },
            Topology {
                id: COCO_WHOLEBODY,
                kind: TopologyKind::Body,
                names: wholebody_names(),
            },
            Topology {
                id: HAND_21,
                kind: TopologyKind::Hand,
                names: hand21_names(),
            },
            Topology {
                id: FACE_68,
                kind: TopologyKind::FaceLandmarks,
                names: (0..68).map(|i| format!("face_{i}")).collect(),
            },
            Topology {
                id: ARKIT_52,
                kind: TopologyKind::Blendshapes,
                names: ARKIT52_NAMES.map(String::from).into(),
            },
        ]
    })
}

/// Look up a topology by id.
pub fn topology(id: &str) -> Option<&'static Topology> {
    all().iter().find(|t| t.id == id)
}

/// Every known topology id.
pub fn ids() -> impl Iterator<Item = &'static str> {
    all().iter().map(|t| t.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn sizes_match_their_names() {
        assert_eq!(topology(CANONICAL_BODY).unwrap().len(), 55);
        assert_eq!(topology(COCO_17).unwrap().len(), 17);
        assert_eq!(topology(COCO_WHOLEBODY).unwrap().len(), 133);
        assert_eq!(topology(HAND_21).unwrap().len(), 21);
        assert_eq!(topology(FACE_68).unwrap().len(), 68);
        assert_eq!(topology(ARKIT_52).unwrap().len(), 52);
    }

    #[test]
    fn names_are_unique_within_each_topology() {
        for t in all() {
            let set: HashSet<_> = t.names.iter().collect();
            assert_eq!(set.len(), t.len(), "{}", t.id);
        }
    }

    #[test]
    fn hand_ordering_is_mediapipe_compatible() {
        let h = topology(HAND_21).unwrap();
        assert_eq!(h.index_of("wrist"), Some(0));
        assert_eq!(h.index_of("thumb_tip"), Some(4));
        assert_eq!(h.index_of("index_mcp"), Some(5));
        assert_eq!(h.index_of("pinky_tip"), Some(20));
    }

    #[test]
    fn unknown_topology_is_none() {
        assert!(topology("nope").is_none());
        assert_eq!(ids().count(), all().len());
    }
}
