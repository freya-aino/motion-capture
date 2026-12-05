//! Output contracts: what a head is allowed to emit, and how wide that output is.
//!
//! The SPEC fixes the output side of the extraction pipeline in terms of *named topologies*
//! ([`mocap_core::topology`]): body keypoints are `canonical55`, hands are `hand21` per hand,
//! face landmarks are `face68`, and the face detail stage ends in `arkit52` blendshape weights
//! plus head pose and gaze. Declaring a head by [`OutputSet`] rather than by a bare integer
//! means a config can never claim a width that disagrees with the topology it says it emits:
//! [`OutputSet::width`] is derived from the topology name list, and the stage configs validate
//! against it.
//!
//! Head pose and gaze are not topologies (they are not keypoint lists), so their widths are
//! declared here. The SPEC does not fix their parameterisation; the choice made here is
//! documented on each variant and is the one the stream contract will have to agree with.

use crate::config::{ConfigError, bad_field};
use mocap_core::topology;
use serde::{Deserialize, Serialize};

/// Values per keypoint for a 2D head (x, y) and a 3D head (x, y, z).
pub const DIMS_2D: usize = 2;
pub const DIMS_3D: usize = 3;

/// What one head emits. Every variant has a fixed width; the keypoint variants take theirs
/// from [`mocap_core::topology`] so the two can never drift apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSet {
    /// Person / face / hand boxes: 4 values per slot, no topology.
    Boxes,
    /// Body keypoints on the Canonical Rig's deform bones (`canonical55`).
    BodyCanonical,
    /// Body keypoints in COCO-17 order (`coco17`), for dataset evaluation.
    BodyCoco17,
    /// Whole-body keypoints (`coco_wholebody133`), for dataset evaluation.
    BodyCocoWholebody,
    /// One five-digit hand (`hand21`).
    Hand,
    /// Face landmarks (`face68`).
    FaceLandmarks,
    /// ARKit-52 blendshape weights (`arkit52`), the Faceit baseline.
    FaceBlendshapes,
    /// Head pose: a unit quaternion plus a translation (`qx, qy, qz, qw, tx, ty, tz`).
    ///
    /// Not a topology. The SPEC says "head pose" without fixing the parameterisation; a
    /// quaternion is used because the Perception Stream carries rotations as quaternions.
    HeadPose,
    /// Gaze: one unit direction per eye, left then right (`lx, ly, lz, rx, ry, rz`).
    ///
    /// Not a topology. The SPEC says "gaze" without fixing the parameterisation; a direction
    /// per eye is used rather than a single cyclopean ray so vergence survives.
    Gaze,
}

impl OutputSet {
    pub const ALL: [OutputSet; 9] = [
        OutputSet::Boxes,
        OutputSet::BodyCanonical,
        OutputSet::BodyCoco17,
        OutputSet::BodyCocoWholebody,
        OutputSet::Hand,
        OutputSet::FaceLandmarks,
        OutputSet::FaceBlendshapes,
        OutputSet::HeadPose,
        OutputSet::Gaze,
    ];

    /// The `mocap-core` topology id this output indexes into, when it is a named topology.
    pub fn topology_id(self) -> Option<&'static str> {
        match self {
            OutputSet::BodyCanonical => Some(topology::CANONICAL_BODY),
            OutputSet::BodyCoco17 => Some(topology::COCO_17),
            OutputSet::BodyCocoWholebody => Some(topology::COCO_WHOLEBODY),
            OutputSet::Hand => Some(topology::HAND_21),
            OutputSet::FaceLandmarks => Some(topology::FACE_68),
            OutputSet::FaceBlendshapes => Some(topology::ARKIT_52),
            OutputSet::Boxes | OutputSet::HeadPose | OutputSet::Gaze => None,
        }
    }

    /// Number of output slots: the topology's length, or the fixed width for the others.
    ///
    /// [`OutputSet::Boxes`] has no contractual width (a detector emits *up to* N boxes), so it
    /// reports 1 and [`OutputContract::validate`] does not constrain its slot count.
    ///
    /// Panics only if a topology id known to this module is missing from `mocap-core`, which
    /// `topology_widths_agree_with_mocap_core` rules out.
    pub fn width(self) -> usize {
        match self {
            OutputSet::Boxes => 1,
            OutputSet::HeadPose => 7,
            OutputSet::Gaze => 6,
            other => {
                let id = other
                    .topology_id()
                    .expect("non-topology sets handled above");
                topology::topology(id)
                    .expect("mocap-core knows every topology this crate declares")
                    .len()
            }
        }
    }

    /// Values per slot: 4 for a box, 1 for a blendshape weight or a pose/gaze component,
    /// otherwise the keypoint dimensionality the head is configured for.
    pub fn values_per_slot(self, keypoint_dims: usize) -> usize {
        match self {
            OutputSet::Boxes => 4,
            OutputSet::FaceBlendshapes | OutputSet::HeadPose | OutputSet::Gaze => 1,
            _ => keypoint_dims,
        }
    }

    /// Whether this output is a keypoint set whose dimensionality is configurable.
    pub fn is_keypoints(self) -> bool {
        matches!(
            self,
            OutputSet::BodyCanonical
                | OutputSet::BodyCoco17
                | OutputSet::BodyCocoWholebody
                | OutputSet::Hand
                | OutputSet::FaceLandmarks
        )
    }
}

/// A head's declared output: the set it emits plus the widths it claims.
///
/// `output_length` and `output_dims` are kept explicit (rather than derived) precisely so that
/// a mistake in a hand-written or deserialised config is *caught*: [`OutputContract::validate`]
/// compares them against [`OutputSet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputContract {
    pub set: OutputSet,
    /// Slots (keypoints, blendshapes, boxes, or pose/gaze components).
    pub output_length: usize,
    /// Values per slot.
    pub output_dims: usize,
}

impl OutputContract {
    /// The contract implied by `set`, with `keypoint_dims` values per keypoint.
    pub fn new(set: OutputSet, keypoint_dims: usize) -> OutputContract {
        OutputContract {
            set,
            output_length: set.width(),
            output_dims: set.values_per_slot(keypoint_dims),
        }
    }

    /// Boxes are the one output whose slot count is a free choice (up to N boxes per frame).
    pub fn boxes(max_boxes: usize) -> OutputContract {
        OutputContract {
            set: OutputSet::Boxes,
            output_length: max_boxes,
            output_dims: 4,
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.output_length == 0 {
            return bad_field("output_length", self.output_length, "must be positive");
        }
        if self.output_dims == 0 {
            return bad_field("output_dims", self.output_dims, "must be positive");
        }
        if self.set == OutputSet::Boxes {
            if self.output_dims != 4 {
                return bad_field("output_dims", self.output_dims, "a box has 4 values");
            }
            return Ok(());
        }
        let expect = self.set.width();
        if self.output_length != expect {
            return bad_field(
                "output_length",
                self.output_length,
                match self.set.topology_id() {
                    Some(id) => format!("topology {id} has {expect} entries"),
                    None => format!("{:?} has {expect} components", self.set),
                },
            );
        }
        if !self.set.is_keypoints() && self.output_dims != 1 {
            return bad_field(
                "output_dims",
                self.output_dims,
                format!("{:?} is one value per slot", self.set),
            );
        }
        if self.set.is_keypoints() && self.output_dims != DIMS_2D && self.output_dims != DIMS_3D {
            return bad_field(
                "output_dims",
                self.output_dims,
                "keypoints are 2D or 3D per slot",
            );
        }
        Ok(())
    }

    /// Total values the head produces.
    pub fn len(&self) -> usize {
        self.output_length * self.output_dims
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_widths_agree_with_mocap_core() {
        // The cheap test that stops a head from declaring a width its topology contradicts.
        assert_eq!(OutputSet::FaceBlendshapes.width(), 52);
        assert_eq!(OutputSet::BodyCanonical.width(), 55);
        assert_eq!(OutputSet::Hand.width(), 21);
        assert_eq!(OutputSet::FaceLandmarks.width(), 68);
        assert_eq!(OutputSet::BodyCoco17.width(), 17);
        assert_eq!(OutputSet::BodyCocoWholebody.width(), 133);
        for set in OutputSet::ALL {
            if let Some(id) = set.topology_id() {
                let t = topology::topology(id).expect("declared topology exists in mocap-core");
                assert_eq!(set.width(), t.len(), "{id}");
            }
        }
    }

    #[test]
    fn every_declared_topology_id_is_known_to_mocap_core() {
        for set in OutputSet::ALL {
            if let Some(id) = set.topology_id() {
                assert!(topology::topology(id).is_some(), "{id}");
            }
        }
    }

    #[test]
    fn face_contract_is_arkit52_weights_plus_head_pose_and_gaze() {
        let blend = OutputContract::new(OutputSet::FaceBlendshapes, DIMS_3D);
        assert_eq!(blend.output_length, 52);
        assert_eq!(blend.output_dims, 1, "a blendshape is one weight");
        assert_eq!(blend.validate(), Ok(()));
        assert_eq!(
            OutputContract::new(OutputSet::HeadPose, DIMS_3D).len(),
            7,
            "quaternion plus translation"
        );
        assert_eq!(
            OutputContract::new(OutputSet::Gaze, DIMS_3D).len(),
            6,
            "a unit direction per eye"
        );
    }

    #[test]
    fn declared_width_disagreeing_with_the_topology_is_rejected_naming_the_field() {
        let mut c = OutputContract::new(OutputSet::FaceBlendshapes, DIMS_3D);
        c.output_length = 51;
        let e = c.validate().expect_err("51 != 52");
        assert_eq!(e.field(), Some("output_length"));
        assert_eq!(e.value(), Some("51"));
        assert!(e.to_string().contains("arkit52"), "{e}");
    }

    #[test]
    fn widths_one_either_side_of_each_topology_are_both_rejected() {
        for set in OutputSet::ALL {
            if set == OutputSet::Boxes {
                continue; // boxes have a free slot count
            }
            let good = OutputContract::new(set, DIMS_3D);
            assert_eq!(good.validate(), Ok(()), "{set:?}");
            for delta in [-1i64, 1] {
                let mut bad = good.clone();
                bad.output_length = (good.output_length as i64 + delta) as usize;
                assert!(bad.validate().is_err(), "{set:?} {delta}");
            }
        }
    }

    #[test]
    fn keypoints_must_be_two_or_three_dimensional() {
        for dims in [DIMS_2D, DIMS_3D] {
            assert_eq!(
                OutputContract::new(OutputSet::Hand, dims).validate(),
                Ok(()),
                "{dims}"
            );
        }
        let mut c = OutputContract::new(OutputSet::Hand, DIMS_3D);
        c.output_dims = 4;
        assert_eq!(c.validate().unwrap_err().field(), Some("output_dims"));
        c.output_dims = 1;
        assert_eq!(c.validate().unwrap_err().field(), Some("output_dims"));
    }

    #[test]
    fn blendshapes_cannot_be_declared_as_vectors() {
        let mut c = OutputContract::new(OutputSet::FaceBlendshapes, DIMS_3D);
        c.output_dims = 3;
        assert_eq!(c.validate().unwrap_err().field(), Some("output_dims"));
    }

    #[test]
    fn a_box_is_four_values_and_any_positive_slot_count() {
        assert_eq!(OutputContract::boxes(1).validate(), Ok(()));
        assert_eq!(OutputContract::boxes(64).validate(), Ok(()));
        let e = OutputContract::boxes(0).validate().unwrap_err();
        assert_eq!(e.field(), Some("output_length"));
        let mut c = OutputContract::boxes(5);
        c.output_dims = 5;
        assert_eq!(c.validate().unwrap_err().field(), Some("output_dims"));
    }
}
