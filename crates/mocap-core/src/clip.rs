//! The curve vocabulary a clip's keyframes are expressed in, and the per-kind tolerance a
//! reduction is measured against (see README.md, "A bake can ask for reduced keys").
//!
//! These two types live here rather than in `mocap-retarget`, which owns the reduction
//! *algorithm*, for one reason: [`crate::protocol`] has to name them — `Command::Bake` carries a
//! [`ReduceOptions`] and `Event::BakeKeys` carries a key set per [`Curve`] — and the protocol may
//! not depend on the retargeter (`tools/check_deps.py`: this crate names no workspace crate).
//! So the vocabulary is here and the algorithm stays there; `mocap_retarget::clip` re-exports
//! both, so `Clip::curves`, `Clip::layers` and `reduce` read exactly as they did.
//!
//! Nothing here interprets a curve. Which layer a curve belongs to needs the rig's joint groups
//! and is `mocap_retarget::clip::layer_of`'s; what a curve's value *is* needs a `Pose` and is
//! `mocap_retarget::clip::sample`'s.

use serde::{Deserialize, Serialize};

/// One animatable curve of a clip.
///
/// A joint index rather than a bone name, because the index is what `PoseFrame.pose.rotations`
/// is ordered by: both sides of the protocol already agree on the skeleton (`skeleton_id`), and
/// `Command::DescribeRig` is how a client learns the names in that order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Curve {
    /// The skeleton's root translation.
    Root,
    /// A bone's local rotation, by joint index on the clip's skeleton.
    Bone(usize),
    /// One face weight, by index in the face set.
    Face(usize),
    /// One deformation-layer channel, by name.
    Channel(String),
}

/// Per-kind reduction tolerance; a curve may drop a frame the player reconstructs this closely.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReduceOptions {
    /// Root translation, in metres.
    pub position: f32,
    /// Bone rotation, in radians.
    pub rotation: f32,
    /// Face weights and deformation channels, unitless.
    pub weight: f32,
}

impl Default for ReduceOptions {
    /// The house tolerance: 1 mm, 1 mrad, and 1/1000 of a weight's range.
    fn default() -> ReduceOptions {
        ReduceOptions {
            position: 1e-3,
            rotation: 1e-3,
            weight: 1e-3,
        }
    }
}

impl ReduceOptions {
    pub fn tolerance(&self, c: &Curve) -> f32 {
        match c {
            Curve::Root => self.position,
            Curve::Bone(_) => self.rotation,
            Curve::Face(_) | Curve::Channel(_) => self.weight,
        }
    }

    /// Everything keyed on every frame: a reduction that drops nothing.
    pub fn lossless() -> ReduceOptions {
        ReduceOptions {
            position: 0.0,
            rotation: 0.0,
            weight: 0.0,
        }
    }
}
