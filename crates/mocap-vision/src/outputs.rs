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
//!
//! [`MonocularLift`] is the other kind of contract in here: not a width, but what a
//! single-camera 3D lift would have to declare about its depth. **Nothing implements it** --
//! see the type's own documentation and `VIS-4`.

use crate::config::{ConfigError, bad_field};
use mocap_core::stream::{BodyObservation, JointMeasurement, Space};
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

/// Bins per classified pixel in a coordinate-classification head. RTMPose's
/// `simcc_split_ratio` default is 2.0, i.e. half-pixel resolution.
pub const SIMCC_SPLIT: f32 = 2.0;

/// The declared bin count for a coordinate-classification head over `extent` pixels, at
/// [`SIMCC_SPLIT`] bins per pixel.
///
/// This is the figure a config's default carries, not a figure read back out of one: a
/// declared `keypoint_bins` is checked against [`simcc_bins_bounds`] and may legitimately
/// differ from this.
pub fn simcc_bins(extent: usize) -> usize {
    (extent as f32 * SIMCC_SPLIT).round().max(2.0) as usize
}

/// Eager validation of a declared coordinate-classification bin count against the pixel
/// `extent` the head classifies (`VIS-10`).
///
/// A coordinate-classification (SimCC) head does not regress a coordinate: it classifies one of
/// `bins` positions per axis, so the bin count is an **output shape** in exactly the way
/// [`OutputContract::output_length`] is, and it is declared here rather than derived inside a
/// backend crate for the same reason that one is — a figure a backend computes for itself is a
/// figure no config can be wrong about, and a mistake in it surfaces as a tensor shape instead
/// of a named field.
///
/// Two bounds, both with a reason:
///
/// - **at least 2.** One bin classifies nothing: every coordinate decodes to the same position.
/// - **at least `extent`.** Fewer bins than pixels is a classification coarser than the input it
///   reads, which throws away resolution the pixels already carry; RTMPose's split ratio is
///   `>= 1` for this reason, and 2.0 for sub-pixel accuracy.
///
/// **What is deliberately not checked.** That `bins == simcc_bins(extent)`, which would make the
/// field a restatement of the derivation and leave nothing declared — the point of declaring it
/// is that a config may say half-pixel or quarter-pixel and be held to it. And no upper bound:
/// the only honest one would be an invented split ratio, and this crate does not invent figures.
pub fn simcc_bins_bounds(
    field: &'static str,
    bins: usize,
    extent: usize,
) -> Result<(), ConfigError> {
    if bins < 2 {
        return bad_field(
            field,
            bins,
            "one bin classifies nothing; coordinate classification needs at least 2",
        );
    }
    if bins < extent {
        return bad_field(
            field,
            bins,
            format!(
                "the head classifies {extent} px, so fewer than {extent} bins is coarser than \
                 the input ({SIMCC_SPLIT} bins per pixel is {})",
                simcc_bins(extent)
            ),
        );
    }
    Ok(())
}

/// Where a joint's depth came from, which is the question a consumer of a single-camera
/// stream has to be able to answer. Derived from [`Space`] alone — the field is already on
/// the wire, so distinguishing a lift from a triangulation costs `mocap-core` nothing new.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthSource {
    /// `Space::World`: fused from two or more views (`fusion::triangulate`). Metric, with a
    /// covariance derived from the reprojection residuals.
    Triangulated,
    /// `Space::Image { depth_hint: true }`: a **monocular lift**. The depth is a guess from
    /// one view, and [`MonocularLift`] is what it must declare about itself.
    Lifted,
    /// `Space::Image { depth_hint: false }`: 2D only, the third component is a literal `0`
    /// and means nothing. This is what single-camera mode emits today.
    None,
}

impl DepthSource {
    pub fn of(space: &Space) -> DepthSource {
        match space {
            Space::World => DepthSource::Triangulated,
            Space::Image {
                depth_hint: true, ..
            } => DepthSource::Lifted,
            Space::Image {
                depth_hint: false, ..
            } => DepthSource::None,
        }
    }
}

/// A lifted joint as the lift computes it, before it becomes a [`JointMeasurement`].
///
/// The two confidences and the two sigmas are separate because that is the whole point: the
/// pixel position and the depth are not known equally well, and a single number cannot say so.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftedJoint {
    /// Index into the lifted topology.
    pub joint_id: u16,
    /// `[u, v]` in pixels of the intrinsics-corrected image.
    pub pixel: [f32; 2],
    /// What the 2D head said about `pixel`, in `[0, 1]`.
    pub pixel_confidence: f32,
    /// In-image standard deviation, pixels.
    pub pixel_sigma: f32,
    /// Metric depth along the optical axis, metres. Must be positive: a joint behind the
    /// camera is not a lift, it is a failure.
    pub depth: f32,
    /// What the lift says about `depth`, in `[0, 1]`. Separately estimated, and capped: see
    /// [`MonocularLift::max_depth_confidence`].
    pub depth_confidence: f32,
    /// Depth standard deviation, metres.
    pub depth_sigma: f32,
}

/// Everything that goes wrong when an emitter or a consumer checks a lift against its
/// contract. Every variant names the joint, because a stream is checked per joint.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum LiftError {
    #[error("{set} is not a keypoint set, so there is nothing to lift")]
    NotKeypoints { set: String },
    #[error("a lift emits Space::Image {{ depth_hint: true }}, not {found:?}")]
    WrongSpace { found: DepthSource },
    #[error("a lift of {want} must declare skeleton_id = {want}, not {found:?}")]
    WrongTopology { want: &'static str, found: String },
    #[error("a lift of {want} is {want_len} joints, not {found}")]
    WrongLength {
        want: &'static str,
        want_len: usize,
        found: usize,
    },
    #[error("joint {joint}: a lifted position must carry a 3x3 covariance, and this one has none")]
    NoCovariance { joint: u16 },
    #[error("joint {joint}: a lifted covariance is 9 values (3x3 row-major), not {found}")]
    CovarianceLength { joint: u16, found: usize },
    #[error(
        "joint {joint}: depth sigma {depth_sigma} m is under {fraction} of the depth \
         {depth} m, so the lift claims a precision a single view cannot give it"
    )]
    DepthTooPrecise {
        joint: u16,
        depth: f32,
        depth_sigma: f32,
        fraction: f32,
    },
    #[error("joint {joint}: confidence {confidence} exceeds the lift's cap of {max}")]
    TooConfident {
        joint: u16,
        confidence: f32,
        max: f32,
    },
    #[error("joint {joint}: no position, so its confidence must be 0, not {confidence}")]
    AbsentButConfident { joint: u16, confidence: f32 },
    #[error("joint {joint}: {field} = {value} is not a usable number")]
    BadInput {
        joint: u16,
        field: &'static str,
        value: f32,
    },
}

/// **The monocular-lift contract (`VIS-4`). Nothing in this repository implements a lift.**
///
/// The SPEC's single-camera mode is specified to emit 2D "plus an estimated monocular 3D lift
/// flagged as low-confidence depth". `VIS-1` found there is no lift and no model to build one
/// from (`BURN-5`), so [`fusion::fuse_frame`](crate::fusion::fuse_frame) emits 2D with
/// `depth_hint: false` and says so. This type is the *other* half of that honesty: what a lift
/// would have to carry, declared before anything fills it, so the first implementation cannot
/// invent its own answer and so a consumer can check what it is handed.
///
/// # What a lift emits
///
/// 1. **The same topology, three dimensions wide.** A lift does not change the point order; it
///    adds a component. [`MonocularLift::contract`] is the 2D head's [`OutputContract`] with
///    [`DIMS_3D`], over the same [`OutputSet`], and only for a keypoint set
///    ([`OutputSet::is_keypoints`]) — there is no lifting a box or a blendshape weight.
/// 2. **`Space::Image { camera_id, depth_hint: true }`**, with positions `[u, v, depth]`: `u`
///    and `v` in pixels of the intrinsics-corrected image of `camera_id`, `depth` in metres
///    along that camera's optical axis. This is the single legitimate producer of
///    `depth_hint: true` in this crate, and it is how a consumer tells the three cases apart in
///    one match on a field `mocap-core` already carries: see [`DepthSource`]. A triangulated
///    joint is [`Space::World`] in metres; a 2D-only joint is `depth_hint: false` with a
///    literal `0` third component. Nothing is added to the stream format to express this,
///    deliberately: `mocap-core`'s rule is that **consumers must handle both 2D and 3D, or
///    declare in their capabilities that they accept only 3D**, and a consumer that accepts
///    only 3D must reject [`DepthSource::Lifted`] too — it is not fused 3D, it is one view's
///    guess wearing three components.
/// 3. **Two uncertainties, not one.** `mocap-core`'s [`Measurement`](mocap_core::stream::Measurement)
///    and [`JointMeasurement`] carry one `confidence` and an optional `covariance`, and a depth
///    reported at the confidence of the 2D detection it came from would be a lie — the pixel is
///    *measured*, the depth is *inferred*. So:
///    * `confidence` describes the position **as a whole**, which makes it the weaker of the
///      two components: `min(pixel_confidence, depth_confidence)`, and never above
///      [`max_depth_confidence`](MonocularLift::max_depth_confidence) (0.5 by default — the
///      same cap `fusion`'s `quality` puts on a one-camera session, and for the same reason:
///      one camera cannot produce fused 3D).
///    * `covariance` is **mandatory** for a lifted position: 3x3 row-major in the units of
///      `position`, which are mixed — px², px·m, m². The depth term is therefore *not*
///      comparable to the in-image ones, so what the contract pins numerically is the depth's
///      uncertainty relative to the depth itself: at least
///      [`min_depth_sigma_fraction`](MonocularLift::min_depth_sigma_fraction) of it (10% by
///      default). The covariance is also where the in-image precision survives the single
///      `confidence`: a consumer that reads it recovers both, and one that reads only
///      `confidence` is *under*-confident about the pixels rather than over-confident about the
///      depth. That asymmetry is the choice this contract makes, because only one of those two
///      errors puts a fictional limb in the world frame.
///    * A joint the 2D head did not see is `position: None` with `confidence` 0 and no
///      covariance — absent, exactly as `fusion` already reports a joint fewer than two views
///      saw. It is not a depth of zero.
///
/// As `mocap-core` puts it for covariance generally, this is a hint and not a promise of
/// Gaussian noise; what the contract pins is that the hint exists and is not isotropic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonocularLift {
    /// The keypoint set being lifted. The output topology is the same one.
    pub set: OutputSet,
    /// The smallest fraction of the depth its standard deviation may be. Dimensionless, so
    /// it says something a px-against-m comparison could not.
    pub min_depth_sigma_fraction: f32,
    /// The highest confidence any lifted joint may carry.
    pub max_depth_confidence: f32,
}

impl MonocularLift {
    /// A depth inferred from one view is uncertain in *scale*: 10% of the depth is the
    /// floor this contract puts on what a lift may claim. The number is a floor on a
    /// *declaration*, not a measured statistic — nothing here has measured a lift, because
    /// there is no lift.
    pub const DEFAULT_DEPTH_SIGMA_FRACTION: f32 = 0.1;
    /// The same 0.5 a one-camera session's `quality` is capped at: one camera does not make 3D.
    pub const DEFAULT_MAX_DEPTH_CONFIDENCE: f32 = 0.5;

    /// The contract for lifting `set`, or [`LiftError::NotKeypoints`] for a set that has no
    /// depth to add.
    pub fn new(set: OutputSet) -> Result<MonocularLift, LiftError> {
        if !set.is_keypoints() {
            return Err(LiftError::NotKeypoints {
                set: format!("{set:?}"),
            });
        }
        Ok(MonocularLift {
            set,
            min_depth_sigma_fraction: MonocularLift::DEFAULT_DEPTH_SIGMA_FRACTION,
            max_depth_confidence: MonocularLift::DEFAULT_MAX_DEPTH_CONFIDENCE,
        })
    }

    /// The topology id a lift of this set emits, which is the 2D head's unchanged.
    pub fn topology_id(&self) -> &'static str {
        self.set
            .topology_id()
            .expect("a keypoint set has a topology")
    }

    /// The output contract: the same set, `DIMS_3D` wide.
    pub fn contract(&self) -> OutputContract {
        OutputContract::new(self.set, DIMS_3D)
    }

    /// The one space a lift may emit in.
    pub fn space(&self, camera_id: impl Into<String>) -> Space {
        Space::Image {
            camera_id: camera_id.into(),
            depth_hint: true,
        }
    }

    /// Encode one lifted joint, refusing anything the contract forbids. This is the *encoder*
    /// of a lift's output, not a lift: every number in [`LiftedJoint`] is the caller's.
    pub fn measure(&self, j: &LiftedJoint) -> Result<JointMeasurement, LiftError> {
        let bad = |field: &'static str, value: f32| LiftError::BadInput {
            joint: j.joint_id,
            field,
            value,
        };
        for (field, value) in [
            ("pixel_confidence", j.pixel_confidence),
            ("depth_confidence", j.depth_confidence),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(bad(field, value));
            }
        }
        for (field, value) in [
            ("pixel_sigma", j.pixel_sigma),
            ("depth_sigma", j.depth_sigma),
            ("depth", j.depth),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(bad(field, value));
            }
        }
        if j.depth_sigma < self.min_depth_sigma_fraction * j.depth {
            return Err(LiftError::DepthTooPrecise {
                joint: j.joint_id,
                depth: j.depth,
                depth_sigma: j.depth_sigma,
                fraction: self.min_depth_sigma_fraction,
            });
        }
        if j.depth_confidence > self.max_depth_confidence {
            return Err(LiftError::TooConfident {
                joint: j.joint_id,
                confidence: j.depth_confidence,
                max: self.max_depth_confidence,
            });
        }
        let pv = j.pixel_sigma * j.pixel_sigma;
        let dv = j.depth_sigma * j.depth_sigma;
        Ok(JointMeasurement {
            joint_id: j.joint_id,
            position: Some([j.pixel[0], j.pixel[1], j.depth]),
            rotation: None,
            // The whole triple's confidence is its weakest component's.
            confidence: j.pixel_confidence.min(j.depth_confidence),
            covariance: Some(vec![pv, 0.0, 0.0, 0.0, pv, 0.0, 0.0, 0.0, dv]),
        })
    }

    /// A joint the 2D head did not see: absent, not a depth of zero.
    pub fn unobserved(joint_id: u16) -> JointMeasurement {
        JointMeasurement {
            joint_id,
            position: None,
            rotation: None,
            confidence: 0.0,
            covariance: None,
        }
    }

    /// Check one joint against the contract, from what is on the wire. The emitter's
    /// `pixel_confidence` is not on the wire, so the ratio between the two confidences is the
    /// encoder's to enforce ([`measure`](MonocularLift::measure)); what a *consumer* can hold a
    /// stream to is everything below.
    pub fn check_joint(&self, j: &JointMeasurement) -> Result<(), LiftError> {
        let Some(position) = j.position else {
            return if j.confidence == 0.0 {
                Ok(())
            } else {
                Err(LiftError::AbsentButConfident {
                    joint: j.joint_id,
                    confidence: j.confidence,
                })
            };
        };
        if j.confidence > self.max_depth_confidence {
            return Err(LiftError::TooConfident {
                joint: j.joint_id,
                confidence: j.confidence,
                max: self.max_depth_confidence,
            });
        }
        let Some(cov) = j.covariance.as_ref() else {
            return Err(LiftError::NoCovariance { joint: j.joint_id });
        };
        if cov.len() != 9 {
            return Err(LiftError::CovarianceLength {
                joint: j.joint_id,
                found: cov.len(),
            });
        }
        let depth_sigma = cov[8].max(0.0).sqrt();
        if depth_sigma < self.min_depth_sigma_fraction * position[2] {
            return Err(LiftError::DepthTooPrecise {
                joint: j.joint_id,
                depth: position[2],
                depth_sigma,
                fraction: self.min_depth_sigma_fraction,
            });
        }
        Ok(())
    }

    /// Check a whole lifted keypoint list: the space, the joint count and every joint.
    pub fn check_joints(
        &self,
        space: &Space,
        joints: &[JointMeasurement],
    ) -> Result<(), LiftError> {
        let found = DepthSource::of(space);
        if found != DepthSource::Lifted {
            return Err(LiftError::WrongSpace { found });
        }
        if joints.len() != self.set.width() {
            return Err(LiftError::WrongLength {
                want: self.topology_id(),
                want_len: self.set.width(),
                found: joints.len(),
            });
        }
        joints.iter().try_for_each(|j| self.check_joint(j))
    }

    /// [`check_joints`](MonocularLift::check_joints) plus the observation's declared topology.
    pub fn check_body(&self, obs: &BodyObservation) -> Result<(), LiftError> {
        if obs.skeleton_id != self.topology_id() {
            return Err(LiftError::WrongTopology {
                want: self.topology_id(),
                found: obs.skeleton_id.clone(),
            });
        }
        self.check_joints(&obs.space, &obs.joints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lifted joint that satisfies the contract, for the checks below to perturb.
    fn lifted(joint_id: u16) -> LiftedJoint {
        LiftedJoint {
            joint_id,
            pixel: [640.0, 360.0],
            pixel_confidence: 0.9,
            pixel_sigma: 2.0,
            depth: 3.5,
            depth_confidence: 0.4,
            depth_sigma: 0.7,
        }
    }

    #[test]
    fn a_lift_is_the_same_topology_three_dimensions_wide() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let c = lift.contract();
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(c.output_dims, DIMS_3D);
        assert_eq!(c.output_length, OutputSet::BodyCanonical.width());
        assert_eq!(lift.topology_id(), topology::CANONICAL_BODY);
        // Every keypoint set can be lifted; nothing else can.
        for set in OutputSet::ALL {
            assert_eq!(
                MonocularLift::new(set).is_ok(),
                set.is_keypoints(),
                "{set:?}"
            );
        }
        let e = MonocularLift::new(OutputSet::Boxes).unwrap_err();
        assert!(e.to_string().contains("nothing to lift"), "{e}");
    }

    #[test]
    fn the_three_depth_sources_are_told_apart_by_space_alone() {
        // The one question a consumer of a single-camera stream has to answer, and the whole
        // reason `depth_hint` carries the lift rather than a new field in `mocap-core`.
        let lift = MonocularLift::new(OutputSet::Hand).unwrap();
        assert_eq!(
            DepthSource::of(&lift.space("cam0")),
            DepthSource::Lifted,
            "a lift is the only legitimate depth_hint: true"
        );
        assert_eq!(DepthSource::of(&Space::World), DepthSource::Triangulated);
        assert_eq!(
            DepthSource::of(&Space::Image {
                camera_id: "cam0".into(),
                depth_hint: false,
            }),
            DepthSource::None,
            "2D with a literal 0 third component is not a lift"
        );
    }

    #[test]
    fn a_lifted_joint_carries_a_mandatory_covariance_and_the_weaker_confidence() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let j = lift.measure(&lifted(3)).unwrap();
        assert_eq!(j.position, Some([640.0, 360.0, 3.5]));
        // The whole triple's confidence is the depth's, not the detector's 0.9.
        assert_eq!(j.confidence, 0.4);
        let cov = j.covariance.clone().expect("a lifted position has one");
        assert_eq!(cov.len(), 9);
        assert_eq!((cov[0], cov[4]), (4.0, 4.0), "px^2 in the image plane");
        assert!(
            (cov[8] - 0.49).abs() < 1e-6,
            "m^2 along the optical axis: {cov:?}"
        );
        // 0.7 m on a 3.5 m depth: 20%, twice the floor the contract puts on a lift.
        assert!(cov[8].sqrt() >= 0.1 * 3.5);
        assert_eq!(lift.check_joint(&j), Ok(()));
    }

    #[test]
    fn a_depth_claimed_to_millimetres_from_one_view_is_refused_by_both_sides() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let mut j = lifted(1);
        j.depth_sigma = 0.001; // a millimetre, from one camera and no model
        let e = lift.measure(&j).unwrap_err();
        assert!(
            matches!(e, LiftError::DepthTooPrecise { joint: 1, .. }),
            "{e}"
        );
        // And on the wire, where the consumer has the covariance and the depth to go by.
        let mut wire = lift.measure(&lifted(1)).unwrap();
        wire.covariance = Some(vec![4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1e-6]);
        assert!(matches!(
            lift.check_joint(&wire).unwrap_err(),
            LiftError::DepthTooPrecise { .. }
        ));
    }

    #[test]
    fn a_lift_may_not_pass_the_two_dimensional_confidence_through() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let mut j = lifted(2);
        j.depth_confidence = j.pixel_confidence; // 0.9: the lie this contract exists to stop
        let e = lift.measure(&j).unwrap_err();
        assert!(
            matches!(e, LiftError::TooConfident { joint: 2, max, .. } if max == 0.5),
            "{e}"
        );
        let mut wire = lift.measure(&lifted(2)).unwrap();
        wire.confidence = 0.9;
        assert!(matches!(
            lift.check_joint(&wire).unwrap_err(),
            LiftError::TooConfident { .. }
        ));
    }

    #[test]
    fn a_lifted_position_without_a_covariance_is_refused_and_an_absent_one_is_not() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let mut j = lift.measure(&lifted(4)).unwrap();
        j.covariance = None;
        assert_eq!(
            lift.check_joint(&j),
            Err(LiftError::NoCovariance { joint: 4 })
        );
        j.covariance = Some(vec![0.0; 3]);
        assert_eq!(
            lift.check_joint(&j),
            Err(LiftError::CovarianceLength { joint: 4, found: 3 })
        );
        // A joint the 2D head did not see: absent, no covariance, zero confidence.
        let mut absent = MonocularLift::unobserved(4);
        assert_eq!(lift.check_joint(&absent), Ok(()));
        absent.confidence = 0.3;
        assert_eq!(
            lift.check_joint(&absent),
            Err(LiftError::AbsentButConfident {
                joint: 4,
                confidence: 0.3
            })
        );
    }

    #[test]
    fn a_lifted_observation_is_checked_whole() {
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        let joints: Vec<_> = (0..lift.set.width() as u16)
            .map(|i| lift.measure(&lifted(i)).unwrap())
            .collect();
        let good = BodyObservation {
            skeleton_id: topology::CANONICAL_BODY.to_string(),
            space: lift.space("cam0"),
            joints: joints.clone(),
        };
        assert_eq!(lift.check_body(&good), Ok(()));

        // The 2D-only observation single-camera mode emits today is *not* a lift, and the
        // contract says so rather than accepting it as one.
        let mut two_d = good.clone();
        two_d.space = Space::Image {
            camera_id: "cam0".into(),
            depth_hint: false,
        };
        assert_eq!(
            lift.check_body(&two_d),
            Err(LiftError::WrongSpace {
                found: DepthSource::None
            })
        );
        // Nor is fused 3D.
        let mut fused = good.clone();
        fused.space = Space::World;
        assert!(matches!(
            lift.check_body(&fused),
            Err(LiftError::WrongSpace {
                found: DepthSource::Triangulated
            })
        ));
        // A truncated list, and the wrong topology, each named.
        let mut short = good.clone();
        short.joints.truncate(10);
        assert!(matches!(
            lift.check_body(&short).unwrap_err(),
            LiftError::WrongLength {
                want_len: 55,
                found: 10,
                ..
            }
        ));
        let mut wrong = good.clone();
        wrong.skeleton_id = topology::COCO_17.to_string();
        assert!(matches!(
            lift.check_body(&wrong).unwrap_err(),
            LiftError::WrongTopology { .. }
        ));
    }

    #[test]
    fn nothing_in_this_crate_produces_a_lift() {
        // The honest half of `VIS-4`: the contract above is declared and tested, and there is
        // no lift to satisfy it. The only thing that emits a single-camera observation is
        // `fusion::fuse_frame`, which emits `depth_hint: false` — asserted against a synthetic
        // single-view stream in `tests/fusion.rs`
        // (`a_single_view_stream_is_not_a_lift_and_the_contract_says_which_part_is_missing`).
        // A lift needs a depth model, which is `BURN-5`, and this crate implements no model by
        // mandate.
        let lift = MonocularLift::new(OutputSet::BodyCanonical).unwrap();
        assert_eq!(
            DepthSource::of(&Space::Image {
                camera_id: "cam0".into(),
                depth_hint: false,
            }),
            DepthSource::None,
            "if this ever becomes Lifted, something started inventing depths"
        );
        assert_eq!(lift.max_depth_confidence, 0.5);
        assert_eq!(lift.min_depth_sigma_fraction, 0.1);
    }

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
