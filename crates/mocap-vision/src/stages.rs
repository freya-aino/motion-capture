//! The four-stage extraction hierarchy (SPEC.md "Hierarchy"), as configs with eager shape
//! validation.
//!
//! Stage 0 detect, 1 refine, 2 detail, 3 track. Every constraint the SPEC states is encoded
//! here and checked at construction, so a bad resolution or a head that disagrees with its
//! topology is an error at config time rather than a tensor-shape panic inside a framework.
//! Nothing in this module runs a model; it only describes one.

use crate::config::{ConfigError, HeadConfig, bad_field};
use crate::outputs::{DIMS_2D, DIMS_3D, OutputContract, OutputSet, simcc_bins, simcc_bins_bounds};
use serde::{Deserialize, Serialize};

/// The backbone strides whose feature maps the heads consume, shallow to deep (SPEC.md
/// "Hierarchy": predictions at multiple backbone scales).
pub const BACKBONE_STRIDES: [usize; 3] = [8, 16, 32];
/// Stride of the deepest feature map; input resolutions are multiples of it.
pub const DEEPEST_STRIDE: usize = 32;
/// The head's initial predictor applies two kernel-size-2 C2f blocks, so the feature map
/// shrinks by 4 in total and the deepest map must be at least 5x5 (mocap-burn SPEC.md,
/// "Known legacy quirks found while porting").
pub const DEEPEST_SHRINK: usize = 4;
pub const MIN_DEEPEST_SIDE: usize = DEEPEST_SHRINK + 1;
/// Smallest input the pyramid supports at all: 5 * 32.
pub const MIN_INPUT_SIZE: usize = MIN_DEEPEST_SIDE * DEEPEST_STRIDE;
/// The detect stage runs on a downscaled full frame, "e.g. 224-640 px" (SPEC.md "Hierarchy").
pub const DETECT_MIN_INPUT: usize = 224;
pub const DETECT_MAX_INPUT: usize = 640;

/// One stage of the per-camera hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Detect,
    Refine,
    Detail,
    Track,
}

impl Stage {
    /// Coarse to fine, in the order the SPEC's hierarchy table lists them.
    pub const ALL: [Stage; 4] = [Stage::Detect, Stage::Refine, Stage::Detail, Stage::Track];

    /// The stage number used in the SPEC table (0..=3).
    pub fn index(self) -> usize {
        match self {
            Stage::Detect => 0,
            Stage::Refine => 1,
            Stage::Detail => 2,
            Stage::Track => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Stage::Detect => "detect",
            Stage::Refine => "refine",
            Stage::Detail => "detail",
            Stage::Track => "track",
        }
    }

    /// Stage 2 is "optional, can be skipped under latency pressure"; the others always run.
    pub fn is_optional(self) -> bool {
        self == Stage::Detail
    }
}

/// Check an input resolution against the feature pyramid and return the deepest map's side.
pub fn deepest_side(field: &'static str, input_size: usize) -> Result<usize, ConfigError> {
    if !input_size.is_multiple_of(DEEPEST_STRIDE) {
        return bad_field(
            field,
            input_size,
            format!("must be a multiple of the deepest stride {DEEPEST_STRIDE}"),
        );
    }
    let side = input_size / DEEPEST_STRIDE;
    if side < MIN_DEEPEST_SIDE {
        return bad_field(
            field,
            input_size,
            format!(
                "deepest feature map would be {side}x{side}; the initial predictor shrinks it \
                 by {DEEPEST_SHRINK}, so it must be at least {MIN_DEEPEST_SIDE}x{MIN_DEEPEST_SIDE} \
                 (input >= {MIN_INPUT_SIZE})"
            ),
        );
    }
    Ok(side)
}

/// Stage 0: boxes from the downscaled full frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectConfig {
    /// Square input resolution of the downscaled frame.
    pub input_size: usize,
    /// Maximum boxes predicted per class (the head's output slots).
    pub max_boxes: usize,
    /// Person boxes (roadmap 0.1) in addition to face and hand boxes.
    pub persons: bool,
    pub faces: bool,
    pub hands: bool,
    pub head: HeadConfig,
}

impl Default for DetectConfig {
    /// The existing face-box prototype: 224 px, up to 5 boxes.
    fn default() -> DetectConfig {
        DetectConfig {
            input_size: 224,
            max_boxes: 5,
            persons: false,
            faces: true,
            hands: false,
            head: HeadConfig::prototype(),
        }
    }
}

impl DetectConfig {
    pub fn validated(self) -> Result<DetectConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.input_size < DETECT_MIN_INPUT || self.input_size > DETECT_MAX_INPUT {
            return bad_field(
                "input_size",
                self.input_size,
                format!("the detect stage runs at {DETECT_MIN_INPUT}-{DETECT_MAX_INPUT} px"),
            );
        }
        let side = deepest_side("input_size", self.input_size)?;
        if !self.persons && !self.faces && !self.hands {
            return bad_field(
                "persons/faces/hands",
                "false",
                "the detect stage must emit at least one box class",
            );
        }
        self.head.validate()?;
        if self.head.feature_shapes()[2].height != side {
            return bad_field(
                "head.input_length",
                self.head.input_length,
                format!(
                    "input_size {} implies a {side}x{side} deepest map ({} positions)",
                    self.input_size,
                    side * side
                ),
            );
        }
        self.output().validate()?;
        if self.head.output_length != self.max_boxes {
            return bad_field(
                "head.output_length",
                self.head.output_length,
                format!("max_boxes is {}", self.max_boxes),
            );
        }
        if self.head.output_dims != 4 {
            return bad_field(
                "head.output_dims",
                self.head.output_dims,
                "a box has 4 values",
            );
        }
        Ok(())
    }

    /// Boxes, 4 values each.
    pub fn output(&self) -> OutputContract {
        OutputContract::boxes(self.max_boxes)
    }
}

/// Stage 1: keypoints from a per-subject crop, by iterative residual refinement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RefineConfig {
    /// Square crop resolution fed to the backbone.
    pub crop_size: usize,
    /// Residual refinement steps after the initial prediction (RePFormer-style).
    pub refinements: usize,
    /// Values per keypoint: 2 for image-plane keypoints, 3 with a depth/lift channel.
    pub keypoint_dims: usize,
    /// Bins per axis in the coordinate classification (`VIS-10`).
    ///
    /// The frame this stage classifies in is the whole crop, so the extent is
    /// [`Self::crop_size`] and the default is [`simcc_bins`] of it. Declared rather than left
    /// to the backend: see [`simcc_bins_bounds`].
    pub keypoint_bins: usize,
    /// The keypoint sets this stage emits, in a fixed order.
    pub outputs: Vec<OutputSet>,
    /// Margin added around the stage-0 box before cropping, as a fraction of the box size.
    pub crop_margin: f32,
}

impl Default for RefineConfig {
    fn default() -> RefineConfig {
        let crop_size = 256;
        RefineConfig {
            crop_size,
            refinements: HeadConfig::NUM_PREDICTIONS - 1,
            keypoint_dims: DIMS_2D,
            keypoint_bins: simcc_bins(crop_size),
            outputs: vec![
                OutputSet::BodyCanonical,
                OutputSet::FaceLandmarks,
                OutputSet::Hand,
            ],
            crop_margin: 0.25,
        }
    }
}

impl RefineConfig {
    pub fn validated(self) -> Result<RefineConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        deepest_side("crop_size", self.crop_size)?;
        if self.refinements == 0 {
            return bad_field(
                "refinements",
                self.refinements,
                "iterative refinement needs at least one residual step",
            );
        }
        if self.keypoint_dims != DIMS_2D && self.keypoint_dims != DIMS_3D {
            return bad_field(
                "keypoint_dims",
                self.keypoint_dims,
                "keypoints are 2D or 3D",
            );
        }
        if self.outputs.is_empty() {
            return bad_field("outputs", "[]", "the refine stage must emit something");
        }
        for set in &self.outputs {
            if !set.is_keypoints() {
                return bad_field(
                    "outputs",
                    format!("{set:?}"),
                    "the refine stage emits keypoint sets only (blendshapes are stage 2)",
                );
            }
            OutputContract::new(*set, self.keypoint_dims).validate()?;
        }
        simcc_bins_bounds("keypoint_bins", self.keypoint_bins, self.crop_size)?;
        if !(0.0..=1.0).contains(&self.crop_margin) || !self.crop_margin.is_finite() {
            return bad_field(
                "crop_margin",
                self.crop_margin,
                "a crop margin is a fraction of the box size in [0, 1]",
            );
        }
        Ok(())
    }

    /// Total predictions per subject: the initial one plus the refinements.
    pub fn predictions(&self) -> usize {
        self.refinements + 1
    }

    pub fn contracts(&self) -> Vec<OutputContract> {
        self.outputs
            .iter()
            .map(|s| OutputContract::new(*s, self.keypoint_dims))
            .collect()
    }
}

/// Stage 2: the tight face / hand crops. Optional.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetailConfig {
    /// Square crop resolution. Higher than the refine crop: part crops are "re-run at higher
    /// resolution through the backbone" (SPEC.md "Cascade", step 5).
    pub crop_size: usize,
    /// The face branch ends in the ARKit-52 blendshape regressor plus head pose and gaze.
    pub face: bool,
    /// Hand state / fine hand keypoints.
    pub hands: bool,
    /// Classes in the expression distribution (SPEC.md stage 2: "expression class
    /// distribution"); 0 disables it.
    pub expression_classes: usize,
    /// Width of the expression latent; 0 disables it.
    pub expression_latent: usize,
    /// Minimum stage-1 confidence for this stage to run on a subject.
    pub gate_confidence: f32,
}

impl Default for DetailConfig {
    fn default() -> DetailConfig {
        DetailConfig {
            crop_size: 256,
            face: true,
            hands: true,
            expression_classes: 8,
            expression_latent: 32,
            gate_confidence: 0.5,
        }
    }
}

impl DetailConfig {
    pub fn validated(self) -> Result<DetailConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        deepest_side("crop_size", self.crop_size)?;
        if !self.face && !self.hands {
            return bad_field(
                "face/hands",
                "false",
                "the detail stage must run on the face, the hands, or both",
            );
        }
        if self.expression_classes == 1 {
            return bad_field(
                "expression_classes",
                self.expression_classes,
                "a distribution over one class carries no information; use 0 to disable",
            );
        }
        if !(0.0..=1.0).contains(&self.gate_confidence) || !self.gate_confidence.is_finite() {
            return bad_field(
                "gate_confidence",
                self.gate_confidence,
                "a confidence gate is in [0, 1]",
            );
        }
        for c in self.face_outputs() {
            c.validate()?;
        }
        Ok(())
    }

    /// The face output contract: ARKit-52 weights, head pose and gaze (SPEC.md "Subject").
    pub fn face_outputs(&self) -> Vec<OutputContract> {
        if !self.face {
            return Vec::new();
        }
        [
            OutputSet::FaceBlendshapes,
            OutputSet::HeadPose,
            OutputSet::Gaze,
        ]
        .iter()
        .map(|s| OutputContract::new(*s, DIMS_3D))
        .collect()
    }
}

/// How stage 3 smooths (SPEC.md: "One-Euro style filter or a learned/Kalman filter").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Smoothing {
    None,
    OneEuro,
    Kalman,
}

/// Stage 3: association and temporal smoothing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackConfig {
    /// IoU above which two boxes may be the same track.
    pub iou_threshold: f32,
    /// Width of the appearance embedding used alongside IoU; 0 means IoU only.
    pub appearance_dims: usize,
    /// How long a track survives without a measurement ("the tracker keeps the track alive for
    /// a configurable time", SPEC.md "Failure modes").
    pub max_age_frames: usize,
    pub smoothing: Smoothing,
}

impl Default for TrackConfig {
    fn default() -> TrackConfig {
        TrackConfig {
            iou_threshold: 0.3,
            appearance_dims: 128,
            max_age_frames: 30,
            smoothing: Smoothing::OneEuro,
        }
    }
}

impl TrackConfig {
    pub fn validated(self) -> Result<TrackConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.iou_threshold.is_finite() || self.iou_threshold <= 0.0 || self.iou_threshold >= 1.0
        {
            return bad_field(
                "iou_threshold",
                self.iou_threshold,
                "an association threshold is in (0, 1)",
            );
        }
        if self.max_age_frames == 0 {
            return bad_field(
                "max_age_frames",
                self.max_age_frames,
                "a track must survive at least one missed frame, or association is pointless",
            );
        }
        Ok(())
    }
}

/// The whole per-camera hierarchy. Cross-stage constraints are checked here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HierarchyConfig {
    pub detect: DetectConfig,
    pub refine: RefineConfig,
    /// Stage 2 is optional.
    pub detail: Option<DetailConfig>,
    pub track: TrackConfig,
}

impl Default for HierarchyConfig {
    fn default() -> HierarchyConfig {
        HierarchyConfig {
            detect: DetectConfig::default(),
            refine: RefineConfig::default(),
            detail: Some(DetailConfig {
                crop_size: 320,
                ..DetailConfig::default()
            }),
            track: TrackConfig::default(),
        }
    }
}

impl HierarchyConfig {
    pub fn validated(self) -> Result<HierarchyConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        self.detect.validate()?;
        self.refine.validate()?;
        self.track.validate()?;
        // Stage 1 crops a region of the frame and feeds it to the backbone at a *higher*
        // resolution than the whole downscaled frame; otherwise the hierarchy gains nothing.
        if self.refine.crop_size < self.detect.input_size {
            return bad_field(
                "refine.crop_size",
                self.refine.crop_size,
                format!(
                    "the refine crop must not be coarser than the detect input ({})",
                    self.detect.input_size
                ),
            );
        }
        if let Some(detail) = &self.detail {
            detail.validate()?;
            if detail.crop_size < self.refine.crop_size {
                return bad_field(
                    "detail.crop_size",
                    detail.crop_size,
                    format!(
                        "part crops are re-run at higher resolution than the refine crop ({})",
                        self.refine.crop_size
                    ),
                );
            }
            if detail.hands && !self.refine.outputs.contains(&OutputSet::Hand) {
                return bad_field(
                    "detail.hands",
                    "true",
                    "hand part crops come from the stage-1 hand keypoints, which are not emitted",
                );
            }
            if detail.face && !self.refine.outputs.contains(&OutputSet::FaceLandmarks) {
                return bad_field(
                    "detail.face",
                    "true",
                    "face part crops come from the stage-1 face landmarks, which are not emitted",
                );
            }
        }
        Ok(())
    }

    /// Which stages run, coarse to fine.
    pub fn active_stages(&self) -> Vec<Stage> {
        Stage::ALL
            .into_iter()
            .filter(|s| *s != Stage::Detail || self.detail.is_some())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect_at(input_size: usize) -> DetectConfig {
        let side = input_size / DEEPEST_STRIDE;
        DetectConfig {
            input_size,
            head: HeadConfig {
                input_length: side * side,
                ..HeadConfig::prototype()
            },
            ..DetectConfig::default()
        }
    }

    #[test]
    fn stage_order_is_detect_refine_detail_track_and_only_detail_is_optional() {
        assert_eq!(
            Stage::ALL.map(|s| s.label()),
            ["detect", "refine", "detail", "track"]
        );
        for (i, s) in Stage::ALL.into_iter().enumerate() {
            assert_eq!(s.index(), i);
        }
        assert_eq!(
            Stage::ALL.into_iter().filter(|s| s.is_optional()).count(),
            1
        );
        assert!(Stage::Detail.is_optional());
    }

    #[test]
    fn default_hierarchy_is_valid_and_runs_all_four_stages() {
        let h = HierarchyConfig::default();
        assert_eq!(h.validate(), Ok(()));
        assert_eq!(h.active_stages(), Stage::ALL.to_vec());
    }

    #[test]
    fn hierarchy_without_detail_runs_three_stages() {
        let h = HierarchyConfig {
            detail: None,
            ..HierarchyConfig::default()
        };
        assert_eq!(h.validate(), Ok(()));
        assert_eq!(
            h.active_stages(),
            vec![Stage::Detect, Stage::Refine, Stage::Track]
        );
    }

    #[test]
    fn deepest_map_of_five_is_the_smallest_accepted_and_four_the_largest_rejected() {
        // mocap-burn SPEC.md: the initial predictor shrinks the map by 4, so 5x5 is the floor.
        assert_eq!(deepest_side("crop_size", 5 * 32), Ok(5));
        let e = deepest_side("crop_size", 4 * 32).expect_err("4x4 is too small");
        assert_eq!(e.field(), Some("crop_size"));
        assert_eq!(e.value(), Some("128"));
        assert_eq!(MIN_INPUT_SIZE, 160);
    }

    #[test]
    fn a_resolution_off_the_stride_grid_is_rejected_naming_the_field() {
        let e = deepest_side("crop_size", 250).expect_err("250 is not a multiple of 32");
        assert_eq!(e.field(), Some("crop_size"));
        assert_eq!(e.value(), Some("250"));
        assert!(e.to_string().contains("32"), "{e}");
    }

    #[test]
    fn detect_resolution_boundaries_are_224_and_640_inclusive() {
        assert_eq!(detect_at(224).validate(), Ok(()));
        assert_eq!(detect_at(640).validate(), Ok(()));
        // The largest invalid value below the range and the smallest above, both on the grid.
        for bad in [192, 672] {
            let e = detect_at(bad).validate().expect_err("outside 224-640");
            assert_eq!(e.field(), Some("input_size"));
            assert_eq!(e.value(), Some(bad.to_string().as_str()));
        }
    }

    #[test]
    fn detect_head_feature_map_must_match_the_input_resolution() {
        let mut d = detect_at(224);
        d.input_size = 256; // the head still expects a 7x7 map
        let e = d.validate().expect_err("stride mismatch");
        assert_eq!(e.field(), Some("head.input_length"));
        assert!(e.to_string().contains("8x8"), "{e}");
    }

    #[test]
    fn detect_head_output_must_match_max_boxes() {
        let mut d = detect_at(224);
        d.max_boxes = 6; // the head has 5 slots
        let e = d.validate().expect_err("slot mismatch");
        assert_eq!(e.field(), Some("head.output_length"));
        assert_eq!(e.value(), Some("5"));
    }

    #[test]
    fn detect_must_emit_at_least_one_box_class() {
        let mut d = detect_at(224);
        d.faces = false;
        let e = d.validate().expect_err("no classes");
        assert_eq!(e.field(), Some("persons/faces/hands"));
    }

    #[test]
    fn detect_box_width_must_be_four() {
        let mut d = detect_at(224);
        d.head.output_dims = 2;
        let e = d.validate().expect_err("a box is 4 values");
        assert_eq!(e.field(), Some("head.output_dims"));
    }

    #[test]
    fn refine_needs_at_least_one_residual_step() {
        let mut r = RefineConfig::default();
        assert_eq!(r.predictions(), HeadConfig::NUM_PREDICTIONS);
        r.refinements = 0;
        let e = r.validate().expect_err("no refinement");
        assert_eq!(e.field(), Some("refinements"));
        r.refinements = 1;
        assert_eq!(r.validate(), Ok(()));
        assert_eq!(r.predictions(), 2);
    }

    #[test]
    fn refine_rejects_a_non_keypoint_output_set() {
        let r = RefineConfig {
            outputs: vec![OutputSet::FaceBlendshapes],
            ..RefineConfig::default()
        };
        let e = r.validate().expect_err("blendshapes are stage 2");
        assert_eq!(e.field(), Some("outputs"));
    }

    #[test]
    fn refine_rejects_an_empty_output_list() {
        let mut r = RefineConfig::default();
        r.outputs.clear();
        assert_eq!(r.validate().unwrap_err().field(), Some("outputs"));
    }

    #[test]
    fn refine_keypoint_dims_must_be_two_or_three() {
        for dims in [DIMS_2D, DIMS_3D] {
            let r = RefineConfig {
                keypoint_dims: dims,
                ..RefineConfig::default()
            };
            assert_eq!(r.validate(), Ok(()), "{dims}");
        }
        for dims in [1, 4] {
            let r = RefineConfig {
                keypoint_dims: dims,
                ..RefineConfig::default()
            };
            assert_eq!(r.validate().unwrap_err().field(), Some("keypoint_dims"));
        }
    }

    #[test]
    fn refine_crop_margin_boundaries_are_zero_and_one() {
        for good in [0.0, 1.0] {
            let r = RefineConfig {
                crop_margin: good,
                ..RefineConfig::default()
            };
            assert_eq!(r.validate(), Ok(()), "{good}");
        }
        for bad in [-0.001, 1.001, f32::NAN, f32::INFINITY] {
            let r = RefineConfig {
                crop_margin: bad,
                ..RefineConfig::default()
            };
            assert_eq!(r.validate().unwrap_err().field(), Some("crop_margin"));
        }
    }

    /// The refine stage's coordinate-classification bins, declared here rather than derived in
    /// a backend crate (`VIS-10`).
    ///
    /// Measured on the default: the stage classifies a keypoint in the whole **256 px** crop,
    /// so at `SIMCC_SPLIT = 2.0` the declared default is **512** bins. The floor is the crop
    /// itself — 256 bins is accepted, 255 is refused by field name — because fewer bins than
    /// pixels throws away resolution the crop already carries.
    #[test]
    fn the_refine_keypoint_bin_count_is_declared_and_follows_the_crop() {
        let r = RefineConfig::default();
        assert_eq!(r.crop_size, 256);
        assert_eq!(r.keypoint_bins, 512);
        assert_eq!(r.keypoint_bins, simcc_bins(r.crop_size));
        assert_eq!(r.validate(), Ok(()));

        for good in [256, 512, 1024] {
            let r = RefineConfig {
                keypoint_bins: good,
                ..RefineConfig::default()
            };
            assert_eq!(r.validate(), Ok(()), "{good}");
        }
        for (bad, expect) in [(255usize, "coarser"), (1, "at least 2"), (0, "at least 2")] {
            let r = RefineConfig {
                keypoint_bins: bad,
                ..RefineConfig::default()
            };
            let e = r.validate().expect_err("{bad}");
            assert_eq!(e.field(), Some("keypoint_bins"), "{bad}");
            assert!(e.to_string().contains(expect), "{bad}: {e}");
        }

        // A larger crop moves the floor with it: the bound is the extent, not a constant.
        let big = RefineConfig {
            crop_size: 512,
            keypoint_bins: 256,
            ..RefineConfig::default()
        };
        assert_eq!(big.validate().unwrap_err().field(), Some("keypoint_bins"));
    }

    #[test]
    fn detail_crop_must_not_be_coarser_than_the_refine_crop() {
        let mut h = HierarchyConfig {
            detail: Some(DetailConfig {
                crop_size: 224, // refine is 256
                ..DetailConfig::default()
            }),
            ..HierarchyConfig::default()
        };
        let e = h.validate().expect_err("part crops go up in resolution");
        assert_eq!(e.field(), Some("detail.crop_size"));
        assert_eq!(e.value(), Some("224"));
        // The boundary: equal resolution is allowed.
        h.detail = Some(DetailConfig {
            crop_size: 256,
            ..DetailConfig::default()
        });
        assert_eq!(h.validate(), Ok(()));
    }

    #[test]
    fn refine_crop_must_not_be_coarser_than_the_detect_input() {
        let mut h = HierarchyConfig {
            detect: detect_at(320),
            ..HierarchyConfig::default()
        };
        h.refine.crop_size = 256;
        let e = h.validate().expect_err("the hierarchy must go finer");
        assert_eq!(e.field(), Some("refine.crop_size"));
        h.refine.crop_size = 320; // the boundary: equal is allowed
        h.detail = Some(DetailConfig {
            crop_size: 320,
            ..DetailConfig::default()
        });
        assert_eq!(h.validate(), Ok(()));
    }

    #[test]
    fn detail_cannot_crop_parts_the_refine_stage_does_not_locate() {
        let mut h = HierarchyConfig::default();
        h.refine.outputs = vec![OutputSet::BodyCanonical, OutputSet::FaceLandmarks];
        let e = h.validate().expect_err("no hand keypoints to crop from");
        assert_eq!(e.field(), Some("detail.hands"));
        h.refine.outputs = vec![OutputSet::BodyCanonical, OutputSet::Hand];
        let e = h.validate().expect_err("no face landmarks to crop from");
        assert_eq!(e.field(), Some("detail.face"));
    }

    #[test]
    fn detail_must_run_on_the_face_the_hands_or_both() {
        let d = DetailConfig {
            face: false,
            hands: false,
            ..DetailConfig::default()
        };
        assert_eq!(d.validate().unwrap_err().field(), Some("face/hands"));
    }

    #[test]
    fn a_one_class_expression_distribution_is_rejected_but_zero_disables_it() {
        let mut d = DetailConfig {
            expression_classes: 1,
            ..DetailConfig::default()
        };
        let e = d.validate().expect_err("one class is not a distribution");
        assert_eq!(e.field(), Some("expression_classes"));
        d.expression_classes = 0;
        assert_eq!(d.validate(), Ok(()));
        d.expression_classes = 2;
        assert_eq!(d.validate(), Ok(()));
    }

    #[test]
    fn detail_gate_confidence_boundaries_are_zero_and_one() {
        for good in [0.0, 1.0] {
            let d = DetailConfig {
                gate_confidence: good,
                ..DetailConfig::default()
            };
            assert_eq!(d.validate(), Ok(()), "{good}");
        }
        for bad in [-0.0001, 1.0001, f32::NAN] {
            let d = DetailConfig {
                gate_confidence: bad,
                ..DetailConfig::default()
            };
            assert_eq!(d.validate().unwrap_err().field(), Some("gate_confidence"));
        }
    }

    #[test]
    fn detail_face_output_is_arkit52_plus_head_pose_and_gaze() {
        let d = DetailConfig::default();
        let outs = d.face_outputs();
        assert_eq!(outs.len(), 3);
        assert_eq!(outs[0].set, OutputSet::FaceBlendshapes);
        assert_eq!(outs[0].output_length, 52);
        assert_eq!(outs[1].set, OutputSet::HeadPose);
        assert_eq!(outs[2].set, OutputSet::Gaze);
        assert!(DetailConfig { face: false, ..d }.face_outputs().is_empty());
    }

    #[test]
    fn track_iou_threshold_is_strictly_inside_zero_and_one() {
        for bad in [0.0, 1.0, -0.5, 1.5, f32::NAN] {
            let t = TrackConfig {
                iou_threshold: bad,
                ..TrackConfig::default()
            };
            assert_eq!(t.validate().unwrap_err().field(), Some("iou_threshold"));
        }
        for good in [f32::EPSILON, 0.5, 1.0 - f32::EPSILON] {
            let t = TrackConfig {
                iou_threshold: good,
                ..TrackConfig::default()
            };
            assert_eq!(t.validate(), Ok(()), "{good}");
        }
    }

    #[test]
    fn a_track_must_survive_at_least_one_frame() {
        let mut t = TrackConfig {
            max_age_frames: 0,
            ..TrackConfig::default()
        };
        assert_eq!(t.validate().unwrap_err().field(), Some("max_age_frames"));
        t.max_age_frames = 1;
        assert_eq!(t.validate(), Ok(()));
    }

    #[test]
    fn hierarchy_round_trips_through_toml() {
        let h = HierarchyConfig::default();
        let text = toml::to_string(&h).expect("serialises");
        let back: HierarchyConfig = toml::from_str(&text).expect("parses");
        assert_eq!(back, h);
    }
}
