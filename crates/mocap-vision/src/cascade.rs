//! The six-step mask-first cascade (SPEC.md "Algorithm" / "Cascade"), as a declared, ordered
//! and validated structure.
//!
//! The six steps are fixed and ordered: shared backbone, instance segmentation, body head on
//! RoI-aligned features, keypoint head, part crops, classification on the part crops. The
//! ordering carries real constraints -- it is *mask-first*, so the segmentation masks must
//! exist before any step that consumes a per-person crop, and the part crops must exist before
//! the classification that runs on them. Those constraints are checked at construction.
//!
//! No model is implemented or validated here; this is the declarative contract the eventual
//! backbone and heads must satisfy.

use crate::config::{ConfigError, bad_field};
use crate::outputs::{DIMS_2D, DIMS_3D, OutputContract, OutputSet, simcc_bins, simcc_bins_bounds};
use serde::{Deserialize, Serialize};

/// The six cascade steps, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeStep {
    /// 1. Shared backbone: multi-scale features once per frame.
    SharedBackbone,
    /// 2. Instance segmentation head (RTMDet-Ins-style): person masks and boxes.
    Segmentation,
    /// 3. Body head on RoI-aligned features: body parts and SMPL-X parameters.
    BodyHead,
    /// 4. Keypoint head (RTMW-style coordinate classification), which also steers the result.
    KeypointHead,
    /// 5. Part crops for hands and face, re-run at higher resolution.
    PartCrops,
    /// 6. Classification on the part crops (expression, hand state, action/pose class).
    Classification,
}

impl CascadeStep {
    pub const ALL: [CascadeStep; 6] = [
        CascadeStep::SharedBackbone,
        CascadeStep::Segmentation,
        CascadeStep::BodyHead,
        CascadeStep::KeypointHead,
        CascadeStep::PartCrops,
        CascadeStep::Classification,
    ];

    /// The step number used in the SPEC's numbered list (1..=6).
    pub fn number(self) -> usize {
        match self {
            CascadeStep::SharedBackbone => 1,
            CascadeStep::Segmentation => 2,
            CascadeStep::BodyHead => 3,
            CascadeStep::KeypointHead => 4,
            CascadeStep::PartCrops => 5,
            CascadeStep::Classification => 6,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CascadeStep::SharedBackbone => "shared_backbone",
            CascadeStep::Segmentation => "segmentation",
            CascadeStep::BodyHead => "body_head",
            CascadeStep::KeypointHead => "keypoint_head",
            CascadeStep::PartCrops => "part_crops",
            CascadeStep::Classification => "classification",
        }
    }

    /// Steps 1-4 always run; the part crops and the classification on them are optional
    /// ("only when needed", "only when gated by confidence").
    pub fn is_optional(self) -> bool {
        matches!(self, CascadeStep::PartCrops | CascadeStep::Classification)
    }
}

/// SMPL-X parameter widths for the body head (SPEC.md "Cascade", step 3).
///
/// The widths follow SMPL-X itself: one axis-angle triple per joint for the pose, plus the
/// shape and expression coefficient counts, which are a modelling choice. This declares the
/// *shape contract*; it does not use the SMPL-X model or its weights (see [`crate::smplx`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmplxHeadConfig {
    /// Shape (betas) coefficients; SMPL-X ships 300, 10 and 16 are the usual truncations.
    pub shape_coeffs: usize,
    /// Expression coefficients; SMPL-X ships 100, 10 and 50 are common.
    pub expression_coeffs: usize,
    /// Predict a weak-perspective camera (scale, tx, ty) alongside the body.
    pub camera: bool,
}

impl Default for SmplxHeadConfig {
    fn default() -> SmplxHeadConfig {
        SmplxHeadConfig {
            shape_coeffs: 10,
            expression_coeffs: 10,
            camera: true,
        }
    }
}

impl SmplxHeadConfig {
    /// Axis-angle values: three per SMPL-X joint.
    pub fn pose_values(&self) -> usize {
        3 * crate::smplx::SMPLX_JOINTS
    }

    /// Total regressed values.
    pub fn values(&self) -> usize {
        self.pose_values()
            + self.shape_coeffs
            + self.expression_coeffs
            + usize::from(self.camera) * 3
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.shape_coeffs == 0 {
            return bad_field(
                "shape_coeffs",
                self.shape_coeffs,
                "a body model needs at least one shape coefficient",
            );
        }
        if self.shape_coeffs > SMPLX_MAX_SHAPE_COEFFS {
            return bad_field(
                "shape_coeffs",
                self.shape_coeffs,
                format!("SMPL-X ships {SMPLX_MAX_SHAPE_COEFFS} shape components"),
            );
        }
        if self.expression_coeffs > SMPLX_MAX_EXPRESSION_COEFFS {
            return bad_field(
                "expression_coeffs",
                self.expression_coeffs,
                format!("SMPL-X ships {SMPLX_MAX_EXPRESSION_COEFFS} expression components"),
            );
        }
        Ok(())
    }
}

/// Shape components in the released SMPL-X model.
pub const SMPLX_MAX_SHAPE_COEFFS: usize = 300;
/// Expression components in the released SMPL-X model.
pub const SMPLX_MAX_EXPRESSION_COEFFS: usize = 100;

/// Instance segmentation head (step 2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SegmentationConfig {
    /// Maximum instances per frame.
    pub max_instances: usize,
    /// Side of the square mask predicted per instance, at the RoI resolution.
    pub mask_size: usize,
    /// Run the mask head every N frames; boxes and the tracker fill the gaps in Live. 1 means
    /// every frame (Transfer).
    pub interval_frames: u32,
}

impl Default for SegmentationConfig {
    fn default() -> SegmentationConfig {
        SegmentationConfig {
            max_instances: 8,
            mask_size: 56,
            interval_frames: 1,
        }
    }
}

impl SegmentationConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.max_instances == 0 {
            return bad_field(
                "max_instances",
                self.max_instances,
                "a mask-first cascade needs at least one instance slot",
            );
        }
        if self.mask_size < MIN_MASK_SIZE {
            return bad_field(
                "mask_size",
                self.mask_size,
                format!(
                    "a mask below {MIN_MASK_SIZE}x{MIN_MASK_SIZE} cannot separate overlapping people"
                ),
            );
        }
        if !self.mask_size.is_multiple_of(2) {
            return bad_field(
                "mask_size",
                self.mask_size,
                "the mask head upsamples by 2, so the mask side must be even",
            );
        }
        if self.interval_frames == 0 {
            return bad_field(
                "interval_frames",
                self.interval_frames,
                "the mask head runs at least once every frame; use 1 for every frame",
            );
        }
        Ok(())
    }
}

/// Smallest useful instance mask; below this the masks cannot do their job of separating
/// overlapping people (SPEC.md "Cascade", step 2).
pub const MIN_MASK_SIZE: usize = 14;

/// RoI align resolution for the per-instance heads (step 3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoiConfig {
    /// Side of the square RoI-aligned feature patch.
    pub output_size: usize,
    /// Sampling points per bin.
    pub sampling_ratio: usize,
    /// Which backbone stride the RoI is taken from.
    pub stride: usize,
}

impl Default for RoiConfig {
    fn default() -> RoiConfig {
        RoiConfig {
            output_size: 14,
            sampling_ratio: 2,
            stride: 16,
        }
    }
}

impl RoiConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.output_size == 0 {
            return bad_field("output_size", self.output_size, "must be positive");
        }
        if self.sampling_ratio == 0 {
            return bad_field(
                "sampling_ratio",
                self.sampling_ratio,
                "RoIAlign needs at least one sample per bin",
            );
        }
        if !crate::stages::BACKBONE_STRIDES.contains(&self.stride) {
            return bad_field(
                "stride",
                self.stride,
                format!(
                    "the backbone exposes strides {:?}",
                    crate::stages::BACKBONE_STRIDES
                ),
            );
        }
        Ok(())
    }
}

/// Classification heads on the part crops (step 6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassificationConfig {
    /// Expression classes from the face crop; 0 disables that head.
    pub expression_classes: usize,
    /// Hand-state classes from the hand crops; 0 disables that head.
    pub hand_state_classes: usize,
    /// Action / pose classes from the body; 0 disables that head.
    pub action_classes: usize,
    /// Minimum confidence for the second, light pose pass the classes condition.
    pub second_pass_gate: f32,
}

impl Default for ClassificationConfig {
    fn default() -> ClassificationConfig {
        ClassificationConfig {
            expression_classes: 8,
            hand_state_classes: 8,
            action_classes: 16,
            second_pass_gate: 0.5,
        }
    }
}

impl ClassificationConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (field, n) in [
            ("expression_classes", self.expression_classes),
            ("hand_state_classes", self.hand_state_classes),
            ("action_classes", self.action_classes),
        ] {
            if n == 1 {
                return bad_field(
                    field,
                    n,
                    "a distribution over one class carries no information; use 0 to disable",
                );
            }
        }
        if self.expression_classes == 0 && self.hand_state_classes == 0 && self.action_classes == 0
        {
            return bad_field(
                "expression_classes",
                0,
                "step 6 is enabled but every classification head is disabled",
            );
        }
        if !(0.0..=1.0).contains(&self.second_pass_gate) || !self.second_pass_gate.is_finite() {
            return bad_field(
                "second_pass_gate",
                self.second_pass_gate,
                "a confidence gate is in [0, 1]",
            );
        }
        Ok(())
    }
}

/// The whole cascade.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Step 1: timm/Burn name of the shared backbone.
    pub backbone: String,
    /// Step 1: square input resolution of the shared backbone pass.
    pub input_size: usize,
    /// Step 2.
    pub segmentation: SegmentationConfig,
    /// Step 3: RoI align feeding the per-instance heads.
    pub roi: RoiConfig,
    /// Step 3: the SMPL-X regressor.
    pub body: SmplxHeadConfig,
    /// Step 4: the keypoint sets the keypoint head overlays.
    pub keypoints: Vec<OutputSet>,
    /// Step 4: values per keypoint.
    pub keypoint_dims: usize,
    /// Step 4: bins per axis in the coordinate classification (`VIS-10`).
    ///
    /// The frame the head classifies in is the RoI patch of step 3, which covers
    /// [`Self::roi_extent`] pixels of the input, and the default is [`simcc_bins`] of that.
    /// Declared rather than left to the backend: see [`simcc_bins_bounds`].
    pub keypoint_bins: usize,
    /// Step 5: part-crop resolution; `None` disables steps 5 and 6.
    pub part_crop_size: Option<usize>,
    /// Step 6; requires step 5.
    pub classification: Option<ClassificationConfig>,
}

impl Default for CascadeConfig {
    fn default() -> CascadeConfig {
        let roi = RoiConfig::default();
        CascadeConfig {
            backbone: "convnextv2_atto.fcmae_ft_in1k".into(),
            input_size: 640,
            segmentation: SegmentationConfig::default(),
            // The RoI's extent, and so the keypoint head's, is a function of these two.
            keypoint_bins: simcc_bins(roi.output_size * roi.stride),
            roi,
            body: SmplxHeadConfig::default(),
            keypoints: vec![
                OutputSet::BodyCanonical,
                OutputSet::Hand,
                OutputSet::FaceLandmarks,
            ],
            keypoint_dims: DIMS_2D,
            part_crop_size: Some(256),
            classification: Some(ClassificationConfig::default()),
        }
    }
}

impl CascadeConfig {
    pub fn validated(self) -> Result<CascadeConfig, ConfigError> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.backbone.trim().is_empty() {
            return bad_field("backbone", "\"\"", "step 1 needs a named shared backbone");
        }
        crate::stages::deepest_side("input_size", self.input_size)?;
        self.segmentation.validate()?;
        self.roi.validate()?;
        self.body.validate()?;
        if self.keypoints.is_empty() {
            return bad_field(
                "keypoints",
                "[]",
                "step 4 steers the result, so the keypoint head cannot be empty",
            );
        }
        if self.keypoint_dims != DIMS_2D && self.keypoint_dims != DIMS_3D {
            return bad_field(
                "keypoint_dims",
                self.keypoint_dims,
                "keypoints are 2D or 3D",
            );
        }
        for set in &self.keypoints {
            if !set.is_keypoints() {
                return bad_field(
                    "keypoints",
                    format!("{set:?}"),
                    "step 4 emits keypoint sets; blendshapes come from the part crops",
                );
            }
            OutputContract::new(*set, self.keypoint_dims).validate()?;
        }
        simcc_bins_bounds("keypoint_bins", self.keypoint_bins, self.roi_extent())?;
        // The RoI patch is cut from a feature map, so it cannot be larger than that map.
        let roi_max = self.input_size / self.roi.stride;
        if self.roi.output_size > roi_max {
            return bad_field(
                "roi.output_size",
                self.roi.output_size,
                format!(
                    "the stride-{} feature map of a {}px input is {roi_max}x{roi_max}",
                    self.roi.stride, self.input_size
                ),
            );
        }
        if let Some(size) = self.part_crop_size {
            crate::stages::deepest_side("part_crop_size", size)?;
        }
        match (&self.classification, self.part_crop_size) {
            (Some(c), Some(_)) => c.validate()?,
            // Mask-first ordering: step 6 classifies *the part crops*, so it cannot run
            // without step 5.
            (Some(_), None) => {
                return bad_field(
                    "classification",
                    "set",
                    "step 6 classifies the part crops of step 5, which is disabled",
                );
            }
            (None, _) => {}
        }
        Ok(())
    }

    /// Pixels of the input the step-3 RoI patch covers, which is the frame step 4 classifies a
    /// keypoint coordinate in: `output_size` bins of a stride-`stride` feature map.
    pub fn roi_extent(&self) -> usize {
        self.roi.output_size * self.roi.stride
    }

    /// The steps that actually run, in cascade order.
    pub fn active_steps(&self) -> Vec<CascadeStep> {
        CascadeStep::ALL
            .into_iter()
            .filter(|s| match s {
                CascadeStep::PartCrops => self.part_crop_size.is_some(),
                CascadeStep::Classification => self.classification.is_some(),
                _ => true,
            })
            .collect()
    }

    /// Whether the cascade is mask-first: the segmentation step precedes every step that
    /// consumes a per-person crop or RoI.
    pub fn is_mask_first(&self) -> bool {
        let steps = self.active_steps();
        let seg = steps.iter().position(|s| *s == CascadeStep::Segmentation);
        match seg {
            None => false,
            Some(i) => steps
                .iter()
                .enumerate()
                .all(|(j, s)| !consumes_instances(*s) || j > i),
        }
    }
}

/// Whether a step works per detected instance (and so needs the masks first).
fn consumes_instances(step: CascadeStep) -> bool {
    matches!(
        step,
        CascadeStep::BodyHead
            | CascadeStep::KeypointHead
            | CascadeStep::PartCrops
            | CascadeStep::Classification
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cascade_has_six_steps_numbered_one_to_six_in_spec_order() {
        assert_eq!(CascadeStep::ALL.len(), 6);
        assert_eq!(
            CascadeStep::ALL.map(|s| s.number()),
            [1, 2, 3, 4, 5, 6],
            "numbers follow the SPEC's list"
        );
        assert_eq!(
            CascadeStep::ALL.map(|s| s.label()),
            [
                "shared_backbone",
                "segmentation",
                "body_head",
                "keypoint_head",
                "part_crops",
                "classification"
            ]
        );
        // The enum's own ordering is the cascade ordering, so comparisons are meaningful.
        let mut sorted = CascadeStep::ALL;
        sorted.sort();
        assert_eq!(sorted, CascadeStep::ALL);
    }

    #[test]
    fn default_cascade_is_valid_and_runs_every_step_mask_first() {
        let c = CascadeConfig::default();
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(c.active_steps(), CascadeStep::ALL.to_vec());
        assert!(c.is_mask_first());
    }

    #[test]
    fn segmentation_precedes_every_per_instance_step() {
        for step in CascadeStep::ALL {
            let needs_mask = step.number() >= CascadeStep::BodyHead.number();
            assert_eq!(consumes_instances(step), needs_mask, "{}", step.label());
        }
    }

    #[test]
    fn part_crops_can_be_disabled_but_classification_then_cannot_run() {
        let c = CascadeConfig {
            part_crop_size: None,
            classification: None,
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(
            c.active_steps(),
            vec![
                CascadeStep::SharedBackbone,
                CascadeStep::Segmentation,
                CascadeStep::BodyHead,
                CascadeStep::KeypointHead,
            ]
        );
        let bad = CascadeConfig {
            part_crop_size: None,
            ..CascadeConfig::default()
        };
        let e = bad.validate().expect_err("step 6 needs step 5");
        assert_eq!(e.field(), Some("classification"));
    }

    #[test]
    fn only_the_part_crop_steps_are_optional() {
        let optional: Vec<_> = CascadeStep::ALL
            .into_iter()
            .filter(|s| s.is_optional())
            .collect();
        assert_eq!(
            optional,
            vec![CascadeStep::PartCrops, CascadeStep::Classification]
        );
    }

    #[test]
    fn an_unnamed_backbone_is_rejected() {
        let c = CascadeConfig {
            backbone: "  ".into(),
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate().unwrap_err().field(), Some("backbone"));
    }

    #[test]
    fn cascade_input_resolution_obeys_the_five_by_five_floor() {
        // 160 px is the smallest input the pyramid supports; 128 px is the largest rejected.
        let c = CascadeConfig {
            input_size: 160,
            part_crop_size: Some(160),
            // A 160px input gives a 10x10 map at stride 16, so the default 14x14 RoI no longer
            // fits; shrink it with the input.
            roi: RoiConfig {
                output_size: 10,
                ..RoiConfig::default()
            },
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate(), Ok(()));
        let c = CascadeConfig {
            input_size: 128,
            ..CascadeConfig::default()
        };
        let e = c.validate().expect_err("4x4 deepest map");
        assert_eq!(e.field(), Some("input_size"));
        assert_eq!(e.value(), Some("128"));
    }

    #[test]
    fn part_crop_resolution_obeys_the_same_floor() {
        let c = CascadeConfig {
            part_crop_size: Some(128),
            ..CascadeConfig::default()
        };
        let e = c.validate().expect_err("4x4 deepest map");
        assert_eq!(e.field(), Some("part_crop_size"));
        let c = CascadeConfig {
            part_crop_size: Some(160),
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate(), Ok(()));
    }

    #[test]
    fn mask_size_floor_is_fourteen_and_must_be_even() {
        let mut s = SegmentationConfig {
            mask_size: MIN_MASK_SIZE,
            ..SegmentationConfig::default()
        };
        assert_eq!(s.validate(), Ok(()));
        s.mask_size = MIN_MASK_SIZE - 1;
        let e = s.validate().expect_err("too small");
        assert_eq!(e.field(), Some("mask_size"));
        assert_eq!(e.value(), Some("13"));
        s.mask_size = 57;
        let e = s.validate().expect_err("odd");
        assert_eq!(e.field(), Some("mask_size"));
    }

    #[test]
    fn segmentation_needs_an_instance_slot_and_a_positive_interval() {
        let s = SegmentationConfig {
            max_instances: 0,
            ..SegmentationConfig::default()
        };
        assert_eq!(s.validate().unwrap_err().field(), Some("max_instances"));
        let mut s = SegmentationConfig {
            interval_frames: 0,
            ..SegmentationConfig::default()
        };
        assert_eq!(s.validate().unwrap_err().field(), Some("interval_frames"));
        s.interval_frames = 1;
        assert_eq!(s.validate(), Ok(()));
    }

    #[test]
    fn roi_stride_must_be_one_the_backbone_exposes() {
        let mut r = RoiConfig::default();
        for good in crate::stages::BACKBONE_STRIDES {
            r.stride = good;
            assert_eq!(r.validate(), Ok(()), "{good}");
        }
        r.stride = 4;
        let e = r.validate().expect_err("no stride-4 map");
        assert_eq!(e.field(), Some("stride"));
        assert_eq!(e.value(), Some("4"));
    }

    #[test]
    fn roi_patch_cannot_exceed_the_feature_map_it_is_cut_from() {
        // 160 px at stride 32 is a 5x5 map, so a 5x5 RoI is the boundary and 6x6 is rejected.
        let base = CascadeConfig {
            input_size: 160,
            part_crop_size: Some(160),
            roi: RoiConfig {
                output_size: 5,
                sampling_ratio: 2,
                stride: 32,
            },
            ..CascadeConfig::default()
        };
        assert_eq!(base.validate(), Ok(()));
        let mut bad = base.clone();
        bad.roi.output_size = 6;
        let e = bad.validate().expect_err("larger than the map");
        assert_eq!(e.field(), Some("roi.output_size"));
        assert_eq!(e.value(), Some("6"));
    }

    #[test]
    fn roi_needs_a_positive_size_and_sampling_ratio() {
        let r = RoiConfig {
            output_size: 0,
            ..RoiConfig::default()
        };
        assert_eq!(r.validate().unwrap_err().field(), Some("output_size"));
        let r = RoiConfig {
            sampling_ratio: 0,
            ..RoiConfig::default()
        };
        assert_eq!(r.validate().unwrap_err().field(), Some("sampling_ratio"));
    }

    /// The bin count of the coordinate-classification head is declared here and validated at
    /// the same boundary its neighbours are (`VIS-10`).
    ///
    /// Measured on the default: the RoI patch is 14 bins of a stride-16 map, so the head
    /// classifies **224 px**, and at `SIMCC_SPLIT = 2.0` the declared default is **448** bins.
    /// The boundary is the extent itself: 224 bins (one per pixel) is the smallest accepted and
    /// 223 is rejected by field name.
    #[test]
    fn the_keypoint_bin_count_is_declared_and_cannot_be_coarser_than_its_pixels() {
        let c = CascadeConfig::default();
        assert_eq!(c.roi_extent(), 14 * 16);
        assert_eq!(c.roi_extent(), 224);
        assert_eq!(c.keypoint_bins, 448);
        assert_eq!(c.keypoint_bins, simcc_bins(c.roi_extent()));
        assert_eq!(c.validate(), Ok(()));

        // One bin per classified pixel is the floor, and it is a valid declaration: the field
        // is not pinned to `simcc_bins`, or there would be nothing to declare.
        let at_floor = CascadeConfig {
            keypoint_bins: 224,
            ..CascadeConfig::default()
        };
        assert_eq!(at_floor.validate(), Ok(()));
        let finer = CascadeConfig {
            keypoint_bins: 896,
            ..CascadeConfig::default()
        };
        assert_eq!(finer.validate(), Ok(()));

        let coarse = CascadeConfig {
            keypoint_bins: 223,
            ..CascadeConfig::default()
        };
        let e = coarse.validate().expect_err("coarser than the input");
        assert_eq!(e.field(), Some("keypoint_bins"));
        assert_eq!(e.value(), Some("223"));
        // One bin classifies nothing, and says so rather than reporting the extent.
        let one = CascadeConfig {
            keypoint_bins: 1,
            ..CascadeConfig::default()
        };
        let e = one.validate().expect_err("one bin");
        assert_eq!(e.field(), Some("keypoint_bins"));
        assert!(e.to_string().contains("at least 2"), "{e}");

        // The extent follows the RoI geometry, so the floor moves with it.
        let smaller = CascadeConfig {
            roi: RoiConfig {
                output_size: 5,
                stride: 32,
                ..RoiConfig::default()
            },
            input_size: 160,
            part_crop_size: Some(160),
            keypoint_bins: 160,
            ..CascadeConfig::default()
        };
        assert_eq!(smaller.roi_extent(), 160);
        assert_eq!(smaller.validate(), Ok(()));
    }

    #[test]
    fn keypoint_head_cannot_be_empty_or_claim_blendshapes() {
        let c = CascadeConfig {
            keypoints: Vec::new(),
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate().unwrap_err().field(), Some("keypoints"));
        let c = CascadeConfig {
            keypoints: vec![OutputSet::FaceBlendshapes],
            ..CascadeConfig::default()
        };
        assert_eq!(c.validate().unwrap_err().field(), Some("keypoints"));
    }

    #[test]
    fn smplx_head_pose_width_is_three_per_smplx_joint() {
        let b = SmplxHeadConfig::default();
        assert_eq!(b.pose_values(), 3 * 55);
        assert_eq!(b.values(), 165 + 10 + 10 + 3);
        assert_eq!(b.validate(), Ok(()));
    }

    #[test]
    fn smplx_coefficient_counts_are_bounded_by_the_released_model() {
        let mut b = SmplxHeadConfig {
            shape_coeffs: SMPLX_MAX_SHAPE_COEFFS,
            ..SmplxHeadConfig::default()
        };
        assert_eq!(b.validate(), Ok(()));
        b.shape_coeffs = SMPLX_MAX_SHAPE_COEFFS + 1;
        let e = b.validate().expect_err("more than SMPL-X has");
        assert_eq!(e.field(), Some("shape_coeffs"));
        assert_eq!(e.value(), Some("301"));
        let b = SmplxHeadConfig {
            shape_coeffs: 0,
            ..SmplxHeadConfig::default()
        };
        assert_eq!(b.validate().unwrap_err().field(), Some("shape_coeffs"));
        let mut b = SmplxHeadConfig {
            expression_coeffs: SMPLX_MAX_EXPRESSION_COEFFS,
            ..SmplxHeadConfig::default()
        };
        assert_eq!(b.validate(), Ok(()));
        b.expression_coeffs = SMPLX_MAX_EXPRESSION_COEFFS + 1;
        assert_eq!(b.validate().unwrap_err().field(), Some("expression_coeffs"));
        // Zero expression coefficients is a body-only fit, which is allowed.
        b.expression_coeffs = 0;
        assert_eq!(b.validate(), Ok(()));
    }

    #[test]
    fn a_one_class_classification_head_is_rejected_per_field() {
        for field in ["expression_classes", "hand_state_classes", "action_classes"] {
            let mut c = ClassificationConfig::default();
            match field {
                "expression_classes" => c.expression_classes = 1,
                "hand_state_classes" => c.hand_state_classes = 1,
                _ => c.action_classes = 1,
            }
            let e = c.validate().expect_err("one class");
            assert_eq!(e.field(), Some(field));
            assert_eq!(e.value(), Some("1"));
        }
    }

    #[test]
    fn classification_with_every_head_disabled_is_rejected() {
        let c = ClassificationConfig {
            expression_classes: 0,
            hand_state_classes: 0,
            action_classes: 0,
            second_pass_gate: 0.5,
        };
        assert!(c.validate().is_err());
    }

    #[test]
    fn classification_gate_boundaries_are_zero_and_one() {
        for good in [0.0, 1.0] {
            let c = ClassificationConfig {
                second_pass_gate: good,
                ..ClassificationConfig::default()
            };
            assert_eq!(c.validate(), Ok(()), "{good}");
        }
        for bad in [-0.0001, 1.0001, f32::NAN, f32::NEG_INFINITY] {
            let c = ClassificationConfig {
                second_pass_gate: bad,
                ..ClassificationConfig::default()
            };
            assert_eq!(c.validate().unwrap_err().field(), Some("second_pass_gate"));
        }
    }

    #[test]
    fn cascade_round_trips_through_toml() {
        let c = CascadeConfig::default();
        let text = toml::to_string(&c).expect("serialises");
        assert_eq!(toml::from_str::<CascadeConfig>(&text).expect("parses"), c);
    }
}
