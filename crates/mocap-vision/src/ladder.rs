//! The Live quality ladder (SPEC.md "Live quality ladder", docs/modes.md design rule 7).
//!
//! The SPEC gives the degradations as an ordered list: lower input resolution -> longer detect
//! interval -> disable face/hand detail -> drop cameras -> smaller model tier. This module
//! makes that list a declared structure: each rung says *what* it degrades and *to what*, so
//! the extraction side can be reconfigured from a step number alone, and the step is reportable
//! in the stream's `quality` and `sources` fields.
//!
//! `mocap-daemon`'s budget governor drives this with `set_ladder_step(step)`, where 0 is full
//! quality. The governor is a live control loop, so [`step`] **clamps** an out-of-range step to
//! the last rung instead of panicking: a governor bug must never be able to crash the pipeline.
//! The labels are the same strings the daemon's `LADDER` reports (the daemon cannot depend on
//! this crate -- it plugs the extraction side in through a trait -- so the two lists are kept
//! identical by `labels_match_the_daemons_ladder`).

use serde::{Deserialize, Serialize};

/// Which model tier the step runs (SPEC.md "Modes": Live tiers are distilled and quantised).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// The session's selected Live tier.
    Selected,
    /// The next tier down: a smaller distilled student.
    Smaller,
}

impl ModelTier {
    /// Cost of the tier relative to the selected one.
    pub fn cost_factor(self) -> f32 {
        match self {
            ModelTier::Selected => 1.0,
            ModelTier::Smaller => 0.45,
        }
    }
}

/// One rung of the ladder.
///
/// Serialisable (so a session can report its rung) but not deserialisable: the ladder is
/// declared in code, and a rung is only ever obtained from [`step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LadderStep {
    /// 0 is full quality; each rung is one step down.
    pub step: u32,
    /// Stable identifier, reported in `quality`/`sources`.
    pub label: &'static str,
    /// What this rung gives up relative to the rung above it.
    pub degrades: &'static str,
    /// Input resolution as a fraction of the session's full resolution.
    pub input_scale: f32,
    /// Run the detect / mask head every N frames (the tracker fills the gaps).
    pub detect_interval: u32,
    /// Stage 2 (face and hand detail) runs.
    pub detail: bool,
    /// Cameras fused.
    pub max_cameras: u32,
    pub tier: ModelTier,
}

/// Cameras the ladder starts from: "confidence-weighted DLT, 2-3 cameras" (SPEC.md).
pub const FULL_CAMERAS: u32 = 3;

/// Per-stage relative cost weights, used only to express that the rungs are monotone in cost.
/// They are a coarse model of the cascade, not a measurement: the mask head is the unit, the
/// body and keypoint heads run per frame on RoI features, and the detail stage is the
/// face/hand part crops.
const COST_MASK: f32 = 1.0;
const COST_BODY: f32 = 0.5;
const COST_KEYPOINTS: f32 = 0.5;
const COST_DETAIL: f32 = 0.6;

impl LadderStep {
    /// A coarse relative cost of running this rung, used by
    /// `every_rung_costs_strictly_less_than_the_one_above` to pin that the ladder only ever
    /// goes down. Resolution enters quadratically; the mask head is amortised over
    /// `detect_interval`.
    pub fn relative_cost(&self) -> f32 {
        let per_camera = self.input_scale.powi(2)
            * (COST_MASK / self.detect_interval as f32
                + COST_BODY
                + COST_KEYPOINTS
                + if self.detail { COST_DETAIL } else { 0.0 });
        per_camera * self.max_cameras as f32 * self.tier.cost_factor()
    }

    /// Whether this rung is full quality (no degradation at all).
    pub fn is_full_quality(&self) -> bool {
        self.input_scale == 1.0
            && self.detect_interval == 1
            && self.detail
            && self.max_cameras == FULL_CAMERAS
            && self.tier == ModelTier::Selected
    }
}

/// The ladder, in order. Step 0 is full quality; each later rung adds one degradation and
/// keeps the ones above it.
pub const LADDER: [LadderStep; 6] = [
    LadderStep {
        step: 0,
        label: "full",
        degrades: "nothing: full resolution, every stage, every camera, selected tier",
        input_scale: 1.0,
        detect_interval: 1,
        detail: true,
        max_cameras: FULL_CAMERAS,
        tier: ModelTier::Selected,
    },
    LadderStep {
        step: 1,
        label: "lower_input_resolution",
        degrades: "input resolution, to 3/4 in each axis",
        input_scale: 0.75,
        detect_interval: 1,
        detail: true,
        max_cameras: FULL_CAMERAS,
        tier: ModelTier::Selected,
    },
    LadderStep {
        step: 2,
        label: "longer_detect_interval",
        degrades: "detect/mask rate: every third frame, tracker between",
        input_scale: 0.75,
        detect_interval: 3,
        detail: true,
        max_cameras: FULL_CAMERAS,
        tier: ModelTier::Selected,
    },
    LadderStep {
        step: 3,
        label: "no_face_hand_detail",
        degrades: "stage 2: the face and hand detail heads are disabled",
        input_scale: 0.75,
        detect_interval: 3,
        detail: false,
        max_cameras: FULL_CAMERAS,
        tier: ModelTier::Selected,
    },
    LadderStep {
        step: 4,
        label: "fewer_cameras",
        degrades: "fusion: one camera is dropped",
        input_scale: 0.75,
        detect_interval: 3,
        detail: false,
        max_cameras: FULL_CAMERAS - 1,
        tier: ModelTier::Selected,
    },
    LadderStep {
        step: 5,
        label: "smaller_model_tier",
        degrades: "model tier: a smaller distilled student",
        input_scale: 0.75,
        detect_interval: 3,
        detail: false,
        max_cameras: FULL_CAMERAS - 1,
        tier: ModelTier::Smaller,
    },
];

/// The last rung: the most degraded configuration there is.
pub const LAST_STEP: u32 = LADDER.len() as u32 - 1;

/// The rung for a step, **clamped** to the last rung.
///
/// The budget governor is a live control loop; an out-of-range step must degrade quality, not
/// panic the pipeline.
pub fn step(step: u32) -> &'static LadderStep {
    &LADDER[(step.min(LAST_STEP)) as usize]
}

/// Full quality.
pub fn full_quality() -> &'static LadderStep {
    &LADDER[0]
}

/// Whether a step number is within the ladder (i.e. [`step`] did not have to clamp).
pub fn is_in_range(s: u32) -> bool {
    s <= LAST_STEP
}

/// Apply a rung to a hierarchy config: the resolutions scale, the detail stage may switch off.
/// Returns the derived config, re-validated.
///
/// Scaled resolutions are rounded **down** to the stride grid and floored at the pyramid's
/// minimum, so the result is always a legal config; that means a steep `input_scale` on an
/// already-small input can leave the resolution unchanged.
pub fn apply(
    rung: &LadderStep,
    base: &crate::stages::HierarchyConfig,
) -> Result<crate::stages::HierarchyConfig, crate::config::ConfigError> {
    let scale = |size: usize| -> usize {
        let scaled = (size as f32 * rung.input_scale) as usize;
        let snapped = scaled / crate::stages::DEEPEST_STRIDE * crate::stages::DEEPEST_STRIDE;
        snapped.max(crate::stages::MIN_INPUT_SIZE)
    };
    let mut out = base.clone();
    out.detect.input_size = scale(base.detect.input_size).max(crate::stages::DETECT_MIN_INPUT);
    out.refine.crop_size = scale(base.refine.crop_size).max(out.detect.input_size);
    if rung.detail {
        if let Some(d) = &mut out.detail {
            d.crop_size = scale(d.crop_size).max(out.refine.crop_size);
        }
    } else {
        out.detail = None;
    }
    out.validated()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_zero_is_full_quality_and_no_other_step_is() {
        assert!(LADDER[0].is_full_quality());
        assert_eq!(LADDER[0].step, 0);
        assert_eq!(LADDER[0].label, "full");
        for rung in &LADDER[1..] {
            assert!(!rung.is_full_quality(), "{}", rung.label);
        }
        assert!(full_quality().is_full_quality());
    }

    #[test]
    fn step_numbers_are_their_own_indices() {
        for (i, rung) in LADDER.iter().enumerate() {
            assert_eq!(rung.step as usize, i, "{}", rung.label);
        }
        assert_eq!(LAST_STEP, 5);
    }

    #[test]
    fn the_ladder_is_the_specs_ordered_degradation_list() {
        assert_eq!(
            LADDER.map(|r| r.label),
            [
                "full",
                "lower_input_resolution",
                "longer_detect_interval",
                "no_face_hand_detail",
                "fewer_cameras",
                "smaller_model_tier",
            ],
            "SPEC.md: lower input resolution -> longer detect interval -> disable face/hand \
             detail -> drop cameras -> smaller model tier"
        );
    }

    #[test]
    fn labels_match_the_daemons_ladder() {
        // mocap-daemon::governor::LADDER, duplicated because the daemon plugs extraction in
        // through a trait and cannot depend on this crate. If the daemon's list changes, this
        // test is the thing that should have failed.
        const DAEMON_LADDER: [&str; 6] = [
            "full",
            "lower_input_resolution",
            "longer_detect_interval",
            "no_face_hand_detail",
            "fewer_cameras",
            "smaller_model_tier",
        ];
        assert_eq!(LADDER.map(|r| r.label), DAEMON_LADDER);
    }

    #[test]
    fn every_rung_costs_strictly_less_than_the_one_above() {
        for pair in LADDER.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert!(
                b.relative_cost() < a.relative_cost(),
                "{} ({}) does not cost less than {} ({})",
                b.label,
                b.relative_cost(),
                a.label,
                a.relative_cost()
            );
        }
    }

    #[test]
    fn each_rung_keeps_every_degradation_above_it() {
        // Monotone in every knob: nothing ever improves as the step rises.
        for pair in LADDER.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert!(b.input_scale <= a.input_scale, "{}", b.label);
            assert!(b.detect_interval >= a.detect_interval, "{}", b.label);
            assert!(!b.detail || a.detail, "{}", b.label);
            assert!(b.max_cameras <= a.max_cameras, "{}", b.label);
            assert!(b.tier.cost_factor() <= a.tier.cost_factor(), "{}", b.label);
        }
    }

    #[test]
    fn each_rung_degrades_exactly_one_further_knob() {
        for pair in LADDER.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let changed = usize::from(b.input_scale != a.input_scale)
                + usize::from(b.detect_interval != a.detect_interval)
                + usize::from(b.detail != a.detail)
                + usize::from(b.max_cameras != a.max_cameras)
                + usize::from(b.tier != a.tier);
            assert_eq!(changed, 1, "{} changes {changed} knobs", b.label);
        }
    }

    #[test]
    fn face_and_hand_detail_is_disabled_before_cameras_or_tier_are_touched() {
        // SPEC.md "Subject": the face and hand heads are the first things the ladder disables
        // among the structural degradations (after the two cheap rate/resolution rungs).
        let detail_off = LADDER
            .iter()
            .position(|r| !r.detail)
            .expect("a rung drops detail");
        let fewer_cams = LADDER
            .iter()
            .position(|r| r.max_cameras < FULL_CAMERAS)
            .expect("a rung drops a camera");
        let smaller = LADDER
            .iter()
            .position(|r| r.tier == ModelTier::Smaller)
            .expect("a rung drops the tier");
        assert!(detail_off < fewer_cams);
        assert!(fewer_cams < smaller);
    }

    #[test]
    fn an_out_of_range_step_clamps_to_the_last_rung_instead_of_panicking() {
        // The governor must never be able to crash the pipeline with a bad step.
        assert_eq!(step(LAST_STEP).label, "smaller_model_tier");
        for s in [LAST_STEP + 1, 99, u32::MAX] {
            assert_eq!(step(s), &LADDER[LADDER.len() - 1], "step {s}");
            assert!(!is_in_range(s));
        }
        for s in 0..=LAST_STEP {
            assert_eq!(step(s).step, s);
            assert!(is_in_range(s));
        }
    }

    #[test]
    fn camera_count_never_falls_below_one() {
        for rung in LADDER {
            assert!(rung.max_cameras >= 1, "{}", rung.label);
            assert!(rung.detect_interval >= 1, "{}", rung.label);
            assert!(
                rung.input_scale > 0.0 && rung.input_scale <= 1.0,
                "{}",
                rung.label
            );
        }
    }

    #[test]
    fn applying_a_rung_yields_a_valid_config_with_detail_following_the_rung() {
        let base = crate::stages::HierarchyConfig::default();
        assert_eq!(base.validate(), Ok(()));
        for rung in LADDER {
            let derived = apply(&rung, &base).expect("every rung yields a legal config");
            assert_eq!(derived.validate(), Ok(()), "{}", rung.label);
            assert_eq!(derived.detail.is_some(), rung.detail, "{}", rung.label);
            assert!(
                derived.detect.input_size <= base.detect.input_size,
                "{}",
                rung.label
            );
        }
    }

    #[test]
    fn applying_step_zero_changes_nothing() {
        let base = crate::stages::HierarchyConfig::default();
        assert_eq!(apply(full_quality(), &base).expect("valid"), base);
    }

    #[test]
    fn a_rung_serialises_for_the_streams_quality_field() {
        let text = toml::to_string(&LADDER[3]).expect("serialises");
        assert!(text.contains("no_face_hand_detail"), "{text}");
        assert!(text.contains("detail = false"), "{text}");
    }
}
