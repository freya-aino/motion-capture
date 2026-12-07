//! The procedural operator stack and the crate's headline guarantee: the identity at `s = 0`.
//!
//! [`Stack::apply`] runs every operator in order. It deliberately has **no `s == 0` bypass**:
//! each operator is individually bitwise identity at `s = 0` (see [`crate::params`]), and the
//! suite below asserts that for every subset of the stack. A bypass would turn the guarantee
//! into a one-line lie that hides a broken operator, and the identity test is the regression
//! baseline the whole style layer is judged against.

use crate::params::{Operator, OperatorContext, StyleParams, Window};

/// The procedural style operators, in the order they are applied.
///
/// Timing first (it resamples the window, so everything after it works on the retimed motion),
/// then pose exaggeration, then camera-referenced staging — which has to see the pose the
/// exaggeration left, since that is what the camera will see — then arc smoothing to take the
/// jitter back out of what exaggeration amplified and what staging's per-frame search can
/// introduce, and the deformation channels last because they are read from the final motion.
pub fn procedural_operators() -> Vec<Box<dyn Operator>> {
    vec![
        Box::new(crate::timing::TimeWarp),
        Box::new(crate::timing::Ease),
        Box::new(crate::timing::Hold),
        Box::new(crate::timing::Anticipation),
        Box::new(crate::timing::FollowThrough),
        Box::new(crate::exaggerate::Exaggerate::default()),
        Box::new(crate::staging::Stage::default()),
        Box::new(crate::arcs::Arcs::default()),
        Box::new(crate::deform::Squash),
    ]
}

/// An ordered stack of style operators.
pub struct Stack {
    operators: Vec<Box<dyn Operator>>,
}

impl std::fmt::Debug for Stack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stack")
            .field("operators", &self.names())
            .finish()
    }
}

impl Default for Stack {
    fn default() -> Self {
        Stack::procedural()
    }
}

impl Stack {
    /// The full procedural stack (SPEC.md, implementation option 1).
    pub fn procedural() -> Stack {
        Stack::new(procedural_operators())
    }

    pub fn new(operators: Vec<Box<dyn Operator>>) -> Stack {
        Stack { operators }
    }

    pub fn names(&self) -> Vec<&str> {
        self.operators.iter().map(|o| o.name()).collect()
    }

    pub fn len(&self) -> usize {
        self.operators.len()
    }

    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }

    /// Apply the stack to `w` at the pass's temperature.
    ///
    /// Operators that write deformation channels are skipped unless the pass asked for squash
    /// and stretch; that is a capability of the target character, not a strength, so it is a
    /// genuine gate rather than a temperature short-circuit.
    pub fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, p: &StyleParams) {
        if w.is_empty() {
            return;
        }
        let s = p.s.clamp(0.0, 1.0);
        for op in &mut self.operators {
            if op.writes_deformation() && !p.squash_stretch {
                continue;
            }
            op.apply(ctx, w, s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{Camera, Lens};
    use crate::testwin::{extreme_window, random_window};
    use mocap_rig::Rig;
    use mocap_rig::testutil::Lcg;

    /// A camera in front of the subject. The identity regression has to supply one: without a
    /// camera the staging operator has nothing to stage for and would pass by doing nothing.
    fn camera() -> Camera {
        Camera::new([0.0, 1.3, 4.0], [0.0, 1.1, 0.0], Lens::default())
    }

    fn params(s: f32) -> StyleParams {
        StyleParams {
            s,
            latent: vec![],
            // The deformation operators have to be exercised too, not gated out.
            squash_stretch: true,
        }
    }

    /// The headline guarantee, asserted per subset so that no operator can hide behind another.
    #[test]
    fn every_subset_of_the_stack_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let n = procedural_operators().len();
        assert!(n > 0, "the procedural stack must not be empty");
        for seed in 0..20u64 {
            // Both a well-behaved window and one the rig's limits do not contain, so that an
            // operator cannot pass by re-clamping into agreement.
            let input = if seed % 2 == 0 {
                random_window(&rig, &mut Lcg(seed * 977 + 1), 9)
            } else {
                extreme_window(&rig, &mut Lcg(seed * 977 + 1), 9)
            };
            for mask in 0..(1u32 << n) {
                let ops: Vec<Box<dyn Operator>> = procedural_operators()
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, o)| o)
                    .collect();
                let names = ops.iter().map(|o| o.name()).collect::<Vec<_>>().join("+");
                let mut stack = Stack::new(ops);
                let mut w = input.clone();
                stack.apply(&ctx, &mut w, &params(0.0));
                assert_eq!(w, input, "seed {seed}, subset [{names}]");
            }
        }
    }

    /// Belt and braces: the path we actually ship and the `s == 0` bypass we refuse to ship
    /// produce the same bytes, at `s = 0` and above it.
    #[test]
    fn the_full_path_agrees_with_an_s_zero_bypass_byte_for_byte() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        for seed in 0..5u64 {
            let input = random_window(&rig, &mut Lcg(seed + 31), 9);
            for s in [0.0, 0.25, 1.0] {
                let p = params(s);
                let mut full = input.clone();
                Stack::procedural().apply(&ctx, &mut full, &p);
                // The bypass a lesser implementation would take.
                let bypassed = if p.is_identity() {
                    input.clone()
                } else {
                    let mut w = input.clone();
                    Stack::procedural().apply(&ctx, &mut w, &p);
                    w
                };
                assert_eq!(full, bypassed, "seed {seed}, s = {s}");
            }
        }
    }

    #[test]
    fn apply_is_deterministic_and_leaves_the_window_shape_alone() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let input = random_window(&rig, &mut Lcg(5), 9);
        let run = |s: f32| {
            let mut w = input.clone();
            Stack::procedural().apply(&ctx, &mut w, &params(s));
            w
        };
        let a = run(1.0);
        assert_eq!(a, run(1.0));
        assert_eq!(a.len(), input.len());
        assert_eq!(a.centre, input.centre);
    }

    #[test]
    fn deformation_operators_are_gated_on_the_squash_flag() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let input = random_window(&rig, &mut Lcg(17), 9);
        let mut off = input.clone();
        Stack::procedural().apply(
            &ctx,
            &mut off,
            &StyleParams {
                s: 1.0,
                squash_stretch: false,
                ..StyleParams::default()
            },
        );
        assert!(
            off.frames.iter().all(|f| f.pose.channels.is_empty()),
            "no deformation channel may be written without the flag"
        );
    }

    /// One seam from a caller's camera to the operators, and only one: the context.
    ///
    /// The style controls carry no camera of their own, so there is no second copy to disagree
    /// with the context and no rule needed for which of the two wins. What that is worth is
    /// that withholding the context's camera really does withhold the view: the same controls
    /// at `s = 1` leave the window bitwise unchanged with no camera and change it with one,
    /// and a preset file cannot smuggle one in behind the context's back.
    #[test]
    fn the_only_path_from_a_camera_to_the_operators_is_the_operator_context() {
        let rig = Rig::canonical();
        let cam = camera();
        let input = random_window(&rig, &mut Lcg(23), 9);
        let staged = |ctx: &OperatorContext| {
            let mut w = input.clone();
            Stack::new(vec![Box::new(crate::staging::Stage::default())]).apply(
                ctx,
                &mut w,
                &params(1.0),
            );
            w
        };
        let blind = OperatorContext::new(&rig, 1.0 / 60.0);
        assert_eq!(
            staged(&blind),
            input,
            "without the context's camera the staging operator has no view"
        );
        assert_ne!(
            staged(&blind.with_camera(Some(&cam))),
            input,
            "with it, it stages"
        );

        // The controls are the other thing an operator sees, and a preset is how a caller
        // would write one down. Neither carries a camera: a `camera` key is not a field of
        // the controls, so a preset that names one is refused rather than quietly obeyed.
        let preset =
            crate::params::preset_from_toml("s = 1.0\n[camera]\nposition = [0.0, 1.3, 4.0]\n");
        assert!(
            preset.is_err(),
            "the controls have no camera to set: {preset:?}"
        );
    }

    #[test]
    fn the_procedural_stack_is_the_documented_operator_list() {
        assert_eq!(
            Stack::procedural().names(),
            [
                "time_warp",
                "ease",
                "hold",
                "anticipation",
                "follow_through",
                "exaggerate",
                "stage",
                "arcs",
                "squash",
            ]
        );
    }

    #[test]
    fn an_empty_window_is_left_alone() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let mut w = Window::new(vec![]);
        Stack::procedural().apply(&ctx, &mut w, &params(1.0));
        assert!(w.is_empty());
    }
}
