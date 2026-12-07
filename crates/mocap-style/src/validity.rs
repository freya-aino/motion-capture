//! The `s = 1` guarantee: what the style layer promises is still a valid body at full strength
//! (SPEC.md, "The guarantee at `s = 1`").
//!
//! The spec's direction is (c): the simulated body is always valid and only the deformation and
//! the pre-processing depart from it. This module is that direction as a check, expressed in the
//! terms this crate can reach — the rig's hard limits, the rig's bone lengths and the contact
//! records a window carries. It cannot reach interpenetration, balance or ground reaction, which
//! live in `mocap-physics` and are not a dependency of this crate (it depends on `mocap-core` and
//! `mocap-rig` only); see SPEC.md for what is left to the physics crate.
//!
//! The check takes the window *before* and *after* one operator, so a failure names the operator
//! that wrote it. Limits are checked as "no worse than it came in", not as "inside": the style
//! layer is handed cleanup's output and may be handed a pose the rig's limits do not contain, and
//! an operator that leaves such a joint exactly where it found it has not broken anything. For an
//! input the limits do contain — the usual case — "no worse" *is* "inside".

use mocap_core::math::{distance, length};
use mocap_rig::Rig;
use mocap_rig::kinematics::fk;

use crate::params::Window;

/// How far a bone's length under plain FK may differ from the rig's, in metres. The rotation
/// layer cannot change a bone length at all, so this is float noise: the measured worst over the
/// full stack at `s = 1` is 1.5e-7 m.
pub const BONE_TOLERANCE: f32 = 1e-5;

/// One way a styled window fails the body's own validity checks.
#[derive(Clone, Debug, PartialEq)]
pub enum Invalid {
    /// The operator changed the window's shape; every operator must keep the frame count.
    Shape { before: usize, after: usize },
    /// A joint rotation is further outside its hard limits than it was on the way in.
    Limit {
        joint: String,
        excess: f32,
        was: f32,
    },
    /// A bone is no longer the length the rig says it is, under plain (unscaled) FK.
    BoneLength {
        joint: String,
        length: f32,
        expected: f32,
    },
    /// The frame's contact records were rewritten. The style layer is on the input side of the
    /// policy, so the contacts it is handed are the constraint the policy is asked to honour;
    /// they are not an operator's to edit.
    Contacts,
}

/// A validity failure, and the operator that wrote it.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    pub operator: String,
    /// Index of the offending frame in the window, or `0` for a whole-window failure.
    pub frame: usize,
    pub what: Invalid,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "operator `{}`, frame {}: ", self.operator, self.frame)?;
        match &self.what {
            Invalid::Shape { before, after } => {
                write!(f, "window shape changed from {before} to {after} frames")
            }
            Invalid::Limit { joint, excess, was } => write!(
                f,
                "joint `{joint}` is {excess} rad outside its hard limits, up from {was}"
            ),
            Invalid::BoneLength {
                joint,
                length,
                expected,
            } => write!(f, "bone `{joint}` is {length} m long, not {expected} m"),
            Invalid::Contacts => write!(f, "the frame's contact records were rewritten"),
        }
    }
}

/// Check one operator's output against the body's own validity checks.
///
/// `before` is the window the operator was handed and `after` what it returned. The first
/// failure found is returned; there is no value in enumerating the rest, because a single
/// violation already means the operator broke the guarantee.
pub fn check(rig: &Rig, operator: &str, before: &Window, after: &Window) -> Result<(), Violation> {
    let fail = |frame: usize, what: Invalid| Violation {
        operator: operator.to_string(),
        frame,
        what,
    };
    if before.len() != after.len() {
        return Err(fail(
            0,
            Invalid::Shape {
                before: before.len(),
                after: after.len(),
            },
        ));
    }
    for (i, (b, a)) in before.frames.iter().zip(&after.frames).enumerate() {
        // The contact records pass through untouched: they are the constraint the policy
        // downstream is asked to honour, not a channel for an operator to write.
        if a.contacts != b.contacts {
            return Err(fail(i, Invalid::Contacts));
        }
        // Joint limits, against what this frame came in with.
        let n = rig
            .len()
            .min(a.pose.rotations.len())
            .min(b.pose.rotations.len());
        for (k, j) in rig.joints.iter().enumerate().take(n) {
            // `contains` rather than `excess == 0.0`, so the tolerance is the rig's own.
            if j.hard.contains(a.pose.rotations[k]) {
                continue;
            }
            let excess = j.hard.excess(a.pose.rotations[k]);
            let was = j.hard.excess(b.pose.rotations[k]);
            if excess > was {
                return Err(fail(
                    i,
                    Invalid::Limit {
                        joint: j.name.clone(),
                        excess,
                        was,
                    },
                ));
            }
        }
        // Bone lengths under plain FK. Rotations cannot change one, so this fails only if an
        // operator has started writing the deformation layer into the pose the physics reads —
        // which is exactly what direction (c) forbids.
        let world = fk(rig, &a.pose);
        for (k, j) in rig.joints.iter().enumerate() {
            let Some(p) = j.parent else { continue };
            let expected = length(j.rest_offset);
            let got = distance(world.heads[p], world.heads[k]);
            if (got - expected).abs() > BONE_TOLERANCE {
                return Err(fail(
                    i,
                    Invalid::BoneLength {
                        joint: j.name.clone(),
                        length: got,
                        expected,
                    },
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{Camera, Lens, Operator, OperatorContext};
    use crate::stack::procedural_operators;
    use crate::testwin::{extreme_window, planted, random_window};
    use mocap_core::math::Quat;
    use mocap_rig::testutil::Lcg;

    /// A camera in front of the subject, for the same reason the identity regression needs one:
    /// `stage` without a camera does nothing and would pass by abstaining.
    fn camera() -> Camera {
        Camera::new([0.0, 1.3, 4.0], [0.0, 1.1, 0.0], Lens::default())
    }

    /// The `s = 1` guarantee (SPEC.md, "The guarantee at `s = 1`").
    ///
    /// The stack is applied one operator at a time and the body's validity checks are run after
    /// each, against the window that operator was handed — so a failure names the operator that
    /// wrote it rather than the stack as a whole. Both window kinds are covered, including one
    /// the rig's limits do not contain, where the check reads as "no joint got worse".
    ///
    /// The `wrote` tally is what stops this passing vacuously: every operator in the stack must
    /// have changed at least one window, or the assertion at the end names the ones that did
    /// nothing and the guarantee they appear to keep is worth nothing.
    #[test]
    fn every_operator_keeps_the_body_valid_at_full_temperature() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let names: Vec<String> = procedural_operators()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        let mut wrote = vec![false; names.len()];
        for seed in 0..20u64 {
            let base = if seed % 2 == 0 {
                random_window(&rig, &mut Lcg(seed * 977 + 1), 9)
            } else {
                extreme_window(&rig, &mut Lcg(seed * 977 + 1), 9)
            };
            // Planted feet, so the contact half of the check has something to look at.
            let input = planted(&rig, &base);
            assert!(
                input.frames.iter().all(|f| !f.contacts.is_empty()),
                "the window must carry contacts"
            );
            let mut w = input.clone();
            for (k, mut op) in procedural_operators().into_iter().enumerate() {
                let before = w.clone();
                op.apply(&ctx, &mut w, 1.0);
                if w != before {
                    wrote[k] = true;
                }
                if let Err(v) = check(&rig, op.name(), &before, &w) {
                    panic!("seed {seed}: {v}");
                }
            }
        }
        let idle: Vec<&String> = names
            .iter()
            .zip(&wrote)
            .filter(|(_, w)| !**w)
            .map(|(n, _)| n)
            .collect();
        assert!(
            idle.is_empty(),
            "these operators changed nothing, so they keep the guarantee vacuously: {idle:?}"
        );
    }

    /// The check is run over the whole temperature grid, not only at its ends: `s = 1` is the
    /// stated guarantee but an intermediate temperature is the case a user actually ships.
    #[test]
    fn the_body_stays_valid_across_the_temperature_grid() {
        let rig = Rig::canonical();
        let cam = camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&cam));
        let input = planted(&rig, &random_window(&rig, &mut Lcg(3), 9));
        for i in 0..=10 {
            let s = i as f32 / 10.0;
            let mut w = input.clone();
            for mut op in procedural_operators() {
                let before = w.clone();
                op.apply(&ctx, &mut w, s);
                if let Err(v) = check(&rig, op.name(), &before, &w) {
                    panic!("s = {s}: {v}");
                }
            }
        }
    }

    /// The timing operators are the ones that can invent a pose no input frame holds, and
    /// before they clamped, `anticipation` and `follow_through` did carry a joint up to 0.21 rad
    /// outside its hard limits on an in-limit window. This is that case, pinned directly rather
    /// than left to the stack test to stumble over.
    #[test]
    fn the_extrapolating_timing_operators_stay_inside_the_hard_limits() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let mut moved = false;
        for seed in 0..20u64 {
            let input = random_window(&rig, &mut Lcg(seed * 977 + 1), 9);
            for mut op in procedural_operators() {
                let mut w = input.clone();
                op.apply(&ctx, &mut w, 1.0);
                if ["anticipation", "follow_through"].contains(&op.name()) && w != input {
                    moved = true;
                }
                for (i, f) in w.frames.iter().enumerate() {
                    for (k, j) in rig.joints.iter().enumerate() {
                        assert!(
                            j.hard.contains(f.pose.rotations[k]),
                            "{} put `{}` {} rad outside its limits (frame {i}, seed {seed})",
                            op.name(),
                            j.name,
                            j.hard.excess(f.pose.rotations[k])
                        );
                    }
                }
            }
        }
        assert!(moved, "the overshoot operators never moved a frame");
    }

    /// The check has to be able to fail, or the tests above say nothing. One injected fault per
    /// variant that *can* be injected, on a window that passes before the injection.
    ///
    /// [`Invalid::BoneLength`] is not among them, and cannot be: plain FK places a child's head
    /// at `head_p + W_p * rest_offset`, so the distance it measures is `|rest_offset|` whatever
    /// the rotations are, and no pose can move it. The variant is a tripwire rather than a risk —
    /// it fails only if an operator starts writing the deformation layer into the rotations the
    /// physics reads, which is the one thing direction (c) forbids — and
    /// `only_the_deformation_layer_departs_from_the_bone_lengths` is where the departure that
    /// *is* allowed gets measured.
    #[test]
    fn the_check_catches_the_faults_it_can_be_handed() {
        let rig = Rig::canonical();
        let before = planted(&rig, &random_window(&rig, &mut Lcg(8), 9));
        assert_eq!(check(&rig, "none", &before, &before), Ok(()));

        // A joint thrown outside its hard limits.
        let elbow = rig.idx("forearm_l");
        let mut limit = before.clone();
        limit.frames[2].pose.rotations[elbow] =
            Quat::from_axis_angle([0.0, 0.0, 1.0], 1.5).normalized();
        let v = check(&rig, "exaggerate", &before, &limit).expect_err("out of limits");
        assert_eq!(v.operator, "exaggerate");
        assert_eq!(v.frame, 2);
        assert!(matches!(v.what, Invalid::Limit { ref joint, .. } if joint == "forearm_l"));
        assert!(v.to_string().contains("forearm_l"));

        // A contact record rewritten.
        let mut edited = before.clone();
        edited.frames[4].contacts[0].position[1] += 0.05;
        let v = check(&rig, "stage", &before, &edited).expect_err("contacts");
        assert_eq!(v.what, Invalid::Contacts);
        assert_eq!(v.frame, 4);
        let mut dropped = before.clone();
        dropped.frames[0].contacts.clear();
        assert_eq!(
            check(&rig, "arcs", &before, &dropped)
                .expect_err("contacts")
                .what,
            Invalid::Contacts
        );

        // A changed frame count.
        let mut short = before.clone();
        short.frames.pop();
        let v = check(&rig, "hold", &before, &short).expect_err("shape");
        assert_eq!(
            v.what,
            Invalid::Shape {
                before: before.len(),
                after: short.len()
            }
        );
        assert!(v.to_string().contains("shape changed"));
    }

    /// Direction (c)'s other half: the deformation layer is where the body is *allowed* to
    /// depart. The rotations the physics reads keep the rig's bone lengths exactly, and the same
    /// window read through the deformation channels does not — which is what makes the first
    /// half a statement about where stylisation lives rather than a statement that nothing
    /// happened. Measured on a window whose root rises at 4 m/s: at `s = 1` the spine read
    /// through the channels is 1.2x the rig's length, while plain FK is within 1.5e-7 m of it.
    #[test]
    fn only_the_deformation_layer_departs_from_the_bone_lengths() {
        use mocap_rig::deformation::{bone_scales, fk_scaled};
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let n = 9;
        let frames = (0..n)
            .map(|i| {
                let mut pose = mocap_rig::kinematics::rest_pose(&rig);
                pose.root_position[1] += 4.0 * i as f32 / 60.0;
                mocap_core::pose::PoseFrame {
                    track_id: 1,
                    frame_index: i as u64,
                    timestamp: i as f64 / 60.0,
                    skeleton_id: rig.name.clone(),
                    face_set: None,
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        let input = Window::new(frames);
        let mut w = input.clone();
        crate::deform::Squash.apply(&ctx, &mut w, 1.0);
        assert_eq!(check(&rig, "squash", &input, &w), Ok(()));
        let chest = rig.idx("chest");
        let parent = rig.joints[chest].parent.expect("chest has a parent");
        let expected = length(rig.joints[chest].rest_offset);
        let f = &w.frames[n - 1].pose;
        assert!(
            !f.channels.is_empty(),
            "nothing was written, so there is no departure to measure"
        );
        let scaled = fk_scaled(&rig, f, &bone_scales(&rig, f));
        let got = distance(scaled.heads[parent], scaled.heads[chest]);
        assert!(
            got > expected * 1.02,
            "the deformation layer did not depart: {got} vs {expected}"
        );
    }
}
