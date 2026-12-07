//! Style temperature, motion-intent transforms and text conditioning (see SPEC.md).
//!
//! The crate is a stack of procedural style operators on the *input* side of the physics policy:
//! they rewrite a window of Motion Intent frames, and one scalar, the style temperature `s`,
//! scales every one of them. `s = 0` is physical realism and is the identity, exactly; `s = 1` is
//! fully interpreted motion.
//!
//! Mapper crate: depends on `mocap-core` and `mocap-rig` only.

pub mod arcs;
pub mod deform;
pub mod exaggerate;
pub mod params;
pub mod stack;
pub mod staging;
pub mod timing;
pub mod validity;

pub use params::{Camera, LATENT_DIMS, Lens, Operator, OperatorContext, StyleParams, Window};
pub use stack::Stack;
pub use staging::{Silhouette, Stage, silhouette};
pub use validity::{Invalid, Violation};

/// Deterministic windows for the invariant tests, generated from the rig's own `testutil` so the
/// poses obey *its* limit semantics rather than a copy of them.
#[cfg(test)]
pub(crate) mod testwin {
    use crate::params::Window;
    use mocap_core::math::Quat;
    use mocap_core::pose::{Contact, PoseFrame};
    use mocap_rig::Rig;
    use mocap_rig::kinematics::{fk, system_transforms};
    use mocap_rig::testutil::{Lcg, random_pose};

    /// A smooth window: two random keys inside the hard limits, interpolated across the frames.
    /// Smooth rather than noisy, because that is what the timing and arc operators act on; the
    /// tests that need jitter add their own.
    pub(crate) fn random_window(rig: &Rig, rng: &mut Lcg, frames: usize) -> Window {
        let a = random_pose(rig, rng, 0.5);
        let b = random_pose(rig, rng, 0.5);
        let last = frames.saturating_sub(1).max(1) as f32;
        let f = (0..frames)
            .map(|i| PoseFrame {
                track_id: 1,
                frame_index: i as u64,
                timestamp: i as f64 / 60.0,
                skeleton_id: rig.name.clone(),
                face_set: Some(rig.face_set.clone()),
                pose: a.interpolate(&b, i as f32 / last),
                confidence: vec![],
                contacts: vec![],
            })
            .collect();
        Window::new(f)
    }

    /// A window the rig's limits do not contain: every joint is thrown well past its hard range.
    /// This is what catches an operator that re-clamps a pose it has not written to, which looks
    /// like an identity on well-behaved input and is not one.
    pub(crate) fn extreme_window(rig: &Rig, rng: &mut Lcg, frames: usize) -> Window {
        let mut w = random_window(rig, rng, frames);
        for f in &mut w.frames {
            for q in f.pose.rotations.iter_mut() {
                let v = [
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                    rng.range(-2.0, 2.0),
                ];
                *q = (Quat::from_rotation_vector(v) * *q).normalized();
            }
        }
        w
    }

    /// The same window with both feet planted: one contact record per foot per frame, at the
    /// effector's own position in that frame, so the contact is one the input pose satisfies.
    /// The generated windows carry no contacts of their own, and a validity check that looks at
    /// contacts has to be handed some or it passes by having nothing to look at.
    pub(crate) fn planted(rig: &Rig, w: &Window) -> Window {
        let mut out = w.clone();
        let feet: Vec<(usize, &str)> = ["ik_foot_l", "ik_foot_r"]
            .into_iter()
            .map(|name| {
                (
                    rig.system
                        .iter()
                        .position(|b| b.name == name)
                        .expect("the canonical rig has both foot effectors"),
                    name,
                )
            })
            .collect();
        for f in &mut out.frames {
            let placed = system_transforms(rig, &fk(rig, &f.pose), None);
            f.contacts = feet
                .iter()
                .map(|(i, name)| Contact {
                    effector: (*name).to_string(),
                    position: placed[*i].translation,
                    confidence: 1.0,
                })
                .collect();
        }
        out
    }
}
