//! Style temperature, motion-intent transforms and text conditioning (see SPEC.md).
//!
//! The crate is a stack of procedural style operators on the *input* side of the physics policy:
//! they rewrite a window of Motion Intent frames, and one scalar, the style temperature `s`,
//! scales every one of them. `s = 0` is physical realism and is the identity, exactly; `s = 1` is
//! fully interpreted motion.
//!
//! Mapper crate: depends on `mocap-core` and `mocap-rig` only.

pub mod exaggerate;
pub mod params;
pub mod stack;
pub mod timing;

pub use params::{Camera, LATENT_DIMS, Lens, Operator, OperatorContext, StyleParams, Window};
pub use stack::Stack;

/// Deterministic windows for the invariant tests, generated from the rig's own `testutil` so the
/// poses obey *its* limit semantics rather than a copy of them.
#[cfg(test)]
pub(crate) mod testwin {
    use crate::params::Window;
    use mocap_core::pose::PoseFrame;
    use mocap_rig::Rig;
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
}
