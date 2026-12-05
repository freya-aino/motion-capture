//! Style temperature, motion-intent transforms and text conditioning (see SPEC.md).
//!
//! The crate is a stack of procedural style operators on the *input* side of the physics policy:
//! they rewrite a window of Motion Intent frames, and one scalar, the style temperature `s`,
//! scales every one of them. `s = 0` is physical realism and is the identity, exactly; `s = 1` is
//! fully interpreted motion.
//!
//! Mapper crate: depends on `mocap-core` and `mocap-rig` only.

pub mod params;

pub use params::{Camera, LATENT_DIMS, Lens, Operator, OperatorContext, StyleParams, Window};
