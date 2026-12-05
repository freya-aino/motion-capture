//! Take files, mocap-file import and animation export (see SPEC.md).
//!
//! Camera capture, video decode, calibration and clock sync are provided by the external
//! multi-device capture system and are out of scope here.

pub mod bvh;
pub mod gltf;
pub mod take;

pub use take::{TakeHeader, TakeReader, TakeWriter};
