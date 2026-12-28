//! Burn implementation of the extraction models and the `TrainBackend` seam.
//!
//! Models are ports of the legacy PyTorch modules; the maths of the loss is tested against
//! the framework-free oracle in `mocap_train::loss`. The framework seam itself lives in
//! [`mocap_nn`], which this crate re-exports below so existing paths keep working.

pub mod backbone;
pub mod convnext;
pub mod distill;
pub mod fold;
pub mod head;
pub mod iou;
pub mod layers;
pub mod model;
pub mod sampling;
pub mod trainer;
pub mod vit;

/// The framework seam, re-exported: these moved to `mocap-nn` so the mapper side can
/// share them without depending on an extraction crate.
pub use mocap_nn::{convert, sam};
