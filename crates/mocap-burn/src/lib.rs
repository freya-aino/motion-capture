//! Burn implementation of the extraction models and the `TrainBackend` seam.
//!
//! This is the only crate that knows about Burn. Models are ports of the legacy PyTorch
//! modules; the maths of the loss is tested against the framework-free oracle in
//! `mocap_train::loss`.

pub mod backbone;
pub mod convert;
pub mod convnext;
pub mod head;
pub mod iou;
pub mod layers;
pub mod model;
pub mod sam;
pub mod trainer;
