//! Framework-agnostic data model.
//!
//! Everything here is plain Rust buffers and traits: no tensor library, no DL framework.
//! A training backend only ever sees [`Batch`] / [`TensorF32`], so the framework behind the
//! `TrainBackend` trait in `mocap-train` can be swapped without touching datasets, storage,
//! transforms or the training loop.

pub mod augment;
pub mod batch;
pub mod celeba;
pub mod coco;
pub mod conformance;
pub mod dataset;
pub mod error;
pub mod feature_cache;
pub mod json;
pub mod mpii;
pub mod prefetch;
pub mod rng;
pub mod sample;
pub mod split;
pub mod store;
pub mod tensor;
pub mod transform;
pub mod weights;
pub mod wflw;
pub mod wider_face;

pub use batch::{Batch, DataLoader};
pub use dataset::{Dataset, Subset};
pub use error::DataError;
pub use sample::{BBox, Example, ImageBuf, Keypoint, Sample, Visibility};
pub use store::{LocalStore, MemoryStore, ObjectStore};
pub use tensor::TensorF32;
pub use weights::WeightMap;
