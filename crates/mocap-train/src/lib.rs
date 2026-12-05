//! Datasets-to-checkpoints training machinery. Must not depend on the physics side.
//!
//! Everything here is framework-agnostic: the loop, schedule, metrics and checkpoint format
//! talk to the DL framework only through [`backend::TrainBackend`], which exchanges plain
//! [`mocap_data::Batch`]/[`mocap_data::TensorF32`] values and opaque state bytes.

pub mod backend;
pub mod checkpoint;
pub mod eval;
pub mod fit;
pub mod gap;
pub mod loss;
pub mod metrics;
pub mod schedule;

pub use backend::{StepMetrics, TrainBackend};
pub use fit::{FitConfig, FitReport, fit};
pub use gap::{GapConfig, LiveGap, MetricSet, live_gap};
pub use metrics::{MetricRow, MetricsLog};
