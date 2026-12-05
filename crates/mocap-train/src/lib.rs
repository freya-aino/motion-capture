//! Datasets-to-checkpoints training machinery. Must not depend on the physics side.
//!
//! Everything here is framework-agnostic: the loop, schedule, metrics and checkpoint format
//! talk to the DL framework only through [`backend::TrainBackend`], which exchanges plain
//! [`mocap_data::Batch`]/[`mocap_data::TensorF32`] values and opaque state bytes.

pub mod backend;
pub mod checkpoint;
pub mod distill;
pub mod eval;
pub mod export;
pub mod feature_cache;
pub mod fit;
pub mod gap;
pub mod loss;
pub mod metrics;
pub mod schedule;

pub use backend::{StepMetrics, TrainBackend};
pub use distill::{DistillBackend, DistillConfig, DistillReport, Teacher, TeacherOutput, distill};
pub use export::{Export, ExportMeta, Precision, Tier};
pub use feature_cache::{CacheKey, CacheStatus, FeatureStore, fit_head_only};
pub use fit::{FitConfig, FitReport, fit};
pub use gap::{GapConfig, LiveGap, MetricSet, live_gap};
pub use metrics::{MetricRow, MetricsLog};
