//! Datasets-to-checkpoints training machinery. Must not depend on the physics side.
//!
//! Everything here is framework-agnostic: the loop, schedule, metrics and checkpoint format
//! talk to the DL framework only through [`backend::TrainBackend`], which exchanges plain
//! [`mocap_data::Batch`]/[`mocap_data::TensorF32`] values and opaque state bytes.
//!
//! Each seam the crate owns is a trait a framework crate implements, never a dependency here:
//! [`backend::TrainBackend`] for a plain fit, [`distill::Teacher`] and
//! [`distill::DistillBackend`] for distilling a Live student from a Transfer teacher,
//! [`feature_cache::HeadOnlyBackend`] for training a head on cached backbone features, and
//! [`feature_cache::FrozenBackbone`] for the pass that builds that cache, and
//! [`backend::PoseBackend`] for a keypoint head the pose metrics of [`pose`] measure. The
//! losses behind them (tensor-side distillation terms, re-parameterisation folding,
//! quantisation) belong to `mocap-burn`; what lives here is the arithmetic that can be
//! checked on a CPU against a stub.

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
pub mod pose;
pub mod schedule;

pub use backend::{PoseBackend, StepMetrics, TrainBackend};
pub use distill::{DistillBackend, DistillConfig, DistillReport, Teacher, TeacherOutput, distill};
pub use export::{Export, ExportMeta, Precision, Tier};
pub use feature_cache::{
    CacheKey, CacheStatus, FeatureStore, FrozenBackbone, StoredFeatures, build_cache, fit_head_only,
};
pub use fit::{FitConfig, FitReport, fit};
pub use gap::{
    GapConfig, LiveGap, LivePoseGap, MetricSet, PoseAccumulator, PoseGapConfig, PoseMetricSet,
    live_gap, live_pose_gap,
};
pub use metrics::{MetricRow, MetricsLog};
pub use pose::{NmeNormaliser, OksProtocol, PckhProtocol, PoseProtocol, PoseTarget};
