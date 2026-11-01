//! The Perception Stream: the contract between extraction and the mapper (spec 02).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `(major, minor)`. Minor bumps are additive; major bumps are breaking.
pub const SCHEMA_VERSION: (u16, u16) = (0, 1);

/// Absent data is `None`, never zero-filled.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement<T> {
    pub value: T,
    /// In `[0, 1]`.
    pub confidence: f32,
    /// Row-major covariance, a hint only (consumers must not assume Gaussian noise).
    pub covariance: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 3],
    /// `[x, y, z, w]`
    pub rotation: [f32; 4],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointMeasurement {
    pub joint_id: u16,
    pub position: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub confidence: f32,
    pub covariance: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyObservation {
    /// Names a topology defined in `mocap-core` (e.g. COCO-17).
    pub skeleton_id: String,
    pub joints: Vec<JointMeasurement>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceObservation {
    pub landmark_set: String,
    pub landmarks: Vec<JointMeasurement>,
    pub blendshapes: Option<Vec<f32>>,
    pub head_pose: Option<Measurement<Transform>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandObservation {
    pub joints: Vec<JointMeasurement>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hands {
    pub left: Option<HandObservation>,
    pub right: Option<HandObservation>,
}

/// E.g. a VAE code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentVector {
    pub name: String,
    pub model_id: String,
    pub values: Vec<f32>,
}

/// E.g. facial expression probabilities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassDistribution {
    pub name: String,
    pub labels: Vec<String>,
    pub probs: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Subject {
    pub track_id: u64,
    pub body: Option<BodyObservation>,
    pub face: Option<FaceObservation>,
    pub hands: Hands,
    pub latents: Vec<LatentVector>,
    pub classes: Vec<ClassDistribution>,
    pub root: Option<Measurement<Transform>>,
}

/// Which feed contributed to a frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceInfo {
    pub source_id: String,
    pub camera_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub session_id: String,
    pub frame_index: u64,
    /// Seconds, session clock.
    pub timestamp: f64,
    /// Overall quality in `[0, 1]` for quick gating.
    pub quality: f32,
    pub subjects: Vec<Subject>,
    pub sources: Vec<SourceInfo>,
    pub metadata: BTreeMap<String, String>,
}
