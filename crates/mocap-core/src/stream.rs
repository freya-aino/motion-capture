//! The Perception Stream: the contract between extraction and the mapper (see README.md).
//!
//! Every field added after a schema release must carry `#[serde(default)]` so older data
//! still decodes (minor bump); unknown fields from newer producers are ignored on decode.

use crate::math::{Quat, Rigid, Vec3};
use crate::mode::Mode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// `(major, minor)`. Minor bumps are additive; major bumps are breaking.
pub const SCHEMA_VERSION: (u16, u16) = (0, 2);

/// Whether a reader for `ours` can consume data written as `theirs`.
pub fn compatible(ours: (u16, u16), theirs: (u16, u16)) -> bool {
    ours.0 == theirs.0
}

/// Absent data is `None`, never zero-filled.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement<T> {
    pub value: T,
    /// In `[0, 1]`.
    pub confidence: f32,
    /// Row-major covariance, a hint only (consumers must not assume Gaussian noise).
    #[serde(default)]
    pub covariance: Option<Vec<f32>>,
}

impl<T> Measurement<T> {
    pub fn certain(value: T) -> Measurement<T> {
        Measurement {
            value,
            confidence: 1.0,
            covariance: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 3],
    /// `[x, y, z, w]`
    pub rotation: [f32; 4],
}

impl From<Rigid> for Transform {
    fn from(r: Rigid) -> Self {
        Transform {
            position: r.translation,
            rotation: r.rotation.0,
        }
    }
}

impl From<&Transform> for Rigid {
    fn from(t: &Transform) -> Self {
        Rigid::new(Quat(t.rotation), t.position)
    }
}

/// Coordinate space of an observation's positions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    /// Fused 3D, metres, session world frame (Y-up).
    #[default]
    World,
    /// Single-camera 2D: positions are `[u, v, depth]` in pixels of the (intrinsics-corrected)
    /// image of `camera_id`. `depth` is a metric depth hint along the optical axis when
    /// `depth_hint` is set, and 0 otherwise; consumers treat it as low-confidence.
    Image { camera_id: String, depth_hint: bool },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointMeasurement {
    /// Index into the observation's topology.
    pub joint_id: u16,
    pub position: Option<[f32; 3]>,
    /// For the canonical body: local rotation relative to the rest pose (identity = rest).
    pub rotation: Option<[f32; 4]>,
    pub confidence: f32,
    #[serde(default)]
    pub covariance: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyObservation {
    /// Names a topology defined in [`crate::topology`] (e.g. `canonical55`, `coco17`).
    pub skeleton_id: String,
    #[serde(default)]
    pub space: Space,
    pub joints: Vec<JointMeasurement>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceObservation {
    /// Landmark topology id, when landmarks are present (optional intermediate data).
    #[serde(default)]
    pub landmark_set: Option<String>,
    #[serde(default)]
    pub space: Space,
    #[serde(default)]
    pub landmarks: Vec<JointMeasurement>,
    /// Blendshape topology id (e.g. `arkit52`); `blendshapes` follows its order.
    #[serde(default)]
    pub blendshape_set: Option<String>,
    #[serde(default)]
    pub blendshapes: Option<Vec<Measurement<f32>>>,
    #[serde(default)]
    pub head_pose: Option<Measurement<Transform>>,
    /// Unit gaze direction in world space (cyclopean).
    #[serde(default)]
    pub gaze: Option<Measurement<[f32; 3]>>,
}

/// Uses the `hand21` topology.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandObservation {
    #[serde(default)]
    pub space: Space,
    pub joints: Vec<JointMeasurement>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hands {
    pub left: Option<HandObservation>,
    pub right: Option<HandObservation>,
}

/// Inline budget for one subject's latents in one frame, in `f32` values summed over its
/// [`LatentVector`]s (see README.md, "Latents"). Enforced by [`crate::validate::validate_frame`]:
/// a subject over budget makes the frame invalid, it is not truncated.
///
/// The budget is per *subject*, not per frame: a frame with three people legitimately carries
/// three times the latents, and the answer to a crowded frame is not a narrower code.
///
/// 256 is eight times the 32-wide latent the VQVAE prior defaults to — room for a body, face
/// and per-hand code each at that width, with headroom — and costs about 1.3 KB of CBOR, under
/// an eighth of the 10 399-byte reference frame (`tests/wire.rs`). Anything wanting more than
/// that is the side-channel case the inline decision rejected, and should reopen it rather than
/// grow quietly.
pub const MAX_LATENT_VALUES_PER_SUBJECT: usize = 256;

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
    #[serde(default)]
    pub hands: Hands,
    /// Latents ride inline, within [`MAX_LATENT_VALUES_PER_SUBJECT`] values per subject.
    #[serde(default)]
    pub latents: Vec<LatentVector>,
    #[serde(default)]
    pub classes: Vec<ClassDistribution>,
    /// Global position/orientation if known (world space).
    #[serde(default)]
    pub root: Option<Measurement<Transform>>,
}

impl Subject {
    pub fn new(track_id: u64) -> Subject {
        Subject {
            track_id,
            body: None,
            face: None,
            hands: Hands::default(),
            latents: vec![],
            classes: vec![],
            root: None,
        }
    }

    /// Total latent values this subject carries, i.e. what
    /// [`MAX_LATENT_VALUES_PER_SUBJECT`] bounds. A producer can check its own budget with it
    /// instead of waiting for validation to refuse the frame.
    pub fn latent_values(&self) -> usize {
        self.latents.iter().map(|l| l.values.len()).sum()
    }
}

/// Which feed contributed to a frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceInfo {
    pub source_id: String,
    #[serde(default)]
    pub camera_id: Option<String>,
}

/// Free-form metadata value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }
}

/// Well-known metadata keys (docs/modes.md).
pub mod keys {
    /// `"transfer"` or `"live"`.
    pub const MODE: &str = "mode";
    /// Model tier name that produced the frame.
    pub const TIER: &str = "tier";
    /// Measured per-frame latency in milliseconds (Live).
    pub const LATENCY_MS: &str = "latency_ms";
    /// Nominal source frame rate.
    pub const FPS: &str = "fps";
    /// Current quality-ladder step (Live).
    pub const LADDER_STEP: &str = "ladder_step";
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
    #[serde(default)]
    pub sources: Vec<SourceInfo>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

impl Frame {
    pub fn new(session_id: impl Into<String>, frame_index: u64, timestamp: f64) -> Frame {
        Frame {
            session_id: session_id.into(),
            frame_index,
            timestamp,
            quality: 1.0,
            subjects: vec![],
            sources: vec![],
            metadata: BTreeMap::new(),
        }
    }

    pub fn mode(&self) -> Option<Mode> {
        match self.metadata.get(keys::MODE)?.as_str()? {
            "transfer" => Some(Mode::Transfer),
            "live" => Some(Mode::Live),
            _ => None,
        }
    }

    pub fn set_mode(&mut self, mode: Mode, tier: &str) {
        let m = match mode {
            Mode::Transfer => "transfer",
            Mode::Live => "live",
        };
        self.metadata
            .insert(keys::MODE.into(), Value::Text(m.into()));
        self.metadata
            .insert(keys::TIER.into(), Value::Text(tier.into()));
    }

    pub fn latency_ms(&self) -> Option<f64> {
        self.metadata.get(keys::LATENCY_MS)?.as_f64()
    }

    pub fn set_latency_ms(&mut self, ms: f64) {
        self.metadata
            .insert(keys::LATENCY_MS.into(), Value::Float(ms));
    }

    pub fn subject(&self, track_id: u64) -> Option<&Subject> {
        self.subjects.iter().find(|s| s.track_id == track_id)
    }

    /// Every camera this frame references, from its sources and from the [`Space::Image`]
    /// observations, in sorted order.
    ///
    /// These are *names*, not geometry: a frame never carries a calibration payload (README.md,
    /// "Calibration is referenced, not embedded"). Each one resolves against the session's
    /// [`crate::calibration::Calibration`], which arrives out of band — pushed by the client
    /// (`protocol::ClientMessage::PushCalibration`) or read from a Take header.
    pub fn camera_ids(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for s in &self.sources {
            out.extend(s.camera_id.clone());
        }
        let mut space = |s: &Space| {
            if let Space::Image { camera_id, .. } = s {
                out.insert(camera_id.clone());
            }
        };
        for s in &self.subjects {
            if let Some(b) = &s.body {
                space(&b.space);
            }
            if let Some(f) = &s.face {
                space(&f.space);
            }
            for h in [&s.hands.left, &s.hands.right].into_iter().flatten() {
                space(&h.space);
            }
        }
        out
    }
}

/// Convenience: a world-space 3D joint with full confidence.
pub fn world_joint(
    joint_id: u16,
    position: Option<Vec3>,
    rotation: Option<Quat>,
) -> JointMeasurement {
    JointMeasurement {
        joint_id,
        position,
        rotation: rotation.map(|q| q.0),
        confidence: 1.0,
        covariance: None,
    }
}
