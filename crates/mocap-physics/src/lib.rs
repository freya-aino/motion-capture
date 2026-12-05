//! Physical Body definition and the `PhysicsBackend` trait; Rapier backend next, GPU backend later (see SPEC.md).
//!
//! The Rapier backend is **not written yet**: `rapier3d` cannot be fetched in this
//! environment, so the non-default `rapier` feature is reserved and carries no code. Until it
//! lands, [`kinematic::KinematicBackend`] is the only backend, and it is a behavioural
//! stand-in rather than a solver — read its documentation before trusting a number from it.
//!
//! The Physical Body *is* the Canonical Rig ([`mocap_rig`]) plus physical properties, so its
//! links and joints map one-to-one onto Canonical Motion. The pieces:
//!
//! - [`desc`]: the body description as data (`data/body.toml`), a de Leva segment table.
//! - [`body`]: the built [`Body`] — per-link mass, centre of mass, inertia and collision shape.
//! - [`state`]: [`BodyState`], [`Action`], [`ContactPoint`].
//! - [`backend`]: the [`PhysicsBackend`] trait every simulator implements.
//! - [`kinematic`]: [`KinematicBackend`], the dependency-free CI backend. **Not** a multibody
//!   solver; see its own documentation.
//! - [`actuator`]: the PD actuator model.
//! - [`metrics`]: foot skate, penetration, support-polygon margin, fall detection.

pub mod actuator;
pub mod backend;
pub mod body;
pub mod desc;
pub mod kinematic;
pub mod metrics;
pub mod state;

pub use actuator::pd_torque;
pub use backend::PhysicsBackend;
pub use body::{ActuatedJoint, Body, Link, MassProperties, Shape};
pub use desc::{ActuatorDesc, BodyDesc, SegmentDesc, ShapeDesc, Subject};
pub use kinematic::{KinematicBackend, KinematicConfig};
pub use metrics::{FallOptions, fallen, foot_skate, penetration_depth, support_polygon_margin};
pub use state::{Action, BodyState, ContactPoint};

use mocap_rig::Group;

/// Body description schema version this crate reads.
pub const BODY_SCHEMA: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum PhysicsError {
    #[error("body description: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("body schema {got} is not supported (expected {BODY_SCHEMA})")]
    Schema { got: u32 },
    #[error("the body description names no bone '{0}'")]
    UnknownBone(String),
    #[error("bone '{0}' is covered by more than one segment")]
    DuplicateBone(String),
    #[error("bone '{0}' is simulated but no segment covers it")]
    UncoveredBone(String),
    #[error("segment {index} ({bones:?}) is invalid: {why}")]
    Segment {
        index: usize,
        bones: Vec<String>,
        why: String,
    },
    #[error("no actuator for group {0:?}")]
    MissingActuator(Group),
    #[error("invalid {what}: {why}")]
    Invalid { what: String, why: String },
    #[error("environment {env} does not exist (the backend has {envs})")]
    NoSuchEnv { env: usize, envs: usize },
    #[error("expected {expected} action(s), got {got}")]
    ActionCount { expected: usize, got: usize },
    #[error("expected {expected} targets in action {env}, got {got}")]
    ActionWidth {
        env: usize,
        expected: usize,
        got: usize,
    },
    #[error("the state of environment {env} went non-finite at t = {time} s")]
    NotFinite { env: usize, time: f64 },
}

/// FNV-1a over the bytes a description contributes to its hash.
#[derive(Clone, Copy)]
pub(crate) struct Fnv(u64);

impl Fnv {
    pub(crate) fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) {
        for byte in b {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Floats go in by their bit pattern, so the hash does not depend on formatting.
    pub(crate) fn f32(&mut self, v: f32) {
        self.bytes(&v.to_bits().to_le_bytes());
    }

    pub(crate) fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
        self.bytes(&[0]);
    }

    pub(crate) fn finish(self) -> u64 {
        self.0
    }
}
