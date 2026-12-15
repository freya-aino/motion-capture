//! Physical Body definition and the `PhysicsBackend` trait; Rapier backend next, GPU backend later (see SPEC.md).
//!
//! The Rapier backend is **not written yet**: the non-default `rapier` feature is reserved and
//! carries no code because the backend does not exist, **not** because the dependency is
//! unreachable — `cargo add --dry-run` resolves `rapier3d v0.36.1`, and what 403s an unknown
//! user agent is only crates.io's web API (SPEC.md, "Simulation backends"; `PHY-4` waits on a
//! go-ahead for a new dependency). Until it lands, [`kinematic::KinematicBackend`] is the only
//! backend, and it is a behavioural stand-in rather than a solver — read its documentation
//! before trusting a number from it.
//!
//! The Physical Body *is* the Canonical Rig ([`mocap_rig`]) plus physical properties, so its
//! links and joints map one-to-one onto Canonical Motion. The pieces:
//!
//! - [`desc`]: the body description as data (`data/body.toml`), a de Leva segment table.
//! - [`body`]: the built [`Body`] — per-link mass, centre of mass, inertia and collision shape.
//! - [`state`]: [`BodyState`], [`Action`], [`ContactPoint`].
//! - [`backend`]: the [`PhysicsBackend`] trait every simulator implements, including what it
//!   declares about itself — the body, the environment count and whether a fall is reachable
//!   in it at all ([`FallReachability`], `PHY-9`).
//! - [`kinematic`]: [`KinematicBackend`], the dependency-free CI backend. **Not** a multibody
//!   solver; see its own documentation.
//! - [`actuator`]: the PD actuator model.
//! - [`grounding`]: the one definition of *grounded*, which every consumer calls.
//! - [`metrics`]: foot skate, penetration, support-polygon margin, fall detection.

pub mod actuator;
pub mod align;
pub mod backend;
pub mod body;
pub mod desc;
pub mod grounding;
pub mod kinematic;
pub mod metrics;
#[cfg(feature = "rapier")]
pub mod rapier;
pub mod state;

pub use actuator::pd_torque;
pub use backend::{FallReachability, PhysicsBackend, RootWrench, UNDECLARED_FALL_REACHABILITY};
pub use body::{ActuatedJoint, Body, Link, MassProperties, Shape};
pub use desc::{ActuatorDesc, BodyDesc, SegmentDesc, ShapeDesc, Subject};
pub use grounding::{ground, ground_offset};
pub use kinematic::{KINEMATIC_CANNOT_FALL, KinematicBackend, KinematicConfig};
pub use metrics::{
    FallOptions, collidable_pairs, fallen, foot_skate, penetration_depth, self_penetration,
    support_polygon_margin,
};
#[cfg(feature = "rapier")]
pub use rapier::{
    REPEAT_STEPS, REPEAT_TOLERANCE_M, REPEAT_TOLERANCE_RAD, RapierBackend, RapierConfig,
};
pub use state::{Action, BodyState, ContactPoint};

use mocap_rig::Group;

/// Body description schema version this crate reads.
pub const BODY_SCHEMA: u32 = 2;

/// Version of the **action parameterisation**: what a normalised triple means
/// ([`state::normalise`] / [`state::denormalise`]).
///
/// It is part of [`Body::desc_hash`], so a checkpoint recorded under one mapping is refused
/// on a body built under another. The description alone cannot carry this: the mapping is
/// code, and `1` — which mapped `±1` to the *raw* limit bound — and `2` disagree about the
/// target of the same action at the shoulders without differing by one byte of data
/// (`PHY-8`). Bump it whenever an action's meaning changes.
pub const ACTION_SCHEMA: u32 = 2;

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
