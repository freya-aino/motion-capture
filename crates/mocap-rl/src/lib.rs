//! RL environments, PPO plumbing and reward terms for the Physical Body (see SPEC.md).
//!
//! This crate owns everything about the reinforcement-learning task except the tensors: the
//! observation and action layouts, the reward, episode handling, the vectorised environment,
//! the procedural reference clips, the target corruption, rollout collection with GAE, the
//! training loop and the evaluation metrics. Tensors are reached only through [`mocap_nn`]'s
//! slice-based API, so `burn` never appears here (`tools/check_deps.py`).
//!
//! **What this is not.** There is no mocap corpus in this repository and no usable GPU, so
//! every clip a policy here can be trained on is procedural ([`clips`]) and every number the
//! tests assert is a property of the implementation, not a measurement of motion quality.
//! Nothing trained with this crate is a validated result.
//!
//! The pieces:
//!
//! - [`obs`], [`action`]: the frozen, self-describing observation and action layouts.
//! - [`reward`]: the tracking and regularisation terms.
//! - [`episode`]: termination and reference-state initialisation.
//! - [`env`]: [`env::TrackingEnv`] over any [`mocap_physics::PhysicsBackend`].
//! - [`clips`]: the procedural reference clips that stand in for a dataset.
//! - [`modes`]: the Transfer and Live configurations, and the Live mode's declared lookahead.
//! - [`prior`]: the learned plausibility term's prior, trained on those procedural clips —
//!   which makes it wiring rather than a motion prior.
//! - [`noise`]: target corruption from a `mocap-vision` noise profile, read as data.
//! - [`rollout`]: GAE, advantage normalisation and [`mocap_nn::ppo::Rollout`] filling.
//! - [`train`]: the PPO training loop and its checkpoints.
//! - [`metrics`]: the evaluation harness.
//! - [`export`]: a rollout's frames and its per-frame debug records, handed to a caller's
//!   sink so the harness's output can be written as a Take and looked at (`RL-7`).

pub mod action;
pub mod clips;
pub mod env;
pub mod episode;
pub mod export;
pub mod metrics;
pub mod modes;
pub mod noise;
pub mod obs;
pub mod prior;
pub mod reward;
pub mod rollout;
#[cfg(all(test, feature = "rapier"))]
mod solver;
pub mod train;

pub use action::ActionLayout;
pub use obs::{ObsContext, ObsLayout, ObsOffsets};

/// Everything that can go wrong in this crate.
#[derive(Debug, thiserror::Error)]
pub enum RlError {
    #[error("{what} expected {expected} values, got {got}")]
    Width {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid {what}: {why}")]
    Invalid { what: &'static str, why: String },
    #[error("noise profile: {0}")]
    Profile(String),
    #[error("noise profile is not valid TOML: {0}")]
    Toml(#[from] toml::de::Error),
    #[error(
        "this checkpoint was trained on body {want:#018x}, but the body in hand is {got:#018x}"
    )]
    BodyMismatch { want: u64, got: u64 },
    /// The observation layout's half of [`BodyMismatch`](RlError::BodyMismatch): the body is
    /// the right one and the layout is not. `want` is `0` for a checkpoint written before the
    /// layout was hashed at all, which is every checkpoint that predates `RL-9`'s contact
    /// slots; the message says so, because a reader given one cannot tell which layout it was
    /// written against and must not guess.
    #[error(
        "this checkpoint {}, but the layout in hand is {got:#018x} (obs schema {}). The \
         observation is frozen because a policy is a function of it, so a policy cannot be \
         loaded across a change to it: retrain it.",
        if *want == 0 {
            "carries no observation-layout hash, so it predates the observation-layout hash \
             being recorded at all and was written against the four-slot contact block RL-9 \
             replaced".to_string()
        } else {
            format!("was trained against observation layout {want:#018x}")
        },
        obs::OBS_SCHEMA
    )]
    ObsLayoutMismatch { want: u64, got: u64 },
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    #[error("physics: {0}")]
    Physics(String),
    #[error(transparent)]
    Nn(#[from] mocap_nn::NnError),
}
