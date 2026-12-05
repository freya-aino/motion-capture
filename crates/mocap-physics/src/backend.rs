//! The seam every simulator sits behind.
//!
//! One trait for all of them (SPEC.md, "Simulation backends"): the dependency-free
//! [`crate::KinematicBackend`] used in CI, the Rapier multibody backend, and later the
//! GPU-parallel simulator. Backends are batched: `envs()` environments share one [`Body`] and
//! step together, which is what the GPU backend needs and what a single-environment Live run
//! degenerates to.

use crate::{Action, Body, BodyState, ContactPoint};

/// Every `env` argument must be below [`PhysicsBackend::envs`]; a backend may panic otherwise.
pub trait PhysicsBackend {
    type Error: std::error::Error;

    /// The body every environment simulates. Shared, so `desc_hash` identifies the whole batch.
    fn body(&self) -> &Body;

    /// Number of parallel environments; at least 1.
    fn envs(&self) -> usize;

    /// Start a new episode in `env` from `state`: velocities, contacts and the clock as given.
    fn reset(&mut self, env: usize, state: &BodyState);

    /// Overwrite the state of `env` without ending the episode (used for replay and for
    /// resetting to a reference frame mid-episode).
    fn set_state(&mut self, env: usize, state: &BodyState);

    fn state(&self, env: usize) -> &BodyState;

    /// Advance every environment by `dt` seconds under one action each (`actions.len()` must
    /// equal `envs()`).
    fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), Self::Error>;

    /// Contacts of `env` as of the last [`PhysicsBackend::step`].
    fn contacts(&self, env: usize) -> &[ContactPoint];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhysicsError;

    /// Compile assertion: the trait stays usable behind a trait object, which is what the
    /// daemon and the RL crate need in order to pick a backend at run time.
    fn _object_safe(_: &dyn PhysicsBackend<Error = PhysicsError>) {}
}
