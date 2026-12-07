//! The tensor-framework seam: Burn devices, conversions and model pieces that are not specific
//! to either side of the extraction/mapper split.
//!
//! Burn is reachable only through this crate (enforced by `tools/check_deps.py`), which is what
//! lets the extraction models in [`mocap-burn`] and the policy networks on the mapper side share
//! one framework without depending on each other. This crate is neutral: it may depend on
//! `mocap-core` and `mocap-data` and on nothing else in the workspace.
//!
//! [`mocap-burn`]: https://docs.rs/mocap-burn

pub mod backend;
pub mod blocks;
pub mod checkpoint;
pub mod convert;
pub mod distill;
pub mod error;
pub mod mlp;
pub mod norm;
pub mod optim;
pub mod policy;
pub mod ppo;
pub mod quant;
pub mod sam;
pub mod smoke;
pub mod vqvae;

/// Re-exported so dependants never declare their own `burn` version.
pub use burn;
pub use error::NnError;

/// Serialises every test that seeds a device.
///
/// Burn's RNG seed is global **per device**, not per module, so a per-module lock guards
/// nothing: a seeded test in one module can have its seed overwritten by a `train_device` call
/// from another module's test between its own seed and its first draw. There must be exactly
/// one lock for the whole crate, and every seeded test must hold it.
#[cfg(test)]
pub(crate) static SEED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Takes [`SEED_LOCK`], ignoring poisoning: the lock guards a seed, not data, so a panic in one
/// test must not cascade into every other seeded test in the crate.
#[cfg(test)]
pub(crate) fn seed_guard() -> std::sync::MutexGuard<'static, ()> {
    SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
