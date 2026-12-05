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
pub mod error;
pub mod mlp;
pub mod norm;
pub mod optim;
pub mod policy;
pub mod ppo;
pub mod sam;

/// Re-exported so dependants never declare their own `burn` version.
pub use burn;
pub use error::NnError;
