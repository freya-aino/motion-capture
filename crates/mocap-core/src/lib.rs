//! Shared types and math for the motion capture system (see README.md).
//!
//! This crate is the only dependency the extraction side and the physics/style side
//! have in common. Keep it free of anything specific to either.

pub mod calibration;
pub mod clip;
pub mod config;
pub mod flip;
pub mod math;
pub mod mode;
pub mod pose;
pub mod protocol;
pub mod stream;
pub mod topology;
pub mod validate;
pub mod wire;
