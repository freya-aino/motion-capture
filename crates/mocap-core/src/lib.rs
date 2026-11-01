//! Shared types and math for the motion capture system (spec 01, 02).
//!
//! This crate is the only dependency the extraction side and the physics/style side
//! have in common. Keep it free of anything specific to either.

pub mod config;
pub mod math;
pub mod stream;
pub mod validate;
