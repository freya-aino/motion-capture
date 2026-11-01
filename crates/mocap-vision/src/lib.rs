//! Architecture definitions for the extraction models (spec 03, 04). Must not depend on the
//! physics side.
//!
//! Only framework-independent descriptions live here: configs with shape validation and the
//! constant tables (positional encodings). A DL backend crate turns a [`config::ModelConfig`]
//! into actual layers.

pub mod config;
pub mod posenc;
