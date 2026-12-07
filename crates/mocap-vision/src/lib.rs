//! Architecture definitions for the extraction models (see SPEC.md). Must not depend on the
//! physics side.
//!
//! Only framework-independent descriptions live here: configs with eager shape validation, the
//! declared stage/cascade structure, the output contracts, the Live quality ladder, the noise
//! profile file format and the constant tables (positional encodings). A DL backend crate
//! turns a [`config::ModelConfig`] into actual layers; **no model, backbone or head is
//! implemented or validated here**.
//!
//! | Module | What it pins down |
//! | --- | --- |
//! | [`config`] | The legacy prototype's model/head shapes |
//! | [`stages`] | The four hierarchy stages (detect, refine, detail, track) |
//! | [`cascade`] | The six-step mask-first cascade |
//! | [`outputs`] | Head output widths tied to `mocap_core::topology`, and the monocular-lift contract nothing implements |
//! | [`flip`] | `mocap_core::flip`'s left/right keypoint flip maps, re-exported and keyed by output set |
//! | [`smplx`] | SMPL-X joint names and their map to the Canonical Rig (a name table only) |
//! | [`ladder`] | The Live quality ladder the budget governor drives |
//! | [`noise`] | The noise profile file format exported to the RL side |
//! | [`posenc`] | The ported sinusoidal constant tables |
//! | [`fusion`] | Multi-camera fusion: association, triangulation, the skeleton solve, pooling |
//! | [`synth`] | The synthetic multi-view harness the fusion measurements run on |
//! | [`track`] | Stage 3: association, causal smoothing, track lifetime and track-break events |

pub mod cascade;
pub mod config;
pub mod flip;
pub mod fusion;
pub mod ladder;
pub mod noise;
pub mod outputs;
pub mod posenc;
pub mod smplx;
pub mod stages;
pub mod synth;
pub mod track;
