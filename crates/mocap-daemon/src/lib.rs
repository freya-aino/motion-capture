//! Process hosting both systems and serving the local socket protocol (see SPEC.md).
//!
//! Threads and bounded queues, no async runtime: the work is GPU/CPU bound and the number of
//! connections is small. One thread per listener, per connection (plus a writer), per session
//! (source and processing) and per job.

pub mod align;
pub mod camera;
pub mod causality;
pub mod client;
pub mod clip;
pub mod governor;
pub mod gpu;
pub mod jobs;
pub mod pipeline;
pub mod queue;
pub mod server;
pub mod session;
pub mod stages;

pub use client::Client;
pub use server::{DEFAULT_TCP_PORT, Daemon, DaemonConfig};

/// Protocol version spoken by the daemon, checked in the client handshake (see SPEC.md).
pub const PROTOCOL_VERSION: (u16, u16) = mocap_core::protocol::PROTOCOL_VERSION;
