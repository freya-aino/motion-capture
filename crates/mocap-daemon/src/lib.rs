//! Process hosting both systems and serving the local socket protocol (spec 01, 07).

/// Protocol version spoken by the daemon, checked in the client handshake (spec 07).
pub const PROTOCOL_VERSION: (u16, u16) = mocap_core::stream::SCHEMA_VERSION;
