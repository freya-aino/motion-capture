//! The crate's error type.

/// Everything this crate can fail at: checkpoint framing, Burn record (de)serialisation and
/// the shape contracts of the framework-free structs that cross the RL seam.
#[derive(Debug, thiserror::Error)]
pub enum NnError {
    /// A checkpoint buffer is not the framing [`crate::checkpoint`] produces.
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    /// A Burn module or optimiser record could not be written or read.
    #[error("record: {0}")]
    Record(String),
    /// Lengths or dimensions that have to agree do not.
    #[error("shape: {0}")]
    Shape(String),
    /// A configuration value is outside the range the code can honour.
    #[error("config: {0}")]
    Config(String),
}
