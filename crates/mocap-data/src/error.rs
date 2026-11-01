#[derive(Debug, thiserror::Error)]
pub enum DataError {
    #[error("object not found: {0}")]
    NotFound(String),
    #[error("i/o error on {key}: {source}")]
    Io { key: String, source: std::io::Error },
    #[error("store error: {0}")]
    Store(String),
    #[error("parse error in {what}: {msg}")]
    Parse { what: String, msg: String },
    #[error("image decode error for {key}: {msg}")]
    Decode { key: String, msg: String },
    #[error("shape error: {0}")]
    Shape(String),
    #[error("index {index} out of range for dataset of length {len}")]
    OutOfRange { index: usize, len: usize },
}
