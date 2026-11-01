//! Checkpoint envelope: framework-opaque `state` plus the training progress needed to resume.
//!
//! Layout: `"MCKP"`, version `u8`, epoch `u64 LE`, best_val_loss `f32 LE`, state bytes.

const MAGIC: &[u8; 4] = b"MCKP";
const VERSION: u8 = 1;
const HEADER: usize = 4 + 1 + 8 + 4;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CheckpointError {
    #[error("not a checkpoint (bad magic or too short)")]
    Invalid,
    #[error("unsupported checkpoint version {0}")]
    Version(u8),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// Last completed epoch.
    pub epoch: u64,
    pub best_val_loss: f32,
    pub state: Vec<u8>,
}

impl Checkpoint {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.state.len());
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.best_val_loss.to_le_bytes());
        out.extend_from_slice(&self.state);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Checkpoint, CheckpointError> {
        if bytes.len() < HEADER || &bytes[..4] != MAGIC {
            return Err(CheckpointError::Invalid);
        }
        if bytes[4] != VERSION {
            return Err(CheckpointError::Version(bytes[4]));
        }
        Ok(Checkpoint {
            epoch: u64::from_le_bytes(bytes[5..13].try_into().unwrap()),
            best_val_loss: f32::from_le_bytes(bytes[13..17].try_into().unwrap()),
            state: bytes[HEADER..].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let c = Checkpoint {
            epoch: 7,
            best_val_loss: 0.25,
            state: vec![1, 2, 3],
        };
        assert_eq!(Checkpoint::decode(&c.encode()), Ok(c));
    }

    #[test]
    fn rejects_garbage_and_future_versions() {
        assert_eq!(Checkpoint::decode(b"nope"), Err(CheckpointError::Invalid));
        let mut b = Checkpoint {
            epoch: 0,
            best_val_loss: 0.0,
            state: vec![],
        }
        .encode();
        b[4] = 9;
        assert_eq!(Checkpoint::decode(&b), Err(CheckpointError::Version(9)));
    }
}
