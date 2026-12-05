//! Checkpoint envelope: framework-opaque `state` plus the training progress needed to resume.
//!
//! Layout: `"MCKP"`, version `u8`, epoch `u64 LE`, best_val_loss `f32 LE`, state bytes.
//!
//! A run keeps two of these: `best.ckpt`, replaced whenever the monitored metric improves, and
//! `last.ckpt`, replaced every epoch so a run can resume. [`Checkpoint::epoch`] is the *last
//! completed* epoch, so a run that died part-way through the next one resumes by redoing it:
//! `last.ckpt` never describes a half-finished epoch.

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
    /// Best value of the monitored metric so far, lower being better. May be NaN when the
    /// metric itself was NaN (an epoch with no valid samples); see [`Checkpoint::best_or`].
    pub best_val_loss: f32,
    pub state: Vec<u8>,
}

impl Checkpoint {
    /// The recorded best, or `fallback` when it is NaN.
    ///
    /// A NaN best would make every later comparison (`metric < best`) false, so a resumed run
    /// would never write `best.ckpt` again. Resuming with `f32::INFINITY` instead means the
    /// first finite epoch after the resume becomes the best, which is the intent.
    pub fn best_or(&self, fallback: f32) -> f32 {
        if self.best_val_loss.is_nan() {
            fallback
        } else {
            self.best_val_loss
        }
    }

    /// Epoch a resumed run starts at: the one after the last completed epoch.
    pub fn resume_epoch(&self) -> u64 {
        self.epoch + 1
    }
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
    fn an_empty_state_round_trips() {
        let c = Checkpoint {
            epoch: 0,
            best_val_loss: f32::INFINITY,
            state: Vec::new(),
        };
        assert_eq!(Checkpoint::decode(&c.encode()), Ok(c));
    }

    #[test]
    fn a_nan_metric_survives_the_round_trip_but_never_wins() {
        let c = Checkpoint {
            epoch: 3,
            best_val_loss: f32::NAN,
            state: vec![9],
        };
        let back = Checkpoint::decode(&c.encode()).unwrap();
        assert!(back.best_val_loss.is_nan());
        assert_eq!((back.epoch, back.state.as_slice()), (3, [9].as_slice()));
        // A NaN best would freeze best-by-metric selection; resuming reads it as "no best yet".
        assert_eq!(back.best_or(f32::INFINITY), f32::INFINITY);
        assert_eq!(
            0.5f32.partial_cmp(&back.best_val_loss),
            None,
            "NaN must not look like an improvement"
        );
        assert!(0.5 < back.best_or(f32::INFINITY));
    }

    #[test]
    fn a_finite_metric_is_kept_as_is() {
        let c = Checkpoint {
            epoch: 1,
            best_val_loss: 0.25,
            state: vec![],
        };
        assert_eq!(c.best_or(f32::INFINITY), 0.25);
    }

    #[test]
    fn a_resume_starts_after_the_last_completed_epoch() {
        let c = Checkpoint {
            epoch: 7,
            best_val_loss: 0.1,
            state: vec![],
        };
        assert_eq!(c.resume_epoch(), 8);
    }

    #[test]
    fn a_header_without_its_state_is_still_a_checkpoint() {
        let bytes = Checkpoint {
            epoch: u64::MAX,
            best_val_loss: -0.0,
            state: Vec::new(),
        }
        .encode();
        assert_eq!(bytes.len(), HEADER);
        assert_eq!(Checkpoint::decode(&bytes).unwrap().epoch, u64::MAX);
        // One byte short of a header is not a checkpoint, however well it starts.
        assert_eq!(
            Checkpoint::decode(&bytes[..HEADER - 1]),
            Err(CheckpointError::Invalid)
        );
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
