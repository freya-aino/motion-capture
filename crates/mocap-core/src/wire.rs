//! Binary encoding shared by the socket protocol and Take files (see README.md, "Wire and file formats").
//!
//! Encoding: CBOR (RFC 8949) via serde. It is self-describing, so minor-version fields that a
//! reader does not know are skipped, and the Blender addon can decode it in pure Python without
//! a generated schema. Framing: a 4-byte little-endian length followed by that many bytes.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::io::{Read, Write};

/// Upper bound on one message, so a corrupt length cannot trigger a huge allocation.
pub const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum WireError {
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
    #[error("encode: {0}")]
    Encode(String),
    #[error("decode: {0}")]
    Decode(String),
    #[error("message of {0} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit")]
    TooLarge(usize),
}

pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out).map_err(|e| WireError::Encode(e.to_string()))?;
    Ok(out)
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, WireError> {
    ciborium::from_reader(bytes).map_err(|e| WireError::Decode(e.to_string()))
}

/// Write one length-prefixed message.
pub fn write_message<W: Write, T: Serialize>(w: &mut W, value: &T) -> Result<usize, WireError> {
    let body = encode(value)?;
    write_raw(w, &body)?;
    Ok(body.len() + 4)
}

/// Write an already-encoded body with its length prefix.
pub fn write_raw<W: Write>(w: &mut W, body: &[u8]) -> Result<(), WireError> {
    if body.len() > MAX_MESSAGE_BYTES {
        return Err(WireError::TooLarge(body.len()));
    }
    w.write_all(&(body.len() as u32).to_le_bytes())?;
    w.write_all(body)?;
    Ok(())
}

/// Read one raw message body; `Ok(None)` on a clean end of stream before the length prefix.
pub fn read_raw<R: Read>(r: &mut R) -> Result<Option<Vec<u8>>, WireError> {
    let mut len = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        match r.read(&mut len[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(WireError::Io(std::io::ErrorKind::UnexpectedEof.into()));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_MESSAGE_BYTES {
        return Err(WireError::TooLarge(len));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Some(body))
}

/// Read and decode one message; `Ok(None)` on a clean end of stream.
pub fn read_message<R: Read, T: DeserializeOwned>(r: &mut R) -> Result<Option<T>, WireError> {
    match read_raw(r)? {
        Some(body) => decode(&body).map(Some),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::*;
    use serde::Deserialize;

    fn sample_frame() -> Frame {
        let mut f = Frame::new("s", 3, 0.25);
        let mut subj = Subject::new(7);
        subj.body = Some(BodyObservation {
            skeleton_id: crate::topology::COCO_17.into(),
            space: Space::Image {
                camera_id: "cam0".into(),
                depth_hint: false,
            },
            joints: vec![world_joint(0, Some([1.0, 2.0, 0.0]), None)],
        });
        f.subjects.push(subj);
        f.set_mode(crate::mode::Mode::Live, "small");
        f.set_latency_ms(12.5);
        f
    }

    #[test]
    fn frame_round_trips() {
        let f = sample_frame();
        let back: Frame = decode(&encode(&f).unwrap()).unwrap();
        assert_eq!(back, f);
        assert_eq!(back.mode(), Some(crate::mode::Mode::Live));
        assert_eq!(back.latency_ms(), Some(12.5));
    }

    #[test]
    fn framing_reads_back_in_order_and_ends_cleanly() {
        let mut buf = Vec::new();
        write_message(&mut buf, &1u32).unwrap();
        write_message(&mut buf, &"two").unwrap();
        let mut r = buf.as_slice();
        assert_eq!(read_message::<_, u32>(&mut r).unwrap(), Some(1));
        assert_eq!(
            read_message::<_, String>(&mut r).unwrap().as_deref(),
            Some("two")
        );
        assert!(read_message::<_, u32>(&mut r).unwrap().is_none());
    }

    #[test]
    fn truncated_message_is_an_error() {
        let mut buf = Vec::new();
        write_message(&mut buf, &"hello").unwrap();
        buf.truncate(buf.len() - 1);
        assert!(read_message::<_, String>(&mut buf.as_slice()).is_err());
    }

    #[test]
    fn oversized_length_is_rejected_without_allocating() {
        let buf = (u32::MAX).to_le_bytes();
        assert!(matches!(
            read_raw(&mut buf.as_slice()),
            Err(WireError::TooLarge(_))
        ));
    }

    /// A reader built against an older minor version ignores fields it does not know, and a
    /// newer reader fills defaults for fields an older writer did not send.
    #[test]
    fn minor_versions_are_compatible_both_ways() {
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct Old {
            a: u32,
        }
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct New {
            a: u32,
            #[serde(default)]
            b: Option<String>,
        }
        let new = New {
            a: 1,
            b: Some("x".into()),
        };
        let old: Old = decode(&encode(&new).unwrap()).unwrap();
        assert_eq!(old, Old { a: 1 });
        let new2: New = decode(&encode(&old).unwrap()).unwrap();
        assert_eq!(new2, New { a: 1, b: None });
    }
}
