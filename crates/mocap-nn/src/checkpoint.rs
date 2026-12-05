//! Section framing for checkpoints: several opaque byte blobs in one buffer.
//!
//! The layout is the one `mocap_burn::trainer`'s `save_state` writes, generalised from two
//! sections to `n`: the `u64` little-endian length of every section but the last, then the
//! sections back to back. The last length is implied by what is left, so a two-section buffer
//! is exactly `u64 LE` model length, model record, optimiser record — byte for byte what that
//! trainer already saves and loads.
//!
//! Nothing here interprets a section. Pairing `n` with the sections a caller packed is the
//! caller's contract; [`unpack`] only guarantees that it never reads out of bounds.

use crate::error::NnError;

/// Frames `sections` into one buffer.
pub fn pack(sections: &[&[u8]]) -> Vec<u8> {
    let last = sections.len().saturating_sub(1);
    let total: usize = sections.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(8 * last + total);
    for s in sections.iter().take(last) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    }
    for s in sections {
        out.extend_from_slice(s);
    }
    out
}

/// Splits a buffer written by [`pack`] back into its `n` sections.
///
/// Errors when `bytes` is too short for `n` sections, and never panics: a truncated or foreign
/// buffer is a normal failure, not a bug.
pub fn unpack(bytes: &[u8], n: usize) -> Result<Vec<&[u8]>, NnError> {
    let short = |what: &str| {
        NnError::Checkpoint(format!(
            "{} bytes is too short for {what} of {n} sections",
            bytes.len()
        ))
    };
    if n == 0 {
        return if bytes.is_empty() {
            Ok(Vec::new())
        } else {
            Err(NnError::Checkpoint(format!(
                "{} bytes left over with no sections to unpack",
                bytes.len()
            )))
        };
    }
    let header = 8 * (n - 1);
    if bytes.len() < header {
        return Err(short("the length header"));
    }
    let mut lengths = Vec::with_capacity(n - 1);
    let mut body = 0usize;
    for i in 0..n - 1 {
        let raw = u64::from_le_bytes(
            bytes[i * 8..i * 8 + 8]
                .try_into()
                .expect("an eight byte window"),
        );
        let len = usize::try_from(raw)
            .map_err(|_| NnError::Checkpoint(format!("section {i} length {raw} does not fit")))?;
        body = body
            .checked_add(len)
            .ok_or_else(|| short("the declared section lengths"))?;
        lengths.push(len);
    }
    if header.checked_add(body).is_none_or(|end| end > bytes.len()) {
        return Err(short("the declared section lengths"));
    }
    let mut out = Vec::with_capacity(n);
    let mut at = header;
    for len in lengths {
        out.push(&bytes[at..at + len]);
        at += len;
    }
    out.push(&bytes[at..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_section_round_trips() {
        let a: &[u8] = b"only";
        let packed = pack(&[a]);
        assert_eq!(packed, a);
        assert_eq!(unpack(&packed, 1).expect("one section"), vec![a]);
    }

    #[test]
    fn two_sections_round_trip() {
        let (a, b): (&[u8], &[u8]) = (b"model-record", b"optimiser");
        let packed = pack(&[a, b]);
        assert_eq!(unpack(&packed, 2).expect("two sections"), vec![a, b]);
    }

    #[test]
    fn three_sections_round_trip() {
        let (a, b, c): (&[u8], &[u8], &[u8]) = (b"one", b"", b"three");
        let packed = pack(&[a, b, c]);
        assert_eq!(unpack(&packed, 3).expect("three sections"), vec![a, b, c]);
    }

    #[test]
    fn the_first_length_is_a_little_endian_u64_as_the_trainer_writes_it() {
        let packed = pack(&[&[7u8; 12], &[9u8; 3]]);
        assert_eq!(&packed[..8], &12u64.to_le_bytes());
        assert_eq!(&packed[8..20], &[7u8; 12]);
        assert_eq!(&packed[20..], &[9u8; 3]);
    }

    #[test]
    fn every_truncation_under_twelve_bytes_errors_without_panicking() {
        let sections: [&[u8]; 3] = [&[1u8; 8], &[2u8; 8], &[3u8; 8]];
        for n in [2usize, 3] {
            let packed = pack(&sections[..n]);
            for len in 0..12 {
                assert!(
                    unpack(&packed[..len], n).is_err(),
                    "{len} bytes of a {n} section buffer should not unpack"
                );
            }
        }
    }

    #[test]
    fn a_section_length_beyond_the_buffer_errors() {
        let mut packed = pack(&[b"ab", b"cd"]);
        packed[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(unpack(&packed, 2).is_err());
    }

    #[test]
    fn zero_sections_accepts_only_an_empty_buffer() {
        assert!(unpack(&[], 0).expect("no sections").is_empty());
        assert!(unpack(b"x", 0).is_err());
    }
}
