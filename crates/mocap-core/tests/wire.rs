//! Robustness tests for `src/wire.rs`: a corrupt or truncated stream must produce an error,
//! never a panic. The socket and Take-file readers both feed attacker-adjacent bytes in here.
//!
//! Kept in `tests/` alongside the other new coverage this wave rather than inline.

use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::protocol::{ClientMessage, Command, PROTOCOL_VERSION};
use mocap_core::stream::{
    BodyObservation, FaceObservation, Frame, HandObservation, Hands, LatentVector, Measurement,
    SourceInfo, Space, Subject, Transform, Value, world_joint,
};
use mocap_core::topology;
use mocap_core::wire::{
    MAX_MESSAGE_BYTES, WireError, decode, encode, read_message, read_raw, write_message, write_raw,
};
use std::io::{ErrorKind, Read};

fn sample_frame() -> Frame {
    let mut f = Frame::new("session-truncate", 11, 0.5);
    let mut s = Subject::new(3);
    s.body = Some(BodyObservation {
        skeleton_id: topology::COCO_17.into(),
        space: Space::Image {
            camera_id: "cam0".into(),
            depth_hint: true,
        },
        joints: (0..17)
            .map(|i| {
                world_joint(
                    i,
                    Some([i as f32, 1.0, 0.25]),
                    Some(Quat::from_axis_angle([0.0, 1.0, 0.0], i as f32 * 0.1)),
                )
            })
            .collect(),
    });
    f.subjects.push(s);
    f.set_mode(Mode::Live, "small");
    f.metadata.insert("fps".into(), Value::Int(60));
    f
}

// --------------------------------------------------------------------------------------------
// Truncation
// --------------------------------------------------------------------------------------------

#[test]
fn every_truncation_of_a_valid_encoding_is_a_decode_error() {
    let bytes = encode(&sample_frame()).unwrap();
    assert!(bytes.len() > 64, "fixture should be non-trivial");
    for n in 0..bytes.len() {
        let result = decode::<Frame>(&bytes[..n]);
        assert!(
            result.is_err(),
            "a {n}-byte prefix of a {}-byte frame decoded as a Frame",
            bytes.len()
        );
        assert!(matches!(result, Err(WireError::Decode(_))));
    }
    // The untruncated encoding still decodes.
    assert_eq!(decode::<Frame>(&bytes).unwrap(), sample_frame());
}

#[test]
fn every_truncation_of_a_framed_message_is_an_error_or_a_clean_end() {
    let msg = ClientMessage::Request {
        id: 17,
        command: Command::StartRecording {
            session: 2,
            path: "out.take".into(),
        },
    };
    let mut framed = Vec::new();
    write_message(&mut framed, &msg).unwrap();
    for n in 0..framed.len() {
        let mut r = &framed[..n];
        match read_message::<_, ClientMessage>(&mut r) {
            Ok(None) => assert_eq!(n, 0, "only an empty stream may end cleanly"),
            Ok(Some(_)) => panic!("a {n}-byte prefix decoded as a whole message"),
            Err(_) => {}
        }
    }
}

#[test]
fn a_partial_length_prefix_is_an_unexpected_eof() {
    for n in 1..4usize {
        let buf = [0u8; 4];
        let err = read_raw(&mut &buf[..n]).unwrap_err();
        assert!(
            matches!(&err, WireError::Io(e) if e.kind() == ErrorKind::UnexpectedEof),
            "{n} prefix bytes gave {err:?}"
        );
    }
}

#[test]
fn an_empty_stream_ends_cleanly() {
    assert!(read_raw(&mut [].as_slice()).unwrap().is_none());
    assert!(
        read_message::<_, Frame>(&mut [].as_slice())
            .unwrap()
            .is_none()
    );
}

#[test]
fn a_length_prefix_longer_than_the_body_is_an_error() {
    let mut buf = 100u32.to_le_bytes().to_vec();
    buf.extend_from_slice(&[0u8; 10]);
    assert!(read_raw(&mut buf.as_slice()).is_err());
}

#[test]
fn a_zero_length_message_reads_back_empty_and_fails_to_decode() {
    let mut buf = Vec::new();
    write_raw(&mut buf, &[]).unwrap();
    assert_eq!(buf, 0u32.to_le_bytes());
    assert_eq!(read_raw(&mut buf.as_slice()).unwrap(), Some(vec![]));
    assert!(read_message::<_, Frame>(&mut buf.as_slice()).is_err());
}

#[test]
fn an_oversized_length_prefix_is_rejected_before_allocating() {
    for len in [MAX_MESSAGE_BYTES + 1, u32::MAX as usize] {
        let buf = (len as u32).to_le_bytes();
        assert!(matches!(
            read_raw(&mut buf.as_slice()),
            Err(WireError::TooLarge(n)) if n == len
        ));
    }
    // The limit itself is not rejected by the length check (the body is simply missing here).
    let buf = (MAX_MESSAGE_BYTES as u32).to_le_bytes();
    assert!(!matches!(
        read_raw(&mut buf.as_slice()),
        Err(WireError::TooLarge(_))
    ));
}

// --------------------------------------------------------------------------------------------
// Corruption
// --------------------------------------------------------------------------------------------

/// Deterministic LCG; no proptest, no third-party dependency (house convention).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
}

#[test]
fn corrupt_bytes_never_panic_the_decoder() {
    let good = encode(&sample_frame()).unwrap();
    let mut rng = Lcg(0x5eed_1234_abcd_ef01);
    let mut errors = 0usize;
    for _ in 0..4000 {
        let mut bytes = good.clone();
        // Corrupt one to three bytes.
        let flips = 1 + (rng.next() % 3) as usize;
        for _ in 0..flips {
            let at = (rng.next() as usize) % bytes.len();
            bytes[at] ^= 1u8 << (rng.next() % 8);
        }
        // The only contract is that this returns; a panic fails the test.
        if decode::<Frame>(&bytes).is_err() {
            errors += 1;
        }
    }
    assert!(
        errors > 2000,
        "most single-byte corruptions should be detected, got {errors}/4000"
    );
}

#[test]
fn arbitrary_random_bytes_never_panic_the_decoder() {
    let mut rng = Lcg(0xdead_beef_0000_0001);
    for len in 0..200usize {
        let bytes: Vec<u8> = (0..len).map(|_| (rng.next() & 0xff) as u8).collect();
        let _ = decode::<Frame>(&bytes);
        let _ = decode::<ClientMessage>(&bytes);
        let _ = read_message::<_, Frame>(&mut bytes.as_slice());
    }
}

#[test]
fn a_well_formed_message_of_the_wrong_type_is_a_decode_error() {
    let bytes = encode(&sample_frame()).unwrap();
    assert!(matches!(
        decode::<ClientMessage>(&bytes),
        Err(WireError::Decode(_))
    ));
    let bytes = encode(&"not a frame").unwrap();
    assert!(decode::<Frame>(&bytes).is_err());
}

// --------------------------------------------------------------------------------------------
// Framing
// --------------------------------------------------------------------------------------------

#[test]
fn write_message_reports_the_framed_length() {
    let msg = ClientMessage::Hello {
        protocol: PROTOCOL_VERSION,
        client: "framing".into(),
    };
    let body = encode(&msg).unwrap();
    let mut buf = Vec::new();
    let n = write_message(&mut buf, &msg).unwrap();
    assert_eq!(n, body.len() + 4, "the 4-byte prefix counts");
    assert_eq!(n, buf.len());
    assert_eq!(&buf[..4], &(body.len() as u32).to_le_bytes());
    assert_eq!(&buf[4..], &body[..]);
}

#[test]
fn many_messages_read_back_in_order() {
    let msgs: Vec<ClientMessage> = (0..32)
        .map(|id| ClientMessage::Request {
            id,
            command: Command::CloseSession { session: id * 2 },
        })
        .collect();
    let mut buf = Vec::new();
    for m in &msgs {
        write_message(&mut buf, m).unwrap();
    }
    let mut r = buf.as_slice();
    for want in &msgs {
        assert_eq!(
            read_message::<_, ClientMessage>(&mut r).unwrap().as_ref(),
            Some(want)
        );
    }
    assert!(
        read_message::<_, ClientMessage>(&mut r).unwrap().is_none(),
        "the stream must end cleanly after the last message"
    );
}

/// A socket hands over the length prefix in pieces and may report `Interrupted`;
/// `read_raw` has an explicit loop for both.
struct Dribble {
    data: Vec<u8>,
    at: usize,
    interrupt_next: bool,
}

impl Read for Dribble {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.interrupt_next {
            self.interrupt_next = false;
            return Err(std::io::Error::from(ErrorKind::Interrupted));
        }
        self.interrupt_next = true;
        if self.at >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        buf[0] = self.data[self.at];
        self.at += 1;
        Ok(1)
    }
}

#[test]
fn a_dribbling_interrupting_reader_still_yields_whole_messages() {
    let msg = ClientMessage::Request {
        id: 5,
        command: Command::Shutdown,
    };
    let mut framed = Vec::new();
    write_message(&mut framed, &msg).unwrap();
    let mut r = Dribble {
        data: framed,
        at: 0,
        interrupt_next: true,
    };
    assert_eq!(
        read_message::<_, ClientMessage>(&mut r).unwrap(),
        Some(msg),
        "a one-byte-at-a-time reader that signals EINTR must still work"
    );
    assert!(read_message::<_, ClientMessage>(&mut r).unwrap().is_none());
}

#[test]
fn a_stream_that_ends_mid_length_prefix_is_an_error_not_a_clean_end() {
    // The reader gets two bytes and then EOF: that is a truncated frame, not an empty stream.
    let mut r = Dribble {
        data: vec![0xff, 0xff],
        at: 0,
        interrupt_next: false,
    };
    assert!(matches!(
        read_raw(&mut r),
        Err(WireError::Io(e)) if e.kind() == ErrorKind::UnexpectedEof
    ));
}

#[test]
fn encoding_is_byte_stable_for_the_same_value() {
    // Take files and the socket must not depend on encoder nondeterminism.
    let a = encode(&sample_frame()).unwrap();
    let b = encode(&sample_frame()).unwrap();
    assert_eq!(a, b);
}

// --------------------------------------------------------------------------------------------
// The cost of the encoding (README.md, "The encoding is CBOR")
// --------------------------------------------------------------------------------------------

/// The frame the encoding's cost is quoted against: one subject, a full canonical body with a
/// position and a rotation per joint, both hands, the 52 ARKit weights with head pose and gaze,
/// a 32-wide style latent, and the metadata a Live session actually sets.
///
/// It is deliberately the *expensive* realistic case — a full face plus two hands is the shape
/// the Blender addon bakes — so the figure below is an upper bound on a live frame, not a
/// best case. The values are fixed, not random, so the byte count is reproducible.
fn reference_frame() -> Frame {
    let mut f = Frame::new("session-reference", 600, 10.0);
    f.quality = 0.9;
    let mut s = Subject::new(1);
    let body = topology::topology(topology::CANONICAL_BODY).unwrap();
    s.body = Some(BodyObservation {
        skeleton_id: topology::CANONICAL_BODY.into(),
        space: Space::World,
        joints: (0..body.len() as u16)
            .map(|i| {
                world_joint(
                    i,
                    Some([i as f32 * 0.01, 1.0 + i as f32 * 0.02, -0.25]),
                    Some(Quat::from_axis_angle([0.0, 1.0, 0.0], i as f32 * 0.01)),
                )
            })
            .collect(),
    });
    s.face = Some(FaceObservation {
        landmark_set: None,
        space: Space::World,
        landmarks: vec![],
        blendshape_set: Some(topology::ARKIT_52.into()),
        blendshapes: Some(
            (0..52)
                .map(|i| Measurement {
                    value: i as f32 / 64.0,
                    confidence: 0.9,
                    covariance: None,
                })
                .collect(),
        ),
        head_pose: Some(Measurement::certain(Transform {
            position: [0.0, 1.625, 0.0],
            rotation: Quat::IDENTITY.0,
        })),
        gaze: Some(Measurement::certain([0.0, 0.0, 1.0])),
    });
    let hand = |side: f32| {
        Some(HandObservation {
            space: Space::World,
            joints: (0..21)
                .map(|i| world_joint(i, Some([side * 0.2, 1.0, i as f32 * 0.01]), None))
                .collect(),
        })
    };
    s.hands = Hands {
        left: hand(-1.0),
        right: hand(1.0),
    };
    s.latents = vec![LatentVector {
        name: "style".into(),
        model_id: "vqvae-v1".into(),
        values: (0..32).map(|i| i as f32 / 32.0).collect(),
    }];
    s.root = Some(Measurement::certain(Transform {
        position: [0.0, 0.0, 0.0],
        rotation: Quat::IDENTITY.0,
    }));
    f.subjects.push(s);
    f.sources = vec![SourceInfo {
        source_id: "feed-a".into(),
        camera_id: Some("cam0".into()),
    }];
    f.set_mode(Mode::Live, "small");
    f.set_latency_ms(14.0);
    f.metadata.insert("fps".into(), Value::Int(60));
    f
}

/// The reference frame's size and round-trip cost, recorded so that reopening the encoding
/// choice (README.md, "The encoding is CBOR") starts from a measurement.
///
/// No wall-clock bound is asserted — a duration assertion tests the machine this runs on. The
/// timings are printed (`cargo test -p mocap-core -- --nocapture encoding_cost`); what is
/// asserted is the byte count, which is a property of the encoding and the fixture alone.
#[test]
fn encoding_cost_of_the_reference_frame_is_recorded() {
    let f = reference_frame();
    assert_eq!(
        mocap_core::validate::validate_frame(&f, None),
        Ok(()),
        "the figure is only meaningful for a frame the stream would accept"
    );
    let bytes = encode(&f).unwrap();

    // The measured size of this fixture. If it moves, the schema moved: re-measure, update the
    // SPEC's figure, and say why in the same change.
    assert_eq!(bytes.len(), 10_399, "reference frame size in CBOR bytes");
    assert_eq!(
        write_message(&mut Vec::new(), &f).unwrap(),
        bytes.len() + 4,
        "framing adds the 4-byte length prefix and nothing else"
    );

    const ROUNDS: u32 = 200;
    let t = std::time::Instant::now();
    for _ in 0..ROUNDS {
        std::hint::black_box(encode(&std::hint::black_box(&f)).unwrap());
    }
    let encode_us = t.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
    let t = std::time::Instant::now();
    for _ in 0..ROUNDS {
        let back: Frame = decode(std::hint::black_box(&bytes)).unwrap();
        std::hint::black_box(back);
    }
    let decode_us = t.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;

    let joints = f.subjects[0].body.as_ref().unwrap().joints.len() + 42;
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "reference frame: {} bytes ({} framed), {joints} joints + 52 blendshapes + a 32-wide \
         latent; encode {encode_us:.1} us, decode {decode_us:.1} us (mean of {ROUNDS}, \
         {profile} build)",
        bytes.len(),
        bytes.len() + 4,
    );

    // A decode really did reconstruct the frame, so the timing is not measuring a short circuit.
    assert_eq!(decode::<Frame>(&bytes).unwrap(), f);
}
