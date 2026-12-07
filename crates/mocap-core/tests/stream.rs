//! Direct tests for `src/stream.rs`, the Perception Stream contract (crates/mocap-core/README.md).
//!
//! These live in `tests/` rather than inline (the house convention) on purpose: `src/stream.rs`
//! is frozen read-only for other workstreams this wave, so its coverage is added from outside.

use mocap_core::calibration::{Calibration, CameraCalibration, Pinhole};
use mocap_core::math::Quat;
use mocap_core::mode::Mode;
use mocap_core::protocol::{ClientMessage, Event};
use mocap_core::stream::{
    BodyObservation, ClassDistribution, FaceObservation, Frame, HandObservation, Hands,
    JointMeasurement, LatentVector, Measurement, SourceInfo, Space, Subject, Transform, Value,
    compatible, keys, world_joint,
};
use mocap_core::topology;
use mocap_core::wire::{decode, encode};
use std::collections::BTreeMap;

// --------------------------------------------------------------------------------------------
// Version compatibility: this is what decides whether a client may talk to the daemon.
// --------------------------------------------------------------------------------------------

#[test]
fn schema_version_is_zero_two() {
    assert_eq!(mocap_core::stream::SCHEMA_VERSION, (0, 2));
}

#[test]
fn compatibility_depends_only_on_the_major_version() {
    let ours = (0, 2);
    // Equal versions.
    assert!(compatible(ours, (0, 2)));
    // A newer minor from the far side: additive fields the reader ignores.
    assert!(compatible(ours, (0, 3)));
    assert!(compatible(ours, (0, u16::MAX)));
    // An older minor from the far side: the reader fills `#[serde(default)]` tails.
    assert!(compatible(ours, (0, 1)));
    assert!(compatible(ours, (0, 0)));
    // A different major is refused in both directions.
    assert!(!compatible(ours, (1, 2)));
    assert!(!compatible((1, 2), ours));
    assert!(!compatible(ours, (u16::MAX, 2)));
}

#[test]
fn compatibility_is_symmetric_and_reflexive() {
    let versions = [(0, 0), (0, 2), (0, 9), (1, 0), (1, 7), (2, 0)];
    for a in versions {
        assert!(compatible(a, a), "{a:?} must accept itself");
        for b in versions {
            assert_eq!(
                compatible(a, b),
                compatible(b, a),
                "compatibility of {a:?}/{b:?} must not depend on direction"
            );
            assert_eq!(compatible(a, b), a.0 == b.0);
        }
    }
}

// --------------------------------------------------------------------------------------------
// Constructors and accessors
// --------------------------------------------------------------------------------------------

#[test]
fn frame_new_starts_empty_at_full_quality() {
    let f = Frame::new("sess", 9, 0.375);
    assert_eq!(f.session_id, "sess");
    assert_eq!(f.frame_index, 9);
    assert_eq!(f.timestamp, 0.375);
    assert_eq!(f.quality, 1.0);
    assert!(f.subjects.is_empty());
    assert!(f.sources.is_empty());
    assert!(f.metadata.is_empty());
    // No mode or latency until a producer records one.
    assert_eq!(f.mode(), None);
    assert_eq!(f.latency_ms(), None);
}

#[test]
fn subject_new_has_no_observations() {
    let s = Subject::new(11);
    assert_eq!(s.track_id, 11);
    assert!(s.body.is_none());
    assert!(s.face.is_none());
    assert_eq!(s.hands, Hands::default());
    assert!(s.hands.left.is_none() && s.hands.right.is_none());
    assert!(s.latents.is_empty());
    assert!(s.classes.is_empty());
    assert!(s.root.is_none());
}

#[test]
fn measurement_certain_is_full_confidence_without_covariance() {
    let m = Measurement::certain([1.0f32, 2.0, 3.0]);
    assert_eq!(m.value, [1.0, 2.0, 3.0]);
    assert_eq!(m.confidence, 1.0);
    assert_eq!(m.covariance, None);
}

#[test]
fn world_joint_is_full_confidence_and_passes_rotation_through() {
    let q = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5);
    let j = world_joint(4, Some([0.0, 1.0, 2.0]), Some(q));
    assert_eq!(j.joint_id, 4);
    assert_eq!(j.position, Some([0.0, 1.0, 2.0]));
    assert_eq!(j.rotation, Some(q.0));
    assert_eq!(j.confidence, 1.0);
    assert_eq!(j.covariance, None);

    // Absent data stays absent; it is never zero-filled (SPEC: "Conventions").
    let empty = world_joint(0, None, None);
    assert_eq!(empty.position, None);
    assert_eq!(empty.rotation, None);
}

#[test]
fn set_mode_records_mode_and_tier_and_mode_reads_it_back() {
    let mut f = Frame::new("s", 0, 0.0);
    f.set_mode(Mode::Transfer, "large");
    assert_eq!(f.mode(), Some(Mode::Transfer));
    assert_eq!(f.metadata[keys::MODE], Value::Text("transfer".into()));
    assert_eq!(f.metadata[keys::TIER], Value::Text("large".into()));

    f.set_mode(Mode::Live, "small");
    assert_eq!(f.mode(), Some(Mode::Live));
    assert_eq!(f.metadata[keys::TIER], Value::Text("small".into()));
}

#[test]
fn mode_is_none_for_an_unknown_or_wrongly_typed_mode_key() {
    let mut f = Frame::new("s", 0, 0.0);
    f.metadata
        .insert(keys::MODE.into(), Value::Text("teleport".into()));
    assert_eq!(f.mode(), None, "an unknown mode name must not be guessed");
    f.metadata.insert(keys::MODE.into(), Value::Int(1));
    assert_eq!(f.mode(), None, "a non-text mode must not be coerced");
}

#[test]
fn latency_accepts_both_numeric_metadata_shapes() {
    let mut f = Frame::new("s", 0, 0.0);
    f.set_latency_ms(12.5);
    assert_eq!(f.latency_ms(), Some(12.5));
    assert_eq!(f.metadata[keys::LATENCY_MS], Value::Float(12.5));

    // A producer that wrote an integer is still readable.
    f.metadata.insert(keys::LATENCY_MS.into(), Value::Int(8));
    assert_eq!(f.latency_ms(), Some(8.0));
    // Anything else is not coerced.
    f.metadata
        .insert(keys::LATENCY_MS.into(), Value::Text("8".into()));
    assert_eq!(f.latency_ms(), None);
}

#[test]
fn subject_lookup_finds_by_track_id_and_misses_cleanly() {
    let mut f = Frame::new("s", 0, 0.0);
    f.subjects.push(Subject::new(1));
    f.subjects.push(Subject::new(4));
    assert_eq!(f.subject(1).map(|s| s.track_id), Some(1));
    assert_eq!(f.subject(4).map(|s| s.track_id), Some(4));
    assert!(f.subject(2).is_none());
    assert!(Frame::new("s", 0, 0.0).subject(1).is_none());
}

#[test]
fn well_known_metadata_keys_are_stable_strings() {
    // These names appear in Take files and in the Blender addon's pure-Python decoder;
    // renaming one is a wire break.
    assert_eq!(keys::MODE, "mode");
    assert_eq!(keys::TIER, "tier");
    assert_eq!(keys::LATENCY_MS, "latency_ms");
    assert_eq!(keys::FPS, "fps");
    assert_eq!(keys::LADDER_STEP, "ladder_step");
}

#[test]
fn value_accessors_only_read_their_own_shapes() {
    assert_eq!(Value::Float(0.5).as_f64(), Some(0.5));
    assert_eq!(Value::Int(-3).as_f64(), Some(-3.0));
    assert_eq!(Value::Bool(true).as_f64(), None);
    assert_eq!(Value::Text("1".into()).as_f64(), None);
    assert_eq!(Value::List(vec![]).as_f64(), None);

    assert_eq!(Value::Text("hi".into()).as_str(), Some("hi"));
    assert_eq!(Value::Int(1).as_str(), None);
    assert_eq!(Value::Map(BTreeMap::new()).as_str(), None);
}

#[test]
fn transform_and_rigid_convert_both_ways() {
    let t = Transform {
        position: [1.0, 2.0, 3.0],
        rotation: Quat::from_axis_angle([0.0, 0.0, 1.0], 0.75).0,
    };
    let rigid = mocap_core::math::Rigid::from(&t);
    let back: Transform = rigid.into();
    assert_eq!(back, t);
    assert!(mocap_core::math::distance(rigid.translation, t.position) < 1e-5);
    assert!(Quat(t.rotation).angle_to(rigid.rotation) < 1e-3);
}

// --------------------------------------------------------------------------------------------
// Serde round trips with every observation kind populated
// --------------------------------------------------------------------------------------------

/// A frame exercising every field of every stream type.
fn full_frame() -> Frame {
    let mut f = Frame::new("session-1", 42, 1.5);
    f.quality = 0.75;

    let mut s = Subject::new(7);
    s.body = Some(BodyObservation {
        skeleton_id: topology::COCO_17.into(),
        space: Space::World,
        joints: vec![
            world_joint(
                0,
                Some([0.5, 1.25, -0.75]),
                Some(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.25)),
            ),
            JointMeasurement {
                joint_id: 1,
                position: None,
                rotation: None,
                confidence: 0.5,
                covariance: Some(vec![0.25, 0.5, 0.75]),
            },
        ],
    });
    s.face = Some(FaceObservation {
        landmark_set: Some(topology::FACE_68.into()),
        space: Space::Image {
            camera_id: "cam0".into(),
            depth_hint: true,
        },
        landmarks: vec![world_joint(3, Some([120.0, 80.0, 2.5]), None)],
        blendshape_set: Some(topology::ARKIT_52.into()),
        blendshapes: Some(
            (0..52)
                .map(|i| Measurement {
                    value: i as f32 / 64.0,
                    confidence: 0.875,
                    covariance: None,
                })
                .collect(),
        ),
        head_pose: Some(Measurement::certain(Transform {
            position: [0.0, 1.625, 0.0],
            rotation: Quat::IDENTITY.0,
        })),
        gaze: Some(Measurement {
            value: [0.0, 0.0, 1.0],
            confidence: 0.5,
            covariance: Some(vec![0.125; 9]),
        }),
    });
    s.hands = Hands {
        left: Some(HandObservation {
            space: Space::World,
            joints: vec![world_joint(0, Some([-0.25, 1.0, 0.0]), None)],
        }),
        right: Some(HandObservation {
            space: Space::Image {
                camera_id: "cam1".into(),
                depth_hint: false,
            },
            joints: vec![world_joint(20, Some([10.0, 20.0, 0.0]), None)],
        }),
    };
    s.latents = vec![
        LatentVector {
            name: "face_vae".into(),
            model_id: "vae-v3".into(),
            values: vec![0.5, -0.25, 0.125],
        },
        LatentVector {
            name: "body_vae".into(),
            model_id: "vae-v1".into(),
            values: vec![],
        },
    ];
    s.classes = vec![ClassDistribution {
        name: "expression".into(),
        labels: vec!["neutral".into(), "smile".into()],
        probs: vec![0.25, 0.75],
    }];
    s.root = Some(Measurement {
        value: Transform {
            position: [1.0, 0.0, -2.0],
            rotation: Quat::from_axis_angle([0.0, 1.0, 0.0], 1.5).0,
        },
        confidence: 0.625,
        covariance: None,
    });
    f.subjects.push(s);
    // A second subject, with nothing at all, to pin the all-absent case too.
    f.subjects.push(Subject::new(8));

    f.sources = vec![
        SourceInfo {
            source_id: "feed-a".into(),
            camera_id: Some("cam0".into()),
        },
        SourceInfo {
            source_id: "recorded".into(),
            camera_id: None,
        },
    ];

    f.set_mode(Mode::Live, "small");
    f.set_latency_ms(12.5);
    f.metadata.insert(keys::FPS.into(), Value::Int(60));
    f.metadata.insert(keys::LADDER_STEP.into(), Value::Int(2));
    f.metadata.insert("flag".into(), Value::Bool(true));
    f.metadata.insert(
        "tags".into(),
        Value::List(vec![Value::Text("indoor".into()), Value::Float(0.5)]),
    );
    f.metadata.insert(
        "nested".into(),
        Value::Map(BTreeMap::from([
            ("k".to_string(), Value::Float(0.25)),
            ("deep".to_string(), Value::List(vec![Value::Bool(false)])),
        ])),
    );
    f
}

#[test]
fn a_fully_populated_frame_survives_a_cbor_round_trip() {
    let f = full_frame();
    let back: Frame = decode(&encode(&f).unwrap()).unwrap();
    assert_eq!(back, f);
    assert_eq!(back.mode(), Some(Mode::Live));
    assert_eq!(back.latency_ms(), Some(12.5));
    assert_eq!(back.subject(7).unwrap().latents.len(), 2);
}

#[test]
fn a_fully_populated_frame_survives_a_json_round_trip() {
    let f = full_frame();
    let text = serde_json::to_string(&f).unwrap();
    let back: Frame = serde_json::from_str(&text).unwrap();
    assert_eq!(back, f);
}

#[test]
fn space_is_tagged_in_snake_case_on_the_wire() {
    assert_eq!(serde_json::to_string(&Space::World).unwrap(), "\"world\"");
    assert_eq!(Space::default(), Space::World);
    let image = Space::Image {
        camera_id: "cam0".into(),
        depth_hint: true,
    };
    let text = serde_json::to_string(&image).unwrap();
    assert_eq!(
        text, r#"{"image":{"camera_id":"cam0","depth_hint":true}}"#,
        "the image-space tag is part of the wire format"
    );
    assert_eq!(serde_json::from_str::<Space>(&text).unwrap(), image);
}

#[test]
fn metadata_values_keep_their_variant_through_both_encodings() {
    // `Value` is `#[serde(untagged)]`, so the variant is inferred from the encoded shape.
    let values = [
        Value::Bool(false),
        Value::Int(0),
        Value::Int(-9_007_199_254_740_993),
        Value::Int(i64::MAX),
        Value::Float(0.5),
        Value::Float(-1.0e10),
        Value::Text(String::new()),
        Value::Text("unicode: \u{1f3a5}".into()),
        Value::List(vec![Value::Int(1), Value::List(vec![])]),
        Value::Map(BTreeMap::from([("a".to_string(), Value::Bool(true))])),
    ];
    for v in values {
        let cbor: Value = decode(&encode(&v).unwrap()).unwrap();
        assert_eq!(cbor, v, "cbor round trip of {v:?}");
        let json: Value = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!(json, v, "json round trip of {v:?}");
    }
}

// --------------------------------------------------------------------------------------------
// `#[serde(default)]` tails: this is what lets a newer writer talk to an older reader.
// --------------------------------------------------------------------------------------------

#[test]
fn a_frame_without_its_default_tail_fields_decodes_to_the_documented_defaults() {
    let json = r#"{
        "session_id": "s",
        "frame_index": 3,
        "timestamp": 0.25,
        "quality": 1.0,
        "subjects": []
    }"#;
    let f: Frame = serde_json::from_str(json).unwrap();
    assert_eq!(f.session_id, "s");
    assert_eq!(f.frame_index, 3);
    assert_eq!(f.timestamp, 0.25);
    assert!(f.sources.is_empty(), "sources defaults to empty");
    assert!(f.metadata.is_empty(), "metadata defaults to empty");
    assert_eq!(f.mode(), None);
}

#[test]
fn a_subject_without_its_default_tail_fields_decodes_to_the_documented_defaults() {
    // `hands`, `latents`, `classes` and `root` carry `#[serde(default)]`.
    let s: Subject =
        serde_json::from_str(r#"{"track_id": 2, "body": null, "face": null}"#).unwrap();
    assert_eq!(s, Subject::new(2));
    assert_eq!(s.hands, Hands::default());
    assert!(s.latents.is_empty() && s.classes.is_empty());
    assert!(s.root.is_none());
}

#[test]
fn observations_without_their_default_tail_fields_decode_to_the_documented_defaults() {
    let b: BodyObservation =
        serde_json::from_str(r#"{"skeleton_id": "coco17", "joints": []}"#).unwrap();
    assert_eq!(b.space, Space::World, "space defaults to fused world 3D");

    let h: HandObservation = serde_json::from_str(r#"{"joints": []}"#).unwrap();
    assert_eq!(h.space, Space::World);

    // Every field of `FaceObservation` has a default.
    let face: FaceObservation = serde_json::from_str("{}").unwrap();
    assert_eq!(face.landmark_set, None);
    assert_eq!(face.space, Space::World);
    assert!(face.landmarks.is_empty());
    assert_eq!(face.blendshape_set, None);
    assert_eq!(face.blendshapes, None);
    assert_eq!(face.head_pose, None);
    assert_eq!(face.gaze, None);

    let src: SourceInfo = serde_json::from_str(r#"{"source_id": "a"}"#).unwrap();
    assert_eq!(src.camera_id, None, "camera_id defaults to absent");

    let m: Measurement<f32> = serde_json::from_str(r#"{"value": 0.5, "confidence": 1.0}"#).unwrap();
    assert_eq!(m, Measurement::certain(0.5));

    let j: JointMeasurement = serde_json::from_str(
        r#"{"joint_id": 0, "position": null, "rotation": null, "confidence": 1.0}"#,
    )
    .unwrap();
    assert_eq!(j.covariance, None, "covariance defaults to absent");
}

/// Relevant to other-language producers (the Blender addon encodes CBOR by hand): serde's
/// derive treats *any* missing `Option` field as `None`, so these may be omitted even though
/// they carry no explicit `#[serde(default)]`.
#[test]
fn omitted_option_fields_decode_as_none_even_without_serde_default() {
    // `Subject::body` / `Subject::face` have no `#[serde(default)]` but may still be omitted.
    let s: Subject = serde_json::from_str(r#"{"track_id": 2}"#).unwrap();
    assert_eq!(s, Subject::new(2));
    // `JointMeasurement::position` / `rotation` likewise.
    let j: JointMeasurement =
        serde_json::from_str(r#"{"joint_id": 0, "confidence": 1.0}"#).unwrap();
    assert_eq!(j, world_joint(0, None, None));
    // `Hands` has no per-field default either.
    assert_eq!(
        serde_json::from_str::<Hands>("{}").unwrap(),
        Hands::default()
    );
    // The same holds for the CBOR path.
    let s: Subject = decode(&encode(&serde_json::json!({"track_id": 5})).unwrap()).unwrap();
    assert_eq!(s, Subject::new(5));
}

/// An older reader must ignore fields a newer (minor-bumped) writer added.
#[test]
fn unknown_fields_from_a_newer_minor_writer_are_ignored() {
    let json = r#"{
        "session_id": "s",
        "frame_index": 1,
        "timestamp": 0.5,
        "quality": 1.0,
        "subjects": [],
        "sources": [],
        "metadata": {},
        "scene_lighting": {"lux": 300},
        "future_field": [1, 2, 3]
    }"#;
    let f: Frame = serde_json::from_str(json).unwrap();
    assert_eq!(f, Frame::new("s", 1, 0.5));
}

// --------------------------------------------------------------------------------------------
// Calibration is referenced, not embedded (README.md, "Calibration is referenced, not embedded")
// --------------------------------------------------------------------------------------------

fn session_calibration() -> Calibration {
    Calibration {
        cameras: vec![
            CameraCalibration {
                camera_id: "cam0".into(),
                world_from_camera: Transform {
                    position: [0.0, 1.3, 4.0],
                    rotation: Quat::from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::PI).0,
                },
                pinhole: Some(Pinhole {
                    fx: 1000.0,
                    fy: 1000.0,
                    cx: 960.0,
                    cy: 540.0,
                    width: 1920,
                    height: 1080,
                }),
            },
            CameraCalibration {
                camera_id: "cam1".into(),
                world_from_camera: Transform {
                    position: [2.0, 1.3, 0.0],
                    rotation: Quat::IDENTITY.0,
                },
                pinhole: None,
            },
        ],
    }
}

/// Every object in `value`, as its set of keys.
fn object_shapes(value: &serde_json::Value, out: &mut Vec<std::collections::BTreeSet<String>>) {
    match value {
        serde_json::Value::Object(map) => {
            out.push(map.keys().cloned().collect());
            for v in map.values() {
                object_shapes(v, out);
            }
        }
        serde_json::Value::Array(items) => {
            for v in items {
                object_shapes(v, out);
            }
        }
        _ => {}
    }
}

fn shape_of<T: serde::Serialize>(value: &T) -> std::collections::BTreeSet<String> {
    match serde_json::to_value(value).unwrap() {
        serde_json::Value::Object(map) => map.keys().cloned().collect(),
        other => panic!("expected an object, got {other}"),
    }
}

/// The invariant, asserted against the real types rather than a restatement of the rule: the
/// frame references cameras by *name*, and nothing anywhere in a frame — including inside a
/// `PushFrame`/`Event::Frame` on the wire — has the shape of a calibration payload.
///
/// The check is on object *shape*, not on individual key names, because `camera_id` legitimately
/// appears in a frame (it is the reference) and `position`/`rotation` are `Transform`'s keys on
/// both sides. A field added to `Pinhole` or `CameraCalibration` later is covered without
/// touching this test, since the shapes are read off the types.
#[test]
fn no_calibration_payload_rides_in_a_frame() {
    let calibration = session_calibration();
    let forbidden = [
        shape_of(&calibration),
        shape_of(&calibration.cameras[0]),
        shape_of(calibration.cameras[0].pinhole.as_ref().unwrap()),
    ];
    assert!(
        forbidden.iter().all(|s| !s.is_empty()),
        "the shapes must be read off real values"
    );

    // Positive control: the walk does find these shapes when a calibration really is present,
    // so a pass over a frame is an absence and not a blind spot.
    let mut shapes = Vec::new();
    object_shapes(
        &serde_json::to_value(ClientMessage::PushCalibration {
            session: 1,
            calibration: calibration.clone(),
        })
        .unwrap(),
        &mut shapes,
    );
    for bad in &forbidden {
        assert!(
            shapes.iter().any(|shape| bad.is_subset(shape)),
            "the walk missed {bad:?} in a message that carries a calibration"
        );
    }

    let frame = full_frame();
    for message in [
        serde_json::to_value(&frame).unwrap(),
        serde_json::to_value(ClientMessage::PushFrame {
            session: 1,
            frame: frame.clone(),
        })
        .unwrap(),
        serde_json::to_value(Event::Frame {
            session: 1,
            frame: frame.clone(),
        })
        .unwrap(),
    ] {
        let mut shapes = Vec::new();
        object_shapes(&message, &mut shapes);
        for shape in &shapes {
            for bad in &forbidden {
                assert!(
                    !bad.is_subset(shape),
                    "an object in a frame carries the calibration fields {bad:?}"
                );
            }
        }
    }
}

/// The reference resolves out of band: the names a frame carries are keys into the session's
/// `Calibration`, which arrives by `PushCalibration` (or a Take header) and not with the frame.
#[test]
fn a_frames_camera_names_resolve_against_the_session_calibration() {
    let frame = full_frame();
    let ids = frame.camera_ids();
    assert_eq!(
        ids.iter().map(String::as_str).collect::<Vec<_>>(),
        ["cam0", "cam1"],
        "from the sources and from every Space::Image observation"
    );

    // Without the out-of-band push there is no geometry to be had, and that is not an error in
    // the frame: a frame alone is complete, it is just not interpretable in metres.
    for id in &ids {
        assert!(Calibration::default().camera(id).is_none());
    }
    let calibration = session_calibration();
    for id in &ids {
        assert_eq!(calibration.camera(id).unwrap().camera_id, *id);
    }
    assert!(
        calibration.camera("cam-not-pushed").is_none(),
        "resolution misses cleanly; the frame cannot supply the missing camera"
    );

    // And the calibration travels as its own message, carrying no frame.
    let push = ClientMessage::PushCalibration {
        session: 1,
        calibration: calibration.clone(),
    };
    let back: ClientMessage = decode(&encode(&push).unwrap()).unwrap();
    assert_eq!(back, push);
}

/// A world-space frame references no camera at all, so the rule costs nothing when extraction
/// has already fused: `camera_ids` is empty and the frame still validates.
#[test]
fn a_fused_frame_references_no_camera() {
    let mut f = Frame::new("fused", 0, 1.0);
    let mut s = Subject::new(1);
    s.body = Some(BodyObservation {
        skeleton_id: topology::CANONICAL_BODY.into(),
        space: Space::World,
        joints: vec![world_joint(0, Some([0.0, 1.0, 0.0]), None)],
    });
    f.subjects.push(s);
    f.sources = vec![SourceInfo {
        source_id: "fusion".into(),
        camera_id: None,
    }];
    assert!(f.camera_ids().is_empty());
    assert_eq!(mocap_core::validate::validate_frame(&f, None), Ok(()));
}
