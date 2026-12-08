//! Coverage for `src/validate.rs` across its `ValidationError` variants. Every future
//! extraction stage has to satisfy these checks, so each variant is pinned to the input that
//! produces it.
//!
//! Kept in `tests/` alongside the other new coverage this wave rather than inline.

use mocap_core::math::Quat;
use mocap_core::stream::{
    BodyObservation, ClassDistribution, FaceObservation, Frame, HandObservation, JointMeasurement,
    LatentVector, MAX_LATENT_VALUES_PER_SUBJECT, Measurement, Space, Subject, Transform,
    world_joint,
};
use mocap_core::topology::{ARKIT_52, CANONICAL_BODY, COCO_17, FACE_68, HAND_21};
use mocap_core::validate::{StreamValidator, ValidationError, validate_frame};

// --------------------------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------------------------

fn good_joint() -> JointMeasurement {
    world_joint(0, Some([0.0, 1.0, 2.0]), Some(Quat::IDENTITY))
}

fn frame_with_subject(s: Subject) -> Frame {
    let mut f = Frame::new("s", 0, 1.0);
    f.subjects.push(s);
    f
}

fn body_frame(joints: Vec<JointMeasurement>, space: Space) -> Frame {
    let mut s = Subject::new(1);
    s.body = Some(BodyObservation {
        skeleton_id: COCO_17.into(),
        space,
        joints,
    });
    frame_with_subject(s)
}

fn face_frame(face: FaceObservation) -> Frame {
    let mut s = Subject::new(1);
    s.face = Some(face);
    frame_with_subject(s)
}

fn blank_face() -> FaceObservation {
    FaceObservation {
        landmark_set: None,
        space: Space::World,
        landmarks: vec![],
        blendshape_set: None,
        blendshapes: None,
        head_pose: None,
        gaze: None,
    }
}

fn err(f: &Frame) -> ValidationError {
    validate_frame(f, None).expect_err("expected a validation error")
}

// --------------------------------------------------------------------------------------------
// Happy paths
// --------------------------------------------------------------------------------------------

#[test]
fn an_empty_frame_is_valid() {
    assert_eq!(validate_frame(&Frame::new("s", 0, 0.0), None), Ok(()));
}

#[test]
fn a_fully_populated_subject_is_valid() {
    let mut s = Subject::new(1);
    s.body = Some(BodyObservation {
        skeleton_id: CANONICAL_BODY.into(),
        space: Space::World,
        joints: (0..55)
            .map(|i| world_joint(i, Some([0.0, 1.0, 0.0]), Some(Quat::IDENTITY)))
            .collect(),
    });
    s.face = Some(FaceObservation {
        landmark_set: Some(FACE_68.into()),
        space: Space::World,
        landmarks: (0..68)
            .map(|i| world_joint(i, Some([0.0, 1.6, 0.1]), None))
            .collect(),
        blendshape_set: Some(ARKIT_52.into()),
        blendshapes: Some(vec![Measurement::certain(0.5); 52]),
        head_pose: Some(Measurement::certain(Transform {
            position: [0.0, 1.6, 0.0],
            rotation: Quat::IDENTITY.0,
        })),
        gaze: Some(Measurement::certain([0.0, 0.0, 1.0])),
    });
    s.hands.left = Some(HandObservation {
        space: Space::World,
        joints: (0..21)
            .map(|i| world_joint(i, Some([0.0, 1.0, 0.0]), None))
            .collect(),
    });
    s.hands.right = s.hands.left.clone();
    s.latents.push(LatentVector {
        name: "vae".into(),
        model_id: "m".into(),
        values: vec![0.5, -1.5, 1e9],
    });
    s.classes.push(ClassDistribution {
        name: "expr".into(),
        labels: vec!["a".into(), "b".into(), "c".into()],
        probs: vec![0.2, 0.3, 0.5],
    });
    s.root = Some(Measurement::certain(Transform {
        position: [0.0, 0.0, 0.0],
        rotation: Quat::from_axis_angle([0.0, 1.0, 0.0], 0.75).0,
    }));
    assert_eq!(validate_frame(&frame_with_subject(s), None), Ok(()));
}

#[test]
fn an_observation_may_report_fewer_joints_than_its_topology_has() {
    // Partial observations are the normal case; only out-of-range ids are an error.
    let f = body_frame(vec![world_joint(16, Some([0.0; 3]), None)], Space::World);
    assert_eq!(validate_frame(&f, None), Ok(()));
    assert_eq!(
        validate_frame(&body_frame(vec![], Space::World), None),
        Ok(())
    );
}

// --------------------------------------------------------------------------------------------
// Timestamps
// --------------------------------------------------------------------------------------------

#[test]
fn a_non_finite_timestamp_is_rejected() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut f = Frame::new("s", 0, bad);
        f.subjects.push(Subject::new(1));
        assert!(
            matches!(err(&f), ValidationError::BadTimestamp(_)),
            "timestamp {bad} must be rejected"
        );
        // And a bad timestamp beats the monotonicity check.
        assert!(matches!(
            validate_frame(&f, Some(0.0)),
            Err(ValidationError::BadTimestamp(_))
        ));
    }
}

#[test]
fn timestamps_must_strictly_increase() {
    let f = Frame::new("s", 1, 1.0);
    assert_eq!(
        validate_frame(&f, Some(1.0)),
        Err(ValidationError::NonMonotonic {
            previous: 1.0,
            current: 1.0,
        }),
        "an equal timestamp is not monotonic"
    );
    assert!(matches!(
        validate_frame(&f, Some(2.0)),
        Err(ValidationError::NonMonotonic { .. })
    ));
    assert_eq!(validate_frame(&f, Some(0.999)), Ok(()));
}

#[test]
fn the_stream_validator_tracks_the_last_accepted_timestamp() {
    let mut v = StreamValidator::default();
    for i in 0..5u64 {
        let f = Frame::new("s", i, i as f64 * 0.1);
        assert_eq!(v.check(&f), Ok(()), "frame {i}");
    }
    // A step backwards is rejected...
    assert!(v.check(&Frame::new("s", 5, 0.2)).is_err());
    // ...and does not advance the validator's state, so the next good frame still fits.
    assert_eq!(v.check(&Frame::new("s", 5, 0.5)), Ok(()));
    assert!(v.check(&Frame::new("s", 6, 0.5)).is_err());
}

#[test]
fn the_first_frame_of_a_stream_has_no_predecessor() {
    let mut v = StreamValidator::default();
    // Negative session-clock timestamps are accepted as the first frame; only the ordering
    // between frames is constrained.
    assert_eq!(v.check(&Frame::new("s", 0, -1.0)), Ok(()));
    assert_eq!(v.check(&Frame::new("s", 1, 0.0)), Ok(()));
}

// --------------------------------------------------------------------------------------------
// Confidences, weights and finiteness
// --------------------------------------------------------------------------------------------

#[test]
fn frame_quality_must_be_a_unit_interval() {
    for bad in [-0.1f32, 1.1, f32::NAN] {
        let mut f = Frame::new("s", 0, 0.0);
        f.quality = bad;
        assert!(
            matches!(err(&f), ValidationError::Confidence { ref what, .. } if what == "frame quality"),
            "quality {bad} must be rejected"
        );
    }
    let mut f = Frame::new("s", 0, 0.0);
    f.quality = 0.0;
    assert_eq!(validate_frame(&f, None), Ok(()));
}

#[test]
fn joint_confidence_must_be_a_unit_interval() {
    for bad in [-0.001f32, 1.001, f32::INFINITY, f32::NAN] {
        let mut j = good_joint();
        j.confidence = bad;
        assert!(
            matches!(
                err(&body_frame(vec![j], Space::World)),
                ValidationError::Confidence { .. }
            ),
            "confidence {bad} must be rejected"
        );
    }
}

#[test]
fn a_non_finite_position_is_rejected_as_non_finite() {
    for bad in [f32::NAN, f32::INFINITY] {
        let mut j = good_joint();
        j.position = Some([0.0, bad, 0.0]);
        assert!(matches!(
            err(&body_frame(vec![j], Space::World)),
            ValidationError::NonFinite { .. }
        ));
    }
}

#[test]
fn a_non_finite_rotation_is_rejected_as_non_finite_not_as_a_bad_norm() {
    let mut j = good_joint();
    j.rotation = Some([f32::NAN, 0.0, 0.0, 1.0]);
    assert!(matches!(
        err(&body_frame(vec![j], Space::World)),
        ValidationError::NonFinite { .. }
    ));
}

#[test]
fn a_non_finite_covariance_is_rejected() {
    let mut j = good_joint();
    j.covariance = Some(vec![0.1, f32::NAN, 0.3]);
    assert!(matches!(
        err(&body_frame(vec![j], Space::World)),
        ValidationError::NonFinite { .. }
    ));

    // Also on a `Measurement`'s covariance, via the subject root.
    let mut s = Subject::new(1);
    s.root = Some(Measurement {
        value: Transform {
            position: [0.0; 3],
            rotation: Quat::IDENTITY.0,
        },
        confidence: 1.0,
        covariance: Some(vec![f32::INFINITY]),
    });
    assert!(matches!(
        err(&frame_with_subject(s)),
        ValidationError::NonFinite { .. }
    ));
}

#[test]
fn a_non_finite_latent_is_rejected() {
    let mut s = Subject::new(1);
    s.latents.push(LatentVector {
        name: "vae".into(),
        model_id: "m".into(),
        values: vec![0.0, f32::NAN],
    });
    assert!(matches!(
        err(&frame_with_subject(s)),
        ValidationError::NonFinite { .. }
    ));
}

#[test]
fn a_rotation_that_is_not_a_unit_quaternion_is_rejected() {
    for bad in [[0.0, 0.0, 0.0, 2.0], [0.0; 4], [0.5, 0.5, 0.5, 0.5001]] {
        let mut j = good_joint();
        j.rotation = Some(bad);
        let got = validate_frame(&body_frame(vec![j], Space::World), None);
        if bad == [0.5, 0.5, 0.5, 0.5001] {
            // Norm 1.0001 is inside the 1e-3 tolerance.
            assert_eq!(got, Ok(()), "{bad:?} is within tolerance");
        } else {
            assert!(
                matches!(got, Err(ValidationError::NonUnitQuaternion { .. })),
                "{bad:?} must be rejected"
            );
        }
    }
}

#[test]
fn a_non_unit_root_or_head_rotation_is_rejected() {
    let mut s = Subject::new(1);
    s.root = Some(Measurement::certain(Transform {
        position: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 0.5],
    }));
    assert!(matches!(
        err(&frame_with_subject(s)),
        ValidationError::NonUnitQuaternion { .. }
    ));

    let mut face = blank_face();
    face.head_pose = Some(Measurement::certain(Transform {
        position: [0.0; 3],
        rotation: [1.0, 1.0, 0.0, 0.0],
    }));
    assert!(matches!(
        err(&face_frame(face)),
        ValidationError::NonUnitQuaternion { .. }
    ));
}

// --------------------------------------------------------------------------------------------
// Topology ids and joint ids
// --------------------------------------------------------------------------------------------

#[test]
fn an_unknown_body_topology_is_rejected() {
    let mut f = body_frame(vec![good_joint()], Space::World);
    f.subjects[0].body.as_mut().unwrap().skeleton_id = "made_up".into();
    assert_eq!(
        err(&f),
        ValidationError::UnknownTopology {
            kind: "body",
            id: "made_up".into(),
        }
    );
}

#[test]
fn a_topology_of_the_wrong_kind_is_rejected_as_unknown() {
    // `arkit52` exists, but it is a blendshape set, not a skeleton.
    let mut f = body_frame(vec![good_joint()], Space::World);
    f.subjects[0].body.as_mut().unwrap().skeleton_id = ARKIT_52.into();
    assert_eq!(
        err(&f),
        ValidationError::UnknownTopology {
            kind: "body",
            id: ARKIT_52.into(),
        }
    );

    // ...and `coco17` is not a face landmark set.
    let mut face = blank_face();
    face.landmark_set = Some(COCO_17.into());
    assert_eq!(
        err(&face_frame(face)),
        ValidationError::UnknownTopology {
            kind: "landmark",
            id: COCO_17.into(),
        }
    );

    // ...and `hand21` is not a blendshape set.
    let mut face = blank_face();
    face.blendshape_set = Some(HAND_21.into());
    face.blendshapes = Some(vec![]);
    assert_eq!(
        err(&face_frame(face)),
        ValidationError::UnknownTopology {
            kind: "blendshape",
            id: HAND_21.into(),
        }
    );
}

/// Pinned asymmetry: landmarks without a `landmark_set` report an unknown topology `''`
/// rather than a dedicated "missing set" error, unlike blendshapes
/// ([`ValidationError::MissingBlendshapeSet`]).
#[test]
fn landmarks_without_a_landmark_set_report_an_empty_unknown_topology() {
    let mut face = blank_face();
    face.landmarks = vec![world_joint(0, Some([0.0; 3]), None)];
    assert_eq!(
        err(&face_frame(face)),
        ValidationError::UnknownTopology {
            kind: "landmark",
            id: String::new(),
        }
    );
}

#[test]
fn a_joint_id_past_the_end_of_its_topology_is_rejected() {
    let f = body_frame(vec![world_joint(17, None, None)], Space::World);
    assert_eq!(
        err(&f),
        ValidationError::JointOutOfRange {
            what: "subject 1 body".into(),
            id: 17,
            topology: COCO_17.into(),
            len: 17,
        }
    );
    // The last valid id is accepted.
    let f = body_frame(vec![world_joint(16, None, None)], Space::World);
    assert_eq!(validate_frame(&f, None), Ok(()));
}

#[test]
fn an_out_of_range_hand_joint_is_rejected() {
    let mut s = Subject::new(1);
    s.hands.right = Some(HandObservation {
        space: Space::World,
        joints: vec![world_joint(21, None, None)],
    });
    assert!(matches!(
        err(&frame_with_subject(s)),
        ValidationError::JointOutOfRange { id: 21, .. }
    ));
}

#[test]
fn a_repeated_joint_id_is_rejected() {
    let f = body_frame(vec![good_joint(), good_joint()], Space::World);
    assert_eq!(
        err(&f),
        ValidationError::DuplicateJoint {
            what: "subject 1 body".into(),
            id: 0,
        }
    );
}

#[test]
fn a_repeated_track_id_is_rejected() {
    let mut f = body_frame(vec![good_joint()], Space::World);
    f.subjects.push(f.subjects[0].clone());
    assert_eq!(err(&f), ValidationError::DuplicateTrack(1));
}

// --------------------------------------------------------------------------------------------
// Faces
// --------------------------------------------------------------------------------------------

#[test]
fn blendshape_weights_without_a_set_are_rejected() {
    let mut face = blank_face();
    face.blendshapes = Some(vec![Measurement::certain(0.5)]);
    assert_eq!(
        err(&face_frame(face)),
        ValidationError::MissingBlendshapeSet {
            what: "subject 1 face".into(),
        }
    );
}

#[test]
fn the_blendshape_count_must_match_the_set() {
    for got in [0usize, 51, 53] {
        let mut face = blank_face();
        face.blendshape_set = Some(ARKIT_52.into());
        face.blendshapes = Some(vec![Measurement::certain(0.5); got]);
        assert_eq!(
            err(&face_frame(face)),
            ValidationError::BlendshapeCount {
                what: "subject 1 face".into(),
                set: ARKIT_52.into(),
                got,
                want: 52,
            }
        );
    }
}

#[test]
fn a_blendshape_weight_outside_the_unit_interval_is_rejected() {
    for bad in [-0.001f32, 1.001] {
        let mut weights = vec![Measurement::certain(0.5); 52];
        weights[7] = Measurement::certain(bad);
        let mut face = blank_face();
        face.blendshape_set = Some(ARKIT_52.into());
        face.blendshapes = Some(weights);
        assert!(
            matches!(
                err(&face_frame(face)),
                // The name of the offending shape is in the message.
                ValidationError::Weight { ref what, .. } if what.contains("eyeBlinkRight")
            ),
            "weight {bad} must be rejected and named"
        );
    }
}

#[test]
fn a_blendshape_confidence_outside_the_unit_interval_is_rejected() {
    let mut weights = vec![Measurement::certain(0.5); 52];
    weights[0].confidence = 1.5;
    let mut face = blank_face();
    face.blendshape_set = Some(ARKIT_52.into());
    face.blendshapes = Some(weights);
    assert!(matches!(
        err(&face_frame(face)),
        ValidationError::Confidence { .. }
    ));
}

#[test]
fn gaze_must_be_a_unit_vector() {
    for bad in [[0.0, 0.0, 2.0], [0.0; 3]] {
        let mut face = blank_face();
        face.gaze = Some(Measurement::certain(bad));
        assert!(
            matches!(err(&face_frame(face)), ValidationError::NonUnitGaze { .. }),
            "gaze {bad:?} must be rejected"
        );
    }
    let mut face = blank_face();
    face.gaze = Some(Measurement::certain([0.0, 0.6, 0.8]));
    assert_eq!(validate_frame(&face_frame(face), None), Ok(()));
}

#[test]
fn a_non_finite_gaze_is_rejected_as_non_finite() {
    let mut face = blank_face();
    face.gaze = Some(Measurement::certain([f32::NAN, 0.0, 1.0]));
    assert!(matches!(
        err(&face_frame(face)),
        ValidationError::NonFinite { .. }
    ));
}

// --------------------------------------------------------------------------------------------
// Class distributions
// --------------------------------------------------------------------------------------------

#[test]
fn a_class_distribution_must_have_one_probability_per_label() {
    let mut s = Subject::new(1);
    s.classes.push(ClassDistribution {
        name: "expr".into(),
        labels: vec!["a".into(), "b".into()],
        probs: vec![1.0],
    });
    assert_eq!(
        err(&frame_with_subject(s)),
        ValidationError::ClassShape {
            name: "expr".into(),
            labels: 2,
            probs: 1,
        }
    );
}

#[test]
fn a_class_distribution_must_sum_to_one_with_probabilities_in_range() {
    for probs in [
        vec![0.5, 0.6],  // sums to 1.1
        vec![0.5, 0.4],  // sums to 0.9
        vec![1.5, -0.5], // sums to 1.0 but out of range
        vec![],          // sums to 0
    ] {
        let mut s = Subject::new(1);
        s.classes.push(ClassDistribution {
            name: "expr".into(),
            labels: probs.iter().map(|_| "l".to_string()).collect(),
            probs: probs.clone(),
        });
        assert!(
            matches!(
                err(&frame_with_subject(s)),
                ValidationError::NotADistribution { .. }
            ),
            "{probs:?} is not a distribution"
        );
    }
}

#[test]
fn a_single_label_distribution_is_valid() {
    let mut s = Subject::new(1);
    s.classes.push(ClassDistribution {
        name: "expr".into(),
        labels: vec!["only".into()],
        probs: vec![1.0],
    });
    assert_eq!(validate_frame(&frame_with_subject(s), None), Ok(()));
}

// --------------------------------------------------------------------------------------------
// Image space
// --------------------------------------------------------------------------------------------

#[test]
fn image_space_depth_must_be_zero_without_a_depth_hint() {
    let space = Space::Image {
        camera_id: "cam0".into(),
        depth_hint: false,
    };
    let f = body_frame(
        vec![world_joint(0, Some([100.0, 50.0, 0.25]), None)],
        space.clone(),
    );
    assert_eq!(
        err(&f),
        ValidationError::UnexpectedDepth {
            what: "subject 1 body joint 0".into(),
        }
    );
    // Zero depth is fine.
    let f = body_frame(vec![world_joint(0, Some([100.0, 50.0, 0.0]), None)], space);
    assert_eq!(validate_frame(&f, None), Ok(()));
}

#[test]
fn image_space_depth_is_allowed_with_a_depth_hint() {
    let f = body_frame(
        vec![world_joint(0, Some([100.0, 50.0, 2.5]), None)],
        Space::Image {
            camera_id: "cam0".into(),
            depth_hint: true,
        },
    );
    assert_eq!(validate_frame(&f, None), Ok(()));
}

#[test]
fn world_space_positions_are_unconstrained_in_depth() {
    let f = body_frame(
        vec![world_joint(0, Some([0.0, 0.0, -5.0]), None)],
        Space::World,
    );
    assert_eq!(validate_frame(&f, None), Ok(()));
}

// --------------------------------------------------------------------------------------------
// The inline latent budget (README.md, "Latents ride inline, within a budget")
// --------------------------------------------------------------------------------------------

fn subject_with_latents(widths: &[usize]) -> Subject {
    let mut s = Subject::new(1);
    s.latents = widths
        .iter()
        .enumerate()
        .map(|(i, w)| LatentVector {
            name: format!("latent{i}"),
            model_id: "m".into(),
            values: vec![0.5; *w],
        })
        .collect();
    s
}

#[test]
fn a_subject_exactly_at_the_latent_budget_is_accepted() {
    let s = subject_with_latents(&[MAX_LATENT_VALUES_PER_SUBJECT]);
    assert_eq!(s.latent_values(), MAX_LATENT_VALUES_PER_SUBJECT);
    assert_eq!(validate_frame(&frame_with_subject(s), None), Ok(()));
}

#[test]
fn one_value_over_the_latent_budget_refuses_the_frame() {
    let s = subject_with_latents(&[MAX_LATENT_VALUES_PER_SUBJECT + 1]);
    assert_eq!(
        err(&frame_with_subject(s)),
        ValidationError::LatentBudget {
            what: "subject 1".into(),
            values: MAX_LATENT_VALUES_PER_SUBJECT + 1,
            cap: MAX_LATENT_VALUES_PER_SUBJECT,
        },
        "over budget the frame is refused; nothing is truncated"
    );
}

/// The budget is on the subject's total, not on one vector: several codes that each fit cannot
/// add up past it, which is the way a frame would otherwise inflate a field at a time.
#[test]
fn the_latent_budget_is_the_sum_over_a_subjects_vectors() {
    let each = MAX_LATENT_VALUES_PER_SUBJECT / 2;
    let fits = subject_with_latents(&[each, MAX_LATENT_VALUES_PER_SUBJECT - each]);
    assert_eq!(validate_frame(&frame_with_subject(fits), None), Ok(()));
    let over = subject_with_latents(&[each, each, 1]);
    assert!(matches!(
        err(&frame_with_subject(over)),
        ValidationError::LatentBudget { .. }
    ));
}

/// Per subject, deliberately: three people carry three times the latents and that is not an
/// inflated frame. A per-frame total would shrink each person's code as the room filled up.
#[test]
fn the_latent_budget_is_per_subject_not_per_frame() {
    let mut f = Frame::new("s", 0, 1.0);
    for track in 0..3 {
        let mut s = subject_with_latents(&[MAX_LATENT_VALUES_PER_SUBJECT]);
        s.track_id = track;
        f.subjects.push(s);
    }
    assert_eq!(validate_frame(&f, None), Ok(()));
}

/// A latent is not refused for being wide in itself, only for the budget — the default 32-wide
/// style code, and even an order of magnitude more of it, passes.
#[test]
fn the_latent_widths_a_vqvae_prior_emits_are_well_inside_the_budget() {
    for width in [32, 64, 256] {
        let s = subject_with_latents(&[width]);
        assert_eq!(
            validate_frame(&frame_with_subject(s), None),
            Ok(()),
            "a {width}-wide latent should fit"
        );
    }
    assert_eq!(
        MAX_LATENT_VALUES_PER_SUBJECT / 32,
        8,
        "the budget is eight codes at the prior's default width"
    );
}
