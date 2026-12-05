//! Direct tests for `src/pose.rs`.
//!
//! These live in `tests/` rather than inline (the house convention) on purpose: `src/pose.rs`
//! is frozen read-only for other workstreams this wave, so its coverage is added from outside.
//!
//! `EngineResampler` in the daemon resamples at a fixed rate with `Pose::interpolate`, so the
//! endpoint behaviour and the slerp/lerp split below are load-bearing.

use mocap_core::math::{Quat, distance};
use mocap_core::pose::{Contact, Pose, PoseFrame};
use mocap_core::wire::{decode, encode};
use std::collections::BTreeMap;

const POS_TOL: f32 = 1e-5; // metres
const ROT_TOL: f32 = 1e-3; // radians

fn y_rot(degrees: f32) -> Quat {
    Quat::from_axis_angle([0.0, 1.0, 0.0], degrees.to_radians())
}

// --------------------------------------------------------------------------------------------
// Pose::rest
// --------------------------------------------------------------------------------------------

#[test]
fn rest_is_identity_rotations_with_no_face_or_channels() {
    let p = Pose::rest(55, [0.0, 0.95, 0.0]);
    assert_eq!(p.root_position, [0.0, 0.95, 0.0]);
    assert_eq!(p.rotations.len(), 55);
    assert!(
        p.rotations.iter().all(|q| *q == Quat::IDENTITY),
        "identity rotations are the rest pose"
    );
    assert!(
        p.face.is_empty(),
        "no face weights unless a producer sets them"
    );
    assert!(p.channels.is_empty(), "absent channels mean zero / rest");
}

#[test]
fn rest_with_no_joints_is_allowed() {
    let p = Pose::rest(0, [1.0, 2.0, 3.0]);
    assert!(p.rotations.is_empty());
    assert_eq!(p.root_position, [1.0, 2.0, 3.0]);
    // Interpolating two empty poses stays empty rather than panicking.
    let q = Pose::rest(0, [3.0, 2.0, 1.0]);
    let mid = p.interpolate(&q, 0.5);
    assert!(mid.rotations.is_empty());
    assert!(distance(mid.root_position, [2.0, 2.0, 2.0]) < POS_TOL);
}

// --------------------------------------------------------------------------------------------
// Pose::interpolate — endpoints
// --------------------------------------------------------------------------------------------

fn pair() -> (Pose, Pose) {
    let mut a = Pose::rest(3, [0.0, 1.0, 0.0]);
    a.rotations[1] = y_rot(20.0);
    a.face = vec![0.0, 1.0, 0.25];
    a.channels.insert("shared".into(), 0.25);

    let mut b = Pose::rest(3, [2.0, 1.5, -1.0]);
    b.rotations[1] = y_rot(80.0);
    b.rotations[2] = y_rot(-40.0);
    b.face = vec![1.0, 0.0, 0.75];
    b.channels.insert("shared".into(), 0.75);
    (a, b)
}

#[test]
fn interpolate_at_zero_returns_the_left_pose_exactly() {
    let (a, b) = pair();
    let got = a.interpolate(&b, 0.0);
    assert_eq!(got.root_position, a.root_position);
    assert_eq!(got.face, a.face);
    assert_eq!(got.channels, a.channels);
    for (i, (g, e)) in got.rotations.iter().zip(&a.rotations).enumerate() {
        assert!(g.angle_to(*e) < ROT_TOL, "joint {i}");
    }
}

#[test]
fn interpolate_at_one_returns_the_right_pose_exactly() {
    let (a, b) = pair();
    let got = a.interpolate(&b, 1.0);
    assert_eq!(got.root_position, b.root_position);
    assert_eq!(got.face, b.face);
    assert_eq!(got.channels, b.channels);
    for (i, (g, e)) in got.rotations.iter().zip(&b.rotations).enumerate() {
        assert!(g.angle_to(*e) < ROT_TOL, "joint {i}");
    }
}

/// `slerp` takes the shorter arc, so for an obtuse pair the endpoint may come back negated.
/// It is the same rotation, so compare with `angle_to`, never with `==`.
#[test]
fn interpolate_at_one_may_return_the_antipodal_but_equal_rotation() {
    let mut a = Pose::rest(1, [0.0; 3]);
    a.rotations[0] = y_rot(10.0);
    let mut b = Pose::rest(1, [0.0; 3]);
    b.rotations[0] = y_rot(350.0); // the far side: dot < 0 against `a`
    let got = a.interpolate(&b, 1.0);
    assert!(got.rotations[0].angle_to(b.rotations[0]) < ROT_TOL);
}

#[test]
fn interpolating_a_pose_with_itself_is_the_identity() {
    let (a, _) = pair();
    for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let got = a.interpolate(&a, t);
        assert!(
            distance(got.root_position, a.root_position) < POS_TOL,
            "t={t}"
        );
        assert_eq!(got.face, a.face, "t={t}");
        assert_eq!(got.channels, a.channels, "t={t}");
        for (i, (g, e)) in got.rotations.iter().zip(&a.rotations).enumerate() {
            assert!(g.angle_to(*e) < ROT_TOL, "t={t} joint {i}");
        }
    }
}

// --------------------------------------------------------------------------------------------
// Pose::interpolate — rotations are slerped, not lerped
// --------------------------------------------------------------------------------------------

/// Normalised lerp, for comparison: this is what `interpolate` must *not* do.
fn nlerp(a: Quat, b: Quat, t: f32) -> Quat {
    Quat(std::array::from_fn(|i| a.0[i] + (b.0[i] - a.0[i]) * t)).normalized()
}

#[test]
fn rotations_are_slerped_not_lerped() {
    // A wide arc and an off-centre `t`: nlerp and slerp agree at t = 0, 0.5 and 1 by symmetry,
    // so the difference is only measurable in between.
    let mut a = Pose::rest(1, [0.0; 3]);
    let mut b = Pose::rest(1, [0.0; 3]);
    b.rotations[0] = y_rot(170.0);
    a.rotations[0] = Quat::IDENTITY;

    let t = 0.25;
    let got = a.interpolate(&b, t).rotations[0];

    // Slerp travels the arc at a constant angular rate: the angle is exactly t * 170 degrees.
    let want = (t * 170.0f32).to_radians();
    assert!(
        (got.angle_to(Quat::IDENTITY) - want).abs() < ROT_TOL,
        "slerp must move at a constant angular rate: got {} rad, want {want} rad",
        got.angle_to(Quat::IDENTITY)
    );

    // And it is measurably different from the lerped alternative.
    let lerped = nlerp(a.rotations[0], b.rotations[0], t);
    let gap = got.angle_to(lerped);
    assert!(
        gap > 0.1,
        "slerp and nlerp must differ measurably here (gap {gap} rad)"
    );
}

#[test]
fn slerp_is_uniform_across_the_arc() {
    let mut a = Pose::rest(1, [0.0; 3]);
    a.rotations[0] = Quat::IDENTITY;
    let mut b = Pose::rest(1, [0.0; 3]);
    b.rotations[0] = y_rot(120.0);
    // Fixed, deterministic sweep.
    for i in 0..=10 {
        let t = i as f32 / 10.0;
        let got = a.interpolate(&b, t).rotations[0];
        let want = (t * 120.0f32).to_radians();
        assert!(
            (got.angle_to(Quat::IDENTITY) - want).abs() < ROT_TOL,
            "t={t}: got {} rad, want {want} rad",
            got.angle_to(Quat::IDENTITY)
        );
    }
}

#[test]
fn nearly_equal_rotations_interpolate_to_a_unit_quaternion() {
    // Exercises the `d > 0.9995` short-circuit, which lerps and renormalises.
    let mut a = Pose::rest(1, [0.0; 3]);
    a.rotations[0] = y_rot(10.0);
    let mut b = Pose::rest(1, [0.0; 3]);
    b.rotations[0] = y_rot(10.05);
    let got = a.interpolate(&b, 0.5).rotations[0];
    assert!((got.norm() - 1.0).abs() < 1e-5, "norm {}", got.norm());
    assert!((got.angle_to(y_rot(10.025))) < ROT_TOL);
}

// --------------------------------------------------------------------------------------------
// Pose::interpolate — root, face and channels
// --------------------------------------------------------------------------------------------

#[test]
fn root_position_and_face_weights_are_lerped() {
    let (a, b) = pair();
    let got = a.interpolate(&b, 0.25);
    assert!(distance(got.root_position, [0.5, 1.125, -0.25]) < POS_TOL);
    assert_eq!(got.face.len(), 3);
    for (g, w) in got.face.iter().zip([0.25f32, 0.75, 0.375]) {
        assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
    }
}

#[test]
fn a_channel_on_both_sides_is_lerped() {
    let (a, b) = pair();
    let got = a.interpolate(&b, 0.5);
    assert!((got.channels["shared"] - 0.5).abs() < 1e-5);
}

#[test]
fn a_channel_only_on_the_right_is_lerped_up_from_zero() {
    // "absent means zero / rest", so a channel only `other` has starts at 0.
    let a = Pose::rest(1, [0.0; 3]);
    let mut b = Pose::rest(1, [0.0; 3]);
    b.channels.insert("stretch".into(), 1.0);
    assert!((a.interpolate(&b, 0.0).channels["stretch"] - 0.0).abs() < 1e-5);
    assert!((a.interpolate(&b, 0.25).channels["stretch"] - 0.25).abs() < 1e-5);
    assert!((a.interpolate(&b, 1.0).channels["stretch"] - 1.0).abs() < 1e-5);
}

/// BUG (pinned, not fixed): a channel present only on the *left* is copied through unchanged
/// instead of being lerped down to zero, so `a.interpolate(&b, 1.0)` is not `b`. The doc
/// comment says "lerp for the root and weights", and the right-hand case above does treat an
/// absent channel as 0, so the two sides disagree. Fixing it means lerping towards 0 for keys
/// only `self` has. Reported rather than changed, since `src/pose.rs` is frozen this wave.
#[test]
fn channels_interpolate_over_the_union_of_both_sides() {
    let mut a = Pose::rest(1, [0.0; 3]);
    a.channels.insert("squash".into(), 1.0);
    let b = Pose::rest(1, [0.0; 3]);

    // A channel present on one side only is treated as 0 (its rest value) on the other, so it
    // fades rather than being held. This used to hold the left-only channel at full value,
    // which meant a deformation channel the upstream stage stopped writing stayed frozen in
    // EngineResampler's output forever instead of returning to rest.
    assert_eq!(a.interpolate(&b, 1.0).channels["squash"], 0.0);
    assert_eq!(a.interpolate(&b, 0.5).channels["squash"], 0.5);
    assert_eq!(a.interpolate(&b, 0.0).channels["squash"], 1.0);

    // And the two directions now agree.
    assert_eq!(b.interpolate(&a, 1.0).channels["squash"], 1.0);
    assert_eq!(
        a.interpolate(&b, 0.5).channels["squash"],
        b.interpolate(&a, 0.5).channels["squash"],
        "channel interpolation must not depend on argument order"
    );
}

// --------------------------------------------------------------------------------------------
// Pose::interpolate — shape mismatch
// --------------------------------------------------------------------------------------------

/// FINDING (pinned, not fixed): the doc comment says "Shapes must match", but `interpolate`
/// zips, so a mismatch silently truncates to the shorter side instead of panicking. The result
/// is a `Pose` whose `rotations` no longer match its skeleton's joint count, which a consumer
/// indexing by `canonical_body_names()` would read as a different pose entirely.
#[test]
fn mismatched_rotation_counts_silently_truncate_to_the_shorter_side() {
    let long = Pose::rest(5, [0.0; 3]);
    let short = Pose::rest(2, [0.0; 3]);
    assert_eq!(long.interpolate(&short, 0.5).rotations.len(), 2);
    assert_eq!(short.interpolate(&long, 0.5).rotations.len(), 2);
}

#[test]
fn mismatched_face_counts_silently_truncate_to_the_shorter_side() {
    let mut a = Pose::rest(1, [0.0; 3]);
    a.face = vec![0.0; 52];
    let mut b = Pose::rest(1, [0.0; 3]);
    b.face = vec![1.0; 3];
    assert_eq!(a.interpolate(&b, 0.5).face.len(), 3);
    assert_eq!(b.interpolate(&a, 0.5).face.len(), 3);
    // An empty face on either side erases the other's weights entirely.
    let plain = Pose::rest(1, [0.0; 3]);
    assert!(a.interpolate(&plain, 0.5).face.is_empty());
}

// --------------------------------------------------------------------------------------------
// Contact, PoseFrame and their serde defaults
// --------------------------------------------------------------------------------------------

#[test]
fn pose_without_its_default_tail_fields_decodes_to_the_documented_defaults() {
    let p: Pose =
        serde_json::from_str(r#"{"root_position": [0.0, 1.0, 0.0], "rotations": []}"#).unwrap();
    assert_eq!(p.root_position, [0.0, 1.0, 0.0]);
    assert!(p.face.is_empty(), "face defaults to empty");
    assert!(p.channels.is_empty(), "channels default to empty / rest");
    assert_eq!(p, Pose::rest(0, [0.0, 1.0, 0.0]));
}

#[test]
fn pose_frame_without_its_default_tail_fields_decodes_to_the_documented_defaults() {
    let json = r#"{
        "track_id": 1,
        "frame_index": 2,
        "timestamp": 0.5,
        "skeleton_id": "canonical55",
        "pose": {"root_position": [0.0, 0.0, 0.0], "rotations": []}
    }"#;
    let f: PoseFrame = serde_json::from_str(json).unwrap();
    assert_eq!(f.face_set, None, "face_set defaults to absent");
    assert!(
        f.confidence.is_empty(),
        "an empty confidence vector means all joints are fully confident"
    );
    assert!(f.contacts.is_empty(), "contacts default to empty");
}

#[test]
fn a_pose_frame_with_everything_set_survives_a_cbor_round_trip() {
    let mut pose = Pose::rest(3, [0.0, 0.95, 0.0]);
    pose.rotations[2] = y_rot(35.0);
    pose.face = vec![0.25, 0.5];
    pose.channels = BTreeMap::from([("stretch".to_string(), 0.5)]);
    let f = PoseFrame {
        track_id: 7,
        frame_index: 12,
        timestamp: 0.5,
        skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
        face_set: Some(mocap_core::topology::ARKIT_52.into()),
        pose,
        confidence: vec![1.0, 0.75, 0.5],
        contacts: vec![
            Contact {
                effector: "ik_foot_l".into(),
                position: [0.1, 0.0, -0.05],
                confidence: 0.875,
            },
            Contact {
                effector: "ik_foot_r".into(),
                position: [-0.1, 0.0, 0.05],
                confidence: 0.0,
            },
        ],
    };
    let back: PoseFrame = decode(&encode(&f).unwrap()).unwrap();
    assert_eq!(back, f);
    let json: PoseFrame = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
    assert_eq!(json, f);
}

#[test]
fn a_contact_survives_a_cbor_round_trip() {
    let c = Contact {
        effector: "ik_hand_r".into(),
        position: [0.5, 1.25, -0.25],
        confidence: 1.0,
    };
    assert_eq!(decode::<Contact>(&encode(&c).unwrap()).unwrap(), c);
}

#[test]
fn quaternions_are_transparent_four_element_arrays_on_the_wire() {
    // `Quat` is `#[serde(transparent)]`, so a pose's rotations are plain arrays. The Blender
    // addon decodes them without knowing the Rust type.
    let p = Pose::rest(1, [0.0, 1.0, 0.0]);
    let text = serde_json::to_string(&p).unwrap();
    assert!(
        text.contains("[[0.0,0.0,0.0,1.0]]"),
        "rotations must serialise as [x, y, z, w] arrays: {text}"
    );
}
