//! Direct tests for `src/clip.rs`: the curve vocabulary and the reduction tolerances that moved
//! here from `mocap-retarget` so that `protocol::Command::Bake` and `protocol::Event::BakeKeys`
//! can name them (README.md, "A bake can ask for reduced keys").
//!
//! What is asserted here is only what the *move* put at risk: that the two types have the same
//! values and the same tolerance mapping they had in the retargeter, and that they survive the
//! wire they now travel on. The reduction algorithm did not move and is still asserted by
//! `mocap_retarget::clip`'s own tests, including its fixed point.

use mocap_core::clip::{Curve, ReduceOptions};
use mocap_core::wire::{decode, encode};

fn round_trip<T>(value: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let back: T = decode(&encode(value).unwrap()).unwrap();
    assert_eq!(&back, value);
}

#[test]
fn every_curve_kind_survives_a_cbor_round_trip() {
    for c in [
        Curve::Root,
        Curve::Bone(0),
        Curve::Bone(54),
        Curve::Face(51),
        Curve::Channel("stretch_torso".into()),
        Curve::Channel(String::new()),
    ] {
        round_trip(&c);
    }
}

/// The order `Curve` sorts in is part of the vocabulary: `Reduced`'s key map is a `BTreeMap`
/// over it, so the order a key set is sent in is this one.
#[test]
fn curves_sort_root_then_bones_then_faces_then_channels() {
    let mut v = vec![
        Curve::Channel("a".into()),
        Curve::Face(1),
        Curve::Bone(2),
        Curve::Bone(1),
        Curve::Root,
        Curve::Face(0),
    ];
    v.sort();
    assert_eq!(
        v,
        vec![
            Curve::Root,
            Curve::Bone(1),
            Curve::Bone(2),
            Curve::Face(0),
            Curve::Face(1),
            Curve::Channel("a".into()),
        ]
    );
}

/// The house tolerance, unchanged by the move: 1 mm, 1 mrad, 1/1000 of a weight's range.
#[test]
fn the_default_tolerance_is_the_house_tolerance() {
    let d = ReduceOptions::default();
    assert_eq!((d.position, d.rotation, d.weight), (1e-3, 1e-3, 1e-3));
    let l = ReduceOptions::lossless();
    assert_eq!((l.position, l.rotation, l.weight), (0.0, 0.0, 0.0));
    round_trip(&d);
    round_trip(&l);
}

#[test]
fn each_curve_kind_is_measured_in_its_own_unit() {
    let o = ReduceOptions {
        position: 1.0,
        rotation: 2.0,
        weight: 3.0,
    };
    assert_eq!(o.tolerance(&Curve::Root), 1.0, "metres");
    assert_eq!(o.tolerance(&Curve::Bone(7)), 2.0, "radians");
    assert_eq!(o.tolerance(&Curve::Face(7)), 3.0, "a weight");
    assert_eq!(o.tolerance(&Curve::Channel("smear_x".into())), 3.0);
}

/// A tolerance from a peer that sends only part of the struct is **not** silently defaulted:
/// every field is required, because a missing rotation tolerance read as 1 mrad would be a
/// reduction the client did not ask for. `reduce` as a whole is the optional thing.
#[test]
fn a_partial_tolerance_is_refused_rather_than_half_defaulted() {
    assert!(serde_json::from_str::<ReduceOptions>(r#"{"position": 0.001}"#).is_err());
    let full: ReduceOptions =
        serde_json::from_str(r#"{"position": 0.001, "rotation": 0.002, "weight": 0.003}"#).unwrap();
    assert_eq!(
        (full.position, full.rotation, full.weight),
        (1e-3, 2e-3, 3e-3)
    );
}
