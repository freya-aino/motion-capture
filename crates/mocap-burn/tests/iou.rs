//! `mocap_burn::iou` against the scalar oracle in `mocap_train::loss`, over the whole family.
//!
//! The SPEC pins the contract: the oracle is the reference, the tensor version must agree, and
//! `SIoU` exists only in the oracle. Agreement is asserted to `TOL` (absolute, scaled by the
//! oracle's magnitude), over seeded random boxes and over the awkward cases that the random
//! draw never produces: zero-area, identical, disjoint, nested and inverted boxes.
//!
//! Non-finite results are part of the contract too. A zero-area box against itself makes the
//! union zero, so `1 - IoU` is `0/0` in both implementations; the comparison therefore requires
//! the *same* kind of non-finite value rather than treating either as a failure.

use burn::prelude::*;
use mocap_burn::convert::from_burn;
use mocap_burn::iou::iou_loss;
use mocap_burn::trainer::detection_loss;
use mocap_data::rng::Rng;
use mocap_train::loss::{IouKind, IouLoss};

/// Relative tolerance. Both implementations are `f32` and compute the same terms in a different
/// order, so the difference is rounding only. Measured by tightening this constant: every case
/// below passes at 1e-6 and some fail at 1e-7, so the worst relative deviation is just under
/// 1e-6 and the bound here is an order of magnitude above it.
const TOL: f32 = 1e-5;

/// Every kind the tensor implementation covers. `SIoU` is deliberately absent; see
/// [`siou_is_only_available_in_the_oracle`].
const KINDS: [IouKind; 6] = [
    IouKind::IoU,
    IouKind::WIoU,
    IouKind::DIoU,
    IouKind::EIoU,
    IouKind::GIoU,
    IouKind::CIoU,
];

fn cpu() -> Device {
    Device::flex()
}

fn flat(v: &[[f32; 4]]) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v.concat(), [v.len(), 4]), &cpu())
}

/// Same value to `TOL`, or the same kind of non-finite value.
fn agrees(got: f32, want: f32) -> bool {
    if want.is_nan() {
        got.is_nan()
    } else if want.is_infinite() {
        got.is_infinite() && got.signum() == want.signum()
    } else {
        (got - want).abs() <= TOL * want.abs().max(1.0)
    }
}

/// Asserts the tensor loss and `1 - IoU` match the oracle for every kind, row by row.
fn assert_matches_oracle(what: &str, pred: &[[f32; 4]], target: &[[f32; 4]]) {
    assert_eq!(pred.len(), target.len());
    for kind in KINDS {
        let want = IouLoss::new(kind, None).forward(pred, target, false);
        let (loss, iou) = iou_loss(kind, flat(pred), flat(target));
        let (loss, iou) = (from_burn(loss), from_burn(iou));
        for (i, (want_loss, want_iou)) in want.iter().enumerate() {
            let (got_loss, got_iou) = (loss.data()[i], iou.data()[i]);
            assert!(
                agrees(got_loss, *want_loss),
                "{what}: {kind:?} loss[{i}] {got_loss} != {want_loss} \
                 (pred {:?}, target {:?})",
                pred[i],
                target[i]
            );
            assert!(
                agrees(got_iou, *want_iou),
                "{what}: {kind:?} 1-iou[{i}] {got_iou} != {want_iou} \
                 (pred {:?}, target {:?})",
                pred[i],
                target[i]
            );
        }
    }
}

/// Valid boxes (positive width and height) inside the unit square, as training sees them.
fn random_valid(n: usize, seed: u64) -> Vec<[f32; 4]> {
    let mut r = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (x, y) = (r.range_f32(0.0, 0.6), r.range_f32(0.0, 0.6));
            [x, y, x + r.range_f32(0.05, 0.4), y + r.range_f32(0.05, 0.4)]
        })
        .collect()
}

/// Boxes with no sign or ordering constraint at all, including inverted and zero-area ones.
fn random_unconstrained(n: usize, seed: u64) -> Vec<[f32; 4]> {
    let mut r = Rng::new(seed);
    (0..n)
        .map(|_| {
            let mut c = [0f32; 4];
            for v in &mut c {
                // A grid, so exact ties (zero width, equal edges) actually occur.
                *v = (r.range_f32(-1.0, 1.0) * 4.0).round() / 4.0;
            }
            c
        })
        .collect()
}

#[test]
fn every_kind_matches_the_oracle_on_seeded_random_valid_boxes() {
    assert_matches_oracle("random valid", &random_valid(256, 1), &random_valid(256, 2));
}

#[test]
fn every_kind_matches_the_oracle_on_unconstrained_boxes_including_inverted_ones() {
    // The port *rejects* inverted boxes one level up (see `detection_loss`), but `iou_loss`
    // itself is pure arithmetic and must still track the oracle term for term.
    let pred = random_unconstrained(256, 3);
    let target = random_unconstrained(256, 4);
    let inverted = pred.iter().filter(|b| b[2] < b[0] || b[3] < b[1]).count();
    assert!(inverted > 32, "only {inverted} inverted boxes in the draw");
    assert_matches_oracle("unconstrained", &pred, &target);
}

#[test]
fn every_kind_matches_the_oracle_on_identical_boxes() {
    let boxes = random_valid(64, 5);
    assert_matches_oracle("identical", &boxes, &boxes);
}

#[test]
fn every_kind_matches_the_oracle_on_disjoint_boxes() {
    let pred: Vec<[f32; 4]> = (0..16)
        .map(|i| {
            let d = i as f32;
            [d, d, d + 0.5, d + 0.5]
        })
        .collect();
    let target: Vec<[f32; 4]> = pred
        .iter()
        .map(|b| [b[0] + 3.0, b[1] + 3.0, b[2] + 3.0, b[3] + 3.0])
        .collect();
    assert_matches_oracle("disjoint", &pred, &target);
}

#[test]
fn every_kind_matches_the_oracle_when_one_box_contains_the_other() {
    let outer: Vec<[f32; 4]> = (1..=8)
        .map(|i| {
            let s = i as f32 * 0.1;
            [-s, -s, s, s]
        })
        .collect();
    let inner: Vec<[f32; 4]> = outer
        .iter()
        .map(|b| [b[0] / 3.0, b[1] / 3.0, b[2] / 3.0, b[3] / 3.0])
        .collect();
    assert_matches_oracle("inner inside outer", &inner, &outer);
    assert_matches_oracle("outer around inner", &outer, &inner);
}

#[test]
fn every_kind_matches_the_oracle_on_zero_area_boxes_including_their_non_finite_results() {
    let point = [0.3f32, 0.4, 0.3, 0.4];
    let vertical = [0.3f32, 0.1, 0.3, 0.8]; // zero width
    let horizontal = [0.1f32, 0.4, 0.9, 0.4]; // zero height
    let real = [0.2f32, 0.2, 0.7, 0.7];
    let pred = vec![point, vertical, horizontal, point, vertical, real, real];
    let target = vec![point, vertical, horizontal, real, real, point, vertical];
    assert_matches_oracle("zero area", &pred, &target);

    // The degenerate self-comparisons really are non-finite in both implementations, which is
    // why `detection_loss` masks such rows before calling in.
    let (loss, _) = iou_loss(IouKind::IoU, flat(&pred), flat(&target));
    let data = from_burn(loss);
    assert!(
        !data.data()[0].is_finite(),
        "a point against itself has a zero union: {}",
        data.data()[0]
    );
    assert!(
        data.data()[5].is_finite(),
        "a real box against a point is finite: {}",
        data.data()[5]
    );
}

#[test]
fn every_kind_matches_the_oracle_on_boxes_sharing_exactly_one_edge() {
    // Touching boxes: zero intersection but a positive union, the boundary between the
    // overlapping and disjoint branches of the clamp.
    let pred = vec![
        [0.0f32, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5],
    ];
    let target = vec![
        [0.5f32, 0.0, 1.0, 0.5], // shares the right edge
        [0.0, 0.5, 0.5, 1.0],    // shares the bottom edge
        [0.5, 0.5, 1.0, 1.0],    // shares one corner
    ];
    assert_matches_oracle("edge sharing", &pred, &target);
}

#[test]
#[should_panic(expected = "SIoU is only available in the reference implementation")]
fn siou_is_only_available_in_the_oracle() {
    let b = [[0.1f32, 0.1, 0.5, 0.5]];
    // The oracle implements it...
    let want = IouLoss::new(IouKind::SIoU, None).forward(&b, &b, false)[0];
    assert!(want.0.is_finite());
    // ...the tensor version refuses, loudly, rather than returning a different number.
    let _ = iou_loss(IouKind::SIoU, flat(&b), flat(&b));
}

// --- the port's validity rule, which is stricter than the legacy one ------------------------

fn stage_preds(b: [f32; 4]) -> [Tensor<3>; 4] {
    [(); 4].map(|_| Tensor::from_data(TensorData::new(b.to_vec(), [1, 1, 4]), &cpu()))
}

fn one_target(b: [f32; 4]) -> Tensor<3> {
    Tensor::from_data(TensorData::new(b.to_vec(), [1, 1, 4]), &cpu())
}

#[test]
fn an_inverted_prediction_gets_the_l1_pull_and_not_the_iou_path() {
    // Doubly inverted: the legacy validity test is `|area| > eps`, and this box has a *positive*
    // area (two negated sides), so the legacy code sent it through IoU. The port requires
    // positive width and height, so it takes the L1 branch instead.
    let inverted = [0.7f32, 0.8, 0.3, 0.2];
    let area = (inverted[2] - inverted[0]) * (inverted[3] - inverted[1]);
    assert!(area > 0.0, "the legacy |area| > eps test accepts this box");

    let target = [0.2f32, 0.2, 0.6, 0.6];
    let (loss, iou, n) = detection_loss(&stage_preds(inverted), one_target(target), IouKind::EIoU)
        .expect("the target is valid");
    assert_eq!(n, 1);
    // All four stages are the same prediction, so the mean over stages is one stage's L1 sum.
    let want: f32 = inverted
        .iter()
        .zip(&target)
        .map(|(p, t)| (p - t).abs())
        .sum();
    let got = loss.into_scalar::<f32>();
    assert!(
        (got - want).abs() <= TOL * want,
        "L1 pull expected {want}, got {got}"
    );
    assert_eq!(iou, 0.0, "an invalid prediction reports no IoU");
}

#[test]
fn a_singly_inverted_prediction_is_invalid_too() {
    // One negated side: a negative area, which even the legacy test rejected. The point of the
    // test is that the port's rule covers both forms through the same branch.
    let target = [0.2f32, 0.2, 0.6, 0.6];
    for inverted in [[0.7f32, 0.2, 0.3, 0.6], [0.2, 0.8, 0.6, 0.3]] {
        let (loss, iou, _) =
            detection_loss(&stage_preds(inverted), one_target(target), IouKind::EIoU)
                .expect("the target is valid");
        let want: f32 = inverted
            .iter()
            .zip(&target)
            .map(|(p, t)| (p - t).abs())
            .sum();
        let got = loss.into_scalar::<f32>();
        assert!(
            (got - want).abs() <= TOL * want,
            "{inverted:?}: L1 pull expected {want}, got {got}"
        );
        assert_eq!(iou, 0.0);
    }
}

#[test]
fn an_inverted_target_counts_as_padding_rather_than_a_box() {
    // Symmetry of the same rule on the target side: an inverted target is not a box, so a batch
    // holding only inverted targets has nothing to learn from and is skipped.
    let valid = [0.2f32, 0.2, 0.6, 0.6];
    for inverted in [[0.6f32, 0.6, 0.2, 0.2], [0.6, 0.2, 0.2, 0.6]] {
        assert!(
            detection_loss(&stage_preds(valid), one_target(inverted), IouKind::EIoU).is_none(),
            "{inverted:?} must not count as a target box"
        );
    }
}

#[test]
fn a_box_thinner_than_the_minimum_side_is_invalid_and_a_wider_one_is_not() {
    // `MIN_SIDE` is 1e-4; the rule is strict, so exactly 1e-4 is still invalid.
    let target = [0.2f32, 0.2, 0.6, 0.6];
    let thin = [0.2f32, 0.2, 0.2 + 1e-5, 0.6];
    let (thin_loss, thin_iou, _) =
        detection_loss(&stage_preds(thin), one_target(target), IouKind::IoU).expect("valid target");
    assert_eq!(thin_iou, 0.0, "a sliver is not a box");

    let wide = [0.2f32, 0.2, 0.5, 0.6];
    let (_, wide_iou, _) =
        detection_loss(&stage_preds(wide), one_target(target), IouKind::IoU).expect("valid target");
    assert!(wide_iou > 0.0, "a real overlap reports an IoU");
    assert!(thin_loss.into_scalar::<f32>() > 0.0);
}
