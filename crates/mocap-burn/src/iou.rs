//! Tensor implementation of the IoU-family losses (see `mocap_train::loss` for the oracle).
//! Pairwise: row `i` of `pred` is compared with row `i` of `target`.

use burn::prelude::*;
use mocap_train::loss::IouKind;

fn cols(t: &Tensor<2>, start: usize, len: usize) -> Tensor<2> {
    t.clone().narrow(1, start, len)
}

fn prod2(t: Tensor<2>) -> Tensor<1> {
    (cols(&t, 0, 1) * cols(&t, 1, 1)).squeeze_dim::<1>(1)
}

fn sum2(t: Tensor<2>) -> Tensor<1> {
    t.sum_dim(1).squeeze_dim::<1>(1)
}

/// Returns `(loss, one_minus_iou)`, each `[N]`, without the focusing factor (`monotonous = None`),
/// which is what the training recipe uses.
///
/// Rows must be valid boxes (positive area); callers replace padding rows before calling
/// to avoid 0/0.
pub fn iou_loss(kind: IouKind, pred: Tensor<2>, target: Tensor<2>) -> (Tensor<1>, Tensor<1>) {
    let pred_wh = cols(&pred, 2, 2) - cols(&pred, 0, 2);
    let target_wh = cols(&target, 2, 2) - cols(&target, 0, 2);
    let min = pred.clone().min_pair(target.clone());
    let max = pred.clone().max_pair(target.clone());
    let wh_inter = (cols(&min, 2, 2) - cols(&max, 0, 2)).clamp_min(0.0);
    let s_inter = prod2(wh_inter);
    let s_union = prod2(pred_wh.clone()) + prod2(target_wh.clone()) - s_inter.clone();
    let wh_box = cols(&max, 2, 2) - cols(&min, 0, 2);
    let l2_box = sum2(wh_box.clone().powi_scalar(2));
    let center = |t: &Tensor<2>| (cols(t, 0, 2) + cols(t, 2, 2)) / 2.0;
    let d_center = center(&pred) - center(&target);
    let l2_center = sum2(d_center.clone().powi_scalar(2));
    let iou = s_inter.neg() / s_union.clone() + 1.0; // 1 - IoU

    let loss = match kind {
        IouKind::IoU => iou.clone(),
        IouKind::WIoU => (l2_center / l2_box.detach()).exp() * iou.clone(),
        IouKind::DIoU => iou.clone() + l2_center / l2_box,
        IouKind::EIoU => {
            let penalty = l2_center / l2_box + sum2((d_center / wh_box).powi_scalar(2));
            iou.clone() + penalty
        }
        IouKind::GIoU => {
            let s_box = prod2(wh_box);
            iou.clone() + (s_box.clone() - s_union) / s_box
        }
        IouKind::CIoU => {
            let eps = 1e-4;
            let ratio = |wh: &Tensor<2>| {
                (cols(wh, 0, 1) / (cols(wh, 1, 1) + eps))
                    .squeeze_dim::<1>(1)
                    .atan()
            };
            let diff = ratio(&pred_wh) - ratio(&target_wh);
            let v = diff.powi_scalar(2) * (4.0 / std::f32::consts::PI.powi(2));
            let alpha = (v.clone() / (iou.clone() + v.clone() + 1e-9)).detach();
            iou.clone() + l2_center / l2_box + alpha * v
        }
        IouKind::SIoU => panic!("SIoU is only available in the reference implementation"),
    };
    (loss, iou)
}
