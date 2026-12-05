//! Reference (CPU, scalar `f32`) implementation of the IoU-family box losses used by the
//! legacy training (`legacy/motion_capture/utils/WiseIoU.py`, from Instinct323/Wise-IoU).
//!
//! This is the **oracle** a framework backend is tested against; backends implement the same
//! maths on their own tensors. Boxes are `[x0, y0, x1, y1]`. As in the original, the "iou"
//! term returned is `1 - IoU` (a loss), not IoU.

const MOMENTUM: f32 = 1e-2;
const ALPHA: f32 = 1.7;
const DELTA: f32 = 2.7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IouKind {
    IoU,
    WIoU,
    EIoU,
    GIoU,
    DIoU,
    CIoU,
    SIoU,
}

#[derive(Clone, Debug)]
pub struct IouLoss {
    pub kind: IouKind,
    /// `None`: no focusing; `Some(true)`: monotonic focusing; `Some(false)`: non-monotonic.
    pub monotonous: Option<bool>,
    /// Running mean of the `1 - IoU` term, updated in training mode.
    pub iou_mean: f32,
}

struct Terms {
    iou: f32,
    pred_wh: [f32; 2],
    target_wh: [f32; 2],
    wh_box: [f32; 2],
    s_union: f32,
    s_box: f32,
    l2_box: f32,
    d_center: [f32; 2],
    l2_center: f32,
}

fn terms(p: [f32; 4], t: [f32; 4]) -> Terms {
    let pred_wh = [p[2] - p[0], p[3] - p[1]];
    let target_wh = [t[2] - t[0], t[3] - t[1]];
    let min = [
        p[0].min(t[0]),
        p[1].min(t[1]),
        p[2].min(t[2]),
        p[3].min(t[3]),
    ];
    let max = [
        p[0].max(t[0]),
        p[1].max(t[1]),
        p[2].max(t[2]),
        p[3].max(t[3]),
    ];
    let wh_inter = [(min[2] - max[0]).max(0.0), (min[3] - max[1]).max(0.0)];
    let s_inter = wh_inter[0] * wh_inter[1];
    let s_union = pred_wh[0] * pred_wh[1] + target_wh[0] * target_wh[1] - s_inter;
    let wh_box = [max[2] - min[0], max[3] - min[1]];
    let d_center = [
        (p[0] + p[2]) / 2.0 - (t[0] + t[2]) / 2.0,
        (p[1] + p[3]) / 2.0 - (t[1] + t[3]) / 2.0,
    ];
    Terms {
        iou: 1.0 - s_inter / s_union,
        pred_wh,
        target_wh,
        wh_box,
        s_union,
        s_box: wh_box[0] * wh_box[1],
        l2_box: wh_box[0] * wh_box[0] + wh_box[1] * wh_box[1],
        d_center,
        l2_center: d_center[0] * d_center[0] + d_center[1] * d_center[1],
    }
}

impl IouLoss {
    pub fn new(kind: IouKind, monotonous: Option<bool>) -> IouLoss {
        IouLoss {
            kind,
            monotonous,
            iou_mean: 1.0,
        }
    }

    fn base(&self, x: &Terms) -> f32 {
        match self.kind {
            IouKind::IoU => x.iou,
            IouKind::WIoU => (x.l2_center / x.l2_box).exp() * x.iou,
            IouKind::EIoU => {
                let q = [x.d_center[0] / x.wh_box[0], x.d_center[1] / x.wh_box[1]];
                x.iou + x.l2_center / x.l2_box + q[0] * q[0] + q[1] * q[1]
            }
            IouKind::GIoU => x.iou + (x.s_box - x.s_union) / x.s_box,
            IouKind::DIoU => x.iou + x.l2_center / x.l2_box,
            IouKind::CIoU => {
                let eps = 1e-4;
                let d = (x.pred_wh[0] / (x.pred_wh[1] + eps)).atan()
                    - (x.target_wh[0] / (x.target_wh[1] + eps)).atan();
                let v = 4.0 / std::f32::consts::PI.powi(2) * d * d;
                // eps deviates from the original, which yields NaN (0/0) for identical boxes.
                let alpha = v / (x.iou + v + 1e-9);
                x.iou + x.l2_center / x.l2_box + alpha * v
            }
            IouKind::SIoU => {
                let theta = 4.0;
                let angle = (x.d_center[0].abs().min(x.d_center[1].abs())
                    / (x.l2_center.sqrt() + 1e-4))
                    .asin();
                let angle = (2.0 * angle).sin() - 2.0;
                let dx = angle * (x.d_center[0] / x.wh_box[0]).powi(2);
                let dy = angle * (x.d_center[1] / x.wh_box[1]).powi(2);
                let dist = 2.0 - dx.exp() - dy.exp();
                let d_shape = [
                    (x.pred_wh[0] - x.target_wh[0]).abs(),
                    (x.pred_wh[1] - x.target_wh[1]).abs(),
                ];
                let big = [
                    x.pred_wh[0].max(x.target_wh[0]),
                    x.pred_wh[1].max(x.target_wh[1]),
                ];
                let w = 1.0 - (-d_shape[0] / big[0]).exp();
                let h = 1.0 - (-d_shape[1] / big[1]).exp();
                x.iou + (dist + (w.powf(theta) + h.powf(theta))) / 2.0
            }
        }
    }

    /// Per-pair `(loss, 1 - IoU)`. In `training` mode `iou_mean` is first updated with the batch
    /// mean of `1 - IoU` (exponential moving average), as in the original.
    pub fn forward(
        &mut self,
        pred: &[[f32; 4]],
        target: &[[f32; 4]],
        training: bool,
    ) -> Vec<(f32, f32)> {
        assert_eq!(pred.len(), target.len(), "pred/target length mismatch");
        let all: Vec<Terms> = pred
            .iter()
            .zip(target)
            .map(|(p, t)| terms(*p, *t))
            .collect();
        if training && !all.is_empty() {
            let mean = all.iter().map(|x| x.iou).sum::<f32>() / all.len() as f32;
            self.iou_mean = self.iou_mean * (1.0 - MOMENTUM) + MOMENTUM * mean;
        }
        all.iter()
            .map(|x| {
                let mut loss = self.base(x);
                if let Some(mono) = self.monotonous {
                    let beta = x.iou / self.iou_mean;
                    loss *= if mono {
                        beta.sqrt()
                    } else {
                        beta / (DELTA * ALPHA.powf(beta - DELTA))
                    };
                }
                (loss, x.iou)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [f32; 4] = [0.0, 0.0, 2.0, 2.0];
    const B: [f32; 4] = [1.0, 0.0, 3.0, 2.0]; // half overlap: IoU = 1/3, centre offset 1, enclosing 3x2

    fn one(kind: IouKind, p: [f32; 4], t: [f32; 4]) -> (f32, f32) {
        IouLoss::new(kind, None).forward(&[p], &[t], false)[0]
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    const ALL: [IouKind; 7] = [
        IouKind::IoU,
        IouKind::WIoU,
        IouKind::EIoU,
        IouKind::GIoU,
        IouKind::DIoU,
        IouKind::CIoU,
        IouKind::SIoU,
    ];

    #[test]
    fn identical_boxes_have_zero_loss_for_all_kinds() {
        for k in ALL {
            let (l, i) = one(k, A, A);
            assert!(l.abs() < 1e-5 && i.abs() < 1e-5, "{k:?}: {l} {i}");
        }
    }

    #[test]
    fn disjoint_boxes_lose_everything_and_are_penalised_further() {
        let (p, t) = ([0.0, 0.0, 1.0, 1.0], [3.0, 3.0, 4.0, 4.0]);
        for k in ALL {
            let (l, i) = one(k, p, t);
            close(i, 1.0);
            assert!(l.is_finite(), "{k:?}: {l}");
            // Plain IoU saturates at 1; every other kind adds a distance or shape penalty.
            if k == IouKind::IoU {
                close(l, 1.0);
            } else {
                assert!(l > 1.0, "{k:?}: {l}");
            }
        }
    }

    #[test]
    fn a_contained_box_scores_its_area_ratio_either_way_round() {
        // Quarter the area, concentric: IoU = 1/4, so the term is 3/4 with no centre offset.
        let (small, big) = ([0.5, 0.5, 1.5, 1.5], [0.0, 0.0, 2.0, 2.0]);
        for k in ALL {
            let (inside, around) = (one(k, small, big), one(k, big, small));
            close(inside.1, 0.75);
            close(around.1, 0.75);
            close(inside.0, around.0);
            if k != IouKind::SIoU {
                // The centres coincide and the enclosing box is the larger box, so every
                // distance-based term vanishes and only `1 - IoU` is left.
                close(inside.0, 0.75);
            }
        }
    }

    #[test]
    fn a_zero_area_prediction_scores_as_no_overlap() {
        let (point, t) = ([1.0, 1.0, 1.0, 1.0], A);
        for k in ALL {
            let (l, i) = one(k, point, t);
            close(i, 1.0);
            assert!(l.is_finite() && l >= 1.0, "{k:?}: {l}");
        }
    }

    #[test]
    fn two_zero_area_boxes_are_not_a_number_and_must_be_filtered_first() {
        // Both areas are zero, so the union is zero and `1 - 0/0` is NaN. The caller is
        // responsible for dropping degenerate pairs: the Burn port gives such predictions an
        // L1 pull towards the target instead of running them through this.
        let point = [1.0, 1.0, 1.0, 1.0];
        for k in ALL {
            let (l, i) = one(k, point, point);
            assert!(l.is_nan() && i.is_nan(), "{k:?}: {l} {i}");
        }
    }

    #[test]
    fn an_inverted_prediction_scores_as_no_overlap_but_fools_giou() {
        // `x1 < x0`: the legacy validity test (`|area| > eps`) accepts this, and the box here
        // covers exactly the target's corners. The intersection is empty, so the IoU term is
        // the worst possible for every kind...
        let inverted = [2.0, 2.0, 0.0, 0.0];
        for k in ALL {
            let (l, i) = one(k, inverted, A);
            close(i, 1.0);
            assert!(l.is_finite(), "{k:?}: {l}");
        }
        // ...except that GIoU's enclosing-area term goes negative (the "union" counts the
        // negative-width box twice over), and cancels the IoU term exactly. An inverted box
        // therefore looks *perfect* to GIoU. This is why the port requires positive width and
        // height rather than trusting `|area|`.
        close(one(IouKind::GIoU, inverted, A).0, 0.0);
        assert!(one(IouKind::IoU, inverted, A).0 > 0.9);
    }

    #[test]
    fn closed_form_values_for_half_overlap() {
        let iou = 2.0 / 3.0; // 1 - IoU
        close(one(IouKind::IoU, A, B).0, iou);
        close(one(IouKind::GIoU, A, B).0, iou); // enclosing area equals union here
        close(one(IouKind::DIoU, A, B).0, iou + 1.0 / 13.0);
        close(one(IouKind::EIoU, A, B).0, iou + 1.0 / 13.0 + 1.0 / 9.0);
        close(one(IouKind::WIoU, A, B).0, (1.0f32 / 13.0).exp() * iou);
        close(one(IouKind::IoU, A, B).1, iou);
    }

    #[test]
    fn giou_penalises_disjoint_boxes_beyond_one() {
        let (l, i) = one(IouKind::GIoU, [0.0, 0.0, 1.0, 1.0], [3.0, 3.0, 4.0, 4.0]);
        close(i, 1.0);
        assert!(l > 1.0);
    }

    #[test]
    fn siou_and_ciou_are_finite_and_ordered() {
        for k in [IouKind::SIoU, IouKind::CIoU] {
            let near = one(k, A, [0.1, 0.0, 2.1, 2.0]).0;
            let far = one(k, A, B).0;
            assert!(
                near.is_finite() && far.is_finite() && near < far,
                "{k:?}: {near} {far}"
            );
        }
    }

    #[test]
    fn iou_mean_tracks_batch_mean_only_in_training() {
        let mut l = IouLoss::new(IouKind::IoU, None);
        l.forward(&[A], &[B], false);
        assert_eq!(l.iou_mean, 1.0);
        l.forward(&[A], &[B], true);
        close(l.iou_mean, 0.99 + 0.01 * (2.0 / 3.0));
    }

    #[test]
    fn focusing_rescales_loss() {
        let plain = IouLoss::new(IouKind::IoU, None).forward(&[A], &[B], false)[0].0;
        let mono = IouLoss::new(IouKind::IoU, Some(true)).forward(&[A], &[B], false)[0].0;
        close(mono, plain * (plain / 1.0).sqrt());
        let non = IouLoss::new(IouKind::IoU, Some(false)).forward(&[A], &[B], false)[0].0;
        assert!(non.is_finite() && (non - plain).abs() > 1e-4);
    }
}
