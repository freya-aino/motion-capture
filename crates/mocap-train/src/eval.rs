//! Detection metrics on plain boxes, independent of any framework.

use mocap_data::{BBox, TensorF32};

/// Slots with area at or below this are padding / invalid predictions.
pub const MIN_AREA: f32 = 1e-9;

/// Boxes of one sample from its `[M, 4]` slot rows, dropping zero-area slots.
pub fn slots_to_boxes(row: &[f32]) -> Vec<BBox> {
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|c| BBox::from_array(*c))
        .filter(|b| b.area() > MIN_AREA)
        .collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DetectionMetrics {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
    iou_sum: f64,
}

impl DetectionMetrics {
    pub fn precision(&self) -> f32 {
        ratio(self.tp, self.tp + self.fp)
    }

    pub fn recall(&self) -> f32 {
        ratio(self.tp, self.tp + self.fn_)
    }

    pub fn f1(&self) -> f32 {
        let (p, r) = (self.precision(), self.recall());
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }

    /// Mean IoU over matched pairs.
    pub fn mean_matched_iou(&self) -> f32 {
        if self.tp == 0 {
            0.0
        } else {
            (self.iou_sum / self.tp as f64) as f32
        }
    }

    pub fn merge(&mut self, other: DetectionMetrics) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fn_ += other.fn_;
        self.iou_sum += other.iou_sum;
    }
}

fn ratio(a: usize, b: usize) -> f32 {
    if b == 0 { 0.0 } else { a as f32 / b as f32 }
}

/// Greedy one-to-one matching by descending IoU; a pair counts when `IoU >= threshold`.
/// The model emits unranked slots (no scores), so there is no AP — this reports precision,
/// recall and F1 at a fixed threshold.
pub fn match_boxes(pred: &[BBox], gt: &[BBox], threshold: f32) -> DetectionMetrics {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (i, p) in pred.iter().enumerate() {
        for (j, g) in gt.iter().enumerate() {
            let iou = p.iou(*g);
            if iou >= threshold {
                pairs.push((iou, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut used_p, mut used_g) = (vec![false; pred.len()], vec![false; gt.len()]);
    let mut m = DetectionMetrics::default();
    for (iou, i, j) in pairs {
        if !used_p[i] && !used_g[j] {
            used_p[i] = true;
            used_g[j] = true;
            m.tp += 1;
            m.iou_sum += iou as f64;
        }
    }
    m.fp = pred.len() - m.tp;
    m.fn_ = gt.len() - m.tp;
    m
}

/// Metrics over a whole batch of `[N, M, 4]` predictions and targets.
pub fn evaluate_batch(pred: &TensorF32, target: &TensorF32, threshold: f32) -> DetectionMetrics {
    let mut total = DetectionMetrics::default();
    for i in 0..pred.shape()[0] {
        total.merge(match_boxes(
            &slots_to_boxes(pred.row(i)),
            &slots_to_boxes(target.row(i)),
            threshold,
        ));
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(x: f32, y: f32, w: f32, h: f32) -> BBox {
        BBox::from_xywh(x, y, w, h)
    }

    #[test]
    fn perfect_prediction() {
        let g = [b(0.0, 0.0, 1.0, 1.0), b(2.0, 2.0, 1.0, 1.0)];
        let m = match_boxes(&g, &g, 0.5);
        assert_eq!((m.tp, m.fp, m.fn_), (2, 0, 0));
        assert_eq!(
            (m.precision(), m.recall(), m.f1(), m.mean_matched_iou()),
            (1.0, 1.0, 1.0, 1.0)
        );
    }

    #[test]
    fn misses_and_false_positives() {
        let g = [b(0.0, 0.0, 1.0, 1.0), b(5.0, 5.0, 1.0, 1.0)];
        let p = [b(0.0, 0.0, 1.0, 1.0), b(9.0, 9.0, 1.0, 1.0)];
        let m = match_boxes(&p, &g, 0.5);
        assert_eq!((m.tp, m.fp, m.fn_), (1, 1, 1));
        assert_eq!(m.f1(), 0.5);
    }

    #[test]
    fn matching_is_one_to_one() {
        let g = [b(0.0, 0.0, 1.0, 1.0)];
        let p = [b(0.0, 0.0, 1.0, 1.0), b(0.0, 0.0, 1.0, 1.0)];
        let m = match_boxes(&p, &g, 0.5);
        assert_eq!((m.tp, m.fp, m.fn_), (1, 1, 0));
    }

    #[test]
    fn padding_slots_are_ignored() {
        let t =
            TensorF32::new(vec![1, 2, 4], vec![0.1, 0.1, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let m = evaluate_batch(&t, &t, 0.5);
        assert_eq!((m.tp, m.fp, m.fn_), (1, 0, 0));
    }
}
