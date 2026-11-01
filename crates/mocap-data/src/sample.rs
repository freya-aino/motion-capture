use crate::{DataError, TensorF32};
use std::collections::BTreeMap;

/// 8-bit RGB image, row-major HWC.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageBuf {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl ImageBuf {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<ImageBuf, DataError> {
        let need = width as usize * height as usize * 3;
        if data.len() != need {
            return Err(DataError::Shape(format!(
                "{width}x{height} RGB needs {need} bytes, got {}",
                data.len()
            )));
        }
        Ok(ImageBuf {
            width,
            height,
            data,
        })
    }

    pub fn filled(width: u32, height: u32, rgb: [u8; 3]) -> ImageBuf {
        let data = rgb
            .iter()
            .copied()
            .cycle()
            .take(width as usize * height as usize * 3)
            .collect();
        ImageBuf {
            width,
            height,
            data,
        }
    }
}

/// Axis-aligned box, `x0 <= x1`, `y0 <= y1`. Units depend on context (pixels or normalised).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl BBox {
    pub fn from_xywh(x: f32, y: f32, w: f32, h: f32) -> BBox {
        BBox {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        }
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.x0, self.y0, self.x1, self.y1]
    }

    pub fn from_array(a: [f32; 4]) -> BBox {
        BBox {
            x0: a[0],
            y0: a[1],
            x1: a[2],
            y1: a[3],
        }
    }

    pub fn width(self) -> f32 {
        self.x1 - self.x0
    }

    pub fn height(self) -> f32 {
        self.y1 - self.y0
    }

    pub fn area(self) -> f32 {
        self.width().max(0.0) * self.height().max(0.0)
    }

    pub fn iou(self, other: BBox) -> f32 {
        let iw = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let ih = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        let inter = iw * ih;
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
}

/// A decoded dataset item in its original units (pixel coordinates).
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub id: String,
    pub image: ImageBuf,
    pub boxes: Vec<BBox>,
    /// Per-box integer attributes by name; each vector has one entry per box.
    pub box_attrs: BTreeMap<String, Vec<u8>>,
}

/// A model-ready item: CHW `f32` image in `[0, 1]` and boxes normalised to `[0, 1]` (xyxy),
/// zero-padded to a fixed slot count. A zero-area slot means "no box".
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub id: String,
    /// `[3, H, W]`
    pub image: TensorF32,
    /// `[max_boxes, 4]`
    pub boxes: TensorF32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_of_identical_boxes_is_one() {
        let b = BBox::from_xywh(0.0, 0.0, 2.0, 2.0);
        assert_eq!(b.iou(b), 1.0);
    }

    #[test]
    fn iou_of_half_overlap() {
        let a = BBox::from_xywh(0.0, 0.0, 2.0, 2.0);
        let b = BBox::from_xywh(1.0, 0.0, 2.0, 2.0);
        assert!((a.iou(b) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn iou_of_disjoint_or_degenerate_is_zero() {
        let a = BBox::from_xywh(0.0, 0.0, 1.0, 1.0);
        assert_eq!(a.iou(BBox::from_xywh(5.0, 5.0, 1.0, 1.0)), 0.0);
        assert_eq!(BBox::default().iou(BBox::default()), 0.0);
    }

    #[test]
    fn image_size_is_checked() {
        assert!(ImageBuf::new(2, 2, vec![0; 11]).is_err());
        assert!(ImageBuf::new(2, 2, vec![0; 12]).is_ok());
    }
}
