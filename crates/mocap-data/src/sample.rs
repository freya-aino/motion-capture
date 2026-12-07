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

/// Decode an encoded image (JPEG or PNG) to 8-bit RGB. Every reader goes through this, so
/// that a corrupt or truncated image file is reported as [`DataError::Decode`] naming the key.
pub fn decode_rgb(key: &str, bytes: &[u8]) -> Result<ImageBuf, DataError> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| DataError::Decode {
            key: key.into(),
            msg: e.to_string(),
        })?
        .to_rgb8();
    ImageBuf::new(img.width(), img.height(), img.into_raw())
}

/// Whether a landmark was annotated, and if so whether it is visible. The three states are
/// COCO's `v` field; datasets with only a two-state flag use [`Absent`](Visibility::Absent)
/// and [`Visible`](Visibility::Visible).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Visibility {
    /// Not annotated: the coordinates carry no information (COCO `v = 0`).
    #[default]
    Absent,
    /// Annotated but occluded or outside the image (COCO `v = 1`).
    Occluded,
    /// Annotated and visible (COCO `v = 2`).
    Visible,
}

impl Visibility {
    /// COCO's keypoint visibility flag.
    pub fn from_coco(v: f32) -> Result<Visibility, DataError> {
        match v {
            _ if v == 0.0 => Ok(Visibility::Absent),
            _ if v == 1.0 => Ok(Visibility::Occluded),
            _ if v == 2.0 => Ok(Visibility::Visible),
            _ => Err(DataError::Parse {
                what: "keypoint visibility".into(),
                msg: format!("expected 0, 1 or 2, got {v}"),
            }),
        }
    }

    /// True unless the point is unannotated, i.e. the coordinates mean something.
    pub fn is_labelled(self) -> bool {
        self != Visibility::Absent
    }

    /// The same flag as a tensor channel, so that an [`ExampleKeypoints`] row carries the
    /// three states rather than a boolean: `0`, `1`, `2` exactly as COCO writes them.
    pub fn code(self) -> f32 {
        match self {
            Visibility::Absent => 0.0,
            Visibility::Occluded => 1.0,
            Visibility::Visible => 2.0,
        }
    }
}

/// A 2D landmark in the same units as the enclosing [`Sample`]'s boxes (pixels).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub visibility: Visibility,
}

impl Keypoint {
    pub fn new(x: f32, y: f32, visibility: Visibility) -> Keypoint {
        Keypoint { x, y, visibility }
    }

    /// The tight box around the labelled points, or `None` if none are labelled. Several
    /// datasets (MPII) ship no box and are expected to derive one this way.
    pub fn bounds(points: &[Keypoint]) -> Option<BBox> {
        let mut it = points.iter().filter(|k| k.visibility.is_labelled());
        let first = it.next()?;
        let mut b = BBox {
            x0: first.x,
            y0: first.y,
            x1: first.x,
            y1: first.y,
        };
        for k in it {
            b.x0 = b.x0.min(k.x);
            b.y0 = b.y0.min(k.y);
            b.x1 = b.x1.max(k.x);
            b.y1 = b.y1.max(k.y);
        }
        Some(b)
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
    /// Landmarks, one row per entry in `boxes` (empty if the dataset has none). Rows need not
    /// all have the same length when a dataset annotates several landmark sets.
    pub keypoints: Vec<Vec<Keypoint>>,
    /// Which topology `keypoints` are in, as a `mocap_core::topology` /
    /// `mocap_core::flip` id (`coco17`, `wflw98`, `mpii16`, ...). A reader that emits
    /// landmarks **declares** the order they are in, because that order is the only thing a
    /// horizontal flip can permute by; see [`Preprocess`](crate::transform::Preprocess).
    /// `None` for a dataset with no landmarks.
    pub keypoint_topology: Option<&'static str>,
}

impl Sample {
    /// An image with no annotations yet; fields are filled in by the reader.
    pub fn new(id: impl Into<String>, image: ImageBuf) -> Sample {
        Sample {
            id: id.into(),
            image,
            boxes: Vec::new(),
            box_attrs: BTreeMap::new(),
            keypoints: Vec::new(),
            keypoint_topology: None,
        }
    }
}

/// Landmarks on an [`Example`], in the point order of a declared topology.
///
/// **The coordinate space**, stated once because a keypoint in the wrong space is the silent
/// error here: `x` and `y` are normalised to `[0, 1]` of the example's **own** frame, the same
/// space and the same `xyxy` convention as [`Example::boxes`] — so a horizontal flip is
/// `x -> 1 - x` for both. They are **not** clamped to `[0, 1]`: a point annotated outside the
/// image (COCO's `v = 1` allows exactly that) keeps its true position and says so through its
/// visibility, where a clamp would move it to the border and claim it was seen there.
#[derive(Clone, Debug, PartialEq)]
pub struct ExampleKeypoints {
    /// The topology whose point order these rows are in, as a `mocap_core::flip` id. This is
    /// what the flip permutes by, and a topology with no map is refused by name.
    pub topology: &'static str,
    /// `[max_boxes, points, 3]`: `(x, y, visibility)` per point, the visibility channel being
    /// [`Visibility::code`]. A padded box slot is all zeros, which reads back as `points`
    /// [`Absent`](Visibility::Absent) points — the same "no annotation" that a zero-area box
    /// slot means.
    pub points: TensorF32,
}

impl ExampleKeypoints {
    /// Box slots, i.e. the leading axis (always [`Preprocess`](crate::transform::Preprocess)'s
    /// `max_boxes`).
    pub fn slots(&self) -> usize {
        self.points.shape()[0]
    }

    /// Points per box slot.
    pub fn points_per_slot(&self) -> usize {
        self.points.shape()[1]
    }

    /// One point of one slot, decoded back into a [`Keypoint`].
    pub fn keypoint(&self, slot: usize, index: usize) -> Result<Keypoint, DataError> {
        if slot >= self.slots() || index >= self.points_per_slot() {
            return Err(DataError::Shape(format!(
                "{}: no point {index} of slot {slot} in {:?}",
                self.topology,
                self.points.shape()
            )));
        }
        let at = (slot * self.points_per_slot() + index) * 3;
        let row = &self.points.data()[at..at + 3];
        Ok(Keypoint::new(
            row[0],
            row[1],
            Visibility::from_coco(row[2])?,
        ))
    }
}

/// A model-ready item: CHW `f32` image in `[0, 1]` and boxes normalised to `[0, 1]` (xyxy),
/// zero-padded to a fixed slot count. A zero-area slot means "no box". Landmarks ride along in
/// [`ExampleKeypoints`], in the same normalised space, for a dataset that has them.
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub id: String,
    /// `[3, H, W]`
    pub image: TensorF32,
    /// `[max_boxes, 4]`
    pub boxes: TensorF32,
    /// `[max_boxes, points, 3]` plus the topology they are ordered by, or `None` for a dataset
    /// that annotates no landmarks.
    pub keypoints: Option<ExampleKeypoints>,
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
    fn keypoint_bounds_ignore_unlabelled_points() {
        let pts = vec![
            Keypoint::new(10.0, 20.0, Visibility::Visible),
            Keypoint::new(0.0, 0.0, Visibility::Absent),
            Keypoint::new(4.0, 30.0, Visibility::Occluded),
        ];
        assert_eq!(
            Keypoint::bounds(&pts),
            Some(BBox {
                x0: 4.0,
                y0: 20.0,
                x1: 10.0,
                y1: 30.0
            })
        );
        assert_eq!(Keypoint::bounds(&[]), None);
        assert_eq!(
            Keypoint::bounds(&[Keypoint::new(1.0, 1.0, Visibility::Absent)]),
            None
        );
    }

    #[test]
    fn coco_visibility_flag_is_range_checked() {
        assert_eq!(Visibility::from_coco(0.0).unwrap(), Visibility::Absent);
        assert_eq!(Visibility::from_coco(1.0).unwrap(), Visibility::Occluded);
        assert_eq!(Visibility::from_coco(2.0).unwrap(), Visibility::Visible);
        assert!(Visibility::from_coco(3.0).is_err());
        assert!(Visibility::from_coco(-1.0).is_err());
        assert!(Visibility::from_coco(0.5).is_err());
    }

    #[test]
    fn image_size_is_checked() {
        assert!(ImageBuf::new(2, 2, vec![0; 11]).is_err());
        assert!(ImageBuf::new(2, 2, vec![0; 12]).is_ok());
    }
}
