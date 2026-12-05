//! Conversion from raw [`Sample`]s to model-ready [`Example`]s, entirely on primitives.

use crate::augment::Augment;
use crate::rng::Rng;
use crate::{DataError, Dataset, Example, ImageBuf, Sample, TensorF32};
use image::imageops::{self, FilterType};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Debug, PartialEq)]
pub struct Preprocess {
    /// Output `(width, height)`.
    pub image_size: (u32, u32),
    /// Number of box slots; extra boxes are dropped, missing ones zero-padded.
    pub max_boxes: usize,
}

impl Preprocess {
    pub fn apply(&self, sample: &Sample) -> Result<Example, DataError> {
        let (w, h) = self.image_size;
        let src = image::RgbImage::from_raw(
            sample.image.width,
            sample.image.height,
            sample.image.data.clone(),
        )
        .ok_or_else(|| DataError::Shape(format!("{}: inconsistent image buffer", sample.id)))?;
        // Triangle filter averages source pixels when downscaling (the legacy code used antialiased resize).
        let resized = imageops::resize(&src, w, h, FilterType::Triangle);

        let plane = (w * h) as usize;
        let mut chw = vec![0f32; 3 * plane];
        for (i, px) in resized.pixels().enumerate() {
            for c in 0..3 {
                chw[c * plane + i] = px.0[c] as f32 / 255.0;
            }
        }

        let (iw, ih) = (sample.image.width as f32, sample.image.height as f32);
        let mut boxes = vec![0f32; self.max_boxes * 4];
        for (slot, b) in sample.boxes.iter().take(self.max_boxes).enumerate() {
            let n = [
                (b.x0 / iw).clamp(0.0, 1.0),
                (b.y0 / ih).clamp(0.0, 1.0),
                (b.x1 / iw).clamp(0.0, 1.0),
                (b.y1 / ih).clamp(0.0, 1.0),
            ];
            boxes[slot * 4..slot * 4 + 4].copy_from_slice(&n);
        }

        Ok(Example {
            id: sample.id.clone(),
            image: TensorF32::new(vec![3, h as usize, w as usize], chw)?,
            boxes: TensorF32::new(vec![self.max_boxes, 4], boxes)?,
        })
    }
}

/// Dataset view applying [`Preprocess`] and optional seeded augmentation. Augmentation depends
/// only on `(seed, epoch, index)`, so runs are reproducible regardless of worker scheduling.
pub struct Preprocessed<D> {
    inner: D,
    preprocess: Preprocess,
    augment: Option<(Augment, u64)>,
    epoch: AtomicU64,
}

impl<D: Dataset<Item = Sample>> Preprocessed<D> {
    pub fn new(inner: D, preprocess: Preprocess) -> Preprocessed<D> {
        Preprocessed {
            inner,
            preprocess,
            augment: None,
            epoch: AtomicU64::new(0),
        }
    }

    pub fn with_augment(mut self, augment: Augment, seed: u64) -> Preprocessed<D> {
        self.augment = Some((augment, seed));
        self
    }
}

impl<D: Dataset<Item = Sample>> Dataset for Preprocessed<D> {
    type Item = Example;

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> Result<Example, DataError> {
        let mut ex = self.preprocess.apply(&self.inner.get(index)?)?;
        if let Some((aug, seed)) = &self.augment {
            let mut rng =
                Rng::from_parts(&[*seed, self.epoch.load(Ordering::Relaxed), index as u64]);
            aug.apply(&mut ex, &mut rng);
        }
        Ok(ex)
    }

    fn set_epoch(&self, epoch: u64) {
        self.epoch.store(epoch, Ordering::Relaxed);
        self.inner.set_epoch(epoch);
    }
}

/// Convert a CHW float image back to 8-bit HWC (for debugging / visualisation).
pub fn to_image_buf(chw: &TensorF32) -> Result<ImageBuf, DataError> {
    let s = chw.shape();
    if s.len() != 3 || s[0] != 3 {
        return Err(DataError::Shape(format!("expected [3, H, W], got {s:?}")));
    }
    let (h, w) = (s[1], s[2]);
    let plane = h * w;
    let mut data = vec![0u8; 3 * plane];
    for i in 0..plane {
        for c in 0..3 {
            data[i * 3 + c] = (chw.data()[c * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    ImageBuf::new(w as u32, h as u32, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BBox;
    use std::collections::BTreeMap;

    fn sample() -> Sample {
        Sample {
            id: "s".into(),
            image: ImageBuf::filled(40, 20, [255, 0, 128]),
            boxes: vec![BBox::from_xywh(10.0, 5.0, 20.0, 10.0)],
            box_attrs: BTreeMap::new(),
            keypoints: Vec::new(),
        }
    }

    #[test]
    fn normalises_boxes_and_pads() {
        let p = Preprocess {
            image_size: (8, 8),
            max_boxes: 3,
        };
        let ex = p.apply(&sample()).unwrap();
        assert_eq!(ex.image.shape(), &[3, 8, 8]);
        assert_eq!(ex.boxes.shape(), &[3, 4]);
        assert_eq!(ex.boxes.row(0), &[0.25, 0.25, 0.75, 0.75]);
        assert_eq!(ex.boxes.row(1), &[0.0; 4]);
    }

    #[test]
    fn channels_are_planar_and_scaled() {
        let p = Preprocess {
            image_size: (4, 4),
            max_boxes: 1,
        };
        let ex = p.apply(&sample()).unwrap();
        let d = ex.image.data();
        assert!((d[0] - 1.0).abs() < 1e-5); // R plane
        assert!(d[16].abs() < 1e-5); // G plane
        assert!((d[32] - 128.0 / 255.0).abs() < 1e-2); // B plane
    }

    #[test]
    fn truncates_extra_boxes() {
        let mut s = sample();
        s.boxes = vec![BBox::from_xywh(0.0, 0.0, 10.0, 10.0); 5];
        let ex = Preprocess {
            image_size: (4, 4),
            max_boxes: 2,
        }
        .apply(&s)
        .unwrap();
        assert_eq!(ex.boxes.shape(), &[2, 4]);
    }

    #[test]
    fn roundtrip_to_image_buf() {
        let ex = Preprocess {
            image_size: (4, 4),
            max_boxes: 1,
        }
        .apply(&sample())
        .unwrap();
        let img = to_image_buf(&ex.image).unwrap();
        assert_eq!((img.width, img.height), (4, 4));
        assert_eq!(&img.data[0..3], &[255, 0, 128]);
    }
}
