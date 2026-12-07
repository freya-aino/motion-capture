//! Conversion from raw [`Sample`]s to model-ready [`Example`]s, entirely on primitives.

use crate::augment::Augmentations;
use crate::rng::Rng;
use crate::{DataError, Dataset, Example, ExampleKeypoints, ImageBuf, Sample, TensorF32};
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
            keypoints: self.keypoints(sample)?,
        })
    }

    /// `sample`'s landmarks in the [`Example`] space, or `None` if it has none.
    ///
    /// The whole image is resized, so the pixel-to-normalised map is a pure scale by the
    /// *source* dimensions — the same one the boxes above use, which is why the two end up in
    /// one space. There is no crop or pad stage in this struct: were one added it would have
    /// to appear here as well as in the box loop, and a keypoint left on the old frame is the
    /// error this module is arranged to make impossible to write by accident.
    ///
    /// An **empty** row is a box with no landmark annotation (COCO's detection-only instances
    /// sit beside its annotated ones in one image) and becomes a row of unannotated points,
    /// which is what it means; a sample whose rows are *all* empty has no landmarks at all.
    ///
    /// Three things are refused rather than guessed at, each naming the sample:
    /// landmarks with no declared topology (nothing could flip them), two non-empty rows of
    /// different lengths (the output is one tensor, so one point count), and more landmark
    /// rows than there are boxes (the rows are per box by definition, so a longer list is a
    /// reader that lost the pairing).
    fn keypoints(&self, sample: &Sample) -> Result<Option<ExampleKeypoints>, DataError> {
        if sample.keypoints.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let topology = sample.keypoint_topology.ok_or_else(|| DataError::Parse {
            what: format!("{}: keypoints", sample.id),
            msg: "the sample carries landmarks but declares no topology, so nothing states \
                  what order they are in"
                .into(),
        })?;
        let points = sample.keypoints.iter().map(Vec::len).max().unwrap_or(0);
        for (row, kps) in sample.keypoints.iter().enumerate() {
            if !kps.is_empty() && kps.len() != points {
                return Err(DataError::Shape(format!(
                    "{}: landmark row {row} has {} points, another has {points}",
                    sample.id,
                    kps.len()
                )));
            }
        }
        if sample.keypoints.len() > sample.boxes.len() {
            return Err(DataError::Shape(format!(
                "{}: {} landmark rows for {} boxes",
                sample.id,
                sample.keypoints.len(),
                sample.boxes.len()
            )));
        }
        let (iw, ih) = (sample.image.width as f32, sample.image.height as f32);
        let mut out = vec![0f32; self.max_boxes * points * 3];
        for (slot, row) in sample.keypoints.iter().take(self.max_boxes).enumerate() {
            for (i, k) in row.iter().enumerate() {
                let at = (slot * points + i) * 3;
                // Unclamped: see `ExampleKeypoints`. An unannotated point's coordinates carry
                // no information, so they are written as the origin rather than scaled.
                out[at..at + 3].copy_from_slice(&if k.visibility.is_labelled() {
                    [k.x / iw, k.y / ih, k.visibility.code()]
                } else {
                    [0.0, 0.0, 0.0]
                });
            }
        }
        Ok(Some(ExampleKeypoints {
            topology,
            points: TensorF32::new(vec![self.max_boxes, points, 3], out)?,
        }))
    }
}

/// Dataset view applying [`Preprocess`] and optional seeded augmentation. Augmentation depends
/// only on `(seed, epoch, index)`, so runs are reproducible regardless of worker scheduling.
pub struct Preprocessed<D> {
    inner: D,
    preprocess: Preprocess,
    augment: Option<(Augmentations, u64)>,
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

    /// Takes anything that converts into an [`Augmentations`] pipeline, which includes the
    /// flip-and-jitter [`Augment`](crate::augment::Augment) on its own.
    pub fn with_augment(mut self, augment: impl Into<Augmentations>, seed: u64) -> Preprocessed<D> {
        self.augment = Some((augment.into(), seed));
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
            aug.apply(&mut ex, &mut rng)?;
        }
        Ok(ex)
    }

    fn set_epoch(&self, epoch: u64) {
        self.epoch.store(epoch, Ordering::Relaxed);
        self.inner.set_epoch(epoch);
    }

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // Preprocessing changes the keypoints' space, never their order, and augmentation
        // permutes within one topology; so the declaration passes through.
        self.inner.keypoint_topologies()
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
    use crate::{BBox, Keypoint, Visibility};
    use std::collections::BTreeMap;

    fn sample() -> Sample {
        Sample {
            id: "s".into(),
            image: ImageBuf::filled(40, 20, [255, 0, 128]),
            boxes: vec![BBox::from_xywh(10.0, 5.0, 20.0, 10.0)],
            box_attrs: BTreeMap::new(),
            keypoints: Vec::new(),
            keypoint_topology: None,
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

    /// The same sample with CelebA's five landmarks on its one box: a visible eye pair, an
    /// occluded nose, and two unannotated mouth corners.
    fn landmarked() -> Sample {
        let mut s = sample();
        s.keypoint_topology = Some(mocap_core::flip::CELEBA_5);
        s.keypoints = vec![vec![
            Keypoint::new(10.0, 5.0, Visibility::Visible),
            Keypoint::new(30.0, 5.0, Visibility::Visible),
            Keypoint::new(20.0, 10.0, Visibility::Occluded),
            Keypoint::new(0.0, 0.0, Visibility::Absent),
            Keypoint::new(0.0, 0.0, Visibility::Absent),
        ]];
        s
    }

    #[test]
    fn keypoints_are_normalised_to_the_examples_own_frame() {
        // The coordinate space, pinned: `[0, 1]` of the example's frame, the same space as
        // the boxes — so the *output* size does not appear in the numbers at all. A keypoint
        // left in source pixels, or scaled to output pixels, fails this.
        let s = landmarked();
        for size in [(8, 8), (64, 16)] {
            let ex = Preprocess {
                image_size: size,
                max_boxes: 2,
            }
            .apply(&s)
            .unwrap();
            let kps = ex.keypoints.as_ref().unwrap();
            assert_eq!(kps.topology, mocap_core::flip::CELEBA_5);
            assert_eq!(kps.points.shape(), &[2, 5, 3]);
            // (10, 5) px of a 40x20 image.
            assert_eq!(
                kps.keypoint(0, 0).unwrap(),
                Keypoint::new(0.25, 0.25, Visibility::Visible),
                "{size:?}"
            );
            assert_eq!(
                kps.keypoint(0, 2).unwrap(),
                Keypoint::new(0.5, 0.5, Visibility::Occluded)
            );
            // The three states survive, and an unannotated point is the origin rather than a
            // scaled coordinate that would read as a position.
            assert_eq!(
                kps.keypoint(0, 3).unwrap(),
                Keypoint::new(0.0, 0.0, Visibility::Absent)
            );
            // The padded box slot is unannotated throughout, as its zero-area box is.
            for i in 0..5 {
                assert_eq!(kps.keypoint(1, i).unwrap().visibility, Visibility::Absent);
            }
        }
    }

    #[test]
    fn a_keypoint_outside_the_image_keeps_its_position() {
        // Boxes are clamped to the frame; keypoints are not. COCO's `v = 1` is explicitly
        // "annotated but outside the image", and clamping would claim it was seen at the
        // border.
        let mut s = landmarked();
        s.keypoints[0][0] = Keypoint::new(-4.0, 25.0, Visibility::Occluded);
        let ex = Preprocess {
            image_size: (8, 8),
            max_boxes: 1,
        }
        .apply(&s)
        .unwrap();
        let k = ex.keypoints.unwrap().keypoint(0, 0).unwrap();
        assert!(
            (k.x + 0.1).abs() < 1e-6 && (k.y - 1.25).abs() < 1e-6,
            "{k:?}"
        );
    }

    #[test]
    fn a_sample_with_no_landmarks_has_none() {
        let ex = Preprocess {
            image_size: (4, 4),
            max_boxes: 1,
        }
        .apply(&sample())
        .unwrap();
        assert!(ex.keypoints.is_none());
        // An instance with no landmark annotation beside ones that have them (COCO does this)
        // becomes a row of unannotated points, not a refusal.
        let mut mixed = landmarked();
        mixed.boxes.push(BBox::from_xywh(0.0, 0.0, 4.0, 4.0));
        mixed.keypoints.push(Vec::new());
        let ex = Preprocess {
            image_size: (4, 4),
            max_boxes: 2,
        }
        .apply(&mixed)
        .unwrap();
        let kps = ex.keypoints.unwrap();
        assert_eq!(kps.points.shape(), &[2, 5, 3]);
        assert_eq!(kps.keypoint(1, 0).unwrap().visibility, Visibility::Absent);
    }

    #[test]
    fn landmarks_without_a_declared_topology_are_refused() {
        let mut s = landmarked();
        s.keypoint_topology = None;
        let err = Preprocess {
            image_size: (4, 4),
            max_boxes: 1,
        }
        .apply(&s)
        .unwrap_err()
        .to_string();
        assert!(err.contains("declares no topology"), "{err}");
    }

    #[test]
    fn two_point_counts_in_one_sample_are_refused() {
        let mut s = landmarked();
        s.boxes.push(BBox::from_xywh(0.0, 0.0, 4.0, 4.0));
        s.keypoints
            .push(vec![Keypoint::new(1.0, 1.0, Visibility::Visible)]);
        let err = Preprocess {
            image_size: (4, 4),
            max_boxes: 2,
        }
        .apply(&s)
        .unwrap_err()
        .to_string();
        assert!(err.contains("1 points") && err.contains("5"), "{err}");
    }

    #[test]
    fn more_landmark_rows_than_boxes_is_refused() {
        let mut s = landmarked();
        s.keypoints.push(s.keypoints[0].clone());
        let err = Preprocess {
            image_size: (4, 4),
            max_boxes: 2,
        }
        .apply(&s)
        .unwrap_err()
        .to_string();
        assert!(err.contains("2 landmark rows for 1 boxes"), "{err}");
    }

    #[test]
    fn a_flipped_sample_comes_out_of_the_dataset_view_permuted() {
        // End to end through the view a training run uses: a left eye at index 0 lands on the
        // index `celeba5` calls the right eye, mirrored.
        struct One(Sample);
        impl Dataset for One {
            type Item = Sample;
            fn len(&self) -> usize {
                1
            }
            fn get(&self, _: usize) -> Result<Sample, DataError> {
                Ok(self.0.clone())
            }
        }
        let view = Preprocessed::new(
            One(landmarked()),
            Preprocess {
                image_size: (8, 8),
                max_boxes: 1,
            },
        )
        .with_augment(crate::augment::Stage::HFlip { prob: 1.0 }, 7);
        let kps = view.get(0).unwrap().keypoints.unwrap();
        assert_eq!(
            kps.keypoint(0, 1).unwrap(),
            Keypoint::new(0.75, 0.25, Visibility::Visible),
            "the left eye did not land on the right eye's index"
        );
    }
}
