//! Seeded, framework-free augmentations on [`Example`]s (subset of the legacy set; the rest
//! — blur, elastic, posterize — land as needed).

use crate::Example;
use crate::rng::Rng;

#[derive(Clone, Debug, PartialEq)]
pub struct Augment {
    pub hflip_prob: f32,
    /// Additive brightness jitter in `[-b, b]`.
    pub brightness: f32,
    /// Multiplicative contrast jitter in `[1-c, 1+c]` around the image mean.
    pub contrast: f32,
}

impl Augment {
    pub fn apply(&self, ex: &mut Example, rng: &mut Rng) {
        if rng.next_f32() < self.hflip_prob {
            hflip(ex);
        }
        let b = if self.brightness > 0.0 {
            rng.range_f32(-self.brightness, self.brightness)
        } else {
            0.0
        };
        let c = if self.contrast > 0.0 {
            rng.range_f32(1.0 - self.contrast, 1.0 + self.contrast)
        } else {
            1.0
        };
        if b != 0.0 || c != 1.0 {
            let data = ex.image.data_mut();
            let mean = data.iter().sum::<f32>() / data.len() as f32;
            for v in data.iter_mut() {
                *v = ((*v - mean) * c + mean + b).clamp(0.0, 1.0);
            }
        }
    }
}

fn hflip(ex: &mut Example) {
    let s = ex.image.shape().to_vec();
    let w = s[2];
    for row in ex.image.data_mut().chunks_mut(w) {
        row.reverse();
    }
    for b in ex.boxes.data_mut().chunks_mut(4) {
        // Zero-area slots are padding and stay untouched.
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.0 {
            let (x0, x1) = (1.0 - b[2], 1.0 - b[0]);
            b[0] = x0;
            b[2] = x1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TensorF32;

    fn example() -> Example {
        Example {
            id: "e".into(),
            image: TensorF32::new(vec![3, 1, 2], vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]).unwrap(),
            boxes: TensorF32::new(vec![2, 4], vec![0.1, 0.2, 0.4, 0.6, 0.0, 0.0, 0.0, 0.0])
                .unwrap(),
        }
    }

    #[test]
    fn hflip_mirrors_image_and_boxes_but_not_padding() {
        let mut ex = example();
        let aug = Augment {
            hflip_prob: 1.0,
            brightness: 0.0,
            contrast: 0.0,
        };
        aug.apply(&mut ex, &mut Rng::new(0));
        assert_eq!(ex.image.data(), &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        let b = ex.boxes.row(0);
        assert!((b[0] - 0.6).abs() < 1e-6 && (b[2] - 0.9).abs() < 1e-6);
        assert_eq!(ex.boxes.row(1), &[0.0; 4]);
    }

    #[test]
    fn disabled_augment_is_identity() {
        let mut ex = example();
        Augment {
            hflip_prob: 0.0,
            brightness: 0.0,
            contrast: 0.0,
        }
        .apply(&mut ex, &mut Rng::new(3));
        assert_eq!(ex, example());
    }

    #[test]
    fn jitter_stays_in_range_and_is_seeded() {
        let aug = Augment {
            hflip_prob: 0.0,
            brightness: 0.3,
            contrast: 0.3,
        };
        let (mut a, mut b) = (example(), example());
        aug.apply(&mut a, &mut Rng::new(9));
        aug.apply(&mut b, &mut Rng::new(9));
        assert_eq!(a, b);
        assert!(a.image.data().iter().all(|v| (0.0..=1.0).contains(v)));
    }
}
