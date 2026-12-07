//! Seeded, framework-free augmentations on [`Example`]s.
//!
//! Every augmentation here is one of exactly two kinds, and the kind is a statement about the
//! **annotations**, not about the pixels:
//!
//! - **Photometric** ([`Blur`], [`Posterize`], [`Sharpness`], [`AutoContrast`], and the
//!   brightness/contrast jitter of [`Augment`]): the geometry is untouched, so boxes and
//!   keypoints must come out *bit-identical*. A test asserts that for every photometric stage
//!   by iterating them, so an added one is covered without touching the test.
//! - **Geometric** ([`Stage::HFlip`], [`Elastic`]): the pixels move, so the annotations move
//!   with them or the sample is a mislabelled sample. [`Stage::transforms_annotations`] is the
//!   declaration, and the tests below assert each one's effect on boxes *and* on keypoints —
//!   a test that only checks pixels does not catch a box left behind.
//!
//! The horizontal flip is itself two operations ([`mocap_core::flip`]): mirroring the
//! coordinates, and **permuting the indices** by the sample's topology. Mirroring without
//! permuting turns a left wrist into a right wrist at the same place, which is a label that
//! trains handedness backwards, so a topology with no flip map is refused by name instead.
//!
//! Nothing here is cacheable, and that is `mocap-train`'s rule, not a note: a `CacheKey`
//! declaring an augmentation is refused outright, because an augmented input changes every
//! epoch and its features are therefore not a function of the sample. Adding stages adds
//! nothing to cache.

use crate::rng::Rng;
use crate::{DataError, Example};

/// The flip-and-colour-jitter stage, kept as its own type because it is what callers
/// configure today; `impl From<Augment> for Augmentations` expands it into the pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Augment {
    pub hflip_prob: f32,
    /// Additive brightness jitter in `[-b, b]`.
    pub brightness: f32,
    /// Multiplicative contrast jitter in `[1-c, 1+c]` around the image mean.
    pub contrast: f32,
}

impl Augment {
    /// Apply just this stage pair, for a caller that wants nothing else.
    pub fn apply(&self, ex: &mut Example, rng: &mut Rng) -> Result<(), DataError> {
        Augmentations::from(self.clone()).apply(ex, rng)
    }
}

/// Gaussian blur with a separable kernel of radius `ceil(3 * sigma)`, edges clamped.
/// Photometric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blur {
    pub prob: f32,
    pub sigma: f32,
}

/// Quantise each channel to `bits` bits, as PIL's `posterize` does on 8-bit values.
/// Photometric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Posterize {
    pub prob: f32,
    /// `1..=8`; 8 is the identity.
    pub bits: u8,
}

/// Unsharp mask against a 3-tap smoothing: `out = blurred + factor * (orig - blurred)`, so
/// `factor = 1` is the identity, `> 1` sharpens and `< 1` softens. Photometric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sharpness {
    pub prob: f32,
    pub factor: f32,
}

/// Stretch each channel's own `[min, max]` to `[0, 1]`; a flat channel is left alone rather
/// than amplified. Photometric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoContrast {
    pub prob: f32,
}

/// Non-affine elastic deformation by a smooth, **invertible** displacement field.
///
/// # Why this field and not Gaussian-smoothed noise
///
/// Elastic is the awkward augmentation for annotations: it moves pixels non-affinely, so a
/// keypoint's new position is defined only if the *same* displacement field is sampled at the
/// keypoint. The image is resampled the usual way round — destination pixel `q` reads the
/// source at `q + d(q)` — which means content at source `s` lands at `q = (I + d)^-1 (s)`, so
/// a keypoint needs the field's **inverse**, and a Gaussian-smoothed random field has no
/// bound that says it has one. Fold the field and two source points land on one destination;
/// carrying a keypoint through is then not merely approximate, it is undefined.
///
/// So the field is chosen to be invertible by construction instead:
///
/// ```text
/// d_x(x, y) = amplitude * sin(2*pi * frequency * y/h + phase_x)
/// d_y(x, y) = amplitude * sin(2*pi * frequency * x/w + phase_y)
/// ```
///
/// with random phases. Its Jacobian is off-diagonal with entries bounded by
/// `2*pi * amplitude * frequency / min(w, h)`, so that quantity is a Lipschitz constant for
/// `d`; while it is below 1, `I + d` is injective and the inverse is the limit of
/// `q <- s - d(q)`, which converges geometrically at that rate (Banach). [`MAX_LIPSCHITZ`]
/// holds the configuration to half of the bound, and a configuration that would exceed it is
/// **refused** naming the numbers rather than quietly producing keypoints that are stale.
/// Keypoints therefore move exactly, to within [`INVERSE_TOLERANCE`] pixels.
///
/// **Boxes are the conservative hull, not a tight one.** A warped box is not a box, and the
/// extremes of its image need not be at its corners; what the bound does give is that no
/// point moves further than `amplitude`, so the box grown by `amplitude` on every side
/// contains the deformed content. That is what this applies, and a test pins that it grows by
/// exactly that and that a moved keypoint stays inside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elastic {
    pub prob: f32,
    /// Peak displacement, in pixels of the example's own frame.
    pub amplitude: f32,
    /// Cycles of the field across the image, per axis.
    pub frequency: f32,
}

/// The largest Lipschitz constant [`Elastic`] accepts: half of the 1 that invertibility
/// needs, so the inverse iteration converges by at least a factor of two per step.
pub const MAX_LIPSCHITZ: f32 = 0.5;

/// How closely a keypoint's inverse is solved, in pixels. At [`MAX_LIPSCHITZ`] the iteration
/// below reaches this in well under 64 steps for any amplitude a sane frame carries.
pub const INVERSE_TOLERANCE: f32 = 1e-5;

/// One augmentation, with its own probability. The variants are grouped by what they do to
/// the annotations, which [`Stage::transforms_annotations`] declares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    /// Mirror the image, the boxes and the keypoints — the last by permuting indices through
    /// [`mocap_core::flip`] as well as mirroring coordinates.
    HFlip {
        prob: f32,
    },
    /// Additive brightness and multiplicative contrast jitter, drawn per call.
    Jitter {
        brightness: f32,
        contrast: f32,
    },
    Blur(Blur),
    Posterize(Posterize),
    Sharpness(Sharpness),
    AutoContrast(AutoContrast),
    Elastic(Elastic),
}

impl Stage {
    /// Whether this stage moves pixels, and so must move boxes and keypoints with them. The
    /// photometric stages answer `false` and are asserted to leave annotations untouched.
    pub fn transforms_annotations(self) -> bool {
        matches!(self, Stage::HFlip { .. } | Stage::Elastic(_))
    }

    /// The name used in errors (and the natural one for a `CacheKey`, which refuses it).
    pub fn name(self) -> &'static str {
        match self {
            Stage::HFlip { .. } => "hflip",
            Stage::Jitter { .. } => "jitter",
            Stage::Blur(_) => "blur",
            Stage::Posterize(_) => "posterize",
            Stage::Sharpness(_) => "sharpness",
            Stage::AutoContrast(_) => "autocontrast",
            Stage::Elastic(_) => "elastic",
        }
    }

    fn apply(self, ex: &mut Example, rng: &mut Rng) -> Result<(), DataError> {
        match self {
            Stage::HFlip { prob } => {
                if rng.next_f32() < prob {
                    hflip(ex)?;
                }
            }
            Stage::Jitter {
                brightness,
                contrast,
            } => {
                let b = if brightness > 0.0 {
                    rng.range_f32(-brightness, brightness)
                } else {
                    0.0
                };
                let c = if contrast > 0.0 {
                    rng.range_f32(1.0 - contrast, 1.0 + contrast)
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
            Stage::Blur(blur) => {
                if rng.next_f32() < blur.prob && blur.sigma > 0.0 {
                    let (c, h, w) = planes(ex)?;
                    separable(ex.image.data_mut(), c, h, w, &gaussian_kernel(blur.sigma));
                }
            }
            Stage::Posterize(p) => {
                if rng.next_f32() < p.prob {
                    let bits = p.bits.clamp(1, 8);
                    let mask = !0u8 << (8 - bits);
                    for v in ex.image.data_mut() {
                        let q = (v.clamp(0.0, 1.0) * 255.0).round() as u8 & mask;
                        *v = q as f32 / 255.0;
                    }
                }
            }
            Stage::Sharpness(s) => {
                if rng.next_f32() < s.prob {
                    let (c, h, w) = planes(ex)?;
                    let orig = ex.image.data().to_vec();
                    let data = ex.image.data_mut();
                    separable(data, c, h, w, &[0.25, 0.5, 0.25]);
                    for (v, o) in data.iter_mut().zip(&orig) {
                        *v = (*v + s.factor * (o - *v)).clamp(0.0, 1.0);
                    }
                }
            }
            Stage::AutoContrast(a) => {
                if rng.next_f32() < a.prob {
                    let (c, h, w) = planes(ex)?;
                    let plane = h * w;
                    for ch in ex.image.data_mut().chunks_mut(plane).take(c) {
                        let lo = ch.iter().copied().fold(f32::INFINITY, f32::min);
                        let hi = ch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        // A flat channel has no contrast to stretch; stretching it would turn
                        // sensor noise, or nothing at all, into full range.
                        if hi - lo > 1e-6 {
                            for v in ch.iter_mut() {
                                *v = (*v - lo) / (hi - lo);
                            }
                        }
                    }
                }
            }
            Stage::Elastic(e) => {
                if rng.next_f32() < e.prob && e.amplitude > 0.0 {
                    let (phase_x, phase_y) = (
                        rng.range_f32(0.0, std::f32::consts::TAU),
                        rng.range_f32(0.0, std::f32::consts::TAU),
                    );
                    elastic(ex, &e, phase_x, phase_y)?;
                }
            }
        }
        Ok(())
    }
}

/// An ordered augmentation pipeline. Every stage draws from the same seeded [`Rng`] in order,
/// so the whole pipeline depends only on `(seed, epoch, index)` as before.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Augmentations {
    pub stages: Vec<Stage>,
}

impl Augmentations {
    pub fn new(stages: Vec<Stage>) -> Augmentations {
        Augmentations { stages }
    }

    pub fn apply(&self, ex: &mut Example, rng: &mut Rng) -> Result<(), DataError> {
        for stage in &self.stages {
            stage.apply(ex, rng)?;
        }
        Ok(())
    }
}

impl From<Augment> for Augmentations {
    fn from(a: Augment) -> Augmentations {
        Augmentations::new(vec![
            Stage::HFlip { prob: a.hflip_prob },
            Stage::Jitter {
                brightness: a.brightness,
                contrast: a.contrast,
            },
        ])
    }
}

impl From<Stage> for Augmentations {
    fn from(s: Stage) -> Augmentations {
        Augmentations::new(vec![s])
    }
}

fn planes(ex: &Example) -> Result<(usize, usize, usize), DataError> {
    let s = ex.image.shape();
    if s.len() != 3 {
        return Err(DataError::Shape(format!(
            "{}: expected a [C, H, W] image, got {s:?}",
            ex.id
        )));
    }
    Ok((s[0], s[1], s[2]))
}

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil().max(1.0) as usize;
    let mut k: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-(x * x) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// Convolve every plane with `k` along x then y, clamping at the edges (so the mean of a flat
/// image is preserved, which a zero-padded kernel would darken the border of).
fn separable(data: &mut [f32], c: usize, h: usize, w: usize, k: &[f32]) {
    let r = (k.len() / 2) as isize;
    let mut tmp = vec![0f32; data.len()];
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (i, kv) in k.iter().enumerate() {
                    let sx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                    acc += kv * data[(ch * h + y) * w + sx];
                }
                tmp[(ch * h + y) * w + x] = acc;
            }
        }
    }
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (i, kv) in k.iter().enumerate() {
                    let sy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                    acc += kv * tmp[(ch * h + sy) * w + x];
                }
                data[(ch * h + y) * w + x] = acc;
            }
        }
    }
}

/// Mirror image, boxes and keypoints. The keypoint half permutes indices through
/// [`mocap_core::flip`] *and* mirrors coordinates; a topology with no map is refused by name.
fn hflip(ex: &mut Example) -> Result<(), DataError> {
    let (_, _, w) = planes(ex)?;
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
    let Some(kps) = &mut ex.keypoints else {
        return Ok(());
    };
    let map = mocap_core::flip::flip_map(kps.topology).ok_or_else(|| DataError::Parse {
        what: format!("{}: horizontal flip", ex.id),
        msg: format!(
            "topology `{}` has no flip map in mocap_core::flip, so its left and right points \
             cannot be exchanged; mirroring the coordinates alone would relabel every left \
             point as its right counterpart. Known topologies: {}",
            kps.topology,
            mocap_core::flip::ids().collect::<Vec<_>>().join(", ")
        ),
    })?;
    let points = kps.points_per_slot();
    if map.len() != points {
        return Err(DataError::Shape(format!(
            "{}: topology `{}`'s flip map is over {} points, the sample has {points}",
            ex.id,
            kps.topology,
            map.len()
        )));
    }
    for slot in 0..kps.slots() {
        let at = slot * points * 3;
        let row: Vec<[f32; 3]> = kps.points.data()[at..at + points * 3]
            .chunks(3)
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let permuted = map
            .permute(&row)
            .expect("the map's length was just checked against the row's");
        for (i, p) in permuted.iter().enumerate() {
            // An unannotated point is the origin and carries no position, so it is not
            // mirrored: `1 - 0` would plant it on the right edge and look like a reading.
            let mirrored = if p[2] == 0.0 {
                [0.0, 0.0, 0.0]
            } else {
                [1.0 - p[0], p[1], p[2]]
            };
            kps.points.data_mut()[at + i * 3..at + i * 3 + 3].copy_from_slice(&mirrored);
        }
    }
    Ok(())
}

/// Resample the image through the field, grow the boxes by the field's bound, and move every
/// labelled keypoint by the field's inverse at that keypoint. See [`Elastic`].
fn elastic(ex: &mut Example, e: &Elastic, phase_x: f32, phase_y: f32) -> Result<(), DataError> {
    let (c, h, w) = planes(ex)?;
    let (fw, fh) = (w as f32, h as f32);
    let lipschitz =
        std::f32::consts::TAU * e.amplitude * e.frequency / fw.min(fh).max(f32::MIN_POSITIVE);
    if lipschitz > MAX_LIPSCHITZ {
        return Err(DataError::Parse {
            what: format!("{}: elastic", ex.id),
            msg: format!(
                "amplitude {} px at {} cycles over a {w}x{h} frame has Lipschitz constant \
                 {lipschitz:.3}, above the {MAX_LIPSCHITZ} this field is held to; above 1 the \
                 field is not invertible and a keypoint's new position is undefined",
                e.amplitude, e.frequency
            ),
        });
    }
    let field = |x: f32, y: f32| {
        let k = std::f32::consts::TAU * e.frequency;
        (
            e.amplitude * (k * y / fh + phase_x).sin(),
            e.amplitude * (k * x / fw + phase_y).sin(),
        )
    };

    // The image: destination pixel reads the source at `q + d(q)`, bilinear, edges clamped.
    let src = ex.image.data().to_vec();
    let plane = h * w;
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = field(x as f32, y as f32);
                ex.image.data_mut()[ch * plane + y * w + x] = bilinear(
                    &src[ch * plane..(ch + 1) * plane],
                    h,
                    w,
                    x as f32 + dx,
                    y as f32 + dy,
                );
            }
        }
    }

    // The boxes: the conservative hull, grown by the field's bound in normalised units.
    let (gx, gy) = (e.amplitude / fw, e.amplitude / fh);
    for b in ex.boxes.data_mut().chunks_mut(4) {
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.0 {
            b[0] = (b[0] - gx).clamp(0.0, 1.0);
            b[1] = (b[1] - gy).clamp(0.0, 1.0);
            b[2] = (b[2] + gx).clamp(0.0, 1.0);
            b[3] = (b[3] + gy).clamp(0.0, 1.0);
        }
    }

    // The keypoints: the field's inverse, sampled at the keypoint itself.
    if let Some(kps) = &mut ex.keypoints {
        let (slots, points) = (kps.slots(), kps.points_per_slot());
        for i in 0..slots * points {
            let at = i * 3;
            let data = kps.points.data_mut();
            if data[at + 2] == 0.0 {
                continue;
            }
            let (sx, sy) = (data[at] * fw, data[at + 1] * fh);
            let (mut qx, mut qy) = (sx, sy);
            for _ in 0..64 {
                let (dx, dy) = field(qx, qy);
                let (nx, ny) = (sx - dx, sy - dy);
                let step = ((nx - qx).abs()).max((ny - qy).abs());
                qx = nx;
                qy = ny;
                if step < INVERSE_TOLERANCE {
                    break;
                }
            }
            data[at] = qx / fw;
            data[at + 1] = qy / fh;
        }
    }
    Ok(())
}

fn bilinear(plane: &[f32], h: usize, w: usize, x: f32, y: f32) -> f32 {
    let cx = x.clamp(0.0, w as f32 - 1.0);
    let cy = y.clamp(0.0, h as f32 - 1.0);
    let (x0, y0) = (cx.floor() as usize, cy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (cx - x0 as f32, cy - y0 as f32);
    let top = plane[y0 * w + x0] * (1.0 - tx) + plane[y0 * w + x1] * tx;
    let bottom = plane[y1 * w + x0] * (1.0 - tx) + plane[y1 * w + x1] * tx;
    top * (1.0 - ty) + bottom * ty
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExampleKeypoints, Keypoint, TensorF32, Visibility};
    use mocap_core::{flip, topology};

    fn example() -> Example {
        Example {
            id: "e".into(),
            image: TensorF32::new(vec![3, 1, 2], vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]).unwrap(),
            boxes: TensorF32::new(vec![2, 4], vec![0.1, 0.2, 0.4, 0.6, 0.0, 0.0, 0.0, 0.0])
                .unwrap(),
            keypoints: None,
        }
    }

    /// An example with one 17-point `coco17` row, each point at a distinct position so that a
    /// permutation is visible, and one padded slot.
    fn coco_example() -> Example {
        let points = topology::topology(topology::COCO_17).unwrap().len();
        let mut data = vec![0f32; 2 * points * 3];
        for i in 0..points {
            data[i * 3] = 0.01 * i as f32;
            data[i * 3 + 1] = 0.5;
            data[i * 3 + 2] = Visibility::Visible.code();
        }
        // A gradient, not a flat image, so that a photometric stage has something to act on.
        let mut image = TensorF32::zeros(vec![3, 4, 4]);
        let n = image.numel();
        for (i, v) in image.data_mut().iter_mut().enumerate() {
            *v = 0.2 + 0.6 * (i as f32 / n as f32);
        }
        Example {
            id: "c".into(),
            image,
            boxes: TensorF32::new(vec![2, 4], vec![0.1, 0.2, 0.4, 0.6, 0.0, 0.0, 0.0, 0.0])
                .unwrap(),
            keypoints: Some(ExampleKeypoints {
                topology: topology::COCO_17,
                points: TensorF32::new(vec![2, points, 3], data).unwrap(),
            }),
        }
    }

    fn index_of(name: &str) -> usize {
        topology::topology(topology::COCO_17)
            .unwrap()
            .index_of(name)
            .unwrap()
    }

    /// Every stage that declares itself photometric, with settings that actually do something.
    fn photometric() -> Vec<Stage> {
        let all = vec![
            Stage::Jitter {
                brightness: 0.3,
                contrast: 0.3,
            },
            Stage::Blur(Blur {
                prob: 1.0,
                sigma: 1.5,
            }),
            Stage::Posterize(Posterize { prob: 1.0, bits: 2 }),
            Stage::Sharpness(Sharpness {
                prob: 1.0,
                factor: 2.0,
            }),
            Stage::AutoContrast(AutoContrast { prob: 1.0 }),
        ];
        assert!(all.iter().all(|s| !s.transforms_annotations()));
        all
    }

    #[test]
    fn hflip_mirrors_image_and_boxes_but_not_padding() {
        let mut ex = example();
        Augment {
            hflip_prob: 1.0,
            brightness: 0.0,
            contrast: 0.0,
        }
        .apply(&mut ex, &mut Rng::new(0))
        .unwrap();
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
        .apply(&mut ex, &mut Rng::new(3))
        .unwrap();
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
        aug.apply(&mut a, &mut Rng::new(9)).unwrap();
        aug.apply(&mut b, &mut Rng::new(9)).unwrap();
        assert_eq!(a, b);
        assert!(a.image.data().iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn hflip_permutes_keypoint_indices_and_not_only_coordinates() {
        // The whole point of the flip map: the *named* left wrist must come out at the index
        // the topology calls the right wrist. A mirror alone would leave it at its own index,
        // which labels a left wrist as a right one at the mirrored position.
        let (left, right) = (index_of("left_wrist"), index_of("right_wrist"));
        let before = coco_example();
        let source = before
            .keypoints
            .as_ref()
            .unwrap()
            .keypoint(0, left)
            .unwrap();
        let mut ex = before.clone();
        Stage::HFlip { prob: 1.0 }
            .apply(&mut ex, &mut Rng::new(0))
            .unwrap();
        let moved = ex.keypoints.as_ref().unwrap().keypoint(0, right).unwrap();
        assert_eq!(moved.visibility, source.visibility);
        assert!((moved.x - (1.0 - source.x)).abs() < 1e-6, "{moved:?}");
        assert!((moved.y - source.y).abs() < 1e-6);
        // And the index it came from no longer holds it: this is the assertion a
        // mirror-without-permute implementation fails.
        let stayed = ex.keypoints.as_ref().unwrap().keypoint(0, left).unwrap();
        assert!(
            (stayed.x - (1.0 - source.x)).abs() > 1e-3,
            "left index still holds the mirrored left wrist: {stayed:?}"
        );
        assert_ne!(left, right);
    }

    #[test]
    fn hflip_of_keypoints_is_an_involution_and_keeps_padding_absent() {
        let before = coco_example();
        let mut ex = before.clone();
        for _ in 0..2 {
            Stage::HFlip { prob: 1.0 }
                .apply(&mut ex, &mut Rng::new(0))
                .unwrap();
        }
        let (a, b) = (
            ex.keypoints.as_ref().unwrap(),
            before.keypoints.as_ref().unwrap(),
        );
        for (x, y) in a.points.data().iter().zip(b.points.data()) {
            assert!((x - y).abs() < 1e-6);
        }
        // The padded slot was zeros and must still read as unannotated, not as a row of
        // points sitting on the right edge.
        for i in 0..a.points_per_slot() {
            assert_eq!(a.keypoint(1, i).unwrap().visibility, Visibility::Absent);
            assert_eq!(a.keypoint(1, i).unwrap().x, 0.0);
        }
    }

    #[test]
    fn hflip_keeps_an_occluded_point_occluded_and_moves_its_index() {
        let (left, right) = (index_of("left_elbow"), index_of("right_elbow"));
        let mut ex = coco_example();
        {
            let kps = ex.keypoints.as_mut().unwrap();
            let at = left * 3;
            kps.points.data_mut()[at + 2] = Visibility::Occluded.code();
        }
        Stage::HFlip { prob: 1.0 }
            .apply(&mut ex, &mut Rng::new(0))
            .unwrap();
        let kps = ex.keypoints.as_ref().unwrap();
        assert_eq!(
            kps.keypoint(0, right).unwrap().visibility,
            Visibility::Occluded
        );
        assert_eq!(
            kps.keypoint(0, left).unwrap().visibility,
            Visibility::Visible
        );
    }

    #[test]
    fn hflip_refuses_a_topology_with_no_map_by_name() {
        let mut ex = coco_example();
        ex.keypoints.as_mut().unwrap().topology = "hake_whatever";
        let err = Stage::HFlip { prob: 1.0 }
            .apply(&mut ex, &mut Rng::new(0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("hake_whatever"), "{err}");
        assert!(err.contains("coco17"), "lists what it does know: {err}");
    }

    #[test]
    fn hflip_refuses_a_point_count_the_map_is_not_over() {
        let mut ex = coco_example();
        ex.keypoints.as_mut().unwrap().topology = flip::MPII_16;
        let err = Stage::HFlip { prob: 1.0 }
            .apply(&mut ex, &mut Rng::new(0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("mpii16") && err.contains("16"), "{err}");
    }

    #[test]
    fn photometric_stages_leave_boxes_and_keypoints_bit_identical() {
        // The assertion that catches a box left behind: identity of the annotations, not of
        // the pixels, for every stage that declares itself photometric.
        for stage in photometric() {
            let before = coco_example();
            let mut ex = before.clone();
            stage.apply(&mut ex, &mut Rng::new(11)).unwrap();
            assert_eq!(ex.boxes, before.boxes, "{}", stage.name());
            assert_eq!(ex.keypoints, before.keypoints, "{}", stage.name());
            assert_ne!(
                ex.image,
                before.image,
                "{} did nothing, so it proves nothing",
                stage.name()
            );
        }
    }

    /// A gradient image, so every photometric stage above has something to act on.
    fn gradient(ex: &mut Example) {
        let n = ex.image.numel();
        for (i, v) in ex.image.data_mut().iter_mut().enumerate() {
            *v = 0.2 + 0.6 * (i as f32 / n as f32);
        }
    }

    #[test]
    fn blur_averages_and_preserves_a_flat_image() {
        let mut ex = example();
        ex.image = TensorF32::new(vec![1, 1, 3], vec![0.0, 1.0, 0.0]).unwrap();
        Stage::Blur(Blur {
            prob: 1.0,
            sigma: 0.8,
        })
        .apply(&mut ex, &mut Rng::new(1))
        .unwrap();
        let d = ex.image.data();
        assert!(d[1] < 1.0 && d[0] > 0.0, "the spike spread: {d:?}");
        // Edges are clamped, not zero-padded, so a flat image comes out flat.
        let mut flat = example();
        flat.image = TensorF32::new(vec![1, 2, 2], vec![0.5; 4]).unwrap();
        Stage::Blur(Blur {
            prob: 1.0,
            sigma: 2.0,
        })
        .apply(&mut flat, &mut Rng::new(1))
        .unwrap();
        assert!(flat.image.data().iter().all(|v| (v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn posterize_quantises_to_the_declared_levels() {
        let mut ex = example();
        ex.image = TensorF32::new(vec![1, 1, 4], vec![0.0, 0.3, 0.6, 1.0]).unwrap();
        Stage::Posterize(Posterize { prob: 1.0, bits: 2 })
            .apply(&mut ex, &mut Rng::new(1))
            .unwrap();
        // Two bits of an 8-bit value: four levels, 0, 64, 128, 192 over 255.
        for v in ex.image.data() {
            let q = (v * 255.0).round() as u32;
            assert_eq!(q % 64, 0, "{v} is not on a 2-bit level");
        }
        let mut identity = example();
        gradient(&mut identity);
        let before = identity.clone();
        Stage::Posterize(Posterize { prob: 1.0, bits: 8 })
            .apply(&mut identity, &mut Rng::new(1))
            .unwrap();
        assert!(
            identity
                .image
                .data()
                .iter()
                .zip(before.image.data())
                .all(|(a, b)| (a - b).abs() <= 1.0 / 255.0)
        );
    }

    #[test]
    fn sharpness_factor_one_is_the_identity_and_above_one_raises_contrast() {
        let mut ex = example();
        ex.image = TensorF32::new(vec![1, 1, 5], vec![0.5, 0.5, 0.9, 0.5, 0.5]).unwrap();
        let before = ex.clone();
        Stage::Sharpness(Sharpness {
            prob: 1.0,
            factor: 1.0,
        })
        .apply(&mut ex, &mut Rng::new(1))
        .unwrap();
        for (a, b) in ex.image.data().iter().zip(before.image.data()) {
            assert!((a - b).abs() < 1e-6, "factor 1 moved a pixel");
        }
        Stage::Sharpness(Sharpness {
            prob: 1.0,
            factor: 2.0,
        })
        .apply(&mut ex, &mut Rng::new(1))
        .unwrap();
        assert!(ex.image.data()[2] > 0.9, "the peak was not sharpened");
    }

    #[test]
    fn autocontrast_stretches_each_channel_and_leaves_a_flat_one_alone() {
        let mut ex = example();
        ex.image = TensorF32::new(vec![2, 1, 2], vec![0.25, 0.75, /* flat: */ 0.4, 0.4]).unwrap();
        Stage::AutoContrast(AutoContrast { prob: 1.0 })
            .apply(&mut ex, &mut Rng::new(1))
            .unwrap();
        assert_eq!(&ex.image.data()[0..2], &[0.0, 1.0]);
        assert_eq!(&ex.image.data()[2..4], &[0.4, 0.4]);
    }

    /// An example whose field is well within the invertible bound.
    fn elastic_example() -> (Example, Elastic) {
        let mut ex = coco_example();
        ex.image = TensorF32::zeros(vec![1, 32, 32]);
        (
            ex,
            Elastic {
                prob: 1.0,
                amplitude: 1.5,
                frequency: 1.0,
            },
        )
    }

    #[test]
    fn elastic_moves_a_keypoint_to_where_it_moved_that_keypoint_s_pixel() {
        // The assertion that the displacement field is sampled *at the keypoint*: mark the
        // keypoint's own pixel, warp, and the keypoint's new position must be the marked
        // pixel's new position. A stale coordinate fails this by the field's amplitude.
        let (mut ex, e) = elastic_example();
        let (w, h) = (32usize, 32usize);
        let (px, py) = (11usize, 20usize);
        ex.image.data_mut()[py * w + px] = 1.0;
        {
            let kps = ex.keypoints.as_mut().unwrap();
            kps.points.data_mut()[0] = px as f32 / w as f32;
            kps.points.data_mut()[1] = py as f32 / h as f32;
        }
        elastic(&mut ex, &e, 0.3, 1.1).unwrap();
        let k = ex.keypoints.as_ref().unwrap().keypoint(0, 0).unwrap();
        // The brightest pixel of the warped image is where the mark went.
        let (best, _) = ex
            .image
            .data()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        let (bx, by) = ((best % w) as f32, (best / w) as f32);
        assert!(
            (k.x * w as f32 - bx).abs() <= 1.0 && (k.y * h as f32 - by).abs() <= 1.0,
            "keypoint at ({}, {}) but the pixel went to ({bx}, {by})",
            k.x * w as f32,
            k.y * h as f32
        );
        // And it really moved, so the test is not passing on a no-op.
        assert!((bx - px as f32).abs() + (by - py as f32).abs() > 0.5);
    }

    #[test]
    fn elastic_grows_a_box_by_the_field_bound_and_keeps_its_keypoints_inside() {
        let (mut ex, e) = elastic_example();
        let before = ex.boxes.row(0).to_vec();
        // Put the first point in the middle of the box, so "inside" is a real claim.
        {
            let kps = ex.keypoints.as_mut().unwrap();
            kps.points.data_mut()[0] = 0.25;
            kps.points.data_mut()[1] = 0.4;
        }
        elastic(&mut ex, &e, 0.0, 0.0).unwrap();
        let after = ex.boxes.row(0).to_vec();
        let g = e.amplitude / 32.0;
        assert!((after[0] - (before[0] - g)).abs() < 1e-6, "{after:?}");
        assert!((after[2] - (before[2] + g)).abs() < 1e-6);
        assert_eq!(ex.boxes.row(1), &[0.0; 4], "padding stays padding");
        let k = ex.keypoints.as_ref().unwrap().keypoint(0, 0).unwrap();
        assert!(
            k.x >= after[0] && k.x <= after[2] && k.y >= after[1] && k.y <= after[3],
            "{k:?} left the grown box {after:?}"
        );
    }

    #[test]
    fn elastic_leaves_unannotated_points_at_the_origin() {
        let (mut ex, e) = elastic_example();
        {
            // What `Preprocess` writes for a point that was never annotated.
            let kps = ex.keypoints.as_mut().unwrap();
            kps.points.data_mut()[0..3].copy_from_slice(&[0.0, 0.0, 0.0]);
        }
        elastic(&mut ex, &e, 0.7, 0.2).unwrap();
        assert_eq!(
            ex.keypoints.as_ref().unwrap().keypoint(0, 0).unwrap(),
            Keypoint::new(0.0, 0.0, Visibility::Absent),
            "an unannotated point was given a position by the field"
        );
    }

    #[test]
    fn elastic_refuses_a_field_it_cannot_invert() {
        let (mut ex, mut e) = elastic_example();
        // 32 px of amplitude at 2 cycles over a 32 px frame: Lipschitz ~12.6.
        e.amplitude = 32.0;
        e.frequency = 2.0;
        let err = elastic(&mut ex, &e, 0.0, 0.0).unwrap_err().to_string();
        assert!(
            err.contains("Lipschitz") && err.contains("not invertible"),
            "{err}"
        );
        // And the refusal is what the stage does too, rather than skipping the sample.
        assert!(Stage::Elastic(e).apply(&mut ex, &mut Rng::new(0)).is_err());
    }

    #[test]
    fn a_pipeline_is_ordered_seeded_and_reports_the_stage_that_refused() {
        let stages = Augmentations::new(
            [
                vec![Stage::HFlip { prob: 1.0 }],
                photometric(),
                vec![Stage::Elastic(Elastic {
                    prob: 1.0,
                    amplitude: 1.0,
                    frequency: 1.0,
                })],
            ]
            .concat(),
        );
        let (mut a, mut b) = (elastic_example().0, elastic_example().0);
        stages.apply(&mut a, &mut Rng::new(4)).unwrap();
        stages.apply(&mut b, &mut Rng::new(4)).unwrap();
        assert_eq!(a, b);
        // One unmapped topology refuses the whole pipeline, naming the sample and the stage.
        let mut bad = elastic_example().0;
        bad.keypoints.as_mut().unwrap().topology = "nope";
        let err = stages.apply(&mut bad, &mut Rng::new(4)).unwrap_err();
        assert!(err.to_string().contains("horizontal flip"), "{err}");
    }

    #[test]
    fn every_stage_declares_a_name_and_a_kind() {
        let all = [
            Stage::HFlip { prob: 1.0 },
            Stage::Jitter {
                brightness: 0.1,
                contrast: 0.1,
            },
            Stage::Blur(Blur {
                prob: 1.0,
                sigma: 1.0,
            }),
            Stage::Posterize(Posterize { prob: 1.0, bits: 4 }),
            Stage::Sharpness(Sharpness {
                prob: 1.0,
                factor: 2.0,
            }),
            Stage::AutoContrast(AutoContrast { prob: 1.0 }),
            Stage::Elastic(Elastic {
                prob: 1.0,
                amplitude: 1.0,
                frequency: 1.0,
            }),
        ];
        // The prototype's list, all of it, each with a name a `CacheKey` could carry (and be
        // refused for).
        let names: Vec<&str> = all.iter().map(|s| s.name()).collect();
        assert_eq!(
            names,
            [
                "hflip",
                "jitter",
                "blur",
                "posterize",
                "sharpness",
                "autocontrast",
                "elastic"
            ]
        );
        assert_eq!(
            all.iter().filter(|s| s.transforms_annotations()).count(),
            2,
            "hflip and elastic are the geometric ones"
        );
    }

    #[test]
    fn a_probability_of_zero_runs_no_stage() {
        for stage in [
            Stage::HFlip { prob: 0.0 },
            Stage::Blur(Blur {
                prob: 0.0,
                sigma: 2.0,
            }),
            Stage::Posterize(Posterize { prob: 0.0, bits: 1 }),
            Stage::Sharpness(Sharpness {
                prob: 0.0,
                factor: 9.0,
            }),
            Stage::AutoContrast(AutoContrast { prob: 0.0 }),
            Stage::Elastic(Elastic {
                prob: 0.0,
                amplitude: 4.0,
                frequency: 1.0,
            }),
        ] {
            let mut ex = coco_example();
            gradient(&mut ex);
            let before = ex.clone();
            stage.apply(&mut ex, &mut Rng::new(2)).unwrap();
            assert_eq!(ex, before, "{} ran at probability 0", stage.name());
        }
    }
}
