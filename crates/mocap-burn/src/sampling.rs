//! Bilinear sampling at computed locations: RoIAlign and the core of deformable attention.
//!
//! These are the two entries of `BURN-6` that are not a stock layer. Both reduce to one
//! primitive, `Tensor::grid_sample_2d` — a bilinear read of a feature map at arbitrary
//! fractional locations — which Burn 0.22 has on `flex` and, as a native CubeCL kernel, on
//! `wgpu`. Nothing here is a custom kernel; what this module adds is the coordinate arithmetic
//! that turns a box, or a set of learned offsets, into the grid that primitive reads.
//!
//! A third function is here because it is the same subject and was found by the same work:
//! [`resize_bilinear_by_matmul`], the stand-in for Burn's bilinear interpolate op on the
//! backends where that op has no backward pass ([`needs_matmul_resize`]).
//!
//! Coordinates. A feature map of width `W` is read in normalised coordinates `g` in `[-1, 1]`
//! with `align_corners = false`, so `g = -1` is the left edge of the leftmost cell and the
//! centre of cell `i` is at `g = (2i + 1) / W - 1`. A continuous feature coordinate `u`, in
//! cells with cell `i` covering `[i, i + 1)`, is therefore `g = 2u / W - 1`.

use burn::prelude::*;
use burn::tensor::ops::{GridSampleOptions, GridSamplePaddingMode, InterpolateMode};
use mocap_data::TensorF32;
use mocap_vision::cascade::RoiConfig;

/// RoIAlign (He et al. 2017, the `aligned` form): one `output_size` square patch per RoI.
///
/// `features` is `[B, C, H, W]` at `cfg.stride`; `rois` is `[K, 5]`, each row
/// `(batch index, x0, y0, x1, y1)` in **input pixels**. The result is
/// `[K, C, output_size, output_size]`, which is the patch [`crate::head::SmplxHead`] takes.
///
/// Each output bin averages `sampling_ratio^2` bilinear samples placed regularly inside it. A
/// box corner at input pixel `x` is the continuous feature coordinate `x / stride`, with no
/// rounding anywhere — that is what "align" means, and what RoIPool did not do.
///
/// Two things this is not. The boxes are plain data, so **no gradient flows into them**: the
/// cascade hands step 3 the boxes step 2 already produced. And a sample that falls outside the
/// map reads the **border** value; torchvision zeroes a sample more than one cell outside,
/// which differs only for a box that leaves the frame.
///
/// The map is gathered once per RoI (`select` along the batch axis), so memory is
/// `K * C * H * W`: fine for the cascade's eight instances, not for hundreds of proposals.
pub fn roi_align(features: Tensor<4>, rois: &TensorF32, cfg: &RoiConfig) -> Tensor<4> {
    let [batch, channels, h, w] = features.dims();
    assert_eq!(
        rois.shape().get(1),
        Some(&5),
        "rois must be [K, 5] rows of (batch index, x0, y0, x1, y1)"
    );
    let k = rois.shape()[0];
    let (r, s) = (cfg.output_size, cfg.sampling_ratio);
    let side = r * s;
    let device = features.device();

    let mut index = Vec::with_capacity(k);
    let mut grid = Vec::with_capacity(k * side * side * 2);
    for roi in rois.data().chunks(5) {
        let b = roi[0] as usize;
        assert!(
            roi[0] >= 0.0 && roi[0].fract() == 0.0 && b < batch,
            "RoI batch index {} is not one of the {batch} images",
            roi[0]
        );
        index.push(b as i64);
        let stride = cfg.stride as f32;
        let (x0, y0) = (roi[1] / stride, roi[2] / stride);
        let (bin_w, bin_h) = (
            (roi[3] / stride - x0) / r as f32,
            (roi[4] / stride - y0) / r as f32,
        );
        // Sample `j` of `side` along an axis sits at the centre of its sub-cell of the bin.
        let at = |start: f32, bin: f32, j: usize| start + (j as f32 + 0.5) * bin / s as f32;
        for iy in 0..side {
            let gy = 2.0 * at(y0, bin_h, iy) / h as f32 - 1.0;
            for ix in 0..side {
                let gx = 2.0 * at(x0, bin_w, ix) / w as f32 - 1.0;
                grid.extend_from_slice(&[gx, gy]);
            }
        }
    }

    let per_roi = features.select(
        0,
        Tensor::<1, Int>::from_data(TensorData::new(index, [k]), &device),
    );
    let grid = Tensor::<4>::from_data(TensorData::new(grid, [k, side, side, 2]), &device);
    let options = GridSampleOptions::new(InterpolateMode::Bilinear)
        .with_padding_mode(GridSamplePaddingMode::Border);
    per_roi
        .grid_sample_2d(grid, options)
        .reshape([k, channels, r, s, r, s])
        .mean_dim(5)
        .mean_dim(3)
        .reshape([k, channels, r, r])
}

/// The sampling core of deformable attention (Zhu et al. 2021), for one feature level.
///
/// Dense attention reads every position of the memory for every query. Deformable attention
/// reads `P` of them: each query predicts `P` sampling locations — a reference point plus
/// learned offsets — and `P` attention weights, and its output is the weighted sum of the
/// bilinear samples at those locations.
///
/// - `features`: `[B, C, H, W]`, the memory.
/// - `locations`: `[B, Q, P, 2]`, `(x, y)` in normalised `[-1, 1]` coordinates, already the
///   reference point plus the offset. Out-of-map samples read zero, as in the original.
/// - `weights`: `[B, Q, P]`, the attention weights (normally a softmax over `P`).
///
/// Returns `[B, Q, C]`. The gradient flows into `features`, `weights` **and `locations`** —
/// the last is the point of the op, since the offsets are what is learned. A multi-scale,
/// multi-head layer is this function once per level and head plus two linear projections,
/// which are ordinary layers; it is deliberately not built here, because nothing in the
/// workspace consumes one yet. What `BURN-6` asked is whether the op exists and runs.
pub fn deformable_sample(
    features: Tensor<4>,
    locations: Tensor<4>,
    weights: Tensor<3>,
) -> Tensor<3> {
    let [batch, channels, _, _] = features.dims();
    let [b, queries, points, two] = locations.dims();
    assert_eq!(two, 2, "locations must end in (x, y)");
    assert_eq!(b, batch, "locations and features disagree on the batch");
    assert_eq!(
        weights.dims(),
        [batch, queries, points],
        "one weight per sampling location"
    );
    let sampled = features.grid_sample_2d(locations, GridSampleOptions::default());
    (sampled * weights.unsqueeze_dim::<4>(1))
        .sum_dim(3)
        .reshape([batch, channels, queries])
        .swap_dims(1, 2)
}

/// Whether a bilinear resize of `x` must take [`resize_bilinear_by_matmul`] rather than Burn's
/// interpolate op: true exactly when `x` is on an autodiff device that is not `flex`.
///
/// Burn 0.22.1's CubeCL backends have a bilinear interpolate **forward** kernel and no
/// backward: `interpolate_backward` supports nearest only and panics with "Bilinear
/// interpolation backward is not supported by JIT backend". The detector's head upsamples
/// twice, so before this dispatch existed no training step of it could run on `wgpu` at all —
/// found by the first one attempted (`tests/gpu.rs`). `flex` has the backward, and inference
/// needs none, so both keep the native op and every figure measured on `flex` is unchanged.
pub fn needs_matmul_resize(x: &Tensor<4>) -> bool {
    let device = x.device();
    device.is_autodiff() && device != mocap_nn::backend::device(mocap_nn::backend::DeviceKind::Cpu)
}

/// The `[output, input]` matrix of one axis of a bilinear resize with `align_corners = true`:
/// row `o` holds the two weights of output position `o`, which sits at
/// `o * (input - 1) / (output - 1)` in input cells.
fn interpolation_matrix(input: usize, output: usize) -> Vec<f32> {
    let mut m = vec![0f32; output * input];
    for o in 0..output {
        let at = if output > 1 {
            o as f32 * (input - 1) as f32 / (output - 1) as f32
        } else {
            0.0
        };
        let low = (at.floor() as usize).min(input - 1);
        let frac = at - low as f32;
        m[o * input + low] += 1.0 - frac;
        m[o * input + (low + 1).min(input - 1)] += frac;
    }
    m
}

/// Bilinear resize with `align_corners = true`, written as two matrix products.
///
/// Bilinear interpolation is separable and linear, so resizing `[B, C, H, W]` to
/// `[B, C, height, width]` is `A_h · x · A_wᵀ` with one constant matrix per axis. A matmul is
/// differentiable on every backend, which is the whole reason this exists: see
/// [`needs_matmul_resize`]. It computes the same four-tap sum as the interpolate op in a
/// different order, so the two agree to rounding, not bit for bit (`tests/sampling.rs` pins
/// the agreement on `flex`, `tests/gpu.rs` across backends through a training step).
///
/// The two matrices are built and uploaded per call. They are tiny beside the map, but it is
/// an allocation on the path, which a Live tier's fixed-shape inference graph does not take:
/// inference uses the native op.
pub fn resize_bilinear_by_matmul(x: Tensor<4>, height: usize, width: usize) -> Tensor<4> {
    let [batch, channels, h, w] = x.dims();
    let device = x.device();
    let matrix = |input: usize, output: usize| {
        // Transposed, `[input, output]`, so it multiplies from the right.
        Tensor::<2>::from_data(
            TensorData::new(interpolation_matrix(input, output), [output, input]),
            &device,
        )
        .transpose()
    };
    let across = x
        .reshape([batch * channels * h, w])
        .matmul(matrix(w, width))
        .reshape([batch, channels, h, width]);
    across
        .swap_dims(2, 3)
        .reshape([batch * channels * width, h])
        .matmul(matrix(h, height))
        .reshape([batch, channels, width, height])
        .swap_dims(2, 3)
}
