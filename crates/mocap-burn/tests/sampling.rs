//! `mocap_burn::sampling` on `flex`, against scalar oracles written here (`BURN-6`).
//!
//! RoIAlign and the deformable-attention sampling core are both coordinate arithmetic around
//! Burn's `grid_sample_2d`, so what can go wrong is the arithmetic: a half-cell shift, a
//! swapped axis, a bin that averages the wrong samples. Each oracle below is the definition
//! written out as loops over `f32`, sharing no code with the tensor version, and the cases
//! include the ones a symmetric test would miss — a non-square map, a non-square box, and
//! locations outside the map.
//!
//! The cross-backend half of `BURN-6`'s criterion ("then agreed across backends") is in
//! `tests/gpu.rs`, which skips where there is no device. Everything here runs on the CPU.

use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::sampling::{
    deformable_sample, needs_matmul_resize, resize_bilinear_by_matmul, roi_align,
};
use mocap_data::TensorF32;
use mocap_data::rng::Rng;
use mocap_vision::cascade::RoiConfig;

/// Both sides are `f32` and compute the same four-tap interpolation in a different order.
/// The worst deviation any case below prints is 1.2e-6, on values of order one, so this bound
/// is an order above rounding.
const TOL: f32 = 1e-5;

fn cpu() -> Device {
    Device::flex()
}

fn noise(shape: &[usize], seed: u64, lo: f32, hi: f32) -> TensorF32 {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    TensorF32::new(
        shape.to_vec(),
        (0..n).map(|_| r.range_f32(lo, hi)).collect(),
    )
    .unwrap()
}

/// What happens to a tap outside the map.
#[derive(Clone, Copy)]
enum Outside {
    Zero,
    Border,
}

/// One bilinear read of channel `c` of image `b` at the continuous cell coordinate `(u, v)`,
/// where cell `i` covers `[i, i + 1)` and so has its centre at `i + 0.5`.
fn bilinear(f: &TensorF32, b: usize, c: usize, u: f32, v: f32, outside: Outside) -> f32 {
    let (channels, h, w) = (f.shape()[1], f.shape()[2] as i64, f.shape()[3] as i64);
    let (x, y) = (u - 0.5, v - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let tap = |iy: i64, ix: i64| -> f32 {
        let inside = (0..h).contains(&iy) && (0..w).contains(&ix);
        match outside {
            Outside::Zero if !inside => 0.0,
            _ => {
                let (iy, ix) = (iy.clamp(0, h - 1) as usize, ix.clamp(0, w - 1) as usize);
                f.data()[((b * channels + c) * h as usize + iy) * w as usize + ix]
            }
        }
    };
    let (x0, y0) = (x0 as i64, y0 as i64);
    tap(y0, x0) * (1.0 - fx) * (1.0 - fy)
        + tap(y0, x0 + 1) * fx * (1.0 - fy)
        + tap(y0 + 1, x0) * (1.0 - fx) * fy
        + tap(y0 + 1, x0 + 1) * fx * fy
}

/// RoIAlign by its definition: every output bin is the mean of `sampling_ratio^2` bilinear
/// reads at the centres of its sub-cells.
fn roi_align_oracle(f: &TensorF32, rois: &TensorF32, cfg: &RoiConfig) -> Vec<f32> {
    let channels = f.shape()[1];
    let (r, s, stride) = (cfg.output_size, cfg.sampling_ratio, cfg.stride as f32);
    let mut out = Vec::new();
    for roi in rois.data().chunks(5) {
        let (x0, y0, x1, y1) = (
            roi[1] / stride,
            roi[2] / stride,
            roi[3] / stride,
            roi[4] / stride,
        );
        let (bw, bh) = ((x1 - x0) / r as f32, (y1 - y0) / r as f32);
        for c in 0..channels {
            for py in 0..r {
                for px in 0..r {
                    let mut sum = 0.0;
                    for sy in 0..s {
                        for sx in 0..s {
                            let u = x0 + (px as f32 + (sx as f32 + 0.5) / s as f32) * bw;
                            let v = y0 + (py as f32 + (sy as f32 + 0.5) / s as f32) * bh;
                            sum += bilinear(f, roi[0] as usize, c, u, v, Outside::Border);
                        }
                    }
                    out.push(sum / (s * s) as f32);
                }
            }
        }
    }
    out
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0.0f32;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((g - w).abs());
    }
    eprintln!("{what}: {} values, worst deviation {worst:e}", got.len());
    assert!(
        worst <= TOL,
        "{what}: worst deviation {worst:e} over {TOL:e}"
    );
}

// ============================ RoIAlign ============================

#[test]
fn roi_align_matches_its_definition_on_a_non_square_map_with_non_square_boxes() {
    // 24 wide, 20 high: a swapped axis cannot pass.
    let features = noise(&[2, 3, 20, 24], 1, -1.0, 1.0);
    let rois = TensorF32::new(
        vec![4, 5],
        vec![
            0.0, 40.0, 56.0, 200.0, 120.0, // wide
            1.0, 100.5, 20.25, 160.75, 300.0, // tall, fractional corners
            1.0, 0.0, 0.0, 384.0, 320.0, // the whole frame
            0.0, 300.0, 250.0, 420.0, 360.0, // leaves the frame: border taps
        ],
    )
    .unwrap();
    for cfg in [
        RoiConfig::default(),
        RoiConfig {
            output_size: 5,
            sampling_ratio: 1,
            stride: 16,
        },
        RoiConfig {
            output_size: 3,
            sampling_ratio: 3,
            stride: 16,
        },
    ] {
        let got = roi_align(to_burn(&features, &cpu()), &rois, &cfg);
        assert_eq!(got.dims(), [4, 3, cfg.output_size, cfg.output_size]);
        assert_close(
            &format!(
                "roi_align to {0}x{0}, {1} samples per bin side",
                cfg.output_size, cfg.sampling_ratio
            ),
            from_burn(got).data(),
            &roi_align_oracle(&features, &rois, &cfg),
        );
    }
}

/// The half-cell convention, pinned without the oracle: on a map whose value is its own
/// x coordinate, a bilinear read returns the coordinate, so each output bin must hold the x of
/// its own centre in cells. An off-by-half anywhere shows as a constant error of 0.5.
#[test]
fn roi_align_of_a_ramp_returns_each_bin_centre() {
    let (h, w, stride) = (8usize, 10usize, 8usize);
    // Cell `i` holds the coordinate of its centre, `i + 0.5`.
    let ramp: Vec<f32> = (0..h * w).map(|p| (p % w) as f32 + 0.5).collect();
    let features = TensorF32::new(vec![1, 1, h, w], ramp).unwrap();
    // Cells 2.0 to 8.0 across, well inside the map so no border tap is involved.
    let rois = TensorF32::new(vec![1, 5], vec![0.0, 16.0, 16.0, 64.0, 48.0]).unwrap();
    let cfg = RoiConfig {
        output_size: 4,
        sampling_ratio: 2,
        stride,
    };
    let got = from_burn(roi_align(to_burn(&features, &cpu()), &rois, &cfg));
    for (i, v) in got.data().iter().enumerate() {
        let want = 2.0 + ((i % 4) as f32 + 0.5) * 1.5;
        assert!(
            (v - want).abs() <= TOL * 10.0,
            "bin {i} holds {v}, its centre is at {want}"
        );
    }
}

#[test]
#[should_panic(expected = "is not one of the 2 images")]
fn roi_align_refuses_a_batch_index_the_features_do_not_have() {
    let features = noise(&[2, 1, 8, 8], 2, -1.0, 1.0);
    let rois = TensorF32::new(vec![1, 5], vec![2.0, 0.0, 0.0, 32.0, 32.0]).unwrap();
    roi_align(to_burn(&features, &cpu()), &rois, &RoiConfig::default());
}

// ============================ deformable sampling ============================

/// The definition: for each query, the weighted sum over its points of a bilinear read, with
/// a tap outside the map reading zero.
fn deformable_oracle(f: &TensorF32, loc: &TensorF32, weights: &TensorF32) -> Vec<f32> {
    let (channels, h, w) = (f.shape()[1], f.shape()[2] as f32, f.shape()[3] as f32);
    let (batch, queries, points) = (loc.shape()[0], loc.shape()[1], loc.shape()[2]);
    let mut out = Vec::new();
    for b in 0..batch {
        for q in 0..queries {
            for c in 0..channels {
                let mut sum = 0.0;
                for p in 0..points {
                    let i = (b * queries + q) * points + p;
                    let (gx, gy) = (loc.data()[i * 2], loc.data()[i * 2 + 1]);
                    let (u, v) = ((gx + 1.0) * w / 2.0, (gy + 1.0) * h / 2.0);
                    sum += weights.data()[i] * bilinear(f, b, c, u, v, Outside::Zero);
                }
                out.push(sum);
            }
        }
    }
    out
}

#[test]
fn deformable_sampling_matches_its_definition_inside_and_outside_the_map() {
    let features = noise(&[2, 5, 9, 12], 3, -1.0, 1.0);
    // Past [-1, 1] on purpose: a learned offset is not bounded by the map.
    let locations = noise(&[2, 7, 4, 2], 4, -1.3, 1.3);
    let weights = noise(&[2, 7, 4], 5, 0.0, 1.0);
    let got = deformable_sample(
        to_burn(&features, &cpu()),
        to_burn(&locations, &cpu()),
        to_burn(&weights, &cpu()),
    );
    assert_eq!(got.dims(), [2, 7, 5]);
    assert_close(
        "deformable_sample",
        from_burn(got).data(),
        &deformable_oracle(&features, &locations, &weights),
    );
}

/// The offsets are what deformable attention learns, so the op is useless for training unless
/// the gradient reaches the sampling locations — and a backend could supply a forward kernel
/// with no backward. Asserted against central differences of the oracle, not merely as
/// "a gradient exists".
#[test]
fn the_gradient_reaches_the_sampling_locations_and_matches_finite_differences() {
    let features = noise(&[1, 3, 6, 7], 6, -1.0, 1.0);
    // Kept clear of cell boundaries, where the bilinear read has a kink and a central
    // difference straddling it is not the derivative.
    let mut r = Rng::new(7);
    let mut loc = Vec::new();
    for _ in 0..4 * 3 {
        let cell_x = r.range_f32(1.0, 5.0).floor() + r.range_f32(0.2, 0.8);
        let cell_y = r.range_f32(1.0, 4.0).floor() + r.range_f32(0.2, 0.8);
        // Continuous cell coordinate `u` of a read at index `cell`, then normalised.
        loc.push(2.0 * (cell_x + 0.5) / 7.0 - 1.0);
        loc.push(2.0 * (cell_y + 0.5) / 6.0 - 1.0);
    }
    let locations = TensorF32::new(vec![1, 4, 3, 2], loc).unwrap();
    let weights = noise(&[1, 4, 3], 8, 0.2, 1.0);

    let device = cpu().autodiff();
    let loc = to_burn::<4>(&locations, &device).require_grad();
    let w = to_burn::<3>(&weights, &device).require_grad();
    let f = to_burn::<4>(&features, &device).require_grad();
    let out = deformable_sample(f.clone(), loc.clone(), w.clone());
    let grads = out.sum().backward();
    let analytic = from_burn(loc.grad(&grads).expect("a gradient for the locations"));
    assert!(w.grad(&grads).is_some(), "a gradient for the weights");
    assert!(f.grad(&grads).is_some(), "a gradient for the features");

    let total = |l: &TensorF32| {
        deformable_oracle(&features, l, &weights)
            .iter()
            .sum::<f32>()
    };
    let eps = 1e-3f32;
    let mut worst = 0.0f32;
    let mut largest = 0.0f32;
    for i in 0..locations.data().len() {
        let nudge = |d: f32| {
            let mut data = locations.data().to_vec();
            data[i] += d;
            TensorF32::new(locations.shape().to_vec(), data).unwrap()
        };
        let numeric = (total(&nudge(eps)) - total(&nudge(-eps))) / (2.0 * eps);
        worst = worst.max((numeric - analytic.data()[i]).abs());
        largest = largest.max(numeric.abs());
    }
    eprintln!(
        "location gradient: {} components, largest {largest:e}, worst deviation from central \
         differences {worst:e}",
        locations.data().len()
    );
    assert!(largest > 0.1, "the gradient is not trivially zero");
    // A central difference of an f32 sum at eps = 1e-3 is good to about 1e-3.
    assert!(worst <= 5e-3, "worst deviation {worst:e}");
}

// ============================ the matmul resize ============================

fn native_resize(x: Tensor<4>, height: usize, width: usize) -> Tensor<4> {
    use burn::nn::interpolate::{Interpolate2dConfig, InterpolateMode};
    Interpolate2dConfig::new()
        .with_output_size(Some([height, width]))
        .with_mode(InterpolateMode::Linear)
        .with_align_corners(true)
        .init()
        .forward(x)
}

/// `resize_bilinear_by_matmul` stands in for Burn's interpolate op wherever that op has no
/// backward (the CubeCL backends, as of Burn 0.22.1), so it has to be the same function: the
/// x2 upsample the heads use, a non-integer ratio, a downsample and a one-pixel axis.
#[test]
fn the_matmul_resize_is_the_native_bilinear_resize_with_aligned_corners() {
    let x = noise(&[2, 3, 5, 7], 9, -1.0, 1.0);
    for (height, width) in [(10, 14), (13, 9), (3, 4), (1, 7)] {
        let native = from_burn(native_resize(to_burn(&x, &cpu()), height, width));
        let matmul = from_burn(resize_bilinear_by_matmul(
            to_burn(&x, &cpu()),
            height,
            width,
        ));
        assert_eq!(native.shape(), [2, 3, height, width].as_slice());
        assert_eq!(matmul.shape(), native.shape());
        assert_close(
            &format!("matmul resize of 5x7 to {height}x{width}"),
            matmul.data(),
            native.data(),
        );
    }
}

/// And it has to have the same derivative, since the derivative is the only reason it exists.
#[test]
fn the_matmul_resize_backpropagates_the_native_gradient() {
    let x = noise(&[1, 2, 5, 7], 10, -1.0, 1.0);
    let device = cpu().autodiff();
    let gradient = |resize: fn(Tensor<4>, usize, usize) -> Tensor<4>| {
        let leaf = to_burn::<4>(&x, &device).require_grad();
        let grads = resize(leaf.clone(), 10, 14).powi_scalar(2).sum().backward();
        from_burn(leaf.grad(&grads).expect("a gradient for the input"))
    };
    assert_close(
        "gradient through the matmul resize",
        gradient(resize_bilinear_by_matmul).data(),
        gradient(native_resize).data(),
    );
}

/// The dispatch never fires on `flex`, with or without autodiff: every figure this crate has
/// measured on the CPU went through the native op and must keep doing so.
#[test]
fn flex_never_takes_the_matmul_resize() {
    let x = noise(&[1, 1, 2, 2], 11, -1.0, 1.0);
    assert!(!needs_matmul_resize(&to_burn::<4>(&x, &cpu())));
    assert!(!needs_matmul_resize(&to_burn::<4>(&x, &cpu().autodiff())));
}
