//! The deformable-attention op spike (`BURN-6`): does bilinear sampling at learned offsets run
//! on `wgpu`, forward and backward, and what does it cost beside the dense attention it is
//! meant to replace?
//!
//! ```text
//! cargo run --release -p mocap-burn --features wgpu --example gpu_sampling -- \
//!     [--backend flex|wgpu|both] [--repeats 20]
//! ```
//!
//! Four operations at one size — a 40x40 stride-16 map of a 640 px frame, 256 channels, two
//! images — each timed forward only (inference) and forward plus backward (training):
//!
//! - `deformable_sample`: every one of the 1600 positions is a query reading 32 locations
//!   (eight heads of four points), the encoder layer of Deformable DETR.
//! - dense attention over the same 1600 tokens (`MultiHeadAttention`, eight heads), the thing
//!   deformable attention exists to be cheaper than.
//! - `roi_align`: eight RoIs to 14x14, the cascade's default.
//!
//! Every timed call ends by reading one scalar back, so the GPU has finished when the clock
//! stops. The first call of each kind is run and discarded: on `wgpu` it compiles shaders.
//!
//! **Why inference and training are timed separately.** Burn 0.22's `wgpu` backend has a
//! native `grid_sample_2d` kernel, but its autodiff backend does not differentiate that
//! kernel: on an autodiff device the op falls back to the backend-generic reference
//! implementation (`burn-backend`'s `float_grid_sample_2d_ref`), which composes the same
//! arithmetic out of slices, gathers and multiplies and is differentiated through those. So
//! the two modes run different code, and the training figure is the one a custom CubeCL
//! kernel with a hand-written backward would improve on.
//!
//! Figures are about the machine this runs on, which is not a named reference machine.

use burn::nn::attention::{MhaInput, MultiHeadAttentionConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;
use mocap_burn::convert::to_burn;
use mocap_burn::sampling::{deformable_sample, roi_align};
use mocap_data::TensorF32;
use mocap_data::rng::Rng;
use mocap_nn::backend::{self, DeviceKind};
use mocap_vision::cascade::RoiConfig;
use std::time::Instant;

const BATCH: usize = 2;
const CHANNELS: usize = 256;
const SIDE: usize = 40;
const QUERIES: usize = SIDE * SIDE;
const POINTS: usize = 32;
const HEADS: usize = 8;

fn noise(shape: &[usize], seed: u64, lo: f32, hi: f32) -> TensorF32 {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    TensorF32::new(
        shape.to_vec(),
        (0..n).map(|_| r.range_f32(lo, hi)).collect(),
    )
    .expect("shape")
}

/// Milliseconds per call: `(median, min, max)` over `repeats` calls after one discarded call.
fn time(repeats: usize, mut call: impl FnMut() -> f32) -> (f64, f64, f64) {
    let first = call();
    assert!(first.is_finite(), "the operation returned {first}");
    let mut ms: Vec<f64> = (0..repeats)
        .map(|_| {
            let started = Instant::now();
            let _ = call();
            started.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    (ms[ms.len() / 2], ms[0], ms[ms.len() - 1])
}

fn line(backend: &str, what: &str, (median, min, max): (f64, f64, f64)) {
    println!("{backend}: {what}: median {median:.3} ms, min {min:.3}, max {max:.3}");
}

fn measure(backend: &str, device: &Device, repeats: usize) {
    let features = noise(&[BATCH, CHANNELS, SIDE, SIDE], 1, -1.0, 1.0);
    let locations = noise(&[BATCH, QUERIES, POINTS, 2], 2, -1.0, 1.0);
    let logits = noise(&[BATCH, QUERIES, POINTS], 3, -1.0, 1.0);
    let tokens = noise(&[BATCH, QUERIES, CHANNELS], 4, -1.0, 1.0);
    let training = device.clone().autodiff();

    // --- deformable sampling ---
    {
        let f = to_burn::<4>(&features, device);
        let l = to_burn::<4>(&locations, device);
        let w = softmax(to_burn::<3>(&logits, device), 2);
        line(
            backend,
            "deformable_sample, inference (1600 queries x 32 points)",
            time(repeats, || {
                deformable_sample(f.clone(), l.clone(), w.clone())
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
    }
    {
        let f = to_burn::<4>(&features, &training).require_grad();
        let l = to_burn::<4>(&locations, &training).require_grad();
        let w = to_burn::<3>(&logits, &training).require_grad();
        line(
            backend,
            "deformable_sample, forward + backward to features, weights and locations",
            time(repeats, || {
                let out = deformable_sample(f.clone(), l.clone(), softmax(w.clone(), 2));
                let grads = out.powi_scalar(2).sum().backward();
                l.grad(&grads)
                    .expect("the locations have a gradient")
                    .abs()
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
    }

    // --- the dense attention it replaces ---
    {
        let mha = MultiHeadAttentionConfig::new(CHANNELS, HEADS)
            .with_dropout(0.0)
            .init(device);
        let x = to_burn::<3>(&tokens, device);
        line(
            backend,
            "dense attention, inference (1600 x 1600 tokens, 8 heads)",
            time(repeats, || {
                mha.forward(MhaInput::self_attn(x.clone()))
                    .context
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
    }
    {
        let mha = MultiHeadAttentionConfig::new(CHANNELS, HEADS)
            .with_dropout(0.0)
            .init(&training);
        let x = to_burn::<3>(&tokens, &training).require_grad();
        line(
            backend,
            "dense attention, forward + backward",
            time(repeats, || {
                let out = mha.forward(MhaInput::self_attn(x.clone())).context;
                let grads = out.powi_scalar(2).sum().backward();
                x.grad(&grads)
                    .expect("the tokens have a gradient")
                    .abs()
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
    }

    // --- RoIAlign ---
    {
        let roi = RoiConfig::default();
        let mut r = Rng::new(5);
        let mut boxes = Vec::new();
        for i in 0..8 {
            let (x0, y0) = (r.range_f32(0.0, 320.0), r.range_f32(0.0, 320.0));
            let (w, h) = (r.range_f32(64.0, 320.0), r.range_f32(64.0, 320.0));
            boxes.extend_from_slice(&[(i % BATCH) as f32, x0, y0, x0 + w, y0 + h]);
        }
        let boxes = TensorF32::new(vec![8, 5], boxes).expect("shape");
        let f = to_burn::<4>(&features, device);
        line(
            backend,
            "roi_align, inference (8 RoIs to 14x14, 2 samples per bin side)",
            time(repeats, || {
                roi_align(f.clone(), &boxes, &roi)
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
        let f = to_burn::<4>(&features, &training).require_grad();
        line(
            backend,
            "roi_align, forward + backward to features",
            time(repeats, || {
                let out = roi_align(f.clone(), &boxes, &roi);
                let grads = out.powi_scalar(2).sum().backward();
                f.grad(&grads)
                    .expect("the features have a gradient")
                    .abs()
                    .sum()
                    .into_scalar::<f32>()
            }),
        );
    }
}

fn main() {
    let (mut backends, mut repeats) = (vec![DeviceKind::Cpu, DeviceKind::Gpu], 20usize);
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--backend" => {
                backends = match value().as_str() {
                    "flex" => vec![DeviceKind::Cpu],
                    "wgpu" => vec![DeviceKind::Gpu],
                    "both" => vec![DeviceKind::Cpu, DeviceKind::Gpu],
                    other => panic!("unknown backend {other}"),
                }
            }
            "--repeats" => repeats = value().parse().expect("a repeat count"),
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(repeats > 0, "--repeats must be positive");
    println!(
        "mocap-burn sampling-op spike: batch {BATCH}, {CHANNELS} channels, {SIDE}x{SIDE} map, \
         {repeats} timed calls each after one discarded"
    );
    for kind in backends {
        match kind {
            DeviceKind::Cpu => measure("flex", &backend::device(kind), repeats),
            DeviceKind::Gpu => {
                let outcome = mocap_nn::smoke::check();
                if let Some(reason) = outcome.skip_reason() {
                    println!("wgpu: not measured — {reason}");
                } else if outcome.is_failing() {
                    println!("{}", outcome.report());
                    std::process::exit(1);
                } else {
                    measure("wgpu", &backend::device(kind), repeats);
                }
            }
        }
    }
}
