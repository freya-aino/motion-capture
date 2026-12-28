//! `BURN-6`'s four CNN ops on `flex` — depthwise convolution, LayerNorm, GELU and GRN —
//! against a scalar oracle of the network that uses them.
//!
//! All four live in `ConvNextV2` and nowhere else in this crate, and `Grn` is private to it,
//! so they are asserted where they are used: the oracle below is ConvNeXt-V2's forward pass
//! written out as loops over `f64`, sharing nothing with the port but the weight names. A
//! depthwise convolution that mixed channels, a LayerNorm over the wrong axis, a tanh-form
//! GELU or a GRN normalised over the wrong dimensions would each move the output by far more
//! than the tolerance; the last test checks that claim for GRN and for the depthwise grouping
//! rather than assuming it.
//!
//! The cross-backend half ("then agreed across backends") is `tests/gpu.rs`, which runs the
//! same network on `wgpu`. RoIAlign and the deformable sampling core are in `tests/sampling.rs`.

use burn::module::Module;
use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_data::rng::Rng;
use mocap_data::{TensorF32, WeightMap};

/// The port computes in `f32` and the oracle in `f64`. The worst deviation the test prints is
/// 5.8e-7 on maps that peak between 1.7 and 3.5, so this bound is two orders above rounding
/// and — by the second test — more than three below what one wrong op does.
const TOL: f64 = 1e-4;

fn cpu() -> Device {
    Device::flex()
}

fn config() -> ConvNextConfig {
    ConvNextConfig {
        dims: [4, 6, 8, 10],
        depths: [1, 2, 1, 1],
    }
}

/// Weights with timm's names and PyTorch's layouts, as `tests/convnext.rs` builds them. The
/// GRN weights are drawn like the rest: timm initialises them to zero, which would make GRN
/// the identity and leave it out of the assertion.
fn weights(cfg: &ConvNextConfig, seed: u64) -> WeightMap {
    let mut r = Rng::new(seed);
    let mut w = WeightMap::new();
    let mut put = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| r.range_f32(-0.5, 0.5)).collect();
        w.insert(name, TensorF32::new(shape.to_vec(), data).unwrap());
    };
    put("stem.0.weight".into(), &[cfg.dims[0], 3, 4, 4]);
    put("stem.0.bias".into(), &[cfg.dims[0]]);
    put("stem.1.weight".into(), &[cfg.dims[0]]);
    put("stem.1.bias".into(), &[cfg.dims[0]]);
    for i in 0..4 {
        let d = cfg.dims[i];
        if i > 0 {
            let p = cfg.dims[i - 1];
            put(format!("stages.{i}.downsample.0.weight"), &[p]);
            put(format!("stages.{i}.downsample.0.bias"), &[p]);
            put(format!("stages.{i}.downsample.1.weight"), &[d, p, 2, 2]);
            put(format!("stages.{i}.downsample.1.bias"), &[d]);
        }
        for j in 0..cfg.depths[i] {
            let p = format!("stages.{i}.blocks.{j}");
            put(format!("{p}.conv_dw.weight"), &[d, 1, 7, 7]);
            put(format!("{p}.conv_dw.bias"), &[d]);
            put(format!("{p}.norm.weight"), &[d]);
            put(format!("{p}.norm.bias"), &[d]);
            put(format!("{p}.mlp.fc1.weight"), &[4 * d, d]);
            put(format!("{p}.mlp.fc1.bias"), &[4 * d]);
            put(format!("{p}.mlp.grn.weight"), &[4 * d]);
            put(format!("{p}.mlp.grn.bias"), &[4 * d]);
            put(format!("{p}.mlp.fc2.weight"), &[d, 4 * d]);
            put(format!("{p}.mlp.fc2.bias"), &[d]);
        }
    }
    w
}

// ============================ the oracle ============================

/// One image, channels first.
#[derive(Clone)]
struct Map {
    c: usize,
    h: usize,
    w: usize,
    v: Vec<f64>,
}

impl Map {
    fn at(&self, c: usize, y: usize, x: usize) -> f64 {
        self.v[(c * self.h + y) * self.w + x]
    }
}

/// Which of the oracle's ops to get deliberately wrong, for the sensitivity test.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// GRN left out, as if its weights were zero.
    NoGrn,
    /// The 7x7 convolution reads its neighbouring channel instead of its own.
    WrongGroup,
}

fn get(w: &WeightMap, name: &str) -> Vec<f64> {
    w.get(name)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .data()
        .iter()
        .map(|v| *v as f64)
        .collect()
}

/// A grouped convolution in PyTorch's layout, `weight[out, in / groups, k, k]`. `shift` moves
/// which input channel a depthwise kernel reads, and is zero except under `Fault::WrongGroup`.
#[allow(clippy::too_many_arguments)]
fn conv(
    x: &Map,
    weight: &[f64],
    bias: &[f64],
    k: usize,
    stride: usize,
    pad: usize,
    groups: usize,
    shift: usize,
) -> Map {
    let out_c = bias.len();
    let per_group = x.c / groups;
    let (h, w) = (
        (x.h + 2 * pad - k) / stride + 1,
        (x.w + 2 * pad - k) / stride + 1,
    );
    let mut v = Vec::with_capacity(out_c * h * w);
    for o in 0..out_c {
        let group = o / (out_c / groups);
        for y in 0..h {
            for xx in 0..w {
                let mut sum = bias[o];
                for i in 0..per_group {
                    let channel = (group * per_group + i + shift) % x.c;
                    for ky in 0..k {
                        for kx in 0..k {
                            let (sy, sx) = (y * stride + ky, xx * stride + kx);
                            if sy < pad || sx < pad || sy - pad >= x.h || sx - pad >= x.w {
                                continue;
                            }
                            sum += weight[((o * per_group + i) * k + ky) * k + kx]
                                * x.at(channel, sy - pad, sx - pad);
                        }
                    }
                }
                v.push(sum);
            }
        }
    }
    Map { c: out_c, h, w, v }
}

/// LayerNorm over the channel axis at every position (biased variance, eps inside the root).
fn layer_norm(x: &Map, gamma: &[f64], beta: &[f64]) -> Map {
    let mut out = x.clone();
    for y in 0..x.h {
        for xx in 0..x.w {
            let mean = (0..x.c).map(|c| x.at(c, y, xx)).sum::<f64>() / x.c as f64;
            let var = (0..x.c)
                .map(|c| (x.at(c, y, xx) - mean).powi(2))
                .sum::<f64>()
                / x.c as f64;
            for c in 0..x.c {
                out.v[(c * x.h + y) * x.w + xx] =
                    (x.at(c, y, xx) - mean) / (var + 1e-6).sqrt() * gamma[c] + beta[c];
            }
        }
    }
    out
}

/// A linear layer applied at every position, `weight[out, in]`.
fn linear(x: &Map, weight: &[f64], bias: &[f64]) -> Map {
    let out_c = bias.len();
    let mut v = vec![0.0; out_c * x.h * x.w];
    for o in 0..out_c {
        for p in 0..x.h * x.w {
            v[o * x.h * x.w + p] = bias[o]
                + (0..x.c)
                    .map(|i| weight[o * x.c + i] * x.v[i * x.h * x.w + p])
                    .sum::<f64>();
        }
    }
    Map {
        c: out_c,
        h: x.h,
        w: x.w,
        v,
    }
}

/// The error function by its Maclaurin series, which converges to `f64` precision for the
/// magnitudes an activation takes here; beyond them it is ±1 to more digits than `f32` has.
fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

/// The exact GELU, `x * Phi(x)` — not the tanh approximation.
fn gelu(x: &Map) -> Map {
    let mut out = x.clone();
    for v in &mut out.v {
        *v = *v * 0.5 * (1.0 + erf(*v / std::f64::consts::SQRT_2));
    }
    out
}

/// Global response normalisation: each channel's L2 norm over the spatial axes, divided by
/// the mean of those norms over channels, scales the channel.
fn grn(x: &Map, weight: &[f64], bias: &[f64]) -> Map {
    let area = x.h * x.w;
    let norms: Vec<f64> = (0..x.c)
        .map(|c| {
            x.v[c * area..(c + 1) * area]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mean = norms.iter().sum::<f64>() / x.c as f64;
    let mut out = x.clone();
    for c in 0..x.c {
        let nx = norms[c] / (mean + 1e-6);
        for p in 0..area {
            let v = x.v[c * area + p];
            out.v[c * area + p] = v + bias[c] + weight[c] * (v * nx);
        }
    }
    out
}

fn block(x: &Map, w: &WeightMap, p: &str, fault: Fault) -> Map {
    let shift = usize::from(fault == Fault::WrongGroup);
    let y = conv(
        x,
        &get(w, &format!("{p}.conv_dw.weight")),
        &get(w, &format!("{p}.conv_dw.bias")),
        7,
        1,
        3,
        x.c,
        shift,
    );
    let y = layer_norm(
        &y,
        &get(w, &format!("{p}.norm.weight")),
        &get(w, &format!("{p}.norm.bias")),
    );
    let y = gelu(&linear(
        &y,
        &get(w, &format!("{p}.mlp.fc1.weight")),
        &get(w, &format!("{p}.mlp.fc1.bias")),
    ));
    let y = if fault == Fault::NoGrn {
        y
    } else {
        grn(
            &y,
            &get(w, &format!("{p}.mlp.grn.weight")),
            &get(w, &format!("{p}.mlp.grn.bias")),
        )
    };
    let y = linear(
        &y,
        &get(w, &format!("{p}.mlp.fc2.weight")),
        &get(w, &format!("{p}.mlp.fc2.bias")),
    );
    let mut out = x.clone();
    for (o, v) in out.v.iter_mut().zip(&y.v) {
        *o += v;
    }
    out
}

/// ConvNeXt-V2's three output maps (strides 8, 16, 32) for one image in `[0, 1]`.
fn oracle(cfg: &ConvNextConfig, w: &WeightMap, image: &TensorF32, fault: Fault) -> [Map; 3] {
    let (h, wd) = (image.shape()[2], image.shape()[3]);
    let (mean, std) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    let x = Map {
        c: 3,
        h,
        w: wd,
        v: image
            .data()
            .iter()
            .enumerate()
            .map(|(i, v)| (*v as f64 - mean[i / (h * wd)]) / std[i / (h * wd)])
            .collect(),
    };
    let x = conv(
        &x,
        &get(w, "stem.0.weight"),
        &get(w, "stem.0.bias"),
        4,
        4,
        0,
        1,
        0,
    );
    let mut x = layer_norm(&x, &get(w, "stem.1.weight"), &get(w, "stem.1.bias"));
    let mut maps = Vec::new();
    for (i, &depth) in cfg.depths.iter().enumerate() {
        if i > 0 {
            let p = format!("stages.{i}.downsample");
            x = layer_norm(
                &x,
                &get(w, &format!("{p}.0.weight")),
                &get(w, &format!("{p}.0.bias")),
            );
            x = conv(
                &x,
                &get(w, &format!("{p}.1.weight")),
                &get(w, &format!("{p}.1.bias")),
                2,
                2,
                0,
                1,
                0,
            );
        }
        for j in 0..depth {
            x = block(&x, w, &format!("stages.{i}.blocks.{j}"), fault);
        }
        if i > 0 {
            maps.push(x.clone());
        }
    }
    maps.try_into().ok().expect("three maps")
}

// ============================ the assertions ============================

fn image(side: usize, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    TensorF32::new(
        vec![1, 3, side, side],
        (0..3 * side * side).map(|_| r.next_f32()).collect(),
    )
    .unwrap()
}

/// Worst absolute deviation of the port's three maps from the oracle's, and the oracle's peak.
fn worst(cfg: &ConvNextConfig, w: &WeightMap, x: &TensorF32, fault: Fault) -> [(f64, f64); 3] {
    let model = ConvNextV2::from_weights(cfg, w, &cpu())
        .expect("every tensor is present")
        .valid();
    let got = model.forward(to_burn::<4>(x, &cpu())).map(from_burn);
    let want = oracle(cfg, w, x, fault);
    let mut out = [(0.0, 0.0); 3];
    for (i, (g, o)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.shape(), [1, o.c, o.h, o.w].as_slice(), "map {i}");
        for (a, b) in g.data().iter().zip(&o.v) {
            out[i].0 = f64::max(out[i].0, (*a as f64 - b).abs());
            out[i].1 = f64::max(out[i].1, b.abs());
        }
    }
    out
}

#[test]
fn depthwise_conv_layer_norm_gelu_and_grn_match_a_scalar_oracle_through_convnext() {
    let cfg = config();
    let w = weights(&cfg, 1);
    let x = image(64, 2);
    for (i, (deviation, peak)) in worst(&cfg, &w, &x, Fault::None).into_iter().enumerate() {
        eprintln!(
            "ConvNextV2 against the oracle, map {i}: peak |x| {peak:e}, worst deviation \
             {deviation:e}"
        );
        assert!(peak > 0.1, "map {i} is not trivially zero");
        assert!(
            deviation <= TOL * peak.max(1.0),
            "map {i}: {deviation:e} over {TOL:e} scaled by the peak {peak:e}"
        );
    }
}

/// The assertion above is only worth something if the oracle would notice an op done wrong.
/// Two faults are injected into the oracle — GRN dropped, and the depthwise kernel reading
/// the neighbouring channel — and each must move the deepest map by orders of magnitude more
/// than the tolerance.
#[test]
fn the_oracle_notices_a_missing_grn_and_a_convolution_reading_the_wrong_channel() {
    let cfg = config();
    let w = weights(&cfg, 1);
    let x = image(64, 2);
    for (name, fault) in [("no GRN", Fault::NoGrn), ("wrong group", Fault::WrongGroup)] {
        let (deviation, peak) = worst(&cfg, &w, &x, fault)[2];
        eprintln!("oracle with {name}: the deepest map differs by {deviation:e} (peak {peak:e})");
        assert!(
            deviation > 1000.0 * TOL * peak.max(1.0),
            "{name} moved the output by only {deviation:e}"
        );
    }
}
