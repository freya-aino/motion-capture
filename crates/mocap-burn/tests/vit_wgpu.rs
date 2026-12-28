//! The ViT backbone on the GPU (`BURN-4`'s measurement half): do `flex` and `wgpu` compute the
//! same tokens from the same weights, and how long does a forward pass take on each?
//!
//! Both tests need a `wgpu` device and follow `mocap_nn::smoke`'s convention: without the
//! feature, or without an adapter, they print why and return — a skip is not a pass and says so
//! — and only a device that constructs and then computes the wrong answer fails.
//!
//! ```text
//! cargo test -p mocap-burn --features wgpu --test vit_wgpu -- --nocapture
//! ```
//!
//! The weights are synthetic (uniform in ±0.2 under timm's names, at the candidates' real
//! widths and depths): agreement between backends is a property of the kernels, not of what
//! the weights mean. The timings are of whatever machine runs this, in the test profile; they
//! are reported, never asserted, and are not a Live verdict (`docs/adr/dec-11`).

mod vit_common;

use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::vit::{Vit, VitConfig};
use mocap_nn::backend::{DeviceKind, device};
use mocap_nn::smoke;
use std::time::Instant;
use vit_common::{fake_timm_weights, noise};

/// One device per process: the smoke check initialises the runtime, and both tests share it.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The smoke check registers the `wgpu` runtime, and a second check in the same process is
/// refused ("Service already initialized") — which reads as "no device" and would turn the
/// second test into a false skip. So it runs once and both tests read its outcome.
static OUTCOME: std::sync::OnceLock<smoke::Outcome> = std::sync::OnceLock::new();

/// The GPU device, or `None` after printing why there is none.
fn gpu() -> Option<Device> {
    let outcome = OUTCOME.get_or_init(smoke::check);
    if let Some(reason) = outcome.skip_reason() {
        eprintln!("SKIP: {reason}");
        return None;
    }
    assert!(
        !outcome.is_failing(),
        "a wgpu device constructed but failed the smoke operation:\n{}",
        outcome.report()
    );
    if let smoke::Outcome::Constructed(facts) = outcome {
        eprintln!(
            "device: {} ({}, {})",
            facts.adapter, facts.backend, facts.driver
        );
    }
    Some(device(DeviceKind::Gpu))
}

/// The candidates at their real size, for a square input of `side` pixels (a multiple of both
/// patch sizes).
fn candidates(side: usize) -> Vec<(&'static str, VitConfig)> {
    vec![
        ("dinov3 vit-s/16", VitConfig::dinov3_vits16()),
        (
            "dinov2 vit-s/14 reg4",
            VitConfig::dinov2_vits14_reg4([side / 14, side / 14]),
        ),
    ]
}

#[test]
fn the_vit_candidates_compute_the_same_tokens_on_flex_and_wgpu() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(gpu) = gpu() else { return };
    let cpu = Device::flex();
    for (name, cfg) in candidates(224) {
        let weights = fake_timm_weights(&cfg, 5, 1);
        let x = noise([2, 3, 224, 224], 2);
        let run = |d: &Device| {
            let model = Vit::from_weights(&cfg, &weights, d).expect("the synthetic weights load");
            from_burn(model.forward(to_burn::<4>(&x, d)).sequence())
        };
        let (a, b) = (run(&cpu), run(&gpu));
        assert_eq!(a.shape(), b.shape(), "{name}");
        let scale = a.data().iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = a
            .data()
            .iter()
            .zip(b.data())
            .fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        let relative = worst / scale;
        eprintln!(
            "{name}: tokens {:?}, flex vs wgpu max abs difference {worst:e} over a largest \
             magnitude of {scale:e} (relative {relative:e})",
            a.shape()
        );
        assert!(
            scale > 0.1,
            "{name}: the tokens are all near zero ({scale})"
        );
        assert!(
            relative < 1e-3,
            "{name}: flex and wgpu disagree by {relative:e} of the largest token"
        );
    }
}

/// Median and fastest wall time of a forward pass in milliseconds, each timed to the point
/// where the patch tokens have been read back to the host — so on the GPU it includes the
/// readback, which is what forces the work to have happened.
fn forward_ms(model: &Vit, x: &Tensor<4>, warmup: usize, runs: usize) -> (f64, f64) {
    let once = || {
        let start = Instant::now();
        let tokens = model.forward(x.clone()).patches.into_data();
        std::hint::black_box(tokens);
        start.elapsed().as_secs_f64() * 1e3
    };
    (0..warmup).for_each(|_| {
        once();
    });
    let mut times: Vec<f64> = (0..runs).map(|_| once()).collect();
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0])
}

#[test]
fn vit_forward_latency_on_flex_and_wgpu_is_reported_not_asserted() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some(gpu) = gpu() else { return };
    let cpu = Device::flex();
    eprintln!(
        "ViT forward latency, batch 1, synthetic weights, test profile (dependencies at \
         opt-level 2), median / fastest in ms:"
    );
    for side in [224, 448] {
        for (name, cfg) in candidates(side) {
            let [grid, _] = cfg
                .grid_for([side, side])
                .expect("a whole number of patches");
            let weights = fake_timm_weights(&cfg, 5, 1);
            let x = noise([1, 3, side, side], 3);
            let tokens = cfg.prefix_tokens() + grid * grid;
            let time = |d: &Device, warmup, runs| {
                let model = Vit::from_weights(&cfg, &weights, d).expect("the weights load");
                forward_ms(&model, &to_burn::<4>(&x, d), warmup, runs)
            };
            let (cpu_median, cpu_min) = time(&cpu, 1, 3);
            let (gpu_median, gpu_min) = time(&gpu, 5, 30);
            eprintln!(
                "  {name} at {side}x{side} ({tokens} tokens): flex {cpu_median:.1} / \
                 {cpu_min:.1} (3 runs), wgpu {gpu_median:.2} / {gpu_min:.2} (30 runs)"
            );
            assert!(cpu_median.is_finite() && gpu_median.is_finite());
        }
    }
}
