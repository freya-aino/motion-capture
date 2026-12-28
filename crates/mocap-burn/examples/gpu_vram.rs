//! The VRAM footprint of one model in one mode, on `wgpu`: what was sized up front beside what
//! the device actually held.
//!
//! ```text
//! cargo run --release -p mocap-burn --features wgpu --example gpu_vram -- \
//!     --model yolo|convnext-atto|segmentation|simcc|smplx [--mode infer|train] \
//!     [--batch 1] [--steps 8]
//! ```
//!
//! One model per process, on purpose: the allocator's pools only grow, so a second model in
//! the same process would be measured on top of the first one's high-water mark.
//!
//! Three sources, printed side by side because they answer different questions:
//!
//! 1. **Sized up front** — the parameter count times four bytes, and for the detector the
//!    activation values `BurnTrainer::calibrate` counts at its 59 sites. Arithmetic, no device.
//!    This is the figure SPEC.md's `Model tiers and Live budget` says a tier declares.
//! 2. **Burn's own accounting** — `Device::memory_pool_usage`: bytes the CubeCL allocator has
//!    handed to live tensors, and bytes it has reserved from the driver (pages kept for reuse
//!    included). Sampled after every step; the peak is the largest sample, so a transient
//!    between two samples is not in it.
//! 3. **The kernel's accounting** — amdgpu's per-process `drm-memory-vram` and
//!    `drm-memory-gtt` from `/proc/self/fdinfo`, which is the ground truth for what this
//!    process costs the card, shader and pipeline objects included; and the device-wide
//!    `mem_info_vram_used`, which is shared with every other process on the card and is
//!    printed only so that nobody mistakes it for the model's own figure.
//!
//! The figures are about the machine this runs on. No reference machine is named
//! (`docs/adr/dec-11-reference-machine.md`), so nothing here is a Live-budget verdict.

use burn::module::Module;
use burn::prelude::*;
use mocap_burn::convnext::ConvNextConfig;
use mocap_burn::head::{SegmentationHead, SimccConfig, SimccHead, SmplxHead};
use mocap_burn::model::BackboneSpec;
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_nn::backend::{self, DeviceKind};
use mocap_train::backend::TrainBackend;
use mocap_vision::cascade::{CascadeConfig, RoiConfig, SegmentationConfig, SmplxHeadConfig};
use mocap_vision::config::HeadConfig;
use std::collections::BTreeMap;

const SIZE: usize = 224;
const MIB: f64 = 1024.0 * 1024.0;

fn mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / MIB)
}

/// This process's amdgpu memory, `(vram, gtt)` in bytes, summed over its DRM clients.
///
/// One client can be open on several descriptors, so entries are keyed by `drm-client-id`.
/// `None` where the driver publishes no such file — anything but amdgpu, or no device yet.
fn process_vram() -> Option<(u64, u64)> {
    let mut clients: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let field = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name))
                .map(|v| v.trim().to_string())
        };
        let kib = |name: &str| {
            field(name)
                .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
                .unwrap_or(0)
        };
        if let Some(id) = field("drm-client-id:") {
            clients.insert(
                id,
                (
                    kib("drm-memory-vram:") * 1024,
                    kib("drm-memory-gtt:") * 1024,
                ),
            );
        }
    }
    if clients.is_empty() {
        return None;
    }
    Some(clients.values().fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1)))
}

/// Device-wide `mem_info_vram_used` of every card that publishes one, largest first.
///
/// Only the `cardN` nodes: a `renderDN` node is the same device again, and a `cardN-DP-1`
/// node is a connector.
fn device_vram() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
        for entry in dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let path = entry.path().join("device/mem_info_vram_used");
            if let Ok(text) = std::fs::read_to_string(&path)
                && let Ok(bytes) = text.trim().parse::<u64>()
            {
                out.push((name, bytes));
            }
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.1));
    out
}

/// The allocator's figures, the largest seen so far, and the reservation after every step.
struct Pool {
    device: Device,
    peak_in_use: u64,
    peak_reserved: u64,
    /// Bytes reserved after each step, in order: whether the reservation settles or keeps
    /// growing is not something a single peak can say.
    reserved_by_step: Vec<u64>,
}

impl Pool {
    fn sample(&mut self, when: &str, print: bool) {
        self.device.sync().expect("the device syncs");
        let Some(u) = self.device.memory_pool_usage() else {
            println!("  allocator {when}: this backend reports none");
            return;
        };
        self.peak_in_use = self.peak_in_use.max(u.bytes_in_use);
        self.peak_reserved = self.peak_reserved.max(u.bytes_reserved);
        if when.is_empty() {
            self.reserved_by_step.push(u.bytes_reserved);
        }
        if print {
            println!(
                "  allocator {when}: {} in use over {} allocations, {} reserved",
                mib(u.bytes_in_use),
                u.number_allocs,
                mib(u.bytes_reserved)
            );
        }
    }
}

fn noise(shape: [usize; 4], seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    TensorF32::new(shape.to_vec(), (0..n).map(|_| r.next_f32()).collect()).expect("shape")
}

fn weights_line(params: usize) {
    println!(
        "  sized up front, weights: {params} parameters = {} at f32",
        mib(params as u64 * 4)
    );
}

fn detector(convnext: bool, train: bool, n: usize, steps: usize, pool: &mut Pool) {
    let head = HeadConfig::prototype();
    let mut cfg = TrainerConfig::new(head.clone());
    if convnext {
        cfg.backbone = BackboneSpec::ConvNext {
            cfg: ConvNextConfig::atto(),
            pretrained: None,
        };
    }
    let slots = head.output_length;
    let mut boxes = vec![0.0f32; n * slots * 4];
    for i in 0..n {
        boxes[i * slots * 4..i * slots * 4 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    let b = Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: noise([n, 3, SIZE, SIZE], 1),
        boxes: TensorF32::new(vec![n, slots, 4], boxes).expect("shape"),
        keypoints: None,
    };

    // The up-front figures come from a CPU twin, so counting them touches no VRAM.
    let twin = BurnTrainer::new(cfg.clone(), Device::flex()).expect("a valid config");
    weights_line(twin.detector().num_params());
    let calibration = twin.calibrate(&b.images).expect("the folded model runs");
    println!(
        "  sized up front, activations: {} values at {} sites = {} at f32 (every block \
         output of one forward pass, were all of them held at once)",
        calibration.values(),
        calibration.sites(),
        mib(calibration.values() as u64 * 4)
    );
    drop(twin);

    let mut trainer = BurnTrainer::new(cfg, pool.device.clone()).expect("a valid config");
    pool.sample("after building the model", true);
    for step in 0..steps {
        if train {
            trainer
                .train_step(&b, 1e-3)
                .expect("the step runs")
                .expect("a valid target");
        } else {
            trainer.predict(&b.images).expect("the forward pass runs");
        }
        pool.sample("", false);
        if step == 0 {
            pool.sample("after the first step", true);
        }
    }
    pool.sample(&format!("after {steps} steps"), true);
}

/// A head at the cascade's default config, inference only, on synthetic feature maps.
fn head(model: &str, n: usize, steps: usize, pool: &mut Pool) {
    let d = pool.device.clone();
    let on = |t: TensorF32| mocap_burn::convert::to_burn::<4>(&t, &d);
    let run: Box<dyn Fn() + '_> = match model {
        "segmentation" => {
            let m = SegmentationHead::new(&SegmentationConfig::default(), 16, 32, &d)
                .expect("the default config is valid")
                .valid();
            weights_line(m.num_params());
            let maps = [
                noise([n, 16, 80, 80], 1),
                noise([n, 24, 40, 40], 2),
                noise([n, 32, 20, 20], 3),
            ];
            Box::new(move || {
                let out = m.forward(maps.clone().map(&on));
                let _ = out.masks.into_data();
            })
        }
        "simcc" => {
            let cfg =
                SimccConfig::from_cascade(&CascadeConfig::default(), 16, 64, 4).expect("valid");
            let m = SimccHead::new(&cfg, &d).expect("valid").valid();
            weights_line(m.num_params());
            let x = noise([n, 16, 14, 14], 4);
            Box::new(move || {
                let _ = m.forward(on(x.clone())).into_data();
            })
        }
        _ => {
            let m = SmplxHead::new(
                &SmplxHeadConfig::default(),
                &RoiConfig::default(),
                16,
                32,
                48,
                &d,
            )
            .expect("valid")
            .valid();
            weights_line(m.num_params());
            let x = noise([n, 16, 14, 14], 5);
            Box::new(move || {
                let _ = m.forward_flat(on(x.clone())).into_data();
            })
        }
    };
    pool.sample("after building the model", true);
    for step in 0..steps {
        run();
        pool.sample("", false);
        if step == 0 {
            pool.sample("after the first step", true);
        }
    }
    pool.sample(&format!("after {steps} steps"), true);
}

fn main() {
    let (mut model, mut train, mut n, mut steps) = (String::new(), false, 1usize, 8usize);
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => model = value(),
            "--mode" => train = value() == "train",
            "--batch" => n = value().parse().expect("a batch size"),
            "--steps" => steps = value().parse().expect("a step count"),
            other => panic!("unknown argument {other}"),
        }
    }
    let known = ["yolo", "convnext-atto", "segmentation", "simcc", "smplx"];
    if !known.contains(&model.as_str()) || n == 0 || steps == 0 {
        eprintln!("--model must be one of {known:?}; --batch and --steps must be positive");
        std::process::exit(2);
    }
    let is_detector = model == "yolo" || model == "convnext-atto";
    if train && !is_detector {
        eprintln!("only the detectors have a training step; the heads are measured in inference");
        std::process::exit(2);
    }

    let outcome = mocap_nn::smoke::check();
    if let Some(reason) = outcome.skip_reason() {
        println!("not measured — {reason}");
        return;
    }
    if outcome.is_failing() {
        println!("{}", outcome.report());
        std::process::exit(1);
    }
    println!(
        "mocap-burn VRAM footprint: {model}, {}, batch {n}{}",
        if train {
            "training (plain SGD)"
        } else {
            "inference"
        },
        if is_detector {
            format!(", {SIZE}x{SIZE} input, prototype head")
        } else {
            ", cascade-default head on synthetic feature maps".to_string()
        }
    );
    let device = backend::device(DeviceKind::Gpu);
    let mut pool = Pool {
        device,
        peak_in_use: 0,
        peak_reserved: 0,
        reserved_by_step: Vec::new(),
    };
    // The smoke check has already opened the device, so this baseline is "a wgpu device with
    // nothing on it", which is the fixed cost every model pays once.
    pool.sample("with the device open and no model", true);
    let process_before = process_vram();
    let device_before = device_vram();

    if is_detector {
        detector(model == "convnext-atto", train, n, steps, &mut pool);
    } else {
        head(&model, n, steps, &mut pool);
    }

    println!(
        "  allocator peak over the sampled steps: {} in use, {} reserved",
        mib(pool.peak_in_use),
        mib(pool.peak_reserved)
    );
    let trace: Vec<String> = pool
        .reserved_by_step
        .iter()
        .map(|b| format!("{:.0}", *b as f64 / MIB))
        .collect();
    println!(
        "  allocator reserved after each step, MiB: [{}]",
        trace.join(", ")
    );
    if let Some(report) = pool.device.memory_pool_report() {
        let peak: u64 = report.iter().map(|p| p.pages_peak * p.page_size).sum();
        println!(
            "  allocator page pools: {} pool(s), {} at their peak page counts",
            report.len(),
            mib(peak)
        );
    }
    match (process_before, process_vram()) {
        (Some(before), Some(after)) => println!(
            "  this process, amdgpu fdinfo: VRAM {} with the device open -> {} now; GTT {} -> {}",
            mib(before.0),
            mib(after.0),
            mib(before.1),
            mib(after.1)
        ),
        _ => println!("  this process, fdinfo: no DRM client publishes memory figures here"),
    }
    for (card, after) in device_vram() {
        let before = device_before
            .iter()
            .find(|(c, _)| *c == card)
            .map_or(0, |(_, b)| *b);
        println!(
            "  device-wide {card} mem_info_vram_used: {} -> {} (every process on the card, \
             not this model)",
            mib(before),
            mib(after)
        );
    }
}
