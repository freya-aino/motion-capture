//! Face-detector training throughput, `flex` against `wgpu` (the measurement half of the M1
//! performance gate).
//!
//! ```text
//! cargo run --release -p mocap-burn --features wgpu --example gpu_throughput -- \
//!     [--backend flex|wgpu|both] [--backbone yolo|convnext-atto] [--batch 64] [--sam] \
//!     [--infer] [--steps 10] [--warmup 2] [--repeats 5] [--seed 0]
//! ```
//!
//! **What is timed.** `BurnTrainer::train_step` on one fixed synthetic batch, which is the
//! whole step the `fit` loop pays for: the host-to-device upload of the batch, the forward
//! pass, the loss with its scalar read-backs, the backward pass and the SGD update — twice
//! over with `--sam`, as the prototype recipe trains. The clock stops after `Device::sync`, so
//! work the GPU still owes is inside the window. Each repeat times `--steps` steps and reports
//! images per second; the first `--warmup` steps of the process are run and discarded, because
//! on `wgpu` they compile every shader the step needs.
//!
//! `--infer` times `BurnTrainer::predict` instead — the forward pass alone, in evaluation
//! mode, with the upload and the read-back of the boxes. It is not the gate's quantity; it is
//! there because the ratio of the two says how much of a step is the backward pass.
//!
//! **What this is not.** The M1 gate is "within an agreed factor of the PyTorch baseline".
//! No PyTorch baseline has been measured and no factor has been agreed, so this prints a
//! measurement and never a verdict. The batch is seeded noise — there is no dataset — so data
//! loading and augmentation are outside the figure. And the machine it runs on is whatever
//! machine it runs on: `docs/adr/dec-11-reference-machine.md` names no reference machine.
//!
//! The model is the prototype's shape: `HeadConfig::prototype()` (a 320-channel 7x7 deepest
//! map, five box slots, four heads) on a 224x224 input, behind either the from-scratch
//! `YoloBackbone` (`TrainerConfig::new`'s default) or ConvNeXt-V2 atto, randomly initialised.

use burn::prelude::*;
use mocap_burn::convnext::ConvNextConfig;
use mocap_burn::model::BackboneSpec;
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_nn::backend::{self, DeviceKind};
use mocap_train::backend::TrainBackend;
use mocap_vision::config::HeadConfig;
use std::time::Instant;

/// The prototype's input side: a 7x7 deepest map at stride 32.
const SIZE: usize = 224;

struct Args {
    backends: Vec<DeviceKind>,
    convnext: bool,
    batch: usize,
    sam: bool,
    infer: bool,
    steps: usize,
    warmup: usize,
    repeats: usize,
    seed: u64,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        backends: vec![DeviceKind::Cpu, DeviceKind::Gpu],
        convnext: false,
        batch: 64,
        sam: false,
        infer: false,
        steps: 10,
        warmup: 2,
        repeats: 5,
        seed: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{v}: {e}"));
        match flag.as_str() {
            "--backend" => {
                args.backends = match value()?.as_str() {
                    "flex" => vec![DeviceKind::Cpu],
                    "wgpu" => vec![DeviceKind::Gpu],
                    "both" => vec![DeviceKind::Cpu, DeviceKind::Gpu],
                    other => return Err(format!("unknown backend {other}")),
                }
            }
            "--backbone" => {
                args.convnext = match value()?.as_str() {
                    "yolo" => false,
                    "convnext-atto" => true,
                    other => return Err(format!("unknown backbone {other}")),
                }
            }
            "--batch" => args.batch = number(value()?)?,
            "--steps" => args.steps = number(value()?)?,
            "--warmup" => args.warmup = number(value()?)?,
            "--repeats" => args.repeats = number(value()?)?,
            "--seed" => args.seed = number(value()?)? as u64,
            "--sam" => args.sam = true,
            "--infer" => args.infer = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.batch == 0 || args.steps == 0 || args.repeats == 0 {
        return Err("--batch, --steps and --repeats must be positive".into());
    }
    Ok(args)
}

/// Seeded noise images, one real box per image and four padding slots.
fn batch(n: usize, slots: usize, seed: u64) -> Batch {
    let mut r = Rng::new(seed);
    let mut boxes = vec![0.0f32; n * slots * 4];
    for i in 0..n {
        boxes[i * slots * 4..i * slots * 4 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: TensorF32::new(
            vec![n, 3, SIZE, SIZE],
            (0..n * 3 * SIZE * SIZE).map(|_| r.next_f32()).collect(),
        )
        .expect("consistent shape"),
        boxes: TensorF32::new(vec![n, slots, 4], boxes).expect("consistent shape"),
        keypoints: None,
    }
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

fn measure(args: &Args, kind: DeviceKind, name: &str) -> Result<(), String> {
    let head = HeadConfig::prototype();
    let mut cfg = TrainerConfig::new(head.clone());
    cfg.seed = args.seed;
    if args.convnext {
        cfg.backbone = BackboneSpec::ConvNext {
            cfg: ConvNextConfig::atto(),
            pretrained: None,
        };
    }
    if args.sam {
        cfg.sam_rho = Some(0.4); // the prototype recipe's rho, adaptive
    }
    let device: Device = backend::device(kind);
    let mut trainer = BurnTrainer::new(cfg, device.clone()).map_err(|e| e.to_string())?;
    let b = batch(args.batch, head.output_length, args.seed + 1);
    // Small enough that noise images do not drive the weights anywhere non-finite; the
    // learning rate does not change what a step costs.
    let lr = 1e-3;

    let step = |trainer: &mut BurnTrainer| -> Result<f32, String> {
        if args.infer {
            let boxes = trainer.predict(&b.images).map_err(|e| e.to_string())?;
            let first = boxes.data()[0];
            if !first.is_finite() {
                return Err(format!("a predicted coordinate is {first}"));
            }
            return Ok(first);
        }
        let m = trainer
            .train_step(&b, lr)
            .map_err(|e| e.to_string())?
            .ok_or("the batch has no valid target")?;
        if !m.loss.is_finite() {
            return Err(format!("the loss is {}", m.loss));
        }
        Ok(m.loss)
    };

    let started = Instant::now();
    for _ in 0..args.warmup {
        step(&mut trainer)?;
    }
    device.sync().map_err(|e| format!("{e:?}"))?;
    let warmup = started.elapsed().as_secs_f64();

    let mut rates = Vec::with_capacity(args.repeats);
    let mut loss = 0.0;
    for _ in 0..args.repeats {
        let started = Instant::now();
        for _ in 0..args.steps {
            loss = step(&mut trainer)?;
        }
        device.sync().map_err(|e| format!("{e:?}"))?;
        let seconds = started.elapsed().as_secs_f64();
        rates.push((args.steps * args.batch) as f64 / seconds);
    }
    let shown: Vec<String> = rates.iter().map(|r| format!("{r:.1}")).collect();
    rates.sort_by(|a, b| a.total_cmp(b));
    println!(
        "{name}: median {:.1} images/s, min {:.1}, max {:.1} over {} repeats of {} steps \
         [{}]; {} warm-up steps took {warmup:.2} s; last {} {loss}",
        median(&rates),
        rates[0],
        rates[rates.len() - 1],
        args.repeats,
        args.steps,
        shown.join(", "),
        args.warmup,
        if args.infer {
            "first coordinate"
        } else {
            "loss"
        },
    );
    Ok(())
}

fn main() {
    let args = match parse() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    println!(
        "mocap-burn face-detector {} throughput: {} backbone, batch {}, {SIZE}x{SIZE}, \
         {}, seed {}",
        if args.infer { "inference" } else { "training" },
        if args.convnext {
            "ConvNeXt-V2 atto"
        } else {
            "YoloBackbone"
        },
        args.batch,
        if args.infer {
            "forward pass only"
        } else if args.sam {
            "SGD + SAM (rho 0.4, adaptive; two passes)"
        } else {
            "plain SGD (one pass)"
        },
        args.seed,
    );
    let mut failed = false;
    for kind in &args.backends {
        let name = match kind {
            DeviceKind::Cpu => "flex",
            DeviceKind::Gpu => "wgpu",
        };
        if *kind == DeviceKind::Gpu {
            let outcome = mocap_nn::smoke::check();
            if let Some(reason) = outcome.skip_reason() {
                println!("wgpu: not measured — {reason}");
                continue;
            }
            if outcome.is_failing() {
                println!("{}", outcome.report());
                failed = true;
                continue;
            }
        }
        if let Err(e) = measure(&args, *kind, name) {
            println!("{name}: FAILED — {e}");
            failed = true;
        }
    }
    println!(
        "No verdict: the M1 gate compares against a PyTorch baseline that has not been \
         measured, by a factor that has not been agreed."
    );
    if failed {
        std::process::exit(1);
    }
}
