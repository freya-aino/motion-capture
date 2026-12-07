//! The BatchNorm checkpoint round trip, and the trap the SPEC records.
//!
//! On an autodiff device a module's BatchNorm running statistics are not where a naive reader
//! expects them. Burn keeps them in a `RunningState`, which holds a *pending* per-thread value
//! from the latest forward pass and a settled value; only `sync` folds the pending one in, and
//! `sync` runs from `Module::valid()` and `Module::train()`, or when a second forward pass on
//! the same thread pushes the previous one out. `into_record` reads the settled value, so a
//! record taken straight from the training module is missing the statistics the last pass
//! measured — which is why `BurnTrainer::save_state` records `valid()`.
//!
//! The tests below assert both halves: that a checkpoint carries moved statistics faithfully,
//! and that recording without `valid()` loses them.

use burn::module::Module;
use burn::prelude::*;
use burn::store::ModuleRecord;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_train::backend::TrainBackend;
use mocap_vision::config::HeadConfig;

/// Burn's RNG seed is global to the device, so seeded tests must not interleave.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const SIZE: usize = 160;

fn cpu() -> Device {
    Device::flex()
}

fn head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

/// Images with a deliberately off-centre brightness, so that the running statistics have
/// somewhere to move from their defaults of mean 0 and variance 1.
fn images(n: usize, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    TensorF32::new(
        vec![n, 3, SIZE, SIZE],
        (0..n * 3 * SIZE * SIZE)
            .map(|_| 2.0 + 0.5 * r.next_f32())
            .collect(),
    )
    .expect("a well formed tensor")
}

fn batch(n: usize, seed: u64) -> Batch {
    let mut boxes = vec![0.0f32; n * 3 * 4];
    for i in 0..n {
        boxes[i * 12..i * 12 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: images(n, seed),
        boxes: TensorF32::new(vec![n, 3, 4], boxes).expect("a well formed tensor"),
        keypoints: None,
    }
}

fn detector(device: &Device) -> Detector {
    Detector::new(
        &head(),
        &BackboneSpec::Yolo { depth: 1 },
        BoxParam::CenterSize,
        false,
        device,
    )
    .expect("a valid detector configuration")
}

fn worst_difference(a: &TensorF32, b: &TensorF32) -> f32 {
    assert_eq!(a.shape(), b.shape());
    a.data()
        .iter()
        .zip(b.data())
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn a_checkpoint_carries_moved_batchnorm_statistics_into_a_fresh_model() {
    let _g = serial();
    // Learning rate zero: the weights cannot move, so the only thing these steps change is the
    // BatchNorm running statistics. Anything the round trip gets wrong is therefore theirs.
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).expect("a valid trainer");
    let b = batch(2, 5);
    let x = images(2, 11);

    let at_defaults = t.predict(&x).expect("a prediction");
    for _ in 0..5 {
        t.train_step(&b, 0.0).expect("a step").expect("metrics");
    }
    let trained = t.predict(&x).expect("a prediction");
    let moved = worst_difference(&at_defaults, &trained);
    assert!(
        moved > 1e-3,
        "the running statistics did not move away from their defaults ({moved:e})"
    );

    let state = t.save_state().expect("a checkpoint");
    let mut cfg = TrainerConfig::new(head());
    cfg.seed = 99; // a different initialisation, which the checkpoint must overwrite
    let mut fresh = BurnTrainer::new(cfg, cpu()).expect("a valid trainer");
    assert!(
        worst_difference(&fresh.predict(&x).expect("a prediction"), &trained) > 1e-3,
        "the fresh trainer was already in the checkpoint's state, so this proves nothing"
    );
    fresh.load_state(&state).expect("a loadable checkpoint");
    assert_eq!(
        fresh.predict(&x).expect("a prediction"),
        trained,
        "inference after a reload must agree exactly"
    );
}

#[test]
fn recording_without_valid_loses_the_batchnorm_statistics() {
    let _g = serial();
    // The failure mode that found the `valid()` rule, kept as a test so it stays documented.
    let device = cpu().autodiff();
    let model = detector(&device);
    let x = to_burn::<4>(&images(2, 11), &device.clone().inner());
    let train_x = to_burn::<4>(&images(2, 5), &device);

    // `valid()` with nothing pending settles nothing, so this is the state at the defaults.
    let at_defaults = from_burn(model.valid().forward(x.clone())[3].clone());

    for _ in 0..4 {
        let _ = model.forward(train_x.clone());
    }

    // Recorded *before* any `valid()` call, so the last pass's statistics are still pending and
    // the settled value this reads is behind. Order matters: `valid()` below settles them.
    let stale = model
        .clone()
        .into_record()
        .into_bytes()
        .expect("recordable bytes");

    let eval = model.valid();
    let reference = from_burn(eval.forward(x.clone())[3].clone());
    let synced = eval.into_record().into_bytes().expect("recordable bytes");
    assert!(
        worst_difference(&at_defaults, &reference) > 1e-3,
        "the statistics did not move, so neither record can be wrong"
    );

    let load = |bytes: burn::tensor::Bytes| {
        let record = ModuleRecord::from_bytes(bytes).expect("a readable record");
        let fresh = detector(&device);
        from_burn(fresh.load_record(record).valid().forward(x.clone())[3].clone())
    };

    let from_valid = load(synced);
    assert_eq!(
        worst_difference(&from_valid, &reference),
        0.0,
        "a record taken from valid() must reproduce inference exactly"
    );

    let from_training_module = load(stale);
    let lost = worst_difference(&from_training_module, &reference);
    assert!(
        lost > 0.0,
        "recording the training module was expected to lose the pending statistics, \
         but inference agreed to the last bit: has Burn started syncing in into_record? \
         If so, trainer.rs no longer needs to record valid() and the SPEC's quirk is stale."
    );
    eprintln!("statistics lost by recording without valid(): {lost:e}");
}

#[test]
fn a_truncated_checkpoint_is_an_error_and_not_a_panic() {
    let _g = serial();
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).expect("a valid trainer");
    t.train_step(&batch(2, 5), 0.01)
        .expect("a step")
        .expect("metrics");
    let state = t.save_state().expect("a checkpoint");
    for len in [0usize, 4, 8, state.len() / 2] {
        assert!(
            t.load_state(&state[..len]).is_err(),
            "{len} bytes of a checkpoint must not load"
        );
    }
    // Still usable after the failed loads.
    assert!(t.load_state(&state).is_ok());
}
