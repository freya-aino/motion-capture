//! Activation-quantisation sites: the hook a block calls on its output, and the per-thread
//! context that decides what happens there.
//!
//! Weight quantisation is a transformation of an artefact and needs no data. Activation
//! quantisation needs the range of every tensor that flows *between* the blocks, and only a
//! forward pass over real data can say what that is — so, unlike weight quantisation, it needs
//! a seam inside the forward pass. This module is that seam and nothing else: it holds no
//! statistic, no policy and no artefact format. Which statistic turns an observation into a
//! scale, and where the scales are stored, belong to the crate that owns the artefact
//! ([`mocap_burn::fold`](https://docs.rs/mocap-burn), which is why `ActivationRanges` is not
//! here).
//!
//! **A site is where a tensor leaves a block.** [`act`] is called on the output of
//! [`ConvBlock`](crate::blocks::ConvBlock) and [`AttentionBlock`](crate::blocks::AttentionBlock),
//! and in `mocap-burn` on the detector's input image and the backbone's three feature maps:
//! every tensor that crosses from one block to another. The elementwise intermediates *inside*
//! a block are deliberately not sites — the pre-activation convolution output is the int32
//! accumulator an int8 kernel never stores, and a concatenation or a pooling is a view or a mean
//! of values that are already quantised.
//!
//! **Sites are named by call order**, as `<label>#<n>` with `n` counting that label's previous
//! occurrences in this pass. The architectures here are fixed graphs, so the order is a property
//! of the model rather than of the data: the same module visits the same sites in the same order
//! on every input. A name the applying context does not know is reported rather than guessed at.
//!
//! **Outside a context [`act`] is one `Option` check and returns its argument**, so training and
//! ordinary f32 inference run exactly as they did before. Nothing installs a context implicitly:
//! [`observe`] and [`apply`] are the only two ways in, and both take a closure, so a context
//! cannot outlive the pass that wanted it (including when that pass panics).

use burn::prelude::*;
use burn::tensor::DType;
use burn::tensor::quantization::{
    QuantScheme, QuantStore, QuantValue, QuantizationParameters, QuantizedBytes,
};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// What one site saw: its name and every value of the activation, flattened.
///
/// The raw values rather than a summary, because the statistic is the caller's decision and a
/// summary chosen here would make that decision for it. These are activations of one calibration
/// batch on a CPU device, so the whole set is a few megabytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub site: String,
    pub values: Vec<f32>,
}

/// What an [`apply`] pass did, so the caller can refuse an artefact that does not fit the model
/// instead of silently running some of it in f32.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    /// How many sites were quantised.
    pub quantised: usize,
    /// Sites the forward pass visited that the scales did not name; left in f32.
    pub unexpected: Vec<String>,
    /// Scales that name a site the forward pass never visited.
    pub unused: Vec<String>,
}

/// The int8 scheme activations are quantised with: per-tensor symmetric int8, stored natively.
///
/// Deliberately the same rule as the weight path — `value = q * scale` with `q` in
/// `[-127, 127]` — so an int8 artefact has one quantisation convention rather than two.
pub fn scheme() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_store(QuantStore::Native)
}

/// The largest magnitude [`scheme`] can represent at `scale`, which is what a scale means.
pub const LEVELS: f32 = 127.0;

enum Ctx {
    Observe {
        labels: HashMap<&'static str, usize>,
        sites: Vec<Observation>,
    },
    Apply {
        labels: HashMap<&'static str, usize>,
        scales: HashMap<String, f32>,
        unused: HashSet<String>,
        applied: Applied,
    },
}

thread_local! {
    static CTX: RefCell<Option<Ctx>> = const { RefCell::new(None) };
}

/// Takes the context down however the pass ended, so a panicking forward cannot leave one
/// installed for whatever runs next on this thread.
struct Scope;

impl Drop for Scope {
    fn drop(&mut self) {
        CTX.with_borrow_mut(|c| c.take());
    }
}

fn install(ctx: Ctx) -> Scope {
    CTX.with_borrow_mut(|c| {
        assert!(
            c.is_none(),
            "a quantisation context is already installed on this thread"
        );
        *c = Some(ctx);
    });
    Scope
}

/// Runs `run` with every activation site recording its values, and returns what they saw in
/// call order.
pub fn observe<R>(run: impl FnOnce() -> R) -> (Vec<Observation>, R) {
    let scope = install(Ctx::Observe {
        labels: HashMap::new(),
        sites: Vec::new(),
    });
    let out = run();
    let sites = CTX.with_borrow_mut(|c| match c.as_mut() {
        Some(Ctx::Observe { sites, .. }) => std::mem::take(sites),
        _ => Vec::new(),
    });
    drop(scope);
    (sites, out)
}

/// Runs `run` with every named activation site quantised to int8 at its scale and dequantised
/// for the next kernel.
///
/// A site the scales do not name is left in f32 and reported in [`Applied::unexpected`]; a scale
/// no site asked for is reported in [`Applied::unused`]. Neither is an error here, because what
/// to do about a model and an artefact that disagree is the caller's rule.
pub fn apply<R>(scales: &[(&str, f32)], run: impl FnOnce() -> R) -> (Applied, R) {
    let scope = install(Ctx::Apply {
        labels: HashMap::new(),
        scales: scales.iter().map(|(s, v)| ((*s).to_string(), *v)).collect(),
        unused: scales.iter().map(|(s, _)| (*s).to_string()).collect(),
        applied: Applied::default(),
    });
    let out = run();
    let applied = CTX.with_borrow_mut(|c| match c.as_mut() {
        Some(Ctx::Apply {
            applied, unused, ..
        }) => {
            let mut applied = std::mem::take(applied);
            applied.unused = unused.iter().cloned().collect();
            applied.unused.sort();
            applied
        }
        _ => Applied::default(),
    });
    drop(scope);
    (applied, out)
}

/// Whether this thread is inside [`observe`] or [`apply`].
pub fn in_context() -> bool {
    CTX.with_borrow(|c| c.is_some())
}

/// One activation site: `x` on the way out of a block, named `<label>#<n>`.
///
/// Returns `x` unchanged outside a context and in an observing pass, so a calibration pass
/// measures the f32 model rather than a half-quantised one.
pub fn act<const D: usize>(label: &'static str, x: Tensor<D>) -> Tensor<D> {
    CTX.with_borrow_mut(|c| match c.as_mut() {
        None => x,
        Some(Ctx::Observe { labels, sites }) => {
            sites.push(Observation {
                site: name(labels, label),
                values: x
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("f32 activation data"),
            });
            x
        }
        Some(Ctx::Apply {
            labels,
            scales,
            unused,
            applied,
        }) => {
            let site = name(labels, label);
            match scales.get(&site).copied() {
                Some(scale) => {
                    unused.remove(&site);
                    applied.quantised += 1;
                    quantise(x, scale)
                }
                None => {
                    applied.unexpected.push(site);
                    x
                }
            }
        }
    })
}

fn name(labels: &mut HashMap<&'static str, usize>, label: &'static str) -> String {
    let n = labels.entry(label).or_insert(0);
    let at = *n;
    *n += 1;
    format!("{label}#{at}")
}

/// `x` rounded to int8 at `scale` and read back. The intermediate really is int8: it is Burn's
/// own quantised tensor, one `i8` per value plus the scale, which
/// [`quantised_bytes`] reads off.
fn quantise<const D: usize>(x: Tensor<D>, scale: f32) -> Tensor<D> {
    quantised(x, scale).dequantize()
}

/// `x` as an int8 tensor at `scale`, before it is read back.
///
/// A scale of zero would be no scale at all, so an activation that is everywhere zero keeps
/// `1.0` — the rule the weight path uses for an all-zero tensor, and any scale reproduces it.
pub fn quantised<const D: usize>(x: Tensor<D>, scale: f32) -> Tensor<D> {
    let device = x.device();
    let scale = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    let scales = Tensor::<1>::from_data(TensorData::new(vec![scale], vec![1]), &device);
    x.quantize(
        &scheme(),
        QuantizationParameters {
            scales,
            global: None,
        },
    )
}

/// The `i8` values and the scale of a quantised tensor, for an assertion that an activation
/// really is int8 rather than an f32 that has been rounded to int8 levels.
///
/// # Panics
///
/// Panics when `x` is not quantised.
pub fn quantised_bytes<const D: usize>(x: Tensor<D>) -> (Vec<i8>, f32) {
    let data = x.into_data();
    let DType::QFloat(scheme) = data.dtype() else {
        panic!("not a quantised tensor: {:?}", data.dtype());
    };
    let shape = data.shape().clone();
    let bytes = QuantizedBytes {
        shape,
        bytes: data.into_bytes(),
        scheme,
    };
    let (values, params) = bytes.into_vec_i8();
    (values, params.block[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceKind, device};

    fn t(values: Vec<f32>) -> Tensor<1> {
        let n = values.len();
        Tensor::from_data(TensorData::new(values, vec![n]), &device(DeviceKind::Cpu))
    }

    #[test]
    fn outside_a_context_a_site_is_the_identity() {
        assert!(!in_context());
        let x = act("conv", t(vec![1.0, -2.0, 3.0]));
        assert_eq!(
            x.into_data().try_to_vec::<f32>().unwrap(),
            vec![1.0, -2.0, 3.0]
        );
    }

    #[test]
    fn observing_names_sites_by_label_and_call_order() {
        let (sites, ()) = observe(|| {
            act("conv", t(vec![1.0]));
            act("attn", t(vec![2.0]));
            act("conv", t(vec![3.0, -4.0]));
        });
        let names: Vec<&str> = sites.iter().map(|s| s.site.as_str()).collect();
        assert_eq!(names, vec!["conv#0", "attn#0", "conv#1"]);
        assert_eq!(sites[2].values, vec![3.0, -4.0]);
        // The pass is over: the context is gone and the next site is the identity again.
        assert!(!in_context());
    }

    #[test]
    fn a_panicking_pass_leaves_no_context_behind() {
        let caught = std::panic::catch_unwind(|| {
            observe(|| {
                act("conv", t(vec![1.0]));
                panic!("the forward pass failed");
            })
        });
        assert!(caught.is_err());
        assert!(!in_context(), "a panic must not leave a context installed");
    }

    #[test]
    fn applying_quantises_the_sites_it_names_and_reports_the_rest() {
        // scale 1/127, so 1.0 is exactly level 127 and 0.5 rounds to level 64.
        let scale = 1.0 / LEVELS;
        let (applied, out) = apply(&[("conv#0", scale), ("conv#7", scale)], || {
            let a = act("conv", t(vec![1.0, 0.5, -1.0]));
            let b = act("attn", t(vec![0.25]));
            (
                a.into_data().try_to_vec::<f32>().unwrap(),
                b.into_data().try_to_vec::<f32>().unwrap(),
            )
        });
        assert_eq!(applied.quantised, 1);
        assert_eq!(applied.unexpected, vec!["attn#0".to_string()]);
        assert_eq!(applied.unused, vec!["conv#7".to_string()]);
        // 0.5 is not representable at this scale: 0.5 * 127 = 63.5 rounds to 64.
        assert_eq!(out.0, vec![1.0, 64.0 / LEVELS, -1.0]);
        // The site the scales did not name was left alone, not quantised at a guess.
        assert_eq!(out.1, vec![0.25]);
    }

    #[test]
    fn a_quantised_activation_is_int8_values_and_one_scale() {
        let scale = 2.0 / LEVELS;
        let (values, read) = quantised_bytes(quantised(t(vec![2.0, -1.0, 0.0]), scale));
        assert_eq!(values, vec![127, -64, 0]);
        assert_eq!(read, scale);
    }

    #[test]
    fn an_everywhere_zero_activation_keeps_its_values() {
        let (_, out) = apply(&[("conv#0", 0.0)], || {
            act("conv", t(vec![0.0, 0.0]))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        });
        assert_eq!(out, vec![0.0, 0.0]);
    }
}
