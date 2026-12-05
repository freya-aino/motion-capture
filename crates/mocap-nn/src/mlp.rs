//! Generic multilayer perceptrons, the workhorse of the policy networks.
//!
//! The one API decision worth stating: [`Mlp::forward_flat`] takes and returns plain slices.
//! The mapper side (`mocap-rl`) drives a network per control step with one observation vector,
//! never a batch, and must not name a tensor type — that is the whole reason this crate owns
//! the Burn seam. Training goes through [`Mlp::forward`] on real batches.
//!
//! [`MlpConfig::output_gain`] exists for the same reason policy heads are initialised small:
//! a freshly built actor should start near its action-space centre rather than saturated. A
//! gain of exactly zero makes the untrained output exactly zero, which is the usual choice for
//! a value head or a residual correction.

use crate::error::NnError;
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, relu, silu, tanh};
use serde::{Deserialize, Serialize};

/// Which nonlinearity goes between hidden layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    #[default]
    Relu,
    Gelu,
    Silu,
    Tanh,
}

impl Activation {
    /// Applies the nonlinearity elementwise.
    pub fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Activation::Relu => relu(x),
            Activation::Gelu => gelu(x),
            Activation::Silu => silu(x),
            Activation::Tanh => tanh(x),
        }
    }
}

/// The shape of an [`Mlp`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpConfig {
    pub input: usize,
    /// Hidden widths, in order. Empty means a single linear layer.
    pub hidden: Vec<usize>,
    pub output: usize,
    pub activation: Activation,
    /// Layer-normalise every hidden layer, before the nonlinearity.
    pub layer_norm: bool,
    /// Final-layer weight scale; 0.0 makes the untrained output exactly zero.
    pub output_gain: f32,
}

impl MlpConfig {
    /// A two-hidden-layer network of `width`, ReLU, no layer norm, unit output gain.
    pub fn new(input: usize, output: usize, width: usize) -> MlpConfig {
        MlpConfig {
            input,
            hidden: vec![width, width],
            output,
            activation: Activation::Relu,
            layer_norm: false,
            output_gain: 1.0,
        }
    }

    /// Rejects a shape that cannot be built.
    pub fn validate(&self) -> Result<(), NnError> {
        if self.input == 0 || self.output == 0 {
            return Err(NnError::Config(format!(
                "an mlp needs a nonzero input and output, got {} and {}",
                self.input, self.output
            )));
        }
        if self.hidden.contains(&0) {
            return Err(NnError::Config(format!(
                "hidden widths must be nonzero, got {:?}",
                self.hidden
            )));
        }
        if !self.output_gain.is_finite() || self.output_gain < 0.0 {
            return Err(NnError::Config(format!(
                "output_gain must be finite and non-negative, got {}",
                self.output_gain
            )));
        }
        Ok(())
    }
}

/// `hidden.len()` layer-normed, activated layers followed by a linear output layer.
#[derive(Module, Debug)]
pub struct Mlp {
    /// One per hidden layer, plus the output layer last. Never empty.
    layers: Vec<Linear>,
    /// One per hidden layer, or empty when `layer_norm` is off.
    norms: Vec<LayerNorm>,
    #[module(skip)]
    activation: Activation,
    #[module(skip)]
    input: usize,
    #[module(skip)]
    output: usize,
}

impl Mlp {
    /// Builds the network. Widths come straight from `cfg`.
    ///
    /// # Panics
    /// If `cfg` does not [`validate`](MlpConfig::validate): a bad shape is a wiring bug, and
    /// the fallible constructors that take an `MlpConfig` check it before they get here.
    pub fn new(cfg: &MlpConfig, device: &Device) -> Mlp {
        cfg.validate().expect("a valid mlp shape");
        let mut layers = Vec::with_capacity(cfg.hidden.len() + 1);
        let mut norms = Vec::with_capacity(if cfg.layer_norm { cfg.hidden.len() } else { 0 });
        let mut width = cfg.input;
        for hidden in &cfg.hidden {
            layers.push(LinearConfig::new(width, *hidden).init(device));
            if cfg.layer_norm {
                norms.push(LayerNormConfig::new(*hidden).init(device));
            }
            width = *hidden;
        }
        layers.push(
            LinearConfig::new(width, cfg.output)
                .with_initializer(output_initializer(width, cfg.output_gain))
                .init(device),
        );
        Mlp {
            layers,
            norms,
            activation: cfg.activation,
            input: cfg.input,
            output: cfg.output,
        }
    }

    /// Width of the expected input vector.
    pub fn input(&self) -> usize {
        self.input
    }

    /// Width of the produced output vector.
    pub fn output(&self) -> usize {
        self.output
    }

    /// `[batch, input]` to `[batch, output]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let last = self.layers.len() - 1;
        let mut x = x;
        for (i, layer) in self.layers.iter().take(last).enumerate() {
            x = layer.forward(x);
            if let Some(norm) = self.norms.get(i) {
                x = norm.forward(x);
            }
            x = self.activation.apply(x);
        }
        self.layers[last].forward(x)
    }

    /// One observation in, one action (or value) out: a batch of one, with no Burn type in
    /// the signature. `device` is the device the parameters live on; its autodiff association
    /// is dropped, since nothing here is differentiated.
    ///
    /// # Panics
    /// If `x` is not [`input`](Self::input) long.
    pub fn forward_flat(&self, x: &[f32], device: &Device) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.input,
            "forwarding {} values through a {} wide input",
            x.len(),
            self.input
        );
        let device = device.clone().inner();
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), vec![1, self.input]), &device);
        to_vec(self.valid().forward(x))
    }
}

/// The final layer's initialiser for `gain`.
///
/// `Zeros` at a gain of zero so that the untrained output is exactly zero (the bias is drawn
/// from the same initialiser, so it has to be zero too); otherwise a normal distribution whose
/// deviation is `gain` times the usual `1/sqrt(fan_in)`.
fn output_initializer(fan_in: usize, gain: f32) -> Initializer {
    if gain == 0.0 {
        Initializer::Zeros
    } else {
        Initializer::Normal {
            mean: 0.0,
            std: gain as f64 / (fan_in as f64).sqrt(),
        }
    }
}

/// A tensor's values as a flat `f32` vector, row-major.
pub(crate) fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .expect("f32 tensor data")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceKind, train_device};
    use burn::optim::{GradientsParams, SgdConfig};
    use mocap_data::rng::Rng;
    use std::sync::Mutex;

    /// Burn's seed is per-device and global, so seeded tests must not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn cfg(input: usize, output: usize) -> MlpConfig {
        MlpConfig {
            input,
            hidden: vec![8, 6],
            output,
            activation: Activation::Relu,
            layer_norm: false,
            output_gain: 1.0,
        }
    }

    fn matrix(rows: usize, cols: usize, data: Vec<f32>, device: &Device) -> Tensor<2> {
        Tensor::from_data(TensorData::new(data, vec![rows, cols]), device)
    }

    #[test]
    fn forward_maps_a_batch_of_seven_from_input_to_output_width() {
        let device = Device::flex();
        let net = Mlp::new(&cfg(5, 3), &device);
        let x = Tensor::<2>::zeros([7, 5], &device);
        assert_eq!(net.forward(x).dims(), [7, 3]);
    }

    #[test]
    fn a_network_with_no_hidden_layers_is_one_linear_layer() {
        let device = Device::flex();
        let mut c = cfg(4, 2);
        c.hidden = Vec::new();
        let net = Mlp::new(&c, &device);
        assert_eq!(
            net.forward(Tensor::<2>::zeros([3, 4], &device)).dims(),
            [3, 2]
        );
    }

    #[test]
    fn output_gain_zero_gives_exactly_zero() {
        let device = Device::flex();
        let mut c = cfg(5, 3);
        c.output_gain = 0.0;
        let net = Mlp::new(&c, &device);
        let x = matrix(7, 5, (0..35).map(|i| i as f32 - 17.0).collect(), &device);
        let out = to_vec(net.forward(x));
        assert_eq!(out, vec![0.0; 21]);
        assert_eq!(
            net.forward_flat(&[1.0, -2.0, 3.0, -4.0, 5.0], &device),
            vec![0.0; 3]
        );
    }

    #[test]
    fn layer_norm_adds_one_norm_per_hidden_layer_and_keeps_the_shape() {
        let device = Device::flex();
        for layer_norm in [false, true] {
            let mut c = cfg(5, 3);
            c.layer_norm = layer_norm;
            let net = Mlp::new(&c, &device);
            assert_eq!(net.norms.len(), if layer_norm { 2 } else { 0 });
            let x = matrix(7, 5, (0..35).map(|i| i as f32 * 0.25).collect(), &device);
            let out = to_vec(net.forward(x));
            assert_eq!(out.len(), 21);
            assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        }
    }

    #[test]
    fn layer_norm_keeps_the_output_bounded_under_a_huge_input() {
        // Layer norm removes the scale of the hidden activations, so the output stays of the
        // output layer's own scale however large the input. Without it the scale passes
        // straight through the ReLU to the output.
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 3).inner();
        let huge: Vec<f32> = [0.5f32, -1.0, 2.0, 0.25, -0.75]
            .iter()
            .map(|v| v * 1e6)
            .collect();
        let magnitude = |layer_norm| {
            let mut c = cfg(5, 3);
            c.hidden = vec![8];
            c.layer_norm = layer_norm;
            Mlp::new(&c, &device)
                .forward_flat(&huge, &device)
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()))
        };
        assert!(magnitude(true) < 100.0, "{}", magnitude(true));
        assert!(magnitude(false) > 1000.0, "{}", magnitude(false));
    }

    #[test]
    fn forward_flat_agrees_with_a_batch_of_one_forward() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 11).inner();
        let net = Mlp::new(&cfg(5, 3), &device);
        let x = vec![0.3, -1.25, 2.0, 0.0, 7.5];
        let batched = to_vec(net.forward(matrix(1, 5, x.clone(), &device)));
        let flat = net.forward_flat(&x, &device);
        assert_eq!(flat.len(), 3);
        for (f, b) in flat.iter().zip(&batched) {
            assert!((f - b).abs() < 1e-6, "{f} vs {b}");
        }
    }

    #[test]
    fn two_hundred_steps_cut_the_loss_on_a_linear_target_by_ninety_percent() {
        let _guard = SERIAL.lock().unwrap();
        let device = train_device(DeviceKind::Cpu, 5);
        let mut rng = Rng::new(17);
        let xs: Vec<f32> = (0..64).map(|_| rng.range_f32(-1.0, 1.0)).collect();
        let ys: Vec<f32> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        let x = matrix(64, 1, xs, &device);
        let y = matrix(64, 1, ys, &device);

        let mut c = cfg(1, 1);
        c.hidden = vec![16];
        let mut net = Some(Mlp::new(&c, &device));
        let mut optim = SgdConfig::new().init();
        let mse = |net: &Mlp| (net.forward(x.clone()) - y.clone()).powi_scalar(2).mean();

        let first =
            mse(net.as_ref().expect("model is always present between steps")).into_scalar::<f32>();
        let mut last = first;
        for _ in 0..200 {
            let model = net.take().expect("model is always present between steps");
            let loss = mse(&model);
            last = loss.clone().into_scalar::<f32>();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            net = Some(optim.step(0.05, model, grads));
        }
        let after =
            mse(net.as_ref().expect("model is always present between steps")).into_scalar::<f32>();
        assert!(
            after <= first * 0.1,
            "loss {first} -> {after} (last step {last}) is not a 90% drop"
        );
    }

    #[test]
    fn a_zero_width_layer_is_rejected() {
        let mut c = cfg(4, 2);
        c.hidden = vec![3, 0];
        assert!(c.validate().is_err());
        c.hidden = vec![3];
        c.input = 0;
        assert!(c.validate().is_err());
        c.input = 4;
        c.output_gain = -1.0;
        assert!(c.validate().is_err());
    }
}
