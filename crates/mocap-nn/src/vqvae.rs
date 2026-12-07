//! A vector-quantised autoencoder over motion windows: the motion prior.
//!
//! A window of pose data goes in, a quantised latent comes out, and a reconstruction of the
//! window comes back. This is the port of the prototype `VQVAE`
//! (`legacy/motion_capture/model.py`) — the architecture, not the code.
//!
//! **Architecture.** Encoder and decoder are [`Mlp`]s over the *flattened* window
//! (`frames * width` values), not transformers over a frame sequence. The legacy model put a
//! `nn.Transformer` on each side of the codebook, and [`crate::blocks::AttentionBlock`] is here
//! for whoever wants that, but the choice costs more than it buys at the sizes this workspace
//! can actually run: the reference backend is `flex` (pure-Rust CPU), the windows are a handful
//! of frames, and the training this crate can honestly assert is a few hundred steps inside a
//! unit test. Multi-head attention over four to sixteen frames spends most of its time on
//! projections of a sequence short enough for a dense layer to see whole. The frame axis is
//! still configuration ([`VqvaeConfig::frames`]), so a sequence encoder can replace the
//! flattening without moving the seam, and that is the thing to revisit when there is a corpus
//! and a GPU.
//!
//! **Quantisation.** A straight-through estimator, not an EMA codebook: the decoder reads
//! `z_e + (z_q - z_e).detach()`, so the reconstruction gradient reaches the encoder unchanged
//! while the codebook is trained by the optimiser like every other parameter. The alternative
//! (an EMA codebook updated outside the optimiser) buys stability on large corpora and costs a
//! second update path through a non-trainable parameter; with one optimiser and `crate::optim`
//! already in place, the straight-through form is the smaller thing to get right.
//!
//! **Three loss terms**, as in the original formulation:
//! - reconstruction, `mse(decode(z_st), x)`, which trains the encoder and the decoder;
//! - codebook, `mse(z_q, sg[z_e])`, which pulls the chosen entries towards the encoder;
//! - commitment, `mse(z_e, sg[z_q])`, weighted by [`VqvaeConfig::commitment`], which pulls the
//!   encoder towards its entry so the two do not chase each other.
//!
//! **Dead codebook entries** are the standard failure mode here: an entry that wins no window
//! early on receives no gradient from either the codebook or the commitment term, so it never
//! moves, so it never wins — and the model quietly becomes an autoencoder with one code. This
//! module does something about it rather than hoping: [`VqvaeTrainConfig::restart_after`] steps
//! after the last check, every entry that has won nothing since is re-seeded onto a live
//! encoder output from the current batch, plus a little jitter from
//! [`mocap_data::rng::Rng`] so two dead entries re-seeded from the same window do not stay
//! identical. The re-seed goes through [`burn::module::Param::map`], which keeps the parameter's
//! id, so the optimiser's state for the codebook survives it. [`VqvaeTrainer::usage`] and
//! [`VqvaeTrainer::codes_used`] report what the codebook actually does, and
//! [`VqvaeMetrics::restarted`] says how many entries a step revived.
//!
//! **The RL-facing API takes plain slices.** [`Vqvae::encode_flat`],
//! [`Vqvae::reconstruct_flat`] and [`Vqvae::code_flat`] take a window of `f32` and return
//! `f32`, like [`Mlp::forward_flat`] and `crate::policy::ActorCritic::act`: the mapper side
//! never names a tensor type, which is the whole reason this crate owns the Burn seam.

use crate::backend::{DeviceKind, train_device};
use crate::checkpoint;
use crate::error::NnError;
use crate::mlp::{Activation, Mlp, MlpConfig, to_vec};
use crate::optim::OptimSpec;
use burn::module::{Module, Param};
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::Distribution;
use mocap_data::rng::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Width of the latent, and the default for [`VqvaeConfig::latent`].
///
/// It is 32 because that is `mocap_style::params::LATENT_DIMS`, the width of the style-latent
/// slot `mocap_rl::obs::ObsLayout` reserves — the slot this prior's latent is meant to fill, so
/// that adding the prior is not a layout change. This crate may not depend on either of those
/// (`tools/check_deps.py`: `mocap-nn` depends only on `mocap-core` and `mocap-data`), so the
/// constant is restated here and pinned by a test on each side. If the two ever disagree, one
/// of the two tests fails instead of the observation layout silently drifting.
pub const DEFAULT_LATENT: usize = 32;

/// The shape of a [`Vqvae`].
///
/// The window is configuration, not a constant: the consumer owns the pose layout
/// (`mocap_rl::obs` builds a window out of `mocap-rig`'s joint count) and this crate cannot see
/// it, so it is told the two numbers instead of deriving them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VqvaeConfig {
    /// Frames in one window.
    pub frames: usize,
    /// Values per frame, whatever the consumer packs into a frame.
    pub width: usize,
    /// Width of the latent, i.e. of one codebook entry. See [`DEFAULT_LATENT`].
    pub latent: usize,
    /// Codebook entries.
    pub entries: usize,
    /// Hidden widths of the encoder; the decoder uses them reversed.
    pub hidden: Vec<usize>,
    pub activation: Activation,
    /// Weight of the commitment term (`beta` in the VQ-VAE paper, where it is 0.25).
    ///
    /// It travels with the architecture rather than with the training configuration so that a
    /// checkpointed config reproduces the objective, not just the shapes.
    pub commitment: f32,
}

impl VqvaeConfig {
    /// A window of `frames * width`, a [`DEFAULT_LATENT`] wide latent, `entries` codes and two
    /// hidden layers of `width`.
    pub fn new(frames: usize, width: usize, entries: usize, hidden: usize) -> VqvaeConfig {
        VqvaeConfig {
            frames,
            width,
            latent: DEFAULT_LATENT,
            entries,
            hidden: vec![hidden, hidden],
            activation: Activation::Silu,
            commitment: 0.25,
        }
    }

    /// Values in one window: what the flat API takes and returns.
    pub fn window(&self) -> usize {
        self.frames * self.width
    }

    /// Rejects a shape that cannot be built.
    pub fn validate(&self) -> Result<(), NnError> {
        if self.frames == 0 || self.width == 0 {
            return Err(NnError::Config(format!(
                "a window needs a nonzero frame count and width, got {} and {}",
                self.frames, self.width
            )));
        }
        if self.latent == 0 {
            return Err(NnError::Config("the latent width must be nonzero".into()));
        }
        if self.entries < 2 {
            return Err(NnError::Config(format!(
                "a codebook of {} entries quantises nothing; use at least two",
                self.entries
            )));
        }
        if self.hidden.contains(&0) {
            return Err(NnError::Config(format!(
                "hidden widths must be nonzero, got {:?}",
                self.hidden
            )));
        }
        if !self.commitment.is_finite() || self.commitment < 0.0 {
            return Err(NnError::Config(format!(
                "commitment must be finite and non-negative, got {}",
                self.commitment
            )));
        }
        Ok(())
    }

    /// The encoder's shape: a window in, a latent out.
    fn encoder(&self) -> MlpConfig {
        MlpConfig {
            input: self.window(),
            hidden: self.hidden.clone(),
            output: self.latent,
            activation: self.activation,
            layer_norm: true,
            output_gain: 1.0,
        }
    }

    /// The decoder's shape: a latent in, a window out. Hidden widths mirrored.
    fn decoder(&self) -> MlpConfig {
        let mut hidden = self.hidden.clone();
        hidden.reverse();
        MlpConfig {
            input: self.latent,
            hidden,
            output: self.window(),
            activation: self.activation,
            layer_norm: true,
            output_gain: 1.0,
        }
    }
}

/// Everything one batched forward pass produces.
#[derive(Clone, Debug)]
pub struct Forward {
    /// The encoder's continuous output `z_e`, `[batch, latent]`.
    pub latent: Tensor<2>,
    /// The nearest codebook entries `z_q`, `[batch, latent]`. Differentiable in the codebook.
    pub quantised: Tensor<2>,
    /// What the decoder read: `z_e + (z_q - z_e).detach()`, the straight-through latent.
    pub passthrough: Tensor<2>,
    /// Which entry each window chose, `[batch]`.
    pub indices: Tensor<1, Int>,
    /// The reconstruction, `[batch, frames * width]`.
    pub reconstruction: Tensor<2>,
}

/// The three loss terms and their weighted sum.
#[derive(Clone, Debug)]
pub struct Losses {
    pub reconstruction: Tensor<1>,
    pub codebook: Tensor<1>,
    /// Already multiplied by [`VqvaeConfig::commitment`].
    pub commitment: Tensor<1>,
    pub total: Tensor<1>,
}

/// Encoder, codebook and decoder.
#[derive(Module, Debug)]
pub struct Vqvae {
    encoder: Mlp,
    decoder: Mlp,
    /// `[entries, latent]`, trained by the optimiser (straight-through, not EMA).
    codebook: Param<Tensor<2>>,
    #[module(skip)]
    cfg: VqvaeConfig,
}

impl Vqvae {
    /// Builds the model.
    ///
    /// The codebook is drawn uniformly from `±1/entries`, as in the reference VQ-VAE
    /// implementation: entries start close together and near zero, which is where an untrained
    /// encoder's outputs are, so the first few steps have something to choose between.
    ///
    /// # Panics
    /// If `cfg` does not [`validate`](VqvaeConfig::validate): a bad shape is a wiring bug, and
    /// the fallible constructors that take a `VqvaeConfig` check it before they get here.
    pub fn new(cfg: &VqvaeConfig, device: &Device) -> Vqvae {
        cfg.validate().expect("a valid vqvae shape");
        let spread = 1.0 / cfg.entries as f64;
        Vqvae {
            encoder: Mlp::new(&cfg.encoder(), device),
            decoder: Mlp::new(&cfg.decoder(), device),
            codebook: Param::from_tensor(Tensor::<2>::random(
                [cfg.entries, cfg.latent],
                Distribution::Uniform(-spread, spread),
                device,
            )),
            cfg: cfg.clone(),
        }
    }

    /// The shape this model was built with.
    pub fn config(&self) -> &VqvaeConfig {
        &self.cfg
    }

    /// Values in one window.
    pub fn window(&self) -> usize {
        self.cfg.window()
    }

    /// Width of the latent this model produces.
    pub fn latent_dim(&self) -> usize {
        self.cfg.latent
    }

    /// Codebook entries.
    pub fn entries(&self) -> usize {
        self.cfg.entries
    }

    /// The device the parameters live on, without its autodiff association.
    pub fn device(&self) -> Device {
        self.codebook.val().device().inner()
    }

    /// `[batch, frames * width]` to the continuous latent `[batch, latent]`.
    pub fn encode(&self, windows: Tensor<2>) -> Tensor<2> {
        self.encoder.forward(windows)
    }

    /// `[batch, latent]` to a reconstructed window `[batch, frames * width]`.
    pub fn decode(&self, latent: Tensor<2>) -> Tensor<2> {
        self.decoder.forward(latent)
    }

    /// The nearest codebook entry to each row of `latent`, by squared Euclidean distance.
    ///
    /// `|z - e|² = |z|² - 2 z·e + |e|²`, which is one matrix multiply rather than a `[batch,
    /// entries, latent]` difference tensor.
    pub fn nearest(&self, latent: &Tensor<2>) -> Tensor<1, Int> {
        let book = self.codebook.val();
        let z2 = latent.clone().powi_scalar(2).sum_dim(1);
        let e2 = book.clone().powi_scalar(2).sum_dim(1).transpose();
        let cross = latent.clone().matmul(book.transpose()).mul_scalar(-2.0);
        (cross + z2 + e2).argmin(1).reshape([latent.dims()[0]])
    }

    /// Encode, quantise, decode.
    pub fn forward(&self, windows: Tensor<2>) -> Forward {
        let latent = self.encode(windows);
        let indices = self.nearest(&latent);
        let quantised = self.codebook.val().select(0, indices.clone());
        // Straight through: the decoder sees the quantised vector, but the gradient that
        // arrives at `latent` is the one that arrived at `passthrough`, unmodified.
        let passthrough = latent.clone() + (quantised.clone() - latent.clone()).detach();
        let reconstruction = self.decode(passthrough.clone());
        Forward {
            latent,
            quantised,
            passthrough,
            indices,
            reconstruction,
        }
    }

    /// The three terms of the VQ-VAE objective at `windows`, and their sum.
    pub fn losses(&self, windows: Tensor<2>) -> (Losses, Forward) {
        let out = self.forward(windows.clone());
        let reconstruction = (out.reconstruction.clone() - windows).powi_scalar(2).mean();
        let codebook = (out.quantised.clone() - out.latent.clone().detach())
            .powi_scalar(2)
            .mean();
        let commitment = (out.latent.clone() - out.quantised.clone().detach())
            .powi_scalar(2)
            .mean()
            .mul_scalar(self.cfg.commitment);
        let total = reconstruction.clone() + codebook.clone() + commitment.clone();
        (
            Losses {
                reconstruction,
                codebook,
                commitment,
                total,
            },
            out,
        )
    }

    /// One window in, its quantised latent out: the slice-only entry point the mapper side
    /// uses to fill the observation's latent slot.
    ///
    /// # Panics
    /// If `window` is not [`window`](Self::window) long.
    pub fn encode_flat(&self, window: &[f32]) -> Vec<f32> {
        let net = self.valid();
        to_vec(net.quantise_one(self.matrix(window)).0)
    }

    /// One window in, its reconstruction out, both as plain slices.
    ///
    /// # Panics
    /// If `window` is not [`window`](Self::window) long.
    pub fn reconstruct_flat(&self, window: &[f32]) -> Vec<f32> {
        let net = self.valid();
        to_vec(net.forward(self.matrix(window)).reconstruction)
    }

    /// One window in, the index of the codebook entry it chose out.
    ///
    /// # Panics
    /// If `window` is not [`window`](Self::window) long.
    pub fn code_flat(&self, window: &[f32]) -> usize {
        let net = self.valid();
        net.quantise_one(self.matrix(window)).1
    }

    /// The codebook as `entries` rows of `latent` values, row-major.
    pub fn codebook(&self) -> Vec<f32> {
        to_vec(self.codebook.val())
    }

    /// A batch of one on the parameters' device, with the autodiff association dropped.
    ///
    /// # Panics
    /// If `window` is not [`window`](Self::window) long.
    fn matrix(&self, window: &[f32]) -> Tensor<2> {
        assert_eq!(
            window.len(),
            self.window(),
            "a {} value window in a {} frame by {} model",
            window.len(),
            self.cfg.frames,
            self.cfg.width
        );
        Tensor::from_data(
            TensorData::new(window.to_vec(), vec![1, self.window()]),
            &self.device(),
        )
    }

    /// The quantised latent of a batch of one, and which entry it chose.
    fn quantise_one(&self, window: Tensor<2>) -> (Tensor<2>, usize) {
        let latent = self.encode(window);
        let indices = self.nearest(&latent);
        let chosen = to_indices(indices.clone())[0];
        (self.codebook.val().select(0, indices), chosen)
    }

    /// Replaces the rows `dead` of the codebook with `seeds` (one row of `latent` values per
    /// dead entry), keeping the parameter's id so the optimiser's state for it survives.
    fn reseed(self, dead: &[usize], seeds: &[f32]) -> Vqvae {
        let (entries, latent) = (self.cfg.entries, self.cfg.latent);
        let mut data = to_vec(self.codebook.val().detach());
        for (slot, entry) in dead.iter().enumerate() {
            data[entry * latent..(entry + 1) * latent]
                .copy_from_slice(&seeds[slot * latent..(slot + 1) * latent]);
        }
        let Vqvae {
            encoder,
            decoder,
            codebook,
            cfg,
        } = self;
        let codebook = codebook.map(|t| {
            let device = t.device();
            Tensor::from_data(TensorData::new(data, vec![entries, latent]), &device).require_grad()
        });
        Vqvae {
            encoder,
            decoder,
            codebook,
            cfg,
        }
    }
}

/// How to train a [`Vqvae`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VqvaeTrainConfig {
    pub lr: f64,
    pub optim: OptimSpec,
    pub max_grad_norm: Option<f32>,
    /// Seeds the device RNG (weights) and the restart jitter.
    pub seed: u64,
    /// Check for dead codebook entries every this many steps; `0` turns restarts off.
    pub restart_after: usize,
    /// Half-width of the uniform jitter added to a re-seeded entry.
    pub restart_jitter: f32,
}

impl Default for VqvaeTrainConfig {
    fn default() -> VqvaeTrainConfig {
        VqvaeTrainConfig {
            lr: 1e-3,
            optim: OptimSpec::default(),
            max_grad_norm: Some(1.0),
            seed: 0,
            restart_after: 10,
            restart_jitter: 0.01,
        }
    }
}

impl VqvaeTrainConfig {
    /// Rejects a configuration that cannot be honoured.
    pub fn validate(&self) -> Result<(), NnError> {
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(NnError::Config(format!(
                "lr must be finite and positive, got {}",
                self.lr
            )));
        }
        if !self.restart_jitter.is_finite() || self.restart_jitter < 0.0 {
            return Err(NnError::Config(format!(
                "restart_jitter must be finite and non-negative, got {}",
                self.restart_jitter
            )));
        }
        Ok(())
    }
}

/// What one training step cost and did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VqvaeMetrics {
    pub reconstruction: f32,
    pub codebook: f32,
    pub commitment: f32,
    pub total: f32,
    /// Distinct codebook entries this batch chose.
    pub codes_used: usize,
    /// Dead entries re-seeded after this step.
    pub restarted: usize,
}

/// A [`Vqvae`], its optimiser, and the codebook bookkeeping that keeps the prior honest.
pub struct VqvaeTrainer {
    train: VqvaeTrainConfig,
    cfg: VqvaeConfig,
    /// Burn's optimiser step is by-value, so the model is `take()`n around it.
    net: Option<Vqvae>,
    optim: ModuleOptimizer,
    device: Device,
    /// Jitters re-seeded codebook entries; advances across steps.
    rng: Rng,
    /// Times each entry has been chosen since the trainer was built.
    usage: Vec<u64>,
    /// The same since the last restart check, which is what decides "dead".
    since_check: Vec<u64>,
    steps: usize,
    restarts: usize,
}

impl VqvaeTrainer {
    /// Builds the model on a device of `kind` and seeds it from `train.seed`.
    pub fn new(
        cfg: VqvaeConfig,
        train: VqvaeTrainConfig,
        kind: DeviceKind,
    ) -> Result<VqvaeTrainer, NnError> {
        cfg.validate()?;
        train.validate()?;
        let device = train_device(kind, train.seed);
        Ok(VqvaeTrainer {
            net: Some(Vqvae::new(&cfg, &device)),
            optim: train.optim.init(train.max_grad_norm),
            rng: Rng::from_parts(&[train.seed, 0x5651]),
            usage: vec![0; cfg.entries],
            since_check: vec![0; cfg.entries],
            steps: 0,
            restarts: 0,
            device,
            cfg,
            train,
        })
    }

    /// The model, for the flat API and for inspection.
    pub fn model(&self) -> &Vqvae {
        self.net
            .as_ref()
            .expect("model is always present between steps")
    }

    /// Times each codebook entry has been chosen since the trainer was built.
    pub fn usage(&self) -> &[u64] {
        &self.usage
    }

    /// Codebook entries that have been chosen at least once: one entry means the model has
    /// collapsed to a single code and the quantisation is doing nothing.
    pub fn codes_used(&self) -> usize {
        self.usage.iter().filter(|u| **u > 0).count()
    }

    /// Dead entries re-seeded so far.
    pub fn restarts(&self) -> usize {
        self.restarts
    }

    /// One optimiser step on a batch of windows, flat and row-major: `batch * frames * width`
    /// values, no tensor type in sight.
    pub fn step(&mut self, windows: &[f32]) -> Result<VqvaeMetrics, NnError> {
        let window = self.cfg.window();
        if windows.is_empty() || !windows.len().is_multiple_of(window) {
            return Err(NnError::Shape(format!(
                "{} values is not a nonzero whole number of {} frame by {} windows",
                windows.len(),
                self.cfg.frames,
                self.cfg.width
            )));
        }
        let batch = windows.len() / window;
        let x = Tensor::<2>::from_data(
            TensorData::new(windows.to_vec(), vec![batch, window]),
            &self.device,
        );

        let seen = RefCell::new(None);
        let loss = |model: &Vqvae| {
            let (losses, out) = model.losses(x.clone());
            *seen.borrow_mut() = Some((
                VqvaeMetrics {
                    reconstruction: losses.reconstruction.clone().into_scalar::<f32>(),
                    codebook: losses.codebook.clone().into_scalar::<f32>(),
                    commitment: losses.commitment.clone().into_scalar::<f32>(),
                    total: losses.total.clone().into_scalar::<f32>(),
                    codes_used: 0,
                    restarted: 0,
                },
                to_indices(out.indices),
            ));
            losses.total
        };
        let model = self
            .net
            .take()
            .expect("model is always present between steps");
        let (model, _) = crate::optim::step(model, &mut self.optim, self.train.lr, None, loss);
        self.net = Some(model);

        let (mut metrics, chosen) = seen.into_inner().expect("the loss closure ran");
        for entry in &chosen {
            self.usage[*entry] += 1;
            self.since_check[*entry] += 1;
        }
        let mut distinct: Vec<usize> = chosen;
        distinct.sort_unstable();
        distinct.dedup();
        metrics.codes_used = distinct.len();

        self.steps += 1;
        if self.train.restart_after > 0 && self.steps.is_multiple_of(self.train.restart_after) {
            metrics.restarted = self.restart_dead(x);
            self.restarts += metrics.restarted;
            self.since_check.iter_mut().for_each(|u| *u = 0);
        }
        Ok(metrics)
    }

    /// Re-seeds every entry unused since the last check onto a live encoder output from this
    /// batch, and returns how many it moved.
    ///
    /// The seeds come from the encoder as it is *after* the step, so a revived entry starts
    /// where windows actually are rather than where the initialiser put it.
    fn restart_dead(&mut self, windows: Tensor<2>) -> usize {
        let dead: Vec<usize> = self
            .since_check
            .iter()
            .enumerate()
            .filter(|(_, used)| **used == 0)
            .map(|(entry, _)| entry)
            .collect();
        if dead.is_empty() {
            return 0;
        }
        let model = self
            .net
            .take()
            .expect("model is always present between steps");
        let latent = self.cfg.latent;
        let live = to_vec(model.valid().encode(windows.detach().inner()));
        let batch = live.len() / latent;
        let mut seeds = Vec::with_capacity(dead.len() * latent);
        for _ in &dead {
            let row = self.rng.below(batch);
            for v in &live[row * latent..(row + 1) * latent] {
                let jitter = self
                    .rng
                    .range_f32(-self.train.restart_jitter, self.train.restart_jitter);
                seeds.push(v + jitter);
            }
        }
        self.net = Some(model.reseed(&dead, &seeds));
        dead.len()
    }

    /// The model and the optimiser state, in that order, in one buffer, in
    /// [`crate::checkpoint`]'s section framing — the same two-section layout
    /// `crate::ppo::PpoLearner` and `mocap_burn`'s trainer write.
    ///
    /// The codebook usage counters are training bookkeeping and do not travel: a loaded model
    /// reports the usage of what it has been asked since, not of the run that trained it.
    pub fn save(&self) -> Result<Vec<u8>, NnError> {
        let err = |e: burn::store::RecordError| NnError::Record(e.to_string());
        let model = self
            .model()
            .clone()
            .valid()
            .into_record()
            .into_bytes()
            .map_err(err)?;
        let optim = self.optim.into_bytes().map_err(err)?;
        Ok(checkpoint::pack(&[&model, &optim]))
    }

    /// Restores what [`save`](Self::save) wrote into a trainer of the same shape.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), NnError> {
        let err = |e: burn::store::RecordError| NnError::Record(e.to_string());
        let sections = checkpoint::unpack(bytes, 2)?;
        let record =
            ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(sections[0].to_vec()))
                .map_err(err)?;
        self.net = Some(
            self.net
                .take()
                .expect("model is always present between steps")
                .load_record(record)
                .train(),
        );
        let optim = std::mem::replace(
            &mut self.optim,
            OptimSpec::default().init(self.train.max_grad_norm),
        );
        self.optim = optim
            .from_bytes(burn::tensor::Bytes::from_bytes_vec(sections[1].to_vec()))
            .map_err(err)?;
        Ok(())
    }
}

/// An integer tensor's values as a flat `usize` vector.
fn to_indices(t: Tensor<1, Int>) -> Vec<usize> {
    t.into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .expect("int tensor data")
        .into_iter()
        .map(|i| i as usize)
        .collect()
}

/// `count` synthetic windows of `cfg`'s shape, flat and row-major, reproducible from `seed`.
///
/// **This is synthetic structure, not motion.** Every channel is a sum of
/// [`HARMONICS`] sinusoids with their own amplitude, frequency and phase, drawn once from
/// `seed`, and every window is a different stretch of the same signals. That gives the prior
/// something with real temporal structure to find — neighbouring frames are related, and the
/// windows live on a low-dimensional manifold — which is what a wiring check needs. It says
/// nothing about human motion: no corpus is involved, no joint limit, no contact, no dynamics.
pub fn synthetic_windows(cfg: &VqvaeConfig, count: usize, seed: u64) -> Vec<f32> {
    /// Sinusoids summed per channel.
    const HARMONICS: usize = 3;
    /// Seconds between frames of a window, so a window is a fraction of a cycle.
    const DT: f32 = 0.25;

    let mut rng = Rng::new(seed);
    // Per channel, per harmonic: amplitude, angular frequency, phase.
    let waves: Vec<[(f32, f32, f32); HARMONICS]> = (0..cfg.width)
        .map(|_| {
            std::array::from_fn(|_| {
                (
                    rng.range_f32(0.2, 1.0),
                    rng.range_f32(0.4, 2.0),
                    rng.range_f32(0.0, std::f32::consts::TAU),
                )
            })
        })
        .collect();
    let mut out = Vec::with_capacity(count * cfg.window());
    for _ in 0..count {
        let start = rng.range_f32(0.0, 100.0);
        for frame in 0..cfg.frames {
            let t = start + frame as f32 * DT;
            for channel in &waves {
                out.push(
                    channel
                        .iter()
                        .map(|(amp, freq, phase)| amp * (freq * t + phase).sin())
                        .sum(),
                );
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small enough to train a few hundred steps on `flex` inside a test, big enough that the
    /// codebook has something to do.
    fn cfg() -> VqvaeConfig {
        VqvaeConfig::new(8, 6, 16, 32)
    }

    fn trainer(cfg: VqvaeConfig, train: VqvaeTrainConfig) -> VqvaeTrainer {
        VqvaeTrainer::new(cfg, train, DeviceKind::Cpu).expect("a valid configuration")
    }

    #[test]
    fn the_default_latent_width_is_thirty_two() {
        // It must equal `mocap_style::params::LATENT_DIMS`, the width of the latent slot
        // `mocap_rl::obs::ObsLayout` reserves. This crate may not depend on either of them
        // (`tools/check_deps.py`), so the number is restated here and pinned on both sides:
        // `mocap_rl::obs`'s golden layout test asserts `latent_dims == 32` and a total of 1285
        // values, this one asserts the default here. If either side moves, one of the two
        // fails rather than the observation layout silently drifting.
        assert_eq!(DEFAULT_LATENT, 32);
        assert_eq!(VqvaeConfig::new(4, 3, 8, 16).latent, 32);
    }

    #[test]
    fn the_window_shape_is_configuration_and_the_model_follows_it() {
        let device = Device::flex();
        for (frames, width) in [(4usize, 3usize), (6, 5), (12, 7)] {
            let mut c = cfg();
            c.frames = frames;
            c.width = width;
            let net = Vqvae::new(&c, &device);
            assert_eq!(net.window(), frames * width);
            let out = net.forward(Tensor::<2>::zeros([5, frames * width], &device));
            assert_eq!(out.latent.dims(), [5, c.latent]);
            assert_eq!(out.quantised.dims(), [5, c.latent]);
            assert_eq!(out.reconstruction.dims(), [5, frames * width]);
            assert_eq!(out.indices.dims(), [5]);
        }
    }

    #[test]
    fn a_bad_shape_is_rejected_before_anything_is_built() {
        let mut c = cfg();
        c.frames = 0;
        assert!(c.validate().is_err());
        let mut c = cfg();
        c.width = 0;
        assert!(c.validate().is_err());
        let mut c = cfg();
        c.latent = 0;
        assert!(c.validate().is_err());
        let mut c = cfg();
        c.entries = 1;
        assert!(c.validate().is_err());
        let mut c = cfg();
        c.hidden = vec![8, 0];
        assert!(c.validate().is_err());
        let mut c = cfg();
        c.commitment = -1.0;
        assert!(c.validate().is_err());
        assert!(VqvaeTrainer::new(c, VqvaeTrainConfig::default(), DeviceKind::Cpu).is_err());
        let mut t = VqvaeTrainConfig {
            lr: 0.0,
            ..VqvaeTrainConfig::default()
        };
        assert!(t.validate().is_err());
        t.lr = 1e-3;
        t.restart_jitter = -0.1;
        assert!(t.validate().is_err());
    }

    #[test]
    fn a_step_on_a_batch_that_is_not_whole_windows_is_an_error_not_a_panic() {
        let _guard = crate::seed_guard();
        let mut t = trainer(cfg(), VqvaeTrainConfig::default());
        assert!(t.step(&[]).is_err());
        assert!(t.step(&vec![0.0; cfg().window() + 1]).is_err());
    }

    #[test]
    fn the_flat_api_takes_and_returns_slices() {
        // The point of this test is the signatures, not the numbers: a window of `f32` in, a
        // latent of `f32` out, the reconstruction as `f32`. No Burn type appears here, which is
        // the rule the mapper side depends on (`Mlp::forward_flat`, `ActorCritic::act`).
        let _guard = crate::seed_guard();
        let c = cfg();
        let net = Vqvae::new(&c, &train_device(DeviceKind::Cpu, 4));
        let window: &[f32] = &synthetic_windows(&c, 1, 19);

        let latent: Vec<f32> = net.encode_flat(window);
        let reconstruction: Vec<f32> = net.reconstruct_flat(window);
        let code: usize = net.code_flat(window);

        assert_eq!(latent.len(), 32, "the reserved latent slot's width");
        assert_eq!(reconstruction.len(), c.window());
        assert!(code < c.entries);
        assert!(latent.iter().all(|v| v.is_finite()), "{latent:?}");
        assert!(reconstruction.iter().all(|v| v.is_finite()));
        // The returned latent is the codebook entry the window chose, not the encoder's
        // continuous output.
        let book = net.codebook();
        assert_eq!(
            latent,
            book[code * c.latent..(code + 1) * c.latent].to_vec()
        );
    }

    #[test]
    fn synthetic_windows_are_reproducible_and_smoother_along_time_than_across_windows() {
        let c = cfg();
        let a = synthetic_windows(&c, 32, 11);
        assert_eq!(a.len(), 32 * c.window());
        assert_eq!(a, synthetic_windows(&c, 32, 11));
        assert_ne!(a, synthetic_windows(&c, 32, 12));

        // Temporal structure: a step of DT within a window moves a channel less than a jump to
        // an unrelated window does. Without that there would be nothing for a prior to learn.
        let value = |w: usize, f: usize, ch: usize| a[w * c.window() + f * c.width + ch] as f64;
        let mut along = (0.0, 0usize);
        let mut across = (0.0, 0usize);
        for w in 0..32 {
            for ch in 0..c.width {
                for f in 1..c.frames {
                    along.0 += (value(w, f, ch) - value(w, f - 1, ch)).abs();
                    along.1 += 1;
                }
                across.0 += (value(w, 0, ch) - value((w + 1) % 32, 0, ch)).abs();
                across.1 += 1;
            }
        }
        let (along, across) = (along.0 / along.1 as f64, across.0 / across.1 as f64);
        assert!(
            along < across,
            "along time {along} vs across windows {across}"
        );
    }

    /// The training run every learned assertion below reads: 300 steps of 32 synthetic windows.
    fn train_run(
        entries: usize,
        restart_after: usize,
    ) -> (VqvaeTrainer, VqvaeMetrics, VqvaeMetrics) {
        let mut c = cfg();
        c.entries = entries;
        let train = VqvaeTrainConfig {
            lr: 3e-3,
            seed: 23,
            restart_after,
            ..VqvaeTrainConfig::default()
        };
        let batch = synthetic_windows(&c, 32, 101);
        let mut t = trainer(c, train);
        let first = t.step(&batch).expect("a step");
        let mut last = first;
        for _ in 1..300 {
            last = t.step(&batch).expect("a step");
        }
        (t, first, last)
    }

    #[test]
    fn three_hundred_steps_decrease_the_reconstruction_loss_on_synthetic_windows() {
        let _guard = crate::seed_guard();
        let (_, first, last) = train_run(16, 10);
        // A decrease, not a quality bar: the data is synthetic sinusoids, so an absolute
        // reconstruction error would be a number about this test rather than about motion.
        assert!(
            last.reconstruction < first.reconstruction,
            "reconstruction {} -> {}",
            first.reconstruction,
            last.reconstruction
        );
        assert!(
            last.total < first.total,
            "total {} -> {}",
            first.total,
            last.total
        );
        assert!(last.total.is_finite() && last.commitment >= 0.0, "{last:?}");
    }

    #[test]
    fn the_codebook_does_not_collapse_to_a_single_entry() {
        let _guard = crate::seed_guard();
        let (t, _, last) = train_run(16, 10);
        // The honest claim: more than one of the sixteen entries is in use, so the
        // quantisation is doing something. How many is recorded in the spec, not asserted —
        // it is a property of this synthetic batch and this seed.
        assert!(
            t.codes_used() > 1,
            "{} of {} entries used ({:?})",
            t.codes_used(),
            t.usage().len(),
            t.usage()
        );
        assert!(last.codes_used > 1, "{last:?}");
    }

    #[test]
    fn dead_entries_are_restarted_and_restarting_can_be_turned_off() {
        let _guard = crate::seed_guard();
        // Thirty-two entries over a batch of thirty-two windows leaves entries unchosen, which
        // is the dead-entry case: with restarts on they are re-seeded onto live encoder
        // outputs, with restarts off they are left where the initialiser put them.
        let (on, _, _) = train_run(32, 10);
        assert!(on.restarts() > 0, "no entry was ever restarted");
        let (off, _, _) = train_run(32, 0);
        assert_eq!(off.restarts(), 0);
        assert!(
            on.codes_used() >= off.codes_used(),
            "restarts used {} entries, no restarts used {}",
            on.codes_used(),
            off.codes_used()
        );
    }

    #[test]
    fn a_checkpoint_round_trips_bitwise() {
        let _guard = crate::seed_guard();
        let (trained, _, _) = train_run(16, 10);
        let bytes = trained.save().expect("a checkpoint");

        // A fresh model on a different seed, so an equal output is the checkpoint's doing.
        let mut restored = trainer(
            cfg(),
            VqvaeTrainConfig {
                seed: 77,
                ..VqvaeTrainConfig::default()
            },
        );
        let window = synthetic_windows(trained.model().config(), 1, 303);
        assert_ne!(
            trained.model().encode_flat(&window),
            restored.model().encode_flat(&window),
            "an untrained model should not already agree"
        );
        restored.load(&bytes).expect("the checkpoint loads");
        assert_eq!(
            trained.model().encode_flat(&window),
            restored.model().encode_flat(&window)
        );
        assert_eq!(
            trained.model().reconstruct_flat(&window),
            restored.model().reconstruct_flat(&window)
        );
        assert_eq!(trained.model().codebook(), restored.model().codebook());
        assert_eq!(
            trained.model().code_flat(&window),
            restored.model().code_flat(&window)
        );
    }

    #[test]
    fn a_truncated_checkpoint_is_an_error_not_a_panic() {
        let _guard = crate::seed_guard();
        let mut t = trainer(cfg(), VqvaeTrainConfig::default());
        assert!(t.load(&[]).is_err());
        assert!(t.load(&[0u8; 4]).is_err());
    }
}
