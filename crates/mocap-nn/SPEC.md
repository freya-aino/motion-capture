# mocap-nn

Status: implemented (CPU only) · Owner: freya · Last revised: 2026-12-05

The tensor-framework seam. Burn is reachable only through this crate, so that the extraction
models ([mocap-burn](../mocap-burn/SPEC.md)) and the mapper's policy networks
([mocap-rl](../mocap-rl/SPEC.md)) can share one framework without depending on each other.

## Why it exists
The [dependency rule](../../docs/architecture.md) forbids the mapper side from depending on
extraction crates. `mocap-burn` is an extraction crate, so the reinforcement-learning policy
networks could not be built there, even though they need the same framework. Splitting the
framework seam out into a neutral crate resolves this without weakening the rule: `mocap-nn`
depends only on `mocap-core` and `mocap-data`, and `tools/check_deps.py` additionally enforces
that no other crate depends on `burn` directly.

## Contents
- **Device seam** (`backend`): `DeviceKind`, device construction, autodiff and seeding. The one
  place `Device::flex()` and `device.autodiff()` are called. Burn 0.22 here is backend-erased
  (`Tensor<4>`, not `Tensor<B, D>`), so the seam is feature forwarding plus a constructor, not a
  trait.
- **Conversion** (`convert`): framework-neutral `mocap_data::TensorF32` to and from Burn tensors.
- **Generic blocks** (`blocks`): convolution blocks (`ConvBlock`, `BottleneckBlock`, `C2f`,
  `Sppf`), `AttentionBlock`, and `constant_table` for non-trainable tables. Blocks that name a
  `mocap-vision` or `mocap-train` type stay in `mocap-burn`.
- **Optimisation** (`sam`, `optim`): Sharpness-Aware Minimisation perturb/restore around any
  Burn optimiser step, and `optim::step`, which runs one optimiser step with that double pass
  optional. `OptimSpec` describes SGD or Adam framework-free, so a recipe can be serialised.
  `mocap-burn`'s trainer keeps its own copy of the step on purpose: its loss returns `Ok(None)`
  for a batch with no valid target, which does not fit `step`'s signature.
- **Networks** (`mlp`, `policy`): `Mlp` over an `MlpConfig` (widths, `Activation`, layer norm,
  and an `output_gain` of `0.0` for an untrained output of exactly zero), and `ActorCritic`, a
  diagonal-Gaussian actor with a state-independent log standard deviation, a value critic and
  an optional shared trunk.
- **Reinforcement learning** (`ppo`): `PpoLearner` updates an `ActorCritic` from a `Rollout` of
  flat `f32` vectors that `mocap-rl` fills in. Advantages are used as given, because whitening
  a rollout with no spread in them would make the whole update `NaN`.
- **Running normalisation** (`norm`): `RunningNorm`, Welford mean and variance over the
  observations, framework-free and `serde`-able so it checkpoints with a policy.
- **Checkpoints** (`checkpoint`): `pack`/`unpack` section framing — the `u64` LE length of
  every section but the last, then the sections — which is the layout `mocap-burn`'s trainer
  already saves, generalised from two sections to `n`.

The RL-facing API (`Mlp::forward_flat`, `ActorCritic::act`, `Rollout`) takes and returns plain
slices, so the mapper side never names a tensor type.

## Planned
A VQVAE for the motion prior.

## Backends
`flex` (pure-Rust CPU) is the default and the reference for tests; `wgpu` is the
vendor-agnostic GPU backend. A crate with no backend feature does not compile, so both this
crate and its dependants keep `default = ["flex"]`.
