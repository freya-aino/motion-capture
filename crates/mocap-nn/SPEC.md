# mocap-nn

Status: draft · Owner: freya · Last revised: 2026-12-05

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
- **Optimisation** (`sam`): Sharpness-Aware Minimisation perturb/restore around any Burn
  optimiser step.

## Planned
Generic multilayer perceptrons, a running normaliser, actor-critic networks, a PPO update over
framework-free rollouts, checkpoint framing, and a VQVAE for the motion prior. The RL-facing API
takes and returns plain slices, so the mapper side never names a tensor type.

## Backends
`flex` (pure-Rust CPU) is the default and the reference for tests; `wgpu` is the
vendor-agnostic GPU backend. A crate with no backend feature does not compile, so both this
crate and its dependants keep `default = ["flex"]`.
