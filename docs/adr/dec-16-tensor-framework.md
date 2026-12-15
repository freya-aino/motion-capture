# DEC-16 — Burn, on wgpu/CubeCL, as the tensor framework

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md): this was one of six architectural
commitments recorded only as a prose bullet in [docs/README.md](../README.md). The project is a
Rust rewrite of a PyTorch prototype, and the framework choice determines what the rewrite can
reach.

The requirement that drove it is in the brief and in [vision](../vision.md): **GPU-vendor-agnostic
training**. The development machine is Intel; the stated Live target is "a modern gaming PC",
which is in practice NVIDIA or AMD. A CUDA-only stack would make the development machine unable
to run the thing it develops.

## Options measured

| Option | Outcome |
| --- | --- |
| **Burn** with wgpu/CubeCL backends | Taken. Vendor-agnostic by construction, Rust-native, autodiff included, and a CPU backend (`flex`) that runs the whole workspace without a driver — which is the only reason 1876 tests pass on a machine with no Vulkan loader |
| `tch` (libtorch bindings) | Rejected: PyTorch's device story is CUDA-first, and it reintroduces the C++ dependency the rewrite exists to leave |
| `candle` | **pending** — no comparison against it is recorded in this repository, and inventing one now is the failure mode [DEC-15](dec-15-decision-records.md)'s residual warns about |
| Hand-written CubeCL kernels without a framework | Rejected: no autodiff, and the training loop is most of the port |

## Decision

Burn **0.22** as the tensor, autodiff and NN framework, on its wgpu/CubeCL backends.
`mocap-nn` owns the dependency and the device/tensor seam; no other crate but `mocap-burn` may
name `burn`, which `tools/check_deps.py` enforces (see [DEC-22](dec-22-extraction-mapper-separation.md)).

Burn 0.22's runtime-dispatched API is part of what the seam is shaped around: `Tensor<D>` and
modules carry no backend type parameter, and the backend is chosen by the `Device`
(`Device::flex()`, `Device::wgpu(..)`, `.autodiff()`).

## Consequences

- The CPU backend carries the entire workspace today. Every number in it is a CPU number.
- Two risks follow and are recorded in [roadmap](../roadmap.md): wgpu op coverage below PyTorch
  (`BURN-6`, and the deformable-attention spike), and throughput below the PyTorch baseline
  (M1's perf gate). Both are **GPU-gated and unmeasured**, so this decision has not yet been
  tested against the thing most likely to overturn it.
- Porting pretrained backbones needs a weight path and golden-tensor parity (`BURN-3`), which
  needs a PyTorch environment the workspace does not have.
- Burn's own quirks are now load-bearing and documented in `mocap-burn`'s spec, including that
  BatchNorm running statistics are only materialised by `Module::valid()` — found by a failing
  round-trip test, and pinned by two tests so the workspace notices if Burn changes it.

## Residual

The fallback is stated and untested: custom CubeCL kernels for missing ops, with the PyTorch
`legacy/` tree kept as the numeric reference. Neither half has been exercised. If M1's perf gate
fails on a real GPU, this record is superseded rather than amended.
