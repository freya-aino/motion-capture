# DEC-29 — pretrained weights arrive as safetensors, not ONNX

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-20 · Gates: `BURN-3` · Supersedes: — · Superseded-by: —

## Context

A ratification. [DEC-16](dec-16-tensor-framework.md) records that porting pretrained backbones
needs a weight path, and left the format open. The format was then chosen in code and never
written down: `safetensors = "0.8"` is a workspace dependency, `mocap-data` owns it, and five
source files read through it — `mocap-data/src/weights.rs`, `mocap-burn/src/convnext.rs`,
`mocap-burn/src/backbone.rs`, `mocap-cli/src/train.rs` and `mocap-train/src/feature_cache.rs`.

## Options measured

| Option | Outcome |
| --- | --- |
| **safetensors** | Taken. A tensor container and nothing else: no code, no operator set, no deserialisation of arbitrary objects. The loader reads it directly into Burn tensors |
| ONNX | Rejected: it carries a *graph*, so importing one means matching an operator set rather than a set of named tensors — a second compatibility surface beside Burn's own, for no gain when the architectures are written in Rust anyway |
| PyTorch `.pt` / pickle | Rejected: executes arbitrary Python on load |

## Decision

Pretrained weights enter the workspace as safetensors files. `mocap-data` owns the format and the
loader; the architectures are written in Rust against Burn and the file supplies named tensors.

## Consequences

- Converting any pretrained backbone means a conversion step outside this workspace, producing
  safetensors — which needs the PyTorch environment `BURN-3` is already blocked on, so this format
  choice does not unblock the parity gate.
- Reading weights is safe by construction. No weight file this workspace loads can execute code,
  which is the property pickle would have taken away.
- The architecture must be reimplemented rather than imported. That is already true under
  [DEC-16](dec-16-tensor-framework.md) and is the cost ONNX would nominally have avoided.

## Residual

The format is settled; the **tensor-name mapping** is not. Nothing records how a source
checkpoint's names map onto the Rust module tree, and `BURN-3`'s golden-tensor comparison is where
a mismatch would first show — on a machine that cannot yet run it.
