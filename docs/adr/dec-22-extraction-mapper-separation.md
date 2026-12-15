# DEC-22 — extraction and the mapper are separated, and the separation is enforced by a check

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). [vision](../vision.md) calls this "the
project's primary design asset", and it had no decision record — it was a prose bullet and a
diagram.

Extraction turns pixels into uncertain observations. The mapper turns uncertain observations into
physically constrained motion on a simulated body. The question is whether that is a description
or a constraint.

## Options measured

| Option | Outcome |
| --- | --- |
| A constraint, **enforced mechanically**: neither side may depend on the other, and both depend only on neutral crates | Taken |
| A description, maintained by review | Rejected: a dependency edge is one line in a `Cargo.toml` and the coupling it creates is invisible until something needs to be replaced |

## Decision

`mocap-vision` and `mocap-train` MUST NOT depend on `mocap-physics`, `mocap-rl`, `mocap-style` or
`mocap-retarget`, and vice versa. Both sides depend only on the neutral crates: `mocap-core`,
`mocap-rig`, `mocap-io`, `mocap-data`, `mocap-nn`. The two sides meet **only** at the Perception
Stream. `tools/check_deps.py` enforces it in CI.

The tensor framework is a special case of the same rule. Both sides need Burn and neither may
reach it through the other, so `mocap-nn` owns the Burn dependency and the device/tensor seam
([DEC-16](dec-16-tensor-framework.md)). No other crate but `mocap-burn` may name `burn`, which the
same check enforces.

## Consequences

- Either side can be replaced, tested or run offline on recorded data without the other.
- The split is **available at run time too**: the Perception Stream allows extraction and the
  mapper to run as separate processes. [DEC-9](dec-09-process-model-and-runtime.md) chose one
  process as the *default* without closing that door.
- One deliberate edge required an argument rather than an exception: `mocap-vision` depends on
  `mocap-rig`, because multi-camera fusion's skeleton solve routes through the Canonical Rig's own
  IK rather than a second implementation. `mocap-rig` is neutral, so the rule holds —
  and this is recorded in `architecture.md`'s table because an unexplained edge is how the rule
  erodes.
- A wrong claim in the same table was found and corrected by this discipline: `mocap-core` was
  documented as "std only", which is false — it carries `serde`, `toml`, `thiserror` and
  `ciborium`. The wrong claim had already misled an item brief.

## Residual

The check enforces the *crate graph*, not the *concepts*: nothing stops a neutral crate from
growing a type that only one side can mean. `mocap-rig`'s neutrality is asserted by its dependency
list and by review, not by a test.
