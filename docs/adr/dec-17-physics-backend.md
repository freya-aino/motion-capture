# DEC-17 — Rapier first, a GPU simulator later, both behind one trait

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: `PHY-4`, `PHY-9` · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). The mapper needs a rigid-body simulator for
an RL-trained humanoid, and RL needs sample throughput that a CPU simulator may not reach.

## Options measured

| Option | Outcome |
| --- | --- |
| **Rapier first**, a custom GPU-parallel simulator later, both behind one `PhysicsBackend` trait | Taken |
| A GPU simulator first | Rejected: it gates the whole mapper on the single largest piece of work in the project, with no reference implementation to check it against |
| Bindings to an existing GPU simulator (Isaac-class) | **pending** — not evaluated in this repository. The vendor-agnostic requirement of [DEC-16](dec-16-tensor-framework.md) bears on it and is not by itself an answer |

## Decision

One `PhysicsBackend` trait. Rapier is the reference implementation; a GPU-parallel simulator is
gated behind a working pipeline (M9) and measured against Rapier when it arrives.

## Consequences

- A **kinematic** backend was written first, behind the same trait, and it carries the workspace
  today: 97 tests, body description as data, metrics.
- That stand-in has no articulated-body inertia and no constraint solver, so **no claim about
  physics, balance, falling or contact force rests on anything yet**. Defect D9 is the explicit
  consequence: `Evaluation::fall_rate` is structurally unreachable on the kinematic backend, and
  `RL-8` makes it report *unavailable* rather than zero, so a structural zero is never read as a
  measurement.
- `PHY-4` — the Rapier backend itself — was the project's third blocker. The `rapier` feature is
  declared with its four acceptance tests written down.
- **Amended by [DEC-24](dec-24-rapier-backend.md)**, which is the go-ahead to execute this record and
  changes one of those four criteria: repeat runs now agree within a stated tolerance rather than
  bit-identically, which permits Rapier's `parallel` feature. This record is amended rather than
  superseded because its substance — Rapier first, a GPU simulator later, both behind one trait — is
  not overturned; only a criterion inside it moved.

## Residual

The blocker was recorded for weeks as `rapier3d` returning HTTP 403 from crates.io. **That was
false**: `cargo add --dry-run` resolves `rapier3d v0.36.1`, and only crates.io's *web API* refuses
unknown user agents. No vendoring and no mirror is needed. What this waits on is a go-ahead to add
the dependency and then the work of writing the backend — which makes it the one blocker of the
three that is not an external at all. The retraction is enforced as a pattern in
[retracted](../retracted.md).
