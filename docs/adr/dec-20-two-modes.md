# DEC-20 — Transfer and Live are both first-class, behind one set of interfaces

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). The project wants both the best achievable
result from a recorded clip and a real-time preview on shared hardware. These are different
engineering problems: one is non-causal and unbounded, the other is causal and budgeted.

## Options measured

| Option | Outcome |
| --- | --- |
| Both modes **first-class**, selected per session behind the same interfaces | Taken |
| Transfer first, Live as a later optimisation | Rejected: Live's constraints are causality and a resource budget, and neither can be retrofitted to a bidirectional pipeline without rewriting it |
| Live only | Rejected: it caps quality at what fits the budget, and Transfer's output is the product (animation priors for an animator) |

## Decision

Every component has a **Transfer** variant (non-causal, bidirectional, large) and a **Live**
variant (causal, distilled, budgeted), selected per session behind one interface. Both share the
Perception Stream, the Physical Body and the Canonical Rig. Mode is a per-session setting; Live
sessions run under a budget governor.

## Consequences

- Causality becomes testable rather than claimed: the causality gate is a **reusable harness over
  `pipeline::Stages`**, not a test of one model, which is why daemon stages are injected through
  `DaemonConfig::stages` rather than hardcoded. A future Live model is covered by pointing that
  factory at it.
- `s = 0` must be bitwise identity in both modes, and is asserted over every subset of the style
  stack.
- Distillation, an export envelope and a Live gap metric all exist because of this decision.
- A **Live verdict cannot be given at all** without a reference machine, which is
  [DEC-11](dec-11-reference-machine.md) — and that is this decision's largest open cost.
- Two camera seams exist and one is dead (`STY-6`), because staging is a Live-versus-Transfer
  question that was answered twice.

## Residual

The 20 % budget has never been measured: no GPU, no reference machine. The Live half of this
decision is therefore **designed and unverified** in a way the Transfer half is not. Whether the
cap covers GPU and CPU together, the latency target, and the allowed lookahead are all still open
in [modes](../modes.md).
