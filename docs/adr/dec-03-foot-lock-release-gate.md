# DEC-3 — the foot-lock release gate, and the tier the options missed

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `RIG-1` · Supersedes: — · Superseded-by: —

## Context

Defect **D3**: the foot-lock release gate was inverted.

## Options measured

| Option | Outcome |
| --- | --- |
| Gate release on the **measured** pivots, with the solved pivots as a documented fallback | Taken as written, and **it needed a third option** |
| Gate on solved pivots only | Rejected |

## Decision

Release gates on the measured pivots where they exist, on an **anchored** tier where they do not,
and on the solved pivots only as the last fallback.

## Consequences

The two-tier form the recommendation proposed would have pinned **Live** to the fallback: the
measured pivots do not exist in Live at all, so "measured else solved" is, in Live, "solved". The
anchored tier sits between them and is what makes the gate mean the same thing in both modes.

## Residual

The foot-lock release gate is still listed as one of `mocap-rig`'s three open defects in
[open-questions](../open-questions.md); `RIG-1` landed the tiering, not a validation of it
against real motion. No real motion has been solved through this rig.
