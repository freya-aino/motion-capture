# DEC-4 — `limits::project`, and `clamp` as a true projection

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `RIG-2`, `PHY-8` · Supersedes: — · Superseded-by: —

## Context

Defect **D4**: `limits::compose` and `limits::decompose` are not inverses outside the π-ball, so
`mocap-rl`'s quaternion observation carried a workaround.

## Options measured

| Option | Outcome |
| --- | --- |
| Add `limits::project`, a cone-plus-twist projection in quaternion space, and route `clamp` through it; keep compose/decompose for display with an asserted domain | Taken and complete |

## Decision

`limits::project` exists and `clamp` routes through it. `compose`/`decompose` survive for display
with their domain asserted.

## Consequences

- `mocap-rl`'s quaternion observation stays correct and its workaround became a choice rather
  than a necessity.
- `PHY-8` followed with the action parameterisation half (`normalise`/`denormalise` were
  non-injective at the shoulders).

## Residual

The premise was wrong: **`clamp` was already a projection**. The real defect the work exposed was
a checkpoint hash that did not cover the limit mapping — a decision taken against a misstated
problem still found a real one, but the row's reasoning should not be cited as if it held.
