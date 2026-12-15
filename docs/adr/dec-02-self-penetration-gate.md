# DEC-2 — the absolute self-penetration gate, and why no bound is meaningful

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `PHY-2`, `RIG-8` · Supersedes: — · Superseded-by: —

## Context

Defect **D2**: a legal canonical pose is not penetration-free, so `mocap-retarget`'s stage 6
could not assert an absolute self-penetration bound — only that penetration is non-increasing.

## Options measured

| Option | Outcome |
| --- | --- |
| Shrink the thigh and shin capsule radii | **Measured unreachable** by `PHY-2`. It is hip adduction, a free-leg range, and even geometric-fiction radii leave 8.48 mm |
| Treat it as a rig-limits question instead | `PHY-2` reframed it that way and `RIG-8` carried it — which then measured that the legs were never the worst case |
| Declare an absolute gate at some bound | Rejected: `RIG-8` measured that no absolute gate is meaningful at any bound |

## Decision

Taken and closed: neither collision shapes nor joint limits can make a legal canonical pose
penetration-free. Stage 6 keeps its non-increasing assertion and no absolute gate is declared.

## Consequences

- Stage 6's absolute gate would have been reachable at **≤ 8.5 mm self** (adjacent finger
  phalanges), not the 1 mm the row first proposed — or at 1 mm only over a pair set that
  excludes the fingers. Neither is a gate worth having, which is the finding.
- `RET-2`'s self half is closed as **unreachable** rather than unmet.
- The decision moved owners twice before it closed: `mocap-physics` → `mocap-rig`. The id
  stayed, which is what made the move followable.

## Residual

`PHY-6` — fitting collision shapes to the character mesh rather than to bone length — is still
open and still bears on this. It is corpus-gated, not decision-gated.
