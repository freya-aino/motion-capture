# DEC-33 — a small Apache-2.0 sentence embedding, projected to `LATENT_DIMS`

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `STY-3` · Supersedes: — · Superseded-by: —

## Context

`STY-3` asks for a text encoder and states its own blocker as "Licence and size decided, then an
encoder behind the existing seam without a layout change". The seam is `StyleParams::latent` and
`LATENT_DIMS` (32); nothing fills them.

The complication is what the encoder would condition. `STY-2`, the learned style module, is
corpus-gated and has no stylised clips, so an encoder has nothing to condition on and no way to
show whether it helps.

## Options measured

| Option | Outcome |
| --- | --- |
| **A small sentence embedding, Apache-2.0, projected to `LATENT_DIMS`** | Taken. Licence-clean, local, no cloud call, and it fixes the shape at the seam that already exists |
| CLIP's text tower | Rejected: heavier than a 32-dim seam needs, and the licence depends on which weights — the thing the row asks to settle |
| Defer as corpus-gated rather than undecided | Rejected, though the argument was made and is recorded in the consequences below: the blocker really is misfiled |

## Decision

A small sentence-embedding model under Apache-2.0, with a learned projection to the 32 values
`LATENT_DIMS` names. It loads as safetensors ([DEC-29](dec-29-weight-format.md)) through
`mocap-data` and sits behind the existing seam, with no layout change.

## Consequences

- **`STY-3`'s acceptance criterion changes.** It cannot be "the encoder improves stylised output",
  because nothing can measure that. It becomes: the seam is filled, the projection produces exactly
  `LATENT_DIMS` values, the model loads from safetensors, and the licence is recorded. Whether it
  helps stays behind `STY-2`'s corpus.
- `STY-3`'s dependency column moves from `decision` to **`STY-2`**, which is the honest blocker.
- The licence joins the open audit rather than being settled by naming "Apache-2.0" here: the
  chosen model's actual terms have to be read.
- It competes for the same slot as [DEC-32](dec-32-motion-prior-placement.md) in the *observation*,
  though not in `StyleParams` itself. If the prior's latent displaces the style latent there, this
  encoder's output reaches the retargeting operators but not the policy.

## Residual

No model is named. "Small" and "Apache-2.0" narrow the field without choosing, and that is as far
as this record goes without a way to measure the choice — naming one now would be a preference
dressed as a measurement.
