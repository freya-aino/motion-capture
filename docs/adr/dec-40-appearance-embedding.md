# DEC-40 — reuse a pretrained appearance embedding behind the existing seam

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

[open-questions](../open-questions.md) carried "Appearance embedding for cross-view association:
train or reuse. (mocap-vision)". The seam it would fill already exists:
`mocap-vision`'s `ViewSubject::descriptor` is a caller-supplied per-subject vector, defaulting to
absent, compared by cosine distance — so association is **geometric today** and the appearance term
is a hole with a shape.

`VIS-1` also measured how much the hole costs. Geometric association on 55 keypoints is hard to
fool with two whole bodies; the case it cannot do anything about is two subjects in the same place.
So the embedding is not what makes association work — it is what makes the hard case work.

## Options measured

| Option | Outcome |
| --- | --- |
| **Reuse a pretrained re-identification embedding** | Taken. The only tractable route: it fills the existing seam and needs no data of our own |
| Train one on the project's own data | Rejected: it needs a multi-view corpus with identities, which is strictly more than the corpus already blocking `STY-2`, `RIG-6` and the motion prior |
| Skip it — geometry only | Rejected, but it is what ships, and `VIS-1`'s measurement says that is defensible for the easy case. It fails on co-located subjects, which is the case worth fixing |

## Decision

A pretrained re-identification embedding, licence-checked, producing the descriptor
`ViewSubject::descriptor` already accepts. No architecture change: the cosine-distance comparison
and the association gate stay as they are.

## Consequences

- The licence of the chosen model joins the open audit. Re-identification models are a category
  where weights are frequently research-only, so this is more likely to bite here than it did for
  [DEC-29](dec-29-weight-format.md)'s format choice.
- Re-identification models are trained on surveillance data, and the ethical and legal weight of
  that is inherited along with the weights. For a local, personal toolchain the exposure is small,
  but it is not nil and it is not addressed anywhere else.
- Association quality gains nothing in the common case. The measurement says geometry already
  handles two whole bodies, so this buys the co-located case and nothing else.

## Residual

This gates no work item, which is itself the gap: the appearance term appears in M5's exit criteria
as "not met" and in no registry. Until it is filed, the decision has nowhere to land — and whether
a descriptor from a surveillance-trained model separates two subjects standing in the same place is
unmeasured, which is the only case it was chosen for.
