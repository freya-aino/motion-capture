# DEC-28 — one shipped body: de Leva's male table, scaled

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-13 · Gates: `PHY-5` · Supersedes: — · Superseded-by: —

## Context

A ratification. `PHY-5` asked whether matching a female performer needs de Leva's female column as
a second shipped body, or only the height-and-mass scaling `Body::build` already does. It was
measured rather than argued, the answer was recorded in `mocap-physics`' spec under *Scaling the
male table is the answer*, and [open-questions](../open-questions.md) went on listing it.

Both bodies were built as the Canonical Rig at de Leva's female reference adult — **1.735 m,
61.9 kg**, the sample mean of the paper's female group, as `Subject::default`'s 1.741 m / 73.0 kg is
the mean of its male group. One is `data/body.toml` scaled to that subject; the other is the same
description with every de Leva row replaced by the female column.

## Options measured

| Option | Outcome |
| --- | --- |
| **Scale the shipped male table** | Taken, *for now*. At the whole-body level the error is inside residues this crate already carries |
| Ship the female column as a second body | Rejected for now, and the cost of rejecting it is the recorded figure: **6.5 mm of centre of mass**. At the per-segment level the error is *not* inside existing residues — pelvis +71.8 %, spine +41.7 % |

## Decision

One body ships: de Leva's adult-male average, scaled by height and mass. What ships with it is the
figure the choice costs and the condition under which it stops being the answer.

## Consequences

- The per-segment error is real and is largest exactly where the mass is — the trunk. Any claim
  resting on per-segment inertia rather than on whole-body centre of mass is outside what this
  decision supports.
- `PHY-4` is the reopening condition. A real solver makes per-segment error observable, and
  `PHY-10` records that the female table shipping at all is contingent on `PHY-4` making it so.
- Because [DEC-24](dec-24-rapier-backend.md) has now taken `PHY-4`, that condition is no longer
  hypothetical: this record should expect to be revisited rather than settled.

## Residual

**The female column was quoted from recollection, not from de Leva (1996) Table 4.** `PHY-10`
carries this: every figure above is correct arithmetic over an unverified table. Three in-repo
checks stand in for the paper — the male column reproduces `data/body.toml` exactly across ~40
figures, `Subject::default` is that table's male sample mean, and the female fractions sum to 1
within 9e-5 — and they support the layout and column order, not the values. The trunk rows are the
least certain and carry the largest per-segment figures, which is the worst possible overlap.
