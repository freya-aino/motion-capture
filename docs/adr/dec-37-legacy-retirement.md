# DEC-37 — `legacy/` retires when `BURN-3` actually runs

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `BURN-3` · Supersedes: — · Superseded-by: —

## Context

[DEC-21](dec-21-workspace-layout.md) put the PyTorch prototype in `legacy/` and
[DEC-16](dec-16-tensor-framework.md) kept it as the numeric reference for the Burn port. When it
retires was never recorded, and the answer everyone assumed — at M1 parity — is not a date: M1's
parity gate is `BURN-3`, golden-tensor comparison against PyTorch, and it is blocked on a PyTorch
environment this workspace does not have.

So "retire at M1 parity" names a milestone whose own gate cannot run. The tree sat in the
repository with no stated condition for leaving it.

## Options measured

| Option | Outcome |
| --- | --- |
| **Keep until `BURN-3` runs** | Taken. It is the numeric reference the parity gate compares against, and an explicit trigger beats a milestone that is not a date |
| Retire now | Rejected: it would make parity unverifiable rather than merely blocked, which is a worse state — the comparison would have no reference at all |
| Retire at M6, regardless of parity | Rejected: M6 could arrive before anything had ever been compared, which defeats the reason the tree was kept |

## Decision

`legacy/` stays until `BURN-3`'s golden-tensor comparison has actually run and its result is
recorded — passing or failing. The trigger is the comparison happening, not the milestone it sits
in, and not the port being believed complete.

## Consequences

- The tree stays, with its hardcoded network-share paths and its unused dependencies. Nothing in
  CI touches it and nothing should start.
- If `BURN-3` is never unblocked, `legacy/` never retires. That is the honest reading of this
  decision, and the way out is unblocking the gate rather than relaxing the trigger.
- A failing comparison is as good a trigger as a passing one: it would mean the reference did its
  job, and [DEC-16](dec-16-tensor-framework.md) says such a failure supersedes that record rather
  than amending it.

## Residual

Keeping the tree is not free of risk in the other direction: it is unmaintained Python that nobody
runs, so it rots silently, and by the time `BURN-3` can run, whether `legacy/` still *executes* is
itself untested. Nothing checks that.
