# DEC-21 — a Cargo workspace at the repo root; the Python prototype moves to `legacy/`

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). The rewrite had to live somewhere relative to
the PyTorch prototype it ports.

## Options measured

| Option | Outcome |
| --- | --- |
| A Cargo workspace **in this repository**, with the Python prototype moved to `legacy/` as reference | Taken, at milestone M0 |
| A new repository | Rejected: the prototype is the numeric reference for the port, and golden-tensor parity (`BURN-3`) needs both trees side by side |
| Keep Python at the root and nest the workspace | Rejected: it makes the reference the primary artefact |

## Decision

The Cargo workspace is at the repo root. `legacy/` holds the Python/PyTorch prototype, reference
only. Each crate documents itself in exactly one file beside its code: `SPEC.md` until its missing-work
registry **first** empties, `README.md` from then on, and the transform is **one-way**.

## Consequences

- `tools/check_docs.py` refuses both names at once and never inspects which rows are in either.
- The one-way rule was itself a correction: `mocap-core` crossed the SPEC→README boundary **four
  times in two days** before it was fixed, and every crossing renames a file every other document
  links to. `README.md` therefore means "this component has been complete at least once", not
  "nothing is outstanding right now".
- A crate must appear in both `architecture.md`'s dependency table and `docs/README.md`'s index,
  enforced by row rather than by substring — a document-wide substring test passed with the row
  deleted by hand, which is how the first version of that check sat green.

## Residual

**When to retire `legacy/` is open.** The natural trigger was M1 parity, and M1's parity gate is
blocked on a PyTorch environment, so "M1 parity" is not a date. Dataset paths in the legacy tree
are still hardcoded to a local network share.
