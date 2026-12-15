# DEC-23 — dependencies are an ordinary engineering choice

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

`mocap-cli`'s registry says of `CLI-7`: "**Signal handling needs a dependency** (`libc`/`signal-hook`),
which the no-new-dependencies rule this workspace has worked under forbids — so this is an owner
decision, not a coding task."

That rule is written down nowhere. A grep across every spec, README and doc finds only incidental
mentions of having obeyed it — `mocap-burn`'s "No new primitive was written and no new dependency
added", `IO-7`'s progress row — and no statement of the rule itself, its scope, or who may grant an
exception. Meanwhile `[workspace.dependencies]` carries **ten** external crates: `serde`, `toml`,
`safetensors`, `thiserror`, `ciborium`, `burn`, `clap`, `tracing`, `image`, `tracing-subscriber`.
So the rule is not a ban that has been held; it is a habit nobody wrote down.

It was load-bearing in three places at once, and in each the blocker was permission rather than
engineering:

- `PHY-4` — "What it waits on is permission to add a dependency" (the Rapier backend, and with it
  the whole solver track);
- `CLI-7` — the quotation above;
- `DATA-6` — "signing needs SHA-256 and HMAC-SHA256, which this crate has no dependency for".

An unwritten rule cannot be cited, argued with, or superseded, which is the precise failure
[DEC-15](dec-15-decision-records.md) exists to prevent. It had the blast radius of an
architectural decision and none of the record.

## Options measured

| Option | Outcome |
| --- | --- |
| **Open** — a dependency is an ordinary engineering choice | Taken. Matches what the workspace has always actually done; the ten present crates are the precedent, every one of them load-bearing |
| A bar, ruled case by case | Rejected: it writes down the habit faithfully, but keeps every addition a question for the owner, which is the mechanism that silently blocked three tracks |
| A hard ban with recorded exceptions | Rejected: stricter than any practice this repository has followed, and it would put the full burden of proof back on `PHY-4`, `CLI-7` and `DATA-6` individually |
| Leave it unwritten (the status quo) | Rejected by the evidence: three blocked tracks, none of which named an engineering obstacle |

## Decision

**Dependencies are an ordinary engineering choice.** Adding one needs no decision record and no
owner sign-off. What still needs a record is a dependency whose *consequences* are load-bearing —
a licence that constrains distribution, a determinism or platform property other claims rest on, or
a crate that redraws a crate boundary `tools/check_deps.py` enforces.

This supersedes the unwritten rule `CLI-7` cites. That row's description is wrong in its premise
and is corrected as a consequence of this record, not left to stand.

## Consequences

- `PHY-4`, `CLI-7` and `DATA-6` are no longer blocked on permission. What is left in each is the
  actual work, and in `DATA-6`'s case an external (the bucket) that this record does not touch.
- "Needs a dependency" stops being an acceptable blocker in a registry row. A row that names a
  dependency must now say what the dependency *costs* — which is what
  [DEC-24](dec-24-rapier-backend.md) had to do, and what turned it from a permission question into
  a determinism question.
- `tools/check_deps.py` is unaffected. It enforces *which crate may name which dependency*, which is
  a boundary question ([DEC-22](dec-22-extraction-mapper-separation.md)), not a question of how many
  dependencies exist.

## Residual

The habit produced real discipline — a hand-written CBOR codec, a check suite with no test
framework, a workspace that builds without a network. An open policy removes the pressure that
produced it, and nothing here replaces that pressure. Two things still bite: licences, which the
open audit covers, and determinism, which [DEC-24](dec-24-rapier-backend.md) shows is the kind of
property a dependency can quietly take away.
