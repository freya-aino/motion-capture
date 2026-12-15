# DEC-8 — refusals carry a machine-readable cause

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `CORE-1`, `DMN-2`, `DMN-16` · Supersedes: — · Superseded-by: —

## Context

`ServerMessage::Refused` carried free text only, so a client could classify a refusal only by
matching on its wording. The Blender addon was matching on the substring `"incompatible"`.

## Options measured

| Option | Outcome |
| --- | --- |
| Add `RefusalKind` beside `reason` in `mocap-core`'s protocol | Taken |
| Keep free text and document the wording | Rejected: it makes the wording load-bearing, and this workspace retracts wording regularly |

## Decision

`RefusalKind` sits beside `reason` in `mocap_core::protocol`. The free text stays, as text.

## Consequences

- The addon stopped matching on a substring.
- `DMN-16` added `Undecodable` for a message the daemon cannot decode, which the daemon now
  **answers and skips** rather than dropping the connection. That case did not exist when the
  decision was taken and the closed enum is what made adding it a protocol change rather than a
  new convention.

## Residual

None.
