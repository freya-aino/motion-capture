# DEC-6 — noise-profile units are declared, not conventional

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `VIS-3`, `RL-1` · Supersedes: — · Superseded-by: —

## Context

Defect **D8**: the noise-profile format carried no units. `mocap-rl` read profiles in **radians**
against a **metres**-valued format, and nothing in the seam could detect it.

## Options measured

| Option | Outcome |
| --- | --- |
| A rotation-unit variant owned by `mocap-vision`: `units = "radians"` with an explicit `kind = "position" \| "rotation"` | Taken |
| Fix the consumer and leave the format implicit | Rejected: it makes the seam conventional again, and the convention is what failed |

## Decision

The format declares its units and its kind, in `mocap-vision` (`VIS-3`). The consumer half —
`mocap-rl` refusing a position profile where a rotation profile is required — is `RL-1`, because
it cannot be asserted from the extraction side.

## Consequences

- The seam became checkable instead of conventional. Cheap now; expensive once profiles exist.
- The decision needed **two** owners and two items, one per side of the seam, which is why it
  could not be closed in `mocap-vision` alone.

## Residual

Profiles still carry no measured numbers. Measured noise statistics are `VIS-6`, corpus-gated,
and until they exist `mocap-rl`'s noise profiles are a declared format over invented values.
`status.md` still records the radians-against-metres mismatch as a live property of `mocap-rl`.
