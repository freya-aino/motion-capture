# DEC-5 — one contact hysteresis band, owned by `mocap-core`

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `CORE-3`, `RIG-3` · Supersedes: — · Superseded-by: —

## Context

Defect **D5**: Transfer and Live disagreed on what counts as contact. Two thresholds meant two
policies, and the Live-gap number was carrying the difference.

## Options measured

| Option | Outcome |
| --- | --- |
| One **hysteresis band** owned by `mocap-core` — enter at 3 cm, release at 6 cm — used by both modes | Taken |
| Keep a threshold per mode | Rejected: that is the defect |

## Decision

`mocap_core::pose::CONTACT_ENTER_HEIGHT` and its release height are one band, owned by
`mocap-core`, read by both modes.

## Consequences

- The two thresholds stopped being two policies, and the Live-gap number stopped carrying an
  unrelated term.
- The band is now cited workspace-wide, which is also why widening it was measured and rejected
  as an option for [DEC-12](dec-12-contact-slots.md): it is every foot's number, not one skill's.

## Residual

`RIG-3` found the real defect was larger than the band: a **stateless Transfer pass**, plus a
speed term D5 never mentioned. The band was necessary and was not sufficient. The
Transfer/Live contact-threshold disagreement is still listed among `mocap-rig`'s open defects.
