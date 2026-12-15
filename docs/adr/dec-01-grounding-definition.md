# DEC-1 — one definition of *grounded*, owned by `mocap-physics`

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `PHY-1` · Supersedes: — · Superseded-by: —

## Context

Defect **D1**: the physical body stood inside the floor. Every number measured against the body
— `mocap-retarget`'s 0.053 m ground clearance, `mocap-rl`'s 6.2 cm — was measured against a body
whose rest pose penetrated the plane, and *grounded* had no single definition to measure against.

## Options measured

| Option | Outcome |
| --- | --- |
| Define *grounded* as sphere-grounded in one function, and shrink the **foot capsule radius** below the ankle height | Taken, and the premise was wrong in two ways — see below |
| Leave each consumer its own notion of ground contact | Rejected: it is how the two numbers above came to disagree |

## Decision

*Grounded* is one function, `mocap_physics::grounding`, which
`metrics::penetration_depth`, the kinematic backend and `mocap-rl`'s clips all route through.

## Consequences

- Every number measured against the body moved, and moved as a re-measurement rather than a fix.
  The rest pose now stands on the plane at **1.3e-5 m** clearance and the retargeter's 0.053 m
  reads 0.
- `mocap-retarget` never had a local definition to delete, so the consolidation was cheaper than
  the recommendation assumed.

## Residual

Two corrections to the recommendation as written, both found by `PHY-1`:

- The foot is a **box with half extents**, not a capsule with a radius. What overshot was the
  half extent along the ankle-to-toe bone, which the rest pose tilts ~32° downwards.
- The **toe** box had the same defect (9.6 mm) and had to be fixed with it.

Rig-grounding (lowest joint) still sits 14.8 mm below sphere-grounding. That is the toe joint
above the sole; it is pinned as a residual, not a defect.
