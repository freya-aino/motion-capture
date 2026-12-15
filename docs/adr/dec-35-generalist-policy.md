# DEC-35 — one generalist policy, with clips as curriculum

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Whether the project trains one policy over every skill or a library of per-skill policies with a
selector had never been written down, while every piece of code assumed the first. `TrackingEnv` is
one environment, `obs.rs` is one observation layout, the PPO setup is one configuration, and
`clips` holds sit, crouch, crawl and six gaits as a curriculum rather than as separate training
targets. [DEC-12](dec-12-contact-slots.md) sized the contact block for exactly those skills.

The question matters now because a skill library would restructure all of it, and because
`OBS_SCHEMA` is the thing that would change.

## Options measured

| Option | Outcome |
| --- | --- |
| **One generalist policy** | Taken. It is what exists, and nothing in the workspace would need restructuring. [DEC-32](dec-32-motion-prior-placement.md)'s prior-as-input fits it directly |
| A skill library with a selector | Rejected for now. It is plausibly better per skill and fits the clip set, but it needs a selector, per-skill checkpoints and a transition-blending story — none of which exists, and none of which can be validated without a solver |
| Decide after the solver, measured | Rejected as a deferral: `PHY-4` is now taken ([DEC-24](dec-24-rapier-backend.md)), so the evidence is coming, and the code would meanwhile keep assuming an answer nobody had recorded |

## Decision

One policy, one observation layout, one action space. Clips are curriculum. A skill is a region of
one policy's behaviour, not a separate artefact.

## Consequences

- The contact block stays a single fixed layout, which is only sound while one policy sees every
  skill. [DEC-12](dec-12-contact-slots.md)'s correction — that `sit` plants the shins and a crawl
  the knees — is an instance of the cost: one layout must carry the union of every skill's
  contacts, and it grew from 9 slots to 11 to do so.
- Transitions between skills are the policy's problem rather than a selector's, and nothing
  measures them yet.
- A per-skill quality ceiling is accepted as the price. If it binds, this record is superseded by
  one that introduces a selector, not amended.

## Residual

No measurement supports this against a skill library, because no policy quality can be measured
until [DEC-24](dec-24-rapier-backend.md)'s backend lands. This records what the code already
assumed and makes it arguable; it does not claim to have compared the two.
