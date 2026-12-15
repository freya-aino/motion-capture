# DEC-32 — the motion prior's latent is a policy input, in the reserved slot

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `NN-1`, `RL-5` · Supersedes: — · Superseded-by: —

## Context

`mocap-nn`'s VQVAE exists and `mocap-rl`'s `prior::MotionPrior` trains it on this crate's clips.
What the prior is used for today is the reward's plausibility term. `obs.rs` records the open
question in the code itself: the `latent` block "is a reserved slot, and today it carries
`mocap_style::StyleParams::latent` or zeros … filling it with the prior's latent instead of the
style's is a decision nobody has made — and, because the slot is already here, would not be a
layout change either."

Two facts constrain the answer, and both were found by reading the code rather than the plan:

- **The slot is occupied.** It carries the *style* latent. "Instead of" is the operative phrase:
  the prior's latent and the style's latent are the same 32 values, so one displaces the other.
- **The prior is not yet a motion prior.** `mocap-rl`'s spec says so in bold: "It is wiring and not
  a motion prior", because the only reference motions available are `clips`' analytic trajectories
  — a few sines, a smoothstep and a parabola resolved onto the rig. What it has learned is *the
  generator*. The adversarial prior over a real mocap corpus is still missing.

## Options measured

| Option | Outcome |
| --- | --- |
| **Policy input, via the reserved slot** | Taken as the architecture. The prior shapes behaviour rather than laundering the input, and it costs no layout change |
| A pre-processor that cleans motion before the policy | Rejected: it hides extraction error from the policy, so the policy never learns to cope with error that Live will certainly deliver |
| Both, measured against each other | Rejected: it doubles the surface and cannot be settled without a corpus, so it would defer the question rather than answer it |
| Widen the layout and carry both latents | Rejected **for now**: it is the only option that keeps style conditioning *and* the prior, and it costs `OBS_SCHEMA` 4 and every checkpoint — a bill [DEC-12](dec-12-contact-slots.md) has just paid once |

## Decision

The motion prior's latent is an **input to the policy**, carried in the existing `latent` slot. The
reward's plausibility term stays; this is in addition to it, not instead of it.

**It is not wired yet, and the condition is named**: the slot is filled with the prior's latent only
once the prior is trained on something other than the clip generator. Filling it today would feed
the policy a 32-value encoding of `clips`' own analytic trajectories, which is worse than the zeros
it would replace, because zeros are honest.

## Consequences

- The style latent is **displaced** when this is wired. Style conditioning then reaches the policy
  through `style_s` alone, and whatever `STY-2` learns no longer has a path into the observation.
  That is the real price of avoiding a schema bump, and it is not small.
- `OBS_SCHEMA` stays at 3 and no checkpoint is invalidated.
- `NN-1` and `RL-5` now have a recorded answer to what the prior is *for*, which neither had: the
  reward term was wired without one.

## Residual

Whether the prior's latent helps a policy at all is unmeasured and unmeasurable here — it needs a
corpus, and so does the prior itself. If carrying both latents turns out to be necessary, this
record is superseded by one that takes `OBS_SCHEMA` to 4 rather than amended, because the layout is
the decision.
