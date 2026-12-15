# DEC-38 — hands are simulated for contact and driven by retargeting, not by the policy

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `RIG-6` · Supersedes: — · Superseded-by: —

## Context

`mocap-physics` asks: "How are the hands simulated: RL, optimisation per frame, or kinematic with
limits? The description already gives every phalanx its own link and actuator, so either choice
fits without a schema change."

The premise is correct and narrows the question sharply. `data/body.toml` has 53 segments, every
phalanx among them, with per-group PD actuators applied to every simulated joint in the group. Only
the face — `jaw`, `eye_l`, `eye_r` — is declared not simulated. So the links are not in question;
only what commands them is.

[DEC-12](dec-12-contact-slots.md) raised the stakes: `middle_3_l` and `middle_3_r` are contact
slots, because a crawl rests on the knuckles. The hands are load-bearing in the literal sense.

## Options measured

| Option | Outcome |
| --- | --- |
| **Simulated for contact, driven by retargeting** | Taken. The links collide and bear weight; the finger *motion* comes from retargeted extraction, and the policy's action space stays the body |
| Policy-controlled, reduced by a synergy model | Rejected for now. `RIG-6`'s synergy model would cut the dimensionality, but it needs a hand corpus that does not exist, so this re-blocks the question behind data |
| Fully policy-controlled | Rejected: roughly 30 extra degrees of freedom per hand, with no hand data and nothing to measure quality against, and it would bump the action schema for every checkpoint |
| Optimisation per frame | **pending**: named by the spec's question and never compared against here |

## Decision

Finger joints are simulated so that hands collide, rest and bear load, and their targets come from
the retargeted pose rather than from the policy. The action space covers the body; the hands follow.

This is the same reasoning that made the face kinematic, applied one level further out: a degree of
freedom with no data behind it and no way to score it is not worth an action.

## Consequences

- [DEC-12](dec-12-contact-slots.md)'s knuckle contacts keep working, because the links stay
  simulated. Had the hands been made kinematic outright, `middle_3_l/r` would have stopped being
  contact slots and `OBS_SCHEMA` would have moved again.
- Hand pose quality is now bounded by extraction and retargeting, not by the policy. Hands will be
  as good as the keypoints are, which for monocular input is the weakest part of the signal.
- The actuators on the finger groups still run; they track the retargeted target rather than a
  policy action. The PD gains for those groups therefore matter and are untuned. *Revised
  2026-12-15 by `PHY-13`:* on `RapierBackend` the fingers are now **posed** by default — each
  phalanx on a fixed joint set to the retargeted target every step, keeping its link and
  collider — which takes a step from 17.06 ms to 3.27 ms (159 degrees of freedom to 69). The
  finger PD gains are therefore unused there; `KinematicBackend` still applies them.

## Residual

A hand that bears weight but is driven kinematically can fight the solver: the retargeted target
and the contact force are not reconciled by anything. Whether that shows up as jitter or as
penetration at the knuckles is unmeasured, and it is exactly the kind of thing
[DEC-24](dec-24-rapier-backend.md)'s backend will surface first. *Revised 2026-12-15:* posed
fingers remove it on `RapierBackend`, because a fixed joint is solved exactly and a phalanx can
no longer be pulled two ways; what a weight-bearing posed hand gives up is the finger's own
compliance. `RapierConfig::posed_fingers: false` keeps the articulated hand, where the fight is
still unmeasured.
