# DEC-12 — the contact slots a crawl rests on, and `OBS_SCHEMA` 3

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `RL-12` · Supersedes: — · Superseded-by: —

## Context

*Written against the state of the code when the decision was taken: a nine-slot contact block, no
`crawl` clip.*

`RL-12` measured that two of `obs::CONTACT_BONES`' nine slots name the wrong link, and that the
premise the row was filed under — that the *generator* was the blocker — is false.
`mocap_rig::solver::WholeBody` already places a crawl: four simultaneous strict contacts reaching
both hand heads and both shin heads to **1.7e-7 m** in five iterations, root tilted 1.5629 rad,
every joint inside its hard limits, **6e-8 m** of penetration.

What a crawl cannot do is **state** either contact, because a capsule's contact spheres sit at its
bone's head *and tail*:

- A kneeling leg rests on the **thigh's distal sphere** — centred on the knee joint, radius
  **0.09039 m** against the shin's **0.05640 m**. `shin_l`/`shin_r`, the only knee slots, are
  therefore **0.03399 m** up: 34× `PLANTED_TOLERANCE`, and **0.00399 m outside**
  `CONTACT_ENTER_HEIGHT`. Lowering the knee into the band sinks the thigh by that same 0.00399 m.
  **There is no knee height at which both the slot and the capsule are legal.**
- A hand is a palm capsule with fifteen simulated finger links under it, so a resting hand rests
  on a fingertip and `hand_l`/`hand_r` is **0.0801 m** up. Bringing the palm into the band sinks
  the fingers 0.0506 m.

`planted_on_floor` on a legal crawl answers all-clear at either tolerance, and `obs::support`
reads all-clear as `Support::Flight` — which is `RL-9`'s own defect, one layer down.

## Options measured

| Option | Outcome |
| --- | --- |
| **Fix the slots**: `shin_l/r` → `thigh_l/r`, and a hand slot that speaks for the fingertip the hand actually rests on | Taken, **and half of it was measured wrong on implementation** — see *Residual* |
| Fix the slots **asymmetrically**: *add* `thigh_l/r`, *move* `hand_l/r` → `middle_3_l/r`, keep the shins | What actually landed. A sit plants the shins, so the shin slot was never misplaced |
| Shrink the thigh capsule by 0.0340 m | Rejected, measured: anatomically wrong. A kneeling human's lowest point **is** the distal femur |
| Widen the contact band | Rejected, measured: it changes `mocap-core`'s number for every foot in the workspace to buy 4 mm, and that band is [DEC-5](dec-05-contact-hysteresis-band.md)'s, taken for both modes |
| Add slots rather than move them, **as a blanket approach** | Rejected as a blanket approach and then **adopted for the knee**: every slot is a value in every observation of every step, so a slot nothing plants is a constant zero bought with the whole checkpoint corpus. That argument rejects adding a slot *beside a correct one*; it does not reject adding one where no slot speaks for the contact at all, which is what the knee turned out to be |

## Decision

The knee and the hand each get the link they actually rest on, and **`OBS_SCHEMA` goes 2 → 3** so
every checkpoint trained against layout 2 is refused against layout 3.

As implemented, the correction is **asymmetric**, which the recommendation above did not
anticipate:

- the knee gains `thigh_l`/`thigh_r` as **new** slots, and `shin_l`/`shin_r` stay;
- the hand's `hand_l`/`hand_r` **move** to `middle_3_l`/`middle_3_r`.

So the block goes from nine slots to **eleven**, and the width changes after all. The reason is in
*Residual*.

**Timing is the whole argument for taking it now.** The invalidation is free today — there is no
corpus and no trained policy, so there is no checkpoint to invalidate — and it is expensive the
moment either exists. Deferring this decision does not keep it open; it makes it cost a corpus.

## Consequences

- `RL-12` is unblocked and becomes ordinary work: the slot change, then a `crawl` generator
  written to the same bound-and-measure discipline as the other nine clips.
- Every checkpoint in the workspace is invalidated. All of them are test fixtures.
- `obs::support` can state a crawl, so `Support::Grounded` stops being unreachable for the one
  skill that most needs it.
- A note for the generator, from `RL-12`'s measurement: a **planted knee pins the hip to a
  sphere** of the thigh's length (0.47573 m) about it, because the knee is one bone from the
  root. A planted *foot* leaves the root free — `two_bone` has a second bone to absorb the hip's
  motion, which is what makes `step_in_place`'s sway and `walk`'s stride possible at a
  planted-foot skate of exactly zero. A crawl's root height is therefore a **derived quantity**,
  not a trajectory parameter.

## Residual

**The recommendation was wrong about the shins, and implementing it would have broken a working
skill.** `shin_l`/`shin_r` were to be *moved* to the thighs on the grounds that they are the only
knee slot and a kneeling leg does not rest on them. Both halves are true and the conclusion does
not follow: a **sit plants the shins** — the long-sit, straight legs lying along the floor with no
knee bend at all, measured at 0.039 mm by
`a_sit_rests_on_its_pelvis_and_shins_rather_than_on_nothing`. The shin slot is not a misplaced knee
slot; it belongs to a different skill that was already using it correctly. Moving it would have
traded a crawl's contact for a sit's.

The hand slot has no such second user — no clip plants `hand_l`/`hand_r`, and the sit test asserts
they are clear — so that one was simply the wrong link and moved cleanly.

This is the second decision in this register whose stated options were incomplete
([DEC-3](dec-03-foot-lock-release-gate.md) needed a third tier), and both were found by
implementing rather than by review.

Consequences of the widening, measured rather than predicted:

- The canonical observation is **1292** values wide, not 1290.
- The Live gap was **re-measured and its sign flipped**: it was +0.0049 rad (1.6 % of the Transfer
  policy's error) at fifteen iterations, and is now **-0.0079 rad (-2.6 %)** at twenty — the Live
  policy ends below its teacher. That is not a finding about Live; fifteen iterations stopped
  putting the Transfer run reliably on the descending side of its own assertion (it rose, 0.3328 →
  0.3384), so the budget went to twenty, where the descent holds at 20, 25 and 30. What the sign
  shows is that this budget cannot resolve the gap's sign, which the test now asserts accordingly.
- The output-vs-output gap is **0.2106 mean / 1.0326 worst** per action component, from
  0.1839 / 0.8776.

The hand slot still names one representative link rather than an assembly, so a hand resting on its
knuckles or its palm-heel is outside what it can state. Widening a slot to mean "any link of this
assembly" is a change to `contact_links`' shape, not to a name, and nothing in the curriculum needs
it yet.

The `crawl` **generator** is not written. This decision unblocked it — a crawl can now state its
contacts, asserted by `a_crawl_states_its_contacts_on_the_slots_rl_12_corrected` — and the clip
itself remains `RL-12`'s open half.
