# DEC-41 — physics refines Canonical Motion; it does not originate motion

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `PHY-11` · Supersedes: — · Superseded-by: —

## Context

The role of the simulation had been stated in three places and recorded in none.
[vision.md](../vision.md) says the mapper "turns uncertain observations into *physically
constrained motion*"; `mocap-rl`'s goal is a policy that "follows a noisy, intent-bearing target
while obeying physics"; [DEC-19](dec-19-canonical-rig.md) has motion IK-replicated onto the
Canonical Rig *before* physics, which then "aligns to that". Every one of those is a refinement
layer: the reference comes from the retargeter, and the simulation corrects what is physically
implausible about it — foot skate, floating, penetration, impossible accelerations.

What made this worth recording was a misreading that the gap allowed. Re-measuring the physics
metrics against `RapierBackend` found the canonical body toppling backwards when dropped in its
rest pose with no reference, and the finding was filed (D13) as "the canonical body cannot stand",
with a standalone balance drop proposed as the acceptance test for fixing it. That is a question
about a motion-*generating* simulator. Nothing in this system drops a body from rest and asks it
to balance; a refiner is never without a reference. The geometry defect underneath was real, its
headline was not, and the proposed test would have pulled the solver toward a goal the project
does not have.

The owner's statement, which this record makes citable: the simulation is skeleton-agnostic
through the Canonical Rig; the primary armature is Blender's bundled Rigify humanoid with the
Faceit face; and the physics-constrained simulation is an **additive layer that refines animation
trajectories toward physical believability**, not a realistic motion simulation.

## Options measured

| Option | Outcome |
| --- | --- |
| **Physics refines a reference; standalone balance is a non-goal** | Taken. It is what every existing interface already assumes: `TrackingEnv` tracks, `RL-9` suspends the fall criterion when the reference is itself on the ground, `modes.md`'s multi-pass is "re-solve, then re-simulate" |
| A motion-generating simulator the policy must balance in from scratch | Rejected. It is the DeepMimic *training* setting read as the product; it would make every rest-relative tracking reward fight balance, and it is what D13's first headline silently assumed |
| Leave the role unstated | Rejected: it was unstated, and the first solver measurement was misread within a day |

## Decision

1. Canonical Motion from the retargeter is the **reference**; the Physical Body and policy
   **refine** it. The simulation never originates motion and is never run without a reference.
2. Rigify is the primary armature and Faceit the face, as [DEC-19](dec-19-canonical-rig.md)
   already records; every other skeleton reaches physics only through the Canonical Rig.
3. **Standalone balance is a non-goal.** No test, metric or milestone asks the body to stand or
   recover without a reference. `fall_rate` is a *tracking-failure* measure — the refiner lost the
   reference — and `RL-9`'s suspension on grounded references is the right definition of it.
4. A defect in the body is judged by whether the body can **realise the reference's contacts**,
   not by whether it balances on its own.

## Consequences

- **D13 is restated.** The geometry finding stands — the physics foot has no collision shape where
  the rig's heel marker is — but what it costs is that the Physical Body cannot realise a heel the
  retargeter has planted, so every heel strike is pushed to the forefoot and `foot_skate` and
  penetration penalise the body's shape rather than the motion. `PHY-11` fixes it with that as the
  acceptance test. The balance drop is not run.
- M4's "low fall rate" reads as "the refiner rarely loses the reference". M9's GPU simulator is
  justified by training throughput, not by any need to simulate motion from nothing; if it is ever
  weighed, this record is what bounds it.
- `mocap-rl`'s DeepMimic-style machinery — reference-state initialisation, early termination —
  is kept as *training* technique. The product never exercises the from-nothing case.

## Residual

Nothing here is measured against the alternative: no refiner has been trained, so "refinement is
enough for believable animation" is the project's premise rather than a result. It is the premise
[vision.md](../vision.md) was written on, and the one that `RL-11` will test first.
