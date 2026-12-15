# DEC-24 — add `rapier3d` and write the backend, with determinism relaxed to a tolerance

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `PHY-4`, `PHY-9` · Supersedes: — · Superseded-by: —

## Context

[DEC-17](dec-17-physics-backend.md) chose Rapier first and a GPU simulator later, both behind one
trait. That ruling stands; this record is the go-ahead to execute it, and it amends one of
`PHY-4`'s four acceptance criteria.

`PHY-4` has been the third of the project's three blockers and the only one that was never an
external. Its registry row recorded it as blocked on *fetching* `rapier3d`, and that was false:
`cargo add --dry-run` resolves `rapier3d v0.36.1`, and only crates.io's web API refuses an unknown
user agent while `index.crates.io` answers. What it actually waited on was permission to add a
dependency — and [DEC-23](dec-23-dependency-policy.md) has now settled that dependencies need no
permission. What is left is engineering, and the engineering has two open questions of its own.

The integration surface is small and already shaped. `PhysicsBackend`
(`crates/mocap-physics/src/backend.rs`) is eight methods — `fall_reachability`, `body`, `envs`,
`reset`, `set_state`, `state`, `step`, `contacts` — and is object safe. `KinematicBackend` is the
stated oracle to validate against, and the `rapier` feature exists and is empty.

## Options measured

| Option | Outcome |
| --- | --- |
| **Write the backend now**, optional behind the existing `rapier` feature | Taken. Additive and off by default, so a failed port costs nothing already standing |
| Add the dependency, defer the backend | Rejected: the dependency alone changes nothing, because the backend is the whole deliverable |
| Settle the cone-and-twist joint mapping first, as its own decision | Rejected as sequencing, but it names the real risk — see the sub-ruling below and the Residual |
| Stay kinematic | Rejected: it is why `Evaluation::fall_rate` is `NotMeasurable` on every backend here, why D9 is open, and why M4 cannot exit |

**Sub-ruling, joint representation.** Decided *during* the port, measured, rather than up front:

| Option | Outcome |
| --- | --- |
| Reduced-coordinate multibody | Tried first. What [DEC-17](dec-17-physics-backend.md) and `mocap-physics`' spec already name, and the only one that gives articulated-body inertia — the thing `KinematicBackend` explicitly lacks, where a limb's mass moves the root |
| Impulse joints (maximal coordinates) | The fallback, if Rapier's motor or limit support on multibody blocks the actuator mapping. Joints then drift under load and articulated-body inertia is approximate, which weakens the reason for the port |

**Sub-ruling, determinism.** `PHY-4`'s criterion was "bit-identical repeat runs":

| Option | Outcome |
| --- | --- |
| **A stated tolerance** on repeat runs | Taken. Permits Rapier's `parallel` feature and the throughput it buys for RL |
| Keep bit-identity, forbidding `parallel` | Rejected. It is the stronger guarantee and what `KinematicBackend` asserts, but it caps single-body throughput at one thread |
| Require `enhanced-determinism` for cross-platform identity | Rejected: Rapier does not guarantee it across architectures, so the claim would outrun the evidence |

## Decision

`rapier3d` enters `[workspace.dependencies]` as **optional**, reached only through
`mocap-physics`' existing non-default `rapier` feature. `RapierBackend` implements the eight-method
trait and is validated against `KinematicBackend` under `#[cfg(feature = "rapier")]`:

1. drop-settle height agrees with `KinematicBackend` within **5 mm**;
2. energy is conserved within **1 %** with gravity off;
3. joint limits are never exceeded;
4. repeat runs agree **within a stated tolerance**: over **240 steps** at `dt = 1/240 s` from one
   dropped rest pose, two runs agree to **1e-6 m** in the root translation, componentwise, and to
   **1e-3 rad** in every joint rotation. Both are asserted, as `REPEAT_TOLERANCE_M` and
   `REPEAT_TOLERANCE_RAD`.

Multibody is tried first and impulse joints are the recorded fallback; the record is amended with
which was used and why.

## Amendment, 2026-12-15 — what the port measured

The port landed. All four criteria are asserted, plus three tests the criteria did not ask for,
under `#[cfg(feature = "rapier")]` in `crates/mocap-physics/src/rapier.rs` — 7 tests, taking
`mocap-physics` from 97 to 104 when the feature is on.

**Multibody was used. The fallback was not taken**, and the reason the record gave for possibly
needing it turned out not to hold: Rapier's motor support on multibody joints is *not* thinner than
on impulse joints. `MultibodyJoint::velocity_constraints` builds motor constraints from
`motor_axes` exactly as impulse joints do, through the same
`unit_joint_motor_constraint`. So the backend keeps the articulated-body inertia the port was for.

**Criterion 4's numbers, measured**: root translation **0.0** — bit-identical — and joint rotation
**6.905e-4 rad** (0.040°), against the 1e-3 asserted. The tolerances are kept rather than tightened
to the measurements because nothing in Rapier promises either.

That finding inverts this record's reasoning for the relaxation. Bit-identity was relaxed to permit
`parallel`; **`parallel` is not enabled**, and repeats diverge regardless — floating-point
reduction order in the island solver is enough on its own. The relaxation was therefore
**necessary, not merely permissive**: at bit-identity the criterion could not have been met at any
feature set, and the asymmetry with `KinematicBackend` is forced rather than chosen.

**Three things the port needed that this record did not anticipate**, each a model choice rather
than a detail, and each documented where it is made:

1. **Armature** (`RapierConfig::armature`, default 1e-4 kg m²). This body's principal moments span
   a factor of **1.3 million**, from a distal phalanx's 4.058e-8 to a thigh's 5.194e-2. Rapier
   inverts the augmented mass matrix, and in f32 that spread is not invertible: the drop test
   reached a root height of **2.03e16 m within 25 steps**, in free fall, with no contact involved.
   Armature is reflected rotor inertia and a real actuator has it, but at this default it dominates
   the distal links, so **finger dynamics under this backend are the armature's, not the
   phalanx's**. That is consistent with [DEC-38](dec-38-hand-control.md), which does not give the
   policy the hands.
2. **Joint motors in place of applied torques.** `pd_torque`'s law, applied as a torque, integrates
   its damping term explicitly and needs `kd·dt/I < 2` to be stable. For a phalanx that ratio is
   about **21**. Rapier solves a motor's spring-damper implicitly, which is stable at any gain, so
   the actuators are motors driven from the same per-group gains.
3. **Self-contacts disabled**, which follows from [DEC-2](dec-02-self-penetration-gate.md) rather
   than being new: `RIG-8` measured 63 of 1326 link pairs overlapping in the rest pose. Resolving
   them threw the body 10 m upward on the first frames, and resolving them is not what the metric
   means — `self_penetration` compares poses, it does not constrain them. `KinematicBackend` has no
   self-collision either, so the oracle and the backend agree.

**Criterion 1, measured**: settled lowest point −0.767 mm against `KinematicBackend`'s −0.0000 mm,
a gap of **0.767 mm** against the 5 mm allowed (2.121 mm since `PHY-11` gave the foot a heel to land, 2.275 mm since `PHY-13` posed the fingers
on; still inside the 5 mm).

## Consequences

- `PHY-4` unblocks, and with it `PHY-9` (the only implementation that can answer
  `FallReachability::Reachable`), `RL-11`, defect **D9**, M4's exit criteria and gate **G10**.
  `a_backend_that_cannot_fall_reports_no_fall_rate_rather_than_a_zero` becomes a statement about
  `KinematicBackend` alone rather than about this workspace.
- **A deliberate asymmetry**: `KinematicBackend` keeps bit-identical repeats; `RapierBackend` does
  not. Two backends behind one trait now carry different determinism guarantees, and anything
  comparing them has to know which it is holding.
- Rapier's `parallel` feature becomes permissible. It was the thing that would otherwise have
  broken criterion 4 silently, which is why the criterion names it at all.
- `rapier3d` is Apache-2.0, which is one-way compatible into this GPL-3.0-only workspace. It does
  not add to the open licence audit.

## Residual

**The cone-and-twist mapping is the deepest risk and is not settled here.** The rig's `hard` limits
are a cone-plus-twist projection in quaternion space ([DEC-4](dec-04-limits-projection.md),
`mocap_rig::limits::project`); Rapier offers per-axis angular ranges, which is a box, not a cone.
Criterion 3 is measured against the rig's limits, so the mapping is an approximation that must be
argued in `mocap-physics`' spec rather than assumed, and it is the most likely cause of a second
attempt.

**The cone-and-box mapping is approximated but not yet stressed.** Criterion 3 passes: the rig's
own `hard` predicate is never violated across the drop-and-settle episode. That is the criterion as
written, and it is weaker than it sounds. Rapier's per-axis box is a *superset* of the rig's cone,
so the solver can permit a pose the cone forbids; the test shows this does not happen on a
trajectory where the motors hold the pose near rest, not that it cannot happen under an adversarial
action sequence. A policy trained on this backend is exactly what would find the gap, and nothing
here measures it yet. The honest statement is that the approximation is argued and spot-checked,
not bounded.

**`parallel` is still unmeasured.** The relaxation that permits it is in place and turned out to be
needed without it, but the feature is not enabled and the throughput it was wanted for is not
measured. `mocap-physics`' open question about multibody speed at CPU scale stays open.

**Rebuilding is how state is written.** A multibody's pose lives in its generalized coordinates and
`MultibodyLink::local_to_world` is private, so `set_state` and `reset` rebuild the world — 53 rigid
bodies, their colliders and 52 joints — rather than writing poses onto the bodies. It is exact and
it is only paid at episode boundaries, but it is the first thing to optimise if RL reset rates make
it matter. Writing it the obvious way instead was the port's first bug, and the second: both
`set_position` and `set_linvel` on a multibody link are silently overwritten from the generalized
coordinates, and the discarded velocity survived three passing tests because all of them start from
rest.
