# mocap-physics

Status: implemented, unvalidated (no dynamics solver) · Owner: freya · Last revised: 2026-12-15

## Physical Body
The Physical Body **is the Canonical Rig** ([mocap-rig](../mocap-rig/SPEC.md)) plus physical properties (mass, inertia, collision shapes, actuators), so its bones and joints map one-to-one onto Canonical Motion and no mapping step sits between the IK-replicated target and the policy. The face is excluded. The rig's system bones are not simulated: `com` is read from the body state, and `root` follows the pelvis ground projection.
- Articulated tree of rigid links (pelvis root, spine, neck/head, arms, legs, and **five-digit hands**: palm plus three phalanges per finger and thumb; the face is not simulated).
- Per link: mass, inertia, collision shapes. Derived from body proportions using anthropometric tables (De Leva-style segment ratios) scaled by subject height/mass, so the body can be matched to the performer or character. A link may also carry **pads** — contact spheres whose lowest point at rest is a named rig marker (`PHY-11`) — so a contact the retargeter plants on a marker is a point the body can touch the floor with.
- Per joint: type (spherical/revolute), limits (soft/hard), actuator model: PD controller with target angle output by the policy (default), torque limits, optional damping. Muscle models are out of scope.
- Described in a data file (TOML/RON), not hardcoded, so alternate bodies can be loaded.
- Hands (roadmap 0.7): constrained articulated finger chains attached to the wrist; decision on RL vs per-frame optimisation deferred. Face: **kinematic** (decided): blendshape weights from the Perception Stream pass through a smooth, limit-aware solver (temporal filtering, per-shape ranges, mutually exclusive shapes), no rigid-body simulation.

## What landed
The crate now holds the body description, the built body, the state and action types, the backend seam, the actuator, the metrics and one working backend.

- `data/body.toml` + `desc`: the body as data, never hardcoded. De Leva (1996) mass fractions, centre-of-mass ratios and radii of gyration per segment, plus the per-group PD actuators. Every non-face, non-optional canonical bone is covered by exactly one segment; the fractions sum to 1. A segment may weld several bones into one link (the first bone is the link's joint), which is how an alternate body can fuse the fingers into the palm.
- `body`: `Body::build(rig, desc, subject)` rescales the rig to the subject's height, normalises link masses to the subject's mass, and derives each link's centre of mass, inertia (parallel axis over welded bones) and collision shape. `desc_hash` covers the description, the subject and the rig, so an RL checkpoint can record the body it was trained on. `Body::centre_of_mass` agrees with `mocap_rig::kinematics::centre_of_mass` to **2.4 cm** over the shared invariant sample set; the residue is real, since that marker uses bone midpoints and a coarser table, and it is what ties this crate's numbers to the rig's without duplicating them.
- `state`: `BodyState` is a pose plus velocities and a clock, converting to and from a pose by copying. An `Action` is one `(swing x, swing z, twist)` triple per actuated joint normalised to `[-1, 1]` of the joint's **hard** limit, which makes the action space a bounded box and a target outside the limits unrepresentable. `±1` is the furthest **attainable** coordinate in that direction, not the raw bound — the two differ at the shoulders, and `PHY-8` below is why.
- `actuator`: `pd_torque` is `kp * error - kd * velocity` saturated at the torque limit, the error being the shortest-arc rotation vector of `target * current^-1`.
- `grounding`: **the** definition of *grounded*, for the whole workspace ([DEC-1](../../docs/adr/dec-01-grounding-definition.md), `PHY-1`). A body stands on its collision shapes, not on its skeleton, so grounded means **sphere-grounded**: `ground_offset(body, pose, ground_y) -> f32` is the translation along +Y that puts the lowest point of the lowest collision shape exactly on the plane, and `ground(body, pose, ground_y)` applies it and returns what it applied. `ground_offset_world` (for a `WorldPose`) is the primitive and `ground_offset_state` the `BodyState` form. `metrics::penetration_depth` is now that offset clamped at zero — a pose penetrates the ground by exactly as much as grounding it would have to lift it — and `KinematicBackend::resolve_ground` lifts by the same number, so the metric, the backend and both consumers read one function. No consumer may carry its own: `mocap-rl` carried two (`clips::ground` on the rig's lowest joint, `clips::ground_to_body` on the spheres) and they are deleted; `mocap-retarget` never had one and now asserts that its three fixture bodies ground to exactly the offset this function returns.
- `metrics`: foot skate, ground penetration depth, self-penetration, signed support-polygon margin, fall detection, plus centre of pressure, root tilt and limit excess. These are the terms the RL reward and the retargeter's quality gate will be written in, so they live here rather than in either consumer. `self_penetration` is the body against itself over the same `Shape::contact_spheres` stand-ins `penetration_depth` measures the ground with, so the two numbers are commensurable; `collidable_pairs` decides which link pairs it measures by excluding the pairs that already overlap in the rest pose, which is what makes the rest pose read zero (adjacency is not the criterion: 42 of the 51 parent/child pairs overlap at rest and are excluded, 9 do not and stay measurable). Measured maximum over an in-limit random sweep (200 poses, each joint within 30 % of its hard limit): **0.13422 m**, all of it the two sides' thigh and shin capsules. That is a measurement, not a bound — the sweep is a test, so the figure moves by failing — and `RIG-8` measured how much of a sample it is: over the **whole** hard box the same measure reads **0.17220 m**, carried by `upper_chest x thigh_r` rather than by the legs. `PHY-2` settled what produces the leg figure (the hips' ±45° adduction limit, not the collision shapes, which stay); `RIG-8` settled that **no limit box removes it** and that `self_penetration` is a **comparative** measure — "no worse than" is a property it carries, "below *x*" is not. `RET-6` has since deleted `mocap-retarget`'s local copy; measured on the same derived body the two read **bit-identically** (difference 0e0 over 205 measurements), so the 1.5e-8 residue recorded above came from the two crates *building* the body differently, not from the metric. The retargeter's own fixture body, reproduced here by `the_retargeters_own_fixture_reads_the_same_number_here`, reads **0.13576 m** against the 0.136 m that crate records, over 1263 collidable pairs.

### D1 is fixed: a foot that fits, and one grounding definition (`PHY-1`)

The foot and toe collision boxes reached further below the ankle than the ankle stood above the
floor, so a body posed at the rig's own rest pose stood **4.71 cm** inside the ground plane
(5.31 cm on the taller, unscaled rig `mocap-retarget` measures on, which is where that crate's
0.053 m came from). Both shapes are data, so the fix is a `data/body.toml` change and nothing
else; the mass fractions, centre-of-mass ratios and radii of gyration are untouched and still
sum to 1, and the coverage tests are unchanged. One correction to the defect as D1 records it:
the foot is a **box**, not a capsule, and it has no radius — what overshot is its half extent
along the ankle-to-toe bone, which in the rest pose tilts about 32° below the horizontal so that
*both* that extent and the thickness reach downwards. The toe box had the same defect, 9.6 mm of
it, and is fixed in the same change because the rest pose still sank without it.

| Segment | Half extents, fractions of subject height | At the reference subject (1.741 m) |
| --- | --- | --- |
| `foot_l` / `foot_r`, was | `[0.026, 0.072, 0.020]` | `[0.045, 0.125, 0.035]` m |
| `foot_l` / `foot_r`, now | `[0.026, 0.032, 0.013]` | `[0.045, 0.056, 0.023]` m |
| `toe_l` / `toe_r`, was | `[0.026, 0.020, 0.014]` | `[0.045, 0.035, 0.024]` m |
| `toe_l` / `toe_r`, now | `[0.026, 0.020, 0.0085]` | `[0.045, 0.035, 0.015]` m |

The foot box now spans its bone (0.111 m against a 0.115 m bone) at a 0.045 m thickness and a
0.091 m width; the toe is 0.030 m thick. The half extents are fractions of subject height and
every length in the derivation scales with height, so the sole sits on the plane for every
subject, not just the reference one — which the retargeter's taller fixture body confirms.

**What it cost: the numbers that moved.** Each was re-measured, the test pinning it updated, and
the SPEC that quoted it corrected in this change.

| Number | Old | New | What measured it |
| --- | --- | --- | --- |
| Ground penetration, canonical body at the rig's rest pose | 0.04713 m | **0** (1.3e-5 m of clearance) | `metrics::penetration_depth`, `grounding::ground_offset` |
| Ground penetration, retargeter's fixture body at rest (`mocap-retarget`'s 0.053 m) | 0.05314 m | **0** (1.49e-5 m of clearance) | `collision::ground_penetration` on `collision::source_body` |
| Rig-grounded against sphere-grounded, canonical body (`mocap-rl`'s 6.2 cm) | 0.06194 m | **0.01480 m** | `clips`, against `grounding::ground_offset` |
| `collidable_pairs`, canonical body | 1265 | **1263** | `metrics::collidable_pairs` |
| `collidable_pairs`, retargeter's fixture body | 1265 | **1263** | `metrics::collidable_pairs` |
| Parent/child link pairs excluded at rest | 40 of 51 | **42 of 51** | `metrics::collidable_pairs` |
| Stage 6's unpinned-root counterfactual (`mocap-retarget`) | 15 mm bought with 7 mm | **14.6 mm bought with 8.9 mm** | `cleanup::cleanup` with `root_prior_weight = 0.01` |
| Training-loop tracking error over 30 iterations on `stand` (`mocap-rl`) | 0.319 → 0.225 rad | **0.3193 → 0.2212 rad** | `train::Trainer::iterate`, seed 1 |
| Worst residual ground offset over all four procedural clips (`mocap-rl`) | not measured | **3.8e-7 m** | `clips`, against `grounding::ground_offset` |

Two things did **not** move, and both are findings rather than agreements. The `PHY-3` in-limit
sweep maximum reads **0.13422 m** before and after, to every digit `f32` resolves, and so does
the retargeter-fixture figure at **0.13576 m**: the deepest pair is `thigh_l x shin_r` and the
legs did not change. What the sweep *did* change is its collidable set, and in the opposite
direction to the one `PHY-3`'s exclusion rule would suggest: shrinking a shape moved two pairs
**out** of the measured set rather than in, because each foot box's corners now fall inside its
shin capsule's ankle sphere, so `shin_x` against `foot_x` overlaps at rest and is excluded where
it used to be measurable. The `foot_x` against `toe_x` pairs stay measurable.

The residue is not zero and is not pretended to be: the lowest corner of the toe box clears the
plane by 1.3e-5 m on the canonical body and 1.49e-5 m on the retargeter's, which is where eight
box corners happen to fall against `y = 0` and not a tolerance anyone chose. Ground penetration
clamps at zero, so a rest pose reads exactly 0 and the clearance is only visible through
`grounding::ground_offset`. Since `PHY-11` the body's lowest point is the heel pad rather than the
toe box, and it sits 3.2e-7 m *under* the plane — the rig's own heel marker's float error,
inherited on purpose (below).

What this does **not** fix: D2. A legal in-limit pose still reads 0.134 m of self-penetration
in the legs, and nothing here is a dynamics result. `PHY-2`, below, settled which half of D2 is
wrong and it is not the shapes; `RIG-8` then settled that neither half can be fixed, so the
absolute penetration gate `mocap-retarget`'s stage 6 could have asserted (`RET-2`) is **closed
as unreachable** in its *self* half rather than blocked. Its **ground** half is not closed and
has since landed, on this crate's `grounding` definition: stage 6 holds a legal, grounded,
conformant target to **1.17e-7 m** of the floor against a 1 mm criterion, and a target sunk by
the pre-`PHY-1` 0.053 m comes back over the bound rather than rescued, because the stage pins the
root and so may not lift a pose that arrives sunk. The two halves fail for unrelated reasons: the
self measure under-reads overlap and can carry no *below-x* promise at all, while the ground
measure is `lowest_point` against a plane and carries one.

### D2 is a rig-limits question, not a shapes question (`PHY-2`)

[DEC-2](../../docs/adr/dec-02-self-penetration-gate.md) recommended shrinking the thigh and shin capsule radii until the in-limit sweep read
≤ 1 mm, keeping the limit boxes. It was measured before it was taken, and it does not survive
the measurement: **the shapes are not the half of D2 that is wrong.** `data/body.toml` is
therefore unchanged by this item, and nothing it ships moved. What settled it is below, and
every figure in it is asserted by a test in `metrics`.

**The shapes are anthropometric and stay.** Both leg radii are fractions of bone length, so
they scale with the subject, and both land on an adult-male girth. The de Leva table this body's
masses come from carries no circumferences, so the right-hand column is a commonly quoted
adult-male norm and not a figure from it: a sanity check, not a citation.

| Shape | Ratio | At the reference subject (1.741 m) | Implied circumference | Adult-male norm |
| --- | --- | --- | --- | --- |
| `thigh_l` / `thigh_r` capsule radius | 0.19 of the thigh bone | 0.0904 m | 0.568 m | ≈ 0.55 m mid-thigh |
| `shin_l` / `shin_r` capsule radius | 0.14 of the shin bone | 0.0564 m | 0.354 m | ≈ 0.37 m calf |

**What the criterion would demand of them.** Over the sweep the two sides' capsule end spheres
pass within **12.57 mm** of each other (29.74 mm on the retargeter's 1.9629 m fixture body,
whose hips are 2.2 cm further apart). A pair reads `ra + rb - d`, so reading ≤ 1 mm at that
separation needs the thigh and shin radii to sum to **13.57 mm** against the shipped
**146.79 mm** — a factor of **10.8**. At the shipped ratio that is a 0.0084 m thigh radius: a
5.3 cm thigh circumference where an adult male's is about 55 cm, and within a fifth of this
body's own index-finger phalanx capsule (7.01 mm). A thigh as thick as a finger is geometric
fiction, and shrinking the legs that far
does not even meet the criterion: the sweep then reads **8.48 mm**, carried by `index_3_r x
middle_3_r`, and the legs themselves read **4.14 mm**, because the collidable set *grows* from
1263 pairs to 1270. Seven pairs that the shipped capsules overlap at rest stop overlapping and
become measurable: the spine and chest boxes against each thigh, each shin against its own foot
box, and `thigh_l x thigh_r` — whose radii sum to 0.1808 m across a 0.1738 m hip separation, so
the two thighs overlap by 6.9 mm standing still, which is why that pair is excluded on the
shipped body and is the deepest leg pair on the thin one. This is the same direction `PHY-1`
found from the other side: shrinking a shape moves pairs **in**.

**Which limit admits it.** Of the six limit components on the hip and the knee, exactly one
does. Each row below bounds that component to zero in a copy of the rig description — the file
itself is not edited — and re-runs the sweep over the leg pairs.

| Limit bounded to zero | Leg self-penetration over the sweep |
| --- | --- |
| nothing (the shipped box) | 0.13422 m |
| hip (`thigh_x`) swing about Z — **adduction/abduction** | **0** |
| hip swing about X — flexion/extension | 0.13902 m (*worse*) |
| hip twist | 0.13422 m |
| knee (`shin_x`) swing about X, swing about Z, or twist | 0.13422 m each |

So all 0.13422 m of it is hip adduction, and the knee has nothing to do with it. The shipped
hip bound is ±45°, which is a **free-leg** range: the sweep draws 30 % of it, ±13.5°, and the
two legs swing through each other. What stops a standing human adducting that far is the other
leg, not the joint, and a per-joint limit box cannot say so.

**What bound would fix it, and what it costs.** Mirrored adduction alone, every other joint at
rest, measures the band: nothing overlaps at 1.5°, 2° reads 6.15 mm, and the depth peaks at
0.13817 m near 10°. Bounding the hard limit:

| Hip adduction hard limit | Sweep slice (30 %) | Reference body, leg pairs | Fixture body, leg pairs |
| --- | --- | --- | --- |
| ±45° (shipped) | ±13.5° | 0.13422 m | 0.13576 m |
| ±5° | ±1.5° | 0.00867 m | 0 |
| ±4° | ±1.2° | 0.00181 m | 0 |
| **±3.5°** | ±1.05° | **0** | **0** |

±3.5° is not a defensible hip range either — clinical abduction is the 40-45° the shipped box
records. That is the finding, and it is not a number to patch in: the shapes and the limits are
each defensible alone and contradict each other together. It is recorded as a proposed
`mocap-rig` item below rather than applied, because the limits are `mocap-rig`'s file.

**The residual once the hips are bounded, which neither half touches.** At ±3.5° the whole sweep
reads **8.48 mm** on the reference body (`index_3_r x middle_3_r`) and **7.66 mm** on the
fixture (`index_3_l x middle_3_l`): adjacent finger phalanges, whose capsules are 0.40 of a
20 mm bone against about the same spacing. Same disease, different joints. So `RET-2`'s absolute
self-penetration gate is reachable at **8.5 mm** once the hips are bounded, **not at 1 mm**, or
at 1 mm over a pair set that excludes the fingers — and `PHY-2`'s own ≤ 1 mm criterion was
unreachable as written, by either half.

**One honesty note on the measure itself.** Past about 15° of mirrored adduction the figure
*falls*, and at 20° and beyond it reads zero again. That is not the legs coming apart: the
capsules have swung so far through each other that their end spheres are past each other while
the shafts still cross, and `Shape::contact_spheres` only samples the ends. The stand-ins
under-report a deep crossing, so 0.13422 m is a floor on the real overlap of the worst in-limit
pose, not a measure of it.

**The numbers that did not move.** Nothing in `data/body.toml` changed, so nothing downstream of
it could. Each was re-measured anyway, because an unchanged number is only a finding once it has
been checked:

| Number | Before | After | What measured it |
| --- | --- | --- | --- |
| In-limit sweep maximum, canonical body | 0.13422 m | 0.13422 m | `metrics::self_penetration` |
| In-limit sweep maximum, retargeter's fixture body | 0.13576 m | 0.13576 m | `metrics::self_penetration` |
| `collidable_pairs`, both bodies | 1263 | 1263 | `metrics::collidable_pairs` |
| Parent/child link pairs excluded at rest | 42 of 51 | 42 of 51 | `metrics::collidable_pairs` |
| Ground clearance at rest (`PHY-1`'s 1.3e-5 m / 1.49e-5 m) | unchanged | unchanged | `grounding::ground_offset` |
| Kinematic drop/settle, penetration and drift over 2 s | unchanged | unchanged | `kinematic` |
| `mocap-retarget` stage 6's counterfactual (14.6 mm for 8.9 mm) | unchanged | unchanged | `cleanup::cleanup` |
| `mocap-rl`'s clip and training figures | unchanged | unchanged | `clips`, `train` |

What this does **not** fix: the 0.13422 m itself. It is still there, still a legal in-limit pose,
and `RIG-8` has since measured that it stays there: nothing a limit box can say removes it.
Nothing here is a dynamics result, and nothing here changes a collision shape.

**What `RIG-8` did with it: neither half, and the slice is why.** `mocap-rig` took the finding
and measured both of the options above against the **whole** hard box rather than this 30 %
slice of it, with every joint projected onto its own limits so that legality is a fact rather
than an assumption about the generator. Neither survives, and the legs turn out not to be the
worst of it. Every figure below is asserted by a test in `metrics`, and the full argument and its
cost are in `mocap-rig`'s SPEC.md, "What `RIG-8` decided, and what it costs".

| Measured over | Reference body | Fixture body | Deepest pair |
| --- | --- | --- | --- |
| the 30 % slice, shipped box (this section's figure) | 0.13422 m | 0.13576 m | `thigh_l x shin_r` |
| the **whole** box, shipped limits, legs only | 0.10429 m | 0.11758 m | `shin_l x thigh_r` |
| the **whole** box, shipped limits, every pair | **0.17220 m** | **0.19142 m** | `upper_chest x thigh_r` / `head x thigh_r` |
| one named legal pose: spine +45°, chest +35°, hips −125°, knees +150° | **0.11526 m** | **0.12996 m** | `upper_chest x thigh_l` (legs: 0) |

That named pose is a knees-to-chest tuck with every component exactly at the bound the rig
description documents for it and **no adduction in it at all**, so neither option could touch it.
It is 86 % of the figure this section is about. The collision shapes are soft-tissue envelopes on
a body of boxes and capsules: a legal pose that folds flesh against flesh reads as penetration
because the stand-ins do not fold, and the leg crossing is one instance of that rather than a
separate defect.

Both options were then measured rather than argued:

| Candidate bound | 30 % slice, legs | Whole box, legs |
| --- | --- | --- |
| adduction ≤ 5°, abduction left at 45° (per-joint) | 0 on both bodies | 0.02522 m |
| adduction ≤ 6°, abduction left at 45° | 0 on both bodies | 0.01318 m |
| adduction ≤ 0.75° — past anything anatomy defends | 0 on both bodies | **0.07141 m** |
| inter-limb: the two hips' summed adduction ≤ 1.5° | 0 on both bodies | 0.06970 m (0.02327 m fixture) |
| inter-limb: summed adduction ≤ **0** | 0 on both bodies | **0.05985 m** (0.02327 m fixture) |

Two corrections to the table above fall out of this. The **±3.5° was narrowing in the wrong
direction** as well as too far: it is symmetric, so it also removes the *abduction* that holds the
legs apart — bounding adduction alone to 5° reads 0 over the slice where symmetric ±5° leaves
8.67 mm, and the whole of that 8.67 mm is abduction the symmetric bound took away. And the
**8.48 mm finger floor is not a floor**: it is the residual of this slice with the hips bounded,
and the bound is not being taken.

One more number, which is the convention the measure rests on. Of this body's 1326 link pairs,
**63** overlap in the rest pose and are excluded by `collidable_pairs` — that exclusion is what
makes a rest pose read zero. The deepest of the 63 is `chest x upper_chest` at **0.29174 m**
(0.32892 m on the fixture), and the two thighs overlap by **6.94 mm** (7.82 mm) standing still: a
standing human's thighs touch, and this body's say so. So "absolute self-penetration" is a figure
about a chosen pair set, not a geometric fact about the body.

`PHY-7` — the row that carried this finding as missing work — is therefore **closed**, and not
by being done: the thing it proposed was measured and declined, which is the answer rather than a
deferral of it.

The consequence, which this crate now states rather than defers: **no absolute self-penetration
gate is meaningful on this body at any bound.** One that admitted the legal tuck would have to sit
above 0.19142 m, which excludes nothing it would be raised to catch. `mocap-retarget`'s stage 6
keeps its non-increasing rule, and `RET-2`'s self half is closed as unreachable. A shape change
could still move these numbers — a shaft-level measure, or shapes fitted to the character mesh
(`PHY-6`) — and a limit box cannot.

### The action parameterisation is the attainable box, not the raw one (`PHY-8`)

This is the half of D4 that was real. `RIG-2` showed `mocap_rig::limits::clamp` was already a
projection for every joint in the shipped rig; what was not a projection was the mapping between
an action and a rotation, and it lives here.

**What was wrong.** `normalise`/`denormalise` mapped `±1` to the **raw** limit bound. The two
shoulders' boxes (`x ∈ [−60°, 170°]`, `z ∈ ±90°`) have corners at a swing radius of **192.4°**,
outside the π-ball `limits::compose`/`decompose` invert on, so the action `[1, 1, 0]` asked for a
coordinate that is not a rotation at all. `state` then shrank anything past its own
`MAX_SWING` — a second, coarser copy of `limits::MAX_SWING` at π − 0.01 rather than π − 1e-5 —
radially onto one arc, so every action beyond that circle decoded to the same target.

**The mapping now.** The legal swing set is the range box intersected with the disc of radius
`limits::MAX_SWING`: the image of `limits::project_components`, which `RIG-2` left public for
this caller. Both the box and the intersection are star-shaped about the chart's origin (every
shipped range contains zero), so along a swing ray the intersection ends at
`min(box_reach, MAX_SWING)`, and `denormalise` rescales the ray **radially** by that ratio
instead of clipping it. That is a bijection from the raw box onto the attainable one: `±1` means
the furthest legal coordinate in that direction, nothing is discarded on the way, and
`normalise` undoes the same factor. The twist is unchanged — it was never the problem. There is
now **one** swing limit in the workspace, `mocap_rig::limits::MAX_SWING`;
`state::MAX_SWING` is gone.

| Measurement | Before | After |
| --- | --- | --- |
| Worst action round trip, 21³ grid of the full box × 51 actuated joints (486 081 round trips) | **0.0672** of the action range | **1.73e-6** |
| Joints over 1e-4 | 2 of 51 (`upper_arm_l`, `upper_arm_r`) | **0** |
| Worst at the two shoulders | 0.0672 | **2.98e-7** |
| `forearm_l`, whose box fits inside the ball | 1.73e-6 | 1.73e-6 (unchanged) |
| `[1, 1, 0]` against `[0.95, 0.95, 0]` at the shoulder, per quaternion component | **0e0** — the same rotation | **7.8e-2** |
| Swing coordinates `[1, 1, 0]` decodes to | (158.58°, 83.95°), the squeezed arc | **(159.08°, 84.22°)**, the attainable bound |

The 1.73e-6 that remains is `compose`/`decompose`'s own f32 round trip — it is the same number
on a joint the reparameterisation does not touch, before and after — and not the mapping.
`the_action_round_trips_over_every_joints_whole_box`,
`distinct_actions_decode_to_distinct_targets_at_the_shoulders_corner` (which also walks the
corner ray in steps of 0.001 and finds no two neighbours closer than 1.6e-3 per component),
`plus_one_on_a_swing_axis_is_the_furthest_attainable_coordinate` and
`the_only_swing_limit_is_the_rigs_own` are what read these figures. `mocap-rl`'s
`the_action_boxs_corner_at_the_shoulder_decodes_to_the_same_target_as_its_neighbour` pinned the
defect and is now
`the_action_boxs_corner_at_the_shoulder_is_attainable_and_decodes_injectively`, asserting the
same corners from the consumer side.

**The checkpoint hash: it did not cover this, and now it does.** `Body::desc_hash` was the
description-and-subject hash, the rig's **name** and the rig's standing height. The
parameterisation is code, not description, and the limit boxes it normalises against are
`mocap-rig`'s data which the rig's name does not follow — so this change would have left
`desc_hash` **bit-identical** while the same action meant a different target, and
`Trainer::load` would have accepted a stale checkpoint silently. That is exactly the failure the
hash exists to prevent, so the hash now also covers `ACTION_SCHEMA` (this crate's version of
what an action means, `1` → **`2`** in this change) and the actuated joints' hard limit boxes.
Both are computed in `Body::build`, so the fix was within this crate;
`the_hash_follows_the_action_parameterisation` asserts a narrowed shoulder range and a bumped
schema each change the hash. **No policy has ever been trained against either mapping** — the
only checkpoints that exist are the ones the tests write and read back in the same process — so
nothing was invalidated in practice. The hazard was for the next checkpoint, and it is closed.

Decided (was an open question): the default actuator is a **PD target**, not direct torque, and the target is normalised to the joint's hard limit.

### Scaling the male table is the answer, and it costs 6.5 mm of centre of mass (`PHY-5`, [`DEC-28`](../../docs/adr/dec-28-one-shipped-body.md))

The shipped table is de Leva's adult-male average, and the question was whether matching a
female performer needs the female table as a second shipped body or only the height-and-mass
scaling `Body::build` already does. It was measured rather than argued, and the answer is
**scaling, for now**: at the whole-body level the error is inside residues this crate already
carries, and at the per-segment level it is not. No second body ships; what ships is the
figure, and the condition under which it stops being the answer.

**What was compared.** Both bodies are the Canonical Rig at de Leva's female reference adult —
**1.735 m, 61.9 kg**, the sample mean of the paper's female group as `Subject::default`'s
1.741 m / 73.0 kg is the mean of its male group. (a) is `data/body.toml` scaled to that
subject; (b) is the same description with every de Leva row replaced by the female column.
Only the inertial parameters differ: the collision shapes are not de Leva's — the paper carries
no girths (`PHY-2`) — so they are held fixed and what is measured is the table alone. Total
mass is not part of the cost: `Body::build` normalises both to the subject's mass, and they
land 2.3e-5 kg apart.

The female table lives in `body`'s tests, not in `data/`, because the recorded answer is that
it is not needed. **Its numbers are quoted from recollection of de Leva (1996) Table 4 and are
not verified against the paper, which this environment cannot fetch.** Three checks from
inside the repo stand in for that: the male column of the same source reproduces every de Leva
row of `data/body.toml` exactly — mass fractions, centre-of-mass ratios and all three radii of
gyration — `Subject::default` is that table's male sample mean, and the female mass fractions
sum to 1 to within 9e-5. The trunk rows are the least certain. It follows the male table's own
remappings, since the rig is the same: the lower trunk's centre of mass measured from the other
end of the bone, the upper trunk split in half less a clavicle each, head/neck, hand/phalanges
and foot/toe split in the male table's proportions, and the clavicle, phalanx and toe radii of
gyration left at the male table's slender-capsule stand-ins because de Leva has no rows for
them.

**The whole body: the half that is small.**

| Measured on the posed body | Scaling-only error |
| --- | --- |
| Total mass | **0** by construction (2.3e-5 kg apart) |
| Centre of mass, rest pose | **0.006494 m**, of which 0.006493 m is height and 1.5e-4 m is horizontal |
| … as a fraction of the body's 0.94819 m rest centre-of-mass height | **0.685 %** |
| Centre of mass, worst of a 200-pose in-limit sweep (each joint within 80 % of its limit) | **0.009280 m** |
| Inertia, worst principal moment, rest pose | **6.5269 %** |
| Inertia, worst principal moment over the same sweep | **5.3720 %** |

The yardstick for the 6.5 mm and 9.3 mm is in "What landed" above: `Body::centre_of_mass`
already agrees with `mocap_rig::kinematics::centre_of_mass` only to **2.4 cm**, so the whole
sex-of-the-table error is under **two fifths** of a disagreement this crate already lives with
between its own two centre-of-mass markers. The scaled body's centre of mass sits 6.5 mm
*higher* than the female table's, which is the balance-relevant direction and 0.7 % of its
height.

**Per segment: the half that is not.** The whole-body figures are small because the female
table moves mass between neighbouring segments more than it moves it far: scaling the male
table under-weights the pelvis by 0.81 kg and over-weights the spine directly above it by
1.04 kg, and under-weights both legs while over-weighting both arms. Errors that trade places
like that cancel in a sum over the body. They do not cancel in a single link.

| Link | Scaled, kg | Female table, kg | Difference | Worst principal moment |
| --- | --- | --- | --- | --- |
| `pelvis` | 6.9142 | 7.7196 | **−0.8054 kg, −10.43 %** | +71.84 % |
| `spine` | 10.1083 | 9.0692 | **+1.0391 kg, +11.46 %** | +41.74 % |
| `chest` / `upper_chest` | 4.6301 | 4.4826 | +0.1475 kg, +3.29 % | +15.52 % |
| `head` | 3.6769 | 3.5391 | +0.1377 kg, +3.89 % | +25.02 % |
| `upper_arm_x` | 1.6775 | 1.5786 | +0.0989 kg, +6.26 % | +21.11 % |
| `forearm_x` | 1.0028 | 0.8543 | **+0.1485 kg, +17.38 %** | **+94.50 %** |
| `thigh_x` | 8.7650 | 9.1496 | −0.3846 kg, −4.20 % | +23.85 % |
| `shin_x` | 2.6803 | 2.9777 | −0.2974 kg, −9.99 % | +21.71 % |
| `foot_x` | 0.7304 | 0.6878 | +0.0426 kg, +6.20 % | +21.54 % |

The worst of each over all 52 links: **1.03910 kg** absolute at `spine`, **17.3808 %** relative
at `forearm_l`, **0.02323 m** of link centre-of-mass shift at `thigh_l` (the female thigh's
centre of mass sits at 0.361 of the bone against the male 0.410), and **94.4966 %** on a
principal moment at `forearm_l`. That last is the smallest of the forearm's three moments, the
one about the bone axis, where de Leva's longitudinal radius of gyration is 0.121 of bone length
for men and 0.094 for women: a 1.66× ratio on top of a 1.17× mass ratio. A measure about the
long axis of a slender limb is the most sensitive number in the table and the least consequential
one for a whole-body centre of mass, which is exactly why the two halves of this measurement
disagree.

**What the performer has to do with it: nothing, which is the finding.** Mass fractions and
radii of gyration are fractions, and every length in the derivation scales with height, so the
*relative* error does not depend on the subject at all and the metre error is a fixed fraction
of height. Measured at three subjects, the centre-of-mass error is **0.003743 of subject
height** at each — 0.005801 m at 1.55 m / 48 kg, 0.006494 m at 1.735 m / 61.9 kg, 0.007113 m at
1.90 m / 85 kg — and the whole-body inertia error is 6.5270 %, 6.5269 % and 6.5269 %, with the
per-segment worst cases identical to every digit printed above. So scaling-only does **not**
stop being true for a taller, shorter, heavier or lighter woman. It stops being true for two
other things:

- **A consumer that reads one link.** Every figure in the first table is a sum over the body
  and every figure in the second is not, so the answer holds exactly as long as nothing downstream
  reads a single link's mass or inertia. Nothing does today: `metrics` reads shapes and the
  whole-body centre of mass, and `KinematicBackend` has no articulated-body inertia at all, so
  limb mass does not even move the root. **`PHY-4` is the condition.** The Rapier backend solves
  per-link inertia, and the forearm's 94 % and the pelvis-to-spine 1.04 kg become observable the
  day it lands; the second body should be reconsidered then, against a dynamics measurement
  rather than against this one.
- **A performer whose proportions differ from the canonical rig's**, which this measurement does
  not touch. Both bodies here are the same rig, so segment *lengths* are identical by
  construction and only the table differs. Limb-length proportions are `mocap_rig::Proportions`,
  not a de Leva column, and a second body description would not have addressed them.

`the_female_reference_table_has_the_same_coverage_as_the_shipped_one` gives the female table the
shipped one's coverage tests (fractions sum to 1, every simulated non-optional bone covered
exactly once, no face bone, every bone the canonical rig's, group matches the first bone's,
positive principal moments obeying the triangle inequality), so a mistyped row fails rather than
quietly changing the error.
`scaling_the_male_table_to_a_female_performer_costs_six_millimetres_of_centre_of_mass` asserts
the first table and the scale invariance, and
`the_per_segment_cost_of_scaling_only_is_the_half_that_is_not_small` asserts the second.

Decided (was an open question): matching a female performer uses the **male table scaled by
height and mass**, at 6.5 mm of centre of mass and 6.5 % of whole-body inertia, and the female
table ships only if `PHY-4` makes the per-segment error observable.

### A heel where the rig's heel marker is (`PHY-11`, [`DEC-41`](../../docs/adr/dec-41-physics-refines-motion.md))

The first thing a solver found (D13) was a hole in the body, and it was first misread. Dropped in
its rest pose with no reference, `RapierBackend` toppled backwards onto its pelvis, and the
finding was filed as "the canonical body cannot stand" with a balance drop proposed as the
acceptance test for fixing it. [`DEC-41`](../../docs/adr/dec-41-physics-refines-motion.md)
records why that headline was wrong for this system — the simulation **refines** Canonical Motion
from the retargeter and is never run without a reference, so standalone balance is a non-goal —
and what the defect underneath was. The foot box is centred on the ankle-to-toe bone, which tilts
about 32° nose-down in the rest pose, so its sole is a ramp: front edge on the floor at
`z = +0.064`, rear edge floating **5.9 cm up** at `z = -0.031`, and nothing under or behind the
ankle touching. The rig's heel marker is at `y = 0.0000, z = -0.0407` — on the floor, 2.6 cm
behind the ankle — and the retargeter's foot solver plants heels on exactly that marker
(`canonical.rs`, `pivots()`), on every rig, because the marker is required. So Canonical Motion
could say *heel planted* and the Physical Body had no point to do it with: every heel strike was
pushed to the forefoot, and `foot_skate` and penetration then penalised the body's shape rather
than the motion. That is what D13 cost, and realising the planted heel is the acceptance.

**The fix is a pad: a contact sphere whose lowest point at rest is a named rig marker.** A
`[[segment]]` in `data/body.toml` may carry `pads = [{ marker, radius }]`; `body::link_of`
resolves the marker on the rig at rest, lifts it by the radius along the root's up axis and
stores the centre in link-local coordinates, so the *position* is the rig's and only the radius
is this file's (`BODY_SCHEMA` 1 → **2**; `desc_hash` covers the pads, so a checkpoint recorded
against the heel-less body is refused). `Link::contact_spheres()` is the one expansion every
consumer now reads — the shape's eight corners or capsule spheres, then the pads — and the
retargeter's `derived_body` scales pads with the rest of the link. The foot segments each carry one
heel pad of radius `0.0115 H` (0.020 m at the reference subject). The acceptance is asserted
three ways: `the_heel_pad_rests_on_the_rigs_heel_marker` (the pad's lowest point *is* the marker,
to 1e-6 m, behind the ankle and on the floor), `the_rest_pose_is_statically_stable_once_it_has_a_heel`
(14 contacts and a positive support margin through `KinematicBackend`) and, on the solver,
`the_solver_resolves_the_planted_heel_as_a_contact` (a load-bearing contact behind each ankle two
steps into the grounded rest pose).

| Number | Before | After | What measured it |
| --- | --- | --- | --- |
| Lowest point of the body at rest | toe-box corner, 1.3e-5 m *above* the plane | **heel pad, 3.2e-7 m *under* it** — the heel marker's own float error, inherited on purpose | `grounding::ground_offset`, `metrics::penetration_depth` |
| Same, on the retargeter's fixture body | 1.49e-5 m above | **3.8e-7 m under** | `collision::ground_penetration` |
| Rear edge of the support polygon at rest | `z = +0.031` (forefoot) | **`z = -0.0407`** (the heel) | `metrics::support_polygon_margin` |
| Support-polygon margin at rest, centre of mass at `z = -0.0072` | **−0.0708 m** (outside) | **+0.0335 m** (inside) | `metrics::support_polygon_margin` |
| Contacts at rest, `KinematicBackend` | 12 (forefoot corners) | **14** (and the two heels) | `KinematicBackend::contacts` |
| Solver: contact behind the ankle, grounded rest pose | none; nearest foot contact 78 mm ahead | **one per foot, bearing load** | `rapier::remeasure` |
| Solver: solved normal forces, 1 s into a grounded rest pose | 716.11 N (0.2 s) | **710.87 N** against a weight of 716.13 N (−0.73 %) | `rapier::remeasure` |
| `collidable_pairs`, canonical body | 1263 | 1263 | `metrics::collidable_pairs` |
| Self-penetration at rest over that set | 0 | 0 | `metrics::self_penetration` |
| In-limit sweep maximum, canonical body | 0.13422 m (`thigh_l x shin_r`) | 0.13422 m, same pair | `metrics::self_penetration` |
| `PHY-2`'s finger-thin-legs fiction (0.09244 scale) | 8.48 mm, `index_3_r x middle_3_r` | **9.64 mm, `foot_l x foot_r`** — the sweep's ±13.5° of hip adduction swings one heel through the other; the fingers still read 8.48 mm | `metrics::in_limit_sweep` |

**What the heel moved downstream, each re-measured and re-pinned.** Three consumers had pinned
the heel-less body without knowing it:

- **`mocap-retarget` stage 6 accepted nothing.** The relaxation's first candidate on the
  arms-through-torso fixture pitches the unconstrained feet nose-up, which a toe ahead of the
  ankle survives (it rises) and a heel behind it does not (it sinks): the candidate read
  **0.57 mm** of ground penetration against a 0.1 mm tolerance, the accept rule threw it away,
  and the stage returned with `accepted: 0`. Pinning the root never held the feet. Stage 6 now
  holds every contact sphere that is on the floor on entry as a **strict** task through the
  relaxation (`cleanup::push_ground_hold_tasks`) — strict, because at weight 1 the hold moved the
  candidate from 0.57 mm to 0.50 mm and changed nothing. The fixture now accepts **13 passes**
  and comes out **1.71e-4 m** on the floor (was exactly 0 with 16 passes, on a body with no heel
  to sink); the 48 legal poses still read 1.17e-7 m. The hold also moves what the relaxation does
  to a leg: an overlap between the legs is relieved at the knee with the foot where it was, not by
  sliding the foot, so the foreign round trip with the relaxation on reads **0.058 rad on a shin**
  where it read 0.034 rad on a thigh — still under the proportioned clone's 0.065 rad, which is
  the claim that test makes.
- **`mocap-rl`'s `sit`** measured its foot clearance on the box's forefoot corner, 0.0388 m up;
  the foot link's lowest point is now its heel, **0.0061 m** clear at `MIN_SIT_FLEXION`. The
  contact set is unchanged: pelvis and shins planted, feet clear.
- **Rapier's limits test regressed, and the cause was the solver's, not the heel's.** With a heel
  to land on, the dropped body falls forward and its weight passes through a toe link, and the
  toe's twist came out **0.024 rad past its box** (0.0126 rad by the rig's cone-plus-twist
  predicate, against `PHY-4`'s 1e-2). Rapier's joint limits are already rigid (softness 1e6 Hz);
  what did not converge was the single projected-Gauss-Seidel pass per solver iteration on a link
  with a 1e-4 armature carrying 73 kg. `RapierConfig::internal_pgs_iterations` is **4** now, and
  the excess is exactly 0 over the 600-step fall at no measured cost (the table is on the field).
  Drop-settle moved with the heel too — the body lands heels-and-forefoot and settles **2.121 mm**
  into the contact softness where it read 0.767 mm — still inside the 5 mm; the repeat-run
  divergence is **6.905e-4 rad** before and after, which is one ulp of `Quat::angle_to` in f32,
  and the energy drift with gravity off is 0.38 %.

**What this does not do.** It does not make the body balance, and nothing asks it to: dropped
from rest with rest targets and no reference it now falls *forward* onto its chest instead of
backwards onto its pelvis, and that is not a scenario this system runs
([`DEC-41`](../../docs/adr/dec-41-physics-refines-motion.md)). The acceptance was never a stand;
it was a heel the reference can plant and the body can put down.

### Physics alignment, the refinement layer (`PHY-12`, [`DEC-41`](../../docs/adr/dec-41-physics-refines-motion.md))

`align::Aligner` plays a reference — the styled canonical solve — on the Physical Body under any
backend and returns what the body did. It is the one implementation of the stage
[modes](../../docs/modes.md) puts between style and post-processing: the daemon's
`AlignedMapper` (`DMN-20`) and `mocap bake` both run it.

- **The joints get the oracle action**: every PD target is the reference's own local rotation
  (`Action::from_pose`). A trained policy replaces it there and nowhere else (`RL-11`) — and
  one now has, in `mocap-rl`'s tracking environment, as an offset *on* this oracle rather than
  instead of it ([mocap-rl](../mocap-rl/SPEC.md), "Training on a solver"). The pull itself is
  `align::RootPull`, the aligner's four lines of PD law lifted out so that the environment
  applies the same wrench by the same gains and the assist the two report is one quantity;
  `Aligner` computes exactly what it did.
- **The root gets a residual wrench**, `RootWrench`, a critically damped PD pull of the pelvis
  toward the reference's position and orientation at `root_hz` (2 Hz), with the reference's own
  velocity fed forward. It is a new, declared seam on `PhysicsBackend`: `supports_root_wrench`
  defaults to `false`, `set_root_wrench` applies to the next step only, and `Aligner::new`
  **refuses a backend that has not declared it**, because one that silently ignored the wrench
  would let the body fall while the report said it was held. Both backends declare it.
- **The wrench is reported, every frame, as a fraction of body weight** (`AlignReport`). That
  number is the point of the design: it is how far the reference is from something the body
  could do unaided, measured rather than asserted.
- **A body that diverges restarts on the reference.** One that ends any substep more than
  `max_root_error` (0.5 m) from the reference, or that the backend refuses to step, stops
  stepping, restarts on the reference, and its report sets `diverged`. `Aligner::align` cannot
  fail as a result: a frame it cannot refine comes back as the reference, rather than costing a
  session the frame or `mocap bake` the take.

| Reference, 30 Hz | `KinematicBackend` | `RapierBackend` |
| --- | --- | --- |
| Standing, grounded | assist **0**, root error 0 | assist **0.034 W**, root error 2.1 mm, joints within 0.088 rad (PD sag) |
| Pelvis floating 0.3 m up | assist **1.000 W**, body hangs 6.2 cm under it (`g / ω²`) | assist **1.000 W** |
| Pelvis sunk 5 cm into the floor | aligned penetration **0**; assist 0.80 W pressing toward it | aligned penetration under **2.7 mm** |
| Pelvis sliding 1 m/s over planted feet | assist **0.800 W** (μ), followed within 4.5 cm | assist 0.65 W, followed within 3.8 cm |
| The oracle alone, no wrench | — | **falls**, at step 638 of 800 |
| A tracker pop: every joint random for one frame in twenty, pelvis swaying 0.3 m | no divergence, root error under 7 cm | no divergence, root error under 5 cm |

**What the build found.**

- **`Body::canonical()` is not the reference's size.** It rescales the 1.963 m Rigify meta-rig
  to the 1.741 m de Leva subject, so a canonical pose fed to it puts the pelvis 11 cm out of
  place — which `mocap bake`'s alignment had done since `CLI-3`. `align::body_for(rig)` builds
  the body at the rig's own height (mass stays 73 kg), and both consumers use it.
- **`KinematicBackend`'s friction never let go.** It removed 80 % of the root's horizontal
  velocity on every step that touched the ground, which at 240 Hz is a contact no force can
  slide: the wrench wound up to **24 W** chasing a sliding reference and fell 1.74 m behind.
  It is Coulomb friction now, `μ = 0.8`, the law Rapier's contacts obey, so both backends ask
  the same push to drag a planted body. No other test in the workspace moved. And `mocap bake`'s
  old alignment had no wrench at all on a ballistic root, so **a take whose pelvis travelled
  came back where it started**; `bake`'s `a_travelling_pelvis_survives_alignment` pins the fix.
- **Rapier cost 17 ms a step on this body, in a release build**, all of it inside Rapier's own
  `PhysicsWorld::step` — read-back is 9 µs, and the four internal PGS passes `PHY-11` added cost
  nothing measurable. At 240 Hz that was about **four times slower than real time**. The cause
  was the multibody's size, 159 degrees of freedom of which 90 are finger phalanges, and
  `PHY-13` (*Posed fingers*, below) took it to 3.27 ms.
- **A thrashing reference blew a Rapier body up, and the solver then panicked.** A stress run
  with every joint jumping up to 0.8 rad on every frame took the pelvis from 63 to 287 rad/s in
  two substeps: the torque's damping is sized for the whole body's 10.7 kg m², and with the limbs
  thrashing the pelvis turns against little more than its own 0.065. The body ended 2.7 m from
  its reference and stayed there. Two fixes were tried and measured worse: capping the damping
  at the pelvis's own inertia made it stable but underdamped, so a standing take needed **2.8 W**
  instead of 0.034 W, and damping the body's angular momentum about its centre of mass went
  non-finite on the floating take. The damping stands, and the divergence guard above is the
  fix: over 240 thrashing frames the body diverges once and restarts, and a tracker pop never
  diverges it. Once a body had blown up, the next step went non-finite **inside**
  `PhysicsWorld::step`, where Rapier's joint-motor solver asserts on the NaN (`f32::clamp`, in
  release builds too) before `RapierBackend`'s own finiteness check could run. In the daemon
  that panic would have ended the session's processing thread. The backend now turns the panic
  into the `NotFinite` error the check names, and refuses the env until `reset` or
  `set_state` rebuilds it. `a_step_that_goes_non_finite_is_an_error_and_not_a_panic` drives it
  with a NaN wrench, and panics at the same assertion without the fix.

The reference is grounded once, on its first frame, and that offset is kept, so a jump stays a
jump. A frame reads itself and the one before it, so alignment is causal; `mocap-daemon`'s
`physics_alignment_is_causal` holds it to the same gate as the other stages.

### Posed fingers (`PHY-13`)

**One second of motion now aligns on `RapierBackend` in 0.79 s, where it took 4.08 s.** The
fingers were the cost. `RapierConfig::posed_fingers`, on by default, hangs each of the 30
phalanges from its parent on a **fixed** joint whose frame is set every step to the action's
target for it, so they leave the multibody's degrees of freedom while keeping their links and
colliders. Assembling the articulated inertia grows much faster than linearly in the degrees of
freedom, so removing 90 of 159 cut a step five-fold. Release build, one core of a Ryzen 7 7700X:

| | Degrees of freedom | Per 240 Hz step | One second of alignment |
| --- | --- | --- | --- |
| Articulated fingers | 159 | 17.06 ms | 4.08 s |
| **Posed fingers** | **69** | **3.27 ms** | **0.79 s** |
| Posed, one internal PGS pass instead of four | 69 | — | 0.78 s |

The four PGS passes stay: they cost 3 % and keep the toe inside its limits (`PHY-11`).

**Nothing the crate measures moved, except drop-settle.** Every alignment figure above is
identical to four digits with the fingers posed: the unaided fall at step 638, standing assist
0.0346 W at 2.2 mm and 0.088 rad, the float's 1.000 W, the sunk take's 2.73 mm, the slide's
0.646 W at 3.84 cm. Repeat runs still agree to 0.0 m and 6.905e-4 rad. Drop-settle moved from
2.13 mm to **2.275 mm**, against the 5 mm allowed.

**It is the hand [`DEC-38`](../../docs/adr/dec-38-hand-control.md) decided on**, not a
shortcut around it: fingers driven by the retargeted pose rather than a policy, and simulated so
the hands collide and bear load. A posed phalanx keeps its collider, so a knuckle still rests on
the floor ([`DEC-12`](../../docs/adr/dec-12-contact-slots.md)) and its load goes into the hand. It
gives up only the finger's own compliance, which was the armature's anyway. It also settles the
residual `DEC-38` left open: a fixed joint is solved exactly, so a retargeted target and a contact
can no longer pull a phalanx two ways. `posed_fingers: false` restores the articulated hand.

`posed_fingers_leave_the_multibody_and_keep_their_colliders` asserts 69 against 159 and a
collider on all 30 phalanges. `a_posed_finger_takes_its_target_on_the_step` asserts every finger
on its target after one step; articulated, the thumb is still 0.578 rad short.
`align`'s `one_second_of_alignment_takes_under_a_second_on_a_solver` is the criterion itself: a
wall-clock test, ignored by default and refused outside a release build, at 0.80 s.

**This is a measurement on one machine, not a Live verdict.**
[`DEC-11`](../../docs/adr/dec-11-reference-machine.md) names no reference machine, so whether
0.79 s of one core per second of motion per performer fits Live's 20 % CPU budget stays
undecided.

## Simulation backends
All simulation sits behind a `PhysicsBackend` trait: `reset`, `step(actions) → state`, `set_state`, `contacts`, batched where supported. The trait is object safe, so a backend can be chosen at run time.

**A backend also declares whether a fall is reachable in it** (`PHY-9`, `RL-11`). `fall_reachability` returns `FallReachability::Reachable` or `Unreachable(&'static str)`, and it is a statement about the *simulator*: a backend with no constraint solver and no free-base rotation cannot produce the state `metrics::fallen` looks for however badly a policy behaves, so a fraction of frames the body was down is a property of the backend rather than a measurement of the policy, and a zero in a report is indistinguishable from a good result (D9). `KinematicBackend` answers `Unreachable(KINEMATIC_CANNOT_FALL)`, whose text is the two properties its own tests establish — the body is lifted out of the plane rather than sinking into it, and the free base is never rotated — carried verbatim into whatever would otherwise have printed a rate. `this_backend_declares_that_a_fall_is_unreachable_in_it` asserts it, and starts failing the day either property stops being true.

**The default is `Unreachable`**, with `UNDECLARED_FALL_REACHABILITY` as the reason, and that is the whole point of putting the declaration here. `Reachable` would turn a backend's silence into a fall rate of zero — the structural zero `RL-8` exists to remove — while an undeclared backend now reports the *absence* of a number until somebody answers for it; a backend that can fall says so in one line. `a_backend_that_declares_nothing_says_a_fall_is_unreachable` asserts the default on a backend that implements nothing else, and `mocap-rl`'s `a_backend_that_declares_nothing_about_falls_is_evaluated_and_reports_no_rate` asserts that such a backend runs through the whole evaluation harness and comes out `NotMeasurable`. The declaration used to be a **local** `FallCapable` trait in `mocap-rl` with one implementation, so a backend written elsewhere could reach a consumer that had never been told whether falls happen in it; that trait is deleted, not kept in parallel, and `FallReachability` and `KINEMATIC_CANNOT_FALL` are this crate's. What is left of the pair is the answer only `PHY-4` can give: `Reachable`.
1. **Rapier backend (landed, behind the `rapier` feature)**: reduced-coordinate multibody, CPU, deterministic to a stated tolerance. The reference implementation, and the first backend here that answers `FallReachability::Reachable` (`PHY-9`, below). `RapierBackend` in `src/rapier.rs` implements all eight trait methods; the feature stays **non-default**, so nothing in CI's default run depends on it and `mocap-physics` is still dependency-free by default. [`DEC-23`](../../docs/adr/dec-23-dependency-policy.md) unblocked it by finding that the "no-new-dependencies rule" it was held up by had been written down nowhere; the earlier claim that `rapier3d` was *unreachable* was false and is withdrawn — `cargo add --dry-run` resolves `rapier3d v0.36.1`, and only crates.io's *web* API 403s an unknown user agent while `index.crates.io` answers.
    **Multibody was used; the impulse-joint fallback was not taken**, and the reason it was held in reserve turned out not to hold — Rapier's motor support on multibody joints is not thinner than on impulse joints, because `MultibodyJoint::velocity_constraints` builds motor constraints from `motor_axes` through the same `unit_joint_motor_constraint`. So the backend has the articulated-body inertia `KinematicBackend` lacks.
    What its tests establish, under `#[cfg(feature = "rapier")]` — 7 tests, and with the 3 below that re-measure the metrics the crate went from 101 to **111** with the feature on (**128** since `PHY-12`'s aligner tests and `PHY-13`'s finger tests): settled lowest point within **2.275 mm** of `KinematicBackend`'s against the 5 mm allowed (0.767 mm before `PHY-11`'s heel, 2.121 mm before `PHY-13` posed the fingers; the body lands heels-and-forefoot and settles that far into the contact softness); kinetic energy drifting under **1 %** over 240 steps with gravity, joint damping and actuation off; the rig's own `hard` predicate never violated; repeat runs agreeing to **0.0 m** in the root translation — bit-identical — and **6.905e-4 rad** in every joint rotation over 240 steps, against asserted tolerances of 1e-6 and 1e-3; a state written in coming back out with its velocities; and a misshaped action batch refused.
    **The relaxed determinism was necessary, not merely permissive.** [`DEC-24`](../../docs/adr/dec-24-rapier-backend.md) relaxed bit-identity to permit Rapier's `parallel` feature — but `parallel` is *not* enabled and repeats diverge anyway, because floating-point reduction order in the island solver is enough on its own. At bit-identity this backend could not have met the criterion at any feature set. `KinematicBackend` keeps the stricter guarantee, and the asymmetry is forced rather than chosen.
    **Three model choices were needed that the decision did not anticipate**, each argued from a measurement rather than picked: **armature** of 1e-4 kg m² per joint degree of freedom, because this body's principal moments span a factor of **1.3 million** — a distal phalanx's 4.058e-8 against a thigh's 5.194e-2 — and f32 cannot invert an augmented mass matrix with that spread; without it the drop test reached a root height of **2.03e16 m within 25 steps**, in free fall, with no contact involved. At that value the armature dominates the distal links, so **articulated finger dynamics are the armature's rather than the phalanx's**, which is consistent with [`DEC-38`](../../docs/adr/dec-38-hand-control.md) giving the policy no control of them; since `PHY-13` the fingers are posed by default and have no dynamics of their own. **Joint motors in place of torques this crate applies**, because `pd_torque`'s law applied as a torque integrates its damping explicitly and needs `kd·dt/I < 2`, which for a phalanx is about **21** — Rapier solves a motor's spring-damper implicitly and is stable at any gain, so the motors are driven from the same per-group `kp`/`kd`/`torque_limit`. And **self-contacts disabled**, which follows from [`DEC-2`](../../docs/adr/dec-02-self-penetration-gate.md) rather than being new: `RIG-8` measured 63 of 1326 link pairs overlapping in the rest pose, resolving them threw the body 10 m upward on the first frames, and `self_penetration` compares poses rather than constraining them — `KinematicBackend` has no self-collision either, so the oracle agrees.
    **The metrics have been re-measured against it, and the first thing the solver found was D13.** Most published
figures are functions of `(Body, BodyState)` — penetration depth, self-penetration, limit excess,
the support-polygon margin — so a solver cannot move them except by moving the state, and
`the_pose_space_metrics_do_not_depend_on_the_backend` pins it: one state written into both
backends reads the same through each. The trajectory claims are the backend's own. Dropped in the
rest pose with rest targets, `KinematicBackend` settled on its feet with zero tilt, skate and
drift and `RapierBackend` toppled backwards onto its pelvis — the left column's zeros were never
physics but **D9**, the stand-in being unable to sink, tilt, skate or fall. The toppling was first
read as "the body cannot stand", with a balance drop proposed as the acceptance test for the fix;
[`DEC-41`](../../docs/adr/dec-41-physics-refines-motion.md) records why that was wrong — the
simulation refines a reference and is never run without one — and the defect underneath: a
support polygon beginning 78 mm forward of the ankle with the centre of mass 70.8 mm behind its
rear edge, because the foot box tilts 32° nose-down and **nothing touched the ground where the
rig's heel marker is**. That is `PHY-11`, above. Two figures are kept as evidence about the
solver: the solved normal forces sum to **710.87 N against a weight of 716.13 N** one second into
a grounded rest pose, which on a backend that solves for them is an independent check rather
than, as in `KinematicBackend`, a division of the weight among its contacts; and the solver
reports the planted heel as a load-bearing contact behind each ankle, which is the acceptance
`PHY-11` asked for.

    **The joint mapping remains the deepest approximation, and it is spot-checked rather than bounded.** The rig's `hard` limits are a cone-plus-twist projection in quaternion space ([`DEC-4`](../../docs/adr/dec-04-limits-projection.md)) while Rapier offers per-axis ranges, which is a box and a *superset* of the cone: the solver may therefore permit a pose the cone forbids. The limits test shows this does not happen on a drop-and-settle trajectory where the motors hold the pose near rest; it does not show that it cannot happen under an adversarial action sequence, which is exactly what a trained policy would supply. **State is written by rebuilding the world**, not by posing the bodies: a multibody's pose is its generalized coordinates and `MultibodyLink::local_to_world` is private, so `reset` and `set_state` rebuild 53 bodies, their colliders and 52 joints. Exact, paid only at episode boundaries, and the first thing to optimise if RL reset rates make it matter.
2. **Kinematic backend (landed, CI)**: no dependencies, deterministic, the backend CI and the metrics tests run against, the oracle the Rapier backend is to be validated against, and the one backend that declares a fall **unreachable** in it (`PHY-9`, above). Ballistic root under gravity, a first-order PD law on the joints (the saturated actuator torque read as a commanded angular velocity against its own damping, so a joint relaxes onto its target with time constant `kd / kp`), hard-limit clamping, and inelastic ground contact by lifting the body out of the plane, by exactly `grounding::ground_offset_world` when that offset is a lift. It has **no articulated-body inertia and no constraint solver**: joints do not react on their parents, limb mass does not move the root, contact forces are not solved (the reported force is each contact's share of the body weight) and nothing is conserved. It is a behavioural stand-in, not physics, and no claim about dynamics may rest on it. What its tests do establish: free fall follows ½gt² to 1e-3 over 1 s at dt = 1/240, a settled body neither penetrates by more than 1 mm nor drifts by more than 1 mm over 2 s and settles on its feet or toes rather than on a hip — **which is now known to be an artefact**: the same drop under `RapierBackend` topples backwards onto the pelvis, because the rest pose's centre of mass is 70.8 mm outside its support polygon (**D13**). The test is still true of this backend; it is just not a fact about the body, a target equal to the current rotation moves no joint at all, two runs are bit-identical, and stepping never injects energy with gravity and damping off.
3. **GPU-parallel backend (M9)**: custom articulated-body simulator in wgpu compute, thousands of parallel environments, living in the same device as the policy (as in Isaac Gym / Brax). Target: vendor-agnostic. Validated against the Rapier backend on shared scenarios (energy, contact, drop tests). This is the biggest technical risk; it is gated on the Rapier-based pipeline already working end to end.


## Modes
Rapier single-environment on one CPU thread is the Live backend (budget: [modes](../../docs/modes.md)). Transfer may sub-step, re-simulate and run multiple passes. The GPU simulator (M9) is for training scale, not for Live use, since it would compete for the 20 % GPU budget.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `PHY-10` | **The de Leva female column `PHY-5` measured against has not been checked against the paper.** Every figure in *Scaling the male table is the answer* is correct arithmetic over a table quoted from recollection, not from de Leva (1996) Table 4. Three in-repo checks stand in for the paper — the male column of the same source reproduces `data/body.toml` exactly (~40 figures), `Subject::default` is that table's male sample mean, and the female fractions sum to 1 within 9e-5 — which support the layout and column order, not the values. The trunk rows are the least certain and they carry the largest per-segment figures (pelvis +71.8 %, spine +41.7 %). | The female rows in `body`'s `de_leva_female` fixture are checked against the paper, and `PHY-5`'s recorded figures either reproduce or are corrected in place. The decision itself is unlikely to move: the whole-body figures are insensitive to the uncertain rows, so this verifies a cost, not an answer. | the paper | P4 |
| `PHY-9` | **A backend now answers that a fall is reachable, and no policy has yet been trained on it.** The first half of this item landed with `PHY-4`: `RapierBackend` answers `FallReachability::Reachable`, asserted by `this_backend_declares_that_a_fall_is_reachable_in_it`, so `a_backend_that_cannot_fall_reports_no_fall_rate_rather_than_a_zero` is already a statement about `KinematicBackend` alone rather than about this workspace. What is missing is the other half: `Evaluation::fall_rate` has still never come back `Measured` from a solver, because no policy has been run on this backend — the `Reachable` arm is exercised only by `mocap-rl`'s kinematic replay, where the state *is* the clip. Recorded in `mocap-rl` as `RL-11`. | A saturated policy on `RapierBackend` reports a `Measured` fall rate. | a trained policy (`RL-11`) | P4 |
| `PHY-6` | **Collision shapes fitted to the character mesh** rather than to bone length, which bears directly on D2 and would supersede the foot and toe extents `PHY-1` fitted by hand. | Deferred until the retargeter has meshes to fit against; the bone-length derivation stays the default and its error against a fitted shape is measured once there is one. | corpus / meshes | P4 |

## Open questions
- Can Rapier's multibody solver run fast and stable enough for useful RL at CPU scale, or should the GPU sim start earlier? **Half answered.** *Stable*: yes, but only with the three model choices `PHY-4` had to make — armature, motors instead of applied torques, and self-contacts off — and without any of them it is not stable at all. *Fast*: **measured** — 3.27 ms per 240 Hz step on the canonical body in a release build, one core, with the fingers posed (`PHY-13`; 17 ms articulated). Alignment runs a second of motion in 0.79 s. For RL that is roughly 300 environment-steps a second per core, which is the number the GPU-sim question should be weighed against. `parallel` is not enabled, and `set_state`/`reset` rebuild the world rather than writing a pose, which is exact but is the obvious cost if reset rates are high. [`DEC-24`](../../docs/adr/dec-24-rapier-backend.md)'s relaxation of bit-identity is what would let `parallel` be measured; it has not been.
- ~~How are the hands simulated: RL, optimisation per frame, or kinematic with limits?~~ — **decided**: [`DEC-38`](../../docs/adr/dec-38-hand-control.md) keeps the phalanx links simulated so hands collide and bear load, and drives their targets from the retargeted pose rather than from the policy. The premise this row rested on was right and is what narrowed it: every phalanx already has its own link and actuator, so the links were never in question, only what commands them. `middle_3_l/r` are contact slots ([`DEC-12`](../../docs/adr/dec-12-contact-slots.md)) because a crawl rests on the knuckles, so making the hands kinematic outright would have moved `OBS_SCHEMA` again. Residual: a weight-bearing joint driven kinematically can fight the solver, and nothing reconciles the retargeted target with the contact force.
- Should the collision shapes be fitted to the character mesh rather than to bone length, once the retargeter exists?
