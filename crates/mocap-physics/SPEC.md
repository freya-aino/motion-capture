# mocap-physics

Status: implemented, unvalidated (no dynamics solver) · Owner: freya · Last revised: 2026-12-07

## Physical Body
The Physical Body **is the Canonical Rig** ([mocap-rig](../mocap-rig/SPEC.md)) plus physical properties (mass, inertia, collision shapes, actuators), so its bones and joints map one-to-one onto Canonical Motion and no mapping step sits between the IK-replicated target and the policy. The face is excluded. The rig's system bones are not simulated: `com` is read from the body state, and `root` follows the pelvis ground projection.
- Articulated tree of rigid links (pelvis root, spine, neck/head, arms, legs, and **five-digit hands**: palm plus three phalanges per finger and thumb; the face is not simulated).
- Per link: mass, inertia, collision shapes. Derived from body proportions using anthropometric tables (De Leva-style segment ratios) scaled by subject height/mass, so the body can be matched to the performer or character.
- Per joint: type (spherical/revolute), limits (soft/hard), actuator model: PD controller with target angle output by the policy (default), torque limits, optional damping. Muscle models are out of scope.
- Described in a data file (TOML/RON), not hardcoded, so alternate bodies can be loaded.
- Hands (roadmap 0.7): constrained articulated finger chains attached to the wrist; decision on RL vs per-frame optimisation deferred. Face: **kinematic** (decided): blendshape weights from the Perception Stream pass through a smooth, limit-aware solver (temporal filtering, per-shape ranges, mutually exclusive shapes), no rigid-body simulation.

## What landed
The crate now holds the body description, the built body, the state and action types, the backend seam, the actuator, the metrics and one working backend.

- `data/body.toml` + `desc`: the body as data, never hardcoded. De Leva (1996) mass fractions, centre-of-mass ratios and radii of gyration per segment, plus the per-group PD actuators. Every non-face, non-optional canonical bone is covered by exactly one segment; the fractions sum to 1. A segment may weld several bones into one link (the first bone is the link's joint), which is how an alternate body can fuse the fingers into the palm.
- `body`: `Body::build(rig, desc, subject)` rescales the rig to the subject's height, normalises link masses to the subject's mass, and derives each link's centre of mass, inertia (parallel axis over welded bones) and collision shape. `desc_hash` covers the description, the subject and the rig, so an RL checkpoint can record the body it was trained on. `Body::centre_of_mass` agrees with `mocap_rig::kinematics::centre_of_mass` to **2.4 cm** over the shared invariant sample set; the residue is real, since that marker uses bone midpoints and a coarser table, and it is what ties this crate's numbers to the rig's without duplicating them.
- `state`: `BodyState` is a pose plus velocities and a clock, converting to and from a pose by copying. An `Action` is one `(swing x, swing z, twist)` triple per actuated joint normalised to `[-1, 1]` of the joint's **hard** limit, which makes the action space a bounded box and a target outside the limits unrepresentable. `±1` is the furthest **attainable** coordinate in that direction, not the raw bound — the two differ at the shoulders, and `PHY-8` below is why.
- `actuator`: `pd_torque` is `kp * error - kd * velocity` saturated at the torque limit, the error being the shortest-arc rotation vector of `target * current^-1`.
- `grounding`: **the** definition of *grounded*, for the whole workspace (DEC-1, `PHY-1`). A body stands on its collision shapes, not on its skeleton, so grounded means **sphere-grounded**: `ground_offset(body, pose, ground_y) -> f32` is the translation along +Y that puts the lowest point of the lowest collision shape exactly on the plane, and `ground(body, pose, ground_y)` applies it and returns what it applied. `ground_offset_world` (for a `WorldPose`) is the primitive and `ground_offset_state` the `BodyState` form. `metrics::penetration_depth` is now that offset clamped at zero — a pose penetrates the ground by exactly as much as grounding it would have to lift it — and `KinematicBackend::resolve_ground` lifts by the same number, so the metric, the backend and both consumers read one function. No consumer may carry its own: `mocap-rl` carried two (`clips::ground` on the rig's lowest joint, `clips::ground_to_body` on the spheres) and they are deleted; `mocap-retarget` never had one and now asserts that its three fixture bodies ground to exactly the offset this function returns.
- `metrics`: foot skate, ground penetration depth, self-penetration, signed support-polygon margin, fall detection, plus centre of pressure, root tilt and limit excess. These are the terms the RL reward and the retargeter's quality gate will be written in, so they live here rather than in either consumer. `self_penetration` is the body against itself over the same `Shape::contact_spheres` stand-ins `penetration_depth` measures the ground with, so the two numbers are commensurable; `collidable_pairs` decides which link pairs it measures by excluding the pairs that already overlap in the rest pose, which is what makes the rest pose read zero (adjacency is not the criterion: 42 of the 51 parent/child pairs overlap at rest and are excluded, 9 do not and stay measurable). Measured maximum over an in-limit random sweep (200 poses, each joint within 30 % of its hard limit): **0.13422 m**, all of it the two sides' thigh and shin capsules. That is a measurement, not a bound — the sweep is a test, so the figure moves by failing — and `RIG-8` measured how much of a sample it is: over the **whole** hard box the same measure reads **0.17220 m**, carried by `upper_chest x thigh_r` rather than by the legs. `PHY-2` settled what produces the leg figure (the hips' ±45° adduction limit, not the collision shapes, which stay); `RIG-8` settled that **no limit box removes it** and that `self_penetration` is a **comparative** measure — "no worse than" is a property it carries, "below *x*" is not. `RET-6` has since deleted `mocap-retarget`'s local copy; measured on the same derived body the two read **bit-identically** (difference 0e0 over 205 measurements), so the 1.5e-8 residue recorded above came from the two crates *building* the body differently, not from the metric.13576 m against the 0.136 m it records, over 1263 collidable pairs.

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
`grounding::ground_offset`.

What this does **not** fix: D2. A legal in-limit pose still reads 0.134 m of self-penetration
in the legs, and nothing here is a dynamics result. `PHY-2`, below, settled which half of D2 is
wrong and it is not the shapes; `RIG-8` then settled that neither half can be fixed, so the
absolute penetration gate `mocap-retarget`'s stage 6 could have asserted (`RET-2`) is **closed
as unreachable** rather than blocked.

### D2 is a rig-limits question, not a shapes question (`PHY-2`)

DEC-2 recommended shrinking the thigh and shin capsule radii until the in-limit sweep read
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

## Simulation backends
All simulation sits behind a `PhysicsBackend` trait: `reset`, `step(actions) → state`, `set_state`, `contacts`, batched where supported. The trait is object safe, so a backend can be chosen at run time.
1. **Rapier backend (M4)**: multibody joints, CPU, deterministic. Used for the reference implementation, tests, the Blender preview and early RL (small scale). **Blocked, not written.** `rapier3d` cannot be fetched in this environment (crates.io returns HTTP 403), and a feature that referenced a dependency the workspace does not have would break the build for the next person. The non-default `rapier` feature is declared and carries no code; when the dependency can be fetched, the backend goes behind it and must pass, under `#[cfg(feature = "rapier")]`: drop-settle height agreeing with `KinematicBackend` within 5 mm, energy conserved within 1 % with gravity off, joint limits never exceeded, and bit-identical repeat runs.
2. **Kinematic backend (landed, CI)**: no dependencies, deterministic, the backend CI and the metrics tests run against, and the oracle the Rapier backend is to be validated against. Ballistic root under gravity, a first-order PD law on the joints (the saturated actuator torque read as a commanded angular velocity against its own damping, so a joint relaxes onto its target with time constant `kd / kp`), hard-limit clamping, and inelastic ground contact by lifting the body out of the plane, by exactly `grounding::ground_offset_world` when that offset is a lift. It has **no articulated-body inertia and no constraint solver**: joints do not react on their parents, limb mass does not move the root, contact forces are not solved (the reported force is each contact's share of the body weight) and nothing is conserved. It is a behavioural stand-in, not physics, and no claim about dynamics may rest on it. What its tests do establish: free fall follows ½gt² to 1e-3 over 1 s at dt = 1/240, a settled body neither penetrates by more than 1 mm nor drifts by more than 1 mm over 2 s and settles on its feet or toes rather than on a hip, a target equal to the current rotation moves no joint at all, two runs are bit-identical, and stepping never injects energy with gravity and damping off.
3. **GPU-parallel backend (M9)**: custom articulated-body simulator in wgpu compute, thousands of parallel environments, living in the same device as the policy (as in Isaac Gym / Brax). Target: vendor-agnostic. Validated against the Rapier backend on shared scenarios (energy, contact, drop tests). This is the biggest technical risk; it is gated on the Rapier-based pipeline already working end to end.


## Modes
Rapier single-environment on one CPU thread is the Live backend (budget: [modes](../../docs/modes.md)). Transfer may sub-step, re-simulate and run multiple passes. The GPU simulator (M9) is for training scale, not for Live use, since it would compete for the 20 % GPU budget.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `PHY-9` | **`PhysicsBackend` does not declare whether a fall is reachable.** `RL-8` made `Evaluation::fall_rate` a `FallRate::{Measured, NotMeasurable}` whose `Default` is *not* `Measured(0.0)`, so a structural zero can no longer be read as a result — but the declaration lives in a **local** `FallCapable` trait in `mocap-rl`, implemented for `KinematicBackend` only, because this trait is not that crate's to change. Recorded there as `RL-11`. | `PhysicsBackend` carries the reachability; `KinematicBackend` answers no and the Rapier backend answers yes; `mocap_rl::metrics::FallCapable` is **deleted** rather than kept in parallel. | `RL-8`, `PHY-4` | P4 |
| `PHY-4` | **The Rapier backend.** The `rapier` feature is declared and empty because `rapier3d` returns HTTP 403, so there is no articulated-body inertia, no constraint solve and no solved contact force. | Under `#[cfg(feature = "rapier")]`: drop-settle height agrees with `KinematicBackend` within 5 mm, energy is conserved within 1 % with gravity off, joint limits are never exceeded, repeat runs are bit-identical. A documented vendoring path (mirror, git or vendor directory) means arrival is one command, not a port. | solver | P4 |
| `PHY-5` | **A second shipped body.** The de Leva table is an adult-male average; whether matching a performer needs the female table or only height-and-mass scaling is undecided. | Either a second body description ships with the same coverage tests, or the scaling-only answer is recorded with the error it costs. | — | P4 |
| `PHY-6` | **Collision shapes fitted to the character mesh** rather than to bone length, which bears directly on D2 and would supersede the foot and toe extents `PHY-1` fitted by hand. | Deferred until the retargeter has meshes to fit against; the bone-length derivation stays the default and its error against a fitted shape is measured once there is one. | corpus / meshes | P4 |

## Open questions
- Can Rapier's multibody solver run fast and stable enough for useful RL at CPU scale, or should the GPU sim start earlier? Unanswerable until the dependency can be fetched.
- How are the hands simulated: RL, optimisation per frame, or kinematic with limits? The description already gives every phalanx its own link and actuator, so either choice fits without a schema change.
- The de Leva table is an adult male average. Does matching a performer need the female table as a second shipped body, or is scaling by height and mass enough?
- Should the collision shapes be fitted to the character mesh rather than to bone length, once the retargeter exists?
