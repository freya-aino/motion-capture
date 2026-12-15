# mocap-style

Status: procedural layer implemented, unvalidated · Owner: freya · Last revised: 2026-12-07

## Pipeline
```
Perception Stream ─▶ cleanup/Motion Intent ─▶ STYLE(s, text, camera) ─▶ RL policy + Physical Body
                                                                         │ Body State
                                                      Retarget Rig ◀─────┘
                                                      + deformation channel (squash/stretch)
```
The style layer sits on the **input side** of the physics policy. The policy is a deep model; its inputs can be altered before they reach it, which is what makes the temperature controllable without modifying the physics.


## Style temperature
Scalar `s ∈ [0, 1]`.
- `s = 0`: physical realism. The style layer is the identity; the policy is conditioned with `s = 0`; reward is pure tracking + physics. This case MUST be exactly reproducible and is the regression baseline.
- `s = 1`: fully interpreted motion. The style layer applies its maximum transformation; the policy is allowed to deviate from the input in ways that serve the style.
- Intermediate values interpolate **continuously** (no mode switch). Mechanism: `s` scales the strength of the style operators and is also passed as conditioning to the policy so it learns a family of behaviours.

### What the style layer does (Motion Intent transforms)
- **Timing**: ease in/out, hold, anticipation and follow-through (overshoot), time warping around key poses.
- **Pose exaggeration**: amplify deviation from a neutral/average pose per joint group, bounded by limits.
- **Arcs and smoothing**: smooth trajectories along arcs, remove jitter beyond what physics does.
- **Camera-referenced staging**: given a target camera (position, lens), adjust the pose to read clearly from that view: silhouette clarity (separate limbs from torso), keep key features in frame, bias contact points to the view. Implemented as a measured metric plus a bounded search over it (below); the target camera comes from the caller, which today means the name on the style request resolved against the session's calibration (`mocap-daemon`), not yet a camera the client nominates in Blender.
- **Text guidance**: a prompt (e.g. "bouncy, heavy, tired") embedded by a small text encoder into a style latent that conditions the style module and the policy.

### Animation methods and the rig
Style operators that need deformation (squash and stretch, limb stretch, spine curves, smear, overlap) write to the Canonical Rig's **deformation layer** ([mocap-rig](../mocap-rig/SPEC.md)); the operators themselves live in the Motion Intent (timing, exaggeration) or the post-processing step (deformation), never in the physics.

### Implementation options (to evaluate in M7)
1. **Procedural operators** with hand-designed parameters scaled by `s` (cheap, predictable, limited).
2. **Learned style module**: a network that maps (Motion Intent window, camera, text embedding, `s`) → altered Motion Intent window, trained on stylised animation data and/or synthetic exaggerations with a loss that keeps `s = 0` as identity.
3. **Policy-conditioned styles**: train the RL policy with style rewards (e.g. adversarial style prior) conditioned on `s`.
Recommendation: start with 1 to define behaviour and test the plumbing, then add 2; use 3 only if physical feasibility problems appear.

## What is implemented
Option 1, the procedural stack, in full. `Stack::procedural()` is the operator list, applied in
this order:

| Operator | Module | What it does |
| --- | --- | --- |
| `time_warp` | `timing` | Dwells where the motion is already slow, hurries the transitions. |
| `ease` | `timing` | Eases the window in and out. |
| `hold` | `timing` | Dwells on the window's key (centre) pose. |
| `anticipation` | `timing` | Moves against the motion that follows, by sampling before the window. |
| `follow_through` | `timing` | Carries past the end, by sampling beyond the window. |
| `exaggerate` | `exaggerate` | Amplifies each joint's deviation from the window's average pose, per group, clamped to the rig's hard limits. |
| `stage` | `staging` | Swings the four limb roots about the camera's view axis until the pose reads more clearly from it, by coordinate descent on the silhouette metric, clamped to the rig's hard limits. |
| `arcs` | `arcs` | Second-difference smoothing of the rotation series and the root path, solved with the rig's banded Cholesky. |
| `squash` | `deform` | Squash, stretch and smear channels from the body's motion, via the rig's deformation layer. |

Supporting pieces: `staging` (the silhouette metric, below), `params` (the
`StyleParams`/`Window`/`Operator` seam, the `Camera`, and `LATENT_DIMS = 32`, the frozen width of the style latent that other crates size their
observation's style block to), `stack` (the ordered stack and the identity regression) and
`validity` (the `s = 1` guarantee, below).

### Silhouette clarity and camera-referenced staging
`staging::silhouette(rig, pose, camera)` is the metric: a pure function of the pose and the
camera, lower is clearer. It projects the rig into the camera's image plane and sums three
penalties.

**The camera and the projection.** `Camera` is `position`, `target` and a `Lens` of
`focal_length_mm` + `sensor_width_mm`, which is what Blender reports; the metric consumes it as a
horizontal field of view, `2 * atan(sensor_width / 2 / focal_length)`. The view basis is the
forward direction `normalize(target - position)`, right `= world_up x forward` (any perpendicular
for a camera looking straight down) and up `= forward x right`. The projection is a pinhole:
a world point becomes `(x/z, y/z) / tan(fov_h / 2)` in that basis, so the frame is the square
`[-1, 1]^2` — square because `Camera` carries no aspect ratio, and a wider render only ever has
more room sideways than the metric assumes. Points nearer than 1e-3 along the view axis have no
projection: their segment leaves the overlap terms and their feature counts as fully out of frame.

**The three penalties**, each a mean over its own items and each item clamped to `[0, 1]`, summed
with weights 1.0, 0.5 and 1.0 (`Silhouette::cost`):
- `torso_overlap`: the trunk is the 2D capsule from the pelvis' head to the top of the head, with
  radius = half the projected shoulder width, floored at 0.12 of the projected trunk length so
  that an exactly edge-on subject still has a region rather than a line. Each limb segment is
  sampled at `t = 0, 0.5, 1` and scored by how deep it lies inside that region, in radii.
- `limb_overlap`: over the non-adjacent pairs of projected limb segments (parent/child pairs share
  an endpoint, so their distance says nothing), `1 - d / (0.5 * radius)`; 1 when they cross.
- `out_of_frame`: over the head's tail, the two hands and the two toes, how far outside `[-1, 1]`
  the projection falls, 1 for anything behind the camera.

Limb segments are the `Arm`, `Hand`, `Leg` and `Foot` groups. The face carries no bone rotations
and the fingers are below the resolution of a silhouette, so neither is measured.

**Normalisation.** Every distance is divided by `tan(fov_h / 2)` (so the metric is the same for
any lens) and then by the projected torso radius (so it is the same for any subject scale and any
camera distance). Each term is a mean over its items, so the cost does not grow with the rig's
joint count either.

**What it rewards**: limbs clear of the trunk's projected region, limbs clear of each other, and
head, hands and feet inside the frame — silhouette separation, nothing more.

**What it is blind to**, pinned by `the_metric_is_blind_to_subject_size_and_to_depth_order`:
- *Framing and size.* The normalisation by the projected torso radius is exactly what makes the
  metric comparable across scale and lens, and exactly what stops it seeing how much of the frame
  the subject fills. Measured: the hidden-limb pose from 4 m scores 0.15709 and from 40 m —
  a speck in frame — 0.15831, a difference of 0.0012 (0.8%), all of it perspective. There is no
  reward for centring, headroom or filling the frame.
- *Depth order.* The terms are 2D only, so a limb in front of the torso and the same limb behind
  it score the same. Measured: the same pose seen from the front and from directly behind scores
  `torso_overlap` 0.14521 and 0.14386, a difference of 0.0013.
- *Everything that is not a silhouette*: pose appeal, line of action, facing, foreshortening, the
  face, the fingers, contact points, and self-intersection that does not change the outline.
- *A subject the camera cannot see.* If the pelvis or the top of the head is behind the near
  plane the metric returns all zeros, i.e. it reports *no overlap* rather than *no clarity*.

**The optimiser.** `Stage` is coordinate descent over four offsets — `upper_arm_l`,
`upper_arm_r`, `thigh_l`, `thigh_r`, the limb roots, because swinging a limb root is what moves a
whole limb out of the trunk — each about the camera's view axis, which is the axis that moves a
limb across the image rather than along the view ray. The offset is mapped into the joint's own
rotation frame (`W_parent * rest_local`) so the swing really happens in the image plane. Two
passes, step 0.35 rad then 0.175 rad, both signs on each joint, a candidate kept only if it lowers
the cost: a fixed 17 cost evaluations per frame and no dependency. The FK result and the
projected segments live in a reused workspace, so the 17 evaluations allocate nothing; the search
takes one pose clone per frame as its scratch, which is less than `arcs` allocates. A third pass at 0.0875 rad changed nothing on
the test case, so it is not spent. Offsets are clamped to the rig's hard limits like
`exaggerate`'s.

**Causal**: the operator reads the current frame's pose and the pass's camera only — no
lookahead, no state carried between frames — so it runs in Live. The per-frame independence can
jitter; `arcs`, which runs after it, is what takes that back out.

**Measured improvement** (`staging_improves_the_metric_on_a_hidden_limb`): on a hand-built pose
whose left arm is adducted until it hangs over the trunk, seen from a camera 4 m in front at chest
height with Blender's default 50 mm lens, the cost falls from 0.15709 to 0.08836 (-44%) and
`torso_overlap` from 0.14521 to 0.08551 (-41%) at `s = 1`.

**What is still not done** of the design bullet above: the metric and the operator cover
silhouette clarity and keeping key features in frame; *biasing contact points to the view* is not
implemented, and the metric does not see contacts at all.

**One seam, and only one.** The camera reaches an operator through `OperatorContext::camera` and
nowhere else: the caller resolves its own camera and builds the context with it
(`with_camera`). `StyleParams` carries no camera — it used to, and nothing ever read it;
`DMN-6` had to work out which of the two seams was live before it could plumb anything, so the
dead one is gone rather than documented.
There was never a caller that could reach it: `StyleParams::from_protocol` left it `None`,
a preset file is the only other way to fill a `StyleParams`, and `mocap-daemon`'s styled stage
builds the context directly. The wire type now has two camera fields of its own — a camera
*name*, resolved against the session `Calibration`, and `Style::view`, the geometry of a client's
own scene camera, which `CORE-6` added and nothing reads yet — and both resolve to the same
place: the caller turns whichever it has into a `Camera` and puts it on the context, preferring
the geometry when both arrive. Filling them in is `mocap-daemon`'s work (its stage is the only
caller that holds a `Style`), not a second field here. The controls now refuse an unknown key, so a preset that writes `camera`
is reported rather than silently ignored. Pinned by
`the_only_path_from_a_camera_to_the_operators_is_the_operator_context`: with no camera on the
context the staging operator leaves the window bitwise unchanged at `s = 1`, with one it stages,
and a preset cannot supply one behind the context's back.

### The identity at `s = 0`
There is **no `s == 0` bypass** anywhere in the crate, and there must not be one: it would turn
the guarantee into a one-line lie that hides a broken operator. Instead every operator computes
its full-strength offset, multiplies it by `s` — so the offset is bitwise zero at `s = 0` — and
skips the write when the offset is zero. An operator that writes nothing also clamps nothing,
which is what keeps the identity exact for a pose the rig's limits do not contain. The timing
operators are the same rule read per joint rather than per pose: their write is a whole resampled
pose, so `resample` clamps the rotations the warp actually moved and leaves the rest bitwise
alone, and at `s = 0` the warp is the identity function so it moves none of them.

The regression asserts bitwise equality (`PoseFrame: PartialEq`) for **every subset** of the
stack over generated windows, both well-behaved and out-of-limit, plus a cross-check that the
shipped path and the bypass agree byte for byte. It supplies a camera, because `stage` without
one does nothing and would pass the regression by abstaining.

### The guarantee at `s = 1`
**Decided: (c)** — the underlying simulated body is always valid and only the deformation and the
pre-processing depart from it. (The options were (a) nothing, (b) foot contacts plausible and no
interpenetration, (c) this one.) It keeps the physical body trustworthy and isolates stylisation
to defined places, and it is now asserted rather than stated.

**The test.** `validity::check(rig, operator, before, after)` is the body's validity checks over
one operator's input and output; `every_operator_keeps_the_body_valid_at_full_temperature` applies
the stack **one operator at a time** over generated windows — well-behaved and out-of-limit, feet
planted — and runs the check after each, against the window that operator was handed. A failure
therefore names the operator that wrote it (`Violation::operator`), which the stack as a whole
could not. `the_body_stays_valid_across_the_temperature_grid` repeats it over `s` from 0 to 1 in
steps of 0.1, because an intermediate temperature is what a user actually ships.

**What it asserts**, and nothing more:
- **Hard limits.** No joint rotation is further outside its hard limits than it was on the way in.
  For an input the limits contain — the usual case — that reads as "every styled pose is inside
  the rig's hard limits". It is phrased as "no worse" because the style layer is handed cleanup's
  output and may be handed a pose the limits do not contain, and an operator that leaves such a
  joint exactly where it found it has broken nothing. The tolerance is the rig's own
  (`Limits::contains`), not a number copied here.
- **Bone lengths.** Every bone under plain FK is the length the rig says it is, to within
  `validity::BONE_TOLERANCE` (1e-5 m; the measured worst over the full stack at `s = 1` is
  1.5e-7 m). This one is a **tripwire, not a risk**: plain FK places a child's head at
  `head_p + W_p * rest_offset`, so no pose can change the distance, and the check can only fail
  if an operator starts writing the deformation layer into the rotations the physics reads —
  which is exactly what (c) forbids. The departure that *is* allowed is measured separately by
  `only_the_deformation_layer_departs_from_the_bone_lengths`: on a window whose root rises at
  4 m/s, the spine read through the deformation channels is 1.2x the rig's length at `s = 1`
  while plain FK is unchanged. That pair is what makes the first half a statement about *where*
  stylisation lives rather than a statement that nothing happened.
- **Contacts.** The contact records a window carries pass through untouched — effector, position
  and confidence, frame for frame. They are the constraint the policy downstream is asked to
  honour, not a channel for a style operator to edit.

**What changed to make it true.** The timing operators are the only ones that invent a pose no
input frame holds: they interpolate, and at the window's ends they extrapolate. Before this item,
`anticipation` and `follow_through` carried a joint up to **0.205 rad** outside its hard limits
from an in-limit window (`shin_l`, seed 3 of the generated set); the full stack happened to come
back in limits only because `exaggerate`, `stage` and `arcs` all clamp and all run after them,
which is an accident of ordering and not a guarantee. `timing::resample` now clamps the rotations
the warp actually moved, by the same rule the rest of the crate uses — a joint whose rotation
this pass did not change is not re-clamped — so the `s = 0` identity stays bitwise exact for a
pose the limits do not contain, and the guarantee holds per operator rather than per stack.
`the_extrapolating_timing_operators_stay_inside_the_hard_limits` pins that case directly.

**What it cannot reach.** This crate depends on `mocap-core` and `mocap-rig` only
(`tools/check_deps.py`), so "the body is valid" is expressed in the rig's terms. Not asserted
here, and not assertable here:
- **Interpenetration, balance, ground reaction and joint torque.** They need the articulated body
  and its collision shapes, which are `mocap-physics`'. `PHY-4` (no constraint solve at all yet)
  and `PHY-6` (collision shapes fitted to the mesh) are what would have to land before a
  "no interpenetration at `s = 1`" claim could be asserted anywhere.
- **Contacts as geometry.** Only the *records* are asserted, not that the styled pose still
  satisfies them. It does not: over the generated windows at `s = 1` the foot effector drifts a
  **mean 0.31 m and worst 1.66 m** from the point its own contact record locks it to. That is by
  design — the style layer is on the *input* side of the policy, and re-establishing the contact
  is the policy's job — but it means the amount of work `s = 1` hands the physics is unmeasured
  until there is a trained policy. That is the "Plausibility against `s`" row below
  (`mocap-rl`, corpus-, GPU- and solver-gated).
- **Soft limits.** The check uses `hard` only, as every operator does.

**What is still untrue of this whole crate:** *nobody has looked at styled output.* Not one frame
of it has been rendered or reviewed. The silhouette metric is a proxy measured on synthetic,
hand-built poses, not a judgement that the result reads better; plausibility against `s` needs a
trained policy and does not exist; the learned style module (`STY-2`) and the text encoder
(`STY-3`) are unbuilt. Everything asserted above is an internal consistency property of the
procedural stack, and none of it is evidence that the stylisation is any good.

### Where the operators are not exact
- `exaggerate` **saturates at half a turn, deliberately** (`exaggerate::SATURATION`). The
  deviation it amplifies is a shortest-arc rotation vector, which is never longer than `pi`, so
  there is no "more than half a turn" in the input to fold back to: a joint that went the long
  way round is indistinguishable from one that went the short way. Folding back would reverse
  the amplified offset, so more style would read as the *opposite* pose rather than merely as
  less of it; saturating keeps the direction and keeps the result monotone in `s`.
  The gain is applied in full only while the input deviation is at most `pi / (1 + gain * s)`,
  which is the operator's valid input range and is asserted by
  `exaggeration_is_faithful_up_to_the_saturation_angle`. **Boundary measured** on `pelvis` (the
  one canonical joint whose hard limits are unlimited, so the limit projection cannot be mistaken
  for the saturation) at the default arm gain of 0.6 and `s = 1`, where the boundary is
  1.96350 rad (112.5 deg): an input deviation of 1.9630 rad comes out at 1.9630 x 1.6 = 3.1408
  rad, faithful, and 1.9700 rad comes out at 3.14159 rad, saturated. It is not a corner case:
  23 of the canonical rig's 55 joints have hard limits wide enough to reach the boundary, and
  over random in-limit pose pairs the saturation binds before the gain does on 4.1% of the joints
  that carry a gain (423 of 10400). `exaggeration_saturates_rather_than_folding_back` pins the
  three properties the clamp is there for, swept over input deviations from 0 to `pi`: the output
  deviation never exceeds half a turn, never shrinks as the input grows, and never points
  opposite to the deviation it amplified.
- `stage`'s cost is not monotone in `s`. The search picks one offset at full strength and the
  pose gets `s` times it, so the staging never reverses direction as `s` rises (asserted by
  `the_staged_offset_never_shrinks_as_the_temperature_rises`), but the metric is non-linear along
  that path, so an intermediate `s` is not guaranteed to score between `s = 0` and `s = 1`. It is
  monotone in intent, not in cost.
- `stage` searches each frame independently, so a window's staging is not temporally smooth on its
  own; the `arcs` pass after it is what it relies on.
- `arcs` measures each joint's rotation series against the window's first frame, so it assumes
  no joint turns more than half a turn across a window.
- `resample` treats a sample within 1e-4 of a frame as *being* that frame. That is 1.7
  microseconds at 60 Hz, far below anything an operator means to express, and it is what stops
  the rounding in `u * (n - 1)` from knocking an identity warp off its own frame.
- Mirror equivariance of `exaggerate` is asserted against `mirror`'s own numerical error times
  the gain, not as an absolute tolerance: `mirror` round-trips through FK and is itself only good
  to about 1e-3 rad.

## Deferred
Not attempted, with what each one is waiting for:
- **The learned style module** (option 2). Needs stylised training clips, and the question of
  where they come from is still open below.
- **The text encoder.** Licence and size undecided. `StyleParams::latent` and `LATENT_DIMS` are
  the seam it will fill; `latent_or_zero` reads an absent latent as zeros, so the observation
  layout does not depend on the encoder existing. The latent is deliberately **not** a
  `protocol::Style` field: nothing writes it yet, and a wire field would freeze a layout the
  encoder may not honour.
- **Plausibility against `s`.** Needs the RL metrics harness (mocap-rl).

## Evaluation
- Plausibility metrics (mocap-rl) as a function of `s`: expected monotonic degradation, with `s = 0` best.
- Identity test: output at `s = 0` equals the non-styled pipeline output.
- Qualitative review reel and a small user study (rate realism vs appeal across `s` values and prompts).


## Modes
- **Transfer**: any implementation option, including the learned module with full-clip (bidirectional) context and camera-referenced staging with lookahead.
- **Live**: procedural operators only, causal, with at most the declared lookahead; camera-referenced staging (`stage`) uses the current frame's camera and zero lookahead. Must fit the Live budget ([modes](../../docs/modes.md)).

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `STY-2` | **The learned style module** (option 2). | Needs stylised clips, and where they come from is still open. Deferred; the procedural stack stays the baseline and the `s = 0` identity is the contract either way. | corpus | P4 |
| `STY-3` | **The text encoder.** `StyleParams::latent` and `LATENT_DIMS` are the seam; nothing fills them. | **Not "does it help"** — nothing can measure that until `STY-2` has stylised clips. [`DEC-33`](../../docs/adr/dec-33-text-encoder.md) chose a small Apache-2.0 sentence embedding projected to `LATENT_DIMS`, so the criterion is: the seam is filled, the projection produces exactly `LATENT_DIMS` values, the model loads as safetensors ([`DEC-29`](../../docs/adr/dec-29-weight-format.md)), and the licence is recorded. | [`DEC-33`](../../docs/adr/dec-33-text-encoder.md), then `STY-2`'s corpus | P4 |
| — | **Plausibility against `s`.** | The harness is `mocap-rl`'s and exists; the curves need a trained policy. | corpus, GPU, solver | P4 |

## Open questions
- Where does the style module get its training data (hand-keyed stylised clips, existing animation libraries, synthetic)?
- Text encoder choice (small local model; licence and size).
- How is the camera provided in live mode? The operator is causal with zero lookahead, so the
  only question left is how the client's camera transform reaches the daemon's style stage.
