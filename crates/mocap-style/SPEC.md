# mocap-style

Status: procedural layer implemented, unvalidated · Owner: freya · Last revised: 2026-12-05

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
- **Camera-referenced staging**: given a target camera (position, lens), adjust the pose to read clearly from that view: silhouette clarity (separate limbs from torso), keep key features in frame, bias contact points to the view. Requires an optimisation or learned module taking camera parameters. The target camera comes from the client (Blender active/selected camera).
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
| `arcs` | `arcs` | Second-difference smoothing of the rotation series and the root path, solved with the rig's banded Cholesky. |
| `squash` | `deform` | Squash, stretch and smear channels from the body's motion, via the rig's deformation layer. |

Supporting pieces: `params` (the `StyleParams`/`Window`/`Operator` seam, the `Camera`, and
`LATENT_DIMS = 32`, the frozen width of the style latent that other crates size their
observation's style block to) and `stack` (the ordered stack and the identity regression).

### The identity at `s = 0`
There is **no `s == 0` bypass** anywhere in the crate, and there must not be one: it would turn
the guarantee into a one-line lie that hides a broken operator. Instead every operator computes
its full-strength offset, multiplies it by `s` — so the offset is bitwise zero at `s = 0` — and
skips the write when the offset is zero. An operator that writes nothing also clamps nothing,
which is what keeps the identity exact for a pose the rig's limits do not contain.

The regression asserts bitwise equality (`PoseFrame: PartialEq`) for **every subset** of the
stack over generated windows, both well-behaved and out-of-limit, plus a cross-check that the
shipped path and the bypass agree byte for byte.

### Where the operators are not exact
- `exaggerate` saturates at half a turn rather than folding back round: past `pi` the shortest
  arc starts shrinking again, which would make more style read as less.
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
- **Camera-referenced staging.** Needs a silhouette-clarity metric and an optimiser over it.
  `Camera` (position, target, lens) is carried through `OperatorContext` so an operator can
  measure the pose in view space when that lands; nothing reads it yet.
- **The learned style module** (option 2). Needs stylised training clips, and the question of
  where they come from is still open below.
- **The text encoder.** Licence and size undecided. `StyleParams::latent` and `LATENT_DIMS` are
  the seam it will fill; `latent_or_zero` reads an absent latent as zeros, so the observation
  layout does not depend on the encoder existing. The latent is deliberately **not** a
  `protocol::Style` field: nothing writes it yet, and a wire field would freeze a layout the
  encoder may not honour.
- **Plausibility against `s`.** Needs the RL metrics harness (mocap-rl).


### Guarantees to be decided
What stays physically valid at `s = 1`? Options: (a) nothing, (b) foot contacts remain plausible and no interpenetration, (c) the underlying simulated body is always valid and only the deformation/pre-processing departs. Spec direction: **(c)**, as it keeps the physical body trustworthy and isolates stylisation to defined places.

## Evaluation
- Plausibility metrics (mocap-rl) as a function of `s`: expected monotonic degradation, with `s = 0` best.
- Identity test: output at `s = 0` equals the non-styled pipeline output.
- Qualitative review reel and a small user study (rate realism vs appeal across `s` values and prompts).


## Modes
- **Transfer**: any implementation option, including the learned module with full-clip (bidirectional) context and camera-referenced staging with lookahead.
- **Live**: procedural operators only, causal, with at most the declared lookahead; camera-referenced staging uses the current camera and no lookahead (or a small fixed one). Must fit the Live budget ([modes](../../docs/modes.md)).

## Open questions
- Where does the style module get its training data (hand-keyed stylised clips, existing animation libraries, synthetic)?
- Text encoder choice (small local model; licence and size).
- How is the camera provided in live mode, and does camera-referenced staging run causally or with lookahead?
