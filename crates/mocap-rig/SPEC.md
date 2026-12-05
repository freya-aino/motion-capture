# mocap-rig

Status: implemented, unvalidated · Owner: freya · Last revised: 2026-12-05

The **Canonical Rig**: one reference humanoid skeleton, with its IK setup, that is both the **target** for all incoming motion data and the **origin** for retargeting onto any skeleton that meets the same specification. Shared, neutral crate (depends on `mocap-core` only), so extraction and mapper can both use it without breaking the separation rule.

## Role: hub and spoke
```
 Perception Stream ─┐                                        ┌─▶ Blender character (Transfer)
 BVH / other mocap ─┼─▶ retarget-IN ─▶ CANONICAL RIG ─▶ retarget-OUT ┤
 other skeletons  ──┘                 (this crate)                    └─▶ engine character (Live)
```
No pair-wise source→character retargeters. Every skeleton maps to and from the Canonical Rig, so adding a character or a mocap source is one mapping, and physics, style and post-processing only ever see one skeleton.

## Baseline: Blender humanoid + Faceit face
Every character in this system is built on the same baseline: **Blender's bundled humanoid rig (the Rigify human meta-rig, pinned to **Blender LTS 5.2.3**)** for the body and hands, combined with a **Faceit** face rig for expressions. The Canonical Rig is the engine-neutral abstraction of that baseline; the baseline rig is the reference for what a conforming character looks like.
- **No twist or helper bones.** Most game engines do not accept them, so neither the Canonical Rig nor the conformance spec allows them. Only the deform-chain bones in the table below are driven. Meta-rig helper bones (palm, heel, pelvis side, breast and similar) are ignored: left at rest, never keyed, never exported.
- **Chain counts differ, not topology.** The baseline's neck and spine chains may have more segments than the Canonical Rig; the mapping distributes the canonical rotation across the target segments (and folds target segments back on retarget-in). The engine-facing skeleton always has the canonical bone set.
- A **bone-name map** from the pinned baseline version to the Canonical Rig ships in the repo and is verified by a test that loads the baseline and checks every canonical bone resolves.

## Skeleton
Humanoid, **55 deform bones** (plus the system bones below), rest pose the **Rigify human meta-rig pose as loaded** (an A-pose; the arm angle and finger curl are taken from it, not invented), Y-up, metres, `[x,y,z,w]` quaternions (conventions of [mocap-core](../mocap-core/SPEC.md)). The bone set is chosen to map one-to-one onto engine humanoid avatars (e.g. Unity Humanoid) and common retarget tools.

| Group | Bones |
| --- | --- |
| Torso | pelvis (root), spine, chest, upper chest, neck, head |
| Face | left eye, right eye, jaw |
| Arms (×2) | clavicle, upper arm, forearm, hand |
| Hands (×2) | five digits × 3 phalanges (thumb: metacarpal, proximal, distal; others: proximal, intermediate, distal), matching the 21-joint hand topology with the wrist |
| Legs (×2) | thigh, shin, foot, toe |

- **Required** bones are the full set minus *optional* ones: upper chest, toes, eyes, jaw. Target skeletons lacking optional bones are supported (their rotation is folded into the parent, or the channel is dropped).
- **Face expression** is not bones: it is the 52 ARKit shape weights (Faceit baseline) carried as channels on the rig, plus eyes and jaw as bones for gaze and jaw opening.
- **Proportions are parametric**: a proportion profile (height, limb and segment ratios, hand and foot size) instantiates the rig. Default profile is an average adult; a subject profile comes from the extraction calibration segment, a character profile from the target skeleton.
- **Per-joint data**: parent, rest transform, rotation order, swing/twist limits (soft and hard), mirror partner. Mass and inertia are *not* here: the Physical Body ([mocap-physics](../mocap-physics/SPEC.md)) is this rig plus physical properties, so its joints map identically.
- Stored in a rig description file (RON/TOML) with a versioned schema; the default rig ships with the repo.

## System bones
Beyond the deform skeleton the Canonical Rig has **system bones**: non-deforming bones that exist for retargeting, IK, physics and post-processing. They are part of the rig file and the solvers, are never skinned, and are not required on target characters (targets only need the deform bones). They are not "helper bones" in the engine sense: nothing deforms from them and they are not exported, except `root`.

| Bone(s) | Count | Purpose |
| --- | --- | --- |
| `root` | 1 | Ground-projected world root under the pelvis; carries root motion. The only system bone that is exported (engines expect a root) |
| `com` | 1 | Centre of mass marker, for balance terms in physics and for post-process stabilisation |
| `ik_pelvis` | 1 | Pelvis/hips effector |
| `ik_foot.L/R` | 2 | Ankle effector |
| `ik_heel.L/R`, `ik_toe.L/R` | 4 | Heel and ball/toe pivots for foot roll and ground contact points |
| `ik_hand.L/R` | 2 | Wrist effector |
| `ik_pole_elbow.L/R`, `ik_pole_knee.L/R` | 4 | Pole targets for the limb solvers |
| `ik_head` | 1 | Head orientation/position effector |
| `gaze` | 1 | Look-at target for the eyes |
| `ik_tip.<digit>.L/R` | 10 | Fingertip effectors (pinch, grasp, contact) |

27 system bones on top of the 55 deform bones: **82 bones** in the rig; the exported skeleton is the 55 deform bones plus `root`. On the Blender side the effectors map onto the controls of a Rigify-generated rig (its IK controls) instead of being created; the name map covers them and is verified by the same test as the deform bones.

## Deformation layer
The final post-physics refinement applies animation methods (squash and stretch, stretchy limbs, smear, overlap) that rigid bodies cannot produce. The Canonical Rig therefore defines a **deformation layer**: channels, with limits, that a character can implement. It adds no helper or twist bones; it uses only the deform bones' scale and the character's morph targets, because those are what engines accept.

| Channel | Carried as | Used for |
| --- | --- | --- |
| **Axial stretch / squash** per bone group | Bone scale along the bone axis `sa`, perpendicular scale `sp = 1/√sa` (volume preserving), per-bone min/max | Squash and stretch on torso, head, limbs, hands, feet |
| **Limb stretch** | Chain length factor on arm and leg chains, distributed over the segments | IK reach beyond rest length, snap and whip poses |
| **Spine curve** | Bend parameters (forward, lateral) distributed over the spine and neck chain by rotations; no extra bones | C-curves and S-curves, arcs, breathing |
| **Squash pivot** | Pivot choice per application (contact point, pelvis, head), resolved by compensating root/pelvis translation | Keep feet planted while the body squashes |
| **Deformation shapes** | Morph targets on the character: body (torso squash/stretch, head squash/stretch) and face extras (jaw stretch, eye squash, cheek and brow exaggeration) beyond ARKit-52, named in the rig file | Characters that cannot scale bones, or need shape-level control |
| **Smear vector** | A per-frame direction and amount derived from velocity | Smear frames/multiples, implemented character-side (optional) |
| **Overlap offsets** | Spring-damper rotation offsets computed on existing bones | Follow-through, drag, secondary motion on chains such as head, hands, spine |

Channels are bounded and scaled by `s`; all are exactly zero at `s = 0`. The set of channels a character supports is declared in its rig mapping; unsupported channels are ignored. Channels are computed in post-processing ([mocap-retarget](../mocap-retarget/SPEC.md)) from velocity, acceleration, impacts and style operators ([mocap-style](../mocap-style/SPEC.md)).

## Rest pose
The rest pose is the Rigify human meta-rig's default pose exactly as Blender 5.2.3 loads it; the rig file stores those rest transforms, extracted by a tool from the pinned version and checked by a test. Joint limits, the shoulder/clavicle mapping and the rest offsets in retargeting are all defined relative to it, so characters modelled in A-pose (the baseline) need no rest-pose correction, and T-pose characters get a one-time offset at setup.

## Kinematics
Forward kinematics, local/world conversion, pose type (`root translation + local rotations + face weights`), pose interpolation and mirroring. Pure functions, no allocation per call on the hot path, identical results in both modes.

## IK setup
The Canonical Rig carries a complete IK configuration. It is data (in the rig file) plus solvers (in this crate).

**Effectors** are the system bones above (targets in world space, each with a weight and a confidence): `ik_pelvis`, `ik_foot` with `ik_heel`/`ik_toe` pivots, `ik_hand`, `ik_head`, `gaze`, the elbow and knee poles, and the optional fingertips `ik_tip.*`.

**Chains and solvers**
| Chain | Solver | Notes |
| --- | --- | --- |
| Leg, arm (shoulder/hip → ankle/wrist) | Analytic two-bone with pole vector | Exact, constant cost; default in both modes |
| Foot | Heel-ball-toe roll with ground contact pivot | Foot locking, no sliding on contact |
| Spine, neck, head | FABRIK or damped-least-squares with per-joint stiffness distribution | Keeps spine curvature plausible |
| Fingers (each digit) | Per-digit chain with curl coupling between phalanges and tip target | Pinch and grasp via fingertip targets; limits keep joints anatomical |
| Eyes | Look-at aim | From gaze measurement |
| Whole body | Prioritised least-squares, in-crate (Transfer) | Soft constraints: limits, effectors, contacts, bone-length preservation, temporal smoothness over the clip |

Constraints common to all solvers: bone lengths are never changed, joint limits are respected, confidence scales effector weight (low-confidence effectors are followed loosely), contact flags lock effectors to the world.

## Whole-body solver (implemented in this crate)
No external optimisation or linear-algebra dependency: the solver is written in `mocap-rig` on top of `mocap-core` math. It is small by design:
- **Variables**: root translation plus per-joint rotation parameters (exponential map or swing-twist local to each bone's rest frame), fixed size from the rig.
- **Tasks**: effector position/orientation, contacts (locked world targets), joint limits (soft barrier), bone-length preservation, pose prior (stay near FK input), and temporal smoothness. Each task has a priority level and a weight scaled by confidence.
- **Method**: damped least squares (Levenberg-Marquardt style) with analytic Jacobians from FK; priority levels handled by hierarchical null-space projection (strict priorities for limits and contacts, weighted for the rest). Dense normal equations solved by a hand-written Cholesky; sizes are bounded (about 55 bones).
- **Transfer**: windowed over the clip; smoothness couples neighbouring frames, giving a block-banded system solved with a banded Cholesky. Several iterations to convergence.
- **Live**: single frame, warm-started from the previous solution, a fixed small iteration count, no allocation after setup.
- Limb chains short-circuit to the analytic two-bone solver where the full solve is not needed.

## Canonical solve: IK replication
Before physics, incoming motion is **replicated on the Canonical Rig** using the IK setup:
1. Use joint rotations directly where they are present and confident (FK).
2. Drive effectors from measured positions (hands, feet, head, root) and let IK resolve the chains, so bone lengths are constant, limits are respected and noise that violates the skeleton is removed.
3. Detect contacts (foot/ground, optional hand/surface) and emit contact flags and locked effector tracks.
4. Output **Canonical Motion**: root track, local joint rotations, effector tracks, contact flags, face weights, and per-channel confidence. This is the Motion Intent that style and the physics policy consume.

Because effector trajectories and contacts are explicit, the policy's tracking targets and rewards (foot contact, end-effector position) come directly from this representation.

## Modes
- **Transfer**: whole-body prioritised solve with lookahead over the clip, global foot-lock planning, bidirectional smoothing of effector tracks.
- **Live**: analytic limb IK, one-pass spine/finger solvers with warm start from the previous frame, causal contact detection. Per-frame cost targeted at well under 1 ms CPU so it fits the Live budget ([modes](../../docs/modes.md)).

## Verification
- FK/IK round trip: FK pose → effectors → IK recovers the pose within tolerance on random poses.
- Bone length invariance and joint-limit satisfaction after any solve.
- Identity: rig → same rig yields exactly the input.
- Causality test for the Live path.

## Open questions
- How does the bone-name map and extracted rest pose handle a future baseline version bump beyond Blender 5.2.3?
- Do engines in scope accept non-uniform bone scale on humanoid-retargeted skeletons? If not, the Live deformation set shrinks to morph targets and the pivot/stretch channels move to Transfer only.
- Exact channel limits (stretch ranges per bone group) and the deformation shape names.
- Include a toe-less variant as a first-class profile for engine characters that lack toes?
- Do fingers get their own pose-space (synergy) model to produce natural grasps from few measurements?
