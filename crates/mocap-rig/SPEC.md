# mocap-rig

Status: implemented, unvalidated · Owner: freya · Last revised: 2026-12-15

The **Canonical Rig**: one reference humanoid skeleton, with its IK setup, that is both the **target** for all incoming motion data and the **origin** for retargeting onto any skeleton that meets the same specification. Shared, neutral crate (depends on `mocap-core` only), so extraction and mapper can both use it without breaking the separation rule.

## Role: hub and spoke
```
 Perception Stream ─┐                                        ┌─▶ Blender character (Transfer)
 BVH / other mocap ─┼─▶ retarget-IN ─▶ CANONICAL RIG ─▶ retarget-OUT ┤
 other skeletons  ──┘                 (this crate)                    └─▶ engine character (Live)
```
No pair-wise source→character retargeters. Every skeleton maps to and from the Canonical Rig, so adding a character or a mocap source is one mapping, and physics, style and post-processing only ever see one skeleton.

## Baseline: Blender humanoid + Faceit face
Every character in this system is built on the same baseline: **Blender's bundled humanoid rig (the Rigify human meta-rig, pinned to **Blender LTS 5.2.2**, the version the shipped rest pose was extracted from)** for the body and hands, combined with a **Faceit** face rig for expressions. The Canonical Rig is the engine-neutral abstraction of that baseline; the baseline rig is the reference for what a conforming character looks like.
- **No twist or helper bones.** Most game engines do not accept them, so neither the Canonical Rig nor the conformance spec allows them. Only the deform-chain bones in the table below are driven. Meta-rig helper bones (palm, heel, pelvis side, breast and similar) are ignored: left at rest, never keyed, never exported.
- **Chain counts differ, not topology.** The baseline's neck and spine chains may have more segments than the Canonical Rig; the mapping distributes the canonical rotation across the target segments (and folds target segments back on retarget-in). The engine-facing skeleton always has the canonical bone set.
- A **bone-name map** from the pinned baseline version to the Canonical Rig ships in the repo and is verified by a test that loads the baseline and checks every canonical bone resolves.

## Skeleton
Humanoid, **55 deform bones** (plus the system bones below), rest pose the **Rigify human meta-rig pose as loaded** (an A-pose; the arm angle and finger curl are taken from it, not invented), Y-up, metres, `[x,y,z,w]` quaternions (conventions of [mocap-core](../mocap-core/README.md)). The bone set is chosen to map one-to-one onto engine humanoid avatars (e.g. Unity Humanoid) and common retarget tools.

| Group | Bones |
| --- | --- |
| Torso | pelvis (root), spine, chest, upper chest, neck, head |
| Face | left eye, right eye, jaw |
| Arms (×2) | clavicle, upper arm, forearm, hand |
| Hands (×2) | five digits × 3 phalanges (thumb: metacarpal, proximal, distal; others: proximal, intermediate, distal), matching the 21-joint hand topology with the wrist |
| Legs (×2) | thigh, shin, foot, toe |

- **Required** bones are the full set minus *optional* ones: upper chest, toes, eyes, jaw. Target skeletons lacking optional bones are supported (their rotation is folded into the parent, or the channel is dropped). A documented subset of the bone set is a **rig profile** (below); `Toeless` is the one that ships.
- **Face expression** is not bones: it is the 52 ARKit shape weights (Faceit baseline) carried as channels on the rig, plus eyes and jaw as bones for gaze and jaw opening.
- **Proportions are parametric**: a proportion profile (height, limb and segment ratios, hand and foot size) instantiates the rig. Default profile is an average adult; a subject profile comes from the extraction calibration segment, a character profile from the target skeleton.
- **Per-joint data**: parent, rest transform, rotation order, swing/twist limits (soft and hard), mirror partner. Mass and inertia are *not* here: the Physical Body ([mocap-physics](../mocap-physics/SPEC.md)) is this rig plus physical properties, so its joints map identically.
- Stored in a rig description file (RON/TOML) with a versioned schema; the default rig ships with the repo.

### The name index, and rebuilding it after a structural edit (`RIG-9`)

`Rig::index`/`idx` answer from a private `by_name` table built when the rig is. The table is keyed
by name and the rest of the rig is keyed by **index** — markers, system-bone placements, mirrors,
channels — so a consumer that drops, inserts or renames bones leaves the one part of the rig that
a rename invalidates pointing at the bones the rig *used* to have, and `index` then resolves a
canonical index for a bone that is not there. `IO-5` was one symptom (the glTF bind bone resolved
to whatever sat at the canonical head index) and `CORE-10`'s target builder is written around it.

**`Rig::reindex` rebuilds it**, and `Rig::with_profile` repairs its own edit through the same call
rather than rebuilding the table by hand, so the crate has one rebuild and not two. A *method* and
not a constructor taking a joint list, because the edits are made in place on a cloned rig
(`rig.joints[j].name = …`) and everything a rig carries besides the table survives a rename
untouched: a constructor would have to be handed all of it again to rebuild one `BTreeMap`. Two
joints with one name cannot both be reached by a lookup, and the **lowest** index wins — the one
topology order reaches first — so a duplicate spelling (a caller's error, which the target builder
refuses by name) is deterministic rather than order-dependent.

**It repairs the index and claims nothing else.** A caller that removed or reparented joints still
owes `parent`, `children` and `mirror` their own repair, which is what `with_profile` does around
the call. `a_renamed_or_dropped_bone_resolves_through_index_after_a_reindex` asserts the staleness
first and then the repair — a renamed `pelvis` resolves under its new name and not its old, a
dropped `upper_chest` resolves nowhere, and every remaining joint resolves to the index it now
sits at; `a_duplicate_bone_name_reindexes_to_its_lowest_index` and
`the_toeless_profiles_index_names_exactly_the_bones_it_carries` cover the other two.

**What it does not do is call itself.** The fix is available to consumers, not applied to them.
`RET-10` took it up: `mocap_retarget::target::build` now calls `reindex` after its edits, which
deleted that crate's `joint_index` scan, its prohibition on `Rig::index` for a target and the test
pinning the stale table — so a target rig's index is **live**, and `index`/`idx` on a renamed
target no longer answer with the bone the rig *used* to have. The `mocap-io` half of the row is
smaller than the row claimed: `bind_joint`'s first lookup is a scan for `head` that a trustworthy
index replaces, but its **group fallback is not a staleness workaround** — it exists for a
character that *renamed* `head`, which no amount of reindexing finds — so that part stays.

**What the live index then exposed, in this crate.** `deformation::bone_scales` resolved
*canonical* channel bone names with `Rig::idx` on the rig it was handed, which in `mocap-io`'s
glTF writer is the target. The stale table had been answering those lookups with canonical indices
and the scales were landing on the wrong bones of a renamed character; with the table live the same
lookups panicked, and five `mocap-cli` `bake` tests failed. The staleness was masking a wrong-bone
write rather than preventing one — see "Which bone a channel means on the rig being written" below.
It is the strongest evidence in the repo for why `RIG-9` was worth doing: nothing had ever asserted
where a channel's scale lands on a character that renamed its bones.

### Building a rig from an armature (`IO-6`)

`Rig::from_armature` is the **one** way to build a `Rig` from outside this crate, and it is the
whole public surface `IO-6` added: one input type (`Armature`, a name, a source string and a
`Vec<ArmatureBone>`) and one constructor. Before it, `Rig::from_toml` accepted only the canonical
bone list in order, so the only character the workspace could name was the Canonical Rig *edited
in place* by a consumer — a diff (`mocap_core::protocol::TargetCharacter`), which cannot express a
character the diff does not cover.

**What an armature carries is structure and rest pose only**: per bone a name, a parent, a world
rest head, a world rest bone frame (local Y along the bone) and a length, in this project's
conventions, already converted by the importer. No file carries joint limits, a rotation order, a
bone group or optionality, so each bone instead names the canonical bone it takes those *per-bone
parameters* from (`ArmatureBone::like`), or inherits them from its nearest templated ancestor —
the twist/helper case — or, for a root nothing identified, from the canonical root, the one bone
every rig has. The alternative was limits that are either wide open or closed shut, and the
cleanup stage's clamp (`mocap_retarget::cleanup`) reads the *target's* limits, so neither is a
measurement: one clamps nothing and the other clamps everything to rest.

**`like` is a hint, not an identity and not a mapping.** Which canonical bone a target bone
actually is, is `mocap_retarget::automap`'s answer, and whether the result is usable is the
conformance report's; neither judgement is duplicated here, and an imported character gets no
easier a ride than a described one. Two consequences follow, and both are deliberate:

- An imported rig carries **no baseline names** (`Joint::baseline` is empty), so it makes no claim
  that `automap`'s baseline pass or `deformation::channel_joints` could read as one. That is the
  case "an armature from outside this crate" below was written for: channel resolution on an
  imported rig falls through identity to the canonical spelling.
- An imported rig declares **no deformation channels**. An armature file declares none, and a
  canonical channel resolved onto a foreign skeleton by spelling alone is the wrong-bone write
  `RET-10` found. A character that supports the deformation layer therefore still has to say so —
  nothing imports that declaration yet, and `ADD-2` is the same gap on the addon side.

**It cannot produce a broken name index.** That is the point of making this a constructor and not
a public `by_name` or a settable field: the index is built here, from these joints, by the same
`reindex` the section above describes, and a duplicate spelling is **refused** rather than
resolved to its lowest index — a caller's error, caught where the caller can still fix it. The
child lists, the local rest transforms (from the world ones, by the same code `from_toml` uses)
and the mirror pairs are derived for the same reason: they are functions of the structure, and a
consumer deriving them by hand is how `RIG-9`'s class of bug arrived.

Refused, because this type and `kinematics` assume otherwise: no bones, a second root, a root with
a parent, a bone that precedes its parent (every sweep here relies on parents coming first), two
bones with one name, a non-finite or zero rest rotation, a length that is not finite and positive
(a zero-length bone has no direction, and every proportion measured off it would be a lie), and a
`like` naming a bone the Canonical Rig does not have — `knee_l`, say, which is the shape of mistake
to expect, since the knee is the *head of the shin* and not a bone.

Not read off the armature, on purpose: **proportions** stay `Proportions::default()`, because a
target's are *measured* from its bone lengths (`mocap_retarget::TargetRig::group_ratio`) rather
than declared; **system bones and markers** are empty, as they are for a described target, since
they are index-keyed and a target has its own control rig; `face_set` is empty, because claiming
ARKit-52 for an armature file would put 52 shapes in its conformance report that no character has;
and `profile` stays `Canonical`, which names a subset of the *canonical* bone set and so says
nothing about an imported one — nothing branches on it outside this type.

`an_imported_armature_keeps_its_geometry_and_answers_for_its_own_names` is the property: the
canonical skeleton under foreign names comes back with the canonical geometry, parameters and
mirrors, and with an index that answers for `fx:pelvis` and not for `pelvis`.
`an_unidentified_bone_inherits_its_parameters_and_requires_nothing` pins the helper case and
`a_malformed_armature_is_refused_rather_than_repaired` every refusal above. What imports an
armature *file* is [mocap-io](../mocap-io/SPEC.md#armature-import), which is also where the BVH
route's limits are measured.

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

## Rig profiles
A **profile** is the canonical rig with some of its *optional* bones absent. It is not a second
rig: every rest transform, limit, marker and deformation range is the canonical one, and
`Rig::with_profile` only removes bones. Two profiles ship: `Canonical` (all 55 deform bones) and
`Toeless` (53 — no `toe_l`/`toe_r`), for engine characters whose foot ends at the ball.

The optional-bone rule ("an absent bone's rotation folds into the parent") settles the skeleton.
It does not settle what happens to the things that *point at* a bone, and a profile has to answer
that, so the rule is extended once, at the point level: **anything placed on an absent bone moves
to the nearest present ancestor's tail**, which is where the absent chain began. Hence:

- **Children** reparent to the nearest present ancestor and keep their world rest transform, so
  re-deriving the locals is what performs the fold.
- **Markers** keep their world rest position on that ancestor. The heel marker is on the foot, so
  the toe-less profile does not move it at all, bit for bit.
- **System bones** placed `head:` or `tail:` on an absent bone become `tail:` of the ancestor;
  a pole target moves to the ancestor.
- **Deformation channels** and **overlap chains** stop naming the bone. No shipped channel names
  a toe, so the toe-less profile's deformation layer is identical to the canonical one, and
  `channel_support` reports it as fully conformant with nothing to warn about.

### The toe-less profile's two answers
**The toe pivot survives, shortened.** `ik_toe.L/R` is not dropped: it is re-placed at the
**foot's tail**, which is the ball of the foot — exactly where the toe's *head* was, to the bit.
The foot still rolls heel → ball, and the forward pivot sits **0.0672 m** (the toe's rest length)
behind where the toe tip was. Dropping the pivot instead would have left the foot solver rolling
about the ankle, which is not a roll.

**The contact slots stay two per foot, four per body.** Nothing downstream changes shape: the
contact band, the lock planner, `PIVOT_NAMES` and `ContactReport`'s three tiers all still see
four pivots, and `a_toeless_rig_plans_the_same_contacts_in_transfer_as_the_full_rig` asserts the
planned contacts are the *same effectors over the same frames* as on the full rig. In Live the
gate reports `(measured 0, anchored 4, fell_back 0)` on a `canonical55` source, as it does on the
full rig; the forward pivot's anchor is now the ankle rather than the toe joint, which is still a
joint the source measures.

**What it costs, stated.** A source that measures the big toe has nowhere to put it: the
`canonical55` and `coco_wholebody133` toe keypoints are **dropped** rather than written onto the
ball, because the ball is 6.7 cm behind the toe tip and mapping one to the other would be a
systematic error in the contact gate's *first* tier. The gate's second tier — the measured ankle
plus the solved ankle-to-ball offset — is what covers the forward pivot instead, which is already
what the Live path does on the full rig.

**What it does not change: `MAX_CROUCH_DROP`.** `mocap-rl` clamps a crouch at 0.1323 m, and that
bound is the **ankle's** `x` range (`[-30°, 50°]`), which this profile does not touch; the test
pins the ankle's degrees so a profile that did touch it would fail here. The other half of that
measurement — "past the bound the toe box goes through the floor" — is about a box that a
toe-less character does not have, so the crouch clip is at worst *less* likely to clip the floor.
No number in `mocap-rl` moves, because nothing there loads a toe-less rig.

**Two latent index bugs the profile exposed**, both fixed here and both invisible on the full rig:
`canonical::mapping` mapped a `canonical55` stream by *index* (`0..rig.len()`), and
`canonical::observe` emitted `joint_id` the same way. A canonical-topology joint id is only the
rig's own index when the rig carries all 55 bones; on a 53-bone profile the stream's toe
measurement would have landed on `thigh_r` and everything after it would have been off by one.
Both now resolve by name, which is identical on the full rig.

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

### What `RIG-4` fixed: the ranges are in the file and they are checked

`[deformation]` in `data/canonical_rig.toml` carries the two things consumers were guessing at.

**Per-bone-group stretch ranges.** Both are offsets from rest, so `0` is "undeformed" and has to
be inside them; a closed `[0.0, 0.0]` means the group does not deform at all. `axial` bounds a
bone's own scale along its axis, `limb` a chain-length factor.

| Group | `axial` | `limb` | Why |
| --- | --- | --- | --- |
| arm, leg | `[-0.3, 0.4]` | `[0.0, 0.3]` | Squash to 0.7 and stretch to 1.4 of rest length: enough for a smear or a landing, not enough to read as a different character's proportions. These are the two chains IK reaches with, so they are the only groups with a `limb` range |
| torso, head | `[-0.3, 0.4]` | `[0.0, 0.0]` | The same axial range; no chain-length channel, because the spine's shape is the spine-curve channel's business |
| hand, foot | `[-0.3, 0.3]` | `[0.0, 0.0]` | Narrower at the top end, because the grip and foot-roll pivots are rigidly attached to these bones and scale with them: the foot is 0.1292 m long, so even the 1.3 this allows moves the ball pivot **3.88 cm** along the foot axis from where a contact was taken, and 1.4 would be 5.17 cm |
| face, finger | `[0.0, 0.0]` | `[0.0, 0.0]` | No engine humanoid avatar accepts per-phalanx scale, and the face deforms through shapes rather than bone scale. Closed rather than absent, so the refusal is explicit |

The limb ranges are **one-sided on purpose**: a chain stretches past its rest length for IK reach
and is never compressed, because compressing a segment is the axial channel's job and allowing
both would make the two channels fight over the same length.

**The deformation shape names**, fixed, in wire order: `body_squash`, `body_stretch`,
`head_squash`, `head_stretch`, `jaw_stretch`, `eye_squash_l`, `eye_squash_r`,
`cheek_exaggerate`, `brow_exaggerate`. Nine, beyond the 52 ARKit face shapes. The list is not a
second declaration of the same thing: `Rig::from_toml` refuses a description whose `shape`
channels are not exactly that list, in that order, so a shape channel with no name or a name
with no channel does not load.

**Where the enforcement is, and why it is there rather than in the report.** A range checked only
in a report is a warning on a rig that has already been built, so the check is in the **loader**:
every axial and limb channel is tested against the group of every bone it drives, and a rig
description that asks for more does not load. Target rig descriptions go through the same loader,
so *no* conforming character can declare a wider range —
`an_out_of_range_deformation_channel_is_refused` pins all three refusals (a channel past its
group, a channel on a group closed at zero, and a group with no range at all).

What is left for a report is the target side, which `deformation::channel_support(canonical,
target)` answers: the channels the target supports, the canonical ones it does not (not a fault —
they are ignored), and the three things that are faults — a channel the canonical rig does not
define, a range wider than the canonical channel's, and a `shape` channel outside the shape-name
list. `ChannelSupport::describe` is empty when there is nothing to say, so a character that
supports two channels out of the 28 produces no warnings at all.

**`mocap-retarget`'s `conformance` does not call it yet.** `Report::channels` is still the
target's channel *names* and nothing more; folding `channel_support` in is a change in that
crate and is not made here. The glTF writer and the addon turned out not to need the other half
of `RIG-4`'s criterion: `mocap-io`'s writer takes its scales from
`mocap_rig::deformation::bone_scales` and the addon resolves each channel by looking for a shape
key of that name, so neither has ever had a name constant of its own to delete.

**What remains untrue.** **No character has ever consumed these channel ranges.** The addon
cannot yet declare channel support at all (`ADD-2`), no engine has been tested with non-uniform
bone scale — that open question below is still open — and the numbers above are judgements about
what reads as squash and stretch, not measurements of anything. What is asserted is that they are
*stated once and enforced*, which is all a range in a file can be until a character arrives.

### Which bone a channel means on the rig being written, and the wrong-bone write that found it

A channel's `bones` are **canonical** bone names, because the canonical rig owns the deformation
layer and a target carries the same channels unchanged. The rig `bone_scales` writes onto is not
always that rig: `mocap-io`'s glTF writer hands it the **target** rig, whose bones a character may
have dropped, inserted and *renamed* (`CORE-10`'s target builder does all three). The channel's
vocabulary and the rig's are therefore two different vocabularies, and something has to say which
bone of *this* rig a channel means.

**What it resolved against before.** `Rig::idx`, on the rig it was handed — a lookup whose
contract is "a name known to exist in the canonical rig", and which panics otherwise. While the
name index was stale (before `RIG-9`) that lookup answered a *renamed* target with the
**canonical index** and the scale was written onto whatever bone had moved into it. The stale
index was **masking a wrong-bone write, not preventing one**: on `mocap-cli`'s foreign character
(`CLI-3`) `stretch_torso`'s third bone landed on `mixamorig:Neck` and the right leg's stretches
landed one bone down the chain, on `RightLeg` and `RightFoot`, because `toe_l` was dropped above
them. `RET-10` made the index live, the same lookup panicked on `idx("spine")`, and five `bake`
tests failed — which is how the defect was found. **The panic was the symptom; this was the bug.**
It is the same defect class `IO-5` fixed in `bind_joint`, and the one `RIG-9`'s row predicted.

**What it resolves against now.** `channel_joints`, against the rig the scales are written to, in
this order:

1. The bone's **baseline** (Rigify meta-rig) names, which are the canonical bone's *identity*
   rather than its spelling. A derivation preserves them: a rename rewrites `Joint::name` and
   nothing else, a drop clones the joints it keeps, and an inserted bone carries no baseline at
   all, so a renamed target still names its canonical bones here.
2. The **canonical spelling**, for a rig that carries no baseline data — an armature imported
   from outside this crate, which `IO-6` can now do and which deliberately claims no identity —
   and for a channel on a bone the canonical rig does not have at all, which can only be meant by
   name. An imported rig declares no channels, so today this branch is reachable only for a
   character that was *given* channels after import.
3. **Nothing**: the bone is not on this rig.

Identity before spelling, which is the other way round from `bind_joint`: there a miss costs a
1 mm triangle's bind, here it deforms the character, so the key a character cannot fool by reusing
a canonical spelling for another bone goes first. **Resolving by bone group was the other
candidate and was rejected**: a group is too coarse to address a channel — `Group::Arm` is both
arms, it holds bones no channel drives (`pelvis` is `Torso`, `clavicle_l` is `Arm`), and the limb
channels mean a specific chain. `RIG-4`'s per-group ranges are a *bound* on what a channel may ask
for, not an addressing scheme.

**A bone the rig does not carry takes no scale.** The channel's other bones still take theirs, and
nothing is written onto a bone that is not the one the channel means — an absent bone's scale is
deliberately *not* folded onto its parent the way its rotation would be (`Rig::folded`), because a
scale on an ancestor scales every bone under it, which is the wrong bones rather than a
near-enough one. Both the axial and the limb factor are per bone, so a shorter chain still scales
the bones it has by the factor that was asked for. The **spine curve** is the one channel that
keeps its total: a rotation is what the optional-bone rule folds into the parent, so the bend is
distributed over the bones the rig has (a character with no `upper_chest` bends by the same angle
over three bones instead of four).

`a_renamed_target_takes_its_scales_on_the_bones_the_channel_means` and
`an_absent_bone_takes_no_scale_and_the_bend_keeps_its_total` are the tests that should have
existed: the first builds the foreign character's shape (`upper_chest` dropped, every bone
renamed) and pins every joint's scale, so it fails on the wrong-bone write as well as on the
panic; the second pins the dropped-bone rule and the toe-less profile (`RIG-5`). Nothing in the
repo covered either case, which is why a silent wrong-bone write survived until a panic replaced
it. `pivot_compensation`'s `Pivot::Head` and `OverlapState::step` still use `Rig::idx` on
canonical names; both are only ever handed the canonical rig (`mocap_retarget::post` runs on the
hub), so neither is reachable with a target rig today — if either ever is, this is the resolver
they want.

## Rest pose
The rest pose is the Rigify human meta-rig's default pose exactly as Blender 5.2.2 loads it; the rig file stores those rest transforms, extracted by a tool from the pinned version and checked by a test. Joint limits, the shoulder/clavicle mapping and the rest offsets in retargeting are all defined relative to it, so characters modelled in A-pose (the baseline) need no rest-pose correction, and T-pose characters get a one-time offset at setup.

### Baseline version bumps
The version a baseline was extracted from is **data, not a pin to be edited**. Three files record
it and all three are written by one run of `tools/extract_rigify_rest.py`:
`rest_pose.toml`'s `blender`, `rigify_human_metarig.json`'s `blender_version`, and — hand-authored,
so the one that can drift — `canonical_rig.toml`'s `[baseline] blender`.
`a_single_blender_version_claim_runs_through_the_shipped_data` compares the three **exactly**.

**The procedure, on a new Blender:**
1. Run the tool on it. It prints a notice when the running Blender is not the pinned one, naming
   both, because it is the only thing that writes the extracted data.
2. Diff the two output files against the committed ones. **No diff**: the meta-rig is stable
   across the bump and `[baseline] blender` may move to the new version. **A diff**: the baseline
   changed, and every joint limit, rest offset and clavicle mapping defined against it has to be
   re-checked before anything moves.
3. The addon's `blender_version_min` is a separate decision ([DEC-10](../../docs/adr/dec-10-minimum-blender-version.md)) and stays at the
   *extraction* version, so a user on the Blender that produced the baseline is not told to
   upgrade.

**The drift check is delegated, not duplicated.** Re-running the tool needs a Blender with Rigify;
the tool is a `bpy` script, so this crate's tests cannot run it and never will.
`addons/blender/tests/test_rig_baseline.py` already performs exactly that comparison, number by
number against both shipped files, skipping with a message where Blender is absent. A second copy
here could only shell out to the same Blender and compare the same files. What this crate asserts
instead is that the delegate still exists and still names what it compares
(`the_baseline_drift_check_lives_in_the_addon_suite`), so deleting or renaming the drift check is
a named failure here rather than a silence.

**The measurement so far.** The shipped baseline was extracted from **5.2.2 LTS**. The Blender
installed here is **5.2.3 LTS**, and `ADD-1`'s re-extraction on it reproduced both files
byte-identically — so the Rigify human meta-rig is stable across 5.2.2 → 5.2.3, which is what
this item wanted to know. The three version claims in this crate said **5.2.3**, which was never
an extraction version; they now say 5.2.2 LTS. `crates/mocap-retarget/SPEC.md` still says 5.2.3
and is that crate's to correct.

## Kinematics
Forward kinematics, local/world conversion, pose type (`root translation + local rotations + face weights`), pose interpolation and mirroring. Pure functions, no allocation per call on the hot path, identical results in both modes.

## Joint limits
A joint's limits are a **box in the swing/twist chart**: the X and Z components of the swing *rotation vector*, plus the twist angle about the bone axis. `limits::decompose` reads a rotation's three coordinates off a quaternion and `limits::compose` builds the rotation back.

**`compose`/`decompose`'s domain is the open swing ball of radius π.** Inside it they are inverses to **4.8e-7** per component (measured over 64 swing directions × four radii up to π − 1e-3; f32 rounding and nothing else). Outside it `compose` is not injective, and the way it fails is exact rather than fuzzy:

```text
decompose(compose([v, t]))  =  [v · (1 - 2π/|v|), t]      for |v| > π
```

the antipodal representative, with the twist untouched. `limits_stop_being_inverses_outside_the_pi_ball` pins both halves. The pair is **kept for display and for the action parameterisation's normalised triple**, where the caller owns the domain; anything that has to land inside a limit box goes through `project`, which only ever calls `compose` inside the ball.

**The legal set is the box intersected with that ball**, because a coordinate outside the ball is not a rotation. The two shoulders (`x ∈ [-60°, 170°]`, `z ∈ ±90°`) are the only shipped boxes with corners past it: the corner sits at a swing radius of **192.4°**, and the nearest attainable swing in its direction is **(159.1°, 84.2°)** — the hard limits over-promise **12.4°** of swing radius there. So `compose([170°, 90°, 0])` is not the corner; it is the rotation at **(−148.2°, −78.4°)**, which is **1.539 rad outside** the very box those bounds describe.

**`limits::project`** is the projection onto that intersection; `clamp` is it under its old name, because every caller in the workspace spells it `clamp`. The twist is projected independently; the swing is projected onto rectangle ∩ disc of radius `limits::MAX_SWING` (π − 1e-5 — at a radius of exactly π the chart identifies a rotation vector with its negation and "inside an asymmetric box" is not decidable in f32, so 1e-5 rad of a half-turn swing is given up to make `contains(project(q))` a fact). Both sets are convex, so the nearest point exists, is unique, and is fixed by a second projection. The swing step enumerates the nine KKT candidates — the rectangle's own projection, the radial point, and the eight circle/edge crossings — and takes the nearest feasible one, so it is closed-form rather than iterative.

**The metric is the chart's**, and the choice is observable: squared swing error `dx² + dz²` plus twist error, swing and twist independent. That is the metric a limit box is written in, and it makes the result predictable per axis (a component already in range is never moved by one that is not). It is deliberately *not* geodesic distance on the rotation group; for a swing far outside the box the two disagree, and the solver's soft-limit barrier and the retargeter's cleanup are written against the chart.

Asserted properties, each by a named test: an already-legal rotation comes back **bitwise unchanged**; `project(project(q)) == project(q)` bitwise; `contains(project(q))` for every `q`, including at and beyond a corner outside the ball — exercised with a synthetic box whose `x` range excludes zero, where the old per-component clamp landed **3.8 rad** outside the box; and the result is never further from the input than that old clamp, measured **in the chart metric** rather than with `Quat::angle_to` (whose `acos` of an f32 dot has a 9e-4 rad noise floor): worst regression over 20 000 random rotations × four boxes, **0**. "Inside the box" carries the same 1e-4 tolerance `contains` has always used, which is `compose`/`decompose`'s round-trip residue and not slack in the limit — the one constant, `IN_BOX`, is what makes the identity and the idempotence bitwise.

### What `RIG-2` found, as against what D4 claimed
D4 said `clamp` was not a projection for the joints whose boxes have corners past the ball. **It was one**, for every joint in the shipped rig, for a reason D4 missed: every shipped range contains zero, so clamping towards the range cannot grow the swing radius, and `decompose` never reports a radius above π — the clamped coordinates therefore never left the ball. Measured over 40 000 random rotations per joint against both the hard and the soft limits of all 55 joints, the old clamp's worst excess was **4.8e-7 rad**, which is f32 noise. At the shoulder's far corner the correction is **1.4282 rad before and after, identical to f32** (worst component difference 0.0e0); the measured excess of the result is 0 both ways.

`project` changes two things on this rig and nothing else:
- an already-legal rotation is returned **bitwise** instead of being rebuilt through `compose(decompose(q))`. That rebuild moved it by up to **4.3e-5** per quaternion component (worst over the 40 000 × 55 × 2 sweep, on `hand_l`) and replaced it with its canonical `w ≥ 0` representative, so a caller that compares `clamp`'s output componentwise may now see the **opposite quaternion sign** for an in-limit input — the same rotation, a different representative.
- the guarantee now holds for **any** box, not only for boxes whose ranges contain zero. That is what makes `clamp` a projection by construction rather than by a coincidence of the shipped data.

### The half of D4 that remains: the action parameterisation (proposed as `PHY-8`)
`RIG-2` fixed `clamp`. It did **not** fix the action round trip, which is a separate question and lives in `mocap_physics::state`. `normalise`/`denormalise` map `±1` to the **raw** bound, so the shoulder's action-box corner `[1, 1, 0]` asks for a swing of `(170°, 90°)` — radius 192.4° — and `MAX_SWING` (a second, coarser copy of `limits::MAX_SWING`, at π − 0.01) then shrinks everything past 179.4° radially onto one arc. Measured: `[1, 1, 0]` and `[0.95, 0.95, 0]` decode to the **same** target `(158.6°, 84.0°)` to the last bit, and `normalise` of it reads back `[0.933, 0.933, 0]` — a **0.067** gap of the action range, at two of the 51 actuated joints. The target is always legal, which is what the policy relies on; what is lost is that distinct actions mean distinct poses near those corners. **`PHY-8` has since fixed this**: the mapping now normalises against the attainable set (the range box intersected with the disc of `MAX_SWING`, i.e. `project_components`' image), rescaling the swing radially — a bijection, so nothing is clipped. The worst round trip over a 21-cubed grid across all 51 joints went from **0.06720 to 1.73e-6** action units, the two shoulders from 0.06720 to 2.98e-7, and `[1, 1, 0]` now decodes to (159.08, 84.22) degrees — the attainable boundary this spec quotes — which is a fixed point of `project_components`. `state::MAX_SWING` is deleted, so there is one such constant in the workspace. Pinned from the consumer side by `mocap-rl`'s `the_action_boxs_corner_at_the_shoulder_is_attainable_and_decodes_injectively`.

The limits live here, the parameterisation lives there, so — following `PHY-7`'s precedent in the other direction — the finding is written down and proposed rather than applied:

> **`PHY-8` — landed.** The acceptance criterion is met and the measurements are above. One
> consequence worth carrying: `Body::desc_hash` did **not** cover the mapping (it hashed the rig's
> name and height), so the reparameterisation would have left a stale checkpoint loading silently
> with every action meaning something else. `mocap-physics` now hashes an `ACTION_SCHEMA` and each
> actuated joint's hard bounds.

### What `RIG-8` decided, and what it costs
`PHY-2` handed this crate a choice with its measurement attached: the hips carry `z = [-45°, 45°]` in `data/canonical_rig.toml`, which is a **free-leg** range — the range of one leg with the other out of the way — and with both legs present the leg capsules read **0.13422 m** of self-penetration over `mocap-physics`' in-limit sweep (0.13576 m on the retargeter's 1.9629 m fixture). Either lower the bound, or give the rig the inter-limb constraint the contralateral leg actually is.

**`RIG-8` took neither, and nothing in the rig description moved.** The honest position is the third one: **the canonical body's links interpenetrate in legal poses, the legs are not the worst of it, and no limit this crate can express changes that.** Five measurements settled it, each asserted by a test in `mocap_physics::metrics` (which owns the measure; this crate has no collision shapes).

**1. The 0.13422 m is a figure about a sample, not a bound on a legal pose.** The sweep draws each component within 30 % of its hard limit. Over the **whole** hard box, every joint projected onto its own limits so that legality is a fact rather than an assumption about the generator, the same measure reads **0.17220 m** on the reference body and **0.19142 m** on the fixture — and the pair that carries it is not the legs. It is `upper_chest x thigh_r`, and on the fixture `head x thigh_r`: a torso or head box against a thigh capsule at full hip flexion. The four leg capsules read 0.10429 m and 0.11758 m there, *less* than the slice draws, because the sphere stand-ins lose a deep crossing.

**2. One named legal pose, with no adduction in it at all, reads 0.11526 m.** Spine +45°, chest +35°, both hips −125°, both knees +150° — every component exactly at the bound this file documents for it, which is a knees-to-chest tuck and a pose a human sits in. It reads **0.11526 m** on the reference body and **0.12996 m** on the fixture, carried by `upper_chest x thigh_l`, while the leg capsules read **exactly 0**. That is 86 % of the figure D2 is about, from a pose no hip bound and no inter-limb constraint touches. The collision shapes are soft-tissue envelopes on a body made of boxes and capsules; a legal pose that folds flesh against flesh reads as penetration because the stand-ins do not fold. **The leg crossing is one instance of that, not a separate defect**, which is why fixing the hips was always going to leave the rest.

**3. Option one — lower the hard `z` bound — holds over the slice and not over the box.** Two findings here, and the first is a correction to `PHY-2`. Its ±3.5° is symmetric, so it also removes the **abduction that holds the legs apart**: bounding *adduction alone* to 5° and leaving abduction at the shipped 45° reads **0** over the slice on both bodies, where symmetric ±5° leaves 8.67 mm. So the asymmetric bound is strictly the better per-joint bound and ±3.5° was narrowing in the wrong direction as well as too far. It does not save the option. Over the whole box, adduction bounded to 6° reads **13.18 mm**, to 5° reads **25.22 mm**, and to **0.75°** — adduction all but forbidden, far past anything anatomy would defend — still reads **71.41 mm**, because with flexion and twist at range the legs cross in the sagittal plane with no adduction in the pose at all.

**4. Option two — an inter-limb constraint — is right about the anatomy and has the same hole.** The contralateral leg bounds one scalar: the two hips' **summed adduction** (adduction is `+z` on the left hip and `−z` on the right, so the two legs approach each other by exactly that sum however it is divided). That is the constraint no per-joint box can state, it lets one hip adduct the full 45° when the other abducts out of the way, and bounding it is a projection in the two hips' adduction coordinates. Measured: at ≤ 1.5° the slice reads **0** on both bodies, with 89 of 200 poses and 18 of 40 actually moved by the projection, so the sweep is testing the constraint rather than avoiding it. Over the whole box the same bound reads **69.70 mm** (23.27 mm on the fixture), and bounding the closure to **zero** — the legs may not approach each other at all — still reads **59.85 mm**. It buys what the per-joint bound buys and no more, at the cost of a concept `limits::project` is not built for and `mocap-rl`'s per-joint action box cannot represent at all.

**5. The rest pose is not penetration-free either.** Of this body's 1326 link pairs, **63** overlap in the rest pose and are excluded by `collidable_pairs`, which is what makes a rest pose read zero; the deepest of the 63 is `chest x upper_chest` at **0.29174 m** (0.32892 m on the fixture), and the two thighs overlap by **6.94 mm** (7.82 mm) standing still — a standing human's thighs touch, and this body's say so. "Absolute self-penetration" is therefore a figure about a chosen pair set and not a geometric fact about the body.

**What this costs, stated.** The rig keeps a documented limit box that admits poses whose collision stand-ins overlap, so:
- **no absolute self-penetration gate is meaningful on this body at any bound.** A gate that admitted the legal tuck would have to sit above 0.19142 m, which excludes nothing it would be raised to catch. `mocap-retarget`'s stage 6 keeps its non-increasing rule and `RET-2`'s self half is **closed as unreachable**, not pending a bound. Its ground half (≤ 1 mm) stands alone, unblocked by `PHY-1`.
- the **8.48 mm** adjacent-finger floor `PHY-2` measured is **not** a new floor. It is the residual of the 30 % slice with the hips bounded, and both halves of that are gone: the bound is not taken and the slice is not the legal set.
- `self_penetration` is a **comparative** measure. "No worse than" is a property it can carry — which is exactly what stage 6 asserts — and "below *x*" is not.
- a future shape change can still improve matters, and that is where it would have to happen: a mesh- or shaft-level measure, or collision shapes fitted to the character mesh rather than to bone length (`mocap-physics`' `PHY-6`), would move these numbers. A limit box cannot.

**And the figure `PHY-2` asked to be recorded, recorded.** The hips' `z = [-45°, 45°]` is a **free-leg range**: ±45° is what one leg can do with the other out of the way, it matches the 40–45° of clinical abduction, and with both legs present the capsules overlap from **2°** of mirrored adduction (6.15 mm), peaking at **0.13817 m** near 10°. That is in `data/canonical_rig.toml` beside the two bones as well as here, and `the_hips_keep_the_free_leg_adduction_range_rig_8_declined_to_narrow` fails if either bound is edited, so a later narrowing is a named decision rather than a quiet one.

**Two inaccuracies found on the way.** The first is bookkeeping: `PHY-7` recorded that "the proposed `RIG-8` is in `mocap-rig`'s **Missing work** with the bound and the sweep as its criterion", and it never was — it was carried by `PHY-7`'s own row and by the integration plan. Nothing was lost, because the criterion was in `PHY-7`; the row to clear was there and not here.

The second is in this crate's data. The rig description's header claimed "positive X is flexion for limbs, spine and fingers". It is not true of the **hip**: the thigh hangs the other way, so flexion is `x = −125` and extension `x = +30`, which is what makes measurement 2's tuck pose the shape it is. The knee, shoulder, spine and fingers are as claimed. The header now says so.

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

### Foot-lock release: what the gate measures

A lock, once taken, pins the effector to the world, and `ContactState` releases it above `release_height` **or** `release_speed`. The height is read off the pivots the solve placed, because while a pivot is pinned its solved height is what reports the pin becoming unreachable — a release in its own right. The **speed is read off the measurement the solve was driven from** (`gate_pivots`), because a pinned pivot is placed by `ik::locked_ankle`, so its solved speed is the solve's own correction and not the subject's motion. That was D3, and DEC-3 decided it this way.

Measured on a standing lock warmed over six frames at 30 fps, then one frame of body motion (`a_held_lock_releases_on_the_speed_of_the_measured_pivots_not_the_solved_ones`, which is the test that used to pin the defect, renamed and re-measured):

| One frame of | Old gate (solved pivots) | New gate (measured pivots) |
| --- | --- | --- |
| 3 cm horizontal slide — what the gate exists to catch | **1.8e-5 m/s**, all four locks held | **0.900 m/s**, all four locks break |
| 5 mm vertical bob | **1.075 m/s**, all four locks break | **under 1e-9 m/s** (0 in f32), all four locks held |

Both cases flip, and nothing else about the lock changes: the lock position is still the solved pivot's at the moment of acquisition, and the height gate still releases a 12 cm lift and holds a 5 cm one with the speed gate disabled.

**Three tiers per pivot, because the measured pivot is not always there.** `gate_pivots` takes, in order: the pivot's own measured target (the heel marker's `Point::Local`, the toe tip's `Point::Tail`); else its measured **anchor** joint — the ankle for the heel, the toe joint for the tip — plus the solved anchor-to-pivot offset, so the position is the measurement's and only the few centimetres of offset are the solve's; else the solved pivot.

**The third tier is the documented fallback and it is reported, never silent**: a silent fallback would reinstate D3's blind spot for exactly the inputs most likely to need the gate (a rotations-only source, a dropped joint, zero confidence). `LiveSolver::contact_report` returns a `ContactReport` per track: how many of the four pivots came from each tier this frame, the largest gate speed, and `fallback_frames`, the count of frames in which any pivot fell back. A rotations-only source reports `(measured 0, anchored 0, fell_back 4)` and still gates: swinging both thighs 1 rad from a plant reads **1.65 m/s** on the solved pivots and breaks every lock (`a_rotations_only_source_falls_back_to_the_solved_pivots_and_says_so`). Where a pivot's tier changes between frames the speed is 0 for that frame, because differencing two different tracks is a step and not a speed.

**Is the measured pivot track available in Live? The pivots themselves, never; their anchors, whenever the source carries positions.** The Live body topology is `canonical55` (`RefineConfig::default`, [mocap-vision](../mocap-vision/SPEC.md) `src/stages.rs`, whose refine outputs are `BodyCanonical`), and `canonical.rs`'s `mapping` gives every canonical joint `Point::Head` and nothing else — so neither the heel marker's local point nor the toe's tail is ever a measured target in Live. The only shipped topology that carries foot keypoints is `coco_wholebody133` (`left_heel`, `left_big_toe`, ... in `mocap_core::topology::wholebody_names`), and `OutputSet::BodyCocoWholebody` is declared "for dataset evaluation". Hence tier 2: the ankle and toe heads *are* measured in Live, and they are what the gate reads there (`foot_keypoints_are_gated_on_the_measured_heel_and_toe_themselves` covers tier 1 on a wholebody source, where all four pivots are measured outright). A literal reading of DEC-3 — "the measured pivots, else the solved ones" — would therefore have left the Live path permanently on the fallback, which is the one thing the item was for.

### What `RIG-1` found, as against what D3 claimed

D3's two measurements hold (1.075 m/s for the bob, against the ~1.1 m/s it quoted; the slide reads 1.8e-5 m/s, four orders of magnitude under the 0.6 m/s gate, so "breaks none" is an understatement). Four details were wrong or missing, and two of them changed the fix:

- **It is not only the release gate.** The same solved speed fed lock *acquisition* (`speed < contact_speed`), so the blind spot was never release-only. Both branches now read the gate pivots. On a position-carrying source the two agree while a pivot is unlocked — with no lock there is no feedback — which is why no acquisition measurement moved.
- **It is Live-only.** D3 names `canonical.rs` without qualification, but Transfer's `plan_contacts` runs on the pivots of an analytic pass called with `locks = [[None; 2]; 2]`, so no lock ever feeds back into the track it differentiates; its central-difference speed was already measurement-driven. Transfer is untouched by this item.
- **The measured pivots are not available in Live at all**, per the paragraph above; D3 left that as an owner question and the honest answer is "no", which is what forces the anchored tier.
- **The speed gate was not the only thing holding the bob's locks shut.** On the 5 mm bob the solved heel rose **2.96 mm** — the pin was still holding it down — so the height gate was nowhere near releasing, and the ~3.6 cm of heel swing D3 quotes is horizontal (z), produced by re-solving the pinned leg.

### One contact band for both modes

`CanonicalOptions` owns no contact height. The gate reads `mocap_core::pose::CONTACT_ENTER_HEIGHT`
(0.03 m) and `CONTACT_RELEASE_HEIGHT` (0.06 m) through `pose::contact_state_for`, and both modes
go through one function, `contact_gate(opts, height, speed, was)`: `mocap-core`'s band for the
height, the two speed thresholds on top. `CanonicalOptions` keeps `contact_speed` (0.3 m/s) and
`release_speed` (0.6 m/s), because `contact_state_for`'s doc says it is the height term only and
`mocap-core` defines no speed — a speed threshold is a property of the source's sampling rate and
noise, not of the ground.

**The two height fields are gone rather than overridable, and that is a choice with a cost.** A
legitimate need to tune contact detection per source now has nowhere to go; the risk taken is that
someone will want it and have to raise an item in `mocap-core` instead of setting a field. The
other risk was worse and had already happened: while the band is two independent `f32`s on an
options struct, nothing stops the two modes diverging again, and nothing can assert that they have
not. What is asserted now is stronger than a default value —
`no_second_contact_height_threshold_survives_in_this_crate` reads the shipped half of all nine
source files in this crate and fails if any of them names a contact height at all. A
`CanonicalOptions` field would make that assertion impossible to write.

**Measured contact intervals, both modes, same clip.** The clip descends through the band (a root
lift of 4.5 cm, between the two edges), plants for three frames, and lifts back out through it;
nine frames at 30 fps, Transfer's smoothing off, because bidirectional smoothing of the effector
tracks is a Transfer-only difference by design and with it on it is what the comparison measures
(it moves the descending frame's height by 4.4 cm).

| | Before `RIG-3` | After |
| --- | --- | --- |
| Through the band (lifts 0.2, 0.1, 0.045, 0, 0, 0, 0.045, 0.1, 0.2) | Transfer frames **2–6**, Live **3–6** | both **3–6** |
| 0.450 m/s slide (4 planted frames, then 5 sliding 1.5 cm/frame) | Transfer frames **0–3**, Live **0–8** | both **0–8** |

Pinned by `transfer_and_live_plant_a_foot_over_the_same_interval`. The agreed behaviour on the
slide is Live's: a lock survives up to `release_speed`, and 0.450 m/s is under it.

**The residual, which unifying the band cannot remove.** The two *predicates* are now identical,
and the enter edge is `CONTACT_ENTER_HEIGHT` in both modes to the 0.1 mm the sweep resolves. The
release edge is not: Transfer releases at `CONTACT_RELEASE_HEIGHT`, Live at a root lift of
**0.0620 m**, 2.0 mm higher. The cause is lock feedback, which is what `RIG-1` warned it would be.
The height gate deliberately reads the pivots the solve placed, and while a pivot is locked
`ik::locked_ankle` holds the solved heel **2.0 mm** below the measurement (0.05995 m at a lift of
0.0600 m), whereas Transfer's planning pass runs on an analytic pass called with `locks =
[[None; 2]; 2]`, so nothing holds it down. 2.0 mm of lift is under the clip's frame-to-frame
descent, so it changes no interval on the clips above; it is measured and pinned by
`the_band_edges_agree_and_the_residual_is_the_locks_own_feedback` rather than tuned away.

Two Transfer-only differences are intended and stay: `min_contact_frames` (a floor on a planned
lock's length, which the causal detector has no way to apply) and `smoothing_sigma`. With the
default smoothing on, the band's asymmetry is now visible on the `touchdown` fixture: the frame
either side of a plant smooths to 4.4 cm, which is inside the band, so the descending one no
longer enters contact while the ascending one keeps its lock. A sustained plant that used to
report locks on frames 2–6 of that clip now reports 3–6.

`RIG-1`'s gate is unchanged by this item, re-measured: the 3 cm horizontal slide still reads
**0.900 m/s** and breaks all four locks; the 1 mm and 5 mm vertical bobs still read **0 m/s in
f32** (under 1e-9) and hold all four.

### What `RIG-3` found, as against what D5 claimed

D5's two numbers are right — `plan_contacts` did enter contact at 6 cm and the Live detector at
3 cm — but the description is wrong about where the defect lives and misses the larger half of it:

- **It is not the two fields.** D5 points at `CanonicalOptions` and asks for "one threshold". Both
  modes already read the *same* `CanonicalOptions`; they read different *fields* of it. Deleting
  the fields would not have changed a single interval: the defect is that `plan_contacts` applied
  the band **statelessly**, so its enter and release edges were both `release_height`, while the
  Live detector kept per-pivot state. The fix is a state machine run forward over the clip, and
  the band is one decision ([DEC-5](../../docs/adr/dec-05-contact-hysteresis-band.md)) rather than one threshold.
- **It is not only the height, and the speed half is five times larger.** `plan_contacts` tested
  `speed < contact_speed` on both edges while Live released at `release_speed`, so the speed terms
  disagreed *in the opposite direction* — Transfer stricter, not looser. Measured on the 0.450 m/s
  slide above: Transfer planted 4 of 9 frames and Live all 9, a **5-frame** disagreement, against
  the **1 frame** the height half cost on the band clip.
- **The height disagreement is one-sided and bounded.** Because Transfer released at 6 cm too,
  the intervals could only ever differ on the *descending* edge, and only while the pivot dwelt
  between 3 cm and 6 cm. D5's "planted for different intervals" is true but reads as symmetric.
- **"Cheap to fix" holds, with one correction to its blast radius.** `CORE-3`'s acceptance
  criterion named three consumers; only this crate carries contact thresholds. `mocap-retarget`'s
  only hit was a test fixture's root offset and `mocap-daemon` has none.

## Modes
- **Transfer**: whole-body prioritised solve with lookahead over the clip, global foot-lock planning, bidirectional smoothing of effector tracks.
- **Live**: analytic limb IK, one-pass spine/finger solvers with warm start from the previous frame, causal contact detection. Per-frame cost targeted at well under 1 ms CPU so it fits the Live budget ([modes](../../docs/modes.md)).

## Verification
- FK/IK round trip: FK pose → effectors → IK recovers the pose within tolerance on random poses.
- Bone length invariance and joint-limit satisfaction after any solve.
- Identity: rig → same rig yields exactly the input.
- Causality test for the Live path.
- An imported armature (`Rig::from_armature`): the canonical skeleton under foreign names round
  trips through it with its geometry, parameters, mirrors and a live name index; a helper bone
  inherits its parameters and requires nothing; and every malformed armature is refused.
- The name index survives a structural edit: a renamed and a dropped bone both resolve through
  `index` after `Rig::reindex`, and a duplicate name resolves to its lowest index.
- Profiles: the toe-less profile loads, solves in both modes, plans the *same* contacts as the
  full rig, and exports its own bone set (`tests/profile.rs`).
- The deformation ranges and shape names: refused at load when exceeded, and a target checked
  against them by `deformation::channel_support`.
- One Blender version claim across the three shipped files, compared exactly.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `RIG-6` | **A finger synergy model**, so natural grasps come from few measurements. Deferred: it is a modelling question with no data behind it yet, and the per-digit solver covers the deterministic case. | Deferred until hand data exists (M8); the per-digit chain stays the baseline. | corpus | P4 |

## Open questions
- Do engines in scope accept non-uniform bone scale on humanoid-retargeted skeletons? If not, the Live deformation set shrinks to morph targets and the pivot/stretch channels move to Transfer only.
- Do fingers get their own pose-space (synergy) model to produce natural grasps from few measurements?
