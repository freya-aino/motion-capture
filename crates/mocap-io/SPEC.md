# mocap-io

Status: implemented · Owner: freya · Last revised: 2026-12-08

Take files and mocap-file import. Camera capture, video decode, calibration and clock sync are provided by the external capture system and are out of scope (see [mocap-vision](../mocap-vision/SPEC.md#input)).

- Takes: header (schema version, topology ids, session info), chunked frame list, optional random-access index. Source video is referenced, not embedded.
- Importers: BVH first (confidence = 1, so the mapper can be developed on clean data), FBX later. A BVH file's `HIERARCHY` block also imports as an **armature** — a character to retarget *onto* — and so does a glTF **skin**, with the bone rolls a hierarchy cannot state; see *Armature import* below.
- Exporters: glTF 2.0 (`.glb`) animation clips of the Canonical Rig, for game engines. Clips are write-only: nothing here reads an animation back, only a skeleton.
- Frame format and validation live in [mocap-core](../mocap-core/README.md).

## Takes

Layout: the 8-byte magic `MOCAPTAK`, a little-endian `u16` container version (**2**), then CBOR records — one header, any number of chunks, and, when the writer finished cleanly, an index followed by a 16-byte trailer (`u64` index offset, magic `MCTKIDX1`). Each record is framed by a 4-byte little-endian payload length and an 8-byte little-endian FNV-1a digest of that payload, in that order, followed by the payload itself. A crashed recording has chunks but no index or trailer, and its frames are still read by scanning.

Tested: the file is truncated at **every** byte length from 0 to its full size, and each truncation either reads back a prefix of the frames written or fails with a `TakeError` — never a panic, never a partial frame, never an index that disagrees with the chunks. Seeded single-byte corruption asserts the same, and a round trip covers frames carrying every observation kind (body, face landmarks and blendshapes, head pose, gaze, both hands, latents, class distributions, root, both coordinate spaces, every metadata value kind), with the indexed read compared against the sequential read of the same bytes. A container-version-1 file reads back identically, both finished and with its index cut off.

### Integrity

Every record carries an 8-byte FNV-1a digest of its payload (the same hash `mocap-train`'s `CacheKey::fingerprint` uses; it needs no dependency, and the workspace adds none). A record whose payload does not hash to its digest is a `TakeError::Digest` naming the record — `chunk 0 (frames 0..3)`, `the header`, `the index` — never a decoded frame. While scanning an unfinished file a failing chunk ends the scan, exactly as a truncated one does, so what is read stays a prefix of what was written.

What it detects and what it does not: it detects corruption, not tampering. The hash is unkeyed, so anyone who can rewrite a payload can rewrite its digest with it; this is a damage check, not authentication.

Measured, same seed and same ten frames, 600 single-byte flips each: under container version 1, which had no digest field, **39 flips (6.5%)** decoded to a well-formed frame with different numbers in it and nothing noticed — the figure the SPEC carried as "about 6%" while `IO-1` was open. Under version 2 it is **0 of 600**. Both numbers are asserted in `single_byte_corruption_never_panics_and_never_yields_invalid_frames`, which sweeps v1 and v2 bytes side by side, because the 0% only means something next to the rate it replaced.

Version 1 still reads, and the writer never emits it: there is one on-disk format to write and two to read. A v1 file's payloads cannot be checked at all — that is a property of the file, not a bug in the reader — and `TakeReader::container_version` reports which guarantee a given file came with. A version outside `MIN_CONTAINER_VERSION..=CONTAINER_VERSION` is refused rather than guessed at. The compatibility claim is tested, not asserted: a test-only writer reproduces the v1 framing (four lines of it) and the sweep above re-measures the old rate from those bytes, rather than quoting it from history; a committed binary fixture would instead pin an old `Frame` encoding, which is what the schema-version rules in [mocap-core](../mocap-core/README.md) already cover.

## BVH

Import converts units and axes to this project's conventions (Y-up, metres, character facing +Z with its left on +X), maps joints onto canonical bones by name, and removes the rest-pose difference with the shortest-arc rotation `D`: `W_canonical(t) = W_source(t) * D * R_canonical_rest`.

Tested: a fixed-seed clip of canonical poses exported and re-imported against `canonical::observe` (positions to 2 mm, rotations to 5e-3 rad — above `Quat::angle_to`'s ~9e-4 rad noise floor and the decimal-degree channel text); unit guessing for metres, centimetres and inches plus an explicit override; Z-up and -Z-facing sources landing on the same motion as the reference; the formula above asserted bone by bone, both at the source's rest and against the source's own world rotation on later frames; a source with one **more** chain segment (an unmapped forearm twist, which must not change the result at all) and with three **fewer** (`upper_chest` and both toes, which are reported unmapped, left out of the observation, and whose gaps the neighbouring bones fold over — the foot taking its direction from the source's End Site). Malformed input is covered case by case: bad hierarchy, channel-count mismatch in both directions, non-numeric data, a truncated motion block, and a frame time that is zero, negative, NaN or infinite.

Parser bounds found while writing those tests: the hierarchy is parsed by recursion, so nesting deeper than `bvh::MAX_DEPTH` is now a parse error rather than a stack overflow; `Frames:` only hints at a capacity instead of sizing the frame vector; and an infinite frame time is rejected alongside NaN, because it made the first timestamp `0 * inf` = NaN.

## Armature import

`bvh::armature` reads a BVH `HIERARCHY` block as a **skeleton in its own right**, and
`mocap_rig::Rig::from_armature` turns the result into a `Rig` a retarget target can be built from
(`IO-6`). `bvh::import` reads the same file's `MOTION` block onto the Canonical Rig; this reads
its hierarchy as a character, so a BVH file can be the *target* of a retarget and not only its
source. `mocap bake --target` accepts one ([mocap-cli](../mocap-cli/SPEC.md)).

**Why this bounded everything else.** `Rig::from_toml` accepts only the canonical bone list in
order, so the only character the workspace could name was a *diff against the Canonical Rig*
(`mocap_core::protocol::TargetCharacter`, which `CLI-3` had to invent) — and a diff cannot express
a character it has no `drop`/`insert`/`names` entry for. An armature file states what the skeleton
*is*.

**BVH and not glTF.** The acceptance criterion allowed either. BVH is what this crate already
parses, unit-guesses and axis-converts, so the importer is a hierarchy walk over `Bvh::world`
rather than a second file format; the units and axes come from the same `conventions` the motion
import uses, extracted into one function rather than written twice, so a clip and a character read
from one file agree on which way it faces. **The glTF route is not then cheap — it is absent**: the
glTF side of this crate is write-only, there is no reader at all, and a skin import means parsing
the JSON, the accessors, the node hierarchy and the inverse bind matrices. It is also not merely
an alternative: a skin carries strictly *more* than a BVH hierarchy, which is what the measurement
below is about.

**What a hierarchy cannot state, measured.** A BVH joint has an offset and no bone frame, so each
bone's frame is derived as the minimal-twist one — local Y along head-to-tail, no roll, because the
file states none — with the tail taken, in order, from the joint the canonical bone's
`direction_child` maps to (so a hips joint points up its spine and not down a leg), else the child
furthest from the head, else the `End Site`. Exporting the canonical rest pose and importing the
hierarchy back therefore returns all 55 bone **heads** to 0.1 mm, and 50 of 55 bone
**directions** and lengths; the five it cannot are pinned with their measured deviation in
`a_canonical_hierarchy_imports_back_as_the_canonical_skeleton`:

**Directions, not whole frames** — a distinction this crate's own figures understated until
`CLI-11` measured it. A BVH `OFFSET` states no roll, so `armature`'s frame is minimal-twist: by
the whole frame the route returns **12 of 55**, worst case **π**, a half-turn roll on a bone whose
direction is correct. 43 bones therefore arrive carrying a roll the file never held — fingers,
eyes and toes, where a minimal-twist frame and the real one differ most. A glTF skin returns all
55 frames at 0 rad (*Skin import* below), which is the whole reason that route exists.

| Bone | Deviation | Why |
| --- | --- | --- |
| `head` | **2.063 rad** | its children are the jaw and the eyes, not the top of the skull |
| `clavicle_l`, `clavicle_r` | **0.108 rad** | the tail sits past the shoulder the chain continues from |
| `hand_l`, `hand_r` | **0.126 rad** | the tail sits past the knuckle the fingers continue from |

Everything else is within 2e-3 rad, above `Quat::angle_to`'s ~9e-4 noise floor. None of that makes
the import wrong — a rest-frame difference is what the retarget's rest alignment removes, and
conformance reports it as rest deviation — but it is the honest bound on this route, and the one
the glTF skin route (`IO-7`, *Skin import* below) exists to lift: a glTF joint is a node with a
rotation, so it states the whole frame and all 55 come back.

A bone with no child and no `End Site` has no length and is **refused** (`BvhError::NoLength`)
rather than imported as a point: a zero-length bone has no direction, and every proportion
measured off it (`TargetRig::group_ratio` measures them) would be a lie.

**What the importer does not decide.** This crate is NEUTRAL and names no mapper crate, so the
canonical-to-target *mapping* is not computed here: each bone carries at most a hint of the
canonical bone its per-bone parameters came from (`ArmatureBone::like`, from this module's own
alias table), the mapping is `mocap_retarget::automap`'s and the verdict is the conformance
report's. An imported rig also carries no baseline names and no deformation channels — see
[mocap-rig](../mocap-rig/SPEC.md#building-a-rig-from-an-armature-io-6), which owns both decisions.

Measured on the Mixamo-renamed fixture of that same export (`mocap-cli`'s `foreign_bvh`): 55 bones
arrive, all 55 are driven, nothing required or optional is missing and the character conforms.

**The guess is exposed, because an override has to be reportable** (`CLI-10`). `rest_height(bvh,
z_up)` is the skeleton's rest extent along the file's up axis in the file's own units — the one
definition of that height, which `conventions` guesses from — and `guess_unit_scale(bvh, z_up)`
is the guess itself. Both are public so that `mocap bake --target-unit-scale` can say which
figure it replaced and what height it left the character at.

**The guess cannot fail, which decides the override question.** `guess_unit` is three buckets
over the height — under 4 is metres, under 100 is inches, otherwise centimetres — and every
positive height falls in one. So there is no *failed* guess for an explicit `unit_scale` to fill
in only when needed: an explicit scale necessarily overrides one that succeeded, which is what
this crate already did (`units_are_guessed_from_the_skeleton_height_and_can_be_overridden`: an
explicit scale wins, right or wrong) and what
`the_unit_guess_and_the_height_it_is_taken_from_are_exposed` now pins, measured at 1.0, 0.01 and
0.0254 m/unit for the same source at x1, x100 and x(1/0.0254). Nothing here refuses an override
that disagrees with the guess: a 30 cm figurine and a 4 m creature are both legitimate, and the
caller reports the disagreement instead ([mocap-cli](../mocap-cli/SPEC.md)).

**The up axis has no guess at all**, and that is deliberate. `conventions` takes `z_up` as a
declaration. Inferring it was rejected: `conventions` is shared with the motion import, so a
guess would change every take's reading as well as every character's, and the obvious heuristic
— the longest extent — is wrong for exactly the files that need the option. Measured: read along
the wrong axis, the canonical source's "height" is its *depth*, under 1 unit, and the unit guess
dutifully follows it to 1.0 m/unit. A wrong axis is therefore a wrong unit too, which is why
both options are supplied together.

### What is still absent here

- **A leaf bone's tail in a skin nobody wrote here.** The frames are all there (*Skin import*
  below), but glTF has no bone length at all: in a file without this crate's own
  `extras.boneLength` the 15 leaf bones — fingertips, toes, jaw, eyes — have no tail, where a
  BVH `End Site` states one. The import refuses them by default and will stand in the parent's
  length only when asked; that stand-in is **4.6612x** too long on `eye_r`, measured.
- **The CLI does not take a `.glb` target yet.** `mocap bake --target` dispatches on extension
  and knows `.bvh` and the diff TOML; the reader is here and nothing is wired to it
  ([mocap-cli](../mocap-cli/SPEC.md)).
- **A declared deformation layer or face set**, which no file format in this crate carries.

## glTF

The exported skeleton is the 55 deform bones under the `root` system bone; one animation carries translation and rotation of `root` and `pelvis`, rotation of every bone, bone scale where deformation channels ask for it, and face weights as morph-target weights on a placeholder mesh named in `extras.targetNames`.

The document always carries exactly one mesh node, named `placeholder`, and that node carries both `mesh` and `skin` — which is the only way a glTF skin is reachable at all, since a consumer finds a skin through the node that uses it and nowhere else. The mesh is a 1 mm triangle whose three vertices are weighted entirely to the head of **the rig being written**, the bone the face belongs to: `JOINTS_0` is unsigned byte (glTF allows only unsigned byte or short, and 56 joints fit in a byte), `WEIGHTS_0` is `f32`, and each vertex weighs one. It says nothing about the body that the bones do not already say, and a consumer expecting a skinned mesh finds this one. When the clip carries face weights the same mesh carries their morph targets and `extras.targetNames`; when it does not, the mesh has no targets and exists only as the skin's bind target — the skeleton is still what the file is for.

The bind bone is resolved against that rig's own joints (`bind_joint`), never with `Rig::idx`: that name table is built from the canonical bone list when the rig is loaded, and a target rig derived outside `mocap-rig` — bones dropped, inserted or renamed, which is exactly what `mocap-cli`'s `--target` builds — cannot rebuild it, so `idx` returned the canonical head index and the bind named whatever bone had moved into it. `CLI-3` got away with it because its foreign character's head landed back on index 5. The resolution is the canonical spelling first, then the tail-most bone of the head group (which survives a rename), then `root` for a character with no head group at all; the fallback costs a consumer nothing, because the placeholder is a 1 mm triangle, while naming a bone that is not there does not.

**Bone scale is resolved against that same rig**, and for the same reason. The writer takes its scales from `mocap_rig::deformation::bone_scales`, which it hands the rig it is writing — the target — while the deformation channels name *canonical* bones. That resolution is `mocap-rig`'s (see its SPEC, "Which bone a channel means on the rig being written"): it used `Rig::idx`, which a stale name index answered with the canonical index, so a renamed character's scales were written onto whatever bone had moved into it — on `CLI-3`'s foreign character the torso stretch landed on `mixamorig:Neck` and the right leg's on `RightLeg` and `RightFoot`. `RET-10` made the index live, the lookup panicked here instead, and the resolver is now by canonical-bone identity with the spelling as the fallback. A bone the target does not carry takes no scale, so the writer simply emits no `scale` channel for it. Nothing in this crate changed: the writer was right to pass the rig it writes.

Covered without a consumer: four-byte chunk and buffer-view alignment (JSON padded with spaces, BIN with zeros), the JSON document's scene/skin/animation structure, inverse bind matrices against the inverse rest transforms, that exactly one node references the skin and carries a mesh whose `JOINTS_0`/`WEIGHTS_0` are valid per the spec (component types, one tuple per position, joint indices inside the skin's joint list, weights summing to one), that a rig whose `head` moved and one that renamed it away both bind that rig's own head rather than the canonical index, that only the deform bones and `root` are present, morph-target naming and its indexed fallback, that bone scale appears only with deformation channels, and that every joint node states its bone length (`extras.boneLength`, which the skin reader below needs and glTF has no field for).

### Skin import (`IO-7`)

`gltf::skin_armature` reads a `.glb`'s **skin** as a `mocap_rig::rig::Armature` — the same seam
`bvh::armature` feeds and the same `Rig::from_armature` consumes, deliberately: one armature
type, one `Rig` constructor, and this is a second *reader* rather than a second model.

**What it recovers, measured.** Exporting the canonical rest pose and reading the skin back gives
all **55** bone frames within 2e-3 rad and all 55 lengths and tails to 0.01 mm, where the BVH
route gives 50 **directions** (and only 12 whole frames) and loses `head` by 2.063 rad, the
clavicles by 0.108 and the hands by 0.126 — the `head` figure being this crate's
canonically-named fixture; through `mocap bake --target` on a *renamed* file it reads 0.76902 rad,
because `direction_child` cannot be resolved by name and the fallback picks an eye (`CLI-11`). The
tolerances are the BVH test's; the figures actually measured are a worst frame deviation of
**0 rad**, a worst head and tail of **4.7e-7 m** and a worst length of **0** — the file is `f32`
and the reader recomposes what the writer composed, so there is nothing left but rounding.
`a_canonical_skin_imports_back_as_the_canonical_skeleton` asserts the sweep and then the five by
name, because the difference is the whole reason the route exists. The clip handed to the
exporter is *posed*: a skin is the character and the animation is the motion, so the rest
skeleton has to come back from the nodes whatever the keys say.

**The node hierarchy is the source; the inverse bind matrices are the cross-check.**
`inverseBindMatrices` are joint-space-from-mesh-space *at bind time* — a statement about the pose
a mesh was skinned in — while the node TRS chain is the rest pose the file is in, which is what
an armature is. They usually agree and are *allowed* to disagree, so a disagreement is reported
(`SkinImport::bind_deviation`) and logged, never resolved by preferring whichever is convenient:
`a_bind_matrix_that_disagrees_with_the_nodes_is_reported_not_obeyed` turns one bone node by 0.5
rad and the bone arrives turned, with the deviation reported as 0.5. On this crate's own export
the two agree to under 1e-3 rad and 1e-5 m, which the acceptance test asserts — and the writer
computes them by different code paths (`fk` for the matrices, local rest transforms for the
nodes), so the agreement is worth something.

**The one thing glTF cannot carry is the bone length**, and that is not a gap in the reader. A
glTF joint is a node: a point with a frame. Of the Canonical Rig's 55 bones, **35** have a child
at their tail, **5** have children that are not at their tail (the same five the BVH route
misorients) and **15 are leaves with no child at all**. So the exporter states it, per joint
node, in `extras.boneLength` — the spec's own escape hatch, which a consumer that does not know
the key ignores: the Blender test reconstructs exactly what it did before, with the key in every
joint node. Rejected: the FBX convention of a *tip node* per chain end, which would have cost
every consumer 20 extra joints to serve this crate's own importer.

Per bone the length is, in order: the stated one; else the furthest child joint's head
**projected onto the bone's own +Y axis** — which the frame gives exactly, so the error is a
scalar along a known axis and not a misorientation; else `LeafLength`, which defaults to
refusing the bone (`GltfError::NoLength`, naming them) exactly as `bvh::armature` refuses one
with no child and no `End Site`. `SkinImport` counts the three separately — stated, derived,
assumed — because they are three different qualities of number. Measured with the stated lengths
stripped out of this crate's own export
(`what_a_node_hierarchy_alone_states_about_a_tail_and_what_it_does_not`): every frame still
comes back; the five derive 0.1128 m for `head` (true 0.1983), 0.20079 for the clavicles (true
0.17531) and 0.11000 for the hands (true 0.08016); the 15 leaves are refused by name; and with
`LeafLength::FromParent(1.0)` the worst stand-in is **4.6612x** the real length, on `eye_r`.
That last number is why the refusal is the default.

**Units and axes have no guess, unlike the BVH route.** glTF is metres, Y-up and right-handed by
specification, which is this project's convention, so nothing is scaled or swapped and there is
no `unit_scale` or `z_up` option to get wrong. A node's own *scale* is honoured, because that is
where a centimetre model puts its factor; a non-uniform, zero or mirrored scale is refused
rather than flattened, since under one a bone frame is not a rotation.

**What it does not decide.** `like` comes from the same alias table the BVH route uses
(`Mapping::by_names`, extracted so there is one table and not two) and is a hint for per-bone
parameters, not a mapping: this crate is NEUTRAL and names no mapper crate. Nothing here
resolves a name to an index for a channel, and the armature goes to `from_armature`, which
builds the name index itself and refuses a duplicate spelling (`RIG-9`, `RET-10`). A joint list
already in parent-before-child order — this crate's export is — keeps its own order exactly.

Refused case by case, nothing guessed at: not a `.glb`; every truncation of a real one; no
`nodes`; no skin, and two skins with none reachable from a node; a joint node that does not
exist, or named twice; two root bones; a node with two parents, or its own child; a parent
cycle; a non-uniform or zero scale; a rotation that is not a quaternion; a translation or matrix
of the wrong length; bind matrices that are not `MAT4`, that do not exist, or that number
differently from the joints.

**Guarding against a round trip through our own mistakes.** The criterion asks for a round trip
through this crate's exporter, which can pass while both halves are wrong in the same way. Three
things stand outside it: the comparison is against `Rig::canonical()`'s own rest pose rather than
anything the writer put in the file; a hand-written four-node skin, with every number worked out
by hand (`a_hand_written_skin_reads_without_this_crates_exporter` — a centimetre container node,
one joint given as a `matrix`, Mixamo spellings, a roll no minimal-twist frame would have); and
**Blender authors one** in `a_blender_authored_skin_reads_back_with_its_rolls`, where the
armature, the rolls (0.4, -0.7 and 1.1 rad) and the `.glb` are all Blender's and the reader
recovers every frame to 2e-3 rad and every head to 0.1 mm. That test also measures the foreign
case end to end: Blender writes no bone length, so its two bones with a child at the tail come
back exact and its leaf only as the stand-in, **3.1148x** too long.

### What the Blender test proves, and what it does not

`tests/blender_gltf.rs` exports a clip, imports the `.glb` into Blender 5.2 headlessly (`blender -b --factory-startup --python tests/blender_gltf.py`) and compares what Blender reconstructs with `mocap_rig::kinematics::fk`. It **skips with a message when Blender is absent**, so CI without it stays green; `MOCAP_BLENDER` names a specific binary and `MOCAP_BLENDER=skip` disables it.

It proves, in a real consumer: the armature's 56 bone names and the canonical hierarchy; that exactly the expected channels are animated (translation on `root` and `pelvis` only, rotation on every bone, one weight per ARKit shape) with a keyframe per frame and nothing extra; every bone's world head position to 0.1 mm and orientation to 2e-3 rad on every keyframe, in Blender's Z-up axes via `mocap_core::math::blender`; that the ARKit-52 target names arrive as shape keys in order; and that the skin binds — Blender makes the placeholder a child of the imported armature with an armature modifier pointing back at it and a vertex group per skin joint, and its *evaluated* vertices land where glTF skinning says they should (`head_world * head_rest^-1 * v`, to 0.1 mm, on every keyframe). The vertex travels 0.23 m over the four keyframes and the test requires at least 0.1 m, so a mesh that arrived undeformed at the bind pose would fail that comparison rather than pass it. That is deformation driven by the rig, in a consumer, not just a declaration in the file.

Blender imports the placeholder as two objects: the mesh instance as `placeholder.001`, a child of the armature, and an empty `placeholder` where the node was. Its importer moves the mesh instance of an *animated* skinned node to a fresh child of the armature and leaves the node behind (`move_skinned_meshes`), which is what it does with any character export whose skinned mesh has animated morph targets. The scene therefore holds four objects: the armature, the placeholder mesh, that empty, and the bone display shape (an icosphere) the importer creates in a hidden `glTF_not_exported` collection for *every* armature it imports. That icosphere was previously read here as a stand-in Blender invented because nothing was bound to the skin; it is not — it is still there now that the skin is bound, and it is absent only when there is no armature at all.

`tests/blender_skin.py` is the same consumer used the other way round, for the reader (`IO-7`):
Blender *authors* an armature with awkward rolls, exports it itself, and
`a_blender_authored_skin_reads_back_with_its_rolls` reads that `.glb` with
`gltf::skin_armature`. It proves the reader on a file this crate did not write — frames to 2e-3
rad, heads to 0.1 mm, Blender's own inverse bind matrices agreeing with its own nodes — and it
measures what a foreign skin cannot carry: no bone length, so the leaf arrives only as a
stand-in, 3.1148x too long.

It does not prove: anything about another engine's importer (Unity and Unreal are explicitly out of scope here, as is an FBX writer); interpolation between keyframes (only the keyframes are sampled, though the import does reproduce Blender's linear interpolation at intermediate frames); that a *real* skinned character — many vertices, many weights per vertex, weights that are not all 1.0 on one bone — deforms correctly, since the placeholder exercises one joint per vertex and nothing else; or that any of this is right on a Blender other than the one installed.

Why bind rather than drop, measured before deciding: `skins[0]` was deleted from an exported `.glb` by hand and the result imported. Without a skin Blender has no armature to build, so the same clip arrives as 56 parented **empties** and no bones at all — the skeleton, which is what the file is for, stops arriving as a skeleton. The skin was never dead weight; it only needed a node to be reachable from. That measurement is a one-off by hand, not a committed test: nothing in the suite exports a skinless document, because the exporter cannot write one.

A bone frame carries no axis convention of its own — Blender's bone Y runs along the bone, like the Canonical Rig's — so a bone's orientation maps to Blender with the coordinate change alone (`axis_rotation().conjugate() * q`), *not* with `rotation_to_blender`, which also relabels the local axes and leaves a constant 90-degree roll behind. The test documents this; it is the shape of mistake to expect at this seam.

### Known gaps

- The `is_multiple_of(4)` padding loops in `Builder::push_floats` and `Builder::push_joint_indices` are both unreachable: every accessor but `JOINTS_0` holds `f32`s, and `JOINTS_0` holds four bytes per vertex for three vertices, so the binary chunk is always already aligned. They are kept as a guard for a component type or a vertex count that does not divide by four.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `IO-3` | **An FBX writer.** Named as *later* throughout; no engine importer has been tested at all. | Gated on which engine is supported first: the delivery path (streamed feed, glTF clips, FBX) follows from that answer rather than preceding it. [`DEC-30`](../../docs/adr/dec-30-target-engine.md) names no engine, so this stays blocked — and deliberately: an FBX writer is only needed if the engine eventually chosen needs FBX. | [`DEC-30`](../../docs/adr/dec-30-target-engine.md) | P4 |
| `IO-4` | **A tested engine importer.** The Blender test is a real consumer; no engine is. | One engine imports an exported clip and reconstructs the skeleton and animation to a stated tolerance. [`DEC-30`](../../docs/adr/dec-30-target-engine.md) defers which engine; the `.glb` writer is the half that already exists. | [`DEC-30`](../../docs/adr/dec-30-target-engine.md) | P4 |

## Open questions
- Which engine is supported first, and does that engine want glTF, FBX or a streamed feed? It is
  the same question [modes](../../docs/modes.md) asks, and `IO-3`/`IO-4` both wait on it.
