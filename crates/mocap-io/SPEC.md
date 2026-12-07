# mocap-io

Status: implemented · Owner: freya · Last revised: 2026-12-07

Take files and mocap-file import. Camera capture, video decode, calibration and clock sync are provided by the external capture system and are out of scope (see [mocap-vision](../mocap-vision/SPEC.md#input)).

- Takes: header (schema version, topology ids, session info), chunked frame list, optional random-access index. Source video is referenced, not embedded.
- Importers: BVH first (confidence = 1, so the mapper can be developed on clean data), FBX later.
- Exporters: glTF 2.0 (`.glb`) animation clips of the Canonical Rig, for game engines.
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

## glTF

The exported skeleton is the 55 deform bones under the `root` system bone; one animation carries translation and rotation of `root` and `pelvis`, rotation of every bone, bone scale where deformation channels ask for it, and face weights as morph-target weights on a placeholder mesh named in `extras.targetNames`.

The document always carries exactly one mesh node, named `placeholder`, and that node carries both `mesh` and `skin` — which is the only way a glTF skin is reachable at all, since a consumer finds a skin through the node that uses it and nowhere else. The mesh is a 1 mm triangle whose three vertices are weighted entirely to the head of **the rig being written**, the bone the face belongs to: `JOINTS_0` is unsigned byte (glTF allows only unsigned byte or short, and 56 joints fit in a byte), `WEIGHTS_0` is `f32`, and each vertex weighs one. It says nothing about the body that the bones do not already say, and a consumer expecting a skinned mesh finds this one. When the clip carries face weights the same mesh carries their morph targets and `extras.targetNames`; when it does not, the mesh has no targets and exists only as the skin's bind target — the skeleton is still what the file is for.

The bind bone is resolved against that rig's own joints (`bind_joint`), never with `Rig::idx`: that name table is built from the canonical bone list when the rig is loaded, and a target rig derived outside `mocap-rig` — bones dropped, inserted or renamed, which is exactly what `mocap-cli`'s `--target` builds — cannot rebuild it, so `idx` returned the canonical head index and the bind named whatever bone had moved into it. `CLI-3` got away with it because its foreign character's head landed back on index 5. The resolution is the canonical spelling first, then the tail-most bone of the head group (which survives a rename), then `root` for a character with no head group at all; the fallback costs a consumer nothing, because the placeholder is a 1 mm triangle, while naming a bone that is not there does not.

**Bone scale is resolved against that same rig**, and for the same reason. The writer takes its scales from `mocap_rig::deformation::bone_scales`, which it hands the rig it is writing — the target — while the deformation channels name *canonical* bones. That resolution is `mocap-rig`'s (see its SPEC, "Which bone a channel means on the rig being written"): it used `Rig::idx`, which a stale name index answered with the canonical index, so a renamed character's scales were written onto whatever bone had moved into it — on `CLI-3`'s foreign character the torso stretch landed on `mixamorig:Neck` and the right leg's on `RightLeg` and `RightFoot`. `RET-10` made the index live, the lookup panicked here instead, and the resolver is now by canonical-bone identity with the spelling as the fallback. A bone the target does not carry takes no scale, so the writer simply emits no `scale` channel for it. Nothing in this crate changed: the writer was right to pass the rig it writes.

Covered without a consumer: four-byte chunk and buffer-view alignment (JSON padded with spaces, BIN with zeros), the JSON document's scene/skin/animation structure, inverse bind matrices against the inverse rest transforms, that exactly one node references the skin and carries a mesh whose `JOINTS_0`/`WEIGHTS_0` are valid per the spec (component types, one tuple per position, joint indices inside the skin's joint list, weights summing to one), that a rig whose `head` moved and one that renamed it away both bind that rig's own head rather than the canonical index, that only the deform bones and `root` are present, morph-target naming and its indexed fallback, and that bone scale appears only with deformation channels.

### What the Blender test proves, and what it does not

`tests/blender_gltf.rs` exports a clip, imports the `.glb` into Blender 5.2 headlessly (`blender -b --factory-startup --python tests/blender_gltf.py`) and compares what Blender reconstructs with `mocap_rig::kinematics::fk`. It **skips with a message when Blender is absent**, so CI without it stays green; `MOCAP_BLENDER` names a specific binary and `MOCAP_BLENDER=skip` disables it.

It proves, in a real consumer: the armature's 56 bone names and the canonical hierarchy; that exactly the expected channels are animated (translation on `root` and `pelvis` only, rotation on every bone, one weight per ARKit shape) with a keyframe per frame and nothing extra; every bone's world head position to 0.1 mm and orientation to 2e-3 rad on every keyframe, in Blender's Z-up axes via `mocap_core::math::blender`; that the ARKit-52 target names arrive as shape keys in order; and that the skin binds — Blender makes the placeholder a child of the imported armature with an armature modifier pointing back at it and a vertex group per skin joint, and its *evaluated* vertices land where glTF skinning says they should (`head_world * head_rest^-1 * v`, to 0.1 mm, on every keyframe). The vertex travels 0.23 m over the four keyframes and the test requires at least 0.1 m, so a mesh that arrived undeformed at the bind pose would fail that comparison rather than pass it. That is deformation driven by the rig, in a consumer, not just a declaration in the file.

Blender imports the placeholder as two objects: the mesh instance as `placeholder.001`, a child of the armature, and an empty `placeholder` where the node was. Its importer moves the mesh instance of an *animated* skinned node to a fresh child of the armature and leaves the node behind (`move_skinned_meshes`), which is what it does with any character export whose skinned mesh has animated morph targets. The scene therefore holds four objects: the armature, the placeholder mesh, that empty, and the bone display shape (an icosphere) the importer creates in a hidden `glTF_not_exported` collection for *every* armature it imports. That icosphere was previously read here as a stand-in Blender invented because nothing was bound to the skin; it is not — it is still there now that the skin is bound, and it is absent only when there is no armature at all.

It does not prove: anything about another engine's importer (Unity and Unreal are explicitly out of scope here, as is an FBX writer); interpolation between keyframes (only the keyframes are sampled, though the import does reproduce Blender's linear interpolation at intermediate frames); that a *real* skinned character — many vertices, many weights per vertex, weights that are not all 1.0 on one bone — deforms correctly, since the placeholder exercises one joint per vertex and nothing else; or that any of this is right on a Blender other than the one installed.

Why bind rather than drop, measured before deciding: `skins[0]` was deleted from an exported `.glb` by hand and the result imported. Without a skin Blender has no armature to build, so the same clip arrives as 56 parented **empties** and no bones at all — the skeleton, which is what the file is for, stops arriving as a skeleton. The skin was never dead weight; it only needed a node to be reachable from. That measurement is a one-off by hand, not a committed test: nothing in the suite exports a skinless document, because the exporter cannot write one.

A bone frame carries no axis convention of its own — Blender's bone Y runs along the bone, like the Canonical Rig's — so a bone's orientation maps to Blender with the coordinate change alone (`axis_rotation().conjugate() * q`), *not* with `rotation_to_blender`, which also relabels the local axes and leaves a constant 90-degree roll behind. The test documents this; it is the shape of mistake to expect at this seam.

### Known gaps

- The `is_multiple_of(4)` padding loops in `Builder::push_floats` and `Builder::push_joint_indices` are both unreachable: every accessor but `JOINTS_0` holds `f32`s, and `JOINTS_0` holds four bytes per vertex for three vertices, so the binary chunk is always already aligned. They are kept as a guard for a component type or a vertex count that does not divide by four.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `IO-6` | **Nothing in the workspace can import an armature.** `Rig::from_toml` accepts only the canonical bone list in order, `Rig::by_name` is private so a rig cannot be built from outside `mocap-rig`, and `mocap-retarget`'s `fixture` is `#[cfg(test)]`. `CLI-3` therefore had to invent a *diff-against-canonical* description for `--target`, which cannot express a character the diff does not cover. Importing an armature is this crate's work, next to the BVH importer. | A real armature (glTF skin or BVH hierarchy) imports to a `Rig` a retarget target can be built from, and `mocap bake --target` accepts it alongside the diff format. | `CLI-3` | P4 |
| `IO-3` | **An FBX writer.** Named as *later* throughout; no engine importer has been tested at all. | Gated on which engine is supported first: the delivery path (streamed feed, glTF clips, FBX) follows from that answer rather than preceding it. | decision | P4 |
| `IO-4` | **A tested engine importer.** The Blender test is a real consumer; no engine is. | One engine imports an exported clip and reconstructs the skeleton and animation to a stated tolerance. | decision, engine | P4 |

## Open questions
- Which engine is supported first, and does that engine want glTF, FBX or a streamed feed? It is
  the same question [modes](../../docs/modes.md) asks, and `IO-3`/`IO-4` both wait on it.
