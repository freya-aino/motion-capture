# mocap-io

Status: implemented · Owner: freya · Last revised: 2026-12-05

Take files and mocap-file import. Camera capture, video decode, calibration and clock sync are provided by the external capture system and are out of scope (see [mocap-vision](../mocap-vision/SPEC.md#input)).

- Takes: header (schema version, topology ids, session info), chunked frame list, optional random-access index. Source video is referenced, not embedded.
- Importers: BVH first (confidence = 1, so the mapper can be developed on clean data), FBX later.
- Exporters: glTF 2.0 (`.glb`) animation clips of the Canonical Rig, for game engines.
- Frame format and validation live in [mocap-core](../mocap-core/SPEC.md).

## Takes

Layout: the 8-byte magic `MOCAPTAK`, a little-endian `u16` container version, then length-prefixed CBOR records — one header, any number of chunks, and, when the writer finished cleanly, an index followed by a 16-byte trailer. A crashed recording has chunks but no index or trailer, and its frames are still read by scanning.

Tested: the file is truncated at **every** byte length from 0 to its full size, and each truncation either reads back a prefix of the frames written or fails with a `TakeError` — never a panic, never a partial frame, never an index that disagrees with the chunks. Seeded single-byte corruption asserts the same, and a round trip covers frames carrying every observation kind (body, face landmarks and blendshapes, head pose, gaze, both hands, latents, class distributions, root, both coordinate spaces, every metadata value kind), with the indexed read compared against the sequential read of the same bytes.

### Integrity (known gap)

The container has no checksum. CBOR framing and the length prefixes catch most damage, but a flip inside a chunk's payload can decode to a well-formed frame with different numbers in it: about 6% of single-byte flips in the test sweep do. Catching that needs a per-chunk digest, which the format does not have a field for yet. The corruption test pins the rate so that adding one is a visible change.

## BVH

Import converts units and axes to this project's conventions (Y-up, metres, character facing +Z with its left on +X), maps joints onto canonical bones by name, and removes the rest-pose difference with the shortest-arc rotation `D`: `W_canonical(t) = W_source(t) * D * R_canonical_rest`.

Tested: a fixed-seed clip of canonical poses exported and re-imported against `canonical::observe` (positions to 2 mm, rotations to 5e-3 rad — above `Quat::angle_to`'s ~9e-4 rad noise floor and the decimal-degree channel text); unit guessing for metres, centimetres and inches plus an explicit override; Z-up and -Z-facing sources landing on the same motion as the reference; the formula above asserted bone by bone, both at the source's rest and against the source's own world rotation on later frames; a source with one **more** chain segment (an unmapped forearm twist, which must not change the result at all) and with three **fewer** (`upper_chest` and both toes, which are reported unmapped, left out of the observation, and whose gaps the neighbouring bones fold over — the foot taking its direction from the source's End Site). Malformed input is covered case by case: bad hierarchy, channel-count mismatch in both directions, non-numeric data, a truncated motion block, and a frame time that is zero, negative, NaN or infinite.

Parser bounds found while writing those tests: the hierarchy is parsed by recursion, so nesting deeper than `bvh::MAX_DEPTH` is now a parse error rather than a stack overflow; `Frames:` only hints at a capacity instead of sizing the frame vector; and an infinite frame time is rejected alongside NaN, because it made the first timestamp `0 * inf` = NaN.

## glTF

The exported skeleton is the 55 deform bones under the `root` system bone; one animation carries translation and rotation of `root` and `pelvis`, rotation of every bone, bone scale where deformation channels ask for it, and face weights as morph-target weights on a placeholder mesh named in `extras.targetNames`.

Covered without a consumer: four-byte chunk and buffer-view alignment (JSON padded with spaces, BIN with zeros), the JSON document's scene/skin/animation structure, inverse bind matrices against the inverse rest transforms, that only the deform bones and `root` are present, morph-target naming and its indexed fallback, and that bone scale appears only with deformation channels.

### What the Blender test proves, and what it does not

`tests/blender_gltf.rs` exports a clip, imports the `.glb` into Blender 5.2 headlessly (`blender -b --factory-startup --python tests/blender_gltf.py`) and compares what Blender reconstructs with `mocap_rig::kinematics::fk`. It **skips with a message when Blender is absent**, so CI without it stays green; `MOCAP_BLENDER` names a specific binary and `MOCAP_BLENDER=skip` disables it.

It proves, in a real consumer: the armature's 56 bone names and the canonical hierarchy; that exactly the expected channels are animated (translation on `root` and `pelvis` only, rotation on every bone, one weight per ARKit shape) with a keyframe per frame and nothing extra; every bone's world head position to 0.1 mm and orientation to 2e-3 rad on every keyframe, in Blender's Z-up axes via `mocap_core::math::blender`; and that the ARKit-52 target names arrive as shape keys in order.

It does not prove: anything about another engine's importer (Unity and Unreal are explicitly out of scope here, as is an FBX writer); interpolation between keyframes (only the keyframes are sampled, though the import does reproduce Blender's linear interpolation at intermediate frames); skinning or deformation, since nothing is bound to the skin; or that any of this is right on a Blender other than the one installed.

A bone frame carries no axis convention of its own — Blender's bone Y runs along the bone, like the Canonical Rig's — so a bone's orientation maps to Blender with the coordinate change alone (`axis_rotation().conjugate() * q`), *not* with `rotation_to_blender`, which also relabels the local axes and leaves a constant 90-degree roll behind. The test documents this; it is the shape of mistake to expect at this seam.

### Known gaps

- The document declares `skins[0]`, but no node ever references it: a glTF skin is only reachable from a node that carries both `mesh` and `skin`, and the face placeholder carries neither (and has no `JOINTS_0`/`WEIGHTS_0`). Blender therefore has nothing to bind the armature to and invents a placeholder mesh object of its own. The bones and the animation are unaffected, and an engine that retargets the clip onto its own character does not need the skin — but the skin as written is dead weight, and an engine expecting a skinned mesh will not find one. The Blender test pins the object count so that binding the skin shows up as a change.
- The `is_multiple_of(4)` padding loop in `Builder::push_floats` is unreachable: every accessor holds `f32`s, so the binary chunk is always already aligned. It is kept as a guard for a future non-4-byte component type.
