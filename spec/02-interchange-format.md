# 02 Interchange Format: the Perception Stream

Status: draft · Owner: freya · Last revised: 2026-11-01

## Purpose
The only contract between extraction and the mapper. It MUST be sufficient for the mapper to work without ever seeing an image, and MUST be producible by non-camera sources (recorded mocap files, other trackers, synthetic generators used to train the policy).

## Conventions
- Right-handed, Y-up, metres, seconds. Conversions to other conventions happen at the edges (Blender is Z-up; the addon/retargeter converts).
- Rotations: unit quaternion `[x, y, z, w]`; optional dual-quaternion form for rigid transforms (roadmap item "double-quaternion, 6DoF").
- Every observed quantity is a **Measurement**: `{ value, confidence ∈ [0,1], covariance? }`. Absent data is explicit (`None`), never zero-filled.

## Frame structure (logical)
```
Frame {
  session_id, frame_index,
  timestamp: f64,                  // seconds, session clock
  subjects: [Subject],             // 0..N tracked people, stable track ids
  sources: [SourceInfo],           // which cameras/feeds contributed (provenance)
  metadata: map<string, Value>     // free-form (scene tags, fps, user labels)
}

Subject {
  track_id,
  body:   Option<BodyObservation>,
  face:   Option<FaceObservation>,
  hands:  { left: Option<HandObservation>, right: Option<HandObservation> },
  latents: [LatentVector],         // e.g. VAE codes: { name, dim, values, model_id }
  classes: [ClassDistribution],    // e.g. expression: { name, labels, probs }
  root:   Option<Measurement<Transform>>  // global position/orientation if known
}

BodyObservation  { joints: [JointMeasurement], skeleton_id }   // 3D if fused, else 2D + camera ref
FaceObservation  { landmarks, blendshapes?, head_pose?, gaze? }
HandObservation  { joints: [JointMeasurement] }
JointMeasurement { joint_id, position?, rotation?, confidence, covariance? }
```
`skeleton_id` / landmark-set ids name a topology defined in `mocap-core` (e.g. COCO-17, COCO-WholeBody, MediaPipe-like, a 52-blendshape set). New topologies are additive.

## Provenance and 2D vs 3D
Single-camera extraction emits 2D keypoints with the originating camera's id and optionally depth hints; fused multi-camera output emits 3D. Consumers MUST handle both, or declare in their capabilities that they only accept 3D.

## Noise model
Producers fill `confidence` from the model's calibrated output. Producers SHOULD provide covariance when fusion computes it. Consumers MUST NOT assume Gaussian noise; covariance is a hint. A frame-level `quality` summary (0..1) is included for quick gating.

## Wire and file formats
- **Live**: length-prefixed binary messages over the daemon socket. Candidate encodings: Cap'n Proto / FlatBuffers (zero-copy) or `postcard`/`bincode` with serde. Decision pending (see Open questions); the schema is defined once in `mocap-core` and generated/derived from there.
- **Takes on disk**: container with a header (schema version, topology ids, session info), a chunked frame list, and an optional index for random access. Source video is referenced, not embedded.
- **Interop importers**: BVH (and later FBX/other) → Perception Stream with confidence = 1, so the mapper can be developed against clean data first.

## Versioning
`schema_version: major.minor`. Minor = additive fields (must be ignorable). Major = breaking. The daemon handshake (see 07) exchanges versions and refuses incompatible majors.

## Validation
A `validate(frame)` function in `mocap-core` checks ranges (confidence in [0,1], unit quaternions, monotonic timestamps, known ids). It runs in debug builds and on file load.

## Open questions
- Wire encoding: zero-copy schema (capnp/flatbuffers) vs serde-based (postcard) for simplicity?
- Do latents belong in the frame, or in a side channel keyed by track id (they may be large and low-rate)?
- How is the face represented canonically (landmarks vs blendshapes vs both)?
- Should the stream carry the camera calibration needed to interpret 2D observations, or reference a separate calibration object?
