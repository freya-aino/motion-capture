# mocap-io

Status: draft · Owner: freya · Last revised: 2026-11-10

Take files and mocap-file import. Camera capture, video decode, calibration and clock sync are provided by the external capture system and are out of scope (see [mocap-vision](../mocap-vision/SPEC.md#input)).

- Takes: header (schema version, topology ids, session info), chunked frame list, optional random-access index. Source video is referenced, not embedded.
- Importers: BVH first (confidence = 1, so the mapper can be developed on clean data), FBX later.
- Frame format and validation live in [mocap-core](../mocap-core/SPEC.md).
