# 09 Open Questions

Status: draft · Owner: freya · Last revised: 2026-11-01

Consolidated list; each item links to the spec that owns it. Move answers into the owning spec and delete from here.

## Product
- Real-time live preview: hard requirement or stretch? (00, 03)
- Humanoid only, or other character types? (00)
- Camera hardware: webcams, phones, depth cameras, RGB only? (03)
- Must squash/stretch and styled output export beyond Blender (Unity/Unreal, glTF)? (06)

## Architecture
- One daemon process or separate extraction/mapper processes by default? (01)
- Async runtime vs threads + channels. (01)
- Interchange wire encoding (capnp/flatbuffers vs serde-based); latents inline or side channel; face representation; calibration in or out of the stream. (02)
- Remote daemon support and its security implications. (07)

## ML / extraction
- Starting architecture for body keypoints (stage 0/1). (03)
- Appearance embedding for cross-view association: train or reuse. (03)
- Can Burn wgpu cover needed ops (deformable attention etc.) at acceptable speed? (04, 08)
- Backbone weight conversion path (safetensors vs ONNX). (04)

## Physics / RL / style
- PD targets vs torques as default action. (05)
- Single generalist policy vs skill library. (05)
- Rapier viability for RL at CPU scale vs starting GPU sim earlier. (05, 08)
- Face and hand simulation approach. (05)
- Where the motion prior sits (policy input vs pre-processor). (05)
- Style data sources, text encoder choice, camera provision in live mode, causal vs lookahead staging. (06)
- Which guarantees hold at `s = 1` (current direction: simulated body stays valid; stylisation confined to pre-processing and deformation). (06)

## Legal / licensing
- Repo is GPL-3.0. Check compatibility of ported code: ultralytics-derived layers (AGPL-3.0), SAM, Wise-IoU, ICP snippet, FACER and SPIGA references. (04, 08)
- Dataset licences (WIDER Face, CelebA, COCO, HAKE, MPII, WFLW are subject to research/non-commercial terms in several cases) and mocap corpora (AMASS-like) for RL training. (04, 05)

## Tooling / distribution
- Daemon binary distribution for the Blender addon. (07)
- Minimum supported Blender version. (07)
- Whether to keep MLflow-compatible tracking. (04)
- When to retire `legacy/`. (08)
