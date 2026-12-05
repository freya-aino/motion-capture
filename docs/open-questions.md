# 09 Open Questions

Status: draft · Owner: freya · Last revised: 2026-11-06

Consolidated list; each item links to the spec that owns it. Move answers into the owning spec and delete from here.

## Product
- Live mode: confirm reference machine, whether the 20 % cap covers GPU and CPU, latency target and allowed lookahead. (modes)
- Camera hardware: webcams, phones, depth cameras, RGB only? (mocap-vision)
- Which game engine first and which delivery path (plugin stream vs glTF/FBX clips)? (modes, mocap-retarget)

## Architecture
- One daemon process or separate extraction/mapper processes by default? (architecture)
- Async runtime vs threads + channels. (architecture)
- Interchange wire encoding (capnp/flatbuffers vs serde-based); latents inline or side channel; calibration in or out of the stream. (mocap-core)
- Remote daemon support and its security implications. (blender addon)

## ML / extraction
- Live backbone bake-off result (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt vs DINOv2 vs controls); wgpu attention efficiency; licences of DINOv3, Sapiens, ViTPose and SMPL-X. (mocap-vision)
- Appearance embedding for cross-view association: train or reuse. (mocap-vision)
- Can Burn wgpu cover needed ops (deformable attention etc.) at acceptable speed? (mocap-burn/data/train, roadmap)
- Backbone weight conversion path (safetensors vs ONNX). (mocap-burn/data/train)

## Rig / retargeting
- Baseline version-bump handling (pinned to Blender 5.2.3); toe-less profile; finger synergy model; non-uniform bone scale support in target engines and the Live deformation subset; channel limits and shape names. (mocap-rig)
- Learned retarget residual: worth it in Live, licences of R2ET/MeshRet. (mocap-retarget)
- Corrective shapes on targets, since twist/helper bones are excluded. (mocap-retarget)
- Does the Blender writer key the Rigify-generated control rig or the underlying bones? (blender addon)

## Physics / RL / style
- PD targets vs torques as default action. (mocap-physics/rl)
- Single generalist policy vs skill library. (mocap-physics/rl)
- Rapier viability for RL at CPU scale vs starting GPU sim earlier. (mocap-physics/rl, roadmap)
- Hand simulation approach (face is kinematic). (mocap-physics/rl)
- Where the motion prior sits (policy input vs pre-processor). (mocap-physics/rl)
- Style data sources, text encoder choice, camera provision in live mode, causal vs lookahead staging. (mocap-style/retarget)
- Which guarantees hold at `s = 1` (current direction: simulated body stays valid; stylisation confined to pre-processing and deformation). (mocap-style/retarget)

## Legal / licensing
- Repo is GPL-3.0. Check compatibility of ported code: ultralytics-derived layers (AGPL-3.0), SAM, Wise-IoU, ICP snippet, FACER and SPIGA references. (mocap-burn/data/train, roadmap)
- Dataset licences (WIDER Face, CelebA, COCO, HAKE, MPII, WFLW are subject to research/non-commercial terms in several cases) and mocap corpora (AMASS-like) for RL training. (mocap-burn/data/train, mocap-physics/rl)

## Tooling / distribution
- Daemon binary distribution for the Blender addon. (blender addon)
- Minimum supported Blender version. (blender addon)
- Whether to keep MLflow-compatible tracking. (mocap-burn/data/train)
- When to retire `legacy/`. (roadmap)
