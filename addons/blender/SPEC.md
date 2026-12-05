# 07 Blender Addon

Status: draft · Owner: freya · Last revised: 2026-11-10

## Principle
A **thin, pure-Python addon** with no native code. All computation lives in `mocap-daemon`; the addon only manages UI, scene data and a socket connection. This keeps GPU contexts and long-running work out of Blender's process.

## Connection
- Local socket (Unix domain socket / named pipe; TCP loopback fallback) to the daemon.
- Handshake: protocol/schema versions (mocap-core), daemon build info, capability list (supported backends, models, features). Incompatible major versions produce a clear error with instructions.
- The addon can **launch** the daemon as a subprocess (path configured in addon preferences) or attach to a running one.
- Messages: the Perception Stream / Body State / Character pose messages from mocap-core and mocap-retarget, plus a small control API: create session, select camera sources, start/stop capture, start/stop recording, load take, set style (`s`, text, camera), request retarget, request bake, shutdown. Encoding follows the daemon protocol decision; the addon needs a pure-Python decoder (a reason to prefer a simple encoding; see mocap-core).

## Threading
- Socket I/O on a worker thread feeding a thread-safe queue.
- A modal operator with a timer drains the queue on the main thread and applies updates to bpy data (bpy is not thread-safe).
- No blocking calls on the main thread; every long operation reports progress and is cancellable.

## Features
| Feature | Description |
| --- | --- |
| Connection panel | Start/stop daemon, status, GPU backend info, logs |
| Camera setup | Select camera sources exposed by the external capture system, preview thumbnails (calibration and sync are done in that system) |
| Mode | Choose **Transfer** or **Live** per session |
| Live capture | Live mode: stream to a target armature in the viewport, with latency, quality tier and GPU/CPU/VRAM use indicators |
| Transfer | Transfer mode: process a Take with progress and cancel, then bake; Live takes can be re-processed in Transfer mode |
| Takes | Record, list, load, replay Takes; store as Blender Actions |
| Import | Import external mocap (BVH) as a Take to drive the mapper |
| Character setup | Choose target armature; baseline (Blender humanoid + Faceit) characters map automatically; bone mapping UI for others, with a conformance report (warns on twist/helper bones, which are never driven); proportion fit; face blendshape mapping |
| Style | Temperature slider `s`, text prompt field, camera selector (default: scene camera), toggle squash/stretch |
| Bake | Bake result to keyframes/Actions (including deformation channels as bone scale / shape keys) with range, step and interpolation options |
| Debug | Optionally show the Physical Body, fused skeleton, confidence overlay |

## Data mapping
- Coordinate conversion Y-up ↔ Z-up and unit handling in one place in the addon.
- Rotations applied in the armature's rotation mode (quaternion preferred).
- Deformation channels mapped to custom properties / shape keys declared during character setup.

## Packaging and install
Blender extension/addon zip with a manifest, version tied to the protocol version. The daemon binary is distributed separately (or fetched/validated by the addon with a checksum). Supports current Blender LTS and latest; exact versions listed in the repo.

## Testing
- Protocol tests with a mock daemon in Python.
- Headless Blender run (`blender -b`) executing a scripted session against a daemon replaying a recorded Take, asserting resulting keyframes.

## Faceit integration
Characters set up with [Faceit](https://faceit-doc.readthedocs.io/en/latest/) are the reference face target. Character setup detects Faceit/ARKit-named shape keys and maps them automatically; the addon writes the weights to shape keys (or the Faceit control rig) when baking. The addon matches Faceit's shape-key naming rather than depending on the Faceit addon being installed. Faceit's mocap/recording import is a fallback path, not required.

## Open question: which bones are keyed
Rigify-generated rigs have control bones on top of deform bones. Whether the bake writes to the meta-rig bones, the FK controls of the generated rig, or both (so animators can refine through the usual controls) is undecided.

## Rig baseline and deformation
Baseline is the Rigify human meta-rig as loaded by **Blender 5.2.3**. On bake, the Canonical Rig's effectors map to the IK controls of a Rigify-generated rig; deformation layer channels are written as bone scale, shape keys (including the deformation shapes) and, in Blender only, optional lattice/curve drivers. Animators can refine all of it with the usual Rigify tools.

## Role per mode
**Transfer** is the primary Blender workflow: results arrive as animation priors (layered, keyframe-reduced Actions). **Live** output targets a game engine; Blender can attach as a preview client but is not the delivery target.

## Open questions
- Distribution of the daemon binary (bundled vs download vs user-built)?
- Should live capture require a modal operator, or can Blender's app timers suffice for update rates?
- Minimum Blender version to support?
- Remote daemon (another machine with a GPU) in scope? It affects security and latency.
