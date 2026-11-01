# 07 Blender Addon

Status: draft · Owner: freya · Last revised: 2026-11-01

## Principle
A **thin, pure-Python addon** with no native code. All computation lives in `mocap-daemon`; the addon only manages UI, scene data and a socket connection. This keeps GPU contexts and long-running work out of Blender's process.

## Connection
- Local socket (Unix domain socket / named pipe; TCP loopback fallback) to the daemon.
- Handshake: protocol/schema versions (02), daemon build info, capability list (supported backends, models, features). Incompatible major versions produce a clear error with instructions.
- The addon can **launch** the daemon as a subprocess (path configured in addon preferences) or attach to a running one.
- Messages: the Perception Stream / Body State / Character pose messages from 02 and 06, plus a small control API: create session, configure cameras, start/stop capture, start/stop recording, load take, set style (`s`, text, camera), request retarget, request bake, shutdown. Encoding follows the daemon protocol decision; the addon needs a pure-Python decoder (a reason to prefer a simple encoding; see 02).

## Threading
- Socket I/O on a worker thread feeding a thread-safe queue.
- A modal operator with a timer drains the queue on the main thread and applies updates to bpy data (bpy is not thread-safe).
- No blocking calls on the main thread; every long operation reports progress and is cancellable.

## Features
| Feature | Description |
| --- | --- |
| Connection panel | Start/stop daemon, status, GPU backend info, logs |
| Camera setup | List/select cameras or video files, preview thumbnails, calibration wizard (multi-camera), sync check |
| Live capture | Stream to a target armature in the viewport, with latency/quality indicators |
| Takes | Record, list, load, replay Takes; store as Blender Actions |
| Import | Import external mocap (BVH) as a Take to drive the mapper |
| Character setup | Choose target armature, bone mapping UI (auto-suggested), proportion fit, face blendshape mapping |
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

## Open questions
- Distribution of the daemon binary (bundled vs download vs user-built)?
- Should live capture require a modal operator, or can Blender's app timers suffice for update rates?
- Minimum Blender version to support?
- Remote daemon (another machine with a GPU) in scope? It affects security and latency.
