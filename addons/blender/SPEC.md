# 07 Blender Addon

Status: Python layer implemented, UI unverified · Owner: freya · Last revised: 2026-12-05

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

## What has landed
The pure-Python layer of the addon is implemented; see [README.md](README.md) for the layout and
the test command. The `bpy`-free half is separated from the UI so it can be tested outside
Blender, and that is where everything verified lives.

| Module | State |
| --- | --- |
| `cbor.py` | Minimal RFC 8949 codec: ints, floats (16/32/64-bit on decode, 64-bit on encode), byte/text strings, definite-length arrays and maps, `true`/`false`/`null`. Tags, indefinite lengths, `undefined` and other simple values are rejected with a message rather than guessed at. |
| `wire.py` | The 4-byte little-endian length framing of `mocap-core/src/wire.rs`, with a `FrameReader` that reassembles frames across arbitrary `recv` boundaries and refuses a length over `MAX_MESSAGE_BYTES` before allocating. |
| `protocol.py` | `PROTOCOL_VERSION = (0, 2)`, the major-only compatibility rule, and one builder per `Command` / `ClientMessage` variant in serde's externally tagged shapes. |
| `client.py` | Unix socket with TCP-loopback fallback, the `Hello`/`Welcome` handshake with version negotiation, socket I/O on a worker thread, a thread-safe queue drained on the main thread, queued sends, and a `CancelToken` on every blocking wait. |
| `convert.py` | The single home of the Y-up/Z-up and unit conversion, mirroring `mocap_core::math::blender`, plus the `[x, y, z, w]` / `mathutils` `(w, x, y, z)` adapters. |
| `faceit.py` | The canonical 52 in `mocap_core::topology::ARKIT52_NAMES` order, and case-, separator- and side-spelling-tolerant matching with a conformance report. |
| `runtime.py` | The process-wide connection state and the event dispatch the modal timer drives. |
| `ui/` | The eleven panels of the feature table, their operators and the scene properties. Declarative; `bpy` is imported only from `register()`. |

The protocol encoding was cross-checked against `ciborium` itself: the golden byte vectors in
`tests/test_protocol.py` come from a throwaway Rust program built on the `protocol.rs` type
definitions, and `ciborium` was confirmed to accept this client's output (64-bit floats where a
field is `f32`, and explicit CBOR nulls for `Option` fields).

## Deferred
- **Nothing in `ui/` is verified beyond import and registration.** The tests use a `bpy` stub
  that draws nothing and runs no operator; Blender's UI cannot be exercised outside Blender.
- The headless `blender -b` session is written (`tests/test_headless_blender.py`) but **skipped**:
  the manifest pins `blender_version_min = "5.2.3"` and the Blender at hand is 5.2.2 LTS. The
  minimum supported version is still an open question below, so the pin stays.
- Applying poses to bpy data is wired through one `apply_pose` hook, but bone mapping for
  non-baseline rigs, the conformance report UI, proportion fit, keyframe reduction, the debug
  overlays and launching the daemon as a subprocess are stubs or absent.
- `PushCalibration` has a builder but no UI; camera sources are a plain text field until the
  external capture system's listing is defined.
- The addon is not yet packaged as an extension zip, and its version is not yet tied to the
  protocol version.

## Open questions
- Distribution of the daemon binary (bundled vs download vs user-built)?
- Should live capture require a modal operator, or can Blender's app timers suffice for update rates?
- Minimum Blender version to support?
- Remote daemon (another machine with a GPU) in scope? It affects security and latency.
