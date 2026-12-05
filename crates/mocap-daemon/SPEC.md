# mocap-daemon

Status: draft · Owner: freya · Last revised: 2026-11-06

One Rust process owning GPU contexts, models and simulation, serving a local socket (Unix domain socket / named pipe, TCP loopback option).

- Protocol: Perception Stream messages ([mocap-core](../mocap-core/SPEC.md)) plus a control API: sessions, config, start/stop capture, recording, take loading, style (`s`, text, camera), retarget and bake requests, shutdown. Handshake exchanges schema versions and capabilities; incompatible majors are refused.
- Pipelines run as tasks connected by bounded channels: `capture → extraction → (record) → mapper → retarget → client`. Back-pressure: drop oldest in Live mode, block in Transfer mode.
- Extraction and the policy may share one wgpu device through a single submission queue owned by the daemon.
- Client: [Blender addon](../../addons/blender/SPEC.md). Process model details: [architecture](../../docs/architecture.md).

## Modes and budget governor
Sessions are created with `mode = transfer|live`. Live sessions run a **budget governor**: it samples GPU/CPU/VRAM use and frame time, reserves VRAM up front for the chosen model tier (refusing a tier that does not fit), and steps the quality ladder when the 20 % cap or the frame deadline is at risk. It exposes current use and tier to clients. Transfer sessions are jobs with progress events and cancellation. See [modes](../../docs/modes.md).

## Output targets
Transfer jobs deliver to Blender (baked animation priors via the addon). Live sessions additionally expose an **engine output**: a streamed pose/blendshape feed (fixed rate, timestamped, engine-agnostic) for an engine-side plugin, and a clip recorder writing glTF animation. See [modes](../../docs/modes.md).

## Open questions
- Single process vs separate extraction and mapper processes.
- Async runtime (tokio) vs threads and channels.
- Remote daemon support and its security implications.
