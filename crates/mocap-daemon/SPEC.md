# mocap-daemon

Status: implemented (CPU reference pipeline) · Owner: freya · Last revised: 2026-12-05

One Rust process owning GPU contexts, models and simulation, serving a local socket (Unix domain socket / named pipe, TCP loopback option).

- Protocol: Perception Stream messages ([mocap-core](../mocap-core/SPEC.md)) plus a control API: sessions, config, start/stop capture, recording, take loading, style (`s`, text, camera), retarget and bake requests, shutdown. Handshake exchanges schema versions and capabilities; incompatible majors are refused.
- Pipelines run as tasks connected by bounded channels: `capture → extraction → (record) → mapper → retarget → client`. Back-pressure: drop oldest in Live mode, block in Transfer mode.
- Extraction and the policy may share one wgpu device through a single submission queue owned by the daemon.
- Client: [Blender addon](../../addons/blender/SPEC.md). Process model details: [architecture](../../docs/architecture.md).

## Transports and the default port
A session is reached over a Unix domain socket (default path `$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir; `DaemonConfig::default_socket`) or over TCP restricted to loopback. Non-loopback addresses are refused, since remote daemons are an open question below.

The TCP port is published as `mocap_daemon::DEFAULT_TCP_PORT` (**9510**), with `DaemonConfig::default_tcp()` as the loopback address. It is part of the protocol contract, not a daemon detail: a client with nowhere to learn a port from — the addon's connection panel, an engine plugin — defaults to it, so the two sides do not have to guess at each other. `DaemonConfig::tcp` stays `Option<SocketAddr>`: the daemon listens on TCP only when asked to.

## Modes and budget governor
Sessions are created with `mode = transfer|live`. Live sessions run a **budget governor**: it samples GPU/CPU/VRAM use and frame time, reserves VRAM up front for the chosen model tier (refusing a tier that does not fit), and steps the quality ladder when the 20 % cap or the frame deadline is at risk. It exposes current use and tier to clients. Transfer sessions are jobs with progress events and cancellation. See [modes](../../docs/modes.md).

## Output targets
Transfer jobs deliver to Blender (baked animation priors via the addon). Live sessions additionally expose an **engine output**: a streamed pose/blendshape feed (fixed rate, timestamped, engine-agnostic) for an engine-side plugin, and a clip recorder writing glTF animation. See [modes](../../docs/modes.md).

## Verification
- **Causality gate** (`causality` module, `tests/causality.rs`): the check [modes](../../docs/modes.md) requires of every Live model — perturb frame *t + k* and the output at *t* must not change for *k >* the declared lookahead. It is a reusable harness over `pipeline::Stages`, not a test of one model: a future Live model is covered by pointing `DaemonConfig::stages` at its factory. Outputs are matched by the frame they claim to describe, so added latency is not mistaken for lookahead, and the default tolerance is exactly zero because causality implies identical output, not merely close output. Today's Live path (`CanonicalMapper` over `LiveSolver`) holds at tolerance zero, with one and with several tracks per frame, at `s = 0` and at `s = 1` with squash/stretch.
- **Determinism**: a Take through a Transfer job twice gives bit-identical poses, and at `s = 0` the mapper's style step is exactly the unstyled path (plain solve plus the rig's channel clamp) — `s = 0` is physical realism, so it must be a no-op rather than a small perturbation.
- **Back-pressure**: both policies are asserted at the queue level, including the boundary where the queue is exactly full (Live drops exactly one and stays at capacity; Transfer blocks, preserves order and never drops), and again at the session level through the mode.
- **Budget governor**: the quality ladder's floor and ceiling, recovery requiring sustained headroom, the evaluation interval as a rate limit, VRAM-only pressure, tier reservation at the exact cap, and that a ladder step reaches the extraction stage and the frame metadata.
- **Protocol**: `tests/protocol.rs` over real sockets; the handshake, version negotiation in both directions and the request/event interleaving also have unit coverage against a scripted peer.

## Open questions
- `ServerMessage::Refused` carries free text only, so a client can classify a refusal only by matching on its wording — the Blender addon currently looks for the substring "incompatible", which breaks silently the moment the message is reworded. A `RefusalKind` discriminant alongside `reason` belongs in [mocap-core](../mocap-core/SPEC.md)'s protocol; the daemon would populate it in the handshake.
- Single process vs separate extraction and mapper processes.
- Async runtime (tokio) vs threads and channels.
- Remote daemon support and its security implications.
