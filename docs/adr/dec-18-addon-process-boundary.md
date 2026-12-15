# DEC-18 — a pure-Python addon talking to a standalone Rust daemon, not PyO3

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: `ADD-4`, `ADD-5`, `CLI-5` · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). Blender is the Transfer target and a Live
preview client. The Rust system has to reach it somehow.

## Options measured

| Option | Outcome |
| --- | --- |
| A **pure-Python** addon speaking a socket protocol to a standalone Rust **daemon** | Taken |
| A PyO3 extension module loaded into Blender's Python | Rejected: it binds the addon to Blender's ABI and Python build, puts GPU contexts and a simulation inside Blender's process, and makes a crash in the mapper a crash in the user's unsaved scene |

## Decision

The addon is pure Python with no compiled dependency. It speaks CBOR over a local socket (Unix
domain socket or named pipe, with a TCP-localhost option) to `mocap serve`. The daemon owns the
GPU contexts, the models and the simulation; the addon owns the scene.

## Consequences

- The addon ships without a build step and installs as an ordinary Blender extension.
- It needs its **own** CBOR codec, wire framing and protocol builders in Python — written, and
  cross-checked against `ciborium`. That cost is what [DEC-7](dec-07-wire-encoding.md) weighed
  when it kept CBOR: the Python decoder already existed and a zero-copy schema would have
  discarded it.
- A second implementation of anything shared becomes a liability, and the addon's spec answers it
  the same way each time: the addon sends `Command::Bake`'s `reduce` and reads `Event::BakeKeys`
  back, and **never reduces itself**, because a second implementation of a fixed point is the one
  thing that could disagree with `mocap-retarget`'s.
- Two items exist only because of this boundary: `ADD-4` (packaging) and `ADD-5`/`CLI-7`
  (launching the daemon as a subprocess, and stopping it cleanly — nothing sends `Shutdown` and
  SIGTERM is unhandled).
- The 433-test Python suite is the price and the benefit: the `bpy`-free half runs against stubs
  in any environment, which is why it runs in CI with no Blender on the runner.

## Residual

**Daemon binary distribution is unsolved** (open in the addon's spec): the addon installs
without a build step, and the thing it talks to does not. Remote daemon support and its security
implications are open with it.
