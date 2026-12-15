# DEC-31 — per-platform daemon binaries ship inside the extension

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `ADD-13` · Supersedes: — · Superseded-by: —

## Context

[DEC-18](dec-18-addon-process-boundary.md) made the addon pure Python talking to a standalone Rust
daemon, so that it installs with no build step and no PyO3. That promise holds for the addon and
stops at the daemon, which is a compiled binary that has to arrive somehow.

What ships today is the weakest option. `addons/blender/SPEC.md` states it plainly: "The daemon
binary is distributed separately; the addon preferences hold a path to it and nothing is fetched or
checksummed (there is no binary to fetch yet)." `ADD-4` (packaging) has landed as an extension zip
with its version tied to the protocol, and the daemon is not in it.

## Options measured

| Option | Outcome |
| --- | --- |
| **Per-platform binaries inside the extension** | Taken. The no-build-step promise then holds end to end, which is the whole point of DEC-18 |
| Separate install, addon points at a path | Rejected — and it is what ships now. `ADD-5` already launches the daemon from `daemon_path`, so the mechanism stays; what changes is that a default path exists |
| Build from source with cargo | Rejected: it requires a Rust toolchain on the user's machine, which is the thing avoiding PyO3 was meant to prevent |

## Decision

The extension carries a daemon binary per supported platform, and the addon's `daemon_path`
preference becomes an **override** rather than the only way to find one. The preference is kept:
`tests/test_daemon_launch.py` launches a real binary by path, and a developer build must stay
reachable.

This is new work. It is filed as **`ADD-13`** in `addons/blender/SPEC.md` and ordered in the
[integration plan](../integration-plan.md), because `ADD-4` is closed and a decision that gates
nothing orders nothing.

## Consequences

- A release pipeline per platform is now required, and none exists. This is the real cost, and it
  lands on a project with no release process at all.
- The extension grows by a binary per platform. Blender's extension format accommodates
  platform-specific payloads, so this is size, not feasibility.
- The spec paragraph quoted above becomes wrong when `ADD-13` lands and must be rewritten then,
  not now — it correctly describes what ships today.

## Residual

Nothing is verifiable here: there is no Blender in this environment or in CI, and no binary is
built. Both halves of this decision — that Blender accepts the payload layout, and that a launched
bundled binary behaves as `test_daemon_launch.py` expects of a path-launched one — are untested
claims until someone runs Blender.
