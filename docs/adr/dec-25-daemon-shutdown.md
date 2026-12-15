# DEC-25 — a daemon is stopped over the protocol, not by a signal

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `CLI-7` · Supersedes: — · Superseded-by: —

## Context

Nothing stops a daemon cleanly. `CLI-7` recorded the cause as the unwritten dependency rule, which
[DEC-23](dec-23-dependency-policy.md) has now removed — so the question is no longer whether a
dependency is allowed but whether one is wanted.

Two facts set the shape of the answer, both read from the code rather than the prose:

- The addon's only stop path is a signal. `DaemonClient.stop` calls `process.terminate()` and then
  `process.kill()` if it will not go — SIGTERM, then SIGKILL. The daemon handles neither, so the
  Stop button is a kill, and `test_the_addons_stop_signals_the_daemon_and_leaves_the_socket_behind`
  asserts exactly that consequence.
- The daemon already understands `Shutdown` on the wire. Nothing sends it.

There is also an asymmetry next door. The addon's two readiness predicates are not equivalent:
`tcp_ready(host, port)` succeeds only when a loopback **connect** succeeds, while
`socket_ready(path)` is satisfied by the Unix socket **file existing** — which a stale file left
behind by a killed daemon already does. `daemon.py` names the fix itself: "a connect-based
readiness check for Unix sockets, as `tcp_ready` already does for TCP, is the addon-side fix."

## Options measured

| Option | Outcome |
| --- | --- |
| **A protocol stop**, plus the connect probe | Taken. Uses the `Shutdown` the daemon already handles, needs no dependency, and fixes the stale-socket readiness hole in the same pass |
| `signal-hook` | Rejected, though it is the only option that makes the *existing* addon path work untouched: SIGTERM would run the same cleanup. Permitted by DEC-23, not wanted |
| `libc` alone | Rejected: signal-safe handling becomes ours to get right, for a problem the protocol already solves |
| Both, protocol now and signals later | Rejected as two changes where one suffices |

## Decision

A `shutdown` subcommand in `mocap-cli` connects and sends the existing `Shutdown`, and the daemon
exits cleanly — removing its socket on the way out. The addon's `socket_ready` becomes a **connect**
probe, mirroring `tcp_ready`.

`addons/blender/mocap_blender/daemon.py` sends `Shutdown` before falling back to
`terminate()`/`kill()`. This part is **required, not optional**: without it the addon keeps using
the one path the daemon does not handle, and the decision would improve the CLI while leaving the
button that people actually press unchanged.

## Consequences

- `CLI-7` closes with no new dependency, which is a preference under
  [DEC-23](dec-23-dependency-policy.md) rather than a constraint.
- A daemon stopped this way removes its own socket, so the stale-file case the connect probe exists
  for becomes rare rather than routine — but the probe still earns its place, because SIGKILL
  remains the fallback and a crashed daemon leaves the file behind regardless.
- `test_the_addons_stop_signals_the_daemon_and_leaves_the_socket_behind` is asserting the old
  behaviour and has to be rewritten, not deleted: what it measures is still worth measuring, with
  the opposite expectation.
- SIGTERM from anything that is not the addon — a shell, a service manager, a crash — is still
  unhandled. The daemon dies without cleanup in those cases, and this record accepts that.

## Residual

The addon half cannot be verified here: there is no Blender in this environment or in CI, so the
`daemon.py` change rests on the stub suite and on `tests/test_daemon_launch.py`, which skips with a
printed reason when the real binary is not built. The CLI half is testable and is where the
acceptance criterion sits.
