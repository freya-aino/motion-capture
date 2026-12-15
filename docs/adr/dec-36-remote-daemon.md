# DEC-36 — remote daemon support is out of scope; non-loopback stays refused

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

`mocap-daemon` serves a Unix domain socket by default and offers a TCP option restricted to
loopback, with `DEFAULT_TCP_PORT` 9510. Its registry carries an unnumbered row — "**Remote daemon
support** and its security implications. Out of scope until asked for; non-loopback addresses stay
refused" — filed as needing a `decision`.

That row already states the answer. What it lacked was a record, so it stayed a question with a
leaning instead of a ruling, and the addon's spec listed the same thing as open.

The constraint that settles it is in [vision](../vision.md)'s non-goals: "Cloud service or
multi-user product; this is a local, personal toolchain."

## Options measured

| Option | Outcome |
| --- | --- |
| **Out of scope; keep refusing non-loopback** | Taken. It follows directly from the stated non-goal, and it keeps an unauthenticated control API off the network |
| Support it with authentication | Rejected for now: it means designing auth and transport security for a protocol that has none, which is a substantial surface for a personal toolchain |
| Support it unauthenticated on a trusted LAN | Rejected outright. Anything on the LAN could then start sessions and read frames, and "trusted LAN" is not a security property |

## Decision

The daemon refuses non-loopback addresses. Remote support is not a deferred feature with a design
behind it; it is out of scope, and the reopening condition is a stated need, not a convenience.

The daemon registry row's dependency column moves from `decision` to this record.

## Consequences

- The protocol stays unauthenticated, and that is *sound only because of this decision*. Any future
  remote support is a security design task first and a transport task second, and the order is not
  negotiable.
- A separate capture box, or running the daemon on a stronger machine, is not supported. That is a
  real limitation for a multi-camera setup, where the cameras and the GPU may not want to be in the
  same place.
- The addon's spec stops listing remote support as open.

## Residual

Multi-camera capture is the case most likely to reopen this. `VIS-1`'s fusion assumes frames from
several cameras arrive at one process, and nothing yet says whether one machine can carry that —
which is a question about the capture system, external to this workspace, and unanswered.
