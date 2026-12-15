# DEC-9 — one daemon process, threads and bounded channels, no async runtime

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `DMN-3` · Supersedes: — · Superseded-by: —

## Context

Two architecture questions, asked together because they have one answer:

1. one daemon process hosting both systems, or separate extraction and mapper processes by
   default? The Perception Stream already allows the split, so this is about the default, not
   about whether it is possible.
2. an async runtime (tokio) or plain threads plus channels, given a GPU-bound workload?

This decision is the clearest instance of what [DEC-15](dec-15-decision-records.md) was written
to stop. Its answer was written in the integration plan's recommendation column, it **shipped**
in `mocap-daemon`, and [architecture.md](../architecture.md) went on listing both halves as open
questions — for eight days, across five documents.

## Options measured

| Option | Outcome |
| --- | --- |
| One process; pipelines as independent tasks over bounded channels; no async runtime | Taken — and it is what landed |
| Separate extraction and mapper processes by default | Rejected as a *default*. The Perception Stream keeps it available, and the cost of the split (a second GPU context, a serialisation hop per frame) buys isolation nothing has asked for yet |
| tokio | Rejected: the workload is GPU-bound and the daemon owns a single submission queue. An async runtime adds a scheduler above work that is already serialised by that queue, and a dependency to every crate that touches the socket |

## Decision

One Rust process owns the GPU contexts, the models and the simulation. Pipelines inside it run as
independent threads connected by **bounded** channels, with back-pressure as specified in
[architecture.md](../architecture.md) — drop-oldest and degrade in Live, block in Transfer. No
async runtime.

## Consequences

- Closes both architecture open questions and `DMN-3`, which was only ever "the decision,
  recorded".
- Revisit **only if the GPU submission queue forces it** — that is the stated trigger, and it is
  a measurement, not a preference.
- Remote daemon support (still open, in the addon's spec) inherits the single-process shape: a
  remote daemon is this process on another host, not a different architecture.

## Residual

The back-pressure policy is implemented and tested against a scripted load profile (`DMN-5`), not
against a real capture device. Nothing here has been measured under a real GPU queue, so the
trigger for revisiting it cannot yet fire.
