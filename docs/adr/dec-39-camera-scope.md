# DEC-39 — RGB only, from any source meeting the capture contract

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

What hardware extraction targets had never been stated, while the stack was being built as though
the answer were obvious. The capture system itself is external to this workspace and already
contracted: it delivers intrinsics-corrected, timestamped frames with extrinsics and a session
clock.

The project's premise is a cheap alternative to commercial motion capture, and nothing in the
workspace has yet seen a real frame from any camera.

## Options measured

| Option | Outcome |
| --- | --- |
| **RGB only**, any source meeting the capture contract | Taken. Webcams, phones, capture cards — the contract, not the device, is what extraction depends on |
| RGB with depth as an optional channel | Rejected for now. Depth would help fusion and absolute scale materially, and that is the argument for reopening it; it forks the extraction stack, the noise profiles and the fusion mathematics, none of which is validated on RGB yet |
| Defer until a camera exists | Rejected: it leaves `mocap-vision`'s input assumptions unstated, which is the thing this record exists to fix |

## Decision

Extraction consumes RGB. A camera is supported if the capture system can deliver corrected,
timestamped frames and extrinsics for it; no device is named, and none is excluded on brand.

## Consequences

- Absolute scale stays a monocular-lift and multi-view problem rather than something a sensor
  provides. `VIS-1`'s confidence-weighted DLT and the rig skeleton solve carry it.
- Depth is not designed around. Adding it later means a second measurement model in fusion, not a
  flag — which is why this is a decision rather than a default.
- The noise profiles `DEC-6` made declare their units are RGB-derived assumptions, and remain
  unvalidated against any real camera.

## Residual

The capture contract has never been exercised. "Any source meeting the contract" is a claim about
an interface nothing has implemented — no real intrinsics, no real extrinsics, no real clock — so
this decision bounds the design without yet being tested by a single frame.
