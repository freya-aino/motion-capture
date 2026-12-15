# DEC-7 — the wire encoding stays serde + CBOR

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `CORE-2` · Supersedes: — · Superseded-by: —

## Context

The oldest open question in `mocap-core`: what the Perception Stream and the daemon protocol are
encoded as. A pure-Python client (the Blender addon) is a first-class consumer, which bears on
the answer more than throughput does.

## Options measured

| Option | Outcome |
| --- | --- |
| Keep **serde + CBOR** | Taken. Measured: a reference frame is **10 399 bytes**, 39 µs to encode and 59 µs to decode — about **0.6 % of one core at 60 fps** |
| A zero-copy schema (flatbuffers/capnp class) | Rejected: it would discard a written, cross-checked hand-written Python decoder for an unmeasured gain |

## Decision

serde + CBOR, with the addon's pure-Python codec cross-checked against `ciborium`.

## Consequences

- Closed the oldest open question in `mocap-core`.
- An encode/decode cost test exists, so a future change to this is a measurement rather than an
  argument.
- [DEC-14](dec-14-inline-armature.md) inherits the consequence: because the encoding is CBOR and
  a 55-bone armature is 6 709 bytes of it, an inline armature was affordable.

## Residual

None. The measurement is in `mocap-core`'s README and pinned by a test.
