# DEC-14 — `SessionOptions::target` carries an inline armature, not a path

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-08 · Gates: `CORE-13`, `DMN-19` · Supersedes: — · Superseded-by: —

## Context

`CORE-13` was **implemented inline and the ruling was taken without an owner** — the code decided
it. This record exists to state the decision rather than to ask it, which is why its `Decided`
date is the day `CORE-13` landed and its revision date is the day it was written down.

## Options measured

| Option | Outcome |
| --- | --- |
| An inline armature in `SessionOptions::target` | Taken. Measured: **6 709 bytes** of CBOR for a 55-bone armature, **6 800** for the whole `CreateSession` — 0.65 of one reference frame, sent once per session |
| A filesystem path | Rejected: it assumes the daemon shares a filesystem with the client, which **nothing else in this protocol assumes**. A remote daemon is an open question in the addon's spec, and a path would answer it by accident |

## Decision

The target armature travels inline, as bytes, in the message that creates the session. A
hand-written `Deserialize` decodes both the inline form and the diff form, so neither form's bytes
moved and both still name the key that is wrong.

## Consequences

- No cap is declared on the armature's size. `CORE-4`'s inline budget
  deliberately does **not** extend to it: that caps latents because a latent rides in **every
  frame**, and an armature is sent once. An armature in a per-frame message would reopen this.
- **Overturn this and the wire format changes.** It is cheap now and expensive the moment a client
  outside this repository speaks the protocol — which is the same timing argument as
  [DEC-12](dec-12-contact-slots.md), from the other side.

## Residual

None outstanding. `DMN-19` carries the daemon half — advertising the capability in the handshake —
and is ordinary work.
