# DEC-30 — no engine is named yet, and "engine-ready" is an unbacked claim

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `IO-3`, `IO-4`, `RET-5` · Supersedes: — · Superseded-by: —

## Context

Three items wait on one answer, and each says so in its own words: `IO-3` (an FBX writer) is
"gated on which engine is supported first: the delivery path (streamed feed, glTF clips, FBX)
follows from that answer rather than preceding it"; `IO-4` needs one engine named to import a clip
at all; `RET-5` (corrective shape keys) must be "exported, baked into weights, or omitted — with
the engine-support answer that drives it".

Against that, [modes](../modes.md) states Live's target as "**Game engine**, engine-ready export",
and promises a skeleton "mappable to engine humanoid rigs (Unity Humanoid / Unreal mannequin)".
**No engine has ever imported anything from this workspace.** `IO-4`'s own row says it: "The
Blender test is a real consumer; no engine is."

## Options measured

| Option | Outcome |
| --- | --- |
| **Defer; Blender stays the only consumer** | Taken. It is the only position the evidence supports — Blender is tested and no engine is |
| Godot, via glTF clips | **pending** as a comparison: `mocap-io` already writes glTF 2.0 `.glb` clips of the Canonical Rig and Godot imports glTF natively, so this is the cheapest route to `IO-4` and needs no new writer. Nothing in this repository has tested it |
| Unity, via glTF clips | **pending**: glTF needs a third-party importer, and Unity's humanoid retargeting may fight the Canonical Rig's no-twist-bone contract. Untested |
| Unreal, via FBX | **pending**: requires writing `IO-3` before anything can be tested at all, which is the most expensive order |

## Decision

No engine is named. `IO-3`, `IO-4` and `RET-5` stay blocked, and their dependency column names
**this record** rather than the word "decision" — so the blocker is citable and reopening it is one
edit.

The claims in [modes](../modes.md) are marked as what they are: a design intention that nothing has
tested. They are not deleted, because the design really is shaped around engine delivery — the
no-twist-bone skeleton, the ARKit-52 blendshapes and the write-only `.glb` exporter are all built
for it. They are qualified, because "engine-ready" asserts a result and the result is unmeasured.

## Consequences

- Deferring keeps three items blocked, and that is the cost. It is accepted rather than
  mitigated.
- `RET-5` is the one that bites hardest: corrective shape keys are "the only way to recover what
  twist bones would do", so the rig's central concession to engines has no recovery path until an
  engine is named.
- `IO-3` does not become more expensive by waiting; an FBX writer is only needed if the engine
  eventually chosen needs FBX, and deferring avoids writing one speculatively.

## Residual

Naming an engine reopens this record. When it does, the glTF route is the one with a partial
implementation behind it already, and the Unity and Unreal rows above are **pending** rather than
rejected — no comparison between the three exists in this repository, and
[DEC-15](dec-15-decision-records.md)'s residual says not to invent one.
