# DEC-11 — there is no reference machine, and a Live verdict stays *undecided*

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `CLI-2`, `DMN-15` · Supersedes: — · Superseded-by: —

## Context

[modes](../modes.md) states Live's budget as ≤ 20 % of GPU, CPU and VRAM "on a modern gaming PC".
No such machine has been named, and no machine here can measure the GPU half at all — the Vulkan
loader is absent (`libvulkan.so.1`, and `libEGL.so.1` with it), so `NN-2`'s smoke check reports 0
adapters over `Backends(VULKAN | GL)`.

This question was blocking in a way the others were not: `mocap bench --mode live` can only return
*undecided* without it, and `DMN-15` shipped off-by-default pending it.

## Options measured

| Option | Outcome |
| --- | --- |
| Leave the reference machine unconfirmed, keep the verdict *undecided*, and never quote a Live number before one exists | Taken |
| Name a machine now and measure against it later | Rejected: the budget is a ratio of that machine's capacity. Naming one before measuring makes every number in the workspace retroactively a claim about hardware nobody chose |
| Define the budget in absolute terms (ms, MB) instead of as a percentage | **Rejected, and it is the option worth recording.** It would decouple the verdict from hardware — but it changes what Live *means* in [modes](../modes.md) from "leaves the machine usable" to "hits a number", which is not the same requirement and is not the one this project has |

## Decision

No reference machine is confirmed. A Live verdict is **undecided**, not a pass and not a failure,
and nothing may quote a Live figure as a verdict until a machine exists to be a verdict about.
`mocap bench` reports unmeasured figures as *not measured*, and `CLI-2`'s exit path distinguishes
*undecided* from *failed*.

This is a decision, not a deferral: it fixes what the workspace says in the absence of a machine,
which is what was previously drifting.

## Consequences

- `DMN-15` (the Live IK re-apply) stays **off by default**, and the reason is now citable: its
  measurements support shipping it, and what is unsettled is which machine a Live verdict is
  about. That is a consequence of this record, not a pending question of its own.
- The vertical slice explicitly excludes a Live verdict, and says so at its gate.
- `CLI-2` stays open as *work*, gated on a real probe and a GPU — not on this decision. It is
  removed from the decision-blocked set.

## Residual

The moment a machine is named this record is superseded, not amended: every Live figure measured
before it becomes a figure about a machine chosen afterwards, and the supersession is where that
gets said.
