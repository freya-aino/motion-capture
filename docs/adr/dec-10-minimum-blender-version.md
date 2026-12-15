# DEC-10 — the manifest pins Blender 5.2.2, the version the baseline was extracted from

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-07 · Gates: `ADD-1`, `RIG-7` · Supersedes: — · Superseded-by: —

## Context

The addon's manifest pinned a minimum Blender version, and the headless session test — the
addon's only real-consumer coverage — was skipped because the installed Blender did not match it.

## Options measured

| Option | Outcome |
| --- | --- |
| Extract the rest pose from the Blender at hand, compare it against the shipped rig file, and lower the pin to that version if identical | Taken as a procedure; its result was better than the procedure assumed |
| Raise the pin to the installed version | Rejected: it would tell a user on 5.2.2 to upgrade for a baseline their own Blender produced |

## Decision

The manifest pins **5.2.2** — the version [`rest_pose.toml`](../../crates/mocap-rig/data/rest_pose.toml)
records the baseline was extracted from. Raising the pin requires a **re-extraction**, not a
string edit: a test fails if the manifest's minimum excludes the version `rest_pose.toml`
records.

## Consequences

- The headless Blender session un-skipped, which is what `ADD-1` was for.
- The re-extraction ran on **5.2.3** (the installed version, caught by `CLI-3` after `ADD-1`'s
  reasoning had said 5.2.2) and reproduced the baseline **byte-identically**. That is a stronger
  finding than the procedure asked for: the Rigify meta-rig is stable across 5.2.2 → 5.2.3,
  which is what `RIG-7` wanted to know.
- An earlier version of the test compared only the version *series*, which is exactly what let
  the third digit drift unnoticed.

## Residual

**5.2.2 produced the data and has never hosted the addon.** Every headless session in this
workspace has run on 5.2.3. The pin is therefore a claim about a version nothing has tested,
justified by a byte-identical baseline rather than by a run.
