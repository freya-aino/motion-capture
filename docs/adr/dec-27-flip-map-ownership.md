# DEC-27 — keypoint flip maps live in `mocap-core`, one per topology

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-11 · Gates: `CORE-9`, `VIS-5` · Supersedes: — · Superseded-by: —

## Context

A ratification, in the manner of [DEC-14](dec-14-inline-armature.md): the ruling was taken in code
and the question went on being asked beside it.

[open-questions](../open-questions.md) carried "Where the keypoint-flip index maps belong: per
dataset in `mocap-data`, or with the topologies in `mocap-vision`. (mocap-data)" — two options and a
stated leaning. **All three are wrong.** `CORE-9` moved the maps to `mocap_core::flip`, beside the
`topology` name lists they are derived from; `mocap-vision` keeps only `flip_map_for(OutputSet)`
and re-exports the rest. The reasoning is written out at length in `mocap-vision`'s spec and was
never carried back to the question.

## Options measured

| Option | Outcome |
| --- | --- |
| **`mocap_core::flip`**, beside the name lists | Taken by `CORE-9`. A flip map is a function of the name at each index and of nothing else, so it belongs with the names. 18 of 21 tests moved and all four properties were re-asserted over 9 topologies |
| Per dataset in `mocap-data` | Rejected, and tested rather than assumed: the question that would overturn it — could two datasets share a topology and need different maps? — was asked and answered no |
| With the topologies in `mocap-vision` | Rejected by `CORE-9`'s move. `mocap-vision` holds heads and output sets, not name lists |

## Decision

`mocap_core::flip` owns the maps, one **per topology**, derived from the name lists via four
declared side conventions. `mocap-vision` retains exactly one thing `mocap-core` cannot express:
`flip_map_for(OutputSet)`, which keys a map by what a head emits.

## Consequences

- A flip map is correct for a dataset only if that dataset's keypoint order really is the topology
  it claims, which is what `mocap-data`'s `DATA-2` layout guards check on arrival. The flip map and
  the layout guard are a pair, and neither is sufficient alone.
- The question is deleted from [open-questions](../open-questions.md) rather than answered there.
  A leaning of "(mocap-data)" survived in that file for as long as it did because nothing tied it
  to the code that had already contradicted it.

## Residual

None. The move landed, the properties are asserted over every topology, and the one part that
stayed in `mocap-vision` is documented where it lives.
