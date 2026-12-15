# DEC-19 — one Canonical Rig, hub and spoke, with motion IK-replicated onto it before physics

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-11-06 · Gates: `RET-1` · Supersedes: — · Superseded-by: —

## Context

Back-filled by [DEC-15](dec-15-decision-records.md). Motion arrives from several sources
(extraction, BVH, recorded takes) and must reach arbitrary character skeletons. Retargeting every
source to every target is a product of two sets.

## Options measured

| Option | Outcome |
| --- | --- |
| One **Canonical Rig** as a hub: every source retargets *in* to it, every target retargets *out* from it | Taken. It makes the mapping cost a sum rather than a product, and gives physics exactly one skeleton to be about |
| Direct source-to-target mappings | Rejected: N×M mappings, and the physical body would have no fixed skeleton to be defined against |
| A learned topology-agnostic encoder (HuMoT-class) | Rejected on evidence: the [retargeting survey](../research/retargeting-survey.md) concludes topology-agnostic methods are unnecessary because **the topology is fixed**. The same survey records that NVIDIA's SOMA is the same hub-and-spoke design |

## Decision

One Canonical Rig: humanoid, **55 deform bones** plus 27 system bones, five-digit hands, a Faceit
face, the Rigify human meta-rig as its baseline, **no twist or helper bones** because game engines
do not accept them. It is **neutral** — `mocap-rig` depends only on `mocap-core` and is usable by
both sides of the architecture, which is what lets `mocap-vision`'s fusion route its skeleton
solve through the rig's own IK rather than a second implementation.

Motion is **IK-replicated onto the Canonical Rig before physics**, producing Canonical Motion
(joint rotations, effector tracks, contacts, confidences); physics aligns to that; post-processing
runs on the rig; retarget-out goes last.

## Consequences

- The deterministic retargeting path is the baseline **and the fallback**, which is conclusion 1
  of the retargeting survey. A learned residual (`RET-4`, R2ET-style with MeshRet-style contact
  and penetration losses) is a stage *after* it, not a replacement.
- Paired training data for that residual can be generated **by the IK retarget itself**, which is
  conclusion 4 of the survey — public data (Mixamo) uses rigs that differ from the Rigify
  baseline.
- The rig file is a shipped artefact extracted from a specific Blender, which is what
  [DEC-10](dec-10-minimum-blender-version.md) is about.
- Excluding twist and helper bones has a cost: corrective shapes on targets become an open
  question (`RET-5`).

## Residual

**No real foreign skeleton has been through retarget-in.** `RET-1` landed `incoming.rs`, and every
source in its tests is `fixture::foreign` or another clone of `Rig::canonical()`. Whether target
engines accept non-uniform bone scale is unknown — **no engine has been tested at all**. A finger
synergy model (`RIG-6`) is corpus-gated.
