# Survey: learned motion retargeting

Status: draft · Owner: freya · Last revised: 2026-11-06

Scope and caveats: read from abstracts, model cards and project pages only; no full papers read, no code run. Real-time performance is not reported by any of the papers below, so Live viability needs a spike. Motivation: the limits of hand-written IK retargeting (contact loss, interpenetration, semantics across different proportions). Decision record: [mocap-retarget](../../crates/mocap-retarget/SPEC.md).

## NVIDIA: a canonical skeleton, not a retargeting network
No dedicated NVIDIA SMPL-X retargeting network was found. NVIDIA publishes **SOMA**, a shared body layer that maps SMPL-X, MHR, Anny and its own shape model onto one canonical mesh and skeleton, recovering the shared skeleton's rotations by inverting the skinning pipeline from posed vertices, so no per-dataset retargeting step exists ([report](https://research.nvidia.com/labs/dair/soma-x/soma-x-technical-report.pdf)). **Kimodo**, a text- and constraint-driven motion diffusion model, ships on a 30-joint SOMA skeleton, a 34-joint Unitree G1 skeleton and a 22-joint SMPL-X body skeleton ([model card](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1)); the SMPL-X variant is non-commercial research use only. This is the same hub-and-spoke design as the Canonical Rig.

## Methods
| Method | Idea | Relevance |
| --- | --- | --- |
| [Skeleton-Aware Networks](https://peizhuoli.github.io/publication/skeleton-aware/) (2020) | Unpaired training; skeleton-aware pooling maps skeletons with the same overall structure into a shared latent space | Baseline; ignores geometry, so no contact or penetration handling |
| [Neural Kinematic Networks](https://arxiv.org/pdf/1804.05653) (2018) | RNN with differentiable FK layer and cycle consistency | Same topology only; historical |
| [R2ET](https://arxiv.org/abs/2303.08658) (2023) | Skeleton-aware and shape-aware residual modules blended by a gate; single pass, no post-processing; code released | **Best fit**: a learned correction on top of a base retarget |
| [MeshRet](https://arxiv.org/abs/2410.20986) (NeurIPS 2024) | Dense geometric interaction field between body parts to prevent self-interpenetration and preserve contacts; code released | Contact and penetration losses; needs character meshes at training time |
| [HuMoT](https://ar5iv.labs.arxiv.org/html/2305.18897) (2023) | Topology-agnostic transformer autoencoder conditioned on a skeleton template | Unseen topologies; not needed, our topology is fixed |
| [PALUM](https://arxiv.org/html/2601.07272) (2026) | Part-based attention with cycle consistency | Code not released; real-time not stated |
| [Motion2Motion](https://arxiv.org/pdf/2508.13139) (SIGGRAPH Asia 2025) | Training-free, sparse bone correspondence plus a few example motions | For odd topologies and cross-species; not needed for humanoids |
| [ReActor](https://arxiv.org/abs/2605.06593) (2026) | Retargeting inside physics simulation jointly with an RL tracking policy | Robot-oriented; no code linked |

Robot-focused work ([GMR](https://arxiv.org/html/2510.02252v1), [neural retargeting for humanoid whole-body control](https://arxiv.org/html/2603.22201v1)) is mostly IK-based or about robot feasibility and is out of scope.

## Conclusions
1. Keep the Canonical Rig and IK retarget as the deterministic baseline and fallback.
2. Add a learned residual stage after it (R2ET-style), trained with contact and penetration losses (MeshRet-style).
3. Topology-agnostic methods are unnecessary; the topology is fixed.
4. Public data (Mixamo) uses rigs that differ from the Rigify baseline; generate paired data from the IK retarget.
5. Audit licences before training on or shipping anything derived from non-commercial data or models.
