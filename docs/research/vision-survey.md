# Survey: vision backbones and heads (CNNs and transformers)

Status: draft · Owner: freya · Last revised: 2026-11-06

Scope and caveats: read from search results (abstracts, project pages, leaderboards), no full papers, nothing run by us. Numbers come from different training recipes and latency setups (many on phones), so they are for orientation only; **our own benchmark on wgpu decides** (see "What we do next"). Decision record: [mocap-vision](../../crates/mocap-vision/SPEC.md), [mocap-burn](../../crates/mocap-burn/SPEC.md).

## Decision: the most robust real-time system wins
*Criterion (set by the project)*: for Live, prefer the **most robust real-time system**, whatever its architecture. If DINO is the most robust, it is DINO; if a ViT, a ViT; if a CNN, a CNN. Architecture class is not a goal. Selection is by measured robustness under the Live budget.

### What the evidence says
- **Robustness is mostly pretraining and recipe, not architecture class.** With matched training, ViTs keep an edge on out-of-distribution sets (ImageNet-C/A/Stylized, per [Bai et al.](https://arxiv.org/pdf/2206.03452) as cited there), but the same paper line shows a redesigned CNN can match or beat a ViT, a ConvNeXt beats same-size baseline ViTs yet trails a modern-recipe transformer (DeiT3) in [CNS-Bench](https://arxiv.org/html/2507.17651v1), and [OOD-CV-v2](https://arxiv.org/pdf/2304.10266) reports CNNs and transformers degrade about the same on occlusion and other nuisances. Secondary sources were mixed in quality.
- **No source benchmarks DINOv2/DINOv3 against ConvNeXt on occlusion or blur.** The claim "DINO features are the most robust" is therefore a strong prior (large-scale self-supervised pretraining, [dense features meant for light adapters](https://github.com/facebookresearch/dinov3)), not a measured fact for our failure modes.
- **Real-time DINO-based systems exist.** [DEIMv2](https://arxiv.org/pdf/2509.20787) builds real-time detectors on DINOv3 features with a Spatial Tuning Adapter, and its ultra-light sizes fall back to a pruned HGNetv2 CNN. Its [model zoo](https://github.com/Intellindust-AI-Lab/DEIMv2) lists COCO AP/latency of 38.5 / 2.13 ms (Pico), 43.0 / 2.32 ms (N), 50.9 / 5.78 ms (S), 57.8 / 13.75 ms (X); these are the authors' numbers, not optimised for flash attention and with inconsistent GFLOPs across mirrors. [RF-DETR](https://arxiv.org/pdf/2511.09554) independently found DINOv2 the best backbone it tried.
- **Real-time SMPL-X with a ViT-S backbone exists.** [Multi-HMR](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03364.pdf) with ViT-S at 448x448 runs real time (about 30 fps on a V100; one summary says 28 ms), while ViT-L at 896x896 runs at about 5 fps.
- **Pose under occlusion**: [ViTPose](https://arxiv.org/pdf/2204.12484) reports over 10 AP gain on OCHuman val versus prior complex methods without occlusion-specific design. No controlled RTMPose-vs-ViTPose occlusion comparison was found; leaderboard figures were unreliable.

### Conclusion
The evidence favours **DINO-pretrained backbones as the primary Live candidates** (DINOv3 small models: ViT-S/16, or the ConvNeXt-T/S distilled from the same teacher), because pretraining scale is the best-supported robustness lever and real-time systems built on them exist. Whether the ViT or the distilled-ConvNeXt form wins is decided by the bake-off below, not by preference. Non-DINO CNNs (RepViT, MobileNetV4, ConvNeXt V2) are controls and the fallback if DINO fails the budget or licence. DINOv2 (reported Apache-2.0) is the licence fallback.

### Bake-off protocol (the gate)
Candidates: DINOv3 ViT-S/16, DINOv3 ConvNeXt-T and -S, DINOv2 ViT-S/14, ConvNeXt V2 (control), RepViT or MobileNetV4 (control), a DEIMv2-style pruned HGNetv2 (speed floor). Same heads, adapter, data, schedule and fine-tuning recipe for all.
- **Accuracy**: COCO-WholeBody keypoints, COCO person masks, OCHuman (occlusion), SMPL-X body error on the chosen benchmark.
- **Robustness**: the same metrics under corruptions that match our failure modes (motion blur, low light, sensor noise, compression, defocus, partial occlusion and out-of-frame), at several severities. Report relative AP (corrupted / clean) and the worst case over corruptions, plus temporal keypoint jitter and track stability on video.
- **Real time**: p50/p99 latency, VRAM and GPU/CPU use on the reference machine, on wgpu, at capture rate with the Live budget (20 %) enforced, including the whole shared-backbone cascade.
- **Selection rule**: among candidates that meet the budget, take the highest worst-case robustness whose clean accuracy is within a set margin of the best; tie goes to lower p99 latency. Licence must pass the audit.
- Check Burn/CubeCL op coverage and attention efficiency first; a candidate that cannot run efficiently on wgpu is out regardless of accuracy.

Open items for that gate: the DINOv3 licence against GPL-3.0, wgpu attention performance, and whether Meta's distilled ConvNeXts keep DINOv3's dense-feature quality.

## CNN backbones
| Family | Notes from the sources | Fit |
| --- | --- | --- |
| [RepViT](https://arxiv.org/pdf/2307.09283) (CVPR 2024) | Mobile CNN modernised from a ViT perspective; reports >80 % ImageNet top-1 at 1.0 ms on iPhone 12 (M1.0) and 83.7 % at 2.3 ms for the largest variant; trained with distillation from a RegNetY-16GF teacher | **Live tier candidate**: pure-conv inference, re-parameterisable |
| [MobileNetV4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05647.pdf) (ECCV 2024) | Universal mobile family; cited at 79.9 % in a follow-up comparison | Live tier candidate; depthwise-heavy, so wgpu depthwise performance matters |
| [FastViT](https://openaccess.thecvf.com/content/ICCV2023/papers/Vasu_FastViT_A_Fast_Hybrid_Vision_Transformer_Using_Structural_Reparameterization_ICCV_2023_paper.pdf) (ICCV 2023) | Hybrid with structural re-parameterisation; 83.9 % with MA36, 1.9x faster than an optimised ConvNeXt-B on iPhone 12; tuned for Apple hardware | Hybrid (attention), less aligned with CNN-first; low priority |
| [iFormer](https://arxiv.org/html/2501.15369v1) (ICLR 2025) | ConvNet-transformer hybrid; 80.4 % at 1.10 ms on iPhone 13 | Hybrid; reference only |
| ConvNeXt / ConvNeXt V2 | Already used in the prototype (V2-atto). The search surfaced only ConvNeXt-Tiny as a reference: 82.7 %, 28.6M params, 7.4B MACs | **Transfer tier and the tier we already port**; strong pretrained weights; fine-tuning recipe known |

Re-parameterisation (RepViT, FastViT, RepVGG-style) trains with multi-branch blocks and folds them into plain convolutions at export, which suits fixed Live inference on wgpu and quantisation.

## Transformer backbones (fine-tuning candidates)
| Family | Notes from the sources | Fit |
| --- | --- | --- |
| [DINOv3](https://github.com/facebookresearch/dinov3) (Meta) | Self-supervised; 5 ViTs (S/S+/B/L/H+) and 4 ConvNeXts (T/S/B/L) distilled from a ViT-7B (S/16 21M, B/16 86M); high-resolution dense features meant for lightweight adapters; Gram anchoring against dense-feature degradation. Custom **DINOv3 License**: commercial use allowed, redistribution of weights, code or derivatives must carry the licence terms | **Top Transfer candidate and teacher**; also the ConvNeXt students for Live. Licence must be checked against GPL-3.0 |
| DINOv2 (Meta) | Predecessor; Apache-2.0 per a source; used as the backbone in [RF-DETR](https://arxiv.org/pdf/2511.09554), where it beat the other backbones tried (by 2 % over CAEv2) | Permissive fallback with S/B/L sizes |
| [Sapiens](https://arxiv.org/html/2408.12569v3) (Meta, ECCV 2024) | Human-centric foundation model: pretrained on 300M in-the-wild human images; 0.3B to 2B parameters; native 1K resolution; tasks: 2D pose, body-part segmentation, depth, surface normals; improves with scale | Best human-specific features for Transfer and as teacher; heavy; **licence not found, check before use** |
| [ViTPose / ViTPose++](https://arxiv.org/abs/2212.04246) (TPAMI) | Plain non-hierarchical ViT scaled from about 20M to 1B for pose; knowledge transfer from large to small via a knowledge token; ++ adds a mixture-of-experts factorisation across body, whole-body and animal pose with no extra inference cost | Keypoint head reference for Transfer; licence to check |
| [RF-DETR](https://github.com/roboflow/rf-detr) (Roboflow) | DETR detector on a DINOv2 backbone, NAS-tuned; the 2XL reports 78.5 AP50:95 at 17.2 ms (T4, TensorRT, FP16); a segmentation variant is claimed (vendor figures) | Detection reference if a transformer detector is wanted; vendor numbers |
| Hiera (SAM 2's backbone) | Fewer parameters than SigLIPv2 yet considerably slower in the RF-DETR comparison, since flash-attention latency was not considered | Not recommended for speed |
| EfficientViT / FastViT / iFormer | Efficient hybrids; the search found no usable dense-prediction comparison for EfficientViT | Reference only |

**Fine-tuning approaches** to support in `mocap-train`: (a) the existing two-step recipe (freeze backbone, train head; then unfreeze at lower lr), (b) frozen backbone plus lightweight dense adapters (the DINOv3 usage pattern), (c) low-rank adapters for large ViTs when VRAM is tight, (d) distillation from ViT teachers to CNN students.

**Costs and risks**: attention memory and time grow with token count (high-resolution Sapiens-style inputs are far outside the Live budget); op coverage in Burn/CubeCL for multi-head attention, rotary or relative positional embeddings and efficient attention kernels is unverified; licences differ per family and must be audited (DINOv3 custom, Sapiens unknown, SMPL-X non-commercial).

## Detection and instance segmentation
- **[RTMDet-Ins](https://github.com/open-mmlab/mmdetection/blob/3.x/configs/rtmdet/README.md)**: real-time CNN detector with an instance-segmentation head; COCO mask AP 38.7 (s) / 42.1 (m) / 43.7 (l) / 44.6 (x) at 640 input (all COCO classes, not person-only). The paper reports it beating YOLOv5-seg-x by 3.2 AP while real-time ([paper](https://arxiv.org/pdf/2212.07784)). **Primary reference for our segmentation head.**
- **YOLO11**: widely used for segmentation and pose ([overview](https://learnopencv.com/yolo11/)); the Ultralytics code is AGPL, which conflicts with the licence audit already in the roadmap, so we port ideas (C2f, SPPF, which the prototype already uses) not code. A vendor article claims RF-DETR Segmentation beats the largest YOLO11 ([source](https://roboflow.com/blog/train-yolo11-segmentation)); it is transformer-based and vendor-reported.
- No per-class (person) mask numbers were found for any of them; we measure on the COCO person class ourselves.

## Whole-body keypoints
- **[RTMW](https://arxiv.org/pdf/2407.08634)** (2024, builds on RTMPose; adds an FPN and a hierarchical encoding module): RTMW-l reaches 70.2 AP on COCO-WholeBody, reported as the first open-source model above 70; m/l/x variants; 3D variant on H3WB. Covers body, hands and face in one model, which is exactly our keypoint head. The convolutional character is my reading of the RTMPose lineage (CSPNeXt backbone, coordinate-classification decoding); the search did not state it.

## SMPL-X recovery
- **[Multi-HMR](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03364.pdf)** (ECCV 2024): single-shot multi-person whole-body (SMPL-X body, hands, face); family over resolutions and backbone sizes; the smallest variant reported real-time on a standard GPU. Its backbones are ViTs, so we adopt its **head design** (person-centre detection, per-person SMPL-X prediction) on our CNN backbone and measure the gap.
- **[OSX](https://openaccess.thecvf.com/content/CVPR2023/papers/Lin_One-Stage_3D_Whole-Body_Mesh_Recovery_With_Component_Aware_Transformer_CVPR_2023_paper.pdf)** (CVPR 2023, one-stage, component-aware), **[SMPLer-X](https://arxiv.org/pdf/2309.17448)** (scaling data and model size) and its follow-up SMPLest-X: accuracy references and possible Transfer-tier **teachers** for distillation, subject to licence.
- No CNN-based whole-body SMPL-X method competing with these was found. This is the main risk of a CNN-first stance and is an explicit open question.

## What makes sense for this project
| Role | Transfer tier | Live tier |
| --- | --- | --- |
| Backbone | DINOv2/DINOv3 ViT-B/L or ConvNeXt V2, fine-tuned; Sapiens as a human-specific option, chosen by measurement | **Chosen by the robustness bake-off**; shortlist led by DINOv3 ViT-S/16 and DINOv3 ConvNeXt-T/S; RepViT/MobileNetV4 as controls |
| Segmentation head | RTMDet-Ins-style (or a transformer detector if it measures better) | RTMDet-Ins-style, run every N frames |
| Keypoints | RTMW-style; ViTPose++-class head as an accuracy option | RTMW-style small |
| SMPL-X head | Multi-HMR-style on the Transfer backbone | Same head, small, distilled |
| Teachers | ViT models (Sapiens, SMPLer-X, DINOv3-7B-derived), licence permitting | n/a |

1. **Shared backbone across tasks** with multi-scale features computed once per frame, reused by RoI-aligned heads; high-resolution re-runs only for hand/face crops.
2. **Two tiers per model** ([modes](../modes.md)); Live students are Meta-distilled DINOv3 small models fine-tuned for our tasks where the licence allows, otherwise distilled by us from the Transfer teacher.
3. **Training**: distillation, re-parameterisation (CNN candidates), f16 then int8 for Live.
4. **Licences**: port architectures, not AGPL code; audit DINOv3, Sapiens, ViTPose, OpenMMLab-derived code and weights, SMPL-X and datasets before use.

## What we do next
- Run the bake-off above on wgpu on the reference machine (latency p50/p99, VRAM, GPU %, depthwise-conv and attention throughput) before choosing the Live backbone (M2 spike, part of the Live budget gate).
- Measure the ViT-vs-CNN gap on SMPL-X, whole-body keypoints and person segmentation under equal training budgets, and at what size ViTs stop fitting even the Transfer budget.
- Check Burn/CubeCL support for attention (multi-head, flash-style), rotary/relative embeddings and large-token inference.
- Check op coverage in Burn/CubeCL for the chosen CNN blocks (depthwise conv, LayerNorm, GELU, GRN, RoIAlign).
