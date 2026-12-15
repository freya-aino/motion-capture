# 03 Extraction Pipeline

Status: declarative layer, plus multi-camera fusion and per-camera tracking measured on synthetic views only; no model · Owner: freya · Last revised: 2026-12-07

## Goal
From one or more camera feeds, produce a Perception Stream ([mocap-core](../mocap-core/README.md)) with the highest fidelity the hardware allows, by extracting information **hierarchically** (coarse to fine) per camera and then **fusing** across cameras.

## Input
Camera capture, video decode, **multi-camera calibration and clock sync are done by the separate multi-device capture system** and are out of scope here. Per camera, this crate receives:
- **Frames with intrinsic calibration already applied** by the capture system (lens distortion corrected), timestamped in the session clock.
- **Extrinsic calibration parameters** (camera poses in a shared world frame), made available by the capture system upstream.

Recorded video reaches the pipeline through the same system.

## Subject
Humanoid, **five-digit hands** (21 keypoints per hand), and face output as **ARKit-52 blendshape weights** (Faceit baseline) plus head pose and gaze. The face detail stage therefore ends in a blendshape regressor (landmarks and image crop in, weights out), not just landmarks. In Live mode the face and hand heads are the first things the quality ladder disables.

## Hierarchy (per camera)
| Stage | Input | Output | Notes |
| --- | --- | --- | --- |
| 0 Detect | Full frame (downscaled, e.g. 224–640 px) | Person boxes; face and hand boxes | Starts from the existing face-box work (WIDER Face, `PyramidTransformerHead` predicting up to N boxes with IoU-family loss). Person detection is roadmap 0.1. |
| 1 Refine | Crop per subject/part at higher resolution | Body keypoints; face landmarks; hand keypoints | RePFormer-style iterative refinement: predictions at multiple backbone scales, each stage predicting a residual to the last. Heads share the backbone family. |
| 2 Detail | Tight face / hand crops | Fine landmarks, eye/gaze, expression class distribution, expression latent | Optional, can be skipped under latency pressure. |
| 3 Track | Stage outputs over time | Stable `track_id`, temporally smoothed keypoints, track-break events | **Implemented** (`mocap_vision::track`): IoU against a constant-velocity predicted box, gated and greedily merged, with appearance behind the same caller-supplied-descriptor seam fusion uses (absent by default); One-Euro or constant-velocity-Kalman smoothing on confidence-weighted measurements, **declared lookahead zero and asserted at tolerance zero**; a configurable lifetime across a gap; breaks reported in `metadata`. Every number, and the failure conditions, are in [Tracking (stage 3)](#tracking-stage-3) — all synthetic. |

Crops at stages 1–2 are derived from stage 0/1 output with a margin and a fixed aspect, so every head sees a canonical input. Each stage reports confidences, which gate whether the next stage runs for that subject.

## Algorithm
Decision: a **mask-first cascade on a shared CNN backbone**, with SMPL-X as the body parameterisation. Backbone by measurement: the **most robust real-time system** for Live (DINOv3-pretrained small models lead the shortlist; ViT or distilled-ConvNeXt form decided by the bake-off in the survey), best-measuring for Transfer and as teachers (DINOv2/DINOv3, Sapiens); survey and candidates in [vision survey](../../docs/research/vision-survey.md).

### Cascade
1. **Shared backbone** computes multi-scale features once per frame (Transfer: ConvNeXt V2 or a fine-tuned ViT, chosen by measurement; Live: the bake-off winner).
2. **Instance segmentation head** (RTMDet-Ins-style) on the backbone features: person masks and boxes. The masks give per-person crops and separate overlapping people.
3. **Body head on RoI-aligned features** of each person (no backbone re-run): body parts and **SMPL-X** parameters (pose, shape, hands, expression, Multi-HMR-style head design). SMPL-X is the accepted parameterisation; it converts to the Canonical Rig by the fixed joint mapping below.
4. **Keypoint head** (RTMW-style coordinate classification: body, 21 per hand, face) overlays, refines and **steers** the result: reprojection consistency with the SMPL-X output in training, and at inference the keypoints are effectors in the Canonical Solve ([mocap-rig](../mocap-rig/SPEC.md)). Transfer adds optional render-and-compare refinement against keypoints and silhouette.
5. **Part crops** for hands and face come from the keypoints, are re-run at higher resolution through the backbone (small inputs, only when needed), and give the detail features.
6. **Classification on the part crops** (expression from the face, hand state from hands, action/pose class from the body). Classes condition a second, light pose pass that runs only when gated by confidence, so they supplement pose generation without serialising every frame behind them.

### SMPL-X and the Canonical Rig
SMPL-X has 55 joints (pelvis, three spine joints, neck, head, collars, shoulders, elbows, wrists, hips, knees, ankles, feet, jaw, two eyes, thirty hand joints), which matches the Canonical Rig's 55 deform bones joint for joint. **Verified**: the mapping table and its test are `mocap_vision::smplx` (`CANONICAL_FOR_SMPLX`); the correspondence is total, injective and therefore a bijection, and it is a kinematic-tree isomorphism — no joint is added, dropped or re-parented. So converting SMPL-X output is a rest-pose (T-pose to the Rigify pose) and proportion change, not a topology retarget, as claimed.

Two qualifications the test turned up, which the earlier wording hid:
- "Joint for joint" is **not** the identity permutation. The two skeletons order their joints differently (SMPL-X interleaves the legs with the spine chain, and orders fingers index/middle/pinky/ring/thumb against the rig's thumb-first order), so a converter must *reorder* an SMPL-X array, not merely reinterpret it. `smplx::smplx_to_canonical_permutation` is that reordering.
- The names collide misleadingly at the foot: SMPL-X `left_ankle` is the rig's `foot_l`, and SMPL-X `left_foot` (the ball of the foot) is `toe_l`. Likewise SMPL-X `spine1/2/3` are `spine/chest/upper_chest`.

Direct regression of Canonical Rig parameters stays an option for the head if it proves better. The SMPL-X licence is research/non-commercial; compatibility with this GPL-3.0 repo must be checked before use, even for training or fitting. **The mapping table is joint *names* and the published kinematic tree only** — no SMPL-X model, mesh, blend weights or parameter file is read, bundled or linked, and the table does not settle the licence question.

### Modes
| | Transfer | Live |
| --- | --- | --- |
| Backbone | Large (ConvNeXt V2 or ViT) | Bake-off winner (DINO-pretrained shortlist), quantised |
| Segmentation | Full mask head every frame | Mask head every N frames; boxes and tracker between |
| Refinement | Render-and-compare fitting, bidirectional temporal encoder | Keypoint effectors through the causal IK solve |
| Classification | All part classes, two-pass | Gated, shared-feature heads only |

Both modes share the cascade and the output contract; Live only reduces how often and how large each stage runs, driven by the budget governor ([modes](../../docs/modes.md)).

## Multi-camera fusion

Implemented in `mocap_vision::fusion`, measured in `crates/mocap-vision/tests/fusion.rs`.
Uses the upstream extrinsics, the already-corrected frames and the synchronised timestamps (see [Input](#input)); no calibration is estimated here.

> **Every number in this section comes from synthetic projections with injected noise, not from cameras.**
> No real multi-view footage has ever been fused in this repo. The harness (`mocap_vision::synth`) drives the Canonical Rig's FK over a parameterised walk, projects the joints into pinhole cameras with known extrinsics, and corrupts the result with a noise model that is **invented** — a plausible shape with a hand-picked magnitude, not a measured statistic. Measured per-joint bias, jitter, dropout and occlusion are `VIS-6` and need labelled corpora. The ground truth is exact (it is what the projection came from), so the numbers are real measurements *of this method on this input*; they say nothing about a camera.

### What each step does

1. **Association** (`associate`): symmetric point-to-epipolar-line distance in pixels per shared joint, weighted by the product of the two confidences and averaged, gated at 30 px; **greedy agglomerative merging of gated pairs**, not Hungarian assignment. A rectangular Hungarian assignment is complete — it pairs every detection of the smaller side with something, so a subject one camera cannot see gets matched to whatever is left over, which is exactly the wrong-association case this section cares about. Greedy merging with a gate leaves such a detection unmatched instead, which `sources` and `quality` can then report, and at 2-3 cameras and a handful of subjects the optimality Hungarian buys is worth less than the gate. A merge is refused if it would put two detections from one view in one group.
   **Association is geometric today.** [`DEC-40`](../../docs/adr/dec-40-appearance-embedding.md) rules that the seam is filled by a **reused** pretrained re-identification embedding rather than one trained here, because training one needs a multi-view corpus with identities that does not exist. It buys the co-located case and nothing else: this crate's own measurement is that geometric association on 55 keypoints is hard to fool with two whole bodies. Two costs come with the weights — the licence, which joins the open audit and is frequently research-only in this category, and the surveillance provenance of the training data. The appearance term the SPEC asks for is a *seam*: `ViewSubject::descriptor` is a caller-supplied per-subject vector, defaulting to absent, compared by cosine distance and weighted by `AssociationOptions::descriptor_weight`, which defaults to 0. There is no embedding model in this repo and this crate is framework-free by mandate. What the embedding would add is the one thing the geometry provably cannot do: separate two subjects occupying the same space (see the failure case below). Which model — train one or reuse a public one — is still an open question.
2. **Triangulation** (`triangulate`): confidence-weighted DLT. Two rows per view (`u P_2 - P_0`, `v P_2 - P_1`) scaled by `sqrt(confidence)`, solved as the smallest eigenvector of `A^T A` by Jacobi rotations, dehomogenised; at least two views. **Outlier rejection** (`triangulate_robust`, on by default) wraps it: cheirality, a gate on the solution's own uncertainty, and an exhaustive leave-one-out drop of a view that misses what the others agree on — see [Outlier rejection](#outlier-rejection-in-the-triangulation) for what it catches, what it costs and what it cannot see. Learnable triangulation stays the higher-fidelity option (reading list: *Learnable Triangulation of Human Pose*) and is not implemented.
   **Covariance from the reprojection residuals**: linearising the reprojection at the solution gives `J_i = dpixel/dX` per view and the weighted normal matrix `N = sum_i c_i J_i^T J_i`; the pixel noise scale comes from the residuals themselves, `sigma_px^2 = sum_i c_i |r_i|^2 / (2n - 3)`, and the reported covariance is `sigma_px^2 N^-1` in metres squared, carried row-major in `JointMeasurement::covariance`. `FusionOptions::pooled_sigma` estimates one scale over the subject's joints instead, which matters at two views where the per-joint estimate has one degree of freedom. This is a Gaussian linearisation of a non-Gaussian problem, which is exactly as true as `mocap-core`'s rule that covariance is a hint.
3. **Skeleton solve** (`skeleton_solve`): the fused frames go into `mocap-rig`'s canonical solve as world-space `canonical55` observations and the rotations come back out as `JointMeasurement`s. **There is no second IK implementation here**: effectors, chain solvers and the windowed whole-body solve are `mocap_rig::{canonical, ik, solver::WholeBody}`. Bone lengths are fixed by construction (the solve only changes rotations and the root) and come from a calibration segment via `fit_subject_rig`, which is `mocap_rig::canonical::fit_proportions` (median measured-to-rest segment ratio, overall and per bone group) applied to the rig. Joint limits are soft (a weighted term) with a hard clamp behind them.
4. **Fusion of low-level classes/latents**: `pool_classes` is log-linear pooling, `p` proportional to `prod_i p_i^(w_i / sum w)` with a `1e-6` floor so one view cannot veto a label; `pool_latents` is the confidence-weighted mean, since a latent has no normalisation to preserve. Both refuse mismatched labels, widths, names or model ids rather than coercing them.

**Single-camera mode** skips 1-2 and emits `Space::Image { depth_hint: false }` with positions `[u, v, 0]`, which is `mocap-core`'s low-confidence-depth contract. **No monocular lift is applied** — inventing a depth would be worse than declaring there is none. What a lift would have to carry is now declared and tested and **nothing implements it**: see [The monocular-lift contract](#the-monocular-lift-contract). `quality` is `coverage * used_cameras / max(cameras, 2)`, so a one-camera session is capped at 0.5 by the same formula that reports a dropped view, rather than by a special case.

### The monocular-lift contract

`outputs::MonocularLift` declares what a monocular 3D lift must emit. **Nothing in this
repository implements a lift, and nothing satisfies this contract**: a lift needs a depth model,
which is `BURN-5`, and this crate implements no model by mandate. The contract exists so the
first implementation cannot invent its own answer and so a consumer can hold a stream to
something. Three parts:

1. **The same topology, three dimensions wide.** A lift adds a component, it does not reorder
   points: `MonocularLift::contract` is the 2D head's `OutputContract` with `DIMS_3D` over the
   same `OutputSet`, and only for a keypoint set — there is no lifting a box or a blendshape.
2. **`Space::Image { camera_id, depth_hint: true }`**, positions `[u, v, depth]` with `u, v` in
   pixels of the intrinsics-corrected image and `depth` in metres along that camera's optical
   axis. This is the only legitimate producer of `depth_hint: true` here, and it is how a
   consumer distinguishes the three cases in one match on a field the stream already carries
   (`outputs::DepthSource`): `World` is triangulated, `Image { depth_hint: true }` is **lifted**,
   `Image { depth_hint: false }` is 2D whose third component is a literal `0` and means nothing.
   Nothing is added to `mocap-core` for this, deliberately. `mocap-core`'s rule is that consumers
   must handle both 2D and 3D or declare in their capabilities that they accept only 3D — and a
   consumer that accepts only 3D must reject a *lift* as well: it is not fused 3D, it is one
   view's guess wearing three components.
3. **Two uncertainties, not one.** `JointMeasurement` carries one `confidence` and an optional
   `covariance`, and a depth reported at the confidence of the 2D detection it came from would be
   a lie: the pixel is measured, the depth is inferred. So `confidence` describes the position
   *as a whole* and is therefore the weaker of the two components, `min(pixel, depth)`, capped at
   `max_depth_confidence` — 0.5 by default, the same cap `quality` puts on a one-camera session
   and for the same reason. And `covariance` is **mandatory** for a lifted position: 3x3
   row-major in the units of `position`, which are mixed (px², px·m, m²), so the depth term is
   *not* comparable to the in-image ones and what the contract pins numerically is the depth's
   uncertainty relative to the depth itself — at least `min_depth_sigma_fraction` of it, 10% by
   default. The covariance is where the in-image precision survives the single `confidence`: a
   consumer that reads it recovers both, and one that reads only `confidence` is
   *under*-confident about the pixels rather than over-confident about the depth. That asymmetry
   is the choice made here, because only one of those two errors puts a fictional limb in the
   world frame. A joint the 2D head did not see is `position: None` with confidence 0 and no
   covariance — absent, as fusion already reports a joint fewer than two views saw, not a depth
   of zero.

Both sides are checked: `measure` refuses an over-confident or over-precise lift as it is
encoded, and `check_joint` / `check_body` refuse one on the wire from what is actually carried
there (the emitter's 2D confidence is not on the wire, so the ratio between the two confidences
is the encoder's to enforce). The two numbers are floors on a *declaration*, not measured
statistics — nothing here has measured a lift, because there is no lift. `tests/fusion.rs`
asserts both halves against a synthetic single-view stream: what `fuse_frame` emits today is
refused as a lift, naming the missing part, and an observation that *does* satisfy the contract
is one the test has to build by hand from the harness's pixels and a placeholder depth it
supplies as a constant.

### The conditions every number below was measured under

Three cameras on a 3.5 m ring at 1.4 m aimed at (0, 1.1, 0); 1280x720, `fx = fy = 900 px`, principal point (640, 360); a 40-frame 1 Hz parameterised walk of the Canonical Rig at the ring centre; Gaussian per-keypoint pixel jitter with the reported confidence set to `1 / (1 + jitter_px / 4)`. Errors are mean per-joint 3D distance from the exact truth, in millimetres. Seeds are fixed per test.

**Two single-view baselines**, because the generous one is almost unbeatable and saying so is the point. Both place the noisy keypoint's viewing ray at a *true* depth, which nothing in this repo can do:

| Baseline | Depth it is given | Why it is here |
| --- | --- | --- |
| *plane depth* | The subject's true root depth, one depth for the whole body | About what a monocular lift can hope for from scale; the baseline the claim is worth asserting against |
| *oracle depth* | Each joint's own true depth | Leaves only the two in-image error components; deliberately unfair, and fusion still beats it, barely |

### Fused 3D versus the best single view

At 3 px jitter: **fused 14.1 mm**, best single view 137.8 mm plane-depth (**9.7x**) and 14.5 mm oracle-depth (**1.02x**). Across the jitter sweep, fused versus the best single view's plane / oracle depth:

| Jitter | Fused | Plane depth | Oracle depth |
| --- | --- | --- | --- |
| 0.5 px | 2.4 mm | 135.7 mm (57.5x) | 2.4 mm (1.03x) |
| 1 px | 4.7 mm | 135.9 mm (28.8x) | 4.9 mm (1.03x) |
| 3 px | 14.1 mm | 137.9 mm (9.7x) | 14.6 mm (1.03x) |
| 8 px | 37.7 mm | 147.1 mm (3.9x) | 38.9 mm (1.03x) |
| 20 px | 94.6 mm | 181.5 mm (1.9x) | 97.1 mm (1.03x) |

The oracle margin is 1.02-1.03x at every noise level: against a single view that is handed per-joint depth, three cameras buy almost nothing, because that baseline has only the two in-image error components left. The win against a *plausible* single view is an order of magnitude at low noise and shrinks to 1.9x by 20 px.

### Where it stops holding

A fusion that never loses has not been tested. Three failure directions, swept:

- **Narrow baseline** (two cameras on the same ring, 3 px jitter, compared against plane depth): wins at 60 deg (19.2 mm vs 236.2), 30 deg (30.3 vs 146.7), 15 deg (55.4 vs 132.0) and 8 deg (101.5 vs 132.7); **loses from 4 deg and below** (204.7 mm vs 134.8, and 475.5 vs 136.2 at 2 deg). The crossing is between 8 and 4 degrees: below it the depth conditioning is gone, and a single view with one plausible depth for the whole body is better than two cameras that nearly agree.
- **One good camera, two bad ones** (0.5 px plus two at N px): beats the plane baseline up to 30 px (85.2 mm vs 135.7). At 90 px it does not lose — it **refuses**: association stops merging the views, all 120 bodies come out single-camera, and the "726 m" this row used to report is that fallback's `[u, v, 0]` in **pixels** compared against a metric truth, not a 3D error. The worst triangulated coordinate in that sweep is 1.9 m. But measured against *that camera's own* oracle depth (2.4 mm), **the fusion is already worse at 3 px on the two bad cameras (10.6 mm)**: confidence weighting attenuates a bad view, it does not reject it, so a rig with one excellent camera is dragged off that camera's ray. Rejection does not fix this and cannot: dropping the two bad views would leave one, and one view is not 3D.
- **Gross noise**: at 30 px of jitter on all three cameras **association refuses to merge the views** (7 bodies fused against 106 single-camera) and at 60 px and above nothing merges at all. The "924 m worst coordinate, 636 m mean error" this row used to report is the same pixels-as-metres artefact: the worst *world* coordinate at 30 px is 2.1 m, inside the capture volume, and at 10 px it is 2.0 m. The triangulation blowup is real but lives further out, behind the association gate — see [Outlier rejection](#outlier-rejection-in-the-triangulation).

### Outlier rejection in the triangulation

`fusion::triangulate_robust`, on by default (`FusionOptions::rejection`; `RejectionOptions::off()` restores the plain DLT, which is how every cost below is measured against the same harness rather than argued). This is the remaining half of `VIS-1`.

**The method, and why not RANSAC.** Live has 2–3 cameras, so there is nothing to sample: the minimal set for a 3D point is two views, which leaves three subsets at three cameras and one at two. Random sampling with an iteration budget and a seed buys no information over enumerating them, so the subset search is **exhaustive leave-one-out** — RANSAC's complete form at these view counts, and deterministic. Three gates:

- **cheirality**: a point behind a camera that reports seeing it is not a measurement. Free and untuned;
- **the solution's own uncertainty** (`max_sigma_m`, 1 m), which is what catches an ill-conditioned blowup. A reprojection residual cannot: a point hundreds of metres out in a near-degenerate configuration reprojects within a few pixels of every noisy detection — small residuals are *why* the DLT chose it. What is large there is the covariance this crate already computes (`dpixel/dX` falls off as `1/z`, so the normal matrix collapses). The default is an order of magnitude above the worst sigma any usable configuration produces here (0.22 m);
- **the leave-one-out residual** (`max_residual_px`, 150 px): how far a view misses the solution the *other* views agree on by themselves. A view's residual in the **joint** solution is no use, because a bad view drags the solution towards itself and spreads its error over the good ones — a view biased by 160 px has a worst-to-next-worst ratio of joint-solution residuals of median 1.51, against median 1.26 for the uniform 20 px jitter fusion handles well: two overlapping distributions, so no threshold on that quantity separates them. The threshold has to be absolute, because at three views there is no noise scale to studentise against (a two-view subset fits its own two views almost exactly whatever the noise; tried, worth 10 mm of 300, not worth a knob).

**First, the correction.** `VIS-1` recorded the DLT emitting points "up to 924 m out" at 30 px of jitter. It does not. At 30 px the epipolar gate refuses to merge the views, fusion falls back to single-camera mode, and a single-camera body carries `[u, v, 0]` in **pixels** — 924 was a pixel coordinate of a 1280-wide image, and the "636 m mean error" was a pixel-to-metre distance. The headline remaining gap as stated did not exist, and the failure it described was already a refusal. To ask what the triangulation does with views that disagree, the association gate has to be opened deliberately, which the test does.

**What rejection does to a real blowup** (association gate forced open, 3 cameras, jitter on all three):

| Jitter | Worst world coordinate, no rejection | With rejection | Mean error, no rejection | With rejection | Coverage |
| --- | --- | --- | --- | --- | --- |
| 30 px | 2.1 m | 2.1 m | 144 mm | 147 mm | 1.000 |
| 60 px | 2.3 m | 2.4 m | 297 mm | 360 mm | 1.000 |
| 120 px | 43.9 m | 2.9 m | 692 mm | 777 mm | 1.000 |
| 200 px | 101.0 m | 3.6 m | 1.64 m | 1.24 m | 0.962 |
| 400 px | 10 294.6 m | 7.8 m | 16.61 m | 2.14 m | 0.657 |

A joint that cannot be saved is **absent** — no position, no covariance, zero confidence — which is what the falling coverage reports, and `quality` with it. A missing joint is better than a fictional one 10 km from the volume, and `mocap-core`'s contract has a way to say "not seen" and none to say "seen, but somewhere absurd".

**What it costs when there is no outlier**, which is the measurement that decides whether it is worth having: across the jitter sweep the fused error with rejection is **bit-identical** to the fused error without it — 2.4 mm at 0.5 px, 4.7 at 1, 14.1 at 3, 37.7 at 8, 94.6 at 20, and `VIS-1`'s 9.7× plane-depth margin at 3 px unchanged — with no joint dropped. That is by construction: the full-view solution is returned untouched unless it fails a gate or a view misses the rest by more than 150 px. It is asserted by equality, not by a tolerance. The cost is not zero everywhere: in the gross-noise regime above it is 2 % of the mean at 30 px, 21 % at 60 px and 12 % at 120 px, where the leave-one-out misses of uniform noise have a tail past the threshold, and it is bought back from 200 px up. Every level where it costs anything is a regime association refuses to merge at all, and the exchange is a bounded worst point: 43.9 m becomes 2.9 m at 120 px. An earlier absolute-residual gate at 20 px was measured and rejected for exactly this reason: it fired on nearly every joint at 20 px of jitter and turned 94.6 mm into 122.8 mm.

**One view consistently offset** — a per-camera bias, which the noise model reports at full confidence, so confidence weighting cannot attenuate it either. Rejection sees it only once it misses the other two by more than the threshold: at 20 and 80 px of bias nothing is rejected and fusion is dragged exactly as far as before (54.1 mm and 212.9 mm against 14.1 mm clean); at 160 px the view is dropped and the error falls from 434 mm to 91 mm; at 320 px the *epipolar* gate refuses the detection first and the triangulation never sees it. The uncaught band is the price of a threshold set where it costs nothing at 20 px of jitter, and a bias is a calibration failure rather than an outlier — calibration belongs to the external capture system.

**Two views: nothing to vote with.** No subset of two views has two views, so the search cannot run and rejection can **refuse, never repair**. At 3 px nothing changes (the dropped-view table below stands). At 120 px, where the plain DLT puts points 2.1 km out, it refuses 52 % of the joints and keeps the rest inside 3.3 m. And one measured blind spot: with two views the residual estimate has one degree of freedom, so a disagreement *along* the baseline is absorbed by the depth and leaves almost no residual — 600 px of it at a 2-degree baseline yields a sigma under a millimetre for a point 3.1 m from the truth, and the gate passes it. Asserted, so it stays a known limitation.

Every number here is synthetic, from the projector and the invented noise model of this section's preamble; no camera has fed it.

### Covariance against the actual residuals

At 4 px jitter, 3 cameras, 55 joints x 40 frames (n = 2200), with `sigma` the predicted `sqrt(trace(covariance))`:

| Estimator | median error / sigma | within 1 sigma | within 2 sigma | correlation, per sample | correlation, per-joint means |
| --- | --- | --- | --- | --- | --- |
| per joint | 0.98 | 0.51 | 0.86 | 0.039 | 0.444 |
| pooled over the subject | 0.88 | 0.62 | 0.98 | 0.043 | 0.147 |

Read honestly: the covariance gets the error **scale** right (median error/sigma 0.98, i.e. within a few percent) and keeps 86 % of joints inside two predicted standard deviations, but the per-frame per-joint prediction barely correlates with that frame's error (0.039) — with three views the residual estimate has 3 degrees of freedom and is mostly its own sampling noise. Averaged per joint over the run, the geometric part shows up at 0.444, which is what makes a per-joint covariance worth carrying at all. Pooling the scale over the subject's joints buys calibration stability (98 % within 2 sigma) and costs most of that per-joint signal (0.147), measured rather than assumed.

### A dropped view

Dropping cameras from a 3-camera session, one frame, 3 px jitter:

| Cameras | `sources` | `quality` | Space | Fused error |
| --- | --- | --- | --- | --- |
| 3 | cam0, cam1, cam2 | 1.000 | World | 13.0 mm |
| 2 | cam0, cam1 | 0.667 | World | 20.9 mm |
| 1 | cam0 | 0.333 | Image, `depth_hint: false` | n/a (2D) |

`sources` names only the cameras that contributed, `quality` falls with the fraction of the session's cameras still in, and the last step changes the declared space rather than claiming 3D — which is what `mocap-core` says those fields mean.

With 15 % keypoint dropout plus occlusion runs (2 % start chance, mean 10 frames) on all three cameras: coverage 0.837, mean quality 0.837, 358 absent joint slots over the run, fused 17.0 mm against 139.8 mm plane-depth. Absent means absent: no position, no covariance, zero confidence, never a zero-filled coordinate. **Under that dropout fusion no longer beats the oracle baseline** (17.0 mm vs 14.6 mm): the joints that lose a view lose the averaging the thin oracle margin depended on. That is asserted, so it stays true or the SPEC gets updated.

### Association against its failure case

Two subjects, clean projections unless stated:

- **Crossing walkers** on different stride phases, swept from 2 m of lateral separation through a shared root position: **no mis-association at any separation**. The differing limb configuration is itself a cue, and the epipolar cost uses all 55 joints.
- **Identical poses side by side**, 3 px jitter: correct at 1, 0.5, 0.25, 0.1, 0.05 and 0.02 m; swapped only at **exactly 0 m**, where the two subjects are the same points and no pairing is more correct than another.
- **One behind the other** on a camera's viewing axis (the weakest case for epipolar matching, since in that view the two subjects are the same pixels), two cameras 90 deg apart: correct at 2, 1, 0.5, 0.25 and 0.1 m; swapped at 0 m.
- **Noise instead of proximity**: 0.1 m apart with 3 and 10 px jitter it is correct; at 30 px and 60 px the gate **refuses** the pair rather than swapping it. Which failure it is matters: a swap produces confidently wrong 3D, a refusal produces single-view groups, fewer `sources` and a lower `quality`. This method's failures are overwhelmingly refusals.

So the measured answer is that geometric association on 55 keypoints is hard to fool with two whole bodies, and the case it cannot do anything about — two subjects in the same place — is precisely the one the appearance embedding exists for.

### The skeleton solve

On a 12-frame clip at 8 px jitter, with bone lengths fitted over the preceding 20 fused frames: the fused points are 38.9 mm from the truth and the solved skeleton is **28.2 mm** — the rig's fixed bone lengths and limits remove about a quarter of the error rather than adding any. Asserted separately: FK on the solved rotations reproduces every rest segment length to 1 mm, every solved rotation is inside its hard limits, and every joint carries a rotation.

### What this does and does not establish

**Does**: the four steps exist, are wired to `mocap-core`'s types and `mocap-rig`'s solvers, and behave as specified on input whose truth is known exactly — including the degradation, absence and reporting rules. The method's failure cases are found and written down above rather than left for a camera to discover.

**Does not**: M5's exit criterion, "fused 3D beats best single view on a multi-view test set", is met **only in the synthetic sense**. There is no multi-view test set; there is a projector and an invented noise model. Specifically, M5 is *not* discharged for: anything depending on real extrinsics and clock sync from the external capture system (never exercised here), the detector and keypoint heads that would supply the 2D input (no model exists — `BURN-5`), the noise statistics the harness invents (`VIS-6`, corpus-gated), and the appearance term in association (no embedding model). What M5 *is* discharged for is the fusion mathematics and its contract with the stream: association, triangulation with covariance and outlier rejection, the rig solve, pooling, and the `sources`/`quality`/`Space` reporting on view loss and on a refused joint.

One thing this section no longer claims, and the reason to re-read a measurement rather than quote it: `VIS-1`'s headline remaining gap — "the DLT emits points up to 924 m out" — was a pixel coordinate read as metres, and the failure it named was already a refusal. The numbers above are what the method does; what they are *of* has to be checked as carefully as the method.

## Tracking (stage 3)

Implemented in `mocap_vision::track`, measured in `crates/mocap-vision/tests/track.rs`.
Tracking is **per camera**, on the 2D detections stages 0-2 produce; fusion across cameras is the section above.

> **Every number in this section comes from synthetic projections with an invented noise model, not from cameras.**
> No camera has ever fed this tracker. The harness is the same one fusion uses (`mocap_vision::synth`): the Canonical Rig's FK over a parameterised walk, projected into a pinhole camera, corrupted by a noise model that is **invented** — a plausible shape with a hand-picked magnitude, not a measured statistic. Measured per-joint bias, jitter, dropout and occlusion are `VIS-6` and need labelled corpora. The ground truth is exact, so the numbers are real measurements *of this method on this input*; **tracking two synthetic walkers is not evidence about tracking a real crowd**, and a tracker is exactly the component whose real failures (clothing, crowds, re-entry after a minute, detector dropouts that are not independent) are the ones a projector cannot generate.

### What each part does

1. **Association** (`Tracker::update`): IoU between the detection's box and the track's **predicted** box, gated at `TrackConfig::iou_threshold` (0.3), merged **cheapest-first and greedily**, for the reason `fusion::associate` gives — a complete assignment would pair a detection with whatever is left over, and an unmatched detection the caller can see is better than a confident wrong match. A box comes from the detector when stage 0 supplies one and from the keypoints otherwise; a detection with no visible keypoint has no box and so associates with nothing (it is not given one at the origin).
   The prediction is constant-velocity on the **measured** box centre, low-passed at `FilterOptions::velocity_cutoff_hz` (5 Hz). Association is deliberately gated on the measured box and never on the smoothed one: gating on the smoothed box let the filter's lag decide how fast a subject may move, and tightened the gate measurably — the first version of this module did gate on the smoothed box, and the survivable step came out between 20 and 40 px/frame instead of the gate's own 43.
   **Association is geometric today**, exactly as in fusion. The appearance term is the same seam: `Detection::descriptor` is caller-supplied, defaults to absent, is compared by cosine distance and weighted by `TrackOptions::appearance_weight` (0 by default), and is ignored entirely unless `TrackConfig::appearance_dims` declares a width that both sides match. Appearance **ranks** pairs; only the IoU gate vetoes them. There is no embedding model in this repo and this crate is framework-free by mandate.
2. **Smoothing** (`Smoothing::{None, OneEuro, Kalman}`, all three implemented): per keypoint coordinate, on **confidence-weighted** measurements. One-Euro is a low pass whose cutoff rises with the estimated speed (`min_cutoff_hz + beta * |speed|`), with the reported confidence scaling the gain — a keypoint the detector doubts moves the estimate less. The Kalman branch is a two-state constant-velocity filter per coordinate whose measurement variance is `(measurement_std_px / confidence)^2`, which is the same rule stated in the units a Kalman filter has. `Smoothing::None` is the pass-through baseline and is asserted to reproduce the measurement exactly, so the comparisons below mean something.
3. **Lifetime**: a track with no measurement **coasts** on its velocity estimate (positions extrapolated, the Kalman covariance inflated) and ages; it is retired on the first frame whose age exceeds `TrackConfig::max_age_frames` (30 by default). That is the SPEC's "tracker keeps the track alive for a configurable time", and the configurability is asserted at two settings.
4. **Track breaks** (`TrackBreak`, `TrackUpdate::apply_to`): a retirement emits a `Lost` event, and a *new* track whose box is where a recently retired one was heading emits a `Reassigned` event naming both ids and the gap. An id is never reused and a subject is never silently given an old id back: the evidence that two tracks are one subject is an overlap, which is the evidence that was not good enough to keep the track alive. Events go into the frame's `metadata` under `track_breaks` as a list of maps (`kind`, `track_id`, `previous_track_id`, `frame_index`, `gap_frames`), which is what [mocap-core](../mocap-core/README.md) says `metadata` is — free-form; `mocap_core::stream::keys` is the *well-known* set and this crate cannot add to it, so the key is declared here and reads back through `track::breaks_of`. `gap_frames` counts frames since the last **measurement**, which is one more than the number of detection-less frames.

**Declared lookahead: zero, and asserted at tolerance zero.** A smoothing filter is exactly the component that could smuggle in lookahead, and `mocap-daemon` holds the Live path at tolerance *exactly* zero. This crate cannot depend on the daemon, so `tests/track.rs` runs the daemon's own method against the tracker: perturb frame `p`, and every output at `t < p` — assignments and smoothed keypoints alike — must be **bit-identical**, not merely close. Nothing in the module looks forward: each filter consumes one measurement at a time and keeps only its own past, a gap is bridged by extrapolating the velocity the past already produced, and a break event is emitted on the frame its evidence arrives. The cost of that is real and measured below: on clean input a causal filter can only lag.

### The conditions the tracking numbers were measured under

One camera 3.5 m in front of the subjects at 1.4 m aimed at (0, 1.1, 0); 1280x720, `fx = fy = 900 px`, principal point (640, 360); 40-frame parameterised walks of the Canonical Rig at 30 fps; Gaussian per-keypoint pixel jitter with the reported confidence set to `1 / (1 + jitter_px / 4)`. In the two-subject runs the **detections are permuted every other frame** and a hidden subject is simply absent, so detection order carries no identity information and the ids are association's work. Filter error is the mean per-keypoint distance from the exact projection, over frames 8-40 (the filter is still converging before that). Seeds are fixed per test.

### Identity through a crossing, and the case that cannot be earned

Two walkers on different stride phases, one going +x at 0.9 m/s and one -x, crossing in the middle of the clip, separated in depth by:

| Depth separation | Frames with a changed id | Ids used |
| --- | --- | --- |
| 1 m | 0/40 | 2 |
| 0.5 m | 0/40 | 2 |
| 0.25 m | 0/40 | 2 |
| 0.1 m | 0/40 | 2 |
| 0 m (they walk through each other) | 0/40 | 2 |

The constant-velocity prediction is what earns the last row: each track's predicted box is on the side that track was heading for, so the pairing is not ambiguous even where the two subjects occupy the same space. The identity cue here is the *motion*, not the overlap — which is exactly why the failure below is the case where both subjects move alike.

**Where it stops**: two subjects in the same place *moving the same way* — coincident roots, identical stride phase. Then the predicted boxes coincide too, either pairing has the same IoU, and no pairing is more correct than the other: **20 of 40 frames hold the wrong id**, and the failure is a **swap** (still two ids), not a refusal. With the appearance seam filled in by two hand-written orthogonal descriptors the same case is correct (0/40). That is all the seam demonstrates: there is no embedding model here, and this is the one thing geometry provably cannot do — the same conclusion fusion's association reached about two coincident subjects.

### Identity under noise, and how it fails

The crossing at 0.25 m of depth separation, with the invented pixel jitter on top:

| Jitter | Frames with a changed id | Ids used |
| --- | --- | --- |
| 0 px | 0/40 | 2 |
| 3 px | 0/40 | 2 |
| 10 px | 0/40 | 2 |
| 30 px | 26/40 | 2 |
| 60 px | 12/40 | 2 |

**This module fails the opposite way from fusion's association, and that is the important sentence.** Jitter inflates a keypoint-derived box, so the pair still overlaps and the gate does not refuse it — the ranking simply gets it wrong and the ids **swap**. Fusion's epipolar gate refuses at gross noise and pays in `sources` and `quality`; a swap pays in correctness instead, producing a confidently wrong track with no visible gap. An IoU tracker has no equivalent of the epipolar gate's refusal, and nothing here reports a swap it does not know it made.

### Occlusion, and the limit of a constant-velocity prediction

The far subject hidden by the near one across the crossing (0.1 m separation, clean projections): hidden for 2, 6, 12 and 20 frames, **0/40 frames with a changed id and no extra tracks** in every case. The track coasts and is re-acquired on its own id.

**Where it stops**: the prediction is only right about a subject that keeps going. One that **reverses direction while hidden** (0.9 m/s, so the prediction is wrong by twice the travel) is re-acquired correctly for up to **9 hidden frames** (0.3 s) and lost from **10**: the predicted box no longer overlaps the detection, the gate refuses it, the subject returns as a new track, and the old one goes on coasting as a ghost until it ages out — visible as a third id (15/40 frames with a changed id at 10 hidden frames). A reversal is the worst case by construction; any manoeuvre that leaves the predicted box is the same failure.

### Track lifetime across a gap

A standing subject last measured at frame 5, with no detections for `gap` frames (`max_age_frames` configurable, two settings asserted):

| `max_age_frames` | Gap | Id across the gap | Alive through the gap | Break events (`kind`, `gap_frames`) |
| --- | --- | --- | --- | --- |
| 5 | 1, 5 | kept | yes | none |
| 5 | 6 | 1 → 2 | no | `Lost` 6, `Reassigned` 7 |
| 5 | 30 | 1 → 2 | no | `Lost` 6, `Reassigned` 31 |
| 30 | 1, 5, 6, 30 | kept | yes | none |
| 30 | 31 | 1 → 2 | no | `Lost` 31, `Reassigned` 32 |

The retirement lands on the first frame whose age exceeds the lifetime (`max_age + 1` frames after the last measurement), and the re-acquisition is reported rather than given the old id.

### Where the association gate breaks a track

The gate's own failure condition, in the unit it is defined in: how far a box may move between frames. For two 80 px boxes offset by `d`, IoU is `(80 - d) / (80 + d)`, which crosses the default 0.3 at **43.1 px** — 54 % of the box width per frame, 1290 px/s at 30 fps. Measured on plain boxes: a step of 43 px/frame keeps one id and 44 px/frame does not, both **at acquisition** (where there is no velocity estimate yet) and for an **abrupt change** of velocity (where the prediction is wrong by exactly the change).

Three consequences, all measured:

- **A subject already moving faster than that when it appears is untrackable, not merely broken once.** Entering at 120 px/frame produces a **new id every frame** (12 ids in 12 frames), because a track needs two associated frames before it has a velocity to predict with.
- **Speed reached gradually is free**: accelerating to 200 px/frame (2.5 box widths per frame) on one id works, but the bound is then on *acceleration* and is set by the velocity low pass, not by the gate — **22 px/frame² survives and 24 does not** at the default 5 Hz. Opening that low pass right up recovers the gate's own 43 px/frame², at the price of putting detection noise straight into the predicted box. That is the trade the knob exists to make.
- The three numbers scale with the box: they are fractions of box width per frame, so a smaller subject or a lower frame rate moves them.

### What the causal filter buys, and what zero lookahead costs

Mean per-keypoint error against the exact projection, walk at 0.35 m/s, default `FilterOptions`:

| Jitter | `None` (the raw measurement) | `OneEuro` | `Kalman` |
| --- | --- | --- | --- |
| 0 px | 0.00 px | 0.87 px | 0.59 px |
| 1 px | 1.23 px | 1.98 px | 1.23 px |
| 3 px | 3.69 px | 4.17 px | **2.91 px** |
| 8 px | 9.84 px | **8.83 px** | **6.72 px** |
| 20 px | 24.60 px | **17.91 px** | **14.47 px** |

**The filter is not free and there is a noise level below which it is a loss.** The crossover is measured: the Kalman branch starts beating the raw measurement at 3 px of jitter, One-Euro only at 8 px, and on clean input both are *worse* than doing nothing (0.59 px and 0.87 px of pure lag). That is the price of the zero lookahead the causality test pins, and it is why [modes](../../docs/modes.md) gives Transfer a bidirectional encoder instead: a non-causal filter has no such floor. The defaults (`accel_std_px = 2000`, `measurement_std_px = 3`, `beta = 0.4`) were picked by this sweep rather than by habit.

The One-Euro knob, at 5 px of jitter, by the subject's speed (raw error 6.15 px in both columns):

| `beta` | Standing: lag on clean input | Standing: error at 5 px | Walking 0.9 m/s: lag | Walking: error at 5 px |
| --- | --- | --- | --- | --- |
| 0 | 6.73 px | 9.44 px | 35.80 px | 73.92 px |
| 0.02 | 3.53 px | 6.69 px | 5.36 px | 16.70 px |
| 0.1 | 1.88 px | **5.34 px** | 2.08 px | 12.27 px |
| 0.4 (default) | 0.88 px | **4.78 px** | 0.83 px | 11.05 px |
| 2 | 0.30 px | **4.54 px** | 0.26 px | 10.66 px |

Lag falls monotonically with `beta`, as the knob promises. The honest half is the right-hand columns: at 0.9 m/s **no `beta` beats the raw measurement at 5 px of jitter**, because the lag the motion causes exceeds the noise it removes. The filter's benefit is a function of the subject's speed, not of tuning, and this filter is worth having on slow motion or noisy input and not on fast motion that is already clean.

### What tracking does and does not establish

**Does**: stage 3 exists — association with a motion model, three causal filters on confidence-weighted measurements, a configurable lifetime across a gap, and break events in `mocap-core`'s metadata — and it is causal at tolerance zero. Its failure conditions are found and written down above: two coincident subjects moving alike (a swap), gross keypoint noise (a swap, not a refusal), a manoeuvre while hidden (a refusal plus a ghost track), 54 % of box width per frame at acquisition or as a velocity change, 22 px/frame² of acceleration, and a noise floor below which smoothing is a loss.

**Does not**: nothing here is evidence about a camera. There is no detector or keypoint model to feed it (`BURN-5`), the noise model is invented (`VIS-6`), the appearance term has no embedding behind it, and the hard cases of real tracking — crowds, re-entry after a long absence, correlated detector failure, clothing that defeats a box — cannot be generated by projecting a rig. The causality result is about this tracker in isolation; the Live pipeline's gate is `mocap-daemon`'s, and wiring extraction into it is not done here.

## Other mode differences
Both modes emit the same Perception Stream; budget and rules in [modes](../../docs/modes.md). Beyond the cascade table above:

| | Transfer | Live |
| --- | --- | --- |
| Temporal | **Bidirectional temporal encoder** over the whole clip (smoothing, occlusion filling, monocular 3D lift — whichever route a lift takes, it emits what [the monocular-lift contract](#the-monocular-lift-contract) declares) | Causal: One-Euro/Kalman filter (**implemented**, `mocap_vision::track`, lookahead zero), short causal conv/GRU. The bidirectional encoder's advantage is measured, not assumed: a causal filter has a noise floor below which it adds lag instead of removing noise ([Tracking (stage 3)](#tracking-stage-3)). |
| Fusion | Global: optimisation of the 3D solve over time, learnable triangulation | Confidence-weighted DLT, 2-3 cameras |
| Budget | None | ≤ 20 % GPU, CPU and VRAM; quality ladder driven by the budget governor |

Live students are distilled or fine-tuned from the Transfer models and tested for causality and for the Live gap.

## Keypoint flip maps
A horizontal flip is the cheapest and most used keypoint augmentation, and it is two operations: reflecting the **coordinates** (`x -> width - 1 - x`, which depends on the image) and relabelling the **points** (a left wrist in a mirrored image is a right wrist, which depends only on the point ordering). The second one is an index permutation per topology.

### Where they live
**The maps are in [mocap-core](../mocap-core/README.md), in `mocap_core::flip`** ([`DEC-27`](../../docs/adr/dec-27-flip-map-ownership.md) records the ruling, whose question in [open-questions](../../docs/open-questions.md) had offered `mocap-data` or `mocap-vision` and leaned toward the first — all three wrong) — beside the `topology` name lists they are derived from, which is the only thing a flip map is a function of. That SPEC's [Keypoint flip maps](../mocap-core/README.md#keypoint-flip-maps) section owns the derivation, the four side conventions, the `Block` vocabulary and its declared tables, the refusals, the per-topology table and the declared exceptions (`face68`, `wflw98`, `coco_wholebody133`'s splice, `hand21`'s identity). None of it is restated here.

`VIS-5` wrote the module here and found, while implementing, that it was one crate too far out: `mocap-data` is where `DATA-3`'s keypoint-aware preprocessing consumes the maps, `mocap-data` is *neutral*, and `tools/check_deps.py` forbids a neutral crate from depending on an extraction crate such as this one. `CORE-9` moved it; the module had been written for that move and it was a file move, not a rewrite, with one exception this crate keeps (below). **`DATA-3` is the consumer and is not implemented here**; it owns the cross-check of the declared `wflw98`/`mpii16`/`celeba5` name lists against the readers that publish them, which `VIS-9` deleted from here once `mocap-data` had it (with two assertions this crate could not make: that every reader's declared topology has a map of exactly the reader's point count, and that WFLW's map is not the identity a name-derived map would be).

**The decision the move did not change: one map per topology, not one per dataset.** A flip map is a function of the *name at each index* and of nothing else. The reasoning was tested rather than assumed, by asking the question that would overturn it — *could two datasets that declare the same topology ever need different maps?* They could not, and the argument is short: if both datasets really are (say) `coco17`, their points are in the same order by definition, so the only map either can have is the same one; a dataset that needed a different map is a dataset whose point order is **not** the topology it claims, which is a different topology and not a second map for this one. So there is nothing per-dataset to store, and a per-dataset table would be N copies of one permutation with N chances to be wrong.

A flip map is therefore **only correct for a dataset if that dataset's keypoint order really is the topology it claims** — which is precisely what [mocap-data](../mocap-data/SPEC.md)'s `DATA-2` layout guards check on arrival. A flip map and a layout guard are the two halves of one claim; neither validates a reader on its own.

### What this crate still owns
`mocap_vision::flip` re-exports `mocap_core::flip` so that this crate's call sites are unchanged, and adds the one thing `mocap-core` cannot express:

- **`flip_map_for(OutputSet)`**, which keys a map by what a head emits rather than by a topology id. A test walks `OutputSet::ALL` and asserts that every output set declaring a named topology has a map of the matching width, and that the sets which are not topologies (boxes, head pose, gaze) have none. `coco17`, `coco_wholebody133`, `hand21`, `face68`, `arkit52` and `canonical55` are the topologies the output contracts in `outputs` can declare, so that is the set this gate covers.

## Outputs for the mapper's training
The extraction system also has a **simulator/noise-model** use: the statistics of its errors (per-joint bias, jitter, dropout, occlusion patterns) are measured on labelled data and exported as a noise profile used to domain-randomise the RL policy training ([mocap-rl](../mocap-rl/SPEC.md)). This is the only coupling between the systems, and it goes through data (a profile file), not code.

### Noise profile file format
Defined and implemented in `mocap_vision::noise`. **TOML**, like the rig description, the style presets and the retarget naming table; the Take format stays binary because it is large and streamed, and a profile is neither. A profile is small, hand-inspectable and hand-editable (an experiment wants to double the jitter and re-run), and it belongs in version control next to a dataset recipe. It is deliberately independently parseable: `mocap-rl` is a mapper crate and `tools/check_deps.py` forbids it from importing this one, so everything a consumer needs is in the text.

- Header: `format = "mocap-noise-profile"`, `format_version`, `topology` (a `mocap-core` topology id), `kind`, `units`, optional `source` and `samples`.
- `[defaults]` plus one `[[joints]]` entry per joint that deviates, each carrying `bias` (3-vector), `jitter_std`, `dropout_prob`, `occlusion_prob`, `occlusion_mean_frames`. A field absent from an entry falls back to the defaults; absent from both it is zero.
- Joints are named, not indexed, so a name is checkable against the declared topology and survives that topology gaining entries.
- **Two kinds, because the two sides measure different things.** Extraction measures *position* error, which is what a keypoint has; the consumer perturbs a Motion Intent, which is made of *rotations*. The layout is identical and the unit is not, so the kind is in the file next to the unit it implies (DEC-6, D8):

| `kind` | `units` | `bias` | `jitter_std` |
| --- | --- | --- | --- |
| `"position"` | `"metres"` | a 3-vector translation, metres | a position standard deviation, metres |
| `"rotation"` | `"radians"` | a **rotation vector** (axis × angle), radians | an angular standard deviation, radians |

- **The rotation parameterisation is a rotation vector in radians** — the axis-times-angle 3-vector of `mocap_core::math::Quat::{from_rotation_vector, to_rotation_vector}` — so `bias` keeps the shape and the per-axis arithmetic (add, scale, average) it has in the position case, and matches what the workspace already perturbs in: `mocap-rl`'s corruption composes `Quat::from_rotation_vector(bias + jitter)` onto a joint rotation, and the rig's limits are stated per axis. Euler angles would need an order declared and would not compose; a quaternion would make `bias` four numbers with a unit-norm constraint for no gain at the magnitudes a bias has.
- A `kind`/`units` pair that disagrees is a **validation error naming both fields and both values**, never coerced. A unit that is neither is an unknown-units error.
- **An absent `kind` means `"position"`**, which is what every file written before the field existed is, and that is written down here rather than guessed at read time. An absent `units` still means metres, so a rotation profile has to say `radians` — a `kind = "rotation"` file that omits `units` is refused by the pairing rule. An unknown *value* of `kind` is refused; only unknown *fields* are ignored.
- `kind` therefore does **not** bump `format_version`: the pairing rule already makes an older reader fail closed, because a reader that predates `kind` ignores it but still refuses `units = "radians"` as an unknown unit, so it cannot misread a rotation profile as metres.
- **Forward compatible**: a reader ignores fields it does not know, so a newer writer may add statistics (per-axis jitter, temporal correlation, a confidence model) without bumping `format_version`. The version is bumped only for a breaking change, and a reader refuses a version newer than it knows rather than misreading it.
- Validation rejects a missing/foreign format marker, an unknown topology or joint, a duplicate joint, unknown units, a kind/unit mismatch, a non-finite value, a negative standard deviation or occlusion length, and a probability outside `[0, 1]` — for both kinds alike, which is asserted per rule.

`NoiseProfile::identity` is the zero profile and the clean-input baseline; `identity_of_kind` is the same zero profile declared as either kind, since zero is zero in both units.

The two kinds make the seam **checkable** instead of conventional: a profile now says which quantity it measures, and a mismatched pair is refused by name rather than read as the wrong unit. That is all they do. **No profile carries a measured number yet, for either kind** — the statistics still need labelled corpora, which are pending (see below), and `VIS-6` is where they arrive.

`mocap-rl` parses this file's text independently with `toml` and must not depend on this crate (`tools/check_deps.py` forbids it), so everything a consumer needs — marker, version, topology, kind, unit, statistics — is in the text. Its side of the seam (refusing a position profile, reading the rotation variant) is `RL-1`, and it is not done here.

## The coordinate-classification bin count (`VIS-10`)

A coordinate-classification (SimCC/RTMPose) keypoint head does not regress a coordinate: it
**classifies one of `bins` positions per axis**, so the bin count is an output shape in exactly
the way a head's keypoint count is, and it is declared here. It is the one shape in this crate
that was not: when [mocap-burn](../mocap-burn/SPEC.md)'s `SimccHead` landed (`BURN-5`) it
derived its own from the pixel extent it saw times a split ratio that crate held, which is a
figure no config could be wrong about and a mistake that would have surfaced as a tensor shape
instead of a named field.

**What is declared.** `CascadeConfig::keypoint_bins` for step 4, whose frame is the step-3 RoI
patch (`CascadeConfig::roi_extent`, `roi.output_size * roi.stride`), and
`RefineConfig::keypoint_bins`, whose frame is the whole crop (`crop_size`). The named constant
is `SIMCC_SPLIT = 2.0`, RTMPose's `simcc_split_ratio`, and `simcc_bins(extent)` is what each
default carries: **448** over the cascade's 224 px and **512** over the refine stage's 256 px.
Both defaults are computed from the geometry beside them rather than written as literals, so a
change to `roi.output_size`, `roi.stride` or `crop_size` moves the default with it.

**What is validated, eagerly, in the config that declares it** (`simcc_bins_bounds`), with the
two bounds that have reasons:

| Bound | Why | Boundary, asserted |
| --- | --- | --- |
| `bins >= 2` | one bin classifies nothing: every coordinate decodes to the same position | 1 is refused naming `keypoint_bins` |
| `bins >= extent` | fewer bins than classified pixels is coarser than the input, throwing away resolution the pixels already carry; RTMPose's split ratio is `>= 1` for this reason | 224 accepted and 223 refused over a 224 px RoI; 256 accepted and 255 refused over a 256 px crop, and the floor moves with the extent |

**What is deliberately not validated.** That `bins == simcc_bins(extent)` — that would make the
field a restatement of the derivation and leave nothing declared; the point of a declaration is
that a config may say half-pixel or quarter-pixel and be held to it, and a 256-bin cascade gets
a 256-bin head rather than being corrected to 448. And **no upper bound**: the only honest one
would be an invented maximum split ratio, and this crate does not invent figures.

**What `mocap-burn` does with it.** `SimccConfig::from_cascade` and `from_refine` read
`keypoint_bins`; `SIMCC_SPLIT` and `simcc_bins` no longer exist there. No measured figure in
that crate moved — `keypoint_head_overfits_a_synthetic_hand` builds a 32-bin config by hand over
a synthetic feature map, so its plateau is still 1.8244674 against a floor of 1.8244036.

## Live quality ladder
Ordered degradations used by the governor when budget or deadline is at risk: lower input resolution → longer detect interval → disable face/hand detail → drop cameras → smaller model tier. Each step is reported in `quality` and `sources`.

Declared as `mocap_vision::ladder::LADDER`: six rungs, each naming what it degrades and to what (resolution scale, detect interval, detail on/off, camera count, model tier), so the extraction side can be reconfigured from a step number alone (`ladder::apply`). Step 0 is full quality; the rungs are monotone in every knob and strictly decreasing in a coarse cost model, and each rung changes exactly one further knob. An **out-of-range step clamps** to the last rung: the budget governor is a live control loop and must not be able to crash the pipeline. The rung labels are kept identical to `mocap-daemon`'s `governor::LADDER` by a test, since the daemon plugs extraction in through a trait and cannot depend on this crate.

## Failure modes and handling
- Occlusion / out of frame: confidence drops, joints become `None`; the tracker keeps the track alive for a configurable time — implemented and measured (`TrackConfig::max_age_frames`; see [Tracking (stage 3)](#tracking-stage-3), where a subject hidden for up to 20 frames across a crossing keeps its id, and a subject that *reverses* while hidden is lost from 10 frames because the prediction is constant-velocity).
- Camera dropout: fusion degrades to fewer views and reports it in `sources` and frame `quality` — implemented and measured (see [Multi-camera fusion](#multi-camera-fusion): 3/2/1 cameras give `quality` 1.000/0.667/0.333, and the last step emits 2D rather than claiming 3D).
- Identity switches: the tracker emits track-break events in `metadata` under `track_breaks` (`Lost` on a retirement, `Reassigned` when a new track is where a retired one was heading) — implemented and measured. What it cannot report is a *swap* it does not know it made, which is how association fails under gross keypoint noise and for two coincident subjects moving alike (see [Tracking (stage 3)](#tracking-stage-3)).
- Motion blur / low light: quality score reduced, downstream consumers handle it.

## Evaluation
Per stage on public datasets (WIDER Face AP, WFLW NME, COCO keypoints OKS-AP, MPII PCKh); fusion on a self-captured multi-view set with a reference (e.g. existing mocap clips replayed, or synthetic renders with known ground truth). The **synthetic** half of that is done (`mocap_vision::synth`, numbers in [Multi-camera fusion](#multi-camera-fusion)); the self-captured half needs the capture system and has never been run. Report latency per stage on each supported backend.

## Implementation status
The crate is **framework-free by mandate** ([mocap-burn](../mocap-burn/SPEC.md)): architecture configs with eager shape validation and constant tables. It must not depend on `burn` (`tools/check_deps.py` allows that only for `mocap-nn`/`mocap-burn`); a DL backend crate turns a config into layers. Everything here is pure CPU logic.

### Landed
| Area | Module | What it pins down |
| --- | --- | --- |
| Hierarchy stages | `stages` | `DetectConfig`/`RefineConfig`/`DetailConfig`/`TrackConfig` and `HierarchyConfig`, including the refine stage's `keypoint_bins`. Stride/resolution relationships (multiples of 32), the 5x5 floor on the deepest feature map, the 224–640 px detect range, the head's feature map matching its input resolution, box widths, confidence gates, and the cross-stage rule that each stage is at least as fine as the one above it. Every rejection names the offending field and value; each is tested individually, with the smallest valid and largest invalid case at every boundary. |
| Cascade | `cascade` | The six steps as an ordered enum, plus `SegmentationConfig`, `RoiConfig`, `SmplxHeadConfig`, `ClassificationConfig`. Mask-first ordering, the RoI patch fitting the feature map it is cut from, step 6 requiring step 5, SMPL-X coefficient counts bounded by the released model. Step 4's `keypoint_bins` and `roi_extent` ([the coordinate-classification bin count](#the-coordinate-classification-bin-count-vis-10)). |
| Output contracts | `outputs` | `SIMCC_SPLIT`, `simcc_bins` and `simcc_bins_bounds`, the coordinate-classification bin resolution and its two bounds ([the coordinate-classification bin count](#the-coordinate-classification-bin-count-vis-10)). `OutputSet`/`OutputContract`: head widths are *derived* from [mocap-core](../mocap-core/README.md) topologies (52 `arkit52`, 55 `canonical55`, 21 `hand21`, 68 `face68`, 17/133 COCO), so a config cannot declare a head whose width disagrees with the topology it claims to emit. Head pose (quaternion + translation, 7) and gaze (a unit direction per eye, 6) are declared here because the SPEC does not fix their parameterisation. Plus `MonocularLift`/`DepthSource`, [the monocular-lift contract](#the-monocular-lift-contract) — declared, tested, and **implemented by nothing**. |
| Keypoint flip maps | `flip` | `mocap_core::flip` re-exported (`CORE-9` moved the maps there, beside the name lists), plus `flip_map_for(OutputSet)`: the part `mocap-core` cannot express, since it keys a map by what a head emits (see [Keypoint flip maps](#keypoint-flip-maps)). The cross-check of those lists against `mocap-data`'s readers is now `mocap-data`'s own (`DATA-3`), not duplicated here. |
| SMPL-X map | `smplx` | The 55-to-55 name table and its proof (see above). |
| Quality ladder | `ladder` | The six rungs (see above). |
| Noise profile | `noise` | The file format, its two kinds (`position` in metres, `rotation` in radians), read/write and validation (see above). |
| Multi-camera fusion | `fusion` | All four steps: geometric association (epipolar distance, greedy gated merging, an appearance seam that defaults to absent), confidence-weighted DLT with covariance from the reprojection residuals, the skeleton solve routed through `mocap-rig`'s canonical solve, and log-linear / weighted-mean pooling of classes and latents. Plus the single-camera 2D path and the `sources`/`quality` degradation rule. Every number in [Multi-camera fusion](#multi-camera-fusion) is synthetic. |
| Tracking (stage 3) | `track` | Association (IoU against a constant-velocity predicted box, gated, greedily merged, appearance seam absent by default), three causal filters (`None`/One-Euro/Kalman) on confidence-weighted measurements, a configurable track lifetime across a gap, and `Lost`/`Reassigned` break events in `metadata`. Declared lookahead **zero**, asserted at tolerance zero by `mocap-daemon`'s method. Every number in [Tracking (stage 3)](#tracking-stage-3) is synthetic, and so are its failure conditions. |
| Synthetic multi-view harness | `synth` | Cameras aimed at a target, a parameterised walk driven through the rig's FK, exact ground truth, and the injected error modes (jitter, bias, dropout, occlusion runs, out of frame) with the confidence model they imply. Drives both the fusion and the tracking measurements. The error magnitudes are invented, not measured. |
| Legacy quirks | `posenc`, `config` | The swapped-argument sinusoid table is pinned by a test documenting that it is intentional, so nobody "fixes" it into a mismatch with the ported weights. |

### Blocked, and on what
- **Any model, backbone or head implementation** — out of scope for this crate by mandate; it belongs in [mocap-burn](../mocap-burn/SPEC.md). **The monocular lift is one of these**: its contract is declared ([the monocular-lift contract](#the-monocular-lift-contract)) and nothing fills it, because a depth from one view needs a model (`BURN-5`).
- **The Live backbone bake-off** — needs a GPU. The available device is Intel integrated graphics and the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)`, so no `wgpu` backend runs here.
- **Dataset metrics** (WIDER Face AP, WFLW NME, COCO OKS-AP, MPII PCKh) — no corpora; the datasets are pending (S3).
- **Measured noise statistics** — same: the format exists, the numbers need labelled data.
- **Tracking on real footage** — stage 3 is implemented and measured on synthetic projections; a real sequence needs a detector and keypoint model to track (`BURN-5`) and footage, and the failures that matter most for a tracker (crowds, re-entry after a long absence, correlated detector dropouts, clothing) cannot be generated by projecting a rig. The appearance term that would fix the one failure geometry cannot (two coincident subjects moving alike) still needs a model, which is `VIS-1`(a) and the open question below.
- **Multi-camera fusion on real footage** — the fusion itself is implemented and measured on synthetic views; validating it against cameras depends on the external capture system for calibration and clock sync, which [Input](#input) puts out of scope, and on a keypoint model to supply the 2D input (`BURN-5`).
- **SMPL-X model use** (training, fitting, shipping weights) — the research/non-commercial licence question is unresolved. The name table does not unblock it.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `VIS-1` | **What is left of multi-camera fusion.** The four steps are implemented and measured on synthetic views, now including [outlier rejection](#outlier-rejection-in-the-triangulation). What remains: (a) the **appearance term in association**, a declared seam with no model behind it and the only thing that could separate two coincident subjects; (b) **learnable triangulation** as the higher-fidelity option; (c) validation against **real** multi-view footage, which no number here speaks to. Two measured limits are recorded rather than open: one excellent camera plus two bad ones is still dragged off the good camera's ray, and rejection cannot help (dropping both bad views leaves one, which is not 3D); and a *consistently* offset view below 150 px of bias passes through, which is a calibration failure and calibration is the external system's. | (a) and (b) need a model; (c) needs the capture system. | model (a, b), capture system (c) | P3 |
| `VIS-7` | **The Live backbone bake-off** (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt vs DINOv2 vs controls). | Needs a GPU; the metrics and the selection rule are already in the vision survey, so the measurement is the only missing part. | GPU | P4 |
| `VIS-6` | **Dataset metrics** (WIDER Face AP, WFLW NME, COCO OKS-AP, MPII PCKh) and **measured noise statistics**. | Needs corpora. The noise format exists, with the two kinds that make its numbers mean something to the policy; the numbers themselves are what the data finally provides. | corpus | P4 |
| — | **Any model.** | Out of scope here by mandate: the heads are `BURN-5`. | — | — |

## Open questions
- Which Live backbone wins the robustness bake-off (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt-T/S vs DINOv2 vs controls)? Measure in the M2 spike, with the metrics and selection rule in the vision survey.
- SMPL-X licence for training, fitting and shipping weights; which licence-compatible body model for silhouette fitting and penetration labels if it fails?
- Could ViT-based SMPL-X models serve as offline teachers for the CNN students (licence permitting)?
- Which person/body-keypoint architecture to start from for stage 0/1 (the existing RT-DETR/YOLOv8-style blocks vs a simpler top-down design)?
- Is depth hardware (phone LiDAR, depth cameras) in scope, or RGB only?
- Appearance embedding model for cross-view association **and for tracking**: train one or reuse a public one? The *seam* exists on both sides (`fusion::ViewSubject::descriptor` weighted by `AssociationOptions::descriptor_weight`, and `track::Detection::descriptor` weighted by `TrackOptions::appearance_weight`, 0 by default in both) and association is geometric until a model fills it. The measured failure case it would fix is the same one in both: two subjects in the same place — and in the tracker a hand-written descriptor demonstrably fixes it, which says what the term is worth and nothing about which model to use.
