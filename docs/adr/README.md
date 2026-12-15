# Decision records

One decision per file, named `dec-<nn>-<slug>.md`, carrying the id it was first cited by.
[DEC-15](dec-15-decision-records.md) defines the system and why it replaced a table;
`tools/check_docs.py`'s `check_decisions` enforces it.

A record's status is one of **proposed** (framed, not taken), **taken**, **superseded** (by a
record that names it) or **withdrawn** (the question stopped existing). `Gates:` names the work
items a decision blocks, and is what lets the checker compare a decision's status against the
state of the work citing it: **no work item may be landed while a decision it depends on is still
proposed**, and a record cannot gate work the plan orders nowhere.

Taking a decision means editing its record — a status, a date, and the consequences that follow.
It is not recorded anywhere else: [open-questions](../open-questions.md) holds questions nobody has
framed as a decision yet, and the [integration plan](../integration-plan.md)'s P0 table indexes
these records rather than restating them.

## Product and defect decisions

| Id | Decision | Status | Gates |
| --- | --- | --- | --- |
| [`DEC-1`](dec-01-grounding-definition.md) | One definition of *grounded*, owned by `mocap-physics` | taken | `PHY-1` |
| [`DEC-2`](dec-02-self-penetration-gate.md) | No absolute self-penetration gate is meaningful | taken | `PHY-2`, `RIG-8` |
| [`DEC-3`](dec-03-foot-lock-release-gate.md) | The foot-lock release gate, and the anchored tier the options missed | taken | `RIG-1` |
| [`DEC-4`](dec-04-limits-projection.md) | `limits::project`, and `clamp` as a true projection | taken | `RIG-2`, `PHY-8` |
| [`DEC-5`](dec-05-contact-hysteresis-band.md) | One contact hysteresis band, owned by `mocap-core` | taken | `CORE-3`, `RIG-3` |
| [`DEC-6`](dec-06-noise-profile-units.md) | Noise-profile units are declared, not conventional | taken | `VIS-3`, `RL-1` |
| [`DEC-7`](dec-07-wire-encoding.md) | The wire encoding stays serde + CBOR | taken | `CORE-2` |
| [`DEC-8`](dec-08-refusal-kinds.md) | Refusals carry a machine-readable cause | taken | `CORE-1`, `DMN-2`, `DMN-16` |
| [`DEC-9`](dec-09-process-model-and-runtime.md) | One daemon process, threads and bounded channels, no async runtime | taken | `DMN-3` |
| [`DEC-10`](dec-10-minimum-blender-version.md) | The manifest pins Blender 5.2.2, the extraction version | taken | `ADD-1`, `RIG-7` |
| [`DEC-11`](dec-11-reference-machine.md) | No reference machine; a Live verdict stays *undecided* | taken | `CLI-2`, `DMN-15` |
| [`DEC-12`](dec-12-contact-slots.md) | The contact slots a crawl rests on; `OBS_SCHEMA` 2 → 3 | taken | `RL-12` |
| [`DEC-13`](dec-13-driven-bones.md) | Mocap drives the deform bones, with an optional pass onto the FK controls | taken | `ADD-6`, `ADD-10` |
| [`DEC-14`](dec-14-inline-armature.md) | `SessionOptions::target` carries an inline armature, not a path | taken | `CORE-13`, `DMN-19` |

## Architectural decisions

Back-filled by [DEC-15](dec-15-decision-records.md) from prose bullets that carried no id. These
have the largest blast radius in the project and had the least record; where a rejected
alternative could not be sourced from this repository it is marked **pending** in the record
rather than reconstructed.

| Id | Decision | Status | Gates |
| --- | --- | --- | --- |
| [`DEC-15`](dec-15-decision-records.md) | Decision records are files with a status | taken | — |
| [`DEC-16`](dec-16-tensor-framework.md) | Burn, on wgpu/CubeCL, as the tensor framework | taken | — |
| [`DEC-17`](dec-17-physics-backend.md) | Rapier first, a GPU simulator later, both behind one trait | taken | `PHY-4`, `PHY-9` |
| [`DEC-18`](dec-18-addon-process-boundary.md) | A pure-Python addon talking to a standalone Rust daemon, not PyO3 | taken | `ADD-4`, `ADD-5`, `CLI-5` |
| [`DEC-19`](dec-19-canonical-rig.md) | One Canonical Rig, hub and spoke, IK-replicated before physics | taken | `RET-1` |
| [`DEC-20`](dec-20-two-modes.md) | Transfer and Live are both first-class, behind one set of interfaces | taken | — |
| [`DEC-21`](dec-21-workspace-layout.md) | A Cargo workspace at the repo root; Python to `legacy/` | taken | — |
| [`DEC-22`](dec-22-extraction-mapper-separation.md) | Extraction and the mapper are separated, and the separation is checked | taken | — |

## Dependency and infrastructure decisions

The unwritten rule and the three tracks it blocked. [DEC-23](dec-23-dependency-policy.md) is the
one that mattered: `CLI-7` cited a "no-new-dependencies rule this workspace has worked under" that
was written down nowhere, while ten external crates sat in `[workspace.dependencies]`. Until it was
recorded it could not be cited, argued with or superseded — the failure
[DEC-15](dec-15-decision-records.md) exists to prevent, with an architectural blast radius.

| Id | Decision | Status | Gates |
| --- | --- | --- | --- |
| [`DEC-23`](dec-23-dependency-policy.md) | Dependencies are an ordinary engineering choice | taken | — |
| [`DEC-24`](dec-24-rapier-backend.md) | Add `rapier3d` and write the backend, with determinism relaxed to a tolerance | taken | `PHY-4`, `PHY-9` |
| [`DEC-25`](dec-25-daemon-shutdown.md) | A daemon is stopped over the protocol, not by a signal | taken | `CLI-7` |
| [`DEC-26`](dec-26-s3-dependencies.md) | The S3 transport may take an HTTP and crypto dependency | taken | `DATA-6` |

## Ratifications

Rulings taken in code while the question went on being asked beside them — the
[DEC-14](dec-14-inline-armature.md) pattern. Each was found by reading the source rather than the
prose, and in `DEC-27`'s case the question's two options and its stated leaning were all three
wrong.

| Id | Decision | Status | Gates |
| --- | --- | --- | --- |
| [`DEC-27`](dec-27-flip-map-ownership.md) | Keypoint flip maps live in `mocap-core`, one per topology | taken | `CORE-9`, `VIS-5` |
| [`DEC-28`](dec-28-one-shipped-body.md) | One shipped body: de Leva's male table, scaled | taken | `PHY-5` |
| [`DEC-29`](dec-29-weight-format.md) | Pretrained weights arrive as safetensors, not ONNX | taken | `BURN-3` |

## Design decisions

What was left once the blockers and the ratifications were taken out. Several record a *deferral*
or a *withdrawal* rather than a choice, which is a decision with consequences and belongs here
rather than in [open-questions](../open-questions.md): a question nobody has framed is not the same
as a question answered "not yet, and here is what that costs".

| Id | Decision | Status | Gates |
| --- | --- | --- | --- |
| [`DEC-30`](dec-30-target-engine.md) | No engine is named yet, and "engine-ready" is an unbacked claim | taken | `IO-3`, `IO-4`, `RET-5` |
| [`DEC-31`](dec-31-daemon-distribution.md) | Per-platform daemon binaries ship inside the extension | taken | `ADD-13` |
| [`DEC-32`](dec-32-motion-prior-placement.md) | The motion prior's latent is a policy input, in the reserved slot | taken | `NN-1`, `RL-5` |
| [`DEC-33`](dec-33-text-encoder.md) | A small Apache-2.0 sentence embedding, projected to `LATENT_DIMS` | taken | `STY-3` |
| [`DEC-34`](dec-34-latency-target.md) | The "~100 ms" latency target is withdrawn until it is measurable | taken | — |
| [`DEC-35`](dec-35-generalist-policy.md) | One generalist policy, with clips as curriculum | taken | — |
| [`DEC-36`](dec-36-remote-daemon.md) | Remote daemon support is out of scope; non-loopback stays refused | taken | — |
| [`DEC-37`](dec-37-legacy-retirement.md) | `legacy/` retires when `BURN-3` actually runs | taken | `BURN-3` |
| [`DEC-38`](dec-38-hand-control.md) | Hands are simulated for contact and driven by retargeting | taken | `RIG-6` |
| [`DEC-39`](dec-39-camera-scope.md) | RGB only, from any source meeting the capture contract | taken | — |
| [`DEC-40`](dec-40-appearance-embedding.md) | Reuse a pretrained appearance embedding behind the existing seam | taken | — |
| [`DEC-41`](dec-41-physics-refines-motion.md) | Physics refines Canonical Motion toward believability; standalone balance is a non-goal | taken | `PHY-11` |
