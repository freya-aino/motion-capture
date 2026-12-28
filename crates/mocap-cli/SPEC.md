# mocap-cli

Status: implemented · Owner: freya · Last revised: 2026-12-28

Developer CLI over all crates: `train`, `eval`, `export`, `serve`, `record`, `replay`, `bake`, `rollout`, `bench` (including `bench --mode live`, the budget benchmark), `gate`, `check-config`. Subcommands land with their milestones ([roadmap](../../docs/roadmap.md)). No logic beyond argument parsing and wiring; training behaviour is specified in [mocap-train](../mocap-train/SPEC.md) and [mocap-burn](../mocap-burn/SPEC.md), Take handling in [mocap-io](../mocap-io/SPEC.md), session handling in [mocap-daemon](../mocap-daemon/SPEC.md).

All subcommands are declared from the start, so each one lands by filling in a handler rather than by restructuring argument parsing. A request whose prerequisite has not arrived exits `3` and names the case; today the only such request is an export of a model nothing could fold (see *Export fusion* below).

## What has landed

| Subcommand | State |
| --- | --- |
| `check-config` | Loads and validates a config TOML. |
| `train`, `eval` | Face-box detector training and validation metrics (M1). |
| `export` | Writes an inference artefact: a folded, optionally quantised one for `--mode live`, the training state for `--mode transfer` (see *Export fusion* below). |
| `serve` | Runs the daemon until it is shut down (see *Where the daemon comes from* below). |
| `record` | Records a daemon session to a Take. |
| `replay` | Replays a Take through the pipeline; with `--out`, records the result. |
| `bake` | The vertical slice as one command: a Take to a glTF clip on a named target character (see *Baking a Take onto a character* below). |
| `rollout` | Exports an RL rollout as a Take, with its per-frame debug records, so `bake` can turn it into a glTF. `--clip` reaches all ten clips `mocap_rl::clips` generates (see *Exporting a rollout* below). |
| `bench` | Budget benchmark: the CPU-side figures, and the GPU figures a real probe reads on the machine it runs on — this process's share where it has one, the whole card as context. Never a Live verdict (see *What `bench` can measure* below). |
| `gate` | Assembles the full Live gate from the three metric crates and the budget benchmark. Its verdict is **undecided** and cannot be anything else today (see *The Live gate, assembled* below). |

## Baking a Take onto a character

`mocap bake <take> --target <rig.toml|rig.bvh|rig.glb> --out <out.glb> [--style <s>]
[--target-up <y|z>] [--target-unit-scale <m>] [--target-leaf-length <f>]` runs the whole slice of the [integration plan](../../docs/integration-plan.md) on one input: Take import, canonical solve, style, physics alignment, post-processing, retarget-out, glTF. `--style` is the temperature and defaults to **0**, which is physical realism and the regression baseline; styling is always asked for.

**The daemon supplies the first three stages.** A Take *is* a source, so `bake` starts a daemon in-process on a loopback port of the kernel's choosing, exactly as `replay` and `bench` do, creates a Transfer session on the Take and reads the pose stream; `--style` reaches the style stack over the protocol (`SetStyle`), which the daemon rejects outside `[0, 1]` and this crate refuses before a daemon exists. Which stages that session runs is `DaemonConfig::stages`' business and nothing here assumes it — the shipped factory builds pass-through extraction, the canonical solve behind the procedural style stack **wrapped in `DMN-11`'s post-processing pass**, an identity retarget and the engine resampler — the post pass is the omission that left this crate's `unstyled` bake fixture stale and cost a bitwise comparison ([mocap-daemon](../mocap-daemon/SPEC.md)'s `default_stages`, which styles since `DMN-7`). That the session a client gets really styles is *observed* rather than assumed: a bake at `s = 1` differs from one through an explicitly unstyled mapper, asserted at the command level.

**The rest is this crate's wiring**, in the plan's order: the physics alignment (`mocap_physics::align::Aligner` on `KinematicBackend`, the same core the daemon's alignment stage runs — oracle action on the joints, a residual wrench holding the root on the solve, the reference grounded once through the workspace's one definition of grounded, on a body built at the canonical rig's own 1.963 m; before `PHY-12` it stepped `Body::canonical()`, 11 cm too short, with a ballistic root nothing moved sideways, so a travelling pelvis came back where it started; a frame the body diverges on comes back as the reference and does not fail the bake), then `mocap_retarget::Pipeline`, which *is* post-processing followed by retarget-out, then `mocap_io::gltf`. Face weights and deformation channels are carried across the physics stage from the solved frame, because neither is simulated and `BodyState::to_pose` carries neither.

**`--target` takes three formats, told apart by extension** (`IO-6`, `CLI-11`). A `.toml` file is a **rig description**: how the character differs from the Canonical Rig — its name, the bones it does not have, the extra undriven ones it does, its per-group proportions, its bone names and, optionally, an explicit mapping instead of `mocap_retarget::automap`. A `.bvh` file is an **armature**, imported by `mocap_io::bvh::armature` and `mocap_rig::Rig::from_armature`, and the character is whatever the hierarchy says it is. A `.glb` file is a **glTF skin**, imported by `mocap_io::gltf::skin_armature` and the same `from_armature`; both get their name from the file stem, since an armature file carries none. A `.gltf` — the JSON-plus-external-buffers form, which this build does not read — is named as such rather than handed to the container reader to come back as "no `glTF` magic". Anything else is refused by name, naming all three formats, rather than handed to the TOML parser to fail on line 1 with a message about TOML.

The description came first because, until `IO-6`, **nothing in the workspace imported an armature** — `mocap_rig::Rig::from_toml` accepts only the canonical bone list in order — and a diff against the Canonical Rig cannot express a character it has no entry for. It is not superseded: it is one of the two forms a client can send over the socket (`CORE-10`, and `CORE-13` for the armature alongside it), and it is still the only way to say "the Canonical Rig, but shorter arms". What it could not say is "this character".

Neither format gets an easier ride: both end at `mocap_retarget::TargetRig`, so the mapping is `automap`'s and a non-conformant character is refused with the conformance report either way. The described test character is foreign in every way that matters — Mixamo naming, no `upper_chest`, no toes, an extra undriven neck segment, 0.85x arms and 1.15x legs — so the bake exercises the hub rather than the identity case; the imported one is the canonical hierarchy exported to BVH and renamed (Mixamo where Mixamo has a name, `vendor_<canonical>` otherwise), which arrives as 55 bones, all 55 driven, and bakes to a `.glb` carrying *its* bone names. What a BVH hierarchy cannot carry — bone roll, and the tail of a bone whose tail is not its child's head — is measured in [mocap-io](../mocap-io/SPEC.md#armature-import), not here.

```toml
schema = 1
name = "foreign"
drop = ["upper_chest", "toe_l", "toe_r"]   # bones the character does not have

[[insert]]                                  # an extra, undriven segment
name = "neck_twist"
above = "head"

[proportions]
scale = 1.0
group = { arm = 0.85, leg = 1.15 }

[names]                                     # target bone names, canonical bone -> character
pelvis = "mixamorig:Hips"
# ... one line per bone; anything unlisted keeps its canonical name

[mapping]                                   # optional; empty means automap
```

**Importer options behind `--target`** (`CLI-10`). An armature file is *imported*, and
`mocap_io::bvh::ArmatureOptions` carries two facts a BVH file cannot state about itself:
`--target-up y|z` (default `y`) and `--target-unit-scale <metres per file unit>` (default: the
height guess). Until these landed, `--target` named a file and nothing else, so a Z-up or
non-metre armature imported with the defaults and nothing could say otherwise.

**Flags, not a sidecar, and not the file.** A BVH `HIERARCHY` block states an `OFFSET` in
*unnamed* units and declares no up axis, so the file has no field to read and nothing to sniff,
and the number alone names no unit: a 170-unit skeleton is a centimetre human or a 170 m one. A
sidecar was rejected — a third `--target` artefact with its own schema and its own refusals,
which can sit beside the wrong armature or contradict it, and which nothing makes a user write,
to carry two scalars. The `.toml` description could carry them, but it is
`mocap_core::protocol::TargetCharacter`, a protocol type a client sends over the socket and
owned by [mocap-core](../mocap-core/README.md), and on that path there is no file to import: they
would be dead keys on a shared type. Flags are in `--help`, are in the shell history of the run
that produced the `.glb`, and come back on every bake's report.

**The explicit scale overrides a guess that succeeded — and is reported for it.** `mocap-io`'s
unit guess is *total*: three buckets over the skeleton's height with no failure case, so
"override only a failed guess" was not an option on offer, it was absent
([mocap-io](../mocap-io/SPEC.md#armature-import)). The override is that crate's existing
behaviour. What keeps it from being a confidently wrong answer is not a refusal but the report:
every armature bake prints the up axis, the scale used, **the guess it replaced when the two
disagree**, and the imported skeleton's **height in metres**, which is the one figure a human can
check a unit against — `--target-unit-scale 1.0` on a centimetre file reads as a 170 m human on
the run's own output. Refusing a disagreement was rejected: a 30 cm figurine and a 4 m
creature are both legitimate characters, and a three-bucket heuristic is not entitled to overrule
an explicit statement about either. The up axis is not an override of anything — nothing infers
one — so it is simply the only statement of the fact; it is an enum rather than a
`--target-z-up` switch because the axis is a property of the file, and naming it reads as a
statement where a bare flag reads as an opt-in.

**Measured** (`a_z_up_non_metre_armature_imports_correctly_only_when_the_flags_say_so`), on the
Mixamo-renamed canonical export rewritten Z-up and x100. With `--target-up z` and the units
guessed, all **55** bone heads land within **1e-4 m** of the plain Y-up metre import and the
height agrees to 1e-4 m — the guess finds the centimetres on its own, because read along the
right axis the skeleton is ~170 units tall. With the **defaults** the heights differ by over
**0.5 m**: read along Y, a Z-up skeleton's extent is its depth, so the axis is wrong and the unit
guess that follows from it is wrong too. An explicit `0.01` reproduces the guess exactly and the
report says the guess agreed; an explicit `1.0` is followed, named as an override, and leaves a
character over 100 m tall on the report.

**Both options are refused on a `.toml` target**, by name, before anything is read: a described
character imports no file, so passing them is a misunderstanding of which format is in use, and
dropping them silently is how a Z-up flag goes unnoticed. A `--target-unit-scale` that is not a
positive, finite number of metres is refused the same way.

**The skin route, and what each format loses** (`CLI-11`).

`IO-7` landed `mocap_io::gltf::skin_armature` and, until this item, **nothing was wired to it**:
`--target` could reach only the lossier of the two import routes. The difference is measured, not
stylistic, and it runs both ways — so neither format is simply the better one, and `--target`
reports per route.

**What a hierarchy cannot state.** A BVH `OFFSET` says where the *next joint* is and nothing
about where a bone ends or how it is rolled, so `bvh::armature` derives the minimal-twist frame.
Measured through this flag on the Mixamo-renamed canonical export, both formats, same skeleton
(`a_skin_keeps_the_bone_frames_a_hierarchy_cannot_state`):

| | BVH hierarchy | glTF skin |
| --- | --- | --- |
| bone **directions** within 2e-3 rad | 50 of 55 | **55 of 55** (worst 1.6125e-7 rad) |
| whole bone **frames**, roll included | **12 of 55** (worst 3.1415927 rad) | **55 of 55** (worst **0 rad**) |

The five directions a hierarchy loses are the bones whose tail is not a child's head: `head` by
**0.76902 rad**, both clavicles by **0.10826**, both hands by **0.12607**. The 43 frames it loses
beyond those are **rolls** — a half-turn about the bone's own axis in the worst case, on a bone
whose direction is right — because the file states none. `head`'s 0.76902 is not the **2.063 rad**
[mocap-io](../mocap-io/SPEC.md#armature-import) pins for the same bone, and the difference is the
fixture rather than a disagreement: with foreign names `bvh::armature` cannot resolve the
canonical bone's `direction_child` by name and falls back to the furthest child, an eye, where a
canonically-named file points the head bone at the jaw. Both are wrong about the top of the
skull; the one a user gets from a foreign file is 0.76902.

None of that makes the BVH route wrong — rest-frame differences are what
[mocap-retarget](../mocap-retarget/SPEC.md)'s rest alignment removes, and conformance reports them
as rest deviation. It is what `--target x.bvh` costs on a character whose author rolled the bones,
and there was no way to ask for the format that keeps them.

**What a skin cannot state: a leaf's tail.** A glTF joint is a *node* — a point with a frame — and
the format carries **no bone length at all**. 15 of the Canonical Rig's 55 bones are leaves with
no child (the ten fingertips, the two toes, the jaw, the two eyes), and their tails are simply not
in a file that states no `extras.boneLength`, which is every skin this workspace did not write. A
BVH `End Site` *does* state them. So the hierarchy carries one thing the skin does not, and
`--target-leaf-length <f>` is the option that difference forces.

**The leaf policy is a flag, and the default refuses.** Omitted, a leaf with no stated length
refuses the file and names the bones — `mocap-io`'s `LeafLength::Refuse`, passed through with the
path. Given, each such bone takes `f` times its parent's length and the run says how many did.
The default is justified by how bad the stand-in is, measured on this crate's own export with the
length key spelled over (`a_skin_leaf_has_no_tail_and_only_the_flag_can_stand_one_in`): the
parent's length is **4.661157×** the real one on `eye_r`, **1.9586×** on the jaw and **1.9233×**
on a toe, and `TargetRig::group_ratio` measures the character's proportions off exactly these
numbers, so an invented length is a made-up number inside a measurement. **But it has to be
reachable**: every real skeleton has leaves, so a reader that can only refuse is unusable on a
foreign file, and refusing by default while making the opt-in silent would be the same wrong
answer held less visibly. The compromise is `CLI-10`'s — the user states it, and the run's own
line says how many bones took it. A **lossy default was rejected**, and so was *deriving* a leaf
tail from its siblings: nothing in the file supports it and it would be the same invented number
without a flag to name it.

**No unit or axis flags on a `.glb`, and they are refused by name.** glTF is metres, Y-up and
right-handed **by specification** (`IO-7`), so there is no height guess to override and no axis to
state; a centimetre model puts its factor on the node transforms, which the importer honours.
`--target-up` and `--target-unit-scale` on a `.glb` are therefore refused by name, and
`--target-leaf-length` on a `.bvh` is refused by name too, because an `End Site` already states
what it would stand in for. That is `CLI-10`'s rule — importer options are named rather than
dropped where they cannot apply — applied in both directions between the two armature formats. A
`--target-leaf-length` that is not a positive, finite multiple is refused like a non-positive
scale, before anything is read.

**A skin written here imports one bone more than the same skeleton's hierarchy**, and it is not
stripped. A glTF skin is reachable only through a node, and this crate's writer puts the `root`
motion bone above the 55 deform bones, where a BVH `ROOT` is the pelvis. So a canonical export
imports as **56** bones, of which **55** are driven: `root` arrives as a **helper bone** in the
conformance report, the character conforms, and nothing special-cases the name — on a foreign file
the first node is the character's own root, and dropping it would delete a bone. What to do with
an undriven root is `automap`'s verdict, not this flag's.

**Measured end to end** (`a_take_bakes_onto_an_imported_skin`): the whole slice runs on a `.glb`
target, every frame reaches the file, and the written `.glb` carries the target's foreign bone
names. A multi-skin `--target-skin <n>` flag was **rejected for now**: `SkinOptions::skin` is
there when a real file needs it, nothing in this workspace writes one, and the only test would be
a fixture invented to need the flag.

The wart this section used to carry — the glTF writer binding its placeholder mesh to whichever bone sat at the *canonical* `head` index — is gone: `IO-5` resolves the bind against the rig being written and `RET-10` made a target rig's name index live, which also exposed the wrong-bone channel write it had been masking ([mocap-io](../mocap-io/SPEC.md#gltf), [mocap-rig](../mocap-rig/SPEC.md)).

**What it reports.** Frames in, out and dropped; what an armature target's import stated — for a
hierarchy the conventions it was read under, with the unit guess an explicit scale replaced and
the height it left the character at; for a skin how many bone lengths were **stated**, **derived**
from a child and **assumed** from a parent, with the height, since those are three different
qualities of number and only the first is read from the file (both above); the track baked and how many the stream carried; frames written; the target's name with how many of its bones the retarget drives; the keyframes the reduction *would* keep per layer against the dense sample count (measured, not applied — the `.glb` carries every frame and the layer split is the Blender addon's); and, on every run, what the bake does not prove.

A skin bake adds one more line when it has something to say: a disagreement between the file's
`inverseBindMatrices` and its node hierarchy of more than **5e-3 rad** or **1e-3 m** is **named,
not resolved** — the nodes are the rest pose and are what was used, the bind matrices are the pose
a mesh was skinned in, and a file may legitimately carry both and have them differ (`IO-7`). The
bound sits above the noise a round trip measures (this crate's own export agrees to 0 rad and
6.27e-7 m; Blender's to 2e-3 rad and 1e-4 m), and `IO-7`'s deliberately disagreeing fixture is
0.5 rad out, so the line means a real disagreement rather than float error.

**What is refused.** Exit `1`, because the request is wrong: a `--style` outside `[0, 1]`; a target this build cannot read — an unknown schema, an unknown key, a bone that is not there or a non-positive proportion in a description; an unparsable hierarchy, a bone with no length or a second root in an armature; a container that is not a `.glb`, a document with no skin, a non-uniform or mirrored node scale, or a leaf bone with no stated length and no `--target-leaf-length` in a skin; an extension that is none of the three; an importer option on a character description or on the armature format that does not carry it, a non-positive `--target-unit-scale` or a non-positive `--target-leaf-length`; and a **non-conformant target**, whose message is [mocap-retarget](../mocap-retarget/SPEC.md)'s own conformance report rather than a paraphrase of it. Nothing is written in any of those cases. There is no exit `3` case: every prerequisite a bake needs landed with P1, so there is nothing to declare unavailable.

**Measured determinism.** Two bakes of one Take are **byte-identical `.glb` files**, asserted. `--style 0` is byte-identical to the same chain with the style stage taken out and nothing else changed, asserted end to end at the command level rather than per crate — which is where this workspace's hardest contract has to hold, since [mocap-style](../mocap-style/SPEC.md) and [mocap-daemon](../mocap-daemon/SPEC.md) assert it per operator and per stage. The written file is checked against `mocap-io`'s own structural rules (aligned chunks, views inside the buffer, a skin over `root` and every bone, every channel targeting a node that exists, one time per frame), and against a **real consumer**: Blender imports the bake and rebuilds the target character's bones and animation, skipping cleanly when Blender is absent (`MOCAP_BLENDER`, as [mocap-io](../mocap-io/SPEC.md)'s `blender_gltf.rs` does).

**What a bake does not prove.** It proves formats, conventions, seams and determinism, and that is all. It proves **nothing about extraction**: there is no model, and no camera has ever fed this workspace. **Nothing about dynamics**: the physics stage is `KinematicBackend`, a behavioural stand-in with no articulated-body inertia and no constraint solver, driven by the oracle action rather than a trained policy. **Nothing about the Live budget**: no GPU figure exists here, so that verdict is *undecided* (see *What `bench` can measure*). **Nothing about motion quality.** A user who runs `mocap bake` has a wired pipeline and a file a consumer accepts, not motion capture — the command says so on every successful run, not only in this spec.

## Exporting a rollout

`mocap rollout --out <path.take> [--clip <clip>] [--depth <m>] [--flexion <rad>] [--steps <n>] [--debug <path.json>] [--replay]` runs `mocap-rl`'s evaluation harness and writes what the body did as a Take (`RL-7`), so `mocap bake` turns the physics stage's own output into a glTF and a consumer can look at it.

**Why a subcommand rather than a flag on `eval`.** `eval` reports validation metrics for a `mocap-train` *run specification* — a supervised run, a checkpoint, a dataset. An RL rollout shares none of that, and an `--export` on `eval` would have one subcommand mean two unrelated things.

**What is written.** An ordinary Transfer Take: world-space canonical body observations, one subject per environment numbered `env + 1`, one frame per control step, timestamps at the clip's own rate. The frames are `mocap-rl`'s (`mocap_rl::export`), which does not depend on `mocap-io`; this crate owns the writing, as it owns the baking. Every frame also carries the per-frame debug numbers in its metadata under `rl.<env>.<name>` — the reward's nine error terms, the reward, the tracking error, the root drift, the clip frame and, on a step that ended an episode, the reason. `--debug` writes the same records as JSON as well; the metadata copy is the one that cannot come apart from the poses. A step that ended an episode has a record and no subject, because the vectorised environment has already reset past the state that ended it, so the command reports frames and *poses with a body* separately.

**Which clips, and the two parameters that are not fixed.** All ten `mocap_rl::clips` generates: `stand`, `sway`, `step_in_place`, `walk`, `run`, `turn`, `crouch`, `jump`, `sit` and `crawl` (`CLI-8`; before it, four — and nine until `RL-12` wrote the crawl, which the assertion below then required here). `--clip` takes the generator's own name, which is also the name the Take carries, so the value, the file and the function that made it are one string — `step_in_place` also answers to `step-in-place`. Most of each clip's shape stays fixed here, because this is an inspection command and a clip with a dial on every parameter would be a training configuration: two cycles, 0.4 m/s for a walk, 0.6 m/s for a run, 0.9 rad per cycle for a turn, a 1.5 m/s take-off for a jump, 0.3 m/s for a crawl (inside `MAX_CRAWL_SPEED` = 0.526 m/s, which `crawl` clamps to), 60 frames for the two static clips. The exceptions are the two parameters that change *which pose* a clip is rather than how fast it is taken: **`--depth`** (metres, `crouch` and `jump`, default **0.12**) and **`--flexion`** (radians, `sit`, default **1.4985**, the long-sit whose contact set is the whole of what `RL-9` added).

**A clamped parameter is refused, not passed.** `mocap_rl::clips` has two kinds of bound, and the difference decides what this command does with a value. A bound it **clamps** — `MAX_CROUCH_DROP` = 0.1323 m, the ankle's limit, and `MIN_SIT_FLEXION` = 1.4985 rad, below which a shin goes through the floor — is refused with exit `1` naming the constant and its value, because the clip would still be produced and every frame of it would still be legal, but it would not be the clip the flag asked for and nothing on the way would say so. A bound it only **records** — `MAX_SIT_FLEXION` = 2.1817 rad (125°), past which the hip saturates at its hard limit — is reported on the run instead, on the `clip` line. A parameter a clip does not take (`--flexion` on a walk) is refused as a wrong request rather than ignored. Two defaults moved to make the same rule true of a default run: the crouch depth, which was 0.15 m and reached `crouch` clamped to 0.1323 m on every run; and the run speed, which was 2.0 m/s against a `MAX_RUN_SPEED` of 0.625 m/s — 3.2x the stride the leg can reach, so the clip was produced and was not a run.

**The mapping is asserted against `mocap_rl::clips` itself**, which is the point of the row rather than a side effect of it: `every_clip_mocap_rl_generates_is_namable` **calls** `mocap_rl::clips::all()` and compares the names it produces with `ClipKind::ALL`'s, so a clip added there and left out here fails. When `CLI-8` landed, `clips::all()` was private to that module's test module and the assertion read `clips.rs`'s source text with `include_str!` instead; [mocap-rl](../mocap-rl/SPEC.md) has since made it public, with a doc comment saying this is what it is public *for*, so the check no longer depends on how that file is formatted. `every_clip_exports_and_the_default_step_count_is_the_clip` then exports every one of the ten and checks its frame count against the clip's own length, and `a_clamped_clip_parameter_is_refused_rather_than_silently_moved` covers the refusals, that a legal `--depth` and `--flexion` really reach their generator (measured: `--depth 0.02` dips the pelvis to 0.8757 m and `--depth 0.1323` to 0.7634 m, and two flexions give different rotations), and that no default run trips a recorded bound.

**`--steps` and `--replay`.** The default step count is the clip's own length. `--replay` takes the controller-free kinematic path, where the body *is* the clip; it has no step budget of its own, so `--steps` is honoured there by shortening the clip.

**What a rollout export proves.** That the harness's output reaches a file a consumer reads. Nothing else: there is no trained policy in this workspace, so the controller is the **zero action**; the backend is `KinematicBackend`, which has no articulated-body inertia and no constraint solver; and the reference is a procedural clip rather than motion capture. The command prints that on every run, as `bake` does.

## Where the daemon comes from

**`mocap serve [--socket <path>] [--tcp <addr>] [--align <kinematic|rapier>]` is the daemon.** It sets the real GPU probe (`LinuxGpu`, `CLI-2`) where the library defaults to none, so each Live session's governor reads this process's own GPU share and the device's total VRAM, and it prints one `gpu` line saying which card that is and what is and is not measured — on the shipped CPU-side stages, the total and no share. `--align` installs physics alignment in every session (`DMN-20`): `kinematic` always, `rapier` in a build with the `rapier` feature, and without the flag the shipped factory, which does not align. Before it there was none: `mocap-daemon` is a library, and the only daemons this workspace ever started were in-process ones on a loopback port of the kernel's choosing, which no other process can find (`ADD-5` found this). `serve` runs one until it is shut down, and it is **wiring, not policy** — every decision it looks like it is making is [mocap-daemon](../mocap-daemon/SPEC.md)'s: the default socket is `DaemonConfig::default_socket` (`$XDG_RUNTIME_DIR/mocap.sock`, else the temp dir), the default TCP listener is loopback on the published `DEFAULT_TCP_PORT` (9510, part of the protocol contract so that a client with no way to be told a port defaults to the same one), non-loopback addresses are **refused** because remote daemons are out of scope, and the stages a session runs are `DaemonConfig::stages`' — the shipped factory, which styles (`DMN-7`). A run that names neither listener gets the per-user socket; `--tcp` alone means TCP alone, because also opening the per-user socket unasked would collide with a daemon already holding it.

**Shutdown.** `Daemon::wait` returns on the protocol's `Shutdown`, closes the sessions and removes the socket file, so the socket does not outlive the process — asserted, from a separate process. A **signal** is the one case it does not cover: this crate has no signal handling and will not take a dependency for one, so a daemon killed with Ctrl-C leaves its socket behind. The next daemon's bind clears a stale socket itself, and `serve` says both things on startup rather than leaving a reader to find out. Two consequences worth stating rather than discovering: **no subcommand sends `Shutdown`** — a protocol client does, and `record`/`replay` never do — and the addon's *Stop daemon* is `SIGTERM` followed by `SIGKILL`, so the addon's own stop path is the signal path and does leave the socket file behind. Observed, both of them: a served daemon terminated with `SIGTERM` leaves `/run/user/1000/mocap.sock` in place, and the next `mocap serve` binds over it and records a Take through it regardless. It also says, on every run, that nothing here pushes frames into the daemon: camera capture is external, so a Push session sits idle and a Take source is the only source that exists here.

**What an addon user configures.** `mocap` is a multi-command binary, so the Blender addon's `MocapPreferences.daemon_path` points at the **`mocap` binary itself** and its `daemon_args` is `serve`; the addon appends `--socket <path>` after those arguments, so the command it runs is `mocap serve --socket <path>`, which is exactly the shape above. Nothing has yet run that way — the addon's launch test is still the shell script, and this crate does not own that test ([the addon](../../addons/blender/SPEC.md)).

**What it is tested against.** The claim cannot be tested in process, so it is not: `tests/serve.rs` drives the real binary. A daemon in one process, `mocap record --from` in a second recording all 24 frames of a Take through it, a protocol client in a third listing its sessions and shutting it down, then the exit status and the absence of the socket file. `mocap replay --socket` attaching to the same served daemon is asserted the same way, and a non-loopback `--tcp` is asserted to exit non-zero, name the flag, and create no socket.

`record` **attaches** to a running daemon (`--socket`, default the per-user socket) and never starts one. The frames it records are pushed into that daemon by the external capture system, so a daemon started by `record` would have nobody pushing to it and would record an empty Take. A Push source has no end of its own, so `--frames` or `--seconds` is required; `--from <take>` records a Take source instead, which ends by itself.

**When a recording ends.** A source reaching its end means the *reader* is done, not the pipeline: frames already read are still in flight, and the recorder is fed as the processing thread reaches them. So `record` drains before it stops the recording, on the session's frame counts (`frames_out + dropped >= frames_in`, bounded by lack of progress rather than by a clock) — the same wait `replay` ends on. It does that only for the source's own end: a `--frames` or `--seconds` limit stops a recording deliberately early, and the frames that never got recorded are the point rather than a loss. Before this, `record` stopped the recording the moment the source reported finished, and the daemon's own five-second wait for its input queue was all that covered the difference: its test recorded 23 of 24 frames under concurrent builds and 24 of 24 idle. `record_waits_for_the_pipeline_rather_than_a_clock` now makes that deterministic rather than a matter of load — a mapper that sleeps a second per frame behind a queue deep enough to hold the whole Take, so the backlog outlives the daemon's five seconds; without the drain it records 5 of 8 frames. Demonstrated under load besides, concurrently with a from-scratch `cargo build --workspace --all-targets` on a 12-core machine: 18 runs of the `record` tests at load average ~20, then three copies of the whole suite at once (222 test runs, 74 each) at load average ~29, all green.

The same discipline applies to this crate's test fixtures. `bake`'s target description is written to a file per call rather than to one shared `foreign.toml`: the tests run in parallel threads of one process, so a second call's write truncated the file while the first call's bake was still reading it, and the bake failed with a missing `schema` field from a momentarily empty file. The directory keys on the process id and the file on a counter, as `mocap-io`'s Take fixtures do.

`replay`, `bake` and `bench` are the opposite case — the Take *is* the source — so they start a daemon **in-process**, on a loopback port of the kernel's choosing. `replay --socket` attaches to a running one instead. `bench` always runs its own, in this process, so that its CPU figure measures the pipeline rather than some other process's share of the machine.

## Replaying a Take identically

`mocap replay <take> --out <out>` reproduces the Take: every frame's observations are identical, and a Transfer session drops nothing. This is the M3 exit criterion, asserted at the CLI level; [mocap-daemon](../mocap-daemon/SPEC.md)'s suite asserts the same thing at the socket level, and the two agree.

## Export fusion

`mocap export` builds `ExportMeta` from the run spec, loads the checkpoint, and writes the envelope that [mocap-train](../mocap-train/SPEC.md) defines. This crate is the only one that may depend on both `mocap-train` and `mocap-burn`, which is why the folding seam is here: `mocap-train` must never name `burn`, so the payload cannot be produced there.

The two modes differ in what the payload is.

- **`--mode live` folds.** The payload is `BurnTrainer::export_weights()` ([mocap-burn](../mocap-burn/SPEC.md)'s `fold`): the re-parameterised, inference-only parameter set, serialised through `mocap_nn::checkpoint`'s section framing. The artefact is written `fused = true`, and that claim is read off the fold — how many tensors folding actually re-parameterised — rather than off the mode that was asked for.
- **`--mode transfer` does not fold.** Its payload is the checkpoint's state round-tripped through the training backend, because `TrainBackend` offers nothing else and a Transfer artefact is not required to be fused. It is written `fused = false, precision = f32`, which is what it is.

**Precision is a flag.** `--precision f32|f16|int8`, default `f32`. A flag rather than a run-spec field because the dtype is a property of the artefact being asked for and not of the run that produced it: the same checkpoint exports at all three, and the default is the one that costs nothing. It is honoured by construction and then *verified* — the payload is read back and its own manifest's dtype compared against the header about to be written — so a header saying `precision = int8` means the payload is int8 or there is no file. That read-back is a real check since `BURN-9`: `FoldedWeights::dtype()` answers for every tensor rather than for the first, so a payload that mixed dtypes would be refused here instead of being labelled by its first manifest line.

**`--precision int8` calibrates, or it refuses.** int8 has two halves: the weights, whose range is in the weight, and the **activations**, whose range exists only in a forward pass. An int8 artefact without the second is int8 in its weights only, with f32 activations under an int8 label, and that is what this command wrote before `CLI-9`. It now runs [mocap-burn](../mocap-burn/SPEC.md)'s calibration pass on the loaded checkpoint's own folded model and writes the detector's **59** activation scales into the payload's manifest — measured: a calibrated int8 payload of **161,136 bytes** carrying 59 scales, against 555,641 bytes of folded f32 (`an_int8_live_payload_carries_its_calibrated_activation_scales`, which reads the scales back off the bytes and compares them scale for scale against the pass that produced them). The statistic is `ActStat::Peak` and is not exposed: it is `mocap-burn`'s own default, chosen there because a percentile bought nothing measurable on this model and costs a parameter that cannot be tuned without data.

**The run spec names the batch, and there is no fallback.** The batch is a new `[calibration]` table — `split` (`train` or `val`, default `val`) and `size`, with no default, because the batch *is* the measurement — and the images are the first `size` examples of that split in split order, which makes them a function of the spec alone: `split_indices` is seeded by the run's `seed` and the loader does not shuffle. A `size` the split cannot fill is refused rather than quietly calibrated on fewer images. The images reach the pass through the run's own preprocessing, which includes its augmentation at epoch 0 when `augment` is on (the default): the split is the run's, and so is what the run does to it.

The reason there is no default batch is that an int8 artefact's 59 scales **are** a measurement of one forward pass, and which images that pass saw is not recoverable from the scales: the payload's manifest carries them, not their provenance. A batch this command picked for itself would make two exports of the same checkpoint differ while both read `precision = int8`, with nothing in either file to say which was which. So the batch belongs in the run's own description, beside the dataset and the seed that produced the split it is drawn from, and `--mode live --precision int8` on a spec that names none exits `1` with a message carrying the three lines to add — not an f32-activation artefact under an int8 label (`an_int8_live_export_refuses_rather_than_write_f32_activations` asserts the refusal at the request level, where the message is, and at the payload level, which is the one that would write the file; `a_run_spec_names_its_calibration_batch` asserts the default split, that `size` has none, and that a misspelled key is refused rather than defaulted).

**The header says what calibrated the artefact (`BURN-8`).** [mocap-train](../mocap-train/SPEC.md)'s envelope, now version 2, carries a calibration record — `activation_sites`, `calibration_split`, `calibration_size` — and refuses an int8 Live artefact without one, so the rule above no longer rests on this command alone: no caller of the envelope can write an int8 Live artefact whose header names no calibration. (The envelope cannot read the payload, so a header that names one around a payload that carries no scales is still constructible by a caller that does not check; this command checks.) `export` fills the record from the pass that ran (the number of scales it produced, which the payload read-back has already compared against the bytes) and from the batch the spec named, never from the request. It names the split and the size; the dataset, the seed and the statistic are still only in the run spec, so the header identifies the batch to someone who has the run and to nobody else.

**Asserted through the command, on a corpus of noise.** `an_int8_live_export_calibrates_on_the_batch_its_run_spec_names` writes a WIDER-Face-shaped dataset of twelve seeded-noise images into a temporary directory, trains one epoch with `mocap train`'s own entry point, and calls `export` itself at `--mode live --precision int8`. It reads the file back and asserts: int8 weights, 59 activation scales, a header naming `val` and `2`; the scales equal, scale for scale, a calibration pass over the first two validation examples fetched one at a time outside the export path; a spec naming `train` instead writes different scales and says `train`; the same export twice is the same file; a `size` of 64 against a 3-image split and a spec naming no batch are both refused and leave no file; and an f32 export from the spec that names no batch carries `activation_sites=0` and no scales. Measured there: an int8 Live artefact of **161,991 bytes** in one run of the test and **161,989** in the next, against **555,827 bytes** at f32 both times, envelope included, for this test's detector one epoch into training on noise. The int8 size is not a constant of the test: the scales are written as decimals, so the file's length follows their digits, and the one epoch of training did not produce identical scales in the two runs — which is why the test asserts the file against the checkpoint it was exported from and never against a byte count. Why two runs of the same seeded epoch differ was not investigated. What it does not assert is anything about a real batch: the ranges of twelve noise images are not the ranges of faces.

**The deviations the command inherits.** [mocap-burn](../mocap-burn/SPEC.md) measures, on a detector three steps into training, over all four refinement stages of a fixed input whose outputs peak at 0.978, worst absolute deviations from its own unfolded f32 model of **1.1920929e-7** (folded f32), **2.2989511e-4** (f16 weights), **8.848846e-3** (int8 weights) and **8.122176e-3** (int8 weights *and* activations, which is the artefact this command now writes — lower than the weight-only figure because the two roundings partly cancel at the worst-deviating output, not because quantising activations improved anything). Those are that crate's measurements, cited here because they are what a `--precision` choice buys: they say how far a quantised artefact's output moves from this workspace's f32 output, and nothing about whether any of it is accurate.

**What is refused.** Exit `1`, because the request is wrong:
- `--lookahead` on a Transfer export, which sees the whole clip and has no frame-wise lookahead to declare (unchanged, and `Export::validate` enforces the same rule);
- `--precision f16` or `--precision int8` on a Transfer export, naming the precision: nothing on that path folds or quantises, so the label would not describe the payload;
- `--precision int8` on a Live export whose run spec names no `[calibration]` batch, naming the three lines to add (above);
- a `--clip` parameter outside a bound `mocap_rl::clips` clamps, or one the named clip does not take (above).

Exit `3`, because the artefact cannot be produced: a Live export of a model folding could not re-parameterise at all, which would make `fused = true` a claim nothing did. No model this crate can train reaches it today — the detector's head carries `ConvBlock`s of its own, which fold, even behind a ConvNeXt backbone that folds nothing (`every_backbone_this_crate_exports_has_something_to_fold`) — and it stays because the `fused` claim is a measurement rather than an assumption, with `mocap-burn`'s `nothing_in_convnext_folds` pinning the case it guards. **Removed**: the blanket `--mode live` exit `3`, which named `BurnTrainer::export_weights()` as what would bring it. It has.

**What is still untrue of a Live artefact.** **No folded model has ever run on a GPU or in an engine**: a `wgpu` device opens inside the flake's dev shell since 2026-12-28 (`NN-2`'s smoke check, one multiply-add on an AMD Radeon RX 9070) and no artefact has been run on it, every number above was measured on `flex`, and nothing has loaded one of these artefacts into an inference runtime. int8 is no longer weight-only — the activation scales are written and the artefact says which 59 sites they belong to (above) — but **no runtime has ever applied them**: `mocap-burn` measures them with int8 storage and f32 arithmetic on `flex`, because nothing here has an int8 kernel (`BURN-7`), and the deviation a true int8 kernel would show is unmeasured. The deviations are against this workspace's own f32 output, not against a reference implementation. And the end-to-end path through `export` itself is asserted for int8 and f32 Live on a synthetic corpus only (above); the f16 and Transfer paths are still asserted from the payload up — the tests build a trainer directly, fold it, write the envelope to a file and read it back — and no export has been run on a real dataset, because [no corpus is here to provide one](../mocap-train/SPEC.md).

## What `bench` can measure

[docs/modes.md](../../docs/modes.md) defines the budget benchmark as running a reference Take at camera rate and reporting GPU/CPU/VRAM use, p50/p99 frame time and end-to-end latency per backend, and splits the gate: "CI gate on the CPU-side parts; GPU parts run on a labelled runner." This crate implements the CPU-side parts and refuses to invent the rest.

**Measured here.** Frame-time percentiles (nearest-rank, so every figure is a value some frame actually took); end-to-end latency from the daemon's own per-frame stamp; throughput against the camera rate; frames dropped; this process's CPU use as a fraction of all cores.

Frame time is only comparable to the frame budget when it is *service time*. An unpaced run's output intervals are service time. A camera-paced run's are the camera period, so its frame time comes from the Live governor's own stage timing instead, and when no governor report arrived (it reports about once a second, so a very short Take gets none) the frame time is reported as **not measured** rather than being compared to the budget regardless. `--mode live` is always camera-paced whatever `--realtime` says: a Live session fed faster than it solves drops the oldest frames by design, so an unpaced Live run measures the drop policy, not the pipeline.

**The GPU figures, and what each is a measurement of** (`CLI-2`). `bench` sets the daemon's real probe, `mocap_daemon::gpu::LinuxGpu` ([mocap-daemon](../mocap-daemon/SPEC.md), *The GPU probe*), at `DaemonConfig::gpu`, so the session's governor reads through it and so does the benchmark. The report prints two kinds of line and does not let either be read as the other. **`gpu` and `vram` are this process's share** — the engine time and resident VRAM of the DRM clients this process holds, from `/proc/self/fdinfo`, the VRAM against the device's total. Those are what the caps are held against, and each line says whose figure it is. **`device` is the whole card, every process on it** — sysfs `gpu_busy_percent`, read about every 250 ms during the run and reported as a mean and a maximum over the readings taken, and `mem_info_vram_used` of `mem_info_vram_total` at the end — with the card named and the rule that chose it. It is context: the compositor and everything else on the card are in it, the line says *not this benchmark's cost and not held against a cap*, and the verdict does not read it — asserted both ways, a card at 90 % with another program's work breaks no cap and an idle one satisfies none.

**Still not measured: this pipeline's GPU share.** The daemon's reference pipeline is CPU-side and holds no DRM client, so there is nothing of its own to read: `gpu` and `vram` are reported as *not measured as this process's share*, with the probe's reason, **never as zero** — a zero would be true of a pipeline with no GPU stage and would read as a satisfied cap. The backend label still never claims a GPU measurement that a build flag alone would not justify. A Live verdict needs **every** cap respected *and* every figure measured: a missing GPU figure makes the benchmark **undecided**, not a pass, and that rule is unchanged. So on the shipped pipeline a real run is undecided on `gpu` and `vram` exactly as before; what changed is that the figures are now readable the moment a stage runs on a device, and that the machine's own card is on the report. On a machine with no DRM card, or a driver that publishes none of the counters, every GPU line degrades to *not measured* one figure at a time.

**Not a Live verdict, whatever is measured.** [DEC-11](../../docs/adr/dec-11-reference-machine.md) rules that no reference machine is named and that a Live verdict stays *undecided* until one is. A real probe makes figures measurable on *a* machine; it does not make that machine a reference. So every Live report carries a `scope` line under its verdict saying that the line above is a reading of this run on this machine and not a Live verdict, and a run inside every cap reads *within budget on this machine*. **One tension is recorded rather than resolved here:** `Verdict::passes()` is still reachable — on injected samples today, and on a real run as soon as a stage holds a DRM client and stays inside the caps — and `mocap gate` takes that verdict as its budget input. Nothing reaches it on the shipped pipeline, and the wording above keeps a pass from being *presented* as a Live verdict, but whether the gate should refuse a budget pass outright while no machine is named is `DEC-11`'s owner's call and is not made in this crate. [docs/modes.md](../../docs/modes.md) still lists whether the 20 % cap applies to GPU and CPU both as an open question.

The benchmark's report, including the budget verdict, is a pure function of the samples, so its tests inject measurements and assert structure (percentiles ordered, caps named, unmeasured figures named) rather than durations. Nothing in this crate's tests asserts a wall-clock number: that would test the machine's load.

## The Live gate, assembled

[docs/modes.md](../../docs/modes.md) gates Live on "OKS-AP, tracking error, foot skate per tier" plus the resource budget, and **no metric crate can assemble that.** `TRAIN-2` established that only OKS-AP of the three can live in [mocap-train](../mocap-train/SPEC.md): tracking error is temporal over an identity's trajectory and is [mocap-rl](../mocap-rl/SPEC.md)'s, foot skate is a solved skeleton's contacts in [mocap-physics](../mocap-physics/SPEC.md)' ground model, and the dependency rule forbids `mocap-train` from naming either — a reimplementation would be a second definition of another crate's metric. This crate is the only one that may depend on all of them, so `mocap gate <take>` assembles it, and it is *only* an assembly: every number is read from the crate that defines it.

| Metric | Defined in | Read from |
| --- | --- | --- |
| OKS-AP | `mocap_train::gap` | `LivePoseGap::gap()` |
| tracking error | `mocap_rl::metrics` | `Evaluation::tracking_error` |
| foot skate | `mocap_physics::metrics` | `Evaluation::foot_skate`, which `mocap-rl`'s evaluator fills with `mocap_physics::metrics::foot_skate` — asserted here by measuring the same clip twice, once through the evaluation and once through the defining function, and requiring the two to be equal |
| the resource caps | `mocap bench` | the budget benchmark's own verdict, in its own words |

**Shape.** Per tier — the tiers are the daemon's own quality ladder (`DaemonConfig::tiers`), one today — three metrics, each carrying the module that defines it, a gap **signed so that positive means Live is worse** whichever direction the underlying metric runs in, and, when there is no gap, *what is absent*. The assembly is a pure function of the evidence, as `bench`'s report is of its samples, so the decision is tested on injected measurements rather than on a run. A measured gap decides nothing on its own: the rule is "a change that **widens** the gap fails", so each gap is compared against the one a previous revision recorded, and nothing in this workspace records one.

**No Live verdict is decidable here, and will not be until four things land elsewhere.** That is the plain statement this section exists to make: there are no model tiers, no trained policy, no device figure and no machine confirmed as the reference one, so the gate this workspace can run today is *undecided* and anything calling it a pass would be wrong.

**It cannot pass, and does not pretend to.** Four inputs are missing and none of them is this crate's to supply: no model tiers to compare (`BURN-5`, `VIS-7` — there is no Live student and no Transfer teacher), no trained policy, so there is no Live trajectory to take a tracking error or a contact slide over, no GPU figure (`DEC-11`, and no machine labelled as the reference one), and no recorded baseline gap. So the verdict is **undecided** — the same rule `bench` already follows: a missing figure is reported as *not measured*, never as zero, and a pass needs every metric measured *and* nothing breached. A definite breach (a widened gap, an exceeded cap) outranks the missing inputs and reads *fail*, with the missing ones still listed beside it. That `Pass` is unreachable while anything is absent is asserted twice over: on injected evidence that is complete, where dropping any single input turns the pass into *undecided*, and on what this workspace can actually produce, where it is *undecided* and the three metrics are all unmeasured.

## Stopping a daemon (`CLI-7`, [DEC-25](../../docs/adr/dec-25-daemon-shutdown.md))

`mocap shutdown [--socket <path>]` connects and sends the protocol's `Shutdown`, which `serve`
has always handled -- closing its sessions and removing its socket file -- and which nothing sent
until now. It is the same `--socket` selector every other attaching subcommand takes.

**This row used to record the item as blocked on a dependency, and the premise was wrong.** It
said signal handling needs `libc`/`signal-hook`, "which the no-new-dependencies rule this
workspace has worked under forbids -- so this is an owner decision, not a coding task". That rule
was written down nowhere, while ten external crates sat in `[workspace.dependencies]`;
[DEC-23](../../docs/adr/dec-23-dependency-policy.md) recorded the policy as open, and
[DEC-25](../../docs/adr/dec-25-daemon-shutdown.md) then chose the protocol route anyway. So the
item needed no dependency and never needed permission.

**Signals are still unhandled, deliberately.** SIGTERM from a shell, a service manager or a crash
kills the daemon without cleanup and leaves its socket file behind. What that cost was not the
stale file but the addon's readiness check: `socket_ready` was *the file exists*, which a stale
file satisfies, so the next launch was reported ready before the new daemon had bound and an
immediate connect was refused. That check is now a real connect, as `tcp_ready` always was for
TCP, and the addon's *Stop daemon* sends `Shutdown` before falling back to the signal -- without
which this decision would have improved the CLI and left the button people actually press
unchanged.

Asserted by `the_shutdown_subcommand_stops_a_daemon_and_removes_its_socket` and
`stopping_a_daemon_that_is_not_there_reports_reachability_not_absence` here, and by two tests in
`addons/blender/tests/test_daemon_launch.py` -- one for the clean stop, one that keeps measuring
the signal path this decision did not fix.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md).

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `CLI-2` | **`bench` has a real probe and nothing on the GPU to read.** `mocap_daemon::gpu::LinuxGpu` landed, and `bench` and `serve` read through it: this process's share from fdinfo, the card's total from sysfs, and the whole card's load as context that no verdict reads (above, *What `bench` can measure*). The daemon's pipeline holds no DRM client, so its share is still *not measured* and the Live verdict still *undecided*. Left: a GPU stage for the probe to measure, and two questions [DEC-11](../../docs/adr/dec-11-reference-machine.md) leaves with the owner — whether `gate` may take a budget pass while no machine is named, and that `bench` and `gate` exit 0 whatever the verdict. | A pipeline stage runs on the GPU and `bench` reports its share as measured; the exit path distinguishes *undecided* from *failed*. | a GPU stage, DEC-11 | P4 |
