# mocap-nn

Status: implemented (CPU; `wgpu` smoke-checked) · Owner: freya · Last revised: 2026-12-28

The tensor-framework seam. Burn is reachable only through this crate, so that the extraction
models ([mocap-burn](../mocap-burn/SPEC.md)) and the mapper's policy networks
([mocap-rl](../mocap-rl/SPEC.md)) can share one framework without depending on each other.

## Why it exists
The [dependency rule](../../docs/architecture.md) forbids the mapper side from depending on
extraction crates. `mocap-burn` is an extraction crate, so the reinforcement-learning policy
networks could not be built there, even though they need the same framework. Splitting the
framework seam out into a neutral crate resolves this without weakening the rule: `mocap-nn`
depends only on `mocap-core` and `mocap-data`, and `tools/check_deps.py` additionally enforces
that no other crate depends on `burn` directly.

## Contents
- **Device seam** (`backend`): `DeviceKind`, device construction, autodiff and seeding. The one
  place `Device::flex()` and `device.autodiff()` are called. Burn 0.22 here is backend-erased
  (`Tensor<4>`, not `Tensor<B, D>`), so the seam is feature forwarding plus a constructor, not a
  trait.
- **The device smoke check** (`smoke`): `check` answers whether a `wgpu` device constructs here
  and, when it does not, says which of four things happened. See *The device smoke check* below.
- **Conversion** (`convert`): framework-neutral `mocap_data::TensorF32` to and from Burn tensors.
- **Generic blocks** (`blocks`): convolution blocks (`ConvBlock`, `BottleneckBlock`, `C2f`,
  `Sppf`), `AttentionBlock`, and `constant_table` for non-trainable tables. Blocks that name a
  `mocap-vision` or `mocap-train` type stay in `mocap-burn`.
- **Activation-quantisation sites** (`quant`): the hook `act(label, x)` that `ConvBlock` and
  `AttentionBlock` call on their output, and the per-thread context that decides what happens
  there — record the values (`observe`, a calibration pass) or round them to int8 at a given
  scale and back (`apply`). It is the seam and nothing else: which statistic of an observation
  becomes a scale, and where the scales are stored, belong to the crate that owns the artefact
  ([mocap-burn](../mocap-burn/SPEC.md)'s `fold`), because an activation range is a property of a
  model and a batch rather than of a block. Weight quantisation needs no such hook — a weight's
  range is in the weight — which is why this is the one piece of quantisation that reaches into
  a forward pass. Outside a context `act` is one `Option` check and returns its argument, so
  training and f32 inference are unchanged; `observe` and `apply` are the only ways to install
  one, both take a closure, and a context cannot outlive the pass that asked for it even when
  that pass panics. Sites are named `<label>#<n>` by call order within the pass, which is a
  property of a fixed graph rather than of the data.
- **Optimisation** (`sam`, `optim`): Sharpness-Aware Minimisation perturb/restore around any
  Burn optimiser step, and `optim::step`, which runs one optimiser step with that double pass
  optional. `OptimSpec` describes SGD or Adam framework-free, so a recipe can be serialised.
  `mocap-burn`'s trainer keeps its own copy of the step on purpose: its loss returns `Ok(None)`
  for a batch with no valid target, which does not fit `step`'s signature.
- **Networks** (`mlp`, `policy`): `Mlp` over an `MlpConfig` (widths, `Activation`, layer norm,
  and an `output_gain` of `0.0` for an untrained output of exactly zero), and `ActorCritic`, a
  diagonal-Gaussian actor with a state-independent log standard deviation, a value critic and
  an optional shared trunk.
- **Reinforcement learning** (`ppo`): `PpoLearner` updates an `ActorCritic` from a `Rollout` of
  flat `f32` vectors that `mocap-rl` fills in. Advantages are used as given, because whitening
  a rollout with no spread in them would make the whole update `NaN`.
- **Distillation** (`distill`): `DistillLearner` fits an `ActorCritic` to a teacher's actions —
  one supervised regression step per call over a `DistillBatch` of flat `f32` vectors. See
  *Distillation* below.
- **Running normalisation** (`norm`): `RunningNorm`, Welford mean and variance over the
  observations, framework-free and `serde`-able so it checkpoints with a policy.
- **Checkpoints** (`checkpoint`): `pack`/`unpack` section framing — the `u64` LE length of
  every section but the last, then the sections — which is the layout `mocap-burn`'s trainer
  already saves, generalised from two sections to `n`.
- **The motion prior** (`vqvae`): `Vqvae`, a vector-quantised autoencoder over motion windows,
  with `VqvaeTrainer` around it. See *The motion prior* below.

The RL-facing API (`Mlp::forward_flat`, `ActorCritic::act`, `Rollout`, `DistillBatch`,
`Vqvae::encode_flat`) takes and returns plain slices, so the mapper side never names a tensor
type.

## The motion prior
A window of pose data in, a quantised latent out, a reconstruction back — the port of the
prototype `VQVAE` (`legacy/motion_capture/model.py`), as architecture rather than as code.

**Architecture: MLP, not transformer.** Encoder and decoder are `Mlp`s over the *flattened*
window (`frames * width` values). The legacy model put an `nn.Transformer` on each side of the
codebook and `blocks::AttentionBlock` is here for whoever wants that, but the reference backend
is `flex` (pure-Rust CPU), the windows are a handful of frames, and the only training this crate
can honestly assert is a few hundred steps inside a unit test — attention over four to sixteen
frames spends its budget on projections of a sequence short enough for a dense layer to see
whole. The frame axis stays configuration, so a sequence encoder can replace the flattening
without moving the seam; that is the thing to revisit when there is a corpus and a GPU.

**Quantisation: straight-through, not EMA.** The decoder reads `z_e + (z_q - z_e).detach()`, so
the reconstruction gradient reaches the encoder unchanged while the codebook is trained by the
optimiser like any other parameter. An EMA codebook buys stability on large corpora and costs a
second update path through a non-trainable parameter; with `optim::step` already in place, the
straight-through form is the smaller thing to get right.

**Three loss terms**, as in the original formulation: reconstruction `mse(decode(z_st), x)`;
codebook `mse(z_q, sg[z_e])`, pulling the chosen entries towards the encoder; and commitment
`mse(z_e, sg[z_q])` weighted by `commitment` (0.25 by default), pulling the encoder towards its
entry so the two do not chase each other.

**Dead codebook entries** are this architecture's standard failure mode, so the code does
something about them rather than hoping: an entry that wins no window early gets no gradient
from either the codebook or the commitment term, never moves, and so never wins — and the model
quietly becomes an autoencoder with one code. Every `restart_after` steps (10 by default; `0`
turns it off) each entry unused since the last check is re-seeded onto a live encoder output
from the current batch plus jitter from `mocap_data::rng::Rng`. The re-seed goes through
`Param::map`, which keeps the parameter's id, so the optimiser's state for the codebook survives
it. `VqvaeTrainer::usage`, `codes_used` and `restarts` report what the codebook actually does.

**Window and latent width are configuration, not constants.** The consumer owns the pose layout
and this crate cannot see `mocap-rig`, so `VqvaeConfig` is told `frames` and `width` instead of
deriving them. `latent` defaults to `DEFAULT_LATENT = 32`, which is
`mocap_style::params::LATENT_DIMS` — the width of the latent slot `mocap_rl::obs::ObsLayout`
already reserves, which is what makes adding the prior *not* a layout change. The dependency rule forbids importing
either side, so the number is restated here and pinned by a test on each side —
`mocap_rl::obs`'s golden layout test already asserts `latent_dims == 32` and a total of 1285
values — so if either moves, one of the two fails rather than the layout silently drifting.

**Checkpointing** uses `checkpoint::pack`/`unpack`, two sections — model record, then optimiser
state — the same framing `ppo::PpoLearner` and `mocap-burn`'s trainer write. The usage counters
are training bookkeeping and do not travel. A checkpoint round-trips bitwise: a run's latent,
reconstruction, chosen code and codebook are equal value for value after loading into a model
built on a different seed, which a test asserts after first asserting that the untrained model
*disagrees*.

**What the test run measures.** 300 steps of Adam (lr 3e-3) on one batch of 32 synthetic windows
of 8 frames by 6 channels, 16 codebook entries, on `flex`: reconstruction loss 0.942 → 0.123 and
total loss 1.340 → 0.583, with all 16 entries used and 19 entries re-seeded over the run. The
assertion is the *decrease*, never an absolute quality bar. A second run with 32 entries over
the same 32 windows shows what the restart is for: 32 of 32 entries used with restarts on
(139 re-seeds), 11 of 32 with them off.

**What this does not establish.** The training data is `vqvae::synthetic_windows` — three
sinusoids per channel at drawn amplitudes, frequencies and phases, from a fixed seed. It has
genuine temporal structure (a test pins that a step within a window moves a channel less than a
jump to another window does) and that is the point: it is enough to show the wiring learns. It
is **synthetic structure, not motion** — no corpus, no joint limits, no contacts, no dynamics.
A prior worth the name needs a mocap corpus that does not exist here. The learned plausibility
reward term is a separate item on the other side of the seam (`RL-5` in
[mocap-rl](../mocap-rl/SPEC.md)); nothing here adds it.

## Distillation
`PpoLearner` improves a policy against an advantage. A *student* is not improved against
anything — it is fitted to a target another network already produces — so `distill` is the one
thing this crate was missing for `docs/modes.md`'s central Live design rule ("Live models are
small student networks ... distilled or fine-tuned from the Transfer models"): `DistillLearner::step`
takes a `DistillBatch` (observations, target actions, optional target values, all flat `f32`,
row-major, like `ppo::Rollout`) and runs one optimiser step on a regression loss. The caller owns
the loop, the teacher and the observations; `mocap-rl` is the caller and
`mocap_rl::modes::project_obs` is what lets it feed one Transfer observation to a Live student.
This is the `mocap-nn` half of `mocap-rl`'s `RL-10`; that row is in **that** crate's table and
stays there, because its acceptance criterion is a distilled Live policy, which is its own
measurement.

**The target is the teacher's deterministic action** — its Gaussian mean, `ActorCritic::act_mean`.
An `ActorCritic` is a diagonal-Gaussian actor with a *state-independent* log standard deviation
plus a value critic, so "match the teacher" has three readings, and they are deliberately not
treated alike.
- **The mean action, always.** It is the only part of a teacher that is a function of the
  observation, so it is the only part a student can be *fitted* to, and it is what a deployed
  Live controller emits — it runs deterministically.
- **The value head, only when asked** (`DistillConfig::value_coef`, `0.0` by default). A critic
  is useful only to a student that will be fine-tuned with PPO afterwards; a student that only
  acts never calls it, and training it spends gradient that — through a shared trunk — competes
  with the actions. At the default the critic never moves at all, which a test asserts by exact
  equality.
- **The log standard deviation, never.** It is a parameter rather than a function of the
  observation, so "regressing" it would be copying one vector, and what it means is the
  *exploration* scale of the run that produced the teacher, which a student starting its own
  fine-tuning has no reason to adopt. A student keeps the `init_log_std` it was built with; a
  caller that wants the teacher's spread sets that field, which is a configuration decision
  rather than a silent inheritance. A test asserts the student's log std is bit-unchanged by a
  run of steps and differs from the teacher's.

**So what a distilled Live policy inherits** is the teacher's *behaviour* — the action it emits
at every observation the batch covered — and nothing else: **not** a usable value head unless
`value_coef` was set and value targets supplied, **not** the teacher's exploration scale, and
**not** any state the teacher's optimiser held. A student is therefore ready to *act* and not
ready to resume PPO from, unless its caller asked for the critic.

**The loss** is mean squared error on the action, averaged over every component of every row,
plus `value_coef` times the same on the value. MSE is the right baseline because an action is now
a meaningful target: the box is ±1 and `mocap-rl`'s action parameterisation is injective over it
(`PHY-8`), so two actions that differ are two different *behaviours* and the squared distance
between them is a distance between behaviours rather than between coordinates of a many-to-one
map. `DistillMetrics` also reports `max_abs`, the worst single component of any row, which is the
statistic a tolerance on "the student matches the teacher" is actually about and the same pair of
statistics `mocap-rl` measures its Live gap with.

**What the test run measures**, on `flex`, 6 observations by 3 actions, `[16, 16]` hidden, Adam at
lr 3e-3, batches of 64 rows from a fixed seed. 400 steps on *synthetic* targets (three bounded
functions of the observation, inside the box, that no network produced) take the action loss from
**0.2888 to 0.0022** and the worst component from **1.0031 to 0.1884**. The assertion is the
decrease, never an absolute bar.

**The zero-self-gap check**, the analogue of what `BURN-2` established for the detector: a student
of the *same architecture* as a frozen teacher has the teacher's own function in its hypothesis
class, so the loss has an exact zero and fitting must approach it. Against a teacher of that shape
already fitted to the synthetic targets — so its actions are spread over the box rather than
sitting at the near-zero output a fresh actor head emits — 600 steps take the loss from **0.3002 to
3.01e-4**, and the student's deterministic action closes on the teacher's from **0.4672 to 0.0136
per component on average and from 1.1519 to 0.0612 at worst** on the ±1 box. That residual is the
figure to quote: it is a *fitting* residual, not a capacity one. For scale, `mocap-rl`'s
trained-alongside Live gap is 0.2110 mean and 1.0123 worst, so a same-architecture fit lands an
order of magnitude inside it — but the two are not the same measurement, because that gap is
across an observation projection and a lookahead difference and this is not.

With a value target and `value_coef` 1, the critic's error at a probe observation falls from
**0.3450 to 0.0081** over 200 steps; with `value_coef` 0 and the same targets supplied it is
**exactly unchanged**.

**Checkpointing** goes through `checkpoint::pack`/`unpack`, two sections — model record, then
optimiser state — the same framing `ppo::PpoLearner`, `VqvaeTrainer` and `mocap-burn`'s trainer
write, not a second scheme. A checkpoint round-trips bitwise: loading into a learner built on a
different seed gives equal actions, an equal value and an equal log std (after first asserting the
untrained learner *disagrees*), and the restored learner's next step returns metrics equal field
for field, which is what the optimiser section is in the buffer for. A truncated buffer is an
error, not a panic.

**Nothing has been distilled.** The teacher in every test here is this crate's own network fitted
to synthetic targets, and the observations are drawn from a seed. No policy in this workspace has
been trained on motion — no corpus, no GPU run, no policy on the dynamics solver — so there is no Transfer policy
worth distilling and no Live student that means anything yet. What landed is the step and its
properties: a regression step exists, it takes slices, it descends, it reaches a same-architecture
teacher to a measured residual, and it checkpoints. A distilled Live policy remains a shape rather
than a result, and closing `mocap-rl`'s `RL-10` is that crate's measurement to make.

## Backends
`flex` (pure-Rust CPU) is the default and the reference for tests; `wgpu` is the
vendor-agnostic GPU backend. A crate with no backend feature does not compile, so both this
crate and its dependants keep `default = ["flex"]`. Whether a `wgpu` device exists on a given
machine is answered by *The device smoke check* below rather than inferred from a build flag.

## The device smoke check
One command answers the question every GPU-gated item in this workspace waits behind — *does a
`wgpu` device construct on this machine, and if not, why not?*

```
cargo run -p mocap-nn --example gpu_smoke --features wgpu
```

`mocap_nn::smoke::check` is the whole of it and the example only prints its report, exiting
non-zero for outcome (4) alone, so the command can gate a new machine's setup. `cargo test
-p mocap-nn` runs the same `check`: `smoke::tests::the_gpu_smoke_check_reports_what_this_machine_offers`
prints the report and **skips with its reason** where there is no device — the convention
`mocap-io`'s Blender test uses — and fails only for (4). Without `--features wgpu` the same
command reports outcome (1), which is how a build fact is told from a machine fact.

**Four outcomes, each reported differently.**
1. **The feature is not compiled in** (`Outcome::FeatureAbsent`). Nothing was attempted: no
   adapter was enumerated and no device requested. The report says so and names no driver, so it
   cannot be mistaken for (2). This is what a default `cargo test -p mocap-nn` reports.
2. **No device** (`Outcome::NoDevice`). The backend compiled and the platform offers nothing. The
   report carries the facts that make this a platform statement rather than a guess: the graphics
   APIs the build can even try (`wgpu::Instance::enabled_backend_features`), how many devices the
   runtime enumerated, and the initialisation error verbatim.
3. **A device constructed** (`Outcome::Constructed`). The report names the adapter, the graphics
   API, the device type, the driver, and the cheap limits (`max_buffer_size`,
   `max_storage_buffer_binding_size`, the compute-workgroup maxima) — which is what a VRAM
   footprint report would later build on. `Device::wgpu_options().init_with_setup()` is one call
   for both the Burn device and the wgpu handles those facts come from.
4. **Constructed but failing** (`Outcome::Failing`). A device exists and the smoke operation is
   wrong or errors. This is the outcome most likely to waste a day, so it is kept separate from
   (2): the report states that a device exists and that the fault is therefore in the backend,
   the driver or the kernel compiler. It is the only outcome that fails the test and the only
   non-zero exit.

The smoke operation is the cheapest thing that would catch a broken backend: four `f32` values
through `convert::to_burn`/`from_burn` and one `x * 2 + 1`, compared against the answer computed
in Rust. Every value is dyadic, so the comparison is exact and a tolerance would only hide a
fault. A panic anywhere — initialisation or kernel — is caught and becomes part of an outcome
rather than a crash, because a backend with no driver behind it is as likely to panic as to
return an error.

**A constructed device proves nothing beyond that operation.** Not throughput, not numeric
agreement with `flex`, not that any model runs. Outcome (3) means *a device exists and one
multiply-add on it is right*; everything else still has to be measured. Cross-backend agreement
is `mocap-burn`'s test, not this one.

**This machine, 2026-12-28, verbatim.** Outcome (3), from inside the flake's dev shell
(`nix develop`), which puts `vulkan-loader` and `libglvnd` on `LD_LIBRARY_PATH`:

```
$ cargo run -p mocap-nn --example gpu_smoke --features wgpu
mocap-nn GPU device smoke check (NN-2)
outcome 3/4: a wgpu device constructed and the smoke operation is right.
  adapter: AMD Radeon RX 9070 (RADV GFX1201)
  backend: Vulkan
  device type: DiscreteGpu
  driver: radv Mesa 26.3.2
  limit max_buffer_size: 2147483647
  limit max_storage_buffer_binding_size: 2147483644
  limit max_compute_invocations_per_workgroup: 1024
  limit max_compute_workgroups_per_dimension: 65535
  This proves only that a device exists and that one multiply-add on it is
  right. It says nothing about throughput, nor about numeric agreement with the
  CPU backend beyond that operation.
```

**The 2026-12-07 run, before the shell existed,** was outcome (2): the `wgpu` feature compiles and
no device constructs. A render node (`/dev/dri/renderD128`) and Mesa's ICD manifests and driver
libraries were present under `/run/opengl-driver`, but neither loader was on the library path —
no `libvulkan.so.1` and no `libEGL.so.1` — so neither of the two APIs the build can try found
anything to enumerate. That was a more precise statement than the inherited one
("no Vulkan ICD installed", which the specs carried until this crate measured it), and the shell
confirmed it: supplying the loader was the whole fix. The paragraph that stood here also named
the card as Intel, which does not describe this machine — `lspci` lists an AMD Radeon RX 9070 and
a Radeon 610M, and Mesa installs an ICD manifest for every vendor whether or not the hardware is
there.

```
$ cargo run -p mocap-nn --example gpu_smoke --features wgpu
mocap-nn GPU device smoke check (NN-2)
outcome 2/4: the `wgpu` backend is compiled in, but no device constructed.
  graphics APIs this build can try: Backends(VULKAN | GL)
  devices the wgpu runtime enumerated: 0
  initialisation error: No adapter available for WgpuDevice { kind: DefaultDevice, backend: Auto }: no adapter found on the requested graphics API
  With no adapter there is nothing to run on, so this is a platform fact rather
  than a broken backend. On Linux it is either no Vulkan ICD for the card or no
  loader to find one: check `ls /usr/share/vulkan/icd.d` (NixOS:
  `/run/opengl-driver/share/vulkan/icd.d`) for the manifests and `libvulkan.so.1`
  for the loader — manifests alone are not a working Vulkan.
```

The same command without `--features wgpu` — which is also what `cargo test -p mocap-nn` sees —
reports the build fact instead, and names no driver:

```
$ cargo run -p mocap-nn --example gpu_smoke
mocap-nn GPU device smoke check (NN-2)
outcome 1/4: the `wgpu` feature is not compiled in — nothing was attempted.
  This is a build fact, not a driver problem: no adapter was enumerated and no
  device was requested. Re-run with:
    cargo run -p mocap-nn --example gpu_smoke --features wgpu
```

**The feature did not compile before this check existed.** `backend::gpu_device` called
`Device::wgpu()`, and Burn 0.22's constructor takes an adapter selector
(`Device::wgpu(DeviceKind::DefaultDevice)`), so `cargo check -p mocap-nn --features wgpu` failed
with `E0061` — which is exactly what goes unnoticed while nothing ever builds the feature.
[mocap-burn](../mocap-burn/SPEC.md)'s claim that "the `wgpu` feature compiles" was therefore
stale. It compiles now, and the check is a target that keeps it compiling.

**Outcomes (3) and (4) have never run here** and are labelled as such rather than asserted: no
device constructs on this machine, so the adapter facts, the limits and the smoke operation
itself are compiled (`cargo check -p mocap-nn --features wgpu --all-targets` covers them) and
unit-tested only through their reports, which `every_outcome_reports_itself_distinguishably`
builds from fixed facts. The first run of (3) is itself the first result of a GPU arriving.

**What a device unblocks, in order.** On the day the check reports (3), these stop being blocked
and should be done in this order, each one's result feeding the next:
1. **Cross-backend numeric agreement** (`mocap-burn`): every model's output against `flex`
   within tolerance. Nothing below is believable until this passes.
2. **The M1 throughput gate** (`mocap-burn`): face-detector training throughput on wgpu against
   the PyTorch baseline, which is a stack decision, not a nicety.
3. **The VRAM footprint report**, which starts from the limits outcome (3) already prints.
4. **The deformable-attention op spike** (`mocap-vision`), a GPU question that has no CPU stand-in.
5. **`VIS-7`, the Live backbone bake-off**, which needs the three above to be trustworthy.
6. **`DMN-1`'s real `GpuProbe`**, and with it `CLI-2`'s measured figures and the first Live
   verdict that is decided rather than *undecided*.

## Why this is a README and not a SPEC
Every crate here documents itself in exactly one file. While work is outstanding that file is
`SPEC.md` and carries the missing-work registry the [integration plan](../../docs/integration-plan.md)
orders. This crate's registry is empty — every item filed against `mocap-nn` is landed and
asserted by a test — so the document stopped being a contract about work still to do and became
a description of what is here. `tools/check_docs.py` enforces that a crate has one or the other
and never both.

What is *not* claimed by that: the default build is CPU-only, and the `wgpu` path has run exactly
one operation — *The device smoke check* above, inside the flake's dev shell — which is how that
is reported rather than assumed. Items in other crates that wait on a GPU stay filed in their own registries.

## Open questions
One design question is open, and it is a question rather than missing work — nothing is blocked
on it and no code has to change to keep it open:

- Does the VQVAE belong in the policy's input or in a separate pre-processing module? The
  observation's latent slot admits either, so the question can stay open until there is data.
