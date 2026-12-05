# mocap-cli

Status: implemented · Owner: freya · Last revised: 2026-12-05

Developer CLI over all crates: `train`, `eval`, `export`, `record`, `replay`, `bench` (including `bench --mode live`, the budget benchmark), `check-config`. Subcommands land with their milestones ([roadmap](../../docs/roadmap.md)). No logic beyond argument parsing and wiring; training behaviour is specified in [mocap-train](../mocap-train/SPEC.md) and [mocap-burn](../mocap-burn/SPEC.md), Take handling in [mocap-io](../mocap-io/SPEC.md), session handling in [mocap-daemon](../mocap-daemon/SPEC.md).

All seven subcommands are declared from the start, so each one lands by filling in a handler rather than by restructuring argument parsing. A subcommand (or a mode of one) whose prerequisite has not arrived exits `3` and names what brings it.

## What has landed

| Subcommand | State |
| --- | --- |
| `check-config` | Loads and validates a config TOML. |
| `train`, `eval` | Face-box detector training and validation metrics (M1). |
| `export` | Writes an inference artefact for `--mode transfer`; `--mode live` exits `3` (see *Export fusion* below). |
| `record` | Records a daemon session to a Take. |
| `replay` | Replays a Take through the pipeline; with `--out`, records the result. |
| `bench` | CPU-side budget benchmark; the GPU figures need a labelled runner (see *What `bench` can measure* below). |

## Where the daemon comes from

`record` **attaches** to a running daemon (`--socket`, default the per-user socket) and never starts one. The frames it records are pushed into that daemon by the external capture system, so a daemon started by `record` would have nobody pushing to it and would record an empty Take. A Push source has no end of its own, so `--frames` or `--seconds` is required; `--from <take>` records a Take source instead, which ends by itself.

`replay` and `bench` are the opposite case — the Take *is* the source — so they start a daemon **in-process**, on a loopback port of the kernel's choosing. `replay --socket` attaches to a running one instead. `bench` always runs its own, in this process, so that its CPU figure measures the pipeline rather than some other process's share of the machine.

## Replaying a Take identically

`mocap replay <take> --out <out>` reproduces the Take: every frame's observations are identical, and a Transfer session drops nothing. This is the M3 exit criterion, asserted at the CLI level; [mocap-daemon](../mocap-daemon/SPEC.md)'s suite asserts the same thing at the socket level, and the two agree.

## Export fusion

`mocap export` builds `ExportMeta` from the run spec, loads the checkpoint, and writes the envelope that [mocap-train](../mocap-train/SPEC.md) defines. What it **cannot** do is produce inference-only weights: the payload is the checkpoint's state round-tripped through the training backend, because `TrainBackend` offers nothing else. Nothing has folded the multi-branch training blocks into plain convolutions and nothing has quantised anything, so the metadata says exactly that — `fused = false`, `precision = f32`. The artefact is inspectable and valid; it is **not** engine-ready.

`Export::validate` therefore refuses an unfolded Live artefact, and the CLI refuses `--mode live` up front with exit `3`, naming `BurnTrainer::export_weights() -> FoldedWeights` in [mocap-burn](../mocap-burn/SPEC.md) — whose SPEC owns re-parameterisation — as what brings it. `--lookahead` is rejected on a Transfer export, which sees the whole clip and has no frame-wise lookahead to declare.

## What `bench` can measure

[docs/modes.md](../../docs/modes.md) defines the budget benchmark as running a reference Take at camera rate and reporting GPU/CPU/VRAM use, p50/p99 frame time and end-to-end latency per backend, and splits the gate: "CI gate on the CPU-side parts; GPU parts run on a labelled runner." This crate implements the CPU-side parts and refuses to invent the rest.

**Measured here.** Frame-time percentiles (nearest-rank, so every figure is a value some frame actually took); end-to-end latency from the daemon's own per-frame stamp; throughput against the camera rate; frames dropped; this process's CPU use as a fraction of all cores.

Frame time is only comparable to the frame budget when it is *service time*. An unpaced run's output intervals are service time. A camera-paced run's are the camera period, so its frame time comes from the Live governor's own stage timing instead, and when no governor report arrived (it reports about once a second, so a very short Take gets none) the frame time is reported as **not measured** rather than being compared to the budget regardless. `--mode live` is always camera-paced whatever `--realtime` says: a Live session fed faster than it solves drops the oldest frames by design, so an unpaced Live run measures the drop policy, not the pipeline.

**Not measured here.** GPU utilisation and VRAM come from a `GpuProbe`, which the daemon's CPU reference pipeline does not provide; and on a machine with no Vulkan ICD the wgpu backend cannot be instantiated at all, so there is nothing to probe. Those figures are reported as *not measured*, never as zero, and the backend label never claims a GPU measurement that a build flag alone would not justify. A Live verdict needs **every** cap respected *and* every figure measured: a missing GPU figure makes the benchmark **undecided**, not a pass. Getting a decided Live verdict needs a machine labelled as the reference one, and [docs/modes.md](../../docs/modes.md) still lists confirming that machine — and whether the 20 % cap applies to GPU and CPU both — as open questions.

The benchmark's report, including the budget verdict, is a pure function of the samples, so its tests inject measurements and assert structure (percentiles ordered, caps named, unmeasured figures named) rather than durations. Nothing in this crate's tests asserts a wall-clock number: that would test the machine's load.
