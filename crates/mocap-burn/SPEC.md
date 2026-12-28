# mocap-burn

Status: implemented on CPU, unvalidated; first `wgpu` measurements on one card · Owner: freya · Last revised: 2026-12-28

## Stack
- **Burn 0.22** as the tensor/autodiff/NN framework. Burn 0.22 uses a runtime-dispatched API: `Tensor<D>` and modules carry no backend type parameter, and the backend is chosen by the `Device` (`Device::flex()`, `Device::wgpu(..)`, `.autodiff()`).
  - `wgpu` feature (CubeCL): the primary GPU backend. Vulkan (NVIDIA/AMD/Intel), Metal (Apple), DX12 (Windows).
  - `flex` feature: pure-Rust CPU backend for unit tests and golden tests. (`ndarray` is deprecated in Burn 0.22.)
- No CUDA-only dependencies. Vendor-specific backends (e.g. CUDA/ROCm) MAY be optional features for speed but are never required for correctness.

### Framework seam (decided in M1, moved to `mocap-nn`)
The seam itself now lives in **[mocap-nn](../mocap-nn/README.md)**, a neutral crate: the mapper
side needs the same framework for its policy networks and may not depend on an extraction crate,
so the shared parts moved there and `tools/check_deps.py` enforces that only `mocap-nn` and
`mocap-burn` name `burn` directly. `mocap-nn` owns `backend` (the one place `Device::flex()` and
`autodiff()` are called), `convert`, the generic `blocks` (`ConvBlock`, `BottleneckBlock`, `C2f`,
`Sppf`, `AttentionBlock`, `constant_table`), `sam`, `optim`, `mlp`, `norm`, `policy`, `ppo`,
`checkpoint` and `quant` (the activation-quantisation hook, which is there because the blocks
that call it are). `mocap-burn` keeps what names a `mocap-vision` or `mocap-train` type: `backbone`,
`convnext`, `distill`, `head`, `iou`, `model`, `trainer`, and a `layers` holding `PyramidTransformer` and
`LlLmAttention`. `layers` re-exports the moved blocks and `lib.rs` re-exports
`mocap_nn::{convert, sam}`, so the paths this spec used before still resolve.

Everything outside the two Burn crates is framework-free:
- `mocap-data`: primitive data model (`TensorF32` = shape + flat `Vec<f32>`, `ImageBuf`, `BBox`, `Sample`/`Example`/`Batch`), the `Dataset` and `ObjectStore` traits, WIDER Face reader, preprocessing, seeded augmentation, deterministic splits and loader.
- `mocap-train`: the `TrainBackend` trait (`train_step`, `eval_step`, `predict`, `save_state`, `load_state`), cosine LR schedule, checkpoint envelope with resume, the `fit` loop, detection metrics and a scalar **reference implementation** of the IoU-family losses used as an oracle.
- `mocap-vision`: architecture configs with eager shape validation and constant tables (positional encodings).
- `mocap-burn`: layers, head, backbone, tensor-side losses (including the distillation losses) and `BurnTrainer: TrainBackend`/`DistillBackend`.

Switching framework means writing one new crate that implements `TrainBackend` and passes the same oracle tests; no dataset, loader, loop or checkpoint code changes. State crossing the seam is opaque bytes plus plain tensors.


## Vendor-agnostic validation
CI/test matrix: CPU `flex` (always), Vulkan (software or hardware runner), and manually run Metal/DX12. Each model has a numerical test comparing outputs to the CPU backend within a tolerance: `tests/gpu.rs`, which reports and skips where no device constructs. Status (M1): **the `wgpu` feature did not compile at all** until `NN-2` found it — `backend::gpu_device` called `Device::wgpu()` with no argument against Burn 0.22's adapter-selector signature, so this sentence was stale and nobody had built it. Fixed in `mocap-nn`. M1 contains a **performance gate**: face detector training throughput on wgpu must be within an agreed factor of the PyTorch baseline, otherwise revisit the stack decision. **The gate has no verdict**: its `wgpu` side is measured below, no PyTorch baseline has been measured, and no factor has been agreed.

**Run on 2026-12-28.** The flake's dev shell (`nix develop`) supplies the Vulkan loader the development machine lacked, and inside it the four GPU-gated items ran for the first time: the cross-backend numeric agreement test, the throughput measurement, the VRAM footprint report and the deformable-attention op spike. The next section records them. **One backend on one card was run** — Vulkan on an AMD Radeon RX 9070. Metal, DX12, a software Vulkan runner and a second GPU vendor are still unrun, so "vendor-agnostic" has been measured for one vendor. Nothing in CI runs any of it: there is no GPU runner, and without a device the tests skip.

### Measured on `wgpu`
**The machine.** AMD Radeon RX 9070 (RADV GFX1201) over Vulkan, radv Mesa 26.3.2; AMD Ryzen 7 7700X, 16 threads; inside `nix develop`. It is **not a named reference machine** — [DEC-11](../../docs/adr/dec-11-reference-machine.md) names none — so every figure here is about this machine and none is a Live verdict. It was also **not idle**: other builds and at least one other GPU user ran throughout. Load average read between 8 and 28 on the 16 threads at the start and end of the runs below, and `gpu_busy_percent` between 6 and 100 at their starts. Timings are therefore given run by run with their ranges, never as one number, and a ratio between two of them is good to its first digit at best.

**The build.** Burn 0.22.1, CubeCL 0.11.3, wgpu 30.0.1, f32 throughout, shaders as WGSL through naga. Two configurations, because the difference between them is larger than anything else in this section:

- `--features wgpu` — **what the workspace builds.** Its `burn` entry is `default-features = false`, which leaves out two things Burn's own default `wgpu` build switches on: *fusion* (consecutive tensor operations batched into one generated kernel instead of each being launched) and *autotune* (the candidate kernels for an operation timed on first use, the fastest kept). `cargo tree -e features` confirms neither is enabled.
- `--features wgpu,fusion,autotune` — two opt-in pass-through features added to `mocap-nn` and `mocap-burn` for this measurement. Not a default: see what it costs below.

#### Cross-backend agreement
`tests/gpu.rs`, 18 tests. Each case builds a module **once, on `flex`**, moves a copy to the GPU with `Module::to_device` — so both sides hold the same weights bit for bit and the comparison is about kernels, not about two backends' random generators — and runs one seeded input through both. What is asserted is the worst absolute deviation **as a fraction of the tensor's peak magnitude**: relative, because a freshly initialised `YoloBackbone`'s deepest map peaks at 1.4e-8 and an absolute bound would pass it whatever the GPU computed; relative to the peak rather than value by value, because a per-value bound on entries near zero asserts on rounding noise. Each case also asserts a non-zero peak.

| what | cases | worst deviation, as a fraction of the peak |
| --- | --- | --- |
| conv blocks: `ConvBlock` (eval, and in training mode on batch statistics), `BottleneckBlock`, `C2f` at two kernels, `Sppf` | 6 | 2.3e-7 |
| attention blocks: `AttentionBlock`, `PyramidTransformer`, `LlLmAttention` | 3 | 2.6e-7 |
| `YoloBackbone`, three maps peaking at 3.8e-4, 6.5e-6 and 1.4e-8 | 3 | 7.6e-7 |
| `ConvNextV2`, tiny at 64 px and atto at 224 px, three maps each, GRN weights non-zero | 6 | 1.2e-6 |
| `PyramidTransformerHead`, all four refinements; `Detection`, boxes and class logits | 6 | 5.3e-7 |
| `Detector` end to end, the boxes of all four stages | 4 | 1.3e-7 |
| the **folded** detector (`fold`, f32), all four stages | 4 | 2.2e-7 |
| the three M2 heads forward: `SegmentationHead` boxes, scores and mask logits, `SimccHead`, `SmplxHead` | 5 | 3.9e-7 |
| the IoU family, six kinds, loss and `1 - IoU` over 256 boxes | 12 | 5.7e-7 (CIoU) |
| `detection_loss` with padding and a degenerate box | 1 | loss `1.4188187` and IoU `6.745968e-2` on both, to the digits printed |
| `roi_align`; `deformable_sample` forward | 2 | 1.9e-6; 8.7e-8 |
| **one plain SGD step** from a shared checkpoint: the step's loss, then the predictions after it | 1 | loss `1.1066206` on `flex`, `1.1066203` on `wgpu`; predictions 3.7e-7 |
| **one SAM step** (rho 0.05, adaptive) | 1 | loss `1.0634148` / `1.0634143`; predictions 2.1e-6 |
| one SGD step through the ConvNeXt-V2 backbone | 1 | loss `1.2443259` on both; predictions 9.1e-8 |
| input gradients of the three M2 heads | 3 | `SegmentationHead` 2.7e-6, `SimccHead` 5.7e-7, **`SmplxHead` 2.6e-4** |
| `deformable_sample`, gradient with respect to the sampling locations | 1 | 2.2e-7 |

**The asserted tolerances** are `2e-5` for a forward pass and `1e-3` for anything that has been through a backward pass, an order of magnitude above the worst forward deviation and four times the worst backward one. Both backends are f32; they differ in summation order and in the transcendental functions the shader compiler supplies, and every measured deviation but one is that size. The one is `SmplxHead`'s input gradient: 2.6e-4 of a gradient peaking at 8.1e-5, an absolute deviation of 2.1e-8, a hundred times worse relatively than any other case. A sum-of-squares loss gave 5.6e-4 and the fixed random projection the test now uses gave 2.6e-4, so the loss is part of it and not all of it. **Why this head is not established** — its forward pass agrees to 3.7e-7 — and the backward tolerance is sized by it.

**What the comparison does not say.** No fault was injected on the GPU side, so the claim that a wrong kernel would be caught rests on the two sides sharing no kernel code and on deviations being five orders below the outputs — not on a demonstrated failure. The inputs are seeded noise and the weights are initialisations, or a few SGD steps from one; nothing here has seen data. And a training *step* agreeing says nothing about a training *run*: rounding differences compound, and after a few hundred steps the two backends will hold different weights.

**With fusion and autotune**, the same 18 tests: all 18 pass at the same tolerances. The worst cases are the same two — `SmplxHead`'s input gradient 2.6e-4, `SegmentationHead`'s 2.6e-6 — and the plain SGD step's loss reads `1.1066229` on `wgpu` against `1.1066206` on `flex`, a deviation in the sixth digit where the unfused build's was in the seventh. The debug-build file takes 215 s instead of 7 s, nearly all of it autotune's first-use timing. One run.

#### What was broken on `wgpu`, and what was done
1. **The detector could not train at all.** The first training step ever attempted panicked inside `burn-cubecl`: `interpolate_backward kernel failed … Bilinear interpolation backward is not supported by JIT backend`. Burn 0.22.1's CubeCL backends have a bilinear interpolate *forward* kernel and a backward for nearest only, and `PyramidTransformerHead` upsamples twice (`SegmentationHead` resizes twice too). **Fixed** in `mocap_burn::sampling`: bilinear interpolation is separable and linear, so the resize is two matrix products with one constant matrix per axis (`resize_bilinear_by_matmul`), and a matmul is differentiable everywhere. `head::upsample2` and `head::resize_to` take that form **only on an autodiff device that is not `flex`** (`needs_matmul_resize`): inference keeps the native kernel, and `flex` keeps the native op with its own backward, so no figure this spec measured on the CPU moved. On `flex` the matmul form agrees with the native op to 3.6e-7 and its gradient to 1.2e-6 (`tests/sampling.rs`); across backends it is covered by the training steps and the `SegmentationHead` gradient in the table above. The matrices are built and uploaded per call, which is an allocation a Live inference graph must not make — and does not, since inference never takes this path.
2. **The workspace's `wgpu` build is Burn without fusion or autotune**, which is a configuration fact rather than a defect, and is the largest single effect on throughput measured here. It is described under throughput, and it is why the two opt-in features exist.
3. **`NN-2`'s smoke check reported "no device" beside tests that were running on one.** The `wgpu` runtime registers once per process; `mocap-nn`'s other tests run on the default device, which with the feature on is the GPU, so whenever one of them got there first the check's own initialisation was refused (`Service already initialized`) and it printed outcome 2 with its no-driver advice. Seen in `cargo test -p mocap-nn --features wgpu` on this machine. **Fixed** in `mocap_nn::smoke`: that refusal now means a device exists, the smoke operation runs on it (the adapter's facts are reported as not read), and `check` probes once per process. `tests/gpu.rs` was not affected — it asks the check before touching a device.
4. **Nothing else.** Every ported block, head, backbone and loss ran forward on the first attempt, a `flex` checkpoint loads into a `wgpu` trainer through `save_state`/`load_state`, and SAM's perturb/restore runs unchanged.

#### Training throughput — a measurement, not the gate
`examples/gpu_throughput.rs` times `BurnTrainer::train_step` on one fixed batch: the host-to-device upload, the forward pass, the loss with its scalar read-backs, the backward pass and the SGD update — twice over under SAM — with the clock stopped after `Device::sync`. The model is the prototype's shape: `HeadConfig::prototype()` (a 320-channel 7x7 deepest map, five slots, four heads) on 224x224 inputs, batch 64, behind the from-scratch `YoloBackbone` or a randomly initialised ConvNeXt-V2 atto. The batch is **seeded noise** — there is no dataset — so data loading and augmentation are outside every figure. `--infer` times `predict` instead, for scale.

```
nix develop -c cargo run --release -p mocap-burn --features wgpu[,fusion,autotune] --example gpu_throughput -- \
    --backend wgpu --backbone yolo|convnext-atto --batch 64 --steps 5 --repeats 5 --warmup 2 [--sam|--infer]
nix develop -c cargo run --release -p mocap-burn --features wgpu --example gpu_throughput -- \
    --backend flex --backbone yolo|convnext-atto --batch 64 --steps 1 --repeats 3 --warmup 1 [--sam|--infer]
```

Images per second, seed 0. Each `wgpu` cell is the **median of each of three runs** (a run is five repeats of five steps) and, in brackets, the slowest and fastest single repeat across all three. `flex` was run once, three repeats of one step.

| backbone, step | `flex` | `wgpu` | `wgpu` + fusion + autotune |
| --- | --- | --- | --- |
| Yolo, plain SGD | 3.8 [3.7 – 4.9] | 35.2 / 48.9 / 46.4 [27.4 – 49.4] | 207.5 / 120.4 / 137.9 [102.8 – 208.5] |
| Yolo, SGD + SAM (rho 0.4, adaptive) | 2.4 [2.4 – 2.5] | 14.5 / 16.6 / 16.2 [12.3 – 22.6] | 41.4 / 69.0 / 46.2 [38.2 – 82.4] |
| ConvNeXt-V2 atto, plain SGD | 3.8 [3.3 – 3.8] | 24.5 / 33.8 / 32.0 [23.0 – 34.6] | 98.5 / 130.8 / 148.1 [87.2 – 175.3] |
| ConvNeXt-V2 atto, SGD + SAM | not measured | 14.9 / 14.9 / 13.0 [10.7 – 17.2] | 53.0 / 51.2 / 42.3 [23.0 – 81.4] |
| Yolo, forward only | 15.8 [15.4 – 16.1] | 181.6 / 184.6 / 165.5 [162.5 – 185.5] | 205.4 / 251.3 / 310.5 [189.6 – 337.0] |
| ConvNeXt-V2 atto, forward only | 9.3 [7.2 – 9.9] | 212.7 / 211.7 / 211.6 [192.8 – 215.3] | 407.4 / 326.9 / 373.1 [311.3 – 417.5] |

**What can be said.** On this machine `wgpu` trains the detector roughly an order of magnitude faster than `flex` as the workspace builds it, and fusion plus autotune are worth a further factor of about three to four on a plain SGD step. The spread is the caveat in both directions: the fused configuration's three medians for one cell range over almost a factor of two, the second run started with the card reading 100 % busy from another process, and `flex` was competing for its cores with other builds the whole time, which flatters the GPU.

**What cannot be said: whether the gate passes.** The gate is throughput *relative to PyTorch*. No PyTorch baseline was measured — the dev shell has no PyTorch and nobody has run the legacy trainer on this card — and no acceptable factor has been agreed. These are absolute figures on a busy machine; they are the numerator of a ratio with no denominator. What they do settle is narrower: a training step runs on `wgpu`, and which Burn configuration is measured matters more than anything else about the measurement, so a baseline comparison must name it.

**Why the unfused build is slow**, measured rather than guessed. CubeCL's profiler (`CUBECL_DEBUG_OPTION=profile`) over exactly one ConvNeXt-atto training step at batch 8 logs **6,970 kernel launches** and 353.64 ms of device time. 4,746 of the launches are elementwise — `KernelBinop` 2,744, `KernelScalarBinop` 1,520, `UnaryFloat` 482 — and together cost 23.97 ms; fusing those is what fusion is for. The device time is elsewhere: `ReduceKernel` 196.30 ms over 699 launches (the sums and means of LayerNorm, GRN, the BatchNorm statistics and every broadcast's backward), `MatmulEntry` 71.48 ms over 248, `DirectConv2dKernel` 44.05 ms over 80, `ConvTranspose2dDirectNhwcKernel` 12.24 ms over 39. One exploratory unprofiled run of that configuration read 11.7 images/s, about 0.7 s a step, which would put roughly half the step outside device time; that comparison is across two runs and is an estimate. One profile, one step, one batch size, and the step profiled was the process's first, so only its device times are quoted and not its wall time.

**What fusion and autotune cost.**
- *Warm-up.* The first two steps of a process took 3.7 – 15.2 s without them and **50 – 99 s** with them, in every one of the twelve fused training runs. That is shader generation and kernel timing, paid again by each process here; nothing was done to persist it.
- *Reproducibility.* Without them the same seed printed the same last loss in all three runs (`0.7947023` for Yolo SGD). With them it printed `0.79470205`, `0.7935115` and `0.794385`. Inferred, not verified: autotune picks kernels by timing, timings vary on a shared machine, and a different kernel sums in a different order.
- *Agreement with `flex`*: unchanged at the tolerances asserted (above), from one run — and autotune's kernel choice was seen to vary between processes, so one run is one sample of it.

**SAM costs more than its two passes.** A SAM step is two forward-backward passes, so half the SGD throughput is the expectation; measured, it is about a third without fusion and anywhere from a fifth to somewhat over a half with it. `mocap_nn::sam`'s norm visitor reads one scalar back from the device **per parameter tensor** (`into_scalar` inside `NormVisitor::visit_float`), which on a GPU is one synchronisation per tensor. That the read-backs exist is read off the code; that they account for the gap is inferred and was not measured, and the visitor was left alone because summing on the device instead changes the rounding of every SAM figure asserted on `flex`.

#### VRAM footprint
`examples/gpu_vram.rs`, one model per process — the allocator's pools only grow, so a second model in the same process would be measured on top of the first one's high-water mark. Three sources side by side, because they answer different questions: what was **sized up front** (the parameter count times four bytes, and for the detector the activation values `BurnTrainer::calibrate` counts at its sites — arithmetic, no device); **Burn's accounting** (`Device::memory_pool_usage`: bytes handed to live tensors, and bytes reserved from the driver with pages kept for reuse, sampled after every step); and **the kernel's** (amdgpu's per-process `drm-memory-vram` from `/proc/self/fdinfo`, which is what the process costs the card, shader and pipeline objects included). The device-wide `mem_info_vram_used` is printed and not tabulated: it moved by the same amount as the per-process figure while other processes held about a gigabyte of the card.

```
nix develop -c cargo run --release -p mocap-burn --features wgpu --example gpu_vram -- \
    --model yolo|convnext-atto|segmentation|simcc|smplx --mode infer|train --batch N [--steps 8]
```

MiB, `--features wgpu`, eight steps each. A process with the device open and no model reads **42.89** from the kernel and 8.05 reserved by the allocator; every row below includes that.

| model, mode, batch | weights, sized | activations, sized | allocator in use | allocator reserved, peak | process VRAM (kernel) |
| --- | --- | --- | --- | --- | --- |
| Yolo detector, inference, 1 | 42.98 | 9.30 | 43.01 | 76.12 | 171.43 / 168.84 |
| Yolo detector, inference, 8 | 42.98 | 74.43 | 43.01 | 208.12 | 337.26 / 333.24 |
| Yolo detector, training (plain SGD), 8 | 42.98 | 74.43 | 85.62 | 824.12 | 1310.04 / 1308.75 |
| Yolo detector, training, 64 | 42.98 | 595.46 | 85.62 | 5472.12 | 5574.09 / 5574.07 |
| ConvNeXt-V2 atto detector, inference, 1 | 37.74 | 2.19 | 37.78 | 70.86 | 214.75 / 187.50 |
| ConvNeXt-V2 atto detector, inference, 8 | 37.74 | 17.49 | 37.78 | 202.86 | 315.55 / 329.84 |
| ConvNeXt-V2 atto detector, training, 8 | 37.74 | 17.49 | 75.14 | 972.87 | 1581.67 / 1571.27 |
| ConvNeXt-V2 atto detector, training, 64 | 37.74 | 139.92 | 75.14 | 6670.87 | 6778.05 / 6775.46 |
| `SegmentationHead`, inference, 1 | 0.24 | not counted | 0.25 | 11.21 | 80.35 / 95.88 |
| `SimccHead`, inference, 1 | 0.37 | not counted | 0.37 | 11.12 | 100.86 / 95.69 |
| `SmplxHead`, inference, 1 | 0.11 | not counted | 0.12 | 8.90 | 100.88 / 118.82 |

**No Live tier is in this table, because none exists.** The distilled, re-parameterised Live student is unbuilt (`Backbones`, `VIS-7`), so "the footprint is reported per tier" (`Model tiers and Live budget`) is met for the models that exist: the two detectors, which are Transfer-side candidates at the prototype's shape, and the three M2 heads alone on synthetic feature maps at the cascade's default config. Nothing here is compared against the Live VRAM cap — that cap is a fraction of a reference machine [DEC-11](../../docs/adr/dec-11-reference-machine.md) has not named.

What the table shows:
- **The up-front figure predicts the weights and nothing else.** Allocator bytes in use after a forward pass are the weights to within 0.04 MiB, and in training twice that (consistent with one optimiser buffer per weight; inferred from the factor, not traced). But the activation count is not a footprint: going from batch 1 to batch 8 adds 132.00 MiB of reservation to either detector, 18.86 MiB per image, against 9.30 MiB per image counted for Yolo and 2.19 for ConvNeXt, which has 31 sites to Yolo's 59 — the count follows where the sites are, and the allocation does not. A tier that reserves VRAM "up front from the selected tier" ([modes](../../docs/modes.md)) cannot do it from this count.
- **Reservation is the step's high-water mark and stays.** Training at batch 64 reserves 5.4 – 6.6 GiB while 75 – 86 MiB is live between steps. It grows once, between the first step and the second (3,064 to 5,472 MiB for Yolo), and a 40-step trace then reads 5,472 MiB after every step: a pool that settles, not a leak.
- **The kernel's figure is higher than the allocator's**, by 95 MiB (Yolo inference, batch 1) to 609 MiB (ConvNeXt training, batch 8). The difference is everything the allocator does not own — pipelines, staging buffers, the driver's own — and it is the kernel's figure a budget would be charged.
- **Weights arrive lazily.** After the model is built the allocator holds 0.45 MiB; the 43 MiB appear with the first forward pass. A footprint read before the first step is not the model's.

**Spread.** The whole table was run twice, an hour apart. Every allocator figure repeated to the hundredth of a MiB, which is what a deterministic allocator on a fixed graph should do. The kernel's figure did not: it is given as `first / second` run, agrees to a few MiB for the detectors in training, and differs by up to 27 MiB (ConvNeXt inference, batch 1) and by 18 MiB in either direction for the heads — whose rows are therefore mostly the process's fixed cost, about 80 – 120 MiB, rather than anything about the head. The detectors' parameter counts are 11,265,884 (Yolo) and 9,893,144 (ConvNeXt-V2 atto) including the prototype head; the heads' are 62,936, 96,720 and 29,612. Fusion and autotune were not measured for memory.

#### Op coverage and the deformable-attention spike (`BURN-6`)
The five named ops, then the spike. **None needs a custom kernel to run**; one would be faster with one.

| op | on `flex` | across backends |
| --- | --- | --- |
| depthwise conv, LayerNorm, GELU, GRN | `tests/ops.rs`: ConvNeXt-V2, where all four live, against a scalar `f64` oracle of the network written out as loops — worst deviation 5.8e-7 on maps peaking at 1.7 – 3.5. Dropping GRN from the oracle moves the deepest map by 3.1, and making the depthwise kernel read the neighbouring channel by 0.80, so the assertion would notice either. | ConvNeXt-V2 forward at two widths, and a training step through it for the four backward passes (table above). |
| RoIAlign | `sampling::roi_align`, new: the `aligned` form over `grid_sample_2d`, against a scalar oracle on a non-square map with non-square, fractional and frame-leaving boxes at three `RoiConfig`s (worst 9.2e-7), and a ramp test that pins the half-cell convention without the oracle. | 8 RoIs to 14x14 at stride 16: 1.9e-6 of the peak. |
| deformable attention's sampling core | `sampling::deformable_sample`, new: per-query bilinear reads at learned locations, weighted and summed, against a scalar oracle including locations outside the map (6.0e-7), and **its gradient with respect to the sampling locations against central differences** (worst 3.4e-4 on components up to 4.8). | Forward 8.7e-8 of the peak; the location gradient 2.2e-7. |

**RoIAlign is written and not wired.** `SmplxHead` still takes an already-aligned patch; nothing calls `roi_align` between step 2's boxes and step 3's head, because there is no cascade to call it from. Two stated deviations from torchvision: the boxes are plain data, so no gradient flows into them, and a sample outside the map reads the border value where torchvision zeroes one more than a cell outside — a difference only for a box that leaves the frame. It gathers the map once per RoI, which is fine for eight instances and not for hundreds of proposals.

**The spike's question was whether Burn's `wgpu` backend can express and run bilinear sampling at learned offsets, and how fast.** `examples/gpu_sampling.rs`: one 40x40 stride-16 map of a 640 px frame, 256 channels, two images; every one of the 1,600 positions a query reading 32 locations (eight heads of four points — a Deformable DETR encoder layer's sampling), beside dense attention over the same 1,600 tokens (`MultiHeadAttention`, eight heads), which is what deformable attention exists to be cheaper than. Milliseconds per call, median of 20 after one discarded, each call ending in a scalar read-back; two runs of each, as `a / b`.

```
nix develop -c cargo run --release -p mocap-burn --features wgpu[,fusion,autotune] --example gpu_sampling -- --backend both --repeats 20
```

| | `flex` | `wgpu` | `wgpu` + fusion + autotune |
| --- | --- | --- | --- |
| `deformable_sample`, inference | 171.5 | 1.47 / 1.66 | 1.70 |
| `deformable_sample`, forward + backward to features, weights and locations | 3146.5 | 45.2 / 45.4 | 66.3 |
| dense attention, inference | 354.5 | 8.24 / 9.23 | 4.90 |
| dense attention, forward + backward | 956.4 | 36.6 / 39.2 | 20.5 |
| `roi_align`, 8 RoIs to 14x14, inference | 7.39 | 0.31 / 1.48 | 0.36 |
| `roi_align`, forward + backward to features | 165.6 | 2.37 / 5.86 | 3.52 |

`flex` and the fused build were run once. The two `roi_align` rows are sub-millisecond calls on a shared card and their two runs differ by a factor of two to five; read them as "about a millisecond" and no finer. The largest single-call range inside one run was 52.5 – 71.0 ms (fused `deformable_sample` backward).

**The answer has two halves.**
- **Inference: yes, natively, and fast.** `grid_sample_2d` is a CubeCL kernel in Burn 0.22 (`burn-cubecl`'s `kernel::grid_sample`), bilinear only, with all three padding modes. Sampling 102,400 locations costs about 1.5 ms, a fifth of dense attention over the same tokens in the unfused build.
- **Training: yes, and through a slow path.** `burn-autodiff` 0.22.1 does not implement `float_grid_sample_2d`, so on an autodiff device the op falls back to the backend-generic reference decomposition (`burn-backend`'s `float_grid_sample_2d_ref`): the same arithmetic composed from slices, gathers and multiplies, and differentiated through those. Read off the source; the measurement agrees with it — forward plus backward costs about thirty times the forward kernel, where dense attention's ratio is about four, so **training through deformable sampling is slower than the dense attention it replaces** at this size (45 ms against 37 – 39 ms unfused; 66 ms against 21 ms fused, one run). The gradient is right — it matches central differences on `flex` and `flex` on `wgpu` — it is only expensive.

So the roadmap's fallback, a custom CubeCL kernel, is **not needed for the op to exist, for inference, or for correctness**. It is what a *training-speed* requirement would call for: a `grid_sample_2d` backward (the scatter of each output gradient into its four taps, and the two location derivatives) registered as one autodiff node in place of the decomposition. That kernel was not written. Nothing in this workspace trains through deformable attention yet, there is no multi-scale multi-head layer around `deformable_sample`, and Burn's own `DeformConv2d` — which does have a CubeCL backward — was not measured.

## Backbones
Strategy: reuse best-practice pretrained backbones rather than training from scratch.
1. Pick a small set per tier: **Transfer** is backbone-agnostic by measurement (ConvNeXt V2, DINOv2/DINOv3 ViTs, Sapiens as options; ViT support needs attention, positional embeddings and large-token inference in Burn); **Live** is whichever candidate wins the robustness bake-off ([vision survey](../../docs/research/vision-survey.md)), DINO-pretrained small models first. CNN details: ([vision survey](../../docs/research/vision-survey.md)): **ConvNeXt V2** for Transfer (start: V2-atto as in the prototype) and a **re-parameterised RepViT-class or MobileNetV4-class** student for Live, distilled from it. Heads: RTMDet-Ins-style segmentation, RTMW-style keypoints (coordinate classification), Multi-HMR-style SMPL-X. Port architectures, not AGPL code.
2. Port architecture to Burn; convert weights from timm/PyTorch via `safetensors` (preferred) or ONNX import; a one-off Python script in `tools/` does the export, the Rust side only reads files.
3. Verify with a parity test: same input tensor → feature maps within tolerance of the PyTorch outputs (golden tensors stored in the repo/test assets). **This runs since 2026-12-28 (`BURN-3`)**, against goldens PyTorch wrote; the measurements, the commands and what is not covered are in [Parity against PyTorch](#parity-against-pytorch-burn-3). `tests/convnext.rs` holds the harness, factored into `load_golden_pair` and `check_parity`. A small randomly initialised pair is committed and always compared; the pretrained ConvNeXtV2-atto pair is 15 MB, is not committed, and its test skips when the files are absent, printing the command that produces them. Around the comparison: the harness is run against synthetic golden files the test writes itself — self-consistent rather than authoritative — to show that it reports the first missing tensor, a wrong golden and a misshapen golden by name rather than passing. Separately, dropping any one tensor `tools/export_timm.py` writes makes the loader fail and name it, so a renamed weight cannot leave a layer silently randomly initialised, and a test reads the exporter script to pin the names the two sides share.
4. Fine-tune with the **two-step recipe** from the prototype: (a) freeze backbone, train head until converged; (b) unfreeze and fine-tune the whole network with a lower learning rate.

Fine-tuning modes: two-step freeze/unfreeze, frozen backbone with lightweight adapters, low-rank adapters for large ViTs, and distillation from ViT teachers into CNN students. Re-parameterisation: multi-branch blocks train and are folded into plain convolutions at export, so inference graphs are fixed and quantisation-friendly. Op coverage to verify in Burn/CubeCL: depthwise conv, LayerNorm, GELU, GRN, RoIAlign.

### ViT backbones (`BURN-4`)
The bake-off's ViT candidates ([vision survey](../../docs/research/vision-survey.md): DINOv3
ViT-S/16 and DINOv2 ViT-S/14) are one encoder, `vit::Vit`, under four configurations. They
differ in how position enters and in a handful of timm tensor names, and in nothing else:

| `VitConfig::` | timm model | Patch | Prefix tokens | Position | Query/key/value bias |
| --- | --- | --- | --- | --- | --- |
| `dinov3_vits16()` | `vit_small_patch16_dinov3` | 16 | class + 4 registers | axial rotary, temperature 100 | none |
| `dinov3_vits16_qkvb()` | `vit_small_patch16_dinov3_qkvb` | 16 | class + 4 registers | axial rotary, temperature 100 | query and value |
| `dinov2_vits14(grid)` | `vit_small_patch14_dinov2` | 14 | class | learned table, with a class entry | fused |
| `dinov2_vits14_reg4(grid)` | `vit_small_patch14_reg4_dinov2` | 14 | class + 4 registers | learned table, patches only | fused |

All four are width 384, depth 12, 6 heads, MLP ratio 4, pre-norm blocks with layer scale, and
take images in `[0, 1]` (ImageNet normalisation is inside, as for `ConvNextV2`). The widths,
names and LayerNorm epsilons (1e-5 for DINOv3, 1e-6 for DINOv2) were read off timm 1.0.32's own
models, not recalled. Only the small size has a preset because only the small size is a Live
candidate; a larger one is the same struct with other numbers.

**Both positional schemes are required, so both are here.** The two families cannot share one:
- **DINOv3: rotary** (`PosEmbed::Rope`). Nothing is learned or stored. Patch centres are
  normalised per axis to `[-1, 1]`, and the per-head queries and keys of the *patch* tokens are
  rotated in every block; the class and register tokens are not. The table is a function of the
  grid (`vit::rope_table`), so one loaded model runs at any input that is a whole number of
  patches — which is what makes a 224 px Live input and a 448 px one the same weights. Only the
  inference-time table is ported: the coordinate shift/jitter/rescale DINOv3 *trains* with is
  not, so fine-tuning here is without that augmentation.
- **DINOv2: a learned absolute table** (`PosEmbed::Learned`), added once after the patch
  embedding. The released table is 37x37 (518 px); `Vit::from_weights` resamples it **once, at
  load time, in plain Rust** to the grid the config names (`vit::resample_pos_embed`: separable
  bicubic, antialiased, corners not aligned — timm's `resample_abs_pos_embed`). The inference
  graph therefore carries a fixed table and no interpolation op, and the resampled table is
  bit-identical on every backend; the cost is that a DINOv2 model is built for one grid and
  refuses another by name rather than re-interpolating per call. A class-embedded table's class
  entry is folded into the class token at load: timm adds the two before the first block and
  nothing else reads either.

Attention is written out in `vit` rather than taken from `burn::nn::attention`: timm stores one
fused `qkv` projection, and rotary position has to act between that projection and the dot
product, which Burn's `MultiHeadAttention` does not expose. The blocks stay in this crate beside
`ConvNextV2`'s rather than in `mocap-nn`, because their field layout is timm's checkpoint layout
and not a framework-generic block; `mocap_nn::blocks::AttentionBlock` is post-norm with separate
projections and could not load these weights.

**What the heads get.** `Vit::forward` returns `VitTokens`: the prefix tokens, the patch tokens
and the grid, with `map()` giving the `[B, 384, rows, cols]` map at the patch stride and
`sequence()` timm's `forward_features` layout. A plain ViT has no hierarchy, and every head here
takes three maps, so `VitBackbone` adds `VitPyramid` — ViTDet's simple feature pyramid reduced
to one layer per level: a stride-2 transposed convolution, a 1x1 convolution and a stride-2
convolution, giving half, one and two patch strides (8/16/32 at patch 16, 7/14/28 at patch 14)
at the head's `C/4, C/2, C` widths. **That adapter is this crate's own and is never part of a
checkpoint**; it is not DEIMv2's Spatial Tuning Adapter, and whether one layer per level is
enough is a bake-off question, not something asserted here. `BackboneSpec::Vit` puts it under
`Detector` and `BurnTrainer`. Freezing means something slightly different for it: for the two
convolutional backbones the three maps are detached, for a ViT the *encoder's tokens* are, so
the adapter still trains (`freezing_the_encoder_still_trains_the_pyramid_adapter`: the tokens
move by exactly 0 when frozen and the deepest map still moves).

**Weights and parity.** `Vit::from_weights` reads timm's names from a `WeightMap`
(`tools/export_timm.py` handles any `vit_*` model: `<name>.safetensors` plus a golden pair of
`input` and `tokens`). Dropping any one tensor a timm ViT holds makes the loader fail and name
it, for all four layouts. Unlike `BURN-3`'s ConvNeXt parity, **this parity does not skip**:
`tests/assets/vit/` holds four golden pairs written by timm itself (`--random-init --tiny`:
timm's real DINOv2/DINOv3 classes at width 16 and depth 2, about 0.5 MB in all), and
`matches_timm_golden_tokens_for_every_committed_tiny_variant` holds the port to them at a
relative tolerance of 1e-4. Measured: **9.1e-7, 7.3e-7, 9.1e-7 and 6.9e-7** of the largest
golden magnitude, for the four rows of the table in order. Between them the four pairs exercise
rotary position on a non-square 2x3 grid, the separate query/value bias, a class-embedded table
shrunk 7x7 to 2x3 and a patch-only table enlarged 2x2 to 3x4. At full ViT-S size the same
comparison reads pairs from `target/golden` and skips when they are absent, as they are in a
fresh checkout (86-88 MB each, not committed); generated here with `--random-init --size 224`
they measured **9.4e-7, 1.5e-6, 1.4e-6 and 1.1e-6**.

What that parity is and is not: it is this port against timm 1.0.32 on **randomly initialised**
weights. No released DINOv2 or DINOv3 checkpoint has been loaded — there is no network here, and
DINOv3's licence is an open audit item — so "the pretrained weights load and reproduce their
features" is inferred from the names and shapes being timm's, not observed.

One thing the goldens taught: the first set **matched at the wrong rotary temperature**. timm
initialises its matrices at a standard deviation of 0.02, which leaves every attention logit
near zero and the attention uniform, so queries, keys and rotary position changed nothing and a
port wrong in any of them would have passed. The exporter now draws the matrices at fan-in scale
under `--random-init`, and `the_committed_goldens_tell_a_wrong_port_apart` breaks the port four
ways — the temperature, the missing bias, the table's class entry, one patch entry — and
requires each golden to notice. (Its own first draft perturbed every channel of a token by the
same amount, which each LayerNorm removes; it perturbs half of them now.)

**Learning.** `a_detector_on_a_vit_backbone_overfits_four_rectangles` is
`detector_overfits_four_rectangles` with a 2-block rotary ViT under the head: mean IoU
**0.051 to 0.934** and loss 1.300 to 0.165 over 400 steps on `flex`, against a control run of
the same loop from the same seed at learning rate 0 whose IoU stays at exactly 0.0509. As with
every learned assertion here it is a decrease on four synthetic rectangles, not a quality bar.

**On the GPU** (`tests/vit_wgpu.rs`, `cargo test -p mocap-burn --features wgpu --test vit_wgpu
-- --nocapture`; it reports and skips without the feature or without an adapter, by
`mocap_nn::smoke`'s convention). Run on 2026-12-28 on the development machine's AMD Radeon RX
9070 (Vulkan, radv Mesa 26.3.2), with synthetic weights at the candidates' real size:
- **Agreement.** The same weights and the same 2x3x224x224 input give tokens on `flex` and on
  `wgpu` that differ by at most **7.7e-7** (DINOv3 ViT-S/16, 201 tokens) and **8.9e-7** (DINOv2
  ViT-S/14 with registers, 261 tokens) against largest magnitudes of 0.87 and 0.91 — relative
  8.9e-7 and 9.9e-7. The test asserts under 1e-3. This is the encoder only; the pyramid
  adapter's three convolutions are not compared across backends here.
- **Forward latency**, batch 1, encoder only, each pass timed until the patch tokens are read
  back to the host, median / fastest in ms (3 runs on `flex`, 30 after 5 warm-up on `wgpu`):

  | Model | Input | Tokens | `flex` | `wgpu` |
  | --- | --- | --- | --- | --- |
  | DINOv3 ViT-S/16 | 224 | 201 | 213.8 / 209.6 | 24.98 / 13.79 |
  | DINOv2 ViT-S/14 reg4 | 224 | 261 | 286.3 / 265.2 | 24.52 / 15.93 |
  | DINOv3 ViT-S/16 | 448 | 789 | 1234.7 / 1170.0 | 39.18 / 22.08 |
  | DINOv2 ViT-S/14 reg4 | 448 | 1029 | 1799.5 / 1684.3 | 36.69 / 31.42 |

  These are one run's figures and are **not a Live verdict**. The machine is not a named
  reference machine ([DEC-11](../../docs/adr/dec-11-reference-machine.md)); other jobs were
  building and using the same GPU at the time, which is why median and fastest are far apart
  and why an earlier run of the same test read 40.1 / 15.4 for the first row; the binary is the
  test profile (this crate unoptimised, dependencies at opt-level 2); and the weights are
  synthetic. What they do show is that attention over about a thousand tokens runs on `wgpu`
  at all, and in tens of milliseconds rather than seconds. Nothing is asserted about them.
  Not measured: VRAM, batch throughput, f16, the detector end to end on a ViT, any training
  step on `wgpu`.

## Heads and layers to port
See the port table in [roadmap](../../docs/roadmap.md).

**Landed.** `ConvBlock`, `BottleneckBlock`, `C2f`, `Sppf` and `AttentionBlock` (in
`mocap_nn::blocks`, re-exported from `layers`); `PyramidTransformer` and `LlLmAttention` (in
`layers`, because they name `mocap_vision::posenc`); `PyramidTransformerHead`, the YOLOv8-style
`Detection` and the three M2 heads below — `SegmentationHead`, `SimccHead`, `SmplxHead` (all in
`head`); `YoloBackbone`, `ConvNextV2` and the plain `Vit` with its pyramid adapter (in `backbone`,
`convnext`, `vit` — [ViT backbones](#vit-backbones-burn-4)); positional encodings as
constant tables in `mocap_vision::posenc`. Shape contracts and a gradient-flow assertion for the
blocks and the two box heads are in `tests/layers.rs`; the three M2 heads are in `tests/heads.rs`.

**Not here.** The `VQVAE` for the motion/latent prior belongs in
[mocap-nn](../mocap-nn/README.md), which already lists it as planned. The prior is consumed by the
mapper side (`mocap-rl`/`mocap-style` in the roadmap's port table), and the
[dependency rule](../../docs/architecture.md) forbids the mapper from depending on an extraction
crate — which is exactly why the framework seam moved out of here in the first place. Nothing in
a VQVAE names a `mocap-vision` or `mocap-train` type, so there is no reason for it to be the one
shared network that lives on the extraction side.

### The three M2 heads (`BURN-5`)
Three heads, in `head` beside the two box heads, each built from the blocks that were already
here. **No new primitive was written and no new dependency added**: the dynamic convolution of
the segmentation head is a matmul, because a 1x1 convolution *is* a contraction over channels,
and the two attention heads reuse `AttentionBlock` and `LlLmAttention`. `BURN-6`'s op list is
untouched by this work except for one entry, noted below.

Every width below is read out of the `mocap-vision` config that declares the head, and every
slot order is the `mocap-core` topology the head claims to emit. Nothing here has seen data:
what is asserted is the shapes, the slot layout, and that each head overfits a synthetic batch.

**`SegmentationHead` — RTMDet-Ins-style instance masks (cascade step 2).** RTMDet-Ins separates
*what* a mask is made of from *which* instance owns it: one shared mask-feature map per frame
plus a per-instance **dynamic kernel** that is predicted rather than trained. The port keeps
that. The stride-8 map becomes `MASK_FEATURE_CHANNELS = 8` mask features (resolution is what a
mask wants); the stride-32 map becomes one slot vector per instance (context is what a kernel
wants), pooled to 1x1 exactly as `PyramidTransformerHead`'s initial predictor is. A slot is
`instance_slot_values() = 102` numbers: `mask_kernel_values() = 97` of dynamic kernel, 4 of box
and 1 of score. The 97 is two 1x1 convolutions with biases over `8 + 2` channels through a
hidden 8 — the 2 are RTMDet-Ins's coordinates relative to *that instance's own* predicted
centre, which is what lets one shared feature map serve eight instances. Boxes go through
`BoxParam::CenterSize`, the detector's own parameterisation, so they are in `[0, 1]` and ordered
by construction; scores and masks are logits, because a loss wants the logit.
`SegmentationConfig`'s validation says "the mask head upsamples by 2, so the mask side must be
even", so the head predicts at `mask_size / 2` and ends in one bilinear x2 — that rule is about
this upsample. `interval_frames` is the cascade's business, not a head's. The head takes the pyramid triple
every other head here takes but uses only its ends, which the type documents.

**`SimccHead` — RTMW-style coordinate classification (cascade step 4).** RTMPose and RTMW
neither regress a coordinate nor decode a heatmap: each keypoint gets one **classification over
bins per axis**. The port is a 1x1 convolution to one channel per keypoint, each keypoint's
flattened map embedded to a token, one attention block over the keypoint tokens, and one linear
per axis to the bins; the output is `[B, keypoints, axes, bins]` logits. `SimccConfig` takes the
keypoint count, the order and the axis count from the declared `OutputContract`s, so the 144
slots of the default cascade are canonical55 then hand21 then face68, in that order, and
`slot_ranges()` is what a consumer maps a slot back through.

One deviation, stated rather than hidden: **the token mixer is `AttentionBlock`, not a gated
attention unit**. RTMPose's GAU does not exist in this workspace and writing one would be a new
primitive for a difference in the mixer, not in the head's contract.

**The bin count is read, not derived** (`VIS-10`). When `BURN-5` landed, nothing in
`mocap-vision` declared one, so `SimccConfig::bins` was this crate's own: the pixel extent the
head sees times a `SIMCC_SPLIT = 2.0` held here. `mocap-vision` now declares it
(`CascadeConfig::keypoint_bins`, `RefineConfig::keypoint_bins`, validated eagerly by
`outputs::simcc_bins_bounds`), `SIMCC_SPLIT` and `simcc_bins` moved there with it, and
`from_cascade`/`from_refine` read the field. The figures are unchanged, because the declared
defaults are the derivation that was being done here: **448** over the RoI's 224 px
(`CascadeConfig::roi_extent`) and **512** over the refine stage's 256 px crop, asserted against
the config's field rather than recomputed. A config that declares something else is followed:
`simcc_slots_are_the_declared_topologies_in_order` builds a 256-bin cascade and gets a 256-bin
head, and one declaring 223 bins over 224 px is refused by `mocap-vision` before this crate sees
it.

**No figure in the overfit table below moved.** `keypoint_head_overfits_a_synthetic_hand` builds
its `SimccConfig` by hand at **32** bins over a synthetic feature map, not through
`from_cascade`, so the plateau is still **1.8244674** against the same continuous-entropy floor
of **1.8244036**; the test asserts within 1% of the floor it computes, and neither the floor nor
the measurement depends on where the cascade's 448 comes from.

**`SmplxHead` — Multi-HMR-style SMPL-X (cascade step 3).** Multi-HMR's human perception head is
one **query token per person** cross-attending the backbone's tokens and then an MLP to the body
parameters: no per-joint heatmap, no iterative regressor. The port is that shape over one
instance's RoI patch, with `LlLmAttention` as the cross-attention — it is already
query-to-memory attention with positional tables on both sides, which is exactly what this head
needs. Widths are `SmplxHeadConfig::values()`: `3 * SMPLX_JOINTS` pose values, `shape_coeffs`,
`expression_coeffs` and a 3-vector camera when asked — 188 at the default — and `split()` cuts
them in that order into `[I, 55, 3]` axis-angle plus the coefficient blocks, omitting the ones
the config switches off rather than emitting a zero-width tensor. The 55 pose rows are SMPL-X
joint order, which is the Canonical Rig's deform-bone count, and `canonical_bone` names every
one of them.

Two deviations again. Multi-HMR's query comes from a **detection score map**, which does not
exist at this seam — step 2 supplies the instance and step 3 gets a patch — so the query is the
patch's own pooled summary. And the patch arrives **already aligned**: nothing cuts it for this
head, so it takes the RoI patch as its input rather than cutting one. The op has since been
written for `BURN-6` — `sampling::roi_align`, see "Measured on `wgpu`" — and is **not wired in**:
nothing calls it between step 2's boxes and this head.

**Measured: three overfits, with the untrained figure beside each.** `tests/heads.rs`, on `flex`,
Adam, a synthetic **feature map** rather than an image in every case — the head is what is
under assertion, and backbone-through-head learning is already asserted by
`detector_overfits_four_rectangles`. Each test prints the quantity it is about before and after
training and asserts on the ratio, because `mocap-nn`'s `RL-10` work found a convergence
assertion that proved nothing: a small initialisation gain had left the untrained model already
at the target.

| head | task | loss | the quantity that matters |
| --- | --- | --- | --- |
| `SegmentationHead` | two rectangle instances per sample, two samples, 300 steps at lr 3e-3 | 0.85288894 -> **0.00088540395** | mask IoU 0.31363636 -> **1** (exactly: every thresholded pixel of a 14x14 mask), box error 0.23519152 -> **0.0006863368** |
| `SimccHead` | a 21-keypoint hand that translates, four samples, 400 steps at lr 5e-3 | 3.6397066 -> **1.8244674** | decoded coordinate error 0.32530713 -> **0.007848422**, against a 32-bin argmax floor of 0.016129032 |
| `SmplxHead` | four instances, a fixed random 174-value parameter vector each, 400 steps at lr 5e-3 | 0.49239618 -> **0.00993673** | the loss *is* the mean absolute parameter error; the targets average 0.4922436 in magnitude, which is what the untrained head's error equals |

The keypoint loss plateaus at 1.8244674 rather than near zero and that is the result, not a
failure: the cross-entropy of a distribution against itself is that distribution's own entropy,
and for the Gaussian label at `sigma = 1.5` bins the continuous form
`0.5 * ln(2 * pi * e * sigma^2)` is **1.8244036**. The measured plateau sits 6.4e-5 above it,
which is the label being sampled onto bins and renormalised rather than integrated — the two
numbers are not the same quantity and the spread between them is the discretisation. The test
computes the continuous figure and asserts the loss comes within 1% of it, so it does not depend
on that gap either way; what reaching the floor says is that the predicted distribution *is* the
target rather than merely nearer it — a sharper claim than a decrease. The decoded error beating the stated
bin floor is arithmetic, not luck: the floor is the worst case of a correct bin and the figure
is a mean.

**How the non-vacuity was checked**, rather than argued: the three overfit tests were re-run
with the learning rate set to 0, and each failed. First on "the loss did not descend"; with that
assertion removed as well, each then failed on its own quality figure — mask IoU
`0.31363636 -> 0.31363636`, decoded error `0.32530713 -> 0.32530713`, parameter error
`0.49239618 -> 0.49239618`. So no head's assertion rests on where its initialisation happened to
start. The SMPL-X test also asserts that the untrained error *equals* the targets' mean
magnitude to within 0.05, which pins down that the MLP's `output_gain = 0.01` start is near zero
and that the targets are not.

**Does not.** No head has seen data, none is wired into a backbone or a `TrainBackend`, and no
loss of any of them is in `trainer`. Specifically: nothing trains them through `fit`, because
`mocap_data::Batch` carries images, boxes and keypoints and has no field for a mask or a SMPL-X
parameter vector; the segmentation head is never asked to match an instance
to a target, because instance assignment is a matching problem and the synthetic batch is
slot-ordered by construction; the keypoint head has no flip augmentation path through it; the
SMPL-X head's parameters are never passed through a body model, because there is no SMPL-X model
or weights here (`mocap_vision::smplx` is a name table, and says so). On a GPU the three heads
have been run for exactly two things, recorded under "Measured on `wgpu`": their forward pass and
input gradient agree with `flex`, and their weights' footprint was read. No throughput figure is
claimed for a head, and none of the overfits above has been run there.

## Losses and optimisation
- Box: Wise-IoU / EIoU family (port `IouLoss`), L1 on keypoints with residual supervision at every refinement stage. Oracle: `mocap_train::loss`; tensor version: `mocap_burn::iou` (tested for equality, including SIoU only in the oracle).
- Equality is pinned in `tests/iou.rs` over every kind the tensor version implements (IoU, WIoU, DIoU, EIoU, GIoU, CIoU) and over 256 seeded random boxes plus the awkward cases: zero-area, identical, disjoint, nested, edge-sharing and inverted boxes. **No disagreement was found**: the worst relative deviation is just under 1e-6 (measured by tightening the bound until it fails at 1e-7), so the asserted tolerance is 1e-5 relative. Where the union is zero both implementations return the same kind of non-finite value, which the comparison requires rather than excuses; `trainer::detection_loss` masks such rows before calling in. `SIoU` panics in the tensor version and is asserted to.
- Deviations from the legacy loss (documented in `mocap-burn/src/trainer.rs`): slot-aligned pairing of predictions and targets (legacy broadcast each prediction row against all target rows); degenerate predictions get an L1 penalty instead of being dropped; static shapes via masking.
- Optimiser: SGD with momentum; **SAM** (sharpness-aware) wrapper ported as a Burn optimiser adaptor (`mocap_nn::sam`, two passes in `trainer.rs`); cosine LR annealing; optional mixed precision where the backend supports f16.
- SAM's contract is asserted in `tests/sam.rs`: perturb/restore round-trips every detector parameter for both flag settings, a full two-pass step at lr = 0 leaves the weights where they were (the leftover is 6e-8, the rounding of `w + e - e`), `adaptive` gives radius rho in the |p|-scaled metric rather than the Euclidean one and a visibly different direction, and a SAM-trained detector still descends on the rectangle overfit task.
- Known prototype recipe values (starting point): lr 0.1, momentum 0.9, weight decay 5e-4, rho 0.4 (adaptive), 50 epochs, cosine to 1e-5, batch 64, 224×224 input.


## Inference
Same model code, no autodiff. Weights loaded from a Burn record/safetensors file. Optional quantisation (f16/int8) evaluated per model. Inference engine batches across subjects/cameras.

### Re-parameterisation and the inference artefact (`fold`)
`BurnTrainer::export_weights() -> FoldedWeights` (`mocap_burn::fold`) is the entry point; the
payload it serialises is what `mocap-train`'s export envelope carries opaquely. All of it is CPU
work and all of it is asserted on `flex` (`tests/fold.rs`).

**What folds.** One pattern, the classic one: the biasless convolution followed by BatchNorm
inside `ConvBlock`, which every convolutional block in the crate is built from. With
`s = gamma / sqrt(var + eps)` the pair becomes one convolution `W' = W * s` with bias
`b' = beta - mean * s`. In the face detector that is **47 pairs** — the backbone's stages and the
head's memory encoders and predictor — leaving 47 weights and 47 biases. (`Detection`, the
YOLOv8-style head the detector does not use, folds the same way.) The three trailing BatchNorms of
`YoloBackbone` sit after a SiLU rather than after a convolution, so they cannot be absorbed into
one; they collapse to a per-channel affine (6 tensors), which is all a BatchNorm is at inference.

**What does not fold, and why.** No multi-branch block here collapses into a single plain
convolution. `BottleneckBlock`, `C2f` and `Sppf` are multi-branch, but SiLU sits on every branch
and `C2f`/`Sppf` concatenate rather than sum, so there is no linear algebra to do: the RepVGG-style
parallel 3x3 + 1x1 + identity *sum* that re-parameterisation usually means does not exist in this
crate yet — it would arrive with the re-parameterised Live student the `Backbones` section plans.
`ConvNextV2` has no BatchNorm at all (LayerNorm and GRN normalise per sample, from the
activations, so nothing about them is constant at export) and is carried verbatim end to end,
which `nothing_in_convnext_folds` pins. The attention blocks end in LayerNorm for the same
reason. 124 of the detector's 371 tensors are carried verbatim.

**`FoldedWeights`.** A `Vec<FoldedTensor>`, one per parameter an inference module loads:
`path` (the module path it loads back onto, e.g. `backbone.Yolo.stage1.0.Conv.conv.weight`),
`role` (`folded-conv`, `folded-bias`, `folded-affine`, `neutral`, `as-trained` — so the artefact
says what folding did to each layer), `shape`, `dtype`, a dequantisation `scale`, and the values.
Collection and loading go through Burn's own `ModuleVisitor`/`ModuleMapper`, keyed by the paths
the `Module` derive reports, so `fold` is generic over any module and `apply` has no architecture
knowledge: it errors rather than half-load if the artefact and the module disagree on a path or a
shape. The folded bias travels in `bn.beta` and the BatchNorm it came from is neutralised to the
identity (`gamma = 1`, `mean = 0`, `var = 1 - eps`, so `sqrt(var + eps)` is one) rather than
removed, because `ConvBlock` builds its convolution with `bias = false` and lives in `mocap-nn`:
there is no bias parameter to write to. The artefact holds one weight and one bias per folded
layer, which is what an engine would emit as a single convolution; the extra per-channel
constants are what lets the same bytes load back into the training module to be checked.
A calibrated int8 artefact carries one more thing beside those tensors: an `ActivationScale` per
activation site, which is a tensor the artefact does not hold and so has a site name rather than
a module path.

**`dtype()` answers for the whole artefact**, not for its first tensor: every tensor agreeing, or
an error naming the first that disagrees and the tensor it disagrees with. Fallible because this
is the question a consumer asks *as a verification* — `mocap-cli`'s export path reads the payload
back and compares this against the precision it is about to write into the header — and an answer
read off one tensor let a manifest whose first line said `int8` and whose remaining 370 lines said
`f32` pass that check and be labelled int8 (`BURN-9`). Nothing here writes such an artefact:
`quantise` sets one dtype for every tensor, and that is exactly why the check could not be left
resting on a writer's habits. `from_bytes` will read one, so `a_mixed_dtype_manifest_is_refused`
hand-writes the two-tensor manifest no writer produces and asserts that it reads, that `dtype()`
names `second.weight`, and that `with_activations` refuses it for the same reason.

**Framing.** `mocap_nn::checkpoint`'s `pack`/`unpack`, two sections, no second format invented:
a text manifest then the payload. Line one is
`folded-weights <version> <tensor count> <activation count>`; the next `<tensor count>` lines are
`<role> <dtype> <scale> <shape,comma,separated> <path>`, path last because it is the only field
that could grow a separator; the `<activation count>` lines after those are
`activation <dtype> <scale> <site>`, with no shape and no payload bytes. The manifest is text for
the reason `mocap-train`'s export header is — an artefact outlives the build that wrote it. The
payload is the tensors back to back in manifest order, little-endian in the stored dtype. 555,641
bytes for the detector's 133,294 f32 values. A truncated or foreign buffer is an error, not a
panic. The manifest version is **2**: version 1 had no activation section, and an artefact
without one cannot be told apart from a calibrated one by its tensors, so the version refuses it
rather than reading it as a model whose activations are f32 on purpose.

**Measured.** On a detector three steps into training, over all four refinement stages of a
fixed input whose outputs peak at 0.978:

| | worst absolute deviation |
| --- | --- |
| folded, f32 | **1.1920929e-7** — one ULP of an output of order one. Tightening the asserted bound to 1e-7 fails; it is asserted at 2e-7. |
| folded, f16 (weights) | **2.2989511e-4** (289,053 payload bytes) |
| folded, int8 (weights) | **8.848846e-3** (159,605 payload bytes) |
| folded, int8 (weights **and activations**) | **8.122176e-3** (161,774 payload bytes, 59 activation scales) |

The first row is measured against the *unfolded* f32 model, the three quantised rows against the
*folded* f32 one: what a quantisation costs is a question about the artefact folding produced.

The f32 artefact round-trips bit-exactly: fold, serialise, deserialise, run, and the outputs
agree to 0.0, because an f32 payload is raw little-endian bits. So does a calibrated int8
artefact: its activation scales are written as their own decimals and read back identically, and
the quantised run before and after the round trip agrees to 0.0
(`a_calibrated_int8_artefact_round_trips_through_bytes`).

**One int8 convention, two places the range comes from.** f16 rounds each value elementwise.
int8 is per-tensor symmetric everywhere — `scale = peak / 127`, `q = round(x / scale)` clamped to
`[-127, 127]` — for weights and for activations alike, so an int8 artefact has one convention
rather than two. What differs is where the peak comes from. A weight's range is in the weight, so
quantising weights needs no data. An activation's range exists only in a forward pass, so it
needs a calibration pass over a batch — which is the half `BURN-1` was, and which has landed.
Neither quantisation is shipped as a default: what is shipped is the measured deviation above.

**The calibration pass.** `BurnTrainer::calibrate(&images)` runs one forward pass of the
**folded f32** model over a fixed, seeded batch (the two-image batch the test's detector trained
on) and returns a `Calibration`: every activation site with every value it saw. The folded model
rather than the training module, because the folded model is what an int8 artefact runs;
calibrating the one that is not shipped would be measuring the wrong thing on purpose. The pass
keeps the observed values rather than a summary, so one pass can answer for more than one
statistic — which is what lets the statistics below be compared on identical data — and it is one
pass, because a site is named by call order within the pass. It is deterministic on a fixed batch
(`the_calibration_pass_is_deterministic_on_a_fixed_batch` calibrates twice and compares).

**Where the sites are.** The hook is `mocap_nn::quant::act`, which [mocap-nn](../mocap-nn/README.md)
owns because `ConvBlock` and `AttentionBlock` live there; outside a calibrating or quantising
context it returns its argument, so training and f32 inference are untouched. A site is where a
tensor **leaves a block**: the detector's input image, the output of every `ConvBlock`, the output
of every `AttentionBlock`, and the backbone's three feature maps. In the face detector that is
**59 sites** — 1 + 47 + 8 + 3 — covering every tensor that crosses from one block to another, and
397,344 activation values on a batch of two 160x160 images. The elementwise intermediates
*inside* a block are deliberately not sites: the pre-activation convolution output is the int32
accumulator an int8 kernel never stores, and a concatenation (`C2f`, `Sppf`), a pooling or an
upsample is a view or a mean of values that are already quantised. A site the artefact has no
range for, or a range no site asked for, is an error naming the sites rather than a pass that
quietly runs part of the model in f32.

**The statistic, which is the whole design.** The scheme is fixed, so all that is left to choose
is where the top of each range goes, and that trades clipping against resolution. `ActStat::Peak`
is the largest magnitude seen anywhere in the batch: nothing is clipped, and one outlier sets the
resolution for everything else. `ActStat::Quantile(p)` clips the top `1 - p` in exchange for a
finer scale below it. Measured, same pass, same weights, same fixed input as every figure above:

| activation range | worst deviation from the f32 folded model |
| --- | --- |
| peak (the default) | **8.122176e-3** |
| 99th percentile | **8.122176e-3** |
| 90th percentile | **2.588734e-2** |
| median | **1.4437097e-1** |

**The default is the peak**, for the reason the table gives rather than by analogy with the
weight path: a percentile bought nothing measurable here and costs a parameter that cannot be
tuned without data. The 99th percentile is not a no-op — it lowers 49 of the 59 scales, the most
by a factor of 0.65, and its outputs differ from the peak-calibrated ones by 1.5324354e-4 — but
not at the element that deviates worst, which is set by the weights. Clipping beyond that costs
what the table says, monotonically, and the test asserts the ordering as well as the four
figures. On a model with heavier-tailed activations the answer could differ, which is why the
statistic is an argument and not a constant.

**8.122176e-3 is lower than the weight-only 8.848846e-3, and that does not mean activation
quantisation improved the model.** The two roundings are independent and at the worst-deviating
output they partly cancel. Measured on its own — the same int8 weights either way — quantising
the activations moves the int8 model by **1.3319254e-3**, which is the activations' own
contribution; it is asserted to be non-zero, since every one of the 59 sites running in int8 is
the point.

**What runs in int8, and what still does not.** Between the blocks the tensor really is int8:
Burn's own per-tensor symmetric `Q8S`, one `i8` per value plus the scale, which
`mocap_nn::quant`'s unit tests read back as `i8` values. It is dequantised for the next kernel,
because **this crate has no int8 convolution**: `flex` computes in f32, so what is measured above
is int8 storage with f32 arithmetic over int8-representable values. A true int8 kernel differs
from that only in accumulation precision, but *how much* it differs, and the speed and memory a
Live tier would gain from it, are unmeasured and need a GPU or an engine — `BURN-7` holds that,
and no number is invented for it here. The exporter has since caught up: `mocap export --mode
live --precision int8` runs this pass over a batch its run spec names and writes the 59 scales
into the artefact, and refuses rather than writing an uncalibrated one
([mocap-cli](../mocap-cli/SPEC.md)'s `CLI-9`, which is where the question of *which* batch
belonged). `BURN-8` — this crate's name for the same wiring — is therefore landed, and what it
added on top of `CLI-9` is on the other two sides of the seam: [mocap-train](../mocap-train/SPEC.md)'s
envelope now records what calibrated an int8 artefact and refuses an int8 Live one that names
nothing, and `mocap-cli` asserts the whole path through the command, from a trained checkpoint
to the scales in the file. Nothing in this crate's code changed for it; one test did (below).

**Why `BURN-7` is not a backend switch.** Read from Burn 0.22.1's source, not run: the backend
trait has no quantised convolution at all, and the one quantised kernel the `wgpu` path (cubecl)
does have, `q_matmul`, takes the quantised handles and multiplies in the float dtype — the same
int8-storage, f32-arithmetic this crate already measures on `flex`. So moving `run_quantised`
onto the device that now opens would measure Burn's dequantise-and-convolve on a GPU, not an
int8 kernel. A kernel that accumulates in integers has to be written — a compute shader, or an
engine that already has one — and it needs something the artefact does not yet carry: the scale
of each convolution's **input**. A site here is where a tensor leaves a block, and where
several sites meet — `C2f` concatenates the outputs of different blocks, a bottleneck adds its
input to its output — the result is not on any one site's int8 grid, so an integer kernel must
requantise there with a range nothing has calibrated.

**What this did not unblock on its own, and what has since closed.** This payload alone did not
close D11. `Export::validate` accepts a Live artefact built from it
(`the_live_export_envelope_accepts_the_folded_payload` builds one at f32, one at f16 and one
from a calibrated int8 payload whose header names its 59 sites and its batch, the count read
back off the payload's own manifest because the envelope carries the payload opaquely; since
`BURN-8` the same test asserts that the weight-only int8 payload is **refused** as a Live
artefact, where it used to be the third accepted precision), and `TRAIN-3` and `CLI-1` have since landed on the other side, so
`mocap export --mode live` now writes a `fused` artefact at all three precisions — with `fused`
derived from this fold rather than from the requested mode. **D11 is closed.**
And every number above was measured on `flex`, on a detector three steps into training against
itself. The folded f32 detector has since been run on `wgpu`, where its four stages agree with
`flex` to 2.2e-7 of the peak ("Measured on `wgpu`") — an agreement, not a timing, and of the f32
model only: **no f16 or int8 artefact has been run on a GPU, and none in an engine**, nothing here says a
folded model is accurate, and the f16/int8 deviations are deviations from this crate's own f32
output, not a quality result. The int8 activation figures carry one more caveat of their own: the
calibration batch is seeded noise at a brightness of 2.0 to 2.5, so the input site's range is
80% empty for a symmetric scheme and the picture would change with images normalised the way a
real preprocessing step normalises them.

## Parity against PyTorch (`BURN-3`)

Run for the first time on 2026-12-28, when the flake gained a PyTorch shell. **No numerical
mismatch was found**: every comparison below agreed the first time its numbers were computed,
at the level of `f32` rounding. Nothing in the port was changed.

**Environment.** `nix develop .#torch` — Python 3.14.11, torch 2.15.0 (CPU build,
`torch.cuda.is_available()` is false), timm 1.0.32, safetensors 0.8.0, all from the binary
cache at the nixpkgs revision `flake.lock` pins. The Burn side is `flex`, as everywhere else
in this file. Each golden file carries the versions that wrote it in its safetensors metadata,
and the tests print that record.

**What is compared, and on which weights.** Deviation is the absolute difference between the
port's output and PyTorch's; *relative* divides the largest deviation by the largest magnitude
in the PyTorch tensor, and is what the tests bound.

| Module | PyTorch side | Weights | Output | Max abs | Mean abs | Relative |
| --- | --- | --- | --- | --- | --- | --- |
| `ConvNextV2` atto | timm `convnextv2_atto.fcmae_ft_in1k` | **pretrained**, downloaded | stride 8, `[2, 80, 28, 28]` | 1.5258789e-5 | 2.0798416e-7 | 8.33172e-7 |
| | | | stride 16, `[2, 160, 14, 14]` | 2.670288e-4 | 9.74833e-7 | 2.9904677e-6 |
| | | | stride 32, `[2, 320, 7, 7]` | 2.336502e-5 | 5.100589e-7 | 2.8681377e-6 |
| `ConvNextV2`, widths 4/8/16/32, depths 1/1/2/1 | timm `convnextv2_atto` with those overrides | random init | stride 8, `[2, 8, 8, 8]` | 8.940697e-8 | 1.6680133e-8 | 1.6156065e-7 |
| | | | stride 16, `[2, 16, 4, 4]` | 1.1920929e-7 | 2.2326276e-8 | 1.8310273e-7 |
| | | | stride 32, `[2, 32, 2, 2]` | 1.1920929e-7 | 3.6816346e-8 | 2.2244667e-7 |
| `YoloBackbone(32, 1, 3)` | legacy `model.Backbone` | random init | three maps | 1.7881393e-7 | 1.745957e-8 | 4.049068e-7 |
| `PyramidTransformerHead` (16 channels, 5x5, 2 slots of 4, 2 heads) | legacy `model.PyramidTransformerHead` | random init | four predictions | 1.5497208e-6 | 3.3527613e-7 | 4.3056153e-7 |
| `Detection(8, 2, 3)` | legacy `components.convolution.Detection` | random init | boxes and logits | 1.4901161e-7 | 2.3739972e-8 | 2.3162654e-7 |

For the three legacy modules the row gives the worst output of each column, which are not
always the same output. The inputs are `[2, 3, 224, 224]` uniform noise in `[0, 1]` for
pretrained atto, `[2, 3, 64, 64]` for the small ConvNeXt and the backbone, and standard-normal
feature maps for the two heads.

**Two different claims.** The pretrained row says the port reproduces a released checkpoint:
the name mapping, the layouts and the arithmetic, on weights someone trained. The random-init
rows say only that the port computes the same function as the PyTorch code. For the legacy
modules that is all that can be said — no trained legacy checkpoint exists — and it is what
"forward-pass parity" of a ported block means. The three legacy modules between them contain
every ported block: `ConvBlock`, `BottleneckBlock`, `C2f`, `Sppf`, `AttentionBlock`,
`PyramidTransformer`, `LlLmAttention`. The eight sinusoidal tables of the head are *not* loaded
from PyTorch: the port keeps its own and each is compared with the exported one (largest
difference 4.7683716e-7), so the swapped-argument quirk below is confirmed as ported faithfully.

**What is committed and what is not.** The four random-init pairs are committed under
`tests/assets` (683 kB together) and their tests run everywhere, with no PyTorch:
<!-- pinned-by: matches_timm_on_the_committed_random_init_goldens -->
<!-- pinned-by: the_pyramid_transformer_head_matches_the_legacy_pytorch_head_on_exported_random_weights -->
the pretrained atto pair is 15 MB of weights and 2 MB of goldens, is written to `target/golden`
and is not committed, so `matches_timm_golden_activations` skips on a machine that has not
exported it. The pretrained numbers above are therefore a measurement on one machine, not
something default CI asserts.

**Tolerances, and what they catch.** The bounds are relative: 3e-6 for the committed ConvNeXt
pair, 1e-5 for pretrained atto, 1e-5 for the legacy modules. They were set by changing the port
and measuring, because a tolerance that the likely mistakes fit under checks nothing:

| Change made to the port | Pair | Relative deviation | Caught |
| --- | --- | --- | --- |
| LayerNorm epsilon 1e-5 instead of 1e-6 | pretrained atto | 1.9343128e-2 | yes |
| | committed ConvNeXt | 2.9414808e-4 | yes |
| GRN epsilon 1e-5 instead of 1e-6 | pretrained atto | 1.9550163e-5 | yes |
| | committed ConvNeXt | 3.892817e-6 | yes, by a factor of 1.3 |
| Head upsampling with `align_corners = false` | legacy head | 3.156511e-2 | yes |

For the two LayerNorm rows the figure is the first output to fail, which is where the harness
stops. The GRN row is the thin one: the committed pair distinguishes the two epsilons by a factor of
1.3 over its bound, and the bound is 13 times the deviation measured on this machine, so a
machine whose `flex` kernels round differently could fail it without the port being wrong.
The upsampling row needed the exporter to change: at PyTorch's initial scale the attention
output is a small correction to the residual it is added to, and the same mistake moved the
head's outputs by only 3.8340488e-5. `tools/export_legacy.py` therefore scales the attention
projections by 4, which is what makes that row 3.2e-2.

**A test that could never run, ran, and failed.** `frozen_pretrained_backbone_trains_the_head`
— step one of the two-step recipe, head-only training on the frozen pretrained atto — needs the
pretrained weights, so it had only ever skipped. Its first run missed the bar it was written
with: IoU 0.39668804 after 150 steps against a required 0.4. The head was learning and had not
finished: on that fixed batch of four rectangles (seed 0, lr 0.02, `flex`) IoU is 0.26 after 50
steps, 0.37 after 100, 0.40 after 150, 0.46 after 200, 0.79 after 250 and 0.94 after 300. The
test now trains 250 steps and requires 0.5, against 0.7861071 measured. That is a finding about
a step budget nobody had been able to measure, not about parity; it is also the only evidence
here that the head learns from pretrained ConvNeXt features, and it is one batch of synthetic
rectangles. The test takes minutes in a debug build and still skips without the pretrained pair.

**Commands.**

```sh
# the pretrained pair (anonymous download from the Hugging Face hub), then the tests
nix develop .#torch -c python3 tools/export_timm.py convnextv2_atto.fcmae_ft_in1k target/golden
nix develop -c cargo test -p mocap-burn --test convnext -- --nocapture

# regenerate the committed pairs (seeded; only needed if an exporter changes)
nix develop .#torch -c python3 tools/export_timm.py convnextv2_atto crates/mocap-burn/tests/assets \
    --random-init --name convnextv2_tiny --dims 4,8,16,32 --depths 1,1,2,1 --size 64
nix develop .#torch -c python3 tools/export_legacy.py crates/mocap-burn/tests/assets
nix develop -c cargo test -p mocap-burn --test legacy -- --nocapture
```

**Not covered.**
- **Eval mode only.** BatchNorm runs on its running statistics (perturbed in the export so they
  are not the identity) and stochastic depth is off. Training-mode behaviour is not compared.
- **One input per pair, one backend.** Seeded noise, not photographs, at 224 for pretrained
  atto; `flex` only. Nothing here says a `wgpu` forward pass agrees with PyTorch.
- **`ConvNextConfig::femto` has never been compared with timm**; the harness accepts
  `MOCAP_GOLDEN_MODEL=convnextv2_femto` and nobody has run it.
- **Only the three maps the head consumes** (stages 1 to 3). The stem and stage 0 are compared
  only through them, and the classifier head is not ported.
- **Not the losses or the optimiser.** Wise-IoU is tested against this workspace's own oracle
  and SAM by its own tests, neither against the legacy PyTorch implementations. `VqVae` in
  `mocap-nn` ports the legacy architecture rather than its code and was not compared.
- **`legacy/` does not import as it stands**: `motion_capture.utils.torchhelpers` imports
  `quaternion` (numpy-quaternion), which the torch shell does not have and none of the exported
  modules use. `tools/export_legacy.py` stubs that one module instead of editing `legacy/`.
  `legacy/motion_capture/components/special.py` imports a `..core` package that does not exist
  and was not needed.
- The legacy `LL_LM_Attention` accepts `num_heads` and builds both its attention blocks with one
  head regardless; the port does the same, and parity now confirms it.

## Known legacy quirks found while porting
- The sinusoidal tables of `PyramidTransformer`/`LL_LM_Attention` are built with `d_model = length` and the sinusoid running over channels (argument order swapped). Ported faithfully (`mocap_vision::posenc::pyramid_positional_table`); whether to fix it is a modelling decision.
- The head's initial predictor uses `C2f(..., 2, ...)` where the third argument is the kernel size, so the feature map shrinks by 4 in total; the deepest map must be at least 5x5 (validated).
- PyTorch `MultiheadAttention` defaults to no dropout, Burn defaults to 0.1; the port sets 0.
- The head's outputs end in LayerNorm (`LN(attn) + previous`), so raw predictions have unit scale (values around ±1..5) while targets are normalised to `[0, 1]`; with raw outputs the port reduced the loss but did not localise (IoU ~0.005 after 150 steps on a fixed batch). Resolved by `mocap_burn::model::BoxParam::CenterSize` (default): sigmoid on the four channels, read as `(cx, cy, w, h)`, converted to corners, which also guarantees valid boxes. `BoxParam::Raw` keeps the legacy behaviour. With it a from-scratch backbone overfits four synthetic rectangles to IoU 0.95 in 400 steps (`detector_overfits_four_rectangles`). Whether the legacy recipe worked only because of its pretrained backbone and lr 0.1 is unknown.
- The `Detection` head builds the second `ConvBlock` of each branch with kernel size 1 *and* padding 1, so both outputs are two pixels larger than the input map. Ported faithfully (`Detection::output_hw`) and pinned by a test; whether to fix it is a modelling decision, like the swapped table arguments.
- The legacy validity test (`|area| > eps`) accepts inverted boxes. The port requires positive width and height and applies an L1 pull to the target for invalid predictions. `tests/iou.rs` asserts the port's rule on both forms — including the doubly-inverted box whose *positive* area the legacy test accepted — and the mirror case that an inverted target counts as padding rather than a box.
- On an autodiff device, BatchNorm running statistics are only materialised by `Module::valid()`. Checkpoints are therefore recorded from `valid()` (found by a failing round-trip test). The mechanism, worked out while writing `tests/checkpoint.rs`: Burn's `RunningState` holds a *pending* per-thread value from the latest forward pass beside a settled one, `into_record` reads the settled value, and only `sync` folds the pending one in — from `Module::valid()` or `Module::train()`, or when a second forward pass on the same thread pushes the previous one out. Both halves are asserted: a checkpoint carries moved statistics into a freshly seeded model exactly, and a record taken from the training module instead differs by ~3e-2 in inference. If that second test ever passes, Burn has started syncing inside `into_record` and this quirk is stale.
- **Folding is the third consumer of the same mechanism**, and the sharpest: `fold` reads the
  running statistics to compute `gamma / sqrt(var + eps)`, so folding a module whose statistics
  are still pending bakes the values from *before* the last forward pass into the exported
  weights — permanently, in numbers that look perfectly plausible, with nothing to catch it.
  `export_weights` therefore folds `valid()`, exactly as `save_state` records it, and
  `folding_the_training_module_bakes_different_numbers` asserts the failure mode rather than the
  fix: folding `valid()` is out by 1.1920929e-7 and folding the training module by
  **5.0934613e-2**, five orders of magnitude worse. If that test ever finds the two folds
  agreeing, Burn has started syncing on read and the handling is stale here too.
- Two further consequences of the same mechanism, which cost time before they were understood:
  - A `ModuleVisitor` sees the running statistics as ordinary float parameters, and SAM's *second* forward pass settles the first pass's pending values, so a whole-module snapshot appears to move by far more than rho within one step. Snapshots that are about weights filter on `is_require_grad`.
  - Deep in `PyramidTransformerHead` some gradients are around 1e-11 while the parameter is ~0.2, so `w - lr * g` is a no-op in f32. "A step moves the parameters" is therefore asserted only where the step is representable, and the count of unrepresentable ones is bounded rather than ignored.


## Model tiers and Live budget
Each model exists as a **Transfer** tier and one or more **Live** tiers (distilled, quantised). Requirements for Live tiers:
- Run within the Live GPU/VRAM budget on `wgpu` ([modes](../../docs/modes.md)); weights and activations are sized up front and the footprint is reported per tier.
- Fixed input shapes, pre-allocated buffers, no allocations on the hot path; f16 and int8 evaluated per model.
- Pass the causality test (no dependence on future frames beyond declared lookahead).
- Distillation losses (output and feature matching against the Transfer teacher) live in `mocap-burn`; the loop is in `mocap-train`.

### Distillation losses (`distill`)
`BurnTrainer` implements `mocap_train::distill::DistillBackend`, and also `Teacher`, so either
side of a distillation can be one of this crate's detectors. `BurnTrainer::teach_batch` is the
teacher contribution: the final-stage boxes `predict` returns plus the backbone's three maps
(strides 8, 16, 32), both read through `valid()` — a teacher is evaluated, never trained, so its
BatchNorm statistics must not move while it teaches, the same reason `save_state` records
`valid()`. The loop's rules are untouched: a teacher failure stays fatal, student failures in
validation stay tolerated.

**Soft targets reuse the detector's own pairing.** The teacher's boxes are coordinates in the
same normalised, slot-ordered space as the hard targets, so the soft-target loss is
`trainer::detection_loss` again with the teacher's boxes in place of the ground truth: the same
slot-aligned pairing, the same degenerate-row masking, the same residual supervision of all four
refinement stages. The pairing is a property of the detector's output layout, not of where a
target came from, and a degenerate teacher box is exactly as unusable as a padding target. It
also makes the two terms the same quantity in the same units, which is what lets them be mixed.
One consequence, asserted: against an *identical* teacher the soft term is exactly zero only on
the final stage (`detection_loss` over four copies of it is `0.0` and its IoU `1.0`); over the
real four stages it is positive, because the coarser stages are pulled towards the teacher's
final answer just as they are pulled towards a ground-truth box. **There is no temperature**:
temperature flattens a distribution, and these soft targets are four regressed coordinates, not
class logits. A classification head now exists — `SimccHead`'s per-axis bin logits are the
crate's first — and temperature belongs on those and nowhere else; nothing distils through them
yet, because `distill` is written against the detector's four refinement stages.

**The mixing rule is convex.** `teacher_weight` is *relative*, so with `w = tw / (1 + tw)` the box
terms are `(1 - w) * hard + w * soft_target_scale * soft`: the loss keeps the scale of a plain
`detection_loss` whatever the weight is, so one learning rate works across weights, `tw = 0` is
exactly a plain `train_step` (identical loss, metrics and resulting predictions, asserted against
one) and `tw -> infinity` is soft targets alone. A negative or NaN weight reads as "no teacher"
rather than scaling the loss by it. A side with no usable box forfeits its whole share to the
other — a batch of pure padding still learns from the teacher, a teacher whose every box is
degenerate still learns the hard targets — except that a share of exactly zero means *no teacher*,
so a batch with no hard target is `None` rather than a soft-only step (both asserted). The feature
term is auxiliary and added at `w * feature_match_scale` *beside* the convex part, so switching
feature matching on does not quietly shrink the soft-target term. Reported `loss` is the mixed
total; `iou` and `samples` come from the hard targets when there are any, so a distillation run's
`train_iou` means what a plain run's does.

**Feature matching is mean squared difference**, averaged within each map and then across maps so
one large map does not dominate. **A shape mismatch is refused.** A Transfer teacher and a smaller
Live student do not generally have matching map widths, and the three ways out — project the
student's map with a learned 1x1, match only the maps that happen to agree, or refuse — are a
modelling decision, so this crate makes it explicitly: a map count that is neither zero (a
soft-target-only teacher, no feature term) nor the student's, any map whose shape differs, or
teacher boxes whose slot layout differs from the student's predictions, is a `distill::Mismatch`
error naming both shapes, and since a training-step failure is fatal to the loop it stops the run
on its first batch. A projection is the right answer eventually, but it adds parameters to
configure, initialise, train and export and there is no Live student to configure them for yet
(`BURN-5`'s heads, `VIS-7`'s bake-off); silently matching the subset that agreed would make a
typo in a config look like a working run. A refused step leaves the student exactly as it was,
which is asserted by training with it afterwards. With a frozen backbone the maps are returned
after the detach, so the feature term has no gradient path into the backbone — which is what
freezing it means.

**Measured.** Each term on its own (the other scaled to 0) at a teacher share of ~1, lr 0.02,
thirty steps on a fixed batch of two 160x160 images, teacher ten steps into training from a
different seed; disagreement is the mean step loss over the first and the last five steps, which
with a single term active *is* the student's disagreement with its teacher:

| term | disagreement, first five steps -> last five |
| --- | --- |
| soft targets (`soft_target_scale = 1`, `feature_match_scale = 0`) | **1.4473138 -> 1.0805823** |
| feature matching (`soft_target_scale = 0`, `feature_match_scale = 1`) | **1.1549375 -> 0.8572264** |

A decrease, asserted as a decrease; no absolute bar. Measuring the same disagreement through the
*eval* path instead was tried and rejected: it reads BatchNorm **running** statistics, which over
a few dozen passes are still converging towards the batch (the 120-pass warm-up in
`tests/backend.rs`), and that convergence moves an eval-mode disagreement upwards by more than
thirty distillation steps move it down — at lr 0.001 too, where the weights barely move. A number
dominated by immature statistics would have said nothing about the losses.

**The same-architecture zero gap.** `mocap-train`'s loop asserts a gap of zero for a trivial
stub teacher; it now holds through these losses. A student is distilled for two epochs from a
teacher that is a second `BurnTrainer` of the same architecture loaded with the student's own
state, and the trained student measured by `gap::live_gap` against a teacher holding its own
final state has a gap of **exactly 0.0 in every metric and agreement of exactly 1.0** in all
four — no tolerance, no threshold, and `matched_iou = 1.0` means the boxes really matched rather
than both sides scoring nothing.

**What has never happened.** No distillation has ever run against a real teacher or real data.
Both sides of every assertion above are this crate's own `BurnTrainer` on seeded-noise
images carrying one fixed box, on `flex`. There is no Transfer teacher
built from converted pretrained weights (the converted ConvNeXtV2-atto weights reproduce timm's
activations since `BURN-3` ran, and nothing has distilled from them) and, more to the point, the
Live student that would need distilling **does not exist**: the re-parameterised RepViT/MobileNetV4
class student the `Backbones` section plans is unbuilt, the heads it would carry are `BURN-5`, and
which backbone it should be is `VIS-7`'s bake-off. Nothing here says distillation produces a
good student; what is asserted is that the two terms move a student towards whatever teacher it
is handed, and that an identical teacher leaves no gap.

## Tests
Unusually for this workspace, this crate's tests live in `tests/` rather than beside the code,
because most of them need a device and a trained-for-a-few-steps model:
- `backend.rs` — the detector's shapes, the loss's padding and degenerate-prediction rules, the
  `fit` loop end to end, eval-vs-train agreement once the BatchNorm statistics converge, and
  `detector_overfits_four_rectangles`, the model every learned assertion copies: a **decrease**,
  never an absolute quality bar. The slowest file, around a minute.
- `layers.rs` — shape contracts for every ported block and head, that a step moves every
  parameter whose gradient is representable, and that the positional tables stay constant.
- `iou.rs` — the family against the oracle, and the port's validity rule.
- `sam.rs` — the two-pass step.
- `distill.rs` — the mixing rule, that both teacher terms vanish against an identical teacher,
  the measured decrease of each term, that a shape mismatch is refused and leaves the student
  usable, that a teacher weight of zero is a plain training step, and the zero self-gap. Around
  five seconds.
- `checkpoint.rs` — the BatchNorm round trip and its failure mode.
- `convnext.rs` — the weight loader, the parity harness, parity with timm on the committed
  random-init pair, and parity on the pretrained atto pair when it has been exported (it
  skips otherwise and prints the command).
- `legacy.rs` — parity of `YoloBackbone`, `PyramidTransformerHead` and `Detection` with the
  legacy PyTorch modules, on committed random-init pairs, through a state-dict loader that
  lives in the test and refuses a missing tensor by name.
- `vit.rs` — the ViT backbone: the candidate configurations and their token shapes at full
  size, the two positional tables, the timm loader for all four layouts, parity against timm
  from committed goldens (which does not skip) and that a wrong port fails it, the pyramid, the
  detector on a ViT, its overfit with the learning-rate-0 control, and what freezing detaches.
  Around half a minute, most of it the two full-size forward passes and the overfit.
  `vit_common/mod.rs` holds the synthetic timm-named weights it shares with the next file.
- `vit_wgpu.rs` — `flex` against `wgpu` for the ViT candidates, and forward latency, reported.
  Skips with its reason without the `wgpu` feature or an adapter.
- `heads.rs` — the three M2 heads: that each one's shapes are the ones its `mocap-vision`
  config declares, that `SimccHead`'s slots are the declared topologies in count and order and
  that `SmplxHead`'s pose rows are the canonical deform bones, that each refuses a config the
  declarative layer refuses, and the three overfits above. Around five seconds, which is why the
  heads are fed synthetic feature maps rather than images.
- `fold.rs` — which blocks fold and which are copied, that a folded detector reproduces the
  unfolded one, the byte round trip, the f16/int8 deviations, that folding the training
  module bakes different numbers, and activation quantisation: that the calibration pass visits
  all 59 sites once, that it is deterministic on a fixed batch, the four statistics' deviations
  and their ordering, the calibrated byte round trip, that an artefact and a model which
  disagree on the sites are refused, and `a_mixed_dtype_manifest_is_refused`, which hand-writes
  the mixed manifest no writer here produces. Around ten seconds, up from a second and a half: the
  calibration passes and the int8 runs are the rest of it, and the activation hook copies every
  activation to a `Vec<f32>`.
  `mocap_nn::quant`'s own tests cover the mechanism: site naming, that a site outside a context
  is the identity, that a panicking pass leaves no context installed, and that a quantised
  activation reads back as `i8` values and one scale.
- `ops.rs` — `BURN-6` on `flex`: ConvNeXt-V2 against a scalar `f64` oracle of the whole network
  (depthwise conv, LayerNorm, exact-erf GELU, GRN), and that the oracle with GRN removed or the
  depthwise kernel reading the wrong channel disagrees by far more than the tolerance.
- `sampling.rs` — `roi_align` and `deformable_sample` against scalar oracles, the location
  gradient against central differences, and the matmul-form bilinear resize against the native
  op in value and in gradient, with a test that `flex` never takes the matmul form.
- `gpu.rs` — cross-backend agreement, 18 tests, every one of which **skips with its reason**
  without the `wgpu` feature or without a device; so in `cargo test -p mocap-burn` they pass
  having asserted nothing, and only `nix develop -c cargo test -p mocap-burn --features wgpu`
  on a machine with a driver runs them. Seven seconds there.

No proptest; fixed seeds through `mocap_data::rng::Rng`. Burn's RNG seed is global to the device,
so every file that seeds keeps a `static SERIAL: Mutex<()>` and holds it for the duration of such
a test.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `BURN-7` | **A real int8 kernel.** Activation ranges are applied as int8 storage with f32 arithmetic, because `flex` has no int8 convolution: the deviation of a true int8 kernel (which differs only in accumulation precision) and the speed and memory a Live tier would gain are unmeasured. | An int8 convolution path runs the folded model on `wgpu` or in an engine, and its deviation from the f32 folded model and its footprint are measured beside the figures `Inference` records. | GPU / engine | P4 |
| `BURN-4` | **ViT support: what is left after the encoder.** The encoder landed (`vit.rs`, above: four ViT-S presets, both positional schemes, parity with timm on random-init goldens, and a `flex`-against-`wgpu` run). Left: `mocap train` cannot select `BackboneSpec::Vit`; no released DINOv2 or DINOv3 checkpoint has been loaded; and VRAM, batch throughput and a training step on `wgpu` are unmeasured for it. | A run spec selects a ViT backbone and takes a training step on `wgpu`; a released checkpoint loads and reproduces timm's features. | released weights, and their licence | P4 |
| `BURN-6` | **Op coverage: what is left after the spike.** The ops are asserted on `flex` and agreed across backends, and the deformable-attention spike is answered (above, *Measured on `wgpu`*): inference needs no custom kernel, and training through `grid_sample` is slower than the dense attention it would replace, because `burn-autodiff` 0.22.1 has no backward for it. Left: `roi_align` is written and not wired into `SmplxHead`, and there is no backward kernel. | `SmplxHead` cuts its RoI patch through `roi_align`; a backward kernel only once something trains through deformable sampling. | a consumer | P4 |
| — | **The M1 gate's verdict.** Cross-backend numeric agreement and the VRAM report have been run, and throughput measured, on one card (above, *Measured on `wgpu`*). What is missing is what makes it a gate: a PyTorch baseline measured on the same machine, and a factor the owner has agreed. | The throughput figure is held against a measured PyTorch baseline and an agreed factor, and the verdict is written down either way. | a PyTorch baseline, an agreed factor | P4 |

## Open questions
- Is converting through safetensors enough for all chosen backbones, or will some need ONNX import?
- Does Burn's wgpu backend support all ops needed (deformable attention is on the reading list)? Spiked on 2026-12-28 ("Measured on `wgpu`"): yes for inference, natively; yes for training, through a slow generic decomposition. Still open: whether anything will train through deformable attention, which is what would justify a custom backward kernel.
- Should the workspace's `wgpu` build enable Burn's `fusion` and `autotune`? Measured: a factor of three to four on a training step, against a minute of warm-up per process and run-to-run results that are no longer bit-reproducible. Owner decision; both are opt-in features until it is taken.
- What is the PyTorch baseline, on which card, and what factor of it is acceptable? The M1 throughput gate cannot return a verdict until both exist.
- What makes `SmplxHead`'s input gradient agree a hundred times worse across backends than every other case (2.6e-4 of the peak)?
