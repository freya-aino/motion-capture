# Retracted wording

Status: reference · Owner: freya · Last revised: 2026-12-28

Claims this workspace measured and then withdrew. `tools/check_docs.py` greps every spec for
each pattern below and fails if one is **asserted** anywhere, because the specs retract wording
explicitly ("the earlier *X* wording was wrong", "is withdrawn") and a retraction only holds
where the old wording is actually gone.

It exists because the `NN-2` correction landed in four files and missed three. Two were found by
hand — `roadmap.md` and `mocap-train/SPEC.md` still said "no Vulkan ICD" eight days after
`status.md` called that wording withdrawn — and the third, `mocap-cli/SPEC.md`, was found by
this check and by nothing else. A sweep that edits by hand misses files; a pattern does not.

**A quoted or struck-through phrase is a citation, not a claim.** These documents retract wording
by quoting it — `the earlier "no Vulkan ICD" wording was wrong` — and six files carry that
sentence; [open-questions](open-questions.md) instead strikes the old claim through and appends
what replaced it. So an occurrence inside double quotes or inside `~~...~~` is skipped, and only
a bare assertion fails. A fenced block is skipped too: it is a command or transcribed output —
`gpu_smoke`'s own diagnostic names both causes, correctly — and prose must not be edited to
contradict a program. Those three rules are what keep the `Allowed in` column empty, which is
the point: an allowlist long enough to cover every retraction notice is an allowlist that has
stopped checking the files on it.

A row is a regular expression, matched case-insensitively against each line of each spec.
`Allowed in` names files that may assert it unquoted, and should stay empty.

| Pattern | Why it is wrong | Allowed in |
| --- | --- | --- |
| `no Vulkan ICD` | `NN-2` measured the opposite: Mesa's ICD manifests and driver libraries **are** installed and a render node exists. What was missing is the *loader* (`libvulkan.so.1`, and `libEGL.so.1` so GL fails the same way), and on 2026-12-28 the flake's dev shell supplied it: the same check constructs a device. | |
| `Intel integrated graphics` | `lspci` on the development machine lists an AMD Radeon RX 9070 and a Radeon 610M and no Intel device, and `NN-2`'s smoke check opens the RX 9070 (2026-12-28). Mesa installs an ICD manifest for every vendor, so the Intel manifest the specs cited says nothing about the card. | |
| `no usable GPU` | Since 2026-12-28 a `wgpu` device constructs inside the flake's dev shell (`nix develop`). The claim that is still true is narrower: nothing but `NN-2`'s one multiply-add has run on it, so every GPU figure is unmeasured. | |
| `unfetchable` | `rapier3d v0.36.1` resolves — `cargo add --dry-run` confirms it. Only crates.io's *web* API refuses unknown user agents, which is not the crate being unavailable. `PHY-4` no longer waits on anything external either: [DEC-23](adr/dec-23-dependency-policy.md) removed the permission question and [DEC-24](adr/dec-24-rapier-backend.md) took the backend. | |
| `~100 ms` | [DEC-34](adr/dec-34-latency-target.md) withdrew the end-to-end latency target. It was a proposal to be "measured in M2 and M6" on a machine [DEC-11](adr/dec-11-reference-machine.md) ruled does not exist, with no GPU and no camera to measure it with — a pending verdict on a measurement nothing can perform. The tilde is load-bearing in this pattern: `mocap-daemon`'s frame-time recovery example legitimately says *200 frames at 100 ms on a 33 ms deadline*, which is arithmetic about a deadline and not a latency claim. | |
| `body (?:does not\|cannot\|can not) stand\b` | [DEC-41](adr/dec-41-physics-refines-motion.md): the solver's first finding (D13) was filed as "the canonical body cannot stand", which is a claim about a motion-generating simulator. This one refines a reference and is never run without one, so standalone balance is a non-goal; the defect was a foot with no heel where the rig's heel marker is, and `PHY-11` fixed that. | |
| `retarget-\*{0,2}in\*{0,2}[^.]{0,40}?is (?:unimplemented\|not written)` | Retarget-in landed (`RET-1`, `incoming.rs`). The narrower claim that is still true is that no *real* foreign skeleton has been through it. | |

## Patterns that were tried and removed
Kept here because the reason is the useful part: a pattern that fires on true statements gets
the check switched off rather than obeyed.

- `403` — the retracted claim was that `rapier3d` returned HTTP 403 from crates.io. As a pattern
  it matched measurement digits (`1.8244036`, `0.00088540395`, `10 403 framed`), a real HTTP
  status the S3 mock asserts (`403 AccessDenied`), and every place that records the retraction.
  `unfetchable` carries the same claim without the collisions.
- `two retarget-\*?\*?outs` — matched three true sentences. The proportioned-clone round trip
  genuinely *is* two retarget-outs and is kept as the no-information-loss baseline; what was
  retracted is that this is the *only* round trip available, which the row above states directly.

## Open questions
- Does a retracted claim ever earn its way back? If a measurement reverses one of these, the row
  moves to a "reinstated" section with the new measurement rather than being deleted, so the
  reversal is as legible as the retraction was.
