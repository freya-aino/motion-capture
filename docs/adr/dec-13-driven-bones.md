# DEC-13 — mocap drives the deform bones, with an optional pass onto the FK controls

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `ADD-6`, `ADD-10` · Supersedes: — · Superseded-by: —

## Context

Which bones of a Rigify rig should motion capture drive: the generated **control** bones, the
underlying **deform** bones, or both?

This was `ADD-6` from the day the addon's spec was written, and `ADD-12` made it bite. A session
can now drive its **own** armature over the socket — the scene's armature travels inline, rolls
intact to 1.9e-07 m — while the applier and the bake writer still index by the **canonical name
list**. So `ADD-10` cannot be wired until this is answered, and `ADD-10` is the last thing between
the addon and a rig that is not a clone of the canonical one.

## Options measured

| Option | Outcome |
| --- | --- |
| **Deform bones as the contract**, with an optional pass onto the FK controls so animators can refine | Taken. Unchanged from `ADD-6`'s own recommendation |
| Control bones as the contract | Rejected: the control rig is Rigify's generated output and its bone set is a function of the meta-rig's options. A contract against it is a contract against a generator's choices, and [DEC-10](dec-10-minimum-blender-version.md) exists because that generator's output moves between versions |
| Both, as a mode | Rejected as a contract, kept as the optional pass. Two contracts is two mappings to keep in step, which is the defect `ADD-10` already is |

## Decision

The **deform bones** are the contract: what the daemon describes, what the applier indexes, what
the bake writer keys. Driving the FK controls is an optional pass layered on top, for animators
who will refine the result by hand, and it is never what the protocol speaks about.

Transfer mode delivers animation **priors** — an editable base layer, not a locked final — and
that is the reason the optional pass exists at all: an animator refines through the controls, so
the controls must be reachable without the contract depending on them.

## Consequences

- `ADD-6` closes as a decision; the work it named becomes `ADD-10`'s.
- `ADD-10` is **unblocked but not done**, and this record does not do it. What it is now free to
  do: have the panel, the applier and the bake writer index by **the rig the daemon described**
  (`Reply::Rig`, carried since `CORE-8`/`ADD-8`) rather than by the canonical name list, so a
  session driving its own armature works end to end. It stays open because it is
  **Blender-gated**, not because anything is undecided — see *Residual*.
- Rigify's `DEF-` prefix convention becomes load-bearing for the optional pass, which needs a
  control-to-deform mapping. That mapping is the addon's, not the protocol's.

## Residual

**The wiring is not written, deliberately.** `properties.bone_names` and
`properties.proportion_fit` — the two functions that would thread `runtime.rig` through — have no
coverage outside the Blender-gated headless UI session, and that session cannot run where no
Blender is installed, which includes CI. Writing the change blind would mean handing over an
unverified rewrite of the addon's only real-consumer coverage, against this workspace's rule that
an item is done when a test asserts it.

Two things the fixture rewrite has to get right, found by reading `tests/test_headless_ui.py`
rather than running it, and now recorded in `ADD-10`'s row:

- the session's named-joint assertions (`upper_arm_l`, `thumb_2_r`, `chest`, `jaw`) and its
  `50/55 joints mapped` report only survive if `DESCRIBED_RIG` becomes the canonical 55 **in
  canonical order**, so the described index and `CANONICAL_INDEX` agree;
- `ADD-2`'s proportion-fit figures are exact literals (0.1/0.08 = 1.25 torso, 0.1/0.05 = 2.0 hand)
  chosen for a four-joint rig, so over 50 mapped bones they become group **averages** and must be
  recomputed rather than carried across.

The optional FK pass is also **not implemented**, and is scoped out of `ADD-10`. Nothing here has
run against a Rigify *generated* rig, only against the meta-rig: `ADD-1`'s headless session uses
the meta-rig, and a generated control rig has never been in this workspace — so the decision's
premise about generated bone sets is an argument from Rigify's documented behaviour, not a
measurement.
