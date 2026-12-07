"""Fitting the rig the daemon described to the character's own measured bones (`ADD-2`).

`addons/blender/SPEC.md` ("Character setup") asks for a **proportion fit**: the ratios that make
the Canonical Rig the size of the user's character, sent as `TargetProportions` on
`SessionOptions::target`. Until `CORE-12` it was impossible rather than unwritten -- `Reply::Rig`
carried names and groups and no geometry, so the addon could measure the character and had
nothing to measure it against. `RigJoint.rest` is that something, and this module is the
comparison.

What a fit is, in one line
--------------------------
Per bone group, **the character's summed bone lengths over the rig's**. `RestBone.length` is the
rig's side, head to tail; `armature.data.bones[...].length` is the character's, in scene units,
which `measure` turns into metres. One ratio per group, which is exactly the shape
`TargetProportions.group` carries.

Why lengths and not positions
-----------------------------
`mocap_rig::Rig::with_proportions` multiplies a joint's **length** by its group's factor, so a
ratio of lengths is the quantity the daemon will apply. It is also the quantity that needs no
axis conversion: the Blender/mocap-core map is a rotation and a rotation preserves lengths, so
only `convert`'s unit scale enters here (`convert`, and `addons/blender/SPEC.md` "Data mapping",
hold that rule; this module does not restate it).

Head *and* tail, and no inference from neighbours
-------------------------------------------------
A bone's length is `|tail - head|` for *that* bone. It is never the distance to a child's head:
`CORE-12` measured the case -- pelvis to thigh is 12 cm while the thigh is 45 cm long -- so a
length read off neighbouring heads is wrong exactly where a rig is interesting. The Rust
reference for all of this is
`crates/mocap-daemon/tests/protocol.rs::a_client_fits_proportions_from_two_rig_descriptions_and_nothing_else`,
which recovers a 1.25 leg scale from two descriptions and nothing else.

What it refuses to guess
------------------------
* **No geometry, no fit.** `RigDescription.has_rest_geometry()` is the question, and a
  description from a daemon predating `CORE-12` answers no. `fit` then returns `None` rather
  than fitting to zeros -- a fit to a rig of zero-length bones is a division, not a measurement.
* **A partly measured group is declined, not averaged.** A ratio of two sums is only a ratio of
  sizes when both sums are over the *same* joints, so a group with any unmapped joint gets no
  ratio at all and is reported with the count. Summing what happens to be mapped would make the
  `arm` ratio depend on whether the character has a jaw. This is also why a group may hold two
  chains (two legs, ten fingers) without the sum being wrong: both sides sum the same set, and a
  ratio does not care how many chains it is spread over.
* **A zero-length rig chain is declined.** A rig whose group measures 0 m gives no ratio, and
  `1 / 0` is not the answer to "how much bigger".
* **`scale` stays 1.0.** `Proportions::factor(g)` is `scale * group[g]`, so `scale` multiplies
  every group -- *including the ones this fit declined to measure*. A non-unit `scale` would
  therefore stop "declined" meaning "unchanged", and each measured group's ratio would have to
  be divided by it: one number defined twice, which is how two sides come to disagree. So the
  groups carry the whole answer and `scale` is left at the identity. Named consequence: the one
  quantity only `scale` carries is the **root's rest offset**, so a character fitted group by
  group keeps the rig's root height. Fitting that is a second measurement ("how tall", which
  `CORE-12` points at one joint's `head[1]` for) and is not made here.

What it is not
--------------
It is not a bone *map*. The joint-to-bone answer comes in as an argument, keyed by the described
rig's own joint names, which is what lets a fit work on a character that renamed every bone
(`CORE-10`) without this module threading a rig through `rigmap` -- that is `ADD-10`, and it is
deliberately untouched here.

It does not walk `parent` either, and the reason is worth writing down because the geometry
carries one: a group's span is the **sum of its own bones' lengths**, and a sum needs no chain
order. `parent` is decoded (`RestBone.parent`) and is there for a consumer that needs the
chains; the Rust reference test's parent walk is a proof that the chains *are* recoverable, not
a step of the fit.

Stdlib only, no `bpy`: `measure` takes anything with `name` and `length`, which
`armature.data.bones` is, so the fit itself is testable outside Blender exactly as `rigmap` is.
"""

from __future__ import annotations

from . import protocol

__all__ = ["Fit", "GroupSpan", "measure", "fit"]


class GroupSpan:
    """One group's two measurements, in metres: the rig's chain and the character's.

    Kept rather than reduced to the ratio, because the Deformation/Conformance panels have to
    say *what was measured* -- "legs 0.90 m against 0.72 m" is checkable by a user and "1.25" is
    not.
    """

    __slots__ = ("group", "joints", "measured", "rig", "character")

    def __init__(
        self, group: str, joints: int, measured: int, rig: float, character: float
    ) -> None:
        #: The `JointGroup` this spans.
        self.group = group
        #: How many of the described rig's joints are in the group.
        self.joints = joints
        #: How many of them the character has a measured bone for.
        self.measured = measured
        #: Summed `RestBone.length` over the group's joints, metres.
        self.rig = rig
        #: Summed measured bone length over the ones that are mapped, metres.
        self.character = character

    @property
    def complete(self) -> bool:
        """Every joint of the group has a measured bone, so the two sums compare."""
        return self.joints > 0 and self.measured == self.joints

    @property
    def ratio(self) -> float | None:
        """`character / rig`, or `None` where that is not a ratio of sizes."""
        if not self.complete or self.rig <= 0.0:
            return None
        return self.character / self.rig

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"GroupSpan({self.group!r}, {self.measured}/{self.joints} joints, "
            f"{self.character} m against {self.rig} m)"
        )


class Fit:
    """The ratios a character's measured bones make against a described rig's rest geometry.

    `group` is what goes on the wire, `spans` is what the UI shows, and `declined` is the
    groups that were not fitted with the reason readable from their span.
    """

    __slots__ = ("skeleton_id", "character", "spans")

    def __init__(self, skeleton_id: str, character: str, spans) -> None:
        #: The description this was fitted against, as `Reply::Rig` echoed it. It identifies the
        #: *question*, never the rig (`ADD-8`), and is kept for the report line only.
        self.skeleton_id = skeleton_id
        #: The armature's name, which becomes `TargetCharacter.name` and so the skeleton id of
        #: the session's poses.
        self.character = character
        #: `GroupSpan` per group the described rig has any joint in, in `JointGroup` order.
        self.spans: tuple[GroupSpan, ...] = tuple(spans)

    @property
    def group(self) -> dict[str, float]:
        """`{JointGroup: ratio}` for the groups that could be fitted: the wire answer."""
        return {s.group: r for s in self.spans if (r := s.ratio) is not None}

    @property
    def declined(self) -> tuple[GroupSpan, ...]:
        """The spans that produced no ratio, for the panel to say so rather than imply one."""
        return tuple(s for s in self.spans if s.ratio is None)

    @property
    def fitted(self) -> bool:
        """At least one group was measured, so there is something to send."""
        return bool(self.group)

    def proportions(self) -> dict:
        """`protocol::TargetProportions`: the per-group ratios, with `scale` at the identity.

        See the module docstring for why `scale` is not fitted.
        """
        return protocol.target_proportions(1.0, self.group)

    def target(self) -> dict:
        """`protocol::TargetCharacter` carrying this fit and no other difference.

        **Proportions only.** `names` and `mapping` are not sent: which bone of a character
        drives which joint is the bone map's answer and which bones of a Rigify rig mocap should
        drive at all is `ADD-6`'s open question, so a fit does not decide either by sending one.
        """
        return protocol.target_character(self.character, self.proportions())

    def report(self) -> str:
        """One line per fitted group plus one for the declined ones, for the panel."""
        if not self.spans:
            return "nothing to fit: the description has no joint in any proportion group"
        parts = [f"{s.group} {s.ratio:.3f}x" for s in self.spans if s.ratio is not None]
        declined = self.declined
        if declined:
            missing = ", ".join(f"{s.group} ({s.measured}/{s.joints})" for s in declined)
            parts.append(f"not fitted: {missing}")
        return "; ".join(parts) if parts else "no group could be measured"

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"Fit({self.character!r}, {self.group})"


def measure(bones, unit_scale: float = 1.0) -> dict[str, float]:
    """`{bone name: length in metres}` for an armature's rest bones.

    `bones` is anything iterable of objects carrying `name` and `length` --
    `armature.data.bones` is, and so is a list of stand-ins, which is what keeps this module
    free of `bpy`. `length` is in scene units, and a scene unit is `unit_scale` metres
    (`scene.unit_settings.scale_length`), so the multiplication is the whole conversion: the
    axis map is a rotation and a rotation preserves lengths.

    Blender's `Bone.length` is `|tail - head|` for that bone, which is `RestBone.length`'s own
    definition, so the two sides are the same measurement on the same geometry.
    """
    return {str(bone.name): float(bone.length) * unit_scale for bone in bones}


def fit(rig, bones, lengths, character: str | None = None) -> Fit | None:
    """The proportion fit, or `None` when this description cannot be fitted to.

    `rig` is a `protocol.RigDescription`. `bones` is `{joint name: bone name}` -- a
    `rigmap.BoneMap.matched`, keyed by the *described rig's* joint names. `lengths` is
    `measure(...)`'s answer, `{bone name: metres}`. `character` names the result and defaults to
    the description's own `skeleton_id`.

    `None` is returned, and nothing computed, when `rig.has_rest_geometry()` is false: that is
    the "can I fit?" question, and a daemon predating `CORE-12` answers no. Declining is the
    whole point -- the alternative is a fit against zero-length bones, which is a division
    rather than a measurement.
    """
    if rig is None or not rig.has_rest_geometry():
        return None
    spans = []
    for group in protocol.JointGroup.PROPORTION:
        indices = [i for i, g in enumerate(rig.groups) if g == group]
        if not indices:
            continue
        ours = 0.0
        theirs = 0.0
        measured = 0
        for index in indices:
            ours += rig.bone(index).length()
            length = lengths.get(bones.get(rig.names[index], ""))
            if length is not None:
                theirs += length
                measured += 1
        spans.append(GroupSpan(group, len(indices), measured, ours, theirs))
    return Fit(rig.skeleton_id, character or rig.skeleton_id, spans)
