"""Reading the character's own armature onto the wire (`ADD-12`).

`CORE-13` gave `SessionOptions::target` a second form -- `TargetArmature`, the character's own
bones inline -- and until this module the addon sent only the first: the `CORE-10` diff a
proportion fit produces. So a Blender character whose differences that diff cannot express could
be *baked* by `mocap bake --target` and not *streamed* from the scene it lives in. This is the
read that closes it: `armature.data.bones` to `protocol.target_armature`.

What leaves Blender
-------------------
Per bone: the head, the bone's **frame including roll**, the length, the parent's index and a
canonical `like` hint. The frame is the field that makes this worth sending rather than
describing: `tail - head` fixes a bone's direction and says nothing about its roll, which is why
`ArmatureBone` carries `rest_rotation` and a `length` instead of a tail (`CORE-13`). `IO-6`
measured what that costs a client which has only a file: a BVH hierarchy states no roll at all,
so 5 of 55 bone frames of the Mixamo rig it imports are the minimal-twist guess
(`Quat::between`). `bpy` has the roll the file format does not, which makes this addon the one
client that can send a *complete* armature -- the measurement the registry row is justified by,
and the reason `tests/test_headless_blender.py` rolls every bone before sending.

Head and frame come off **one** matrix, `bone.matrix_local`: its translation is the head and its
three columns are the bone's axes. Reading the head from `bone.head_local` instead would be the
same number from a second place, which is one place for the two to disagree; the session asserts
they are the same number rather than this module assuming it.

The whole armature, and no opinion about which bones matter
-----------------------------------------------------------
Every bone is sent, helpers included. Which bones of a Rigify rig mocap should *drive* is
`ADD-6`'s open question and it is not answered here: an armature is a statement of what the
character has, the mapping is `automap`'s, and the verdict is the conformance report's. Sending
a subset would be this module deciding `ADD-6` quietly, by omission.

The `like` hint, and what it does not claim
-------------------------------------------
`like` names the **canonical** bone a bone takes its per-bone parameters from -- group, joint
limits, rotation order, optionality -- because an armature file carries none of those and
`Rig::from_armature` otherwise inherits them from the nearest templated ancestor, which for a
rig with no hints at all means the canonical root for every bone: one group, no limits.

It is a hint and not an identity claim (`IO-6`), and three things keep it one. It is built from
`rigmap`'s name match, the same way `mocap_io::bvh::armature` builds it, so it is the importer's
reading rather than the user's assertion. It is built against `rigmap.CANONICAL` and never
against a described rig, because the field must name a bone `Rig::canonical()` has -- a name off
some session's own character would be `RigError::UnknownBone` -- and because reaching for
`runtime.rig` here is `ADD-10`, deliberately deferred behind `ADD-6`. And it is optional at the
call: `read` takes `like=None` and sends an explicit null per bone, which is the honest payload
for a caller that has no hint, since `None` means "inherit" rather than "no parameters".

Measured on the Rigify human metarig, which is what the session sends: 159 bones, of which 50
take a `like` (the 50 of 55 canonical joints `rigmap` matches on that rig -- `test_rigmap.py`
pins that number) and 109 inherit. A bone `rigmap` calls a helper never gets one, which is the
same rule the conformance report draws: a helper is never driven.

Stdlib only, no `bpy`: `read` takes anything iterable of objects carrying `name`, `parent`,
`matrix_local` and `length`, which `armature.data.bones` is and so is a list of stand-ins -- the
same contract `proportions.measure` and `rigmap.map_bones` keep, and what lets `test_armature.py`
check the read outside Blender.
"""

from __future__ import annotations

from . import convert, protocol, rigmap

__all__ = ["SOURCE", "ArmatureError", "order", "like_hints", "read", "Armature"]

#: `TargetArmature.source`: provenance for the receiver, not a path it opens.
#:
#: The daemon reads this field as "a file name and a format" and never opens it -- an armature
#: travels inline exactly because nothing in this protocol assumes a shared filesystem
#: (`CORE-13`). So what a scene can honestly offer is the scene: `ui.properties.scene_armature`
#: sends this with the object's own name appended, and a caller with a better answer (an
#: importer that knows the file) passes its own `source`.
SOURCE = "Blender armature"


class ArmatureError(ValueError):
    """The bones handed over are not an armature: a repeated name, or a parent outside the set.

    Raised rather than repaired, and *before* anything is sent, because both cases make the
    parent indices mean something other than the hierarchy the user is looking at. Neither is
    reachable from `bpy` -- Blender's bone names are unique and its parents are bones of the
    same armature -- so this guards the stand-in contract, and the daemon's own structural
    refusals (a second root, an empty armature) are left to the daemon: they are *its* reading
    of a valid payload and `Rig::from_armature` states them better than a second copy here
    would.
    """


def order(bones) -> list:
    """`bones` re-ordered root first, every parent before its children.

    `TargetArmature.bones` requires that order -- a bone's `parent` is an index into the list
    and must point backwards -- and `armature.data.bones` does not promise it: Blender's order
    is the armature's own, which a user who reparents a chain changes without renaming anything.
    So the order is produced here rather than hoped for, and `target_armature` sorts nothing.

    Stable: roots keep their relative order and so do siblings, which makes the payload a
    function of the armature rather than of a dict's iteration. A bone whose parent is outside
    the set, and a cycle (which `bpy` cannot make and a stand-in can), are `ArmatureError`.
    """
    bones = list(bones)
    names = [str(b.name) for b in bones]
    if len(set(names)) != len(names):
        repeated = sorted({n for n in names if names.count(n) > 1})
        raise ArmatureError(f"these bone names appear more than once: {', '.join(repeated)}")
    known = set(names)
    children: dict[str | None, list] = {}
    for bone in bones:
        parent = getattr(bone, "parent", None)
        key = None if parent is None else str(parent.name)
        if key is not None and key not in known:
            raise ArmatureError(
                f"bone {bone.name!r} is parented to {key!r}, which is not one of these bones"
            )
        children.setdefault(key, []).append(bone)
    out: list = []
    stack = list(reversed(children.get(None, [])))
    while stack:
        bone = stack.pop()
        out.append(bone)
        stack.extend(reversed(children.get(str(bone.name), [])))
    if len(out) != len(bones):
        placed = {str(b.name) for b in out}
        raise ArmatureError(
            "these bones are in a parent cycle, so no order puts every parent first: "
            + ", ".join(sorted(known - placed))
        )
    return out


def like_hints(names, overrides=None) -> dict[str, str]:
    """`{bone name: canonical bone name}`: the `like` hints `rigmap`'s name match supports.

    `rigmap.map_bones(names)` matches against `rigmap.CANONICAL` -- the canonical fallback, with
    no `rig` argument -- because `ArmatureBone.like` must name a bone the *Canonical Rig* has.
    A described rig's joint names are the wrong vocabulary for this field even when one is in
    hand, which is also why this does not reach for `runtime.rig` (`ADD-10`).

    The map is joint -> bone and this is its inverse. The name match alone makes that a
    bijection -- a bone's stem names one joint and an ambiguous joint is dropped rather than
    shared -- but `overrides` is the user's edited mapping and nothing stops a user pointing two
    joints at one bone. `like` is one canonical bone per armature bone, so the **earlier joint
    in the rig's own order wins**, which is deterministic and is as far as this goes: a bone map
    that names one bone twice is the conformance report's to report on, not a hint's to refuse.

    A bone `rigmap` calls a helper is matched to nothing and therefore gets no hint, which is
    the reading the conformance report already shows the user: a helper is never driven.
    """
    hints: dict[str, str] = {}
    # `matched` is keyed in joint-index order, so `setdefault` is "the earlier joint wins".
    for joint, bone in rigmap.map_bones(names, overrides).matched.items():
        hints.setdefault(bone, joint)
    return hints


def read(
    bones,
    unit_scale: float = 1.0,
    name: str = "character",
    source: str = SOURCE,
    like=None,
) -> Armature:
    """Read an armature's rest pose into a `protocol.target_armature` payload.

    `bones` is anything iterable of objects carrying `name`, `parent`, `matrix_local` and
    `length` (`armature.data.bones`). `unit_scale` is `scene.unit_settings.scale_length`, metres
    per scene unit, which is the whole unit conversion: the axis map is a rotation, so it
    enters the head and not the length (`convert`, and `addons/blender/SPEC.md` "Data mapping",
    hold that rule; this does not restate it). `like` is `like_hints(...)`, or `None` for a
    payload whose every bone inherits its parameters.

    This reads the **armature's own** rest pose, in armature space, and not the object's place
    in the scene: the rest pose is the character, and where an animator parked the object or how
    they rotated it is not. That is the same thing `proportions.measure` reads, so a fit and an
    armature describe one character rather than two.
    """
    hints = dict(like or {})
    ordered = order(bones)
    index = {str(bone.name): i for i, bone in enumerate(ordered)}
    out = []
    for bone in ordered:
        matrix = bone.matrix_local
        head = (float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3]))
        parent = getattr(bone, "parent", None)
        out.append(
            protocol.armature_bone(
                name=str(bone.name),
                rest_head=convert.position_from_blender(head, unit_scale),
                rest_rotation=convert.frame_from_blender_matrix(matrix),
                length=float(bone.length) * unit_scale,
                parent=None if parent is None else index[str(parent.name)],
                like=hints.get(str(bone.name)),
            )
        )
    return Armature(name, source, out)


class Armature:
    """One armature read for the wire: the payload, and what the panel has to say about it.

    Kept rather than reduced to the payload for the reason `proportions.GroupSpan` is: a user
    who turns this on is entitled to see *what will be sent* -- "159 bones, 50 hinted, 1 root"
    is checkable against the armature they are looking at, and a dict of 159 maps is not.
    """

    __slots__ = ("name", "source", "bones")

    def __init__(self, name: str, source: str, bones) -> None:
        #: The character's name, which becomes the skeleton id of the session's poses.
        self.name = str(name)
        #: Provenance for the receiver; see `SOURCE`.
        self.source = str(source)
        #: `protocol.armature_bone` values, root first, every parent before its children.
        self.bones: tuple = tuple(bones)

    def __len__(self) -> int:
        return len(self.bones)

    @property
    def roots(self) -> tuple[str, ...]:
        """The bones with no parent, in payload order.

        Reported and not refused. `Rig::from_armature` wants exactly one and says "a second
        root" when it has two (`IO-6`); a client that rejected that itself would be a second
        copy of the rule, so this is what the panel shows *before* sending and the daemon's
        message is what it shows after.
        """
        return tuple(b["name"] for b in self.bones if b["parent"] is None)

    @property
    def hinted(self) -> tuple[str, ...]:
        """The bones carrying a `like` hint, in payload order."""
        return tuple(b["name"] for b in self.bones if b["like"] is not None)

    def payload(self):
        """`protocol::TargetArmature`, ready for `session_options(target=...)`."""
        return protocol.target_armature(self.name, self.source, self.bones)

    def summary(self) -> str:
        """One line for the Character setup panel."""
        roots = self.roots
        line = f"{self.name}: {len(self.bones)} bone(s), {len(self.hinted)} hinted"
        if len(roots) == 1:
            return line
        if not roots:
            return line + ", no root"
        return line + f", {len(roots)} roots ({', '.join(roots[:3])})"

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"Armature({self.name!r}, {len(self.bones)} bones)"
