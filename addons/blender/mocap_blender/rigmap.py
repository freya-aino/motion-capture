"""Matching an arbitrary armature's bone names to the Canonical Rig's joints.

`addons/blender/SPEC.md` ("Character setup") asks for two things: baseline characters map
automatically, and everything else gets a **bone mapping UI with a conformance report**. This
module is the name matching behind both, and it is pure names: no `bpy`, no armature geometry,
so it is testable outside Blender exactly as `faceit` is.

Which joint list a map is built against
---------------------------------------
A map is built against a `JointList`: the joints, in `PoseFrame.pose.rotations` order, that the
map's indices mean. `map_bones(names, rig=...)` takes one from the rig the daemon **described**
(`protocol.RigDescription`, or any object with a `names` sequence), and `CANONICAL` -- built
from `CANONICAL_NAMES` below -- is the fallback for `rig=None` (`ADD-9`).

The fallback is not a fallback of convenience, it is the code path: matching an armature's bones
is Character setup, which a user does on a scene with **no daemon connection** -- the
Conformance panel draws its report before anything has been launched or connected, so there is
no handshake to ask. So the canonical names stay in this module and `map_bones` works with no
argument. The joint **groups** did not stay and are nowhere in the addon any more (`ADD-8`):
they have no equivalent fallback, because nothing but the daemon knows them. What a name list
can be held to instead is a cross-check: `tests/test_rigmap.py` compares it with
`crates/mocap-rig/data/canonical_rig.toml` bone by bone, so it cannot drift silently.

A described rig's joint *count* is read from `len(rig.names)` and from nothing else. In
particular it is never read from `skeleton_id`: the daemon checks that id against whichever rig
the session resolved to and echoes it back, so a session driving a 53-joint character answers
`canonical55` with 53 joints (measured -- `addons/blender/SPEC.md`, "Asking the daemon for the
rig"). The echo identifies the question, not the rig.

This works because the matching is keyed by *name* throughout: `_PHRASES`, `_EXACT` and the
stem table all map a bone name onto a joint name, and only the final index comes from the joint
list. A rig that drops `toe_l`/`toe_r` therefore maps the 53 joints it has at the 53 indices it
has, and the armature's toe bones -- which no longer name a joint of this rig -- are reported as
unused bones rather than mapped onto whatever sits at the old index.

Which callers have one in hand is not this module's business, and today none of the addon's own
do: the UI's three `map_bones` calls -- the Map bones operator, the Conformance panel and
`_bone_names` -- all run with no `rig`, so they get the fallback. Threading `runtime.rig` into
them is a change to the *UI* and to what the applier and the bake writer index by, and it is
not made here.

What matching tolerates
-----------------------
A bone name matches a canonical joint when their *stems* agree. The stem lowercases the name,
splits it at camel-case boundaries and at any run of ``_ - . : / \\`` or whitespace, then:

* drops one leading namespace word -- ``mixamorig``, ``def``, ``org``, ``mch``, ``ctrl``, ``c``,
  ``b``, ``bone``, ``f`` -- so ``mixamorig:LeftArm`` and ``f_index.01.L`` reduce to their bone
  names;
* lifts a side word out of anywhere in the name (``l``, ``lf``, ``lt``, ``left`` / ``r``,
  ``rt``, ``right``) and appends it last, so ``LeftHand`` and ``hand.L`` agree;
* strips leading zeros from a digit group, so ``f_index.01.L`` and ``index_1_l`` agree;
* drops filler words (``base``, ``joint``, ``bone``);
* and finally rewrites the joined stem through `_PHRASES` (a substring rewrite, e.g.
  ``handthumb`` -> ``thumb``, ``upleg`` -> ``thigh``) or `_EXACT` (a whole-stem rewrite, e.g.
  ``arm`` -> ``upperarm``, ``hips`` -> ``pelvis``) -- but only if the plain stem did not already
  name a canonical joint, so a rig that spells a joint canonically is never rewritten.

So ``mixamorig:LeftForeArm``, ``lowerarm_l``, ``forearm.L`` and ``forearm_l`` all reach
``forearm_l``, and ``mixamorig:LeftHandThumb2`` reaches ``thumb_2_l``.

What it refuses to guess
------------------------
A **numbered spine segment** -- Rigify's ``spine.001``..``spine.006``, Mixamo's ``Spine1`` and
``Spine2`` -- is a position in a chain, not a name, and the two rigs number it differently
(Rigify's ``spine.003`` is roughly Mixamo's ``Spine2``). Rewriting one to ``chest`` would
mis-map the other, so neither is rewritten: those joints are reported **unmapped** and the
bone-mapping UI is where a user says which bone they are. A silently mis-mapped spine is worse
than a visible gap in the conformance report -- the same rule `faceit` follows.

Measured consequence: of the Canonical Rig's 55 joints, the Rigify human meta-rig's own names
match 50 (`pelvis`, `chest`, `upper_chest`, `neck` and `head` are its numbered spine chain, and
its `pelvis.L`/`pelvis.R` are hip-fan bones rather than the root), and a Mixamo rig matches 50
as well (it has no jaw or eye bones, and its `Spine1`/`Spine2` are the same chain). Both gaps
are the UI's to fill, and `tests/test_rigmap.py` pins both numbers.

Helper bones
------------
`addons/blender/SPEC.md` requires the conformance report to warn on twist and helper bones,
"which are never driven". `is_helper` recognises them by name -- a Rigify ``DEF-``/``MCH-``/
``ORG-``/``VIS-``/``WGT-`` prefix, or a word out of `_HELPER_WORDS` (``twist``, ``roll``,
``helper``, ``tweak``, ``ik``, ``pole``, ``target``, ``widget``, ``end``, ``tip``) -- and they
are listed as *never driven* rather than counted as unmatched, because nothing is wrong with a
rig that has them.

What this is not
----------------
It is not a judgement on whether a rig is usable. The map may be incomplete and the addon still
sends what it has: the refusal, if there is one, is the daemon's, and the panel shows the
daemon's message verbatim. See `addons/blender/SPEC.md`, "Classifying a refusal".
"""

from __future__ import annotations

import re

__all__ = [
    "CANONICAL_NAMES",
    "CANONICAL_INDEX",
    "CANONICAL",
    "JointList",
    "joint_list",
    "stem",
    "match_name",
    "is_helper",
    "BoneMap",
    "map_bones",
]

#: The Canonical Rig's joint names, in `PoseFrame.pose.rotations` (= topology) order: the
#: `[[bone]]` list of `crates/mocap-rig/data/canonical_rig.toml`, in file order.
#:
#: The fallback joint list, for a map built before any daemon has been asked;
#: `map_bones(..., rig=...)` matches against a described rig's joints instead when a caller has
#: one. See the module docstring for why this list stays and the groups did not.
CANONICAL_NAMES: tuple[str, ...] = (
    "pelvis",
    "spine",
    "chest",
    "upper_chest",
    "neck",
    "head",
    "jaw",
    "eye_l",
    "eye_r",
    "clavicle_l",
    "upper_arm_l",
    "forearm_l",
    "hand_l",
    "thumb_1_l",
    "thumb_2_l",
    "thumb_3_l",
    "index_1_l",
    "index_2_l",
    "index_3_l",
    "middle_1_l",
    "middle_2_l",
    "middle_3_l",
    "ring_1_l",
    "ring_2_l",
    "ring_3_l",
    "pinky_1_l",
    "pinky_2_l",
    "pinky_3_l",
    "clavicle_r",
    "upper_arm_r",
    "forearm_r",
    "hand_r",
    "thumb_1_r",
    "thumb_2_r",
    "thumb_3_r",
    "index_1_r",
    "index_2_r",
    "index_3_r",
    "middle_1_r",
    "middle_2_r",
    "middle_3_r",
    "ring_1_r",
    "ring_2_r",
    "ring_3_r",
    "pinky_1_r",
    "pinky_2_r",
    "pinky_3_r",
    "thigh_l",
    "shin_l",
    "foot_l",
    "toe_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "toe_r",
)

_SIDES = {
    "l": "l",
    "lf": "l",
    "lt": "l",
    "left": "l",
    "r": "r",
    "rt": "r",
    "right": "r",
}

#: Dropped when a separator sets it apart from the rest of the name.
_NAMESPACES = frozenset(
    {"mixamorig", "def", "org", "mch", "vis", "wgt", "ctrl", "c", "b", "bone", "f"}
)

#: Dropped wherever they appear: they name a part of a bone, not a joint.
_FILLER = frozenset({"base", "joint", "bone"})

#: Words that mark a bone the mocap never drives.
_HELPER_WORDS = frozenset(
    {
        "twist",
        "roll",
        "helper",
        "tweak",
        "ik",
        "pole",
        "target",
        "widget",
        "mch",
        "vis",
        "wgt",
        "end",
        "tip",
    }
)

#: Rigify's own prefixes for generated helper, deform and widget bones.
_HELPER_PREFIXES = ("DEF-", "MCH-", "ORG-", "VIS-", "WGT-")

#: Substring rewrites on the joined stem, longest first so `handthumb` wins over `hand`.
_PHRASES = (
    ("handthumb", "thumb"),
    ("handindex", "index"),
    ("handmiddle", "middle"),
    ("handring", "ring"),
    ("handpinky", "pinky"),
    ("handlittle", "pinky"),
    ("lowerarm", "forearm"),
    ("lowerleg", "shin"),
    ("upleg", "thigh"),
    ("upperleg", "thigh"),
    ("toebase", "toe"),
    ("eyeball", "eye"),
    ("pinkie", "pinky"),
    ("little", "pinky"),
    ("calf", "shin"),
    ("shoulder", "clavicle"),
    ("hips", "pelvis"),
)

#: Whole-stem rewrites: too ambiguous to apply as a substring (`arm` is inside `forearm`).
_EXACT = {
    "arm": "upperarm",
    "leg": "shin",
    "wrist": "hand",
    "ankle": "foot",
    "elbow": "forearm",
    "knee": "shin",
    "ball": "toe",
    "hip": "pelvis",
    "root": "pelvis",
}

_SEPARATORS = re.compile(r"[\s_\-.:/\\]+")
# Split between a lower/digit and a following upper, inside an acronym run, and before digits.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-zA-Z])(?=[0-9])")
_LEADING_ZEROS = re.compile(r"^0+(?=\d)")


def _words(name: str) -> list[str]:
    chunks = [c for c in _SEPARATORS.split(name.strip()) if c]
    # A namespace prefix is only stripped where a separator sets it apart, never from the middle
    # of a camel-case run, where it cannot be told from a real word.
    if len(chunks) > 1 and chunks[0].lower() in _NAMESPACES:
        chunks = chunks[1:]
    out: list[str] = []
    for chunk in chunks:
        out.extend(p.lower() for p in _CAMEL.split(chunk) if p)
    return out


def _split(name: str) -> tuple[str, str]:
    """`(stem, side)` for one name, before any synonym rewriting."""
    side = ""
    kept: list[str] = []
    for word in _words(name):
        word = _LEADING_ZEROS.sub("", word)
        if word in _SIDES:
            side = _SIDES[word]
        elif word not in _FILLER:
            kept.append(word)
    return "".join(kept), side


def _rewrite(text: str) -> str:
    for phrase, replacement in _PHRASES:
        if phrase in text:
            return text.replace(phrase, replacement)
    return _EXACT.get(text, text)


class JointList:
    """The joints a map is built against, in `PoseFrame.pose.rotations` order.

    Either a described rig's joints (`joint_list(rig)`) or `CANONICAL`, the no-connection
    fallback. The matching itself is the same either way -- it is keyed by joint *name*, and the
    joint list only decides which names exist and at which index -- so `JointList` holds what
    depends on the list: the names, the index, and the stem table that says a joint is spelled
    the way this rig spells it and must therefore not be rewritten.
    """

    __slots__ = ("names", "index", "stems")

    def __init__(self, names) -> None:
        #: Joint names in order: index `i` is `Curve::Bone(i)`.
        self.names: tuple[str, ...] = tuple(str(n) for n in names)
        #: Joint name -> index into `PoseFrame.pose.rotations`.
        self.index: dict[str, int] = {n: i for i, n in enumerate(self.names)}
        #: Stem -> joint name, built from `_split` alone, so a joint this rig spells itself is
        #: never rewritten. First spelling wins if a rig gives two joints the same stem: the
        #: later one is then simply unreachable by name, which the conformance report shows as
        #: an unmapped joint rather than as a mis-mapped one.
        stems: dict[str, str] = {}
        for joint in self.names:
            body, side = _split(joint)
            stems.setdefault(body + side, joint)
        self.stems = stems

    def __len__(self) -> int:
        return len(self.names)

    def stem(self, name: str) -> str:
        """Side-, case-, separator- and spelling-tolerant key for one bone name."""
        body, side = _split(name)
        if body + side in self.stems:
            return body + side
        return _rewrite(body) + side

    def match(self, name: str) -> str | None:
        """The joint of this list `name` refers to, or `None` when it is not one of them."""
        return self.stems.get(self.stem(name))

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"JointList({len(self.names)} joints)"


#: The Canonical Rig as a joint list: the fallback, and what the module-level `stem`,
#: `match_name` and a `map_bones` call with no `rig` match against.
CANONICAL = JointList(CANONICAL_NAMES)

#: Canonical joint name -> index into `PoseFrame.pose.rotations`. A described rig's own index is
#: `joint_list(rig).index`, which is what `map_bones` uses; this stays for the callers that mean
#: the canonical list specifically.
CANONICAL_INDEX: dict[str, int] = CANONICAL.index


def joint_list(rig=None) -> JointList:
    """The joint list to match against: a described rig's joints, or the canonical fallback.

    `rig` is a `protocol.RigDescription` (anything carrying a `names` sequence), a plain
    sequence of joint names, a `JointList`, or `None` for "no description in hand" -- Character
    setup's own case, which is why the fallback exists.

    The count comes from `len(rig.names)` and never from `skeleton_id`, which the daemon echoes
    back from the question rather than deriving from the rig that answered. A description with
    *no* joints is read as no description: a rig with no joints is not a rig, and mapping an
    armature against it would report "0/0 joints mapped" and quietly drive nothing, which is a
    worse failure than falling back to the list this module can vouch for.
    """
    if rig is None:
        return CANONICAL
    if isinstance(rig, JointList):
        return rig
    names = getattr(rig, "names", rig)
    return JointList(names) if len(names) else CANONICAL


def stem(name: str) -> str:
    """Side-, case-, separator- and spelling-tolerant key, against the canonical joints."""
    return CANONICAL.stem(name)


def match_name(name: str) -> str | None:
    """The canonical joint `name` refers to, or `None` when it is not one of them.

    The canonical list is the fallback one; `joint_list(rig).match` is the same match against a
    described rig's joints.
    """
    return CANONICAL.match(name)


def is_helper(name: str) -> bool:
    """A twist, helper, mechanism, widget or leaf-marker bone: in the rig, never driven."""
    if name.startswith(_HELPER_PREFIXES):
        return True
    return any(word in _HELPER_WORDS for word in _words(name))


class BoneMap:
    """Result of matching an armature's bone names against a rig's joints.

    `by_index[i]` is the bone driving `joints.names[i]`, or `None` where the character has no
    bone for it. That is what the bone-mapping UI edits and what the conformance report shows.
    The indices are the joint list's, so a map built against a described 53-joint rig has 53 of
    them and a map built against the fallback has 55.
    """

    __slots__ = ("by_index", "unmatched", "ambiguous", "helpers", "overridden", "joints")

    def __init__(
        self,
        by_index: list[str | None],
        unmatched: list[str],
        ambiguous: dict[str, list[str]],
        helpers: list[str],
        overridden: dict[str, str],
        joints: JointList = CANONICAL,
    ) -> None:
        self.by_index = by_index
        #: Bones that are not canonical joints and not helpers (props, extra spine, accessories).
        self.unmatched = unmatched
        #: Canonical joint -> the several bones that claimed it; none of them are used.
        self.ambiguous = ambiguous
        #: Twist / helper / mechanism bones, which are never driven (the SPEC's warning).
        self.helpers = helpers
        #: Canonical joint -> bone, for the entries a user set by hand.
        self.overridden = overridden
        #: The joints these indices mean: the described rig's, or `CANONICAL` (`ADD-9`).
        self.joints = joints

    @property
    def matched(self) -> dict[str, str]:
        """Joint -> bone name, for the joints that have one."""
        names = self.joints.names
        return {names[i]: b for i, b in enumerate(self.by_index) if b is not None}

    @property
    def missing(self) -> list[str]:
        """Joints with no bone, in joint order."""
        names = self.joints.names
        return [names[i] for i, b in enumerate(self.by_index) if b is None]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.ambiguous

    def __len__(self) -> int:
        return len(self.matched)

    def report(self) -> str:
        """One-line conformance summary for the conformance panel."""
        parts = [f"{len(self)}/{len(self.joints)} joints mapped"]
        if self.missing:
            parts.append(f"{len(self.missing)} unmapped")
        if self.ambiguous:
            parts.append(f"{len(self.ambiguous)} ambiguous")
        if self.helpers:
            parts.append(f"{len(self.helpers)} helper bone(s), never driven")
        if self.unmatched:
            parts.append(f"{len(self.unmatched)} unused bone(s)")
        return ", ".join(parts)

    def rows(self) -> list[tuple[str, str, str]]:
        """`(joint, bone, state)` per joint, in order, for the report panel.

        `state` is one of ``auto`` (matched by name), ``manual`` (a user override),
        ``ambiguous`` (several bones claimed it) or ``missing``.
        """
        out = []
        for index, joint in enumerate(self.joints.names):
            bone = self.by_index[index]
            if joint in self.ambiguous:
                state = "ambiguous"
            elif bone is None:
                state = "missing"
            elif joint in self.overridden:
                state = "manual"
            else:
                state = "auto"
            out.append((joint, bone or "", state))
        return out


def map_bones(names, overrides=None, rig=None) -> BoneMap:
    """Match an iterable of bone names (e.g. `armature.data.bones.keys()`) to the joints.

    `rig` is the rig to match against, as `joint_list` takes it: a `protocol.RigDescription`
    when the session's rig has been described, and `None` -- the canonical fallback -- when
    nothing has been asked, which is Character setup's own case (`ADD-9`).

    **A bone spelled exactly as this rig spells a joint is that joint**, before anything else
    is asked of its name (`ADD-10`). It matters for the session that drives the armature's own
    bones (`ADD-12`): the described rig's joints then *are* the armature's bone names, and the
    tolerant match alone gets that case wrong twice -- a bone the rig has under a helper's name
    (`DEF-spine`, a `..._End`) would be set aside as never driven although the daemon drives
    it, and two bones whose names reduce to one stem (`thumb.01.L`, `f_thumb.01.L`) would both
    claim whichever joint came first and be left ambiguous. The exact spelling settles both,
    and a tolerant match never takes a joint an exact one already has.

    `overrides` is the `{joint: bone name}` mapping the user edited in the UI. It wins over the
    name match, including over an ambiguity, and a bone named there is not reported as unused.
    An override naming a bone the armature does not have is ignored, so a stale mapping degrades
    to the automatic match rather than driving nothing; so is one naming a joint this rig does
    not have, which is how a map edited against one rig degrades against another.
    """
    joints = joint_list(rig)
    names = list(names)
    present = set(names)
    overrides = {
        joint: bone
        for joint, bone in (overrides or {}).items()
        if bone in present and joint in joints.index
    }
    by_index: list[str | None] = [None] * len(joints)
    claims: dict[str, list[str]] = {}
    unmatched: list[str] = []
    helpers: list[str] = []
    # Exact spellings first: the joint's own name is not a guess, so it is neither a helper
    # nor one candidate among several.
    exact = {name for name in names if name in joints.index}
    for name in names:
        if name in exact:
            continue
        if is_helper(name):
            helpers.append(name)
            continue
        joint = joints.match(name)
        if joint is None or joint in exact:
            unmatched.append(name)
        else:
            claims.setdefault(joint, []).append(name)
    for name in exact:
        claims[name] = [name]
    ambiguous: dict[str, list[str]] = {}
    for joint, candidates in claims.items():
        if joint in overrides:
            continue
        if len(candidates) == 1:
            by_index[joints.index[joint]] = candidates[0]
        else:
            ambiguous[joint] = candidates
    for joint, bone in overrides.items():
        by_index[joints.index[joint]] = bone
    used = {bone for bone in by_index if bone is not None}
    unmatched = [n for n in unmatched if n not in used]
    return BoneMap(by_index, unmatched, ambiguous, helpers, overrides, joints)
