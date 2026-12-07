"""Matching an arbitrary armature's bone names to the Canonical Rig's joints.

`addons/blender/SPEC.md` ("Character setup") asks for two things: baseline characters map
automatically, and everything else gets a **bone mapping UI with a conformance report**. This
module is the name matching behind both, and it is pure names: no `bpy`, no armature geometry,
so it is testable outside Blender exactly as `faceit` is.

The canonical joint *names* are `CANONICAL_NAMES` below, and this module owns them (`ADD-8`).
The joint **groups** are not here and are not anywhere in the addon any more: they come from the
daemon, as `Command::DescribeRig` describes the session's rig. The names cannot, and the reason
is the code path: matching an armature's bones is Character setup, which a user does on a scene
with **no daemon connection** -- the Conformance panel draws its report before anything has been
launched or connected, so there is no handshake to ask. What a name list can be held to instead
is a cross-check: `tests/test_rigmap.py` compares it with `crates/mocap-rig/data/canonical_rig.toml`
bone by bone, so it cannot drift silently.

Matching against a *described* rig -- a session whose target character has 53 joints rather than
55, so the map's indices are that rig's -- is not here either: `match_name`'s rewrite tables are
keyed by canonical name and the map is indexed by `CANONICAL_INDEX`, so another joint list is a
change to this module, not a parameter it already has. Recorded as `ADD-9`.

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
    "stem",
    "match_name",
    "is_helper",
    "BoneMap",
    "map_bones",
]

#: The Canonical Rig's joint names, in `PoseFrame.pose.rotations` (= topology) order: the
#: `[[bone]]` list of `crates/mocap-rig/data/canonical_rig.toml`, in file order.
#:
#: The fallback for a map built before any daemon has been asked; `map_bones(names=...)` takes
#: the described rig's names instead when a caller has them. See the module docstring for why
#: this list stays and the groups did not.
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

#: Canonical joint name -> index into `PoseFrame.pose.rotations`.
CANONICAL_INDEX: dict[str, int] = {n: i for i, n in enumerate(CANONICAL_NAMES)}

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


def stem(name: str) -> str:
    """Side-, case-, separator- and spelling-tolerant key for one bone name."""
    body, side = _split(name)
    if body + side in _CANONICAL_STEMS:
        return body + side
    return _rewrite(body) + side


#: Canonical stem -> joint name. Built from `_split` alone: a canonical name is never rewritten.
_CANONICAL_STEMS: dict[str, str] = {}
for _joint in CANONICAL_NAMES:
    _body, _side = _split(_joint)
    _CANONICAL_STEMS[_body + _side] = _joint


def match_name(name: str) -> str | None:
    """The canonical joint `name` refers to, or `None` when it is not one of them."""
    return _CANONICAL_STEMS.get(stem(name))


def is_helper(name: str) -> bool:
    """A twist, helper, mechanism, widget or leaf-marker bone: in the rig, never driven."""
    if name.startswith(_HELPER_PREFIXES):
        return True
    return any(word in _HELPER_WORDS for word in _words(name))


class BoneMap:
    """Result of matching an armature's bone names against the Canonical Rig.

    `by_index[i]` is the bone driving `CANONICAL_NAMES[i]`, or `None` where the character has no
    bone for it. That is what the bone-mapping UI edits and what the conformance report shows.
    """

    __slots__ = ("by_index", "unmatched", "ambiguous", "helpers", "overridden")

    def __init__(
        self,
        by_index: list[str | None],
        unmatched: list[str],
        ambiguous: dict[str, list[str]],
        helpers: list[str],
        overridden: dict[str, str],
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

    @property
    def matched(self) -> dict[str, str]:
        """Canonical joint -> bone name, for the joints that have one."""
        return {CANONICAL_NAMES[i]: b for i, b in enumerate(self.by_index) if b is not None}

    @property
    def missing(self) -> list[str]:
        """Canonical joints with no bone, in canonical order."""
        return [CANONICAL_NAMES[i] for i, b in enumerate(self.by_index) if b is None]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.ambiguous

    def __len__(self) -> int:
        return len(self.matched)

    def report(self) -> str:
        """One-line conformance summary for the conformance panel."""
        parts = [f"{len(self)}/{len(CANONICAL_NAMES)} joints mapped"]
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
        """`(joint, bone, state)` per canonical joint, in order, for the report panel.

        `state` is one of ``auto`` (matched by name), ``manual`` (a user override),
        ``ambiguous`` (several bones claimed it) or ``missing``.
        """
        out = []
        for index, joint in enumerate(CANONICAL_NAMES):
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


def map_bones(names, overrides=None) -> BoneMap:
    """Match an iterable of bone names (e.g. `armature.data.bones.keys()`) to the joints.

    `overrides` is the `{canonical joint: bone name}` mapping the user edited in the UI. It wins
    over the name match, including over an ambiguity, and a bone named there is not reported as
    unused. An override naming a bone the armature does not have is ignored, so a stale mapping
    degrades to the automatic match rather than driving nothing.
    """
    names = list(names)
    present = set(names)
    overrides = {
        joint: bone
        for joint, bone in (overrides or {}).items()
        if bone in present and joint in CANONICAL_INDEX
    }
    by_index: list[str | None] = [None] * len(CANONICAL_NAMES)
    claims: dict[str, list[str]] = {}
    unmatched: list[str] = []
    helpers: list[str] = []
    for name in names:
        if is_helper(name):
            helpers.append(name)
            continue
        joint = match_name(name)
        if joint is None:
            unmatched.append(name)
        else:
            claims.setdefault(joint, []).append(name)
    ambiguous: dict[str, list[str]] = {}
    for joint, candidates in claims.items():
        if joint in overrides:
            continue
        if len(candidates) == 1:
            by_index[CANONICAL_INDEX[joint]] = candidates[0]
        else:
            ambiguous[joint] = candidates
    for joint, bone in overrides.items():
        by_index[CANONICAL_INDEX[joint]] = bone
    used = {bone for bone in by_index if bone is not None}
    unmatched = [n for n in unmatched if n not in used]
    return BoneMap(by_index, unmatched, ambiguous, helpers, overrides)
