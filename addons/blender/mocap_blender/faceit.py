"""ARKit-52 / Faceit shape-key naming.

`addons/blender/SPEC.md` ("Faceit integration") requires the addon to match **Faceit's
shape-key naming** rather than depend on the Faceit addon being installed, so this module is
pure name matching: no `bpy`, no Faceit import.

`ARKIT52_NAMES` mirrors `mocap_core::topology::ARKIT52_NAMES` exactly, in order. That order is
the contract: `PoseFrame.pose.face` is "face weights in [0, 1] in the order of the face set",
so index *i* of that list is `ARKIT52_NAMES[i]`.

What matching tolerates
-----------------------
A candidate shape-key name matches a canonical name when their *fingerprints* agree. The
fingerprint lowercases the name, splits it into words at camel-case boundaries and at any run of
``_ - . : / \\`` or whitespace, then:

* a trailing side word is normalised -- ``l``, ``lf``, ``lt`` and ``left`` all become ``left``;
  ``r``, ``rt`` and ``right`` all become ``right``;
* one leading namespace word out of ``arkit``, ``arkit52``, ``ark``, ``blendshape``,
  ``blendshapes``, ``bs``, ``sk`` or ``shapekey`` is dropped;
* the remaining words are joined with nothing.

So ``eyeBlinkLeft``, ``eyeblink_L``, ``EYE-BLINK-LEFT``, ``eye blink left`` and
``ARKit_eyeBlink_L`` all map to `eyeBlinkLeft`. Anything else is reported as unmatched rather
than guessed at: a silently mis-mapped blendshape is worse than a visible gap in the
conformance report.
"""

from __future__ import annotations

import re

__all__ = [
    "FACE_SET",
    "ARKIT52_NAMES",
    "ARKIT52_INDEX",
    "fingerprint",
    "match_name",
    "ShapeKeyMap",
    "map_shape_keys",
]

#: `mocap_core::topology::ARKIT_52`.
FACE_SET = "arkit52"

#: The canonical 52, in `mocap_core::topology::ARKIT52_NAMES` order.
ARKIT52_NAMES: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

#: Canonical name -> index into `PoseFrame.pose.face`.
ARKIT52_INDEX: dict[str, int] = {n: i for i, n in enumerate(ARKIT52_NAMES)}

_SIDE_ALIASES = {
    "l": "left",
    "lf": "left",
    "lt": "left",
    "left": "left",
    "r": "right",
    "rt": "right",
    "right": "right",
}

_NAMESPACES = {
    "arkit",
    "arkit52",
    "ark",
    "blendshape",
    "blendshapes",
    "bs",
    "sk",
    "shapekey",
}

_SEPARATORS = re.compile(r"[\s_\-.:/\\]+")
# Split between a lower/digit and a following upper, inside an acronym run, and before digits.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-zA-Z])(?=[0-9])")


def _chunks(name: str) -> list[str]:
    return [c for c in _SEPARATORS.split(name.strip()) if c]


def _words(chunks: list[str]) -> list[str]:
    parts: list[str] = []
    for chunk in chunks:
        parts.extend(p.lower() for p in _CAMEL.split(chunk) if p)
    return parts


def fingerprint(name: str) -> str:
    """Separator-, case- and side-spelling-insensitive key for one shape-key name."""
    chunks = _chunks(name)
    # A namespace prefix is only stripped when a separator sets it apart ("ARKit_eyeBlink_L"),
    # never from the middle of a camel-case run, where it cannot be told from a real word.
    if len(chunks) > 1 and chunks[0].lower() in _NAMESPACES:
        chunks = chunks[1:]
    words = _words(chunks)
    if words and words[-1] in _SIDE_ALIASES:
        words[-1] = _SIDE_ALIASES[words[-1]]
    return "".join(words)


_BY_FINGERPRINT: dict[str, str] = {fingerprint(n): n for n in ARKIT52_NAMES}


def match_name(name: str) -> str | None:
    """The canonical ARKit-52 name `name` refers to, or `None` if it is not one of them."""
    return _BY_FINGERPRINT.get(fingerprint(name))


class ShapeKeyMap:
    """Result of matching a mesh's shape-key names against ARKit-52.

    `by_index[i]` is the shape-key name driving `ARKIT52_NAMES[i]`, or `None` if the character
    has no key for it. This is what the character-setup conformance report shows.
    """

    __slots__ = ("by_index", "unmatched", "ambiguous")

    def __init__(
        self,
        by_index: list[str | None],
        unmatched: list[str],
        ambiguous: dict[str, list[str]],
    ) -> None:
        self.by_index = by_index
        #: Shape keys that are not ARKit-52 names (correctives, visemes, the basis, ...).
        self.unmatched = unmatched
        #: Canonical name -> the several candidates that claimed it; none of them are used.
        self.ambiguous = ambiguous

    @property
    def matched(self) -> dict[str, str]:
        """Canonical name -> shape-key name, for the ones that were found."""
        return {ARKIT52_NAMES[i]: key for i, key in enumerate(self.by_index) if key is not None}

    @property
    def missing(self) -> list[str]:
        """Canonical names with no shape key, in canonical order."""
        return [ARKIT52_NAMES[i] for i, key in enumerate(self.by_index) if key is None]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.ambiguous

    def __len__(self) -> int:
        return len(self.matched)

    def report(self) -> str:
        """One-line conformance summary for the Character setup panel."""
        parts = [f"{len(self.matched)}/{len(ARKIT52_NAMES)} ARKit shapes mapped"]
        if self.missing:
            parts.append(f"{len(self.missing)} missing")
        if self.ambiguous:
            parts.append(f"{len(self.ambiguous)} ambiguous")
        if self.unmatched:
            parts.append(f"{len(self.unmatched)} unused key(s)")

        return ", ".join(parts)


def map_shape_keys(names) -> ShapeKeyMap:
    """Match an iterable of shape-key names (e.g. `mesh.shape_keys.key_blocks.keys()`)."""
    by_index: list[str | None] = [None] * len(ARKIT52_NAMES)
    claims: dict[str, list[str]] = {}
    unmatched: list[str] = []
    for name in names:
        canonical = match_name(name)
        if canonical is None:
            unmatched.append(name)
        else:
            claims.setdefault(canonical, []).append(name)
    ambiguous: dict[str, list[str]] = {}
    for canonical, candidates in claims.items():
        if len(candidates) == 1:
            by_index[ARKIT52_INDEX[canonical]] = candidates[0]
        else:
            ambiguous[canonical] = candidates
    return ShapeKeyMap(by_index, unmatched, ambiguous)
