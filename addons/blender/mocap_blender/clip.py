"""The curve set of a clip and its split into layers, mirroring `mocap-retarget`'s `clip.rs`.

`mocap-retarget` owns this partition: `Clip::curves` enumerates a clip's animatable curves and
`Clip::layers` assigns each to exactly one of four layers, and it is the *partition* property --
no curve in two layers, none dropped -- that makes "replace the hands layer" safe. The bake
writer needs the same assignment to decide which Action a key goes into, so this module mirrors
it rather than inventing a second one. `faceit.ARKIT52_NAMES` is the same kind of mirror.

What is mirrored, exactly
-------------------------
* `curves(joints, face_len, channel_names)` is `Clip::curves`' order: root, one per bone, one per
  face weight, then the deformation channels in name order.
* `layer_of` is `clip::layer_of`: the root and every bone that is not a hand, finger or face bone
  go to `body`; hand and finger bones to `hands`; face bones and every face weight to `face`;
  every deformation channel to `deformation`.

Where the joint groups come from (`ADD-8`)
------------------------------------------
**Not from here.** `layer_of` is given the `groups` of the session's rig as the daemon described
it -- `Command::DescribeRig` -> `Reply::Rig`, decoded by `protocol.rig_description` and held by
`runtime.rig` -- so there is no copy of the rig in the addon to fall out of step with it. This
module knows only the *rule* that maps a group to a layer, which is `mocap-retarget`'s and is
not rig data.

`groups` therefore defaults to `()`, meaning **no rig has been described**: that is a daemon
which does not advertise `describe_rig`, and every bone then reads as `body`. It is the same
answer Rust gives a joint index its rig does not have (`_ => Layer::Body` for `None`), so the
partition stays total and the bake still lands -- as one body layer, with no hands/face split.
`runtime.rig_line` is where that is said out loud rather than left to be noticed.
"""

from __future__ import annotations

from .protocol import JointGroup

__all__ = [
    "LAYERS",
    "BODY",
    "HANDS",
    "FACE",
    "DEFORMATION",
    "ROOT",
    "BONE",
    "WEIGHT",
    "CHANNEL",
    "curves",
    "layer_of",
    "layers",
    "components",
]

BODY = "body"
HANDS = "hands"
FACE = "face"
DEFORMATION = "deformation"

#: `Layer::ALL`, in `Layer`'s own (derived `Ord`) order.
LAYERS: tuple[str, ...] = (BODY, HANDS, FACE, DEFORMATION)

#: Curve kinds, one per `Curve` variant. A curve is `(kind, key)`; the root carries no key.
ROOT = "root"
BONE = "bone"
WEIGHT = "weight"  # `Curve::Face`, renamed here so it cannot be confused with the face *layer*
CHANNEL = "channel"

#: `Group::Hand | Group::Finger -> Layer::Hands`. Spelled through `protocol.JointGroup` so the
#: group vocabulary has one home: the one the daemon's description uses.
_HAND_GROUPS = frozenset({JointGroup.HAND, JointGroup.FINGER})
#: `Group::Face -> Layer::Face`.
_FACE_GROUPS = frozenset({JointGroup.FACE})

#: Floats per curve kind, i.e. how many Blender f-curves one curve becomes.
_COMPONENTS = {ROOT: 3, BONE: 4, WEIGHT: 1, CHANNEL: 1}


def curves(
    joints: int,
    face_len: int = 0,
    channel_names=(),
) -> list[tuple]:
    """`Clip::curves`: root, bones, face weights, channels, in that order.

    `channel_names` is sorted here, mirroring the `BTreeSet` `Clip::channel_names` returns.
    """
    out: list[tuple] = [(ROOT,)]
    out.extend((BONE, i) for i in range(joints))
    out.extend((WEIGHT, k) for k in range(face_len))
    out.extend((CHANNEL, name) for name in sorted(channel_names))
    return out


def layer_of(curve: tuple, groups=()) -> str:
    """`clip::layer_of`: total, and the same for every clip on a given rig.

    `groups` is the described rig's `JointGroup` per joint index (`protocol.RigDescription`).
    Empty -- no rig described -- puts every bone in `body`, exactly as an index the rig does
    not have does.
    """
    kind = curve[0]
    if kind == ROOT:
        return BODY
    if kind == BONE:
        index = curve[1]
        group = groups[index] if 0 <= index < len(groups) else None
        if group in _HAND_GROUPS:
            return HANDS
        if group in _FACE_GROUPS:
            return FACE
        return BODY
    if kind == WEIGHT:
        return FACE
    if kind == CHANNEL:
        return DEFORMATION
    raise ValueError(f"not a curve kind: {kind!r}")


def layers(
    joints: int,
    face_len: int = 0,
    channel_names=(),
    groups=(),
) -> dict[str, list[tuple]]:
    """`Clip::layers`: every curve placed in exactly one layer, every layer present."""
    out: dict[str, list[tuple]] = {name: [] for name in LAYERS}
    for curve in curves(joints, face_len, channel_names):
        out[layer_of(curve, groups)].append(curve)
    return out


def components(curve: tuple) -> int:
    """How many Blender f-curves `curve` becomes: 3 for the root, 4 for a rotation, else 1."""
    return _COMPONENTS[curve[0]]
