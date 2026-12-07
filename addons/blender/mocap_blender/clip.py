"""The curve set of a clip, its split into layers, and the reduced key set a bake can ask for.

Mirrors `crates/mocap-core/src/clip.rs` (the `Curve` and `ReduceOptions` *vocabulary*, which is
where the protocol can name it) and `crates/mocap-retarget/src/clip.rs` (the layer rule).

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

The reduced key set (`ADD-3`)
-----------------------------
`reduce` itself is **not here and never will be**. It is `mocap-retarget`'s, it is a fixed
point, and a second implementation in Python would be a second answer: the addon *asks* for a
reduction (`Command::Bake`'s `reduce`, built by `reduce_options`) and *reads* the answer
(`Event::BakeKeys`, decoded by `bake_keys`). What this module adds is the two halves of that
vocabulary the wire needs: `ReduceOptions`' per-kind tolerances, whose defaults mirror
`ReduceOptions::default()`, and `Curve`'s wire spelling, which decodes into the same
`(kind, key)` tuples `curves` already produces -- so a key set indexes straight into the layer
partition with nothing to translate twice.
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
    "REDUCE_POSITION",
    "REDUCE_ROTATION",
    "REDUCE_WEIGHT",
    "reduce_options",
    "curve_from_wire",
    "bake_keys",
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


# --------------------------------------------------------------------------------------
# The reduced key set (`ADD-3`)
# --------------------------------------------------------------------------------------

#: `ReduceOptions::default()`, the house tolerance: 1 mm of root translation, 1 mrad of bone
#: rotation, and 1/1000 of a weight's 0..1 range. Mirrored rather than chosen here -- the
#: tolerance a reduction is measured against is `mocap-core`'s constant, and the Rust default is
#: documented as what an animator gets when nothing asks for anything else.
REDUCE_POSITION = 1e-3
REDUCE_ROTATION = 1e-3
REDUCE_WEIGHT = 1e-3


def reduce_options(
    position: float = REDUCE_POSITION,
    rotation: float = REDUCE_ROTATION,
    weight: float = REDUCE_WEIGHT,
) -> dict:
    """`protocol::ReduceOptions`: the per-kind tolerance a `Command::Bake` asks for.

    A curve may drop a frame the player reconstructs this closely, and *the player* is the
    definition the daemon measures against (lerp for positions and weights, slerp for
    rotations), which is why these are tolerances in metres/radians/weight rather than a key
    count or a percentage: an animator's constraint is "no visible change", not "fewer keys".
    """
    return {
        "position": float(position),
        "rotation": float(rotation),
        "weight": float(weight),
    }


def curve_from_wire(value) -> tuple:
    """One `Curve` off the wire as this module's `(kind, key)` tuple.

    `Curve` is an externally tagged Rust enum, so `Curve::Root` arrives as the bare string
    ``"Root"`` and the rest as one-entry maps: ``{"Bone": 3}``, ``{"Face": 17}``,
    ``{"Channel": "squash"}``. `Curve::Face` becomes this module's `WEIGHT`, the same rename
    `curves` uses so the face *layer* and a face *weight* cannot be confused.

    Raises `ValueError` for anything else, which is the honest answer: an unknown curve kind is
    a curve this addon cannot place in a layer or key, so reading it as "no entry" would key it
    densely while reporting a reduction.
    """
    if value == "Root":
        return (ROOT,)
    if isinstance(value, dict) and len(value) == 1:
        name, key = next(iter(value.items()))
        if name == "Bone":
            return (BONE, int(key))
        if name == "Face":
            return (WEIGHT, int(key))
        if name == "Channel":
            return (CHANNEL, str(key))
    raise ValueError(f"not a Curve: {value!r}")


def bake_keys(payload) -> dict[tuple, frozenset]:
    """Decode `Event::BakeKeys`' payload into ``{curve: {frame_index, ...}}``.

    The frames are the take's own `frame_index` values -- the numbering `PoseFrame` carries --
    so the writer can test an arriving frame against them without knowing how many frames it
    will be sent or which of them the daemon dropped. A set, not a list, because that is the
    only question asked of it: *is this frame a key for this curve*.

    `keys` is a list of `(Curve, [frame, ...])` pairs, which is serde's encoding of a Rust
    `Vec<(Curve, Vec<u64>)>`: a two-element array per entry, not a map, because `Curve` is not a
    string and CBOR map keys here would have to be.
    """
    out: dict[tuple, frozenset] = {}
    for entry in payload.get("keys") or ():
        curve, frames = entry[0], entry[1]
        out[curve_from_wire(curve)] = frozenset(int(f) for f in frames)
    return out
