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
  every deformation channel to `deformation`. A bone index past the end of the rig reads as
  `body`, which is Rust's `_ => Layer::Body` for `None`.
* `CANONICAL_JOINTS` is the `[[bone]]` list of `crates/mocap-rig/data/canonical_rig.toml`, in
  file order -- which is the topology order `PoseFrame.pose.rotations` is indexed by.

Why the joint groups are mirrored rather than asked for
-------------------------------------------------------
Nothing in the protocol describes the session's rig: no command returns the joint names or their
groups, so a client that needs the grouping has to know it. `tests/test_clip.py` compares this
copy with `canonical_rig.toml` bone by bone so the two cannot drift silently, and
`addons/blender/SPEC.md` records the protocol field that would make the copy unnecessary.
"""

from __future__ import annotations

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
    "CANONICAL_SKELETON",
    "CANONICAL_JOINTS",
    "CANONICAL_GROUPS",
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

#: `skeleton_id` of the Canonical Rig: 55 joints.
CANONICAL_SKELETON = "canonical55"

#: `(name, group)` per joint, from `crates/mocap-rig/data/canonical_rig.toml` in file order.
CANONICAL_JOINTS: tuple[tuple[str, str], ...] = (
    ("pelvis", "torso"),
    ("spine", "torso"),
    ("chest", "torso"),
    ("upper_chest", "torso"),
    ("neck", "head"),
    ("head", "head"),
    ("jaw", "face"),
    ("eye_l", "face"),
    ("eye_r", "face"),
    ("clavicle_l", "arm"),
    ("upper_arm_l", "arm"),
    ("forearm_l", "arm"),
    ("hand_l", "hand"),
    ("thumb_1_l", "finger"),
    ("thumb_2_l", "finger"),
    ("thumb_3_l", "finger"),
    ("index_1_l", "finger"),
    ("index_2_l", "finger"),
    ("index_3_l", "finger"),
    ("middle_1_l", "finger"),
    ("middle_2_l", "finger"),
    ("middle_3_l", "finger"),
    ("ring_1_l", "finger"),
    ("ring_2_l", "finger"),
    ("ring_3_l", "finger"),
    ("pinky_1_l", "finger"),
    ("pinky_2_l", "finger"),
    ("pinky_3_l", "finger"),
    ("clavicle_r", "arm"),
    ("upper_arm_r", "arm"),
    ("forearm_r", "arm"),
    ("hand_r", "hand"),
    ("thumb_1_r", "finger"),
    ("thumb_2_r", "finger"),
    ("thumb_3_r", "finger"),
    ("index_1_r", "finger"),
    ("index_2_r", "finger"),
    ("index_3_r", "finger"),
    ("middle_1_r", "finger"),
    ("middle_2_r", "finger"),
    ("middle_3_r", "finger"),
    ("ring_1_r", "finger"),
    ("ring_2_r", "finger"),
    ("ring_3_r", "finger"),
    ("pinky_1_r", "finger"),
    ("pinky_2_r", "finger"),
    ("pinky_3_r", "finger"),
    ("thigh_l", "leg"),
    ("shin_l", "leg"),
    ("foot_l", "foot"),
    ("toe_l", "foot"),
    ("thigh_r", "leg"),
    ("shin_r", "leg"),
    ("foot_r", "foot"),
    ("toe_r", "foot"),
)

#: The group per joint index, which is all `layer_of` needs.
CANONICAL_GROUPS: tuple[str, ...] = tuple(group for _, group in CANONICAL_JOINTS)

#: `Group::Hand | Group::Finger -> Layer::Hands`.
_HAND_GROUPS = frozenset({"hand", "finger"})
#: `Group::Face -> Layer::Face`.
_FACE_GROUPS = frozenset({"face"})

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


def layer_of(curve: tuple, groups=CANONICAL_GROUPS) -> str:
    """`clip::layer_of`: total, and the same for every clip on a given rig."""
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
    groups=CANONICAL_GROUPS,
) -> dict[str, list[tuple]]:
    """`Clip::layers`: every curve placed in exactly one layer, every layer present."""
    out: dict[str, list[tuple]] = {name: [] for name in LAYERS}
    for curve in curves(joints, face_len, channel_names):
        out[layer_of(curve, groups)].append(curve)
    return out


def components(curve: tuple) -> int:
    """How many Blender f-curves `curve` becomes: 3 for the root, 4 for a rotation, else 1."""
    return _COMPONENTS[curve[0]]
