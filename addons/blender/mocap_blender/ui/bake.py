"""Writing a bake into Blender: one Action per layer, each on its own NLA track.

What a bake writes
------------------
A `BakeWriter` is handed one `PoseFrame` per arriving `Event::Pose`, *after* the pose applier
has written that frame's values onto the scene, and it inserts a keyframe per curve on the
Blender frame the take's `frame_index` maps to. It reads the values back off bpy rather than
converting them a second time, so there is still exactly one home for the Y-up/Z-up and unit
conversion (`convert`), as the SPEC requires.

Per frame it keys:

* the root bone's `location` (3 f-curves) and one `rotation_quaternion` per joint (4 each),
* the mapped ARKit/Faceit shape keys' `value` on the face mesh's shape-key datablock,
* every deformation channel the frame carries, on a shape key of the same name where the
  character has one and on a `mocap_<name>` custom property of the armature otherwise,
* and, unless switched off, the frame's confidence.

The layer representation, and why
---------------------------------
One **Action per layer**, named `<base>-<layer>`, each pushed onto its own **NLA track**
`mocap:<layer>` in `Layer::ALL` order. Blender has no other construct that lets an animator
mute, replace or reorder one layer without touching the others, which is the whole point of
`Clip::layers` being a partition; and because it *is* a partition, the tracks compose back to
the dense pose exactly -- an NLA strip in `REPLACE` blending only replaces the channels its
Action animates, so no two mocap tracks ever contend for one channel.

The `face` and `deformation` layers each animate two datablocks (the armature, for the jaw and
eye bones, and the mesh's `Key`, for shape-key weights). That is not two layers: a Blender 4.4+
slotted Action holds one slot per animated datablock, so the layer stays one Action with one
slot per ID, and each ID's own NLA stack gets a `mocap:<layer>` track pointing at it. The
slotted API is the only one available from the pinned Blender 5.2.2 on -- `Action.fcurves` no
longer exists there -- so there is no legacy path to keep.

Confidence is deliberately *not* one of the four layers: `Clip::curves` has no confidence curve,
and putting it in `body` would make this writer's partition differ from `mocap-retarget`'s. It
gets a fifth Action and a fifth track, `mocap:confidence`.

What this does not do
---------------------
It does not reduce. `mocap-retarget`'s `reduce` owns that algorithm and is a fixed point; the
protocol's `Command::Bake` answers with a dense `Event::Pose` stream and carries no reduced key
set, so the writer keys every frame it is given and `addons/blender/SPEC.md` records the
protocol field that would change that. `step` decimates in the Blender sense -- fewer keys, same
timing -- which is a decimation, not a reduction.

Where the layer of a bone comes from
------------------------------------
From the daemon: `groups` is the session rig's `JointGroup` per joint index as
`Command::DescribeRig` described it (`ADD-8`), passed in by the Bake operator out of
`runtime.groups`. The writer holds no rig of its own, and an empty `groups` -- a daemon that
cannot describe its rig -- keys every bone into `body` rather than inventing a split.
"""

from __future__ import annotations

import bpy

from .. import clip, faceit

__all__ = [
    "TRACK_PREFIX",
    "CONFIDENCE_LAYER",
    "CONFIDENCE_PROP",
    "CHANNEL_PREFIX",
    "resolve_channel",
    "apply_channels",
    "BakeWriter",
]

#: Every NLA track this writer creates is named `mocap:<layer>`.
TRACK_PREFIX = "mocap:"

#: The fifth Action/track: confidence, which is not one of `Clip::layers`' four.
CONFIDENCE_LAYER = "confidence"

#: Custom property carrying confidence, on the armature object and on each pose bone.
CONFIDENCE_PROP = "mocap_confidence"

#: Prefix for the custom property a deformation channel lands on when no shape key matches.
CHANNEL_PREFIX = "mocap_"

_ID_OBJECT = "OBJECT"
_ID_KEY = "KEY"


def _shape_keys(face_mesh):
    """The `Key` datablock of `face_mesh`, or `None`."""
    return getattr(getattr(face_mesh, "data", None), "shape_keys", None)


def resolve_channel(face_mesh, name: str) -> tuple[str, str]:
    """Where deformation channel `name` is written.

    ``("key", <shape key name>)`` when the character carries a shape key of that name -- the
    SPEC's "deformation shapes" -- and ``("prop", "mocap_<name>")`` otherwise, a custom property
    on the armature that a driver or a Rigify control can pick up. Mapping a channel onto *bone
    scale* needs the channel declaration that character setup does not collect yet (`ADD-2`),
    so that target is not offered here rather than being guessed at.
    """
    keys = _shape_keys(face_mesh)
    if keys is not None and name in keys.key_blocks:
        return ("key", name)
    return ("prop", CHANNEL_PREFIX + name)


def apply_channels(armature, face_mesh, channels) -> None:
    """Write a frame's deformation channels to wherever `resolve_channel` sends them."""
    if not channels:
        return
    keys = _shape_keys(face_mesh)
    for name, value in channels.items():
        kind, target = resolve_channel(face_mesh, name)
        if kind == "key" and keys is not None:
            keys.key_blocks[target].value = float(value)
        elif kind == "prop" and armature is not None:
            armature[target] = float(value)


class _LayerAction:
    """One layer's Action: a slot and a channelbag per animated datablock, with its f-curves."""

    def __init__(self, name: str) -> None:
        self.action = bpy.data.actions.new(name)
        self._strip = self.action.layers.new("Layer").strips.new(type="KEYFRAME")
        #: `id_type` -> `(slot, channelbag)`.
        self._bags: dict[str, tuple] = {}
        #: `(id_type, data_path, index)` -> f-curve.
        self._curves: dict[tuple, object] = {}
        self.keyframes = 0

    def bags(self):
        return self._bags.items()

    def _bag(self, id_type: str, owner_name: str):
        bag = self._bags.get(id_type)
        if bag is None:
            slot = self.action.slots.new(id_type, owner_name)
            bag = (slot, self._strip.channelbag(slot, ensure=True))
            self._bags[id_type] = bag
        return bag[1]

    def key(
        self,
        id_type: str,
        owner_name: str,
        data_path: str,
        index: int,
        frame: float,
        value: float,
        interpolation: str,
    ) -> None:
        handle = (id_type, data_path, index)
        curve = self._curves.get(handle)
        if curve is None:
            curve = self._bag(id_type, owner_name).fcurves.new(data_path, index=index)
            self._curves[handle] = curve
        point = curve.keyframe_points.insert(frame, float(value))
        point.interpolation = interpolation
        self.keyframes += 1


class BakeWriter:
    """Accumulates keyframes for one bake and, on `finish`, hands them to the NLA.

    Parameters mirror the Bake panel: `start` and `end` (exclusive; 0 means "to the end") select
    which of the take's `frame_index` values are baked, `step` keeps every `step`-th of those,
    and `interpolation` is set on every key inserted. A kept frame lands on Blender frame
    ``frame_offset + frame_index - start``, so `step` thins the keys without changing the timing
    -- Blender's own meaning for a bake step.
    """

    def __init__(
        self,
        armature,
        face_mesh=None,
        *,
        name: str = "mocap",
        start: int = 0,
        end: int = 0,
        step: int = 1,
        interpolation: str = "BEZIER",
        confidence: bool = True,
        frame_offset: int = 1,
        bones=None,
        groups=(),
    ) -> None:
        self.armature = armature
        self.face_mesh = face_mesh
        self.name = name
        self.start = max(0, int(start))
        self.end = int(end)
        self.step = max(1, int(step))
        self.interpolation = interpolation
        self.confidence = bool(confidence)
        self.frame_offset = int(frame_offset)
        #: Pose-bone name per joint index, from the character setup's bone map, or `None` to
        #: zip onto pose bones by index. The applier is given the same map, so the keys land on
        #: the bones the poses were written to whichever way it is resolved. Which bones *should*
        #: be keyed on a Rigify rig is still `ADD-6`'s question.
        self.bone_names = tuple(bones) if bones is not None else None
        #: `JointGroup` per joint index, as the daemon described the session's rig
        #: (`runtime.groups`, `ADD-8`). Empty means no rig was described -- a daemon that does
        #: not advertise `describe_rig` -- and then every bone keys into `body`, which is what
        #: `clip.layer_of` answers for a joint whose group is unknown.
        self.groups = tuple(groups)
        #: Layer name -> Action, for the layers that turned out to carry a curve.
        self.actions: dict[str, object] = {}
        #: Frames offered, frames kept, and the Blender frames the kept ones landed on.
        self.offered = 0
        self.frames = 0
        self.first_frame: int | None = None
        self.last_frame: int | None = None
        self.finished = False
        self._layers: dict[str, _LayerAction] = {}
        self._shape_map = None
        self._shape_names: tuple[str, ...] = ()

    # -- frame selection ---------------------------------------------------------------

    def keeps(self, frame_index: int) -> bool:
        """Whether the take's `frame_index` is inside the range and on the step."""
        if frame_index < self.start:
            return False
        if self.end and frame_index >= self.end:
            return False
        return (frame_index - self.start) % self.step == 0

    def frame_of(self, frame_index: int) -> int:
        """The Blender frame `frame_index` is keyed on."""
        return self.frame_offset + frame_index - self.start

    # -- writing -----------------------------------------------------------------------

    def _layer(self, layer: str) -> _LayerAction:
        action = self._layers.get(layer)
        if action is None:
            action = _LayerAction(f"{self.name}-{layer}")
            self._layers[layer] = action
            self.actions[layer] = action.action
        return action

    def _mapping(self, keys):
        """The ARKit/Faceit shape-key mapping, recomputed only when the key names change."""
        names = tuple(keys.key_blocks.keys())
        if names != self._shape_names:
            self._shape_names = names
            self._shape_map = faceit.map_shape_keys(list(names))
        return self._shape_map

    def key(self, pose_frame) -> bool:
        """Key one arriving frame; `False` when the range or step excludes it."""
        if self.finished or self.armature is None or not pose_frame:
            return False
        index = int(pose_frame.get("frame_index", self.offered))
        self.offered += 1
        if not self.keeps(index):
            return False
        frame = self.frame_of(index)
        self.frames += 1
        self.first_frame = frame if self.first_frame is None else min(self.first_frame, frame)
        self.last_frame = frame if self.last_frame is None else max(self.last_frame, frame)

        pose = pose_frame.get("pose") or {}
        self._key_bones(pose, frame)
        self._key_face(pose, frame)
        self._key_channels(pose, frame)
        if self.confidence:
            self._key_confidence(pose_frame, frame)
        return True

    def bone(self, index: int):
        """The pose bone joint `index` drives, or `None` where the rig has none.

        Without a bone map this is the pose bone at that index -- the applier's own index zip --
        and with one it is the bone the map names, looked up by name.
        """
        bones = self.armature.pose.bones
        if self.bone_names is None:
            return bones[index] if 0 <= index < len(bones) else None
        if not 0 <= index < len(self.bone_names):
            return None
        name = self.bone_names[index]
        return bones.get(name) if name else None

    def _key_bones(self, pose, frame: int) -> None:
        """`Curve::Root` and every `Curve::Bone`, read back off the pose the applier wrote."""
        owner = self.armature.name
        root = self.bone(0)
        if root is not None:
            path = f'pose.bones["{root.name}"].location'
            layer = self._layer(clip.layer_of((clip.ROOT,)))
            for axis in range(3):
                layer.key(
                    _ID_OBJECT, owner, path, axis, frame,
                    root.location[axis], self.interpolation,
                )
        rotations = pose.get("rotations") or ()
        for index in range(len(rotations)):
            bone = self.bone(index)
            if bone is None:
                continue
            layer = self._layer(clip.layer_of((clip.BONE, index), self.groups))
            path = f'pose.bones["{bone.name}"].rotation_quaternion'
            for axis in range(4):
                layer.key(
                    _ID_OBJECT, owner, path, axis, frame,
                    bone.rotation_quaternion[axis], self.interpolation,
                )

    def _key_face(self, pose, frame: int) -> None:
        """Every `Curve::Face`: one shape-key weight per mapped ARKit-52 name."""
        weights = pose.get("face") or ()
        keys = _shape_keys(self.face_mesh)
        if keys is None or not weights:
            return
        layer = self._layer(clip.FACE)
        for index, key_name in enumerate(self._mapping(keys).by_index):
            if key_name is None or index >= len(weights):
                continue
            layer.key(
                _ID_KEY, keys.name, f'key_blocks["{key_name}"].value', 0, frame,
                keys.key_blocks[key_name].value, self.interpolation,
            )

    def _key_channels(self, pose, frame: int) -> None:
        """Every `Curve::Channel`, on the target `resolve_channel` picked."""
        channels = pose.get("channels") or {}
        if not channels:
            return
        keys = _shape_keys(self.face_mesh)
        layer = self._layer(clip.DEFORMATION)
        for name in sorted(channels):
            kind, target = resolve_channel(self.face_mesh, name)
            if kind == "key" and keys is not None:
                layer.key(
                    _ID_KEY, keys.name, f'key_blocks["{target}"].value', 0, frame,
                    keys.key_blocks[target].value, self.interpolation,
                )
            elif kind == "prop":
                layer.key(
                    _ID_OBJECT, self.armature.name, f'["{target}"]', 0, frame,
                    self.armature.get(target, 0.0), self.interpolation,
                )

    def _key_confidence(self, pose_frame, frame: int) -> None:
        """The confidence channel: the frame's worst joint, plus one curve per joint.

        `PoseFrame.confidence` is per-joint and an empty list means "all 1", so an empty list
        keys nothing -- a flat 1.0 curve would claim a measurement the daemon did not make.
        """
        values = pose_frame.get("confidence") or ()
        if not values:
            return
        layer = self._layer(CONFIDENCE_LAYER)
        self.armature[CONFIDENCE_PROP] = float(min(values))
        layer.key(
            _ID_OBJECT, self.armature.name, f'["{CONFIDENCE_PROP}"]', 0, frame,
            self.armature[CONFIDENCE_PROP], self.interpolation,
        )
        for index in range(len(values)):
            bone = self.bone(index)
            if bone is None:
                continue
            bone[CONFIDENCE_PROP] = float(values[index])
            layer.key(
                _ID_OBJECT, self.armature.name,
                f'pose.bones["{bone.name}"]["{CONFIDENCE_PROP}"]', 0, frame,
                bone[CONFIDENCE_PROP], self.interpolation,
            )

    # -- handing over ------------------------------------------------------------------

    def _owner(self, id_type: str):
        return self.armature if id_type == _ID_OBJECT else _shape_keys(self.face_mesh)

    def finish(self) -> None:
        """Push every layer's Action onto its own NLA track, on each datablock it animates."""
        if self.finished:
            return
        self.finished = True
        start = 1 if self.first_frame is None else self.first_frame
        order = list(clip.LAYERS) + [CONFIDENCE_LAYER]
        touched = []
        for name in order:
            layer = self._layers.get(name)
            if layer is None:
                continue
            for id_type, (slot, _bag) in layer.bags():
                owner = self._owner(id_type)
                if owner is None:
                    continue
                owner.animation_data_create()
                track = owner.animation_data.nla_tracks.new()
                track.name = TRACK_PREFIX + name
                strip = track.strips.new(layer.action.name, start, layer.action)
                strip.action_slot = slot
                strip.blend_type = "REPLACE"
                if owner not in touched:
                    touched.append(owner)
        # The NLA stack is the result; leaving an active Action assigned would stack on top of it.
        for owner in touched:
            owner.animation_data.action = None

    @property
    def keyframes(self) -> int:
        """Keys inserted over every layer: what the writer actually emitted."""
        return sum(layer.keyframes for layer in self._layers.values())

    def summary(self) -> str:
        """One line for the Bake panel."""
        if not self._layers:
            return "nothing baked"
        parts = ", ".join(
            f"{name} {self._layers[name].keyframes}"
            for name in list(clip.LAYERS) + [CONFIDENCE_LAYER]
            if name in self._layers
        )
        span = f"{self.first_frame}-{self.last_frame}" if self.frames else "-"
        return f"{self.frames} frame(s) on {span}, {self.keyframes} keys ({parts})"
