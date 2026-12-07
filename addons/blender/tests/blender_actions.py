"""Reading an Action back: what a bake left in Blender, per `(id_type, data_path)` curve.

Imported by both Blender sessions in `test_headless_blender.py` -- the mock-daemon one and the
real-daemon one -- which run inside `blender -b` and put this directory on `sys.path`. It takes
Blender datablocks as arguments and imports nothing, `bpy` included, so it is importable (and
readable) outside Blender too; only the objects passed in are Blender's.

The traversal is slotted-Action shaped: one layer, one strip, a channelbag per slot, which is
how a bake that animates an armature *and* a shape-key datablock keeps both in one Action.
"""

from __future__ import annotations

__all__ = ["action_curves", "only", "values_at"]


def action_curves(action) -> dict:
    """`(id_type, data_path)` -> its f-curves, over every slot of a slotted Action."""
    out: dict = {}
    strip = action.layers[0].strips[0]
    for slot in action.slots:
        bag = strip.channelbag(slot)
        if bag is None:
            continue
        for fcurve in bag.fcurves:
            out.setdefault((slot.target_id_type, fcurve.data_path), []).append(fcurve)
    return out


def only(curves, handle, index: int = 0):
    """The one f-curve for `handle` at array index `index`."""
    for fcurve in curves[handle]:
        if fcurve.array_index == index:
            return fcurve
    raise AssertionError(f"no f-curve {handle} index {index}")


def values_at(fcurve, want_frames) -> list:
    """Assert the exact frames `fcurve` is keyed on, and return the values it carries there."""
    got = [round(point.co[0], 3) for point in fcurve.keyframe_points]
    assert got == [float(f) for f in want_frames], f"{fcurve.data_path}: {got}"
    return [point.co[1] for point in fcurve.keyframe_points]
