"""The debug overlays: what the Debug panel's toggles draw in the viewport (`ADD-2`).

Two of the three toggles draw, one cannot, and the difference is a measurement rather than an
opinion:

* **Fused skeleton** -- the Perception Stream's own fused joints, `Event::Frame`'s
  `subjects[].body.joints`, as points in the session's world frame. `runtime.frame` holds the
  last one (nothing else reads it) and `fused_points` converts it through `convert`, so the
  Y-up/Z-up and unit conversion still has exactly one home.
* **Confidence** -- the last pose frame's per-joint `confidence`, as a colour on the head of
  each driven bone. The bones come from `properties.bone_names`, the same answer the applier
  and the bake writer use, so the overlay cannot disagree with them about which bone a joint is.
* **Physical Body** -- *nothing*. No protocol stream carries the simulated body: `StreamKind`
  is `Frames`, `Poses`, `Engine` and `Governor`, and `BodyState` appears nowhere in
  `crates/mocap-core/src/protocol.rs`. The toggle stays, because the SPEC's feature table has
  it, and the Debug panel says the reason instead of leaving a control that quietly does
  nothing. Drawing the solved character and calling it the Physical Body would be the invention
  this refuses.

Why points and not lines
------------------------
A skeleton is drawn as segments only if something says which joint is whose parent, and nothing
the addon receives does: `RigDescription` carries names and groups (`ADD-8`), a perception
observation carries a `skeleton_id` whose topology lives in `mocap_core::topology`, and the
addon mirrors neither. Points are what the data supports. The confidence overlay has the
armature's own hierarchy available and still draws points, so that the two overlays are read
the same way.

What is testable here, and what is not
--------------------------------------
Measured on the Blender this addon is pinned to (5.2.3 LTS, `blender -b`):

* `bpy.types.SpaceView3D.draw_handler_add` and `draw_handler_remove` **work** with no window,
  so which handlers a toggle installs is asserted in `tests/test_headless_ui.py` against the
  real `SpaceView3D`, not against a stand-in;
* `gpu.shader.from_builtin` and `gpu_extras.batch.batch_for_shader` **work after `gpu.init()`**,
  so the shader compiles and the batch is built in the headless session too. The addon never
  calls `gpu.init()` itself -- in a Blender with a window the module is already initialised --
  so that call is the test's;
* `GPUBatch.draw` is where it stops: a draw needs a region and a view matrix, which `-b` has
  neither of. That one call is the uncovered part, and it is one call.

The geometry is therefore separated from the drawing on purpose: `fused_points`,
`confidence_colour` and `point_geometry` are plain Python over plain data and are asserted in
`tests/test_overlay.py` outside Blender entirely.
"""

from __future__ import annotations

import bpy

from .. import convert, protocol
from ..runtime import runtime
from . import properties

__all__ = [
    "CONFIDENCE",
    "FUSED",
    "PHYSICAL",
    "KINDS",
    "POINT_SIZE",
    "LOW_CONFIDENCE",
    "HIGH_CONFIDENCE",
    "FUSED_COLOUR",
    "confidence_colour",
    "fused_points",
    "point_geometry",
    "batch_for",
    "enabled",
    "sync",
    "unregister_all",
    "request_streams",
    "OVERLAY_STREAMS",
    "status_lines",
]

#: The overlay kinds, as the toggle each one follows is spelled on `MocapSettings`.
CONFIDENCE = "show_confidence"
FUSED = "show_fused_skeleton"
#: Drawn by nothing; see the module docstring. Listed so the panel can name it.
PHYSICAL = "show_physical_body"

#: The two overlays that draw, in draw order.
KINDS = (FUSED, CONFIDENCE)

#: Point size in pixels. One size for both overlays: these are diagnostics, and a size that
#: differed per overlay would read as a difference in the data.
POINT_SIZE = 6.0

#: The confidence ramp's ends, RGBA. Confidence is `[0, 1]` by `mocap-core`'s own validation,
#: so the ramp is linear between them with no curve to tune.
LOW_CONFIDENCE = (0.9, 0.1, 0.1, 1.0)
HIGH_CONFIDENCE = (0.1, 0.9, 0.2, 1.0)

#: The fused joints' colour. Flat rather than ramped by the joint's own confidence: a
#: perception measurement's confidence is not the solved pose's, and one overlay showing two
#: different confidences in one colour scheme would be unreadable.
FUSED_COLOUR = (0.2, 0.6, 1.0, 1.0)

#: `SpaceView3D` draw handlers currently installed, by kind. The one place that knows whether
#: an overlay is on, so `sync` is idempotent and `unregister_all` can leave nothing behind.
HANDLERS: dict = {}


# -- geometry, which needs no GPU and no Blender ---------------------------------------


def confidence_colour(value: float) -> tuple[float, float, float, float]:
    """`LOW_CONFIDENCE` at 0, `HIGH_CONFIDENCE` at 1, linear between, clamped outside.

    Written as ``low * (1 - t) + high * t`` rather than ``low + (high - low) * t`` so that the
    ends are *exactly* the declared colours: the second spelling leaves 0.09999999999999998 at
    `t = 1`, and a ramp whose endpoints are nearly its colours is a ramp nobody can assert.
    """
    t = min(1.0, max(0.0, float(value)))
    return tuple(
        low * (1.0 - t) + high * t for low, high in zip(LOW_CONFIDENCE, HIGH_CONFIDENCE)
    )  # type: ignore[return-value]


def fused_points(frame, unit_scale: float = 1.0) -> tuple[list, int]:
    """`(points, skipped)` for one `Event::Frame` body: the fused joints, in Blender axes.

    `frame` is the event's own payload (`{"session": .., "frame": Frame}`) or the `Frame`
    itself, both of which arrive as plain dicts. A joint with no `position` is not a
    measurement and is left out.

    `skipped` counts the **image-space** body observations, which are `[u, v, depth]` in a
    camera's pixels (`Space::Image`) and so are not viewport geometry at all. They are counted
    rather than projected: projecting one needs the camera's intrinsics and the addon estimates
    nothing about cameras (`calibration`). The Debug panel reports the count, so an overlay
    that draws nothing because every observation was 2D says so.
    """
    body = frame or {}
    if "frame" in body and isinstance(body.get("frame"), dict):
        body = body["frame"]
    points = []
    skipped = 0
    for subject in body.get("subjects") or ():
        observation = (subject or {}).get("body")
        if not observation:
            continue
        # `Space` is externally tagged: `"world"` is the unit variant, `{"image": {...}}` is not.
        if observation.get("space", "world") != "world":
            skipped += 1
            continue
        for joint in observation.get("joints") or ():
            position = (joint or {}).get("position")
            if position is None or len(position) != 3:
                continue
            points.append(convert.position_to_blender(tuple(position), unit_scale))
    return points, skipped


def point_geometry(positions, colours) -> dict:
    """The attribute dict `batch_for_shader` wants, with one colour per point.

    Separated from `batch_for` so the whole geometry path is assertable with no GPU: this is
    the last step before the shader.
    """
    return {"pos": list(positions), "color": list(colours)}


# -- the geometry each overlay draws, read off the scene -------------------------------


def confidence_geometry(settings) -> tuple[list, list]:
    """Driven bone heads in world space, coloured by the last frame's per-joint confidence.

    Empty when no confidence has arrived: `PoseFrame.confidence` empty means "all 1" to the
    daemon, and drawing every joint green for it would claim a measurement nobody made.
    """
    armature = settings.target_armature if settings is not None else None
    confidence = runtime.confidence
    if armature is None or armature.type != "ARMATURE" or not confidence:
        return [], []
    names = properties.bone_names(settings)
    bones = armature.pose.bones
    matrix = armature.matrix_world
    positions = []
    colours = []
    for index, value in enumerate(confidence):
        if names is None:
            bone = bones[index] if 0 <= index < len(bones) else None
        else:
            name = names[index] if 0 <= index < len(names) else ""
            bone = bones.get(name) if name else None
        if bone is None:
            continue
        positions.append(tuple(matrix @ bone.head))
        colours.append(confidence_colour(value))
    return positions, colours


def fused_geometry(settings) -> tuple[list, list]:
    """The last `Event::Frame`'s fused joints, in the scene's own units."""
    scene = bpy.context.scene
    unit_scale = scene.unit_settings.scale_length if scene is not None else 1.0
    points, _skipped = fused_points(runtime.frame, unit_scale)
    return points, [FUSED_COLOUR] * len(points)


#: Kind -> the function that answers "what would you draw now".
GEOMETRY = {CONFIDENCE: confidence_geometry, FUSED: fused_geometry}


# -- the GPU half ----------------------------------------------------------------------


def batch_for(positions, colours):
    """Compile the flat-colour shader and build a POINTS batch; `None` for no points.

    `gpu` is imported here and not at module level: a draw handler can be installed with no GPU
    (measured), and the addon must register in a Blender that has not initialised one.
    """
    if not positions:
        return None, None
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("FLAT_COLOR")
    return shader, batch_for_shader(shader, "POINTS", point_geometry(positions, colours))


def draw(kind: str) -> None:
    """The draw handler's body. Everything but the final `batch.draw` is covered."""
    scene = getattr(bpy.context, "scene", None)
    settings = getattr(scene, "mocap", None) if scene is not None else None
    if settings is None or not getattr(settings, kind, False):
        return
    positions, colours = GEOMETRY[kind](settings)
    shader, batch = batch_for(positions, colours)
    if shader is None or batch is None:
        return
    import gpu

    gpu.state.point_size_set(POINT_SIZE)
    gpu.state.blend_set("ALPHA")
    shader.bind()
    batch.draw(shader)


# -- the handlers ----------------------------------------------------------------------


def enabled(kind: str) -> bool:
    return kind in HANDLERS


def enable(kind: str) -> None:
    """Install `kind`'s draw handler, once. `POST_VIEW`, because these are world-space points."""
    if kind in HANDLERS:
        return
    HANDLERS[kind] = bpy.types.SpaceView3D.draw_handler_add(
        draw, (kind,), "WINDOW", "POST_VIEW"
    )


def disable(kind: str) -> None:
    handler = HANDLERS.pop(kind, None)
    if handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")


def sync(settings) -> None:
    """Make the installed handlers match the toggles. Idempotent, and safe with no settings.

    Called from the toggles' own `update`, which is the only thing that calls it: a toggle saved
    **on** in a .blend installs no handler until it is touched, because nothing syncs on file
    load. That gap is stated rather than papered over with a `bpy.app.handlers.load_post`
    handler, which would need a file load inside the headless session to be asserted at all --
    and a session that reloads the file loses the scene it built.
    """
    for kind in KINDS:
        if settings is not None and getattr(settings, kind, False):
            enable(kind)
        else:
            disable(kind)


#: The streams the fused-skeleton overlay needs, as one `Subscribe`. `Poses` is in the list
#: because `Subscribe` **replaces** the connection's subscription rather than adding to it
#: (`Session::subscribe` drops the previous `Subscriber`), so asking for `Frames` alone would
#: stop the poses the applier draws the character from. `Engine` and `Governor` are left out:
#: the governor's indicators arrive on their own stream only in Live, and this overlay is not
#: the place to decide that.
OVERLAY_STREAMS = (protocol.StreamKind.POSES, protocol.StreamKind.FRAMES)


def request_streams() -> int | None:
    """Ask the session for the Perception Stream as well, so the overlay has something to draw.

    Returns the request id, or `None` when there is no session to ask -- which is not a failure:
    the toggle is a scene setting and may be on before anything is connected. Nothing is
    *unsubscribed* when the overlay is switched off, because the only way back is a `Subscribe`
    naming the other streams, and a toggle that could cost the pose stream is worse than one
    extra stream nobody draws.
    """
    return runtime.subscribe(OVERLAY_STREAMS)


def unregister_all() -> None:
    """Remove every handler: `unregister()` must not leave one pointing at dead code."""
    for kind in list(HANDLERS):
        disable(kind)


def status_lines(settings) -> list:
    """What the Debug panel says about the overlays: what is drawn, and what is not.

    A report, not a judgement: how many points each overlay has, how many observations could
    not be drawn and why, and that the Physical Body has no stream behind it.
    """
    lines = []
    if settings is None:
        return lines
    if settings.show_fused_skeleton:
        # Counted here and not in a `draw`'s own arithmetic: the panel reports, and the count
        # is the same function the overlay draws from.
        points, skipped = fused_points(runtime.frame)
        if runtime.frame is None:
            lines.append("fused skeleton: no perception frame has arrived")
        else:
            lines.append(f"fused skeleton: {len(points)} fused joint(s)")
        if skipped:
            lines.append(f"{skipped} image-space observation(s) cannot be drawn in the viewport")
    if settings.show_confidence and not runtime.confidence:
        lines.append("confidence: no pose frame has carried one")
    if settings.show_physical_body:
        lines.append("the Physical Body is not on the wire: no stream carries it")
    return lines
