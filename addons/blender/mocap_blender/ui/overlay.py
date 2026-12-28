"""The debug overlays: what the Debug panel's toggles draw in the viewport (`ADD-2`).

All three toggles draw, and each from a stream of its own:

* **Fused skeleton** -- the Perception Stream's own fused joints, `Event::Frame`'s
  `subjects[].body.joints`, as points in the session's world frame. `runtime.frame` holds the
  last one (nothing else reads it) and `fused_points` converts it through `convert`, so the
  Y-up/Z-up and unit conversion still has exactly one home.
* **Confidence** -- the last pose frame's per-joint `confidence`, as a colour on the head of
  each driven bone. The bones come from `properties.bone_names`, the same answer the applier
  and the bake writer use, so the overlay cannot disagree with them about which bone a joint is.
* **Physical Body** -- the body the session's physics alignment simulates, as a wireframe of
  its collision shapes: `Event::Body` on `StreamKind::Body`, which the daemon sends since the
  stream exists (`body_stream`). It used to draw nothing, because nothing carried a body; what
  it draws now is the daemon's own body and not the solved character relabelled, which is the
  invention the empty overlay was refusing. **The body exists only while alignment refines a
  reference** (`DEC-41`), so a session that does not align has none: the daemon refuses the
  subscription and the Debug panel shows its words.

Why points for two and lines for the third
------------------------------------------
A skeleton is drawn as segments only if something says which joint is whose parent, and nothing
the addon receives does: `RigDescription` carries names and groups (`ADD-8`), a perception
observation carries a `skeleton_id` whose topology lives in `mocap_core::topology`, and the
addon mirrors neither. Points are what the data supports. The confidence overlay has the
armature's own hierarchy available and still draws points, so that the two overlays are read
the same way.

The Physical Body is the case where the data *does* say what is connected to what: a capsule
arrives as its two ends and a radius, a box as its centre, frame and half extents. Its
wireframe is therefore those shapes and nothing inferred -- no link is joined to another,
because the stream carries no hierarchy either.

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
`confidence_colour`, `point_geometry` and the body's `shape_segments`, `body_segments` and
`body_lines` are plain Python over plain data and are asserted in `tests/test_overlay.py`
outside Blender entirely.
"""

from __future__ import annotations

import math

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
    "BODY_COLOUR",
    "PAD_COLOUR",
    "CONTACT_COLOUR",
    "CONTACT_LENGTH_M",
    "RING_SEGMENTS",
    "PRIMITIVE",
    "confidence_colour",
    "fused_points",
    "point_geometry",
    "shape_segments",
    "body_segments",
    "body_lines",
    "batch_for",
    "enabled",
    "sync",
    "unregister_all",
    "streams",
    "request_streams",
    "OVERLAY_STREAMS",
    "status_lines",
]

#: The overlay kinds, as the toggle each one follows is spelled on `MocapSettings`.
CONFIDENCE = "show_confidence"
FUSED = "show_fused_skeleton"
PHYSICAL = "show_physical_body"

#: The overlays, in draw order: the body first, so the points land on top of its wireframe.
KINDS = (PHYSICAL, FUSED, CONFIDENCE)

#: What each overlay is drawn as. Points for the two that have no connectivity to draw, line
#: segments for the body, whose shapes are stated (see the module docstring).
PRIMITIVE = {PHYSICAL: "LINES", FUSED: "POINTS", CONFIDENCE: "POINTS"}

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

#: The Physical Body's collision shapes, its contact pads and its ground contacts. Three
#: colours because they are three different statements: where the body is, where it can touch
#: beyond its shapes (`PHY-11`'s heel), and where it is touching now.
BODY_COLOUR = (1.0, 0.75, 0.1, 1.0)
PAD_COLOUR = (1.0, 0.45, 0.1, 1.0)
CONTACT_COLOUR = (1.0, 0.1, 0.6, 1.0)

#: How long a contact's normal is drawn, metres. **A fixed length, not the force**: the force
#: is newtons, and a length that scaled with it would need a scale nobody has chosen, on a
#: figure the kinematic stand-in does not measure at all.
CONTACT_LENGTH_M = 0.1

#: Segments per full circle of a wireframe ring. A multiple of four, so the four lines down a
#: capsule's side start on ring vertices.
RING_SEGMENTS = 12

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


# -- the Physical Body's wireframe, in mocap-core's own axes ---------------------------
#
# Everything from here to `body_lines` works in the frame the stream is in -- right-handed,
# Y-up, metres -- and `body_lines` converts each vertex once, at the end, through `convert`.
# Building the wireframe in Blender's axes instead would mean converting a box's *frame*, which
# is the conversion `ADD-12` found the hard way is not the one a pose delta takes.


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _basis(axis):
    """Two unit vectors perpendicular to the unit vector `axis` and to each other."""
    # Crossed with whichever world axis `axis` is furthest from, so the result never
    # degenerates: a capsule along Y is the common case (a standing limb) and must not be the
    # case that divides by nearly zero.
    reference = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = _cross(axis, reference)
    u = _scale(u, 1.0 / _length(u))
    return u, _cross(axis, u)


def _arc(centre, u, v, radius, start, steps):
    """`steps` segments of a circle in the plane of `u` and `v`, from step `start`."""
    points = []
    for i in range(start, start + steps + 1):
        angle = 2.0 * math.pi * i / RING_SEGMENTS
        points.append(
            _add(
                centre,
                _add(_scale(u, radius * math.cos(angle)), _scale(v, radius * math.sin(angle))),
            )
        )
    return list(zip(points, points[1:]))


def _sphere_segments(centre, radius):
    """Three great circles, one per axis plane."""
    x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    return (
        _arc(centre, x, y, radius, 0, RING_SEGMENTS)
        + _arc(centre, y, z, radius, 0, RING_SEGMENTS)
        + _arc(centre, z, x, radius, 0, RING_SEGMENTS)
    )


def shape_segments(shape) -> list:
    """The wireframe of one `protocol.BodyShape`: `[(start, end), ...]`, Y-up metres.

    * a **capsule** is a ring at each end of its cylinder, four lines down its side and two
      half circles over each cap; one whose ends coincide has no axis and is drawn as the
      sphere it then is;
    * a **box** is its twelve edges, along the axes its `rotation` states;
    * a **sphere** is three great circles.

    A shape of a kind this function does not know draws nothing. `protocol.body_shape` has
    already declined to decode such a one, so none reaches here from the wire; the empty list
    is for a caller that built a `BodyShape` by hand.
    """
    kind = shape.kind
    if kind == protocol.BodyShape.SPHERE:
        return _sphere_segments(shape.centre, shape.radius)
    if kind == protocol.BodyShape.BOX:
        axes = [
            convert.quat_rotate(shape.rotation, axis)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]

        def corner(signs):
            point = shape.centre
            for sign, axis, half in zip(signs, axes, shape.half):
                point = _add(point, _scale(axis, sign * half))
            return point

        segments = []
        for along in range(3):
            first, second = [i for i in range(3) if i != along]
            for a in (-1.0, 1.0):
                for b in (-1.0, 1.0):
                    signs = [0.0, 0.0, 0.0]
                    signs[first], signs[second] = a, b
                    signs[along] = -1.0
                    start = corner(signs)
                    signs[along] = 1.0
                    segments.append((start, corner(signs)))
        return segments
    if kind == protocol.BodyShape.CAPSULE:
        span = _sub(shape.b, shape.a)
        length = _length(span)
        if length < 1e-9:
            return _sphere_segments(shape.a, shape.radius)
        axis = _scale(span, 1.0 / length)
        u, v = _basis(axis)
        segments = []
        for end in (shape.a, shape.b):
            segments += _arc(end, u, v, shape.radius, 0, RING_SEGMENTS)
        for quarter in range(4):
            angle = 0.5 * math.pi * quarter
            offset = _add(
                _scale(u, shape.radius * math.cos(angle)),
                _scale(v, shape.radius * math.sin(angle)),
            )
            segments.append((_add(shape.a, offset), _add(shape.b, offset)))
        half = RING_SEGMENTS // 2
        back = _scale(axis, -1.0)
        for side in (u, v):
            # A half circle from `+side` over the cap to `-side`: outwards at `b`, and
            # outwards the other way at `a`.
            segments += _arc(shape.b, side, axis, shape.radius, 0, half)
            segments += _arc(shape.a, side, back, shape.radius, 0, half)
        return segments
    return []


def body_segments(body) -> tuple[list, list]:
    """`(segments, colours)` for one `protocol.TrackBody`, Y-up metres, one colour per segment.

    The links in `BODY_COLOUR`, the contact pads as spheres in `PAD_COLOUR`, and each ground
    contact as its normal, `CONTACT_LENGTH_M` long, in `CONTACT_COLOUR`.
    """
    segments = []
    colours = []

    def extend(new, colour):
        segments.extend(new)
        colours.extend([colour] * len(new))

    for shape in body.links:
        extend(shape_segments(shape), BODY_COLOUR)
    for centre, radius in body.pads:
        extend(_sphere_segments(centre, radius), PAD_COLOUR)
    for position, normal, _force in body.contacts:
        size = _length(normal)
        if size < 1e-9:
            continue
        tip = _add(position, _scale(normal, CONTACT_LENGTH_M / size))
        extend([(position, tip)], CONTACT_COLOUR)
    return segments, colours


def body_lines(bodies, unit_scale: float = 1.0) -> tuple[list, list]:
    """`(positions, colours)` for a `LINES` batch: every body's wireframe, in Blender's axes.

    `bodies` is `runtime.bodies`' values. Two vertices per segment, each with the segment's
    colour, which is the shape `batch_for_shader(shader, "LINES", ...)` wants. This is the one
    place the body crosses the Y-up/Z-up and unit boundary, and it crosses through `convert`.
    """
    positions = []
    colours = []
    for body in bodies:
        segments, segment_colours = body_segments(body)
        for (start, end), colour in zip(segments, segment_colours):
            positions.append(convert.position_to_blender(start, unit_scale))
            positions.append(convert.position_to_blender(end, unit_scale))
            colours.extend((colour, colour))
    return positions, colours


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


def physical_geometry(settings) -> tuple[list, list]:
    """The Physical Body of every track in the newest frame that carried one, as line vertices.

    Empty while no body has arrived -- before the first frame, and for the whole of a session
    that does not align. In the session's world frame and the scene's units, like the fused
    skeleton: this is where the simulation has the body, which is not a promise that it lies
    on the character (`protocol.TrackBody`).
    """
    scene = bpy.context.scene
    unit_scale = scene.unit_settings.scale_length if scene is not None else 1.0
    bodies = [runtime.bodies[track] for track in sorted(runtime.bodies)]
    return body_lines(bodies, unit_scale)


#: Kind -> the function that answers "what would you draw now".
GEOMETRY = {
    PHYSICAL: physical_geometry,
    CONFIDENCE: confidence_geometry,
    FUSED: fused_geometry,
}


# -- the GPU half ----------------------------------------------------------------------


def batch_for(positions, colours, primitive: str = "POINTS"):
    """Compile the flat-colour shader and build a batch of `primitive`; `None` for no vertices.

    `primitive` is `PRIMITIVE[kind]`: `"POINTS"`, or `"LINES"` for the Physical Body, whose
    vertices come in pairs.

    `gpu` is imported here and not at module level: a draw handler can be installed with no GPU
    (measured), and the addon must register in a Blender that has not initialised one.
    """
    if not positions:
        return None, None
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("FLAT_COLOR")
    return shader, batch_for_shader(shader, primitive, point_geometry(positions, colours))


def draw(kind: str) -> None:
    """The draw handler's body. Everything but the final `batch.draw` is covered."""
    scene = getattr(bpy.context, "scene", None)
    settings = getattr(scene, "mocap", None) if scene is not None else None
    if settings is None or not getattr(settings, kind, False):
        return
    positions, colours = GEOMETRY[kind](settings)
    shader, batch = batch_for(positions, colours, PRIMITIVE[kind])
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
    """Install `kind`'s draw handler, once. `POST_VIEW`, because these are world-space."""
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


def streams(settings) -> tuple:
    """The whole subscription the toggles ask for, or `()` when no overlay needs a stream.

    One list for every overlay, because a `Subscribe` replaces: the fused skeleton's `Frames`
    and the Physical Body's `Body` have to travel in the same message or the second toggle
    would cancel the first. `Poses` is always in it, for `OVERLAY_STREAMS`' reason.

    `Body` is named only when it can be answered:

    * the daemon advertises `body_stream` -- one that does not cannot *decode* the name, so the
      whole `Subscribe` would be lost rather than refused (`CORE-8`'s rule);
    * and this session has not already refused it. A session that does not align has no body
      (`DEC-41`), the daemon says so once, and asking again with every toggle would only
      refuse the other streams along with it.
    """
    if settings is None:
        return ()
    wanted = [protocol.StreamKind.POSES]
    if settings.show_fused_skeleton:
        wanted.append(protocol.StreamKind.FRAMES)
    client = runtime.client
    if (
        settings.show_physical_body
        and runtime.body_refusal is None
        and client is not None
        and client.supports(protocol.CAPABILITY_BODY_STREAM)
    ):
        wanted.append(protocol.StreamKind.BODY)
    return tuple(wanted) if len(wanted) > 1 else ()


def request_streams(settings) -> int | None:
    """Ask the session for what the overlays draw: the Perception Stream, the body, or both.

    Returns the request id, or `None` when there is nothing to ask for or no session to ask --
    which is not a failure: a toggle is a scene setting and may be on before anything is
    connected. Nothing is *unsubscribed* when an overlay is switched off, because the only way
    back is a `Subscribe` naming the other streams, and a toggle that could cost the pose
    stream is worse than one extra stream nobody draws.
    """
    wanted = streams(settings)
    if not wanted:
        return None
    return runtime.subscribe(wanted)


def unregister_all() -> None:
    """Remove every handler: `unregister()` must not leave one pointing at dead code."""
    for kind in list(HANDLERS):
        disable(kind)


def status_lines(settings) -> list:
    """What the Debug panel says about the overlays: what is drawn, and what is not.

    A report, not a judgement: how many points each overlay has, how many observations could
    not be drawn and why, and -- for the Physical Body -- what each track's body is made of,
    or the reason there is none, in the daemon's words where the daemon gave one.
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
        lines.extend(_physical_lines())
    return lines


def _physical_lines() -> list:
    """Why the Physical Body overlay is drawing what it is drawing, most specific reason first."""
    if runtime.bodies:
        return [
            f"Physical Body, {runtime.bodies[track].summary()}"
            for track in sorted(runtime.bodies)
        ]
    client = runtime.client
    if client is None:
        return ["Physical Body: not connected"]
    if not client.supports(protocol.CAPABILITY_BODY_STREAM):
        return ["Physical Body: this daemon does not advertise body_stream, so it sends none"]
    if runtime.body_refusal:
        # The daemon's own words: a session that does not align has no body, and it says so.
        return [f"Physical Body: {runtime.body_refusal}"]
    if runtime.session is None:
        return ["Physical Body: no session to ask for one"]
    return ["Physical Body: no body has arrived; it exists only while the session aligns"]
