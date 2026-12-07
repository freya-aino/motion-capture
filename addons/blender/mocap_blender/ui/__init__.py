"""The `bpy`-dependent half of the addon: properties, operators and panels.

Importing this package requires `bpy`, so the rest of `mocap_blender` never imports it at module
level; `mocap_blender.register()` pulls it in lazily.
"""

from __future__ import annotations

import bpy

from . import operators, overlay, panels, properties

__all__ = ["CLASSES", "register", "unregister"]

#: Everything registered with `bpy.utils.register_class`, in dependency order.
CLASSES = properties.CLASSES + operators.CLASSES + panels.CLASSES


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    properties.register_properties()


def unregister() -> None:
    # A viewport draw handler outlives `unregister_class`, so one left behind would call into
    # unregistered code on the next redraw.
    overlay.unregister_all()
    properties.unregister_properties()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
