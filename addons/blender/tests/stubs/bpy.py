"""A `bpy` stand-in, just large enough to import and register the addon's UI layer.

It records what `register_class` was given; it does **not** emulate Blender. Nothing here
validates property definitions, draws anything or runs an operator, so a passing UI test means
"the module imports and the class list registers cleanly", nothing more.
"""

from __future__ import annotations

from typing import Any


class _Prop:
    """What a `bpy.props.*` call returns: an opaque descriptor placeholder."""

    def __init__(self, kind: str, **kwargs: Any) -> None:
        self.kind = kind
        self.kwargs = kwargs

    def __repr__(self) -> str:
        return f"_Prop({self.kind})"


def _prop_factory(kind: str):
    def make(**kwargs: Any) -> _Prop:
        return _Prop(kind, **kwargs)

    return make


class props:  # noqa: N801 - mirrors bpy's lowercase module name
    StringProperty = staticmethod(_prop_factory("String"))
    BoolProperty = staticmethod(_prop_factory("Bool"))
    IntProperty = staticmethod(_prop_factory("Int"))
    FloatProperty = staticmethod(_prop_factory("Float"))
    EnumProperty = staticmethod(_prop_factory("Enum"))
    PointerProperty = staticmethod(_prop_factory("Pointer"))
    CollectionProperty = staticmethod(_prop_factory("Collection"))


class _Struct:
    """Base of every stubbed RNA type."""


class _Scene(_Struct):
    pass


class types:  # noqa: N801
    class PropertyGroup(_Struct):
        pass

    class Operator(_Struct):
        pass

    class Panel(_Struct):
        pass

    class AddonPreferences(_Struct):
        pass

    class UIList(_Struct):
        pass

    class Object(_Struct):
        pass

    class Armature(_Struct):
        pass

    Scene = _Scene


class utils:  # noqa: N801
    #: Classes currently registered, in registration order.
    registered: list[type] = []

    @staticmethod
    def register_class(cls: type) -> None:
        if cls in utils.registered:
            raise RuntimeError(f"{cls.__name__} is already registered")
        utils.registered.append(cls)

    @staticmethod
    def unregister_class(cls: type) -> None:
        if cls not in utils.registered:
            raise RuntimeError(f"{cls.__name__} is not registered")
        utils.registered.remove(cls)


class app:  # noqa: N801
    version = (5, 2, 2)
    version_string = "5.2.2 LTS"


context: Any = None
data: Any = None
