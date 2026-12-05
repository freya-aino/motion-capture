"""Thin Blender addon for the mocap daemon (see addons/blender/SPEC.md).

Pure Python, no native code. All computation lives in `mocap-daemon`; this package will only
manage UI, scene data and the socket connection. Nothing is registered yet.
"""


def register() -> None:
    pass


def unregister() -> None:
    pass
