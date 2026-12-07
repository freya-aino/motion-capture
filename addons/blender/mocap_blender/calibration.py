"""Reading the capture system's camera calibration, for `ClientMessage::PushCalibration`.

`mocap_core::calibration::Calibration` is a list of named cameras with a world pose and, when
the capture system reports one, a pinhole projection of the already-undistorted image. The
addon **never estimates** any of it -- `crates/mocap-core/src/calibration.rs` says the external
capture system owns calibration, and `memory`'s "camera input is external" is the same rule --
so this module only reads a file that system wrote and checks its shape before it goes on the
wire. Values pass through unconverted: the file is already in mocap-core's conventions (Y-up,
metres), which is why there is no `convert` call here.

Why the addon pushes it at all
------------------------------
`mocap-daemon`'s `DMN-6` resolves `Style::camera` -- a *name* -- against the session's
`Calibration`, so a calibration is what makes camera-referenced staging reachable at all. Only
a camera with a `pinhole` resolves (`crates/mocap-daemon/src/camera.rs` abstains rather than
inventing a view), so `stageable` reports which pushed cameras can actually stage and the UI
shows that rather than implying every pushed camera is usable.

What this cannot do
-------------------
A Blender **scene** camera is not a capture camera and cannot be turned into one here: it has
no `camera_id` in any calibration and no capture frames behind it. Carrying a scene camera to
the style stage needs `CORE-6` (geometry alongside the name in `Style`); until then the honest
answer in the UI is that the style camera must be one of the pushed calibration's cameras.
"""

from __future__ import annotations

import json

__all__ = ["CalibrationError", "load", "parse", "camera_ids", "stageable", "summary"]


class CalibrationError(Exception):
    """The file is not a `Calibration`. The message names the field, for the UI to report."""


def _vector(value, length: int, what: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise CalibrationError(f"{what}: expected {length} numbers, got {value!r}")
    out = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise CalibrationError(f"{what}: {component!r} is not a number")
        out.append(float(component))
    return out


def _number(body: dict, key: str, what: str) -> float:
    if key not in body:
        raise CalibrationError(f"{what}: no {key}")
    value = body[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError(f"{what}.{key}: {value!r} is not a number")
    return float(value)


def _pinhole(body, what: str):
    if body is None:
        return None
    if not isinstance(body, dict):
        raise CalibrationError(f"{what}.pinhole: expected a table, got {body!r}")
    pinhole = {key: _number(body, key, f"{what}.pinhole") for key in ("fx", "fy", "cx", "cy")}
    for key in ("width", "height"):
        value = _number(body, key, f"{what}.pinhole")
        if value <= 0 or value != int(value):
            raise CalibrationError(f"{what}.pinhole.{key}: expected a positive integer")
        pinhole[key] = int(value)
    return pinhole


def parse(body) -> dict:
    """Validate a decoded calibration and return the `Calibration` the protocol carries.

    Shape, mirroring `mocap_core::calibration`::

        {"cameras": [{"camera_id": "front",
                      "world_from_camera": {"position": [x, y, z], "rotation": [x, y, z, w]},
                      "pinhole": {"fx":, "fy":, "cx":, "cy":, "width":, "height":} | null}]}

    `pinhole` is `#[serde(default)]` in Rust, so it may be absent; every other field is
    required, and a duplicate `camera_id` is refused because `Calibration::camera` would then
    silently use the first.
    """
    if not isinstance(body, dict) or not isinstance(body.get("cameras"), list):
        raise CalibrationError("expected a table with a `cameras` list")
    cameras = []
    seen = set()
    for index, camera in enumerate(body["cameras"]):
        what = f"cameras[{index}]"
        if not isinstance(camera, dict):
            raise CalibrationError(f"{what}: expected a table, got {camera!r}")
        camera_id = camera.get("camera_id")
        if not isinstance(camera_id, str) or not camera_id:
            raise CalibrationError(f"{what}.camera_id: expected a non-empty string")
        if camera_id in seen:
            raise CalibrationError(f"{what}.camera_id: {camera_id!r} appears twice")
        seen.add(camera_id)
        transform = camera.get("world_from_camera")
        if not isinstance(transform, dict):
            raise CalibrationError(f"{what}.world_from_camera: expected a table")
        cameras.append(
            {
                "camera_id": camera_id,
                "world_from_camera": {
                    "position": _vector(
                        transform.get("position"), 3, f"{what}.world_from_camera.position"
                    ),
                    "rotation": _vector(
                        transform.get("rotation"), 4, f"{what}.world_from_camera.rotation"
                    ),
                },
                "pinhole": _pinhole(camera.get("pinhole"), what),
            }
        )
    if not cameras:
        raise CalibrationError("the calibration names no cameras")
    return {"cameras": cameras}


def load(path: str) -> dict:
    """`parse` a JSON file the capture system wrote; every failure is a message, not a trace."""
    if not path:
        raise CalibrationError("no calibration file selected")
    try:
        with open(path, encoding="utf-8") as f:
            body = json.load(f)
    except OSError as exc:
        raise CalibrationError(f"{path}: {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"{path}: not JSON ({exc})") from exc
    return parse(body)


def camera_ids(calibration: dict) -> list[str]:
    """Every pushed camera's name, in file order: what `Style::camera` may name."""
    return [c["camera_id"] for c in calibration["cameras"]]


def stageable(calibration: dict) -> list[str]:
    """The cameras the daemon's staging operator can resolve: the ones with a pinhole.

    `mocap_daemon::camera::CameraTable::from_calibration` skips a camera without a projection,
    and `resolve` then abstains rather than guessing a view, so a camera missing from this list
    can be pushed and still stage nothing.
    """
    return [c["camera_id"] for c in calibration["cameras"] if c["pinhole"] is not None]


def summary(calibration: dict) -> str:
    """One line for the Camera setup panel."""
    total = len(calibration["cameras"])
    staging = len(stageable(calibration))
    line = f"{total} camera(s): {', '.join(camera_ids(calibration))}"
    if staging == total:
        return line
    return f"{line} ({total - staging} without a projection, which cannot stage)"
