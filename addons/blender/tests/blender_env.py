"""Finding the Blender that the addon's real-consumer tests run against.

Two tests here need a real Blender rather than the `bpy` stub: the baseline rest-pose
measurement (`test_rig_baseline.py`) and the headless session (`test_headless_blender.py`).
Both follow the conventions `crates/mocap-io/tests/blender_gltf.rs` already uses, so one
environment drives every Blender test in the repo:

* ``MOCAP_BLENDER`` names a specific binary; otherwise ``blender`` is looked up on `PATH`.
* ``MOCAP_BLENDER=skip`` disables the Blender tests outright.
* An absent or unusable Blender **skips with a message**, so CI without Blender stays green.

``MOCAP_BLENDER_BIN`` is accepted as an alias for ``MOCAP_BLENDER``, because that is the name
`test_headless_blender.py` documented before the two conventions were merged.

The same two conventions cover the *daemon* (`mocap_binary`, for `test_daemon_launch.py`): the
`mocap` binary is looked up in the workspace's target directory, ``MOCAP_BIN`` names one
explicitly, ``MOCAP_BIN=skip`` disables the real-daemon tests, and an absent binary **skips with
a message** rather than building one — a test suite that runs `cargo build` is a test suite that
hangs on a cold cache.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

__all__ = [
    "SKIP",
    "ADDON_ROOT",
    "TESTS_ROOT",
    "WORKSPACE_ROOT",
    "MANIFEST",
    "mocap_binary",
    "manifest_minimum",
    "blender_binary",
    "blender_version",
    "version_at_least",
]

#: ``MOCAP_BLENDER=skip``: no Blender test runs, whatever is installed.
SKIP = "skip"

TESTS_ROOT = Path(__file__).resolve().parent
ADDON_ROOT = TESTS_ROOT.parent
#: `addons/blender` -> the repository root, which is where `Cargo.toml` and `target/` are.
WORKSPACE_ROOT = ADDON_ROOT.parent.parent
MANIFEST = ADDON_ROOT / "mocap_blender" / "blender_manifest.toml"

#: Names the `mocap` binary that `mocap serve` is a subcommand of; `skip` disables those tests.
MOCAP_BIN = "MOCAP_BIN"

#: "Blender 5.2.2 LTS" -> (5, 2, 2). The suffix (LTS, Alpha, ...) is not part of the ordering.
_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def manifest_minimum() -> tuple[int, ...]:
    """`blender_version_min` from the shipped manifest, as a comparable tuple."""
    with open(MANIFEST, "rb") as f:
        return parse_version(tomllib.load(f)["blender_version_min"])


def parse_version(text: str) -> tuple[int, ...]:
    match = _VERSION.search(text)
    if match is None:
        raise ValueError(f"no Blender version in {text!r}")
    return tuple(int(p) for p in match.groups() if p is not None)


def blender_binary() -> tuple[str | None, str | None]:
    """``(binary, None)`` when a Blender is usable, else ``(None, reason to skip)``."""
    configured = os.environ.get("MOCAP_BLENDER") or os.environ.get("MOCAP_BLENDER_BIN") or ""
    if configured == SKIP:
        return None, "MOCAP_BLENDER=skip"
    candidate = configured or shutil.which("blender")
    if not candidate:
        return None, (
            "no Blender on PATH, so the addon cannot be checked against a real consumer; "
            "install Blender, set MOCAP_BLENDER=<path>, or MOCAP_BLENDER=skip"
        )
    try:
        out = subprocess.run(
            [candidate, "--version"], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"`{candidate}` would not run ({exc})"
    if out.returncode != 0:
        return None, f"`{candidate} --version` exited {out.returncode}"
    return candidate, None


def blender_version(binary: str) -> tuple[str, tuple[int, ...]]:
    """``("5.2.2 LTS", (5, 2, 2))`` for `binary`, from its own `--version` output."""
    out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=120)
    first = next((line for line in out.stdout.splitlines() if line.strip()), "")
    text = first.strip().removeprefix("Blender").strip()
    return text, parse_version(text)


def version_at_least(version: tuple[int, ...], minimum: tuple[int, ...]) -> bool:
    """Compare on as many components as `minimum` states, so 5.2 covers 5.2.2."""
    return version[: len(minimum)] >= minimum


def mocap_binary() -> tuple[str | None, str | None]:
    """``(binary, None)`` when the built `mocap` binary is usable, else ``(None, reason)``.

    `mocap serve` is the daemon (`crates/mocap-cli/SPEC.md`, "Where the daemon comes from"), so
    this is the real thing the launch path is pointed at. Cargo's own answer to this question is
    `env!("CARGO_BIN_EXE_mocap")`, which is only defined inside a Cargo-built test; from
    CPython the equivalent is the target directory, so ``CARGO_TARGET_DIR`` is honoured and both
    profiles are looked at, `debug` first because that is what `cargo test` leaves behind.

    Nothing here *builds* the binary: a skip with a reason is the honest answer to an unbuilt
    workspace, and `cargo build` from a test would be an unbounded wait.
    """
    configured = os.environ.get(MOCAP_BIN, "")
    if configured == SKIP:
        return None, f"{MOCAP_BIN}=skip"
    if configured:
        candidates = [Path(configured)]
    else:
        target = Path(os.environ.get("CARGO_TARGET_DIR") or WORKSPACE_ROOT / "target")
        candidates = [target / profile / "mocap" for profile in ("debug", "release")]
    for candidate in candidates:
        if os.access(candidate, os.X_OK) and candidate.is_file():
            return str(candidate), None
    listed = ", ".join(str(c) for c in candidates)
    return None, (
        f"no built `mocap` binary ({listed}), so the launch path cannot be run against the real "
        f"daemon; run `cargo build -p mocap-cli`, set {MOCAP_BIN}=<path>, or {MOCAP_BIN}=skip"
    )
