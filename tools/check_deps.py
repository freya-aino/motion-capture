#!/usr/bin/env python3
"""Enforce the extraction/physics separation (docs/architecture.md, "Hard dependency rule").

The extraction side and the physics/style side may only share the neutral crates (`mocap-core`, `mocap-rig`, ...).
"""
import json
import subprocess
import sys

EXTRACTION = {"mocap-vision", "mocap-train", "mocap-burn"}
MAPPER = {"mocap-physics", "mocap-rl", "mocap-style", "mocap-retarget"}
# Shared infrastructure (io, data, the Canonical Rig) must stay free of both sides.
NEUTRAL = {"mocap-core", "mocap-io", "mocap-data", "mocap-rig", "mocap-nn"}
# The tensor-framework seam: Burn is reachable only through mocap-nn, so that both sides can
# share one framework without depending on each other.
BURN_ALLOWED = {"mocap-nn", "mocap-burn"}


def main() -> int:
    meta = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"])
    )
    all_deps = {p["name"]: {d["name"] for d in p["dependencies"]} for p in meta["packages"]}
    deps = {n: {d for d in ds if d.startswith("mocap-")} for n, ds in all_deps.items()}
    errors = []
    for name, ds in deps.items():
        if name in EXTRACTION and ds & MAPPER:
            errors.append(f"{name} (extraction) depends on mapper crate(s): {sorted(ds & MAPPER)}")
        if name in MAPPER and ds & EXTRACTION:
            errors.append(f"{name} (mapper) depends on extraction crate(s): {sorted(ds & EXTRACTION)}")
        if name in NEUTRAL and ds & (EXTRACTION | MAPPER):
            errors.append(f"{name} (shared) depends on a side-specific crate: {sorted(ds & (EXTRACTION | MAPPER))}")
        if name == "mocap-core" and ds:
            errors.append(f"mocap-core must not depend on other workspace crates: {sorted(ds)}")
    for name, ds in all_deps.items():
        if "burn" in ds and name not in BURN_ALLOWED:
            errors.append(f"{name} depends on burn directly; go through mocap-nn")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print("dependency rule ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
