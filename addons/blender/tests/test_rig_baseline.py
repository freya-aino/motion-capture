"""Does the Blender at hand load the baseline rest pose the rig description ships?

The Canonical Rig's rest pose is "the Rigify human meta-rig's default pose exactly as Blender
loads it", extracted by `tools/extract_rigify_rest.py` into `crates/mocap-rig/data/`. Which
Blender that was is written into the extracted files themselves (`blender = ...`), and the
addon manifest's `blender_version_min` has to be a version that loads *that* pose -- a Blender
that loaded a different meta-rig would silently shift every joint limit and rest offset defined
relative to it (`crates/mocap-rig/SPEC.md`).

So this test re-runs the extraction against the installed Blender and compares the result with
the shipped files, number by number. It runs the tool in a throwaway copy of its input tree:
the tool writes next to the rig description, and nothing here may touch `crates/`.

A difference is a real finding, not a flake: it means the installed Blender's Rigify ships a
different meta-rig than the baseline was taken from, and the pin must not move to it. The
measurement, not the version number, is the evidence either way.

It skips with a message when Blender is absent (`blender_env`), so CI without Blender stays
green. It costs a Blender launch and a `rigify_generate` -- a few seconds.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import blender_env

REPO = blender_env.ADDON_ROOT.parent.parent
TOOL = REPO / "tools" / "extract_rigify_rest.py"
DATA = REPO / "crates" / "mocap-rig" / "data"

#: The tool rounds positions to 6 decimals (metres, so a micrometre) and quaternion components
#: to 7. "Identical" therefore means: equal to within the tool's own rounding quantum. Anything
#: larger is a difference in what Blender loaded, not in how it was printed.
POSITION_TOLERANCE = 1e-6
ROTATION_TOLERANCE = 1e-7

#: `rigify_human_metarig.json` stores unrounded Blender floats, so the only slack there is the
#: single-precision round-trip Blender itself does.
FIXTURE_TOLERANCE = 1e-6

_BINARY, _SKIP = blender_env.blender_binary()


def _extract(into: Path) -> Path:
    """Run the extraction tool in a copy of its input tree; returns the output directory."""
    tools = into / "tools"
    data = into / "crates" / "mocap-rig" / "data"
    tools.mkdir(parents=True)
    data.mkdir(parents=True)
    shutil.copy(TOOL, tools / TOOL.name)
    shutil.copy(DATA / "canonical_rig.toml", data / "canonical_rig.toml")
    result = subprocess.run(
        [_BINARY, "-b", "--factory-startup", "--python", str(tools / TOOL.name)],
        capture_output=True,
        text=True,
        cwd=into,
        timeout=900,
    )
    if result.returncode != 0:
        raise AssertionError(f"the extraction tool failed:\n{result.stderr}")
    return data


def _worst(label: str, a, b, worst: list) -> None:
    """Record the largest absolute difference seen, with what it was between."""
    deviation = abs(float(a) - float(b))
    if not worst or deviation > worst[0]:
        worst[:] = [deviation, label]


@unittest.skipIf(_SKIP is not None, _SKIP or "")
class BaselineRestPose(unittest.TestCase):
    """The shipped baseline, re-measured against the Blender that is installed here."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory(prefix="mocap-rig-"))
        )
        cls.version, _ = blender_env.blender_version(_BINARY)
        cls.fresh = _extract(cls._tmp)

    def _shipped_and_fresh(self, name: str):
        with open(DATA / name, "rb") as f:
            shipped = tomllib.load(f)
        with open(self.fresh / name, "rb") as f:
            fresh = tomllib.load(f)
        return shipped, fresh

    def test_the_rest_pose_matches_bone_by_bone(self):
        shipped, fresh = self._shipped_and_fresh("rest_pose.toml")
        by_name = {b["name"]: b for b in fresh["bone"]}
        self.assertEqual(
            [b["name"] for b in shipped["bone"]],
            [b["name"] for b in fresh["bone"]],
            "the baseline's bone list changed",
        )
        worst: list = []
        for bone in shipped["bone"]:
            other = by_name[bone["name"]]
            for key in ("head", "tail"):
                for axis, (want, got) in enumerate(zip(bone[key], other[key])):
                    _worst(f"{bone['name']}.{key}[{axis}]", want, got, worst)
                    self.assertAlmostEqual(
                        want,
                        got,
                        delta=POSITION_TOLERANCE,
                        msg=f"{bone['name']}.{key}[{axis}] on Blender {self.version}",
                    )
            for axis, (want, got) in enumerate(zip(bone["rotation"], other["rotation"])):
                _worst(f"{bone['name']}.rotation[{axis}]", want, got, worst)
                self.assertAlmostEqual(
                    want,
                    got,
                    delta=ROTATION_TOLERANCE,
                    msg=f"{bone['name']}.rotation[{axis}] on Blender {self.version}",
                )
        sys.stderr.write(
            f"\nrest pose re-extracted on Blender {self.version} "
            f"(shipped: {shipped['blender']}): {len(shipped['bone'])} bones, "
            f"worst deviation {worst[0]:.3g} at {worst[1]} "
            f"(tolerance {POSITION_TOLERANCE:g} m / {ROTATION_TOLERANCE:g} per component)\n"
        )

    def test_the_rig_markers_match(self):
        shipped, fresh = self._shipped_and_fresh("rest_pose.toml")
        by_name = {m["name"]: m for m in fresh["marker"]}
        self.assertEqual(sorted(by_name), sorted(m["name"] for m in shipped["marker"]))
        for marker in shipped["marker"]:
            other = by_name[marker["name"]]
            self.assertEqual(marker["parent"], other["parent"])
            for axis, (want, got) in enumerate(zip(marker["position"], other["position"])):
                self.assertAlmostEqual(
                    want, got, delta=POSITION_TOLERANCE, msg=f"{marker['name']}[{axis}]"
                )

    def test_the_meta_rig_fixture_matches(self):
        """The name-map fixture too: every meta-rig bone, and the generated rig's bone names."""
        with open(DATA / "rigify_human_metarig.json") as f:
            shipped = json.load(f)
        with open(self.fresh / "rigify_human_metarig.json") as f:
            fresh = json.load(f)
        self.assertEqual(
            shipped["generated"],
            fresh["generated"],
            "rigify_generate produced a different bone set",
        )
        by_name = {b["name"]: b for b in fresh["meta"]}
        self.assertEqual([b["name"] for b in shipped["meta"]], [b["name"] for b in fresh["meta"]])
        worst: list = []
        for bone in shipped["meta"]:
            other = by_name[bone["name"]]
            self.assertEqual(bone["parent"], other["parent"], f"{bone['name']} reparented")
            for key in ("head", "tail", "rotation_wxyz"):
                for axis, (want, got) in enumerate(zip(bone[key], other[key])):
                    _worst(f"{bone['name']}.{key}[{axis}]", want, got, worst)
                    self.assertTrue(
                        math.isclose(want, got, abs_tol=FIXTURE_TOLERANCE),
                        f"{bone['name']}.{key}[{axis}]: {want} != {got}",
                    )
        sys.stderr.write(
            f"meta-rig fixture re-extracted on Blender {self.version} "
            f"(shipped: {shipped['blender_version']}): {len(shipped['meta'])} bones, "
            f"worst deviation {worst[0]:.3g} at {worst[1]} "
            f"(tolerance {FIXTURE_TOLERANCE:g})\n"
        )

    def test_the_manifest_accepts_the_blender_the_baseline_came_from(self):
        """The pin may not exclude the Blender that produced the shipped rest pose."""
        shipped, _ = self._shipped_and_fresh("rest_pose.toml")
        recorded = blender_env.parse_version(shipped["blender"])
        minimum = blender_env.manifest_minimum()
        self.assertTrue(
            blender_env.version_at_least(recorded, minimum),
            f"the baseline was extracted from Blender {shipped['blender']}, which the "
            f"manifest's blender_version_min {'.'.join(map(str, minimum))} refuses",
        )


class SkipIsExplained(unittest.TestCase):
    """The skip must be visible and reasoned, not silent."""

    def test_the_reason_is_recorded(self):
        if _SKIP is None:
            self.skipTest("the baseline measurement can run in this environment")
        sys.stderr.write(f"\nbaseline rest-pose measurement skipped: {_SKIP}\n")


if __name__ == "__main__":
    unittest.main()
