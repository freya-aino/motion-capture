"""The extension zip, and the tie between its version and the protocol version (`ADD-4`).

Two halves. The archive and the version rule are checked in plain CPython, because
`tools/build_extension.py` is plain CPython. The acceptance criterion's other half -- *a built
zip installs in the pinned Blender* -- needs the real thing, so `Installs` builds the archive,
has Blender validate it, installs it into a **throwaway** user-resources directory
(`BLENDER_USER_RESOURCES`, so the developer's own Blender configuration is never touched) and
then starts Blender again to check that the extension came up enabled, with its operators, its
scene properties and its preferences. It skips with a message where Blender is absent or
`MOCAP_BLENDER=skip`, like every other Blender test here (`blender_env`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

import blender_env

sys.path.insert(0, str(blender_env.ADDON_ROOT / "tools"))

import build_extension  # noqa: E402 - needs the path above

from mocap_blender import protocol  # noqa: E402 - import order follows the path setup

#: Runs inside the Blender the extension was installed into.
CHECK = '''
"""Asserts that the installed extension is a working addon, not merely unpacked files."""

import importlib
import sys

import addon_utils
import bpy

PACKAGE = "bl_ext.user_default.mocap_blender"

modules = {m.__name__ for m in addon_utils.modules()}
assert PACKAGE in modules, f"the extension is not an addon Blender knows: {sorted(modules)}"

enabled = {a.module for a in bpy.context.preferences.addons}
assert PACKAGE in enabled, f"installed but not enabled: {sorted(enabled)}"

module = importlib.import_module(PACKAGE)
assert module.PROTOCOL_VERSION == tuple(
    int(p) for p in sys.argv[-1].split(",")
), module.PROTOCOL_VERSION

# Registration happened through Blender's own addon machinery, not a call in a test script.
for idname in ("connect", "create_session", "bake", "launch_daemon", "push_calibration",
               "map_bones", "stream"):
    assert hasattr(bpy.ops.mocap, idname), f"mocap.{idname} is not registered"
assert hasattr(bpy.context.scene, "mocap"), "Scene.mocap is missing"
assert bpy.context.scene.mocap.bake_step == 1, "the property defaults did not register"

# The daemon path lives in the addon preferences (ADD-5), which only exist once the addon is
# installed as one: this is the only place that can be checked.
preferences = bpy.context.preferences.addons[PACKAGE].preferences
assert preferences is not None, "the addon has no preferences"
assert preferences.daemon_path == "", repr(preferences.daemon_path)
preferences.daemon_path = "/nonexistent/mocap-daemon"
assert (
    module.ui.properties.daemon_path(bpy.context) == "/nonexistent/mocap-daemon"
), "the preference is not what a launch would use"

print("INSTALL-OK")
'''


class VersionTie(unittest.TestCase):
    """`version[:2] == PROTOCOL_VERSION`, in both directions."""

    def test_the_shipped_manifest_states_the_protocol_version(self):
        # This is the assertion that bites: raise `protocol.PROTOCOL_VERSION` and it fails
        # until the manifest's version moves with it.
        build_extension.check_version_tie(build_extension.manifest_version())
        self.assertEqual(build_extension.manifest_version()[:2], protocol.PROTOCOL_VERSION)

    def test_a_protocol_major_bump_fails_the_build(self):
        with self.assertRaises(build_extension.VersionTieError) as caught:
            build_extension.check_version_tie((0, 2, 0), (1, 0))
        message = str(caught.exception)
        self.assertIn("does not state protocol 1.0", message)
        self.assertIn("0.2.0", message)

    def test_a_protocol_minor_bump_fails_the_build(self):
        with self.assertRaises(build_extension.VersionTieError):
            build_extension.check_version_tie((0, 2, 0), (0, 3))

    def test_an_addon_version_that_moved_with_it_is_accepted(self):
        build_extension.check_version_tie((1, 0, 0), (1, 0))
        build_extension.check_version_tie((0, 3, 7), (0, 3))

    def test_the_revision_is_free(self):
        for revision in (0, 1, 17):
            build_extension.check_version_tie((0, 2, revision), (0, 2))

    def test_a_malformed_version_is_refused(self):
        for text in ("0.2", "0.2.0.1", "0.2.x", "", "v0.2.0"):
            with self.assertRaises(build_extension.VersionTieError, msg=text):
                build_extension.parse_version(text)

    def test_the_build_refuses_before_writing_anything(self):
        """A mismatch must not leave a zip behind that claims the wrong protocol."""
        work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mocap-zip-")))
        package = work / "mocap_blender"
        package.mkdir()
        manifest = build_extension.manifest()
        manifest_text = (build_extension.MANIFEST).read_text(encoding="utf-8")
        (package / "blender_manifest.toml").write_text(
            manifest_text.replace(f'version = "{manifest["version"]}"', 'version = "9.9.9"'),
            encoding="utf-8",
        )
        with self.assertRaises(build_extension.VersionTieError):
            build_extension.build(work / "dist", package=package)
        self.assertFalse((work / "dist").exists(), "the output directory was created anyway")


class Archive(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mocap-zip-")))
        self.archive = build_extension.build(self.work)
        with zipfile.ZipFile(self.archive) as zf:
            self.names = sorted(zf.namelist())

    def test_it_is_named_the_way_blenders_own_build_names_it(self):
        self.assertEqual(self.archive.name, "mocap_blender-0.2.0.zip")

    def test_the_manifest_is_at_the_root_of_the_archive(self):
        """Blender reads `blender_manifest.toml` from the archive root, not from a subfolder."""
        self.assertIn("blender_manifest.toml", self.names)

    def test_every_shipped_module_is_in_it(self):
        for name in (
            "__init__.py",
            "cbor.py",
            "wire.py",
            "protocol.py",
            "client.py",
            "convert.py",
            "faceit.py",
            "clip.py",
            "rigmap.py",
            "calibration.py",
            "daemon.py",
            "runtime.py",
            "ui/__init__.py",
            "ui/operators.py",
            "ui/panels.py",
            "ui/properties.py",
            "ui/bake.py",
            "ui/overlay.py",
        ):
            self.assertIn(name, self.names)

    def test_nothing_else_is_in_it(self):
        self.assertEqual(
            self.names,
            sorted(p.as_posix() for p in build_extension.package_files()),
        )
        for name in self.names:
            self.assertNotIn("__pycache__", name)
            self.assertFalse(name.endswith(".pyc"), name)
            self.assertFalse(name.startswith("tests/"), name)

    def test_the_manifest_in_the_archive_is_the_shipped_one(self):
        with zipfile.ZipFile(self.archive) as zf:
            packaged = tomllib.loads(zf.read("blender_manifest.toml").decode("utf-8"))
        self.assertEqual(packaged, build_extension.manifest())
        self.assertEqual(packaged["blender_version_min"], "5.2.2")

    def test_two_builds_of_the_same_tree_are_identical(self):
        again = build_extension.build(self.work / "again")
        self.assertEqual(again.read_bytes(), self.archive.read_bytes())


_SKIP = blender_env.blender_binary()[1]


@unittest.skipIf(_SKIP is not None, _SKIP or "")
class Installs(unittest.TestCase):
    """The acceptance criterion: a built zip installs in the installed Blender."""

    def setUp(self):
        self.binary = blender_env.blender_binary()[0]
        self.work = Path(
            self.enterContext(tempfile.TemporaryDirectory(prefix="mocap-install-"))
        )
        self.archive = build_extension.build(self.work / "dist")
        # A throwaway resources directory: installing must not touch a real configuration.
        self.resources = self.work / "userres"
        self.resources.mkdir()
        self.env = dict(os.environ, BLENDER_USER_RESOURCES=str(self.resources))

    def blender(self, *args, timeout=600):
        return subprocess.run(
            [self.binary, *args],
            capture_output=True,
            text=True,
            env=self.env,
            cwd=self.work,
            timeout=timeout,
        )

    def test_blender_validates_the_archive(self):
        result = self.blender("--command", "extension", "validate", str(self.archive))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_the_archive_installs_and_comes_up_enabled(self):
        install = self.blender(
            "--command",
            "extension",
            "install-file",
            "-r",
            "user_default",
            "--enable",
            str(self.archive),
        )
        self.assertEqual(install.returncode, 0, install.stdout + install.stderr)
        self.assertIn("mocap_blender", install.stdout)
        installed = self.resources / "extensions" / "user_default" / "mocap_blender"
        self.assertTrue((installed / "blender_manifest.toml").is_file())

        script = self.work / "check.py"
        script.write_text(CHECK)
        check = self.blender(
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            ",".join(str(p) for p in protocol.PROTOCOL_VERSION),
        )
        self.assertEqual(
            check.returncode,
            0,
            f"the installed extension failed:\n{check.stdout[-4000:]}\n{check.stderr[-4000:]}",
        )
        self.assertIn("INSTALL-OK", check.stdout, check.stderr[-4000:])

        removal = self.blender("--command", "extension", "remove", "mocap_blender")
        self.assertEqual(removal.returncode, 0, removal.stdout + removal.stderr)


class SkipIsExplained(unittest.TestCase):
    def test_the_reason_is_recorded(self):
        if _SKIP is None:
            self.skipTest("the extension install can be checked in this environment")
        sys.stderr.write(f"\nextension install check skipped: {_SKIP}\n")


if __name__ == "__main__":
    unittest.main()
