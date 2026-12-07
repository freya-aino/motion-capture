#!/usr/bin/env python3
"""Build the addon as a Blender extension zip, with the version tied to the protocol.

    python3 addons/blender/tools/build_extension.py [--output-dir DIR] [--validate]

Plain CPython and the standard library, like the addon and its tests: Blender is only needed
for `--validate`, which runs `blender --command extension validate` on the built archive.

The version tie, and why it is a build-time refusal
---------------------------------------------------
`addons/blender/SPEC.md` ("Packaging and install") requires the extension's version to be tied
to the protocol version. The rule here is the strictest one that is still meaningful:

    the manifest's `version` is `<protocol major>.<protocol minor>.<addon revision>`

so `protocol.PROTOCOL_VERSION == (0, 2)` demands `0.2.z`. `check_version_tie` refuses anything
else and `build` calls it first, so a protocol bump cannot ship as an extension claiming the
old one. The reason this is a *build* refusal rather than a runtime check: by the time a user
has the zip the version is what their extensions list shows and what an update is decided on,
and the handshake compatibility rule (`protocol.compatible`, the major alone) means a wrong
major is exactly the case where an upgrade is not optional.

What is in the archive
----------------------
The package's own files, at the root of the zip -- the layout `blender --command extension
build` produces -- with `__pycache__`, `*.pyc` and anything outside `mocap_blender/` left out.
Nothing is generated or rewritten: the shipped manifest is the manifest.

Entries are written in sorted order with a fixed timestamp, so two builds of the same tree
produce byte-identical archives and a rebuild is a no-op rather than a new artefact.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ADDON_ROOT / "mocap_blender"
MANIFEST = PACKAGE / "blender_manifest.toml"

if str(ADDON_ROOT) not in sys.path:
    sys.path.insert(0, str(ADDON_ROOT))

from mocap_blender.protocol import PROTOCOL_VERSION  # noqa: E402 - after the path is set up

__all__ = [
    "VersionTieError",
    "PROTOCOL_VERSION",
    "manifest",
    "manifest_version",
    "parse_version",
    "check_version_tie",
    "archive_name",
    "package_files",
    "build",
    "validate",
    "main",
]

#: Excluded from the archive: build artefacts of running the tests, not part of the extension.
EXCLUDED_DIRS = ("__pycache__",)
EXCLUDED_SUFFIXES = (".pyc", ".pyo")

#: Fixed DOS timestamp for every entry (1980-01-01), so a build is reproducible.
_EPOCH = (1980, 1, 1, 0, 0, 0)


class VersionTieError(Exception):
    """The manifest's version does not state the protocol version the addon speaks."""


def manifest(path: Path = MANIFEST) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def parse_version(text: str) -> tuple[int, ...]:
    """`"0.2.0"` -> `(0, 2, 0)`; anything not three plain integers is an error."""
    parts = text.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise VersionTieError(f"version {text!r} is not <major>.<minor>.<revision>")
    return tuple(int(p) for p in parts)


def manifest_version(path: Path = MANIFEST) -> tuple[int, ...]:
    return parse_version(manifest(path)["version"])


def check_version_tie(version, protocol=PROTOCOL_VERSION) -> None:
    """Raise `VersionTieError` unless `version[:2] == protocol`.

    Both directions matter. A protocol **major** bump with an unmoved addon version would ship
    an extension that cannot handshake with the daemon it names; a protocol minor bump with an
    unmoved version would ship one whose message vocabulary is not the one its version claims.
    """
    version = tuple(version)
    protocol = tuple(protocol)
    if version[: len(protocol)] != protocol:
        want = ".".join(str(p) for p in protocol)
        have = ".".join(str(p) for p in version)
        raise VersionTieError(
            f"the addon version {have} does not state protocol {want}: set the manifest's "
            f"version to {want}.<revision> (and raise the revision), or correct "
            f"protocol.PROTOCOL_VERSION"
        )


def archive_name(path: Path = MANIFEST) -> str:
    """`{id}-{version}.zip`, the name `blender --command extension build` would pick."""
    data = manifest(path)
    return f"{data['id']}-{data['version']}.zip"


def package_files(package: Path = PACKAGE) -> list[Path]:
    """Every shipped file, as a path relative to the package, in sorted order."""
    out = []
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(package)
        if set(relative.parts) & set(EXCLUDED_DIRS) or relative.suffix in EXCLUDED_SUFFIXES:
            continue
        out.append(relative)
    return out


def build(output_dir: Path, package: Path = PACKAGE) -> Path:
    """Write the extension zip into `output_dir` and return its path."""
    check_version_tie(manifest_version(package / "blender_manifest.toml"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / archive_name(package / "blender_manifest.toml")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for relative in package_files(package):
            info = zipfile.ZipInfo(relative.as_posix(), date_time=_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, (package / relative).read_bytes())
    return target


def validate(archive: Path, blender: str = "blender") -> None:
    """Run Blender's own manifest validation over the built archive."""
    result = subprocess.run(
        [blender, "--command", "extension", "validate", str(archive)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"{blender} refused the package:\n{result.stdout.strip()}\n{result.stderr.strip()}"
        )
    sys.stdout.write(result.stdout)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(ADDON_ROOT / "dist"))
    parser.add_argument(
        "--validate",
        action="store_true",
        help="also run `blender --command extension validate` on the archive",
    )
    parser.add_argument("--blender", default="blender", help="Blender to validate with")
    args = parser.parse_args(argv)
    try:
        archive = build(Path(args.output_dir))
    except VersionTieError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.validate:
        validate(archive, args.blender)
    print(archive)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
