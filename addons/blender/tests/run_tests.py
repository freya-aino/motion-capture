#!/usr/bin/env python3
"""The addon's test runner: plain CPython, stdlib `unittest`, no Blender, no pytest.

    python3 addons/blender/tests/run_tests.py

It puts `addons/blender` (for `mocap_blender`), this directory (for `mock_daemon`) and
`tests/stubs` (for the `bpy` stand-in) on `sys.path`, then discovers `test_*.py` here.

Options are forwarded to `unittest`, so a single module or test still works:

    python3 addons/blender/tests/run_tests.py -v test_cbor
    python3 addons/blender/tests/run_tests.py test_client.Handshake
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDON_ROOT = HERE.parent

for path in (ADDON_ROOT, HERE, HERE / "stubs"):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def main(argv: list[str]) -> int:
    if argv and not argv[0].startswith("-"):
        program = unittest.main(module=None, argv=["run_tests", *argv], exit=False)
        return 0 if program.result.wasSuccessful() else 1
    verbosity = 2 if "-v" in argv or "--verbose" in argv else 1
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
