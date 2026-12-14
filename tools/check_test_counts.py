#!/usr/bin/env python3
"""Run the test suites and check `docs/status.md`'s figures against what they measured.

status.md publishes a passing-test count per crate, a workspace total and the addon suite's
figures. Those numbers are the document's most checkable claim and the first thing a landing
makes stale: three of them had drifted by 1-9 before this tool existed, each because a landing
updated one copy of a number and not the other.

**The counts are measured, never counted from source.** Grepping `#[test]` gets the wrong
answer in two directions at once -- it counts ignored tests as passing and misses doctests
entirely -- which is exactly how a hand audit of this repo concluded there were two ignored
tests where a real run reports three, the third being an ignored doc example in
`mocap-data/src/conformance.rs`. Only a run knows.

**The Rust suite runs per package, not once over the workspace.** `cargo test --workspace`
prints `Running tests/protocol.rs (target/debug/deps/protocol-HASH)` for both `mocap-core`'s
and `mocap-daemon`'s integration test of that name, and nothing in the line says which package
it belongs to, so attributing a workspace run means guessing. One `cargo test -p` per crate
cannot be ambiguous. It is not slower in any way that matters: the compile is shared and the
same tests run either way.

    python3 tools/check_test_counts.py                        # Rust only
    python3 tools/check_test_counts.py --python-log addon.log # and the addon figures
    python3 tools/check_test_counts.py --show                 # print measurements, check nothing

A mismatch prints both numbers and the line to change. This tool replaces a bare
`cargo test --workspace` in CI, because it runs the same tests and then checks what the docs
say about them.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / "docs" / "status.md"

RESULT = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored")
#: `| `mocap-core` | 240 | ...` -- the crate table's name and count cells.
CRATE_ROW = re.compile(r"^\|\s*`(mocap-[a-z]+)`\s*\|\s*(\d+)\s*\|")
TOTAL = re.compile(r"Workspace total: \*\*(\d+)\*\* Rust tests")
#: status.md spells this one as a word.
IGNORED = re.compile(r"Rust tests[^.]*?,\s*(?:all passing,\s*)?([a-z]+|\d+) ignored", re.S)
PY_TOTAL = re.compile(r"\*\*(\d+)\*\* Python tests")
PY_SECTION = re.compile(r"run_tests\.py`\s*—\s*\*\*(\d+)\*\* tests, (\d+) skipped")
PY_RAN = re.compile(r"^Ran (\d+) tests", re.M)
#: The addon suite skips more when Blender is absent, so its skip figure is only comparable
#: against a run that had one. This is what an absent-Blender skip prints.
PY_NO_BLENDER = re.compile(r"skipped: no Blender on PATH", re.M)
PY_OK = re.compile(r"^OK(?: \(skipped=(\d+)\))?", re.M)
WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split()
)}


def crates() -> list[str]:
    return sorted(p.name for p in (ROOT / "crates").iterdir() if p.is_dir())


def measure(crate: str) -> tuple[int, int, int]:
    """Passing, failing and ignored tests for one package."""
    proc = subprocess.run(
        ["cargo", "test", "-p", crate, "--no-fail-fast"],
        cwd=ROOT, capture_output=True, text=True,
    )
    found = RESULT.findall(proc.stdout)
    if not found:
        print(proc.stdout[-3000:], file=sys.stderr)
        raise SystemExit(f"{crate}: no test results in the output")
    passed = sum(int(p) for p, _, _ in found)
    failed = sum(int(f) for _, f, _ in found)
    ignored = sum(int(i) for _, _, i in found)
    return passed, failed, ignored


def claimed() -> dict:
    text = STATUS.read_text()
    rows = {m.group(1): int(m.group(2)) for m in
            (CRATE_ROW.match(line) for line in text.splitlines()) if m}
    total = TOTAL.search(text)
    ign = IGNORED.search(text)
    py = PY_TOTAL.search(text)
    sect = PY_SECTION.search(text)
    raw = ign.group(1) if ign else None
    return {
        "per_crate": rows,
        "total": int(total.group(1)) if total else None,
        "ignored": (int(raw) if raw and raw.isdigit() else WORDS.get(raw)) if raw else None,
        "python": int(py.group(1)) if py else None,
        "python_section": (int(sect.group(1)), int(sect.group(2))) if sect else None,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--python-log", type=Path,
        help="an addon-suite run to check the Python figures against",
    )
    ap.add_argument("--show", action="store_true", help="print measurements without checking")
    args = ap.parse_args(argv)

    errors: list[str] = []
    want = claimed()

    measured, ignored_total = {}, 0
    for crate in crates():
        passed, failed, ignored = measure(crate)
        measured[crate] = passed
        ignored_total += ignored
        # flushed: redirected into a CI log this is a multi-minute step, and a silent
        # one looks hung rather than busy.
        print(
            f"{crate:16} {passed:5} passed {failed:3} failed {ignored:3} ignored",
            flush=True,
        )
        if failed:
            errors.append(f"{crate}: {failed} failing test(s)")

    if args.show:
        print(f"\ntotal {sum(measured.values())} passed, {ignored_total} ignored")
        return 0

    for crate, n in measured.items():
        if crate not in want["per_crate"]:
            errors.append(f"docs/status.md: no crate-table row for {crate} (measured {n})")
        elif want["per_crate"][crate] != n:
            errors.append(
                f"docs/status.md: {crate} row says {want['per_crate'][crate]} tests, measured {n}"
            )
    for crate in want["per_crate"]:
        if crate not in measured:
            errors.append(f"docs/status.md: crate-table row for {crate}, which is not a crate")

    total = sum(measured.values())
    if want["total"] is None:
        errors.append("docs/status.md: no 'Workspace total: **N** Rust tests' to check")
    elif want["total"] != total:
        errors.append(f"docs/status.md: workspace total says {want['total']}, measured {total}")
    if want["ignored"] is None:
        errors.append("docs/status.md: no ignored-test count to check")
    elif want["ignored"] != ignored_total:
        errors.append(
            f"docs/status.md: says {want['ignored']} ignored, measured {ignored_total}"
        )

    if args.python_log:
        log = args.python_log.read_text()
        ran, ok = PY_RAN.search(log), PY_OK.search(log)
        if not ran or not ok:
            errors.append(
                f"{args.python_log}: no 'Ran N tests' / 'OK' summary; did the suite pass?"
            )
        else:
            n, skipped = int(ran.group(1)), int(ok.group(1) or 0)
            headless = bool(PY_NO_BLENDER.search(log))
            note = " (no Blender: skip count not comparable)" if headless else ""
            print(f"{'addon suite':16} {n:5} tests  {skipped:3} skipped{note}")
            if want["python"] != n:
                errors.append(f"docs/status.md: says {want['python']} Python tests, measured {n}")
            # The skip figure is a claim about a run that *had* a Blender -- "six skips mean
            # every guarded session actually ran". Without one the suite skips those sessions
            # too, so the number is not the same number. Report it unchecked rather than
            # failing on a difference that is the environment, or passing as if it matched.
            if headless:
                print(
                    "note: the skip figure needs a Blender-equipped run to check; "
                    f"docs/status.md claims {want['python_section']}",
                    file=sys.stderr,
                )
            elif want["python_section"] != (n, skipped):
                errors.append(
                    f"docs/status.md: the Blender addon section says {want['python_section']}, "
                    f"measured ({n}, {skipped})"
                )

    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print(f"\ntest counts ok: {total} passing, {ignored_total} ignored")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
