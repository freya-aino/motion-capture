#!/usr/bin/env python3
"""Keep the specs honest: every crate documents itself and every relative markdown link resolves.

A crate's documentation lives in exactly one file. While work is outstanding that file is
`SPEC.md`, which carries the missing-work registry the integration plan orders. When a crate's
registry empties, the spec becomes `README.md` and the SPEC is deleted: the document stops being a
contract about work still to do and becomes a description of what is there. Both at once would be
two homes for the same truth, so it is an error. Either way the file carries the
`Status · Owner · Last revised` header, because a reader needs to know how stale it is and who
answers for it whichever name it goes under.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
SKIP = {"legacy", "target", ".git", "node_modules"}
REQUIRED_FRONT = re.compile(r"^Status: .+ · Owner: .+ · Last revised: \d{4}-\d{2}-\d{2}$", re.M)


def markdown_files():
    for p in ROOT.rglob("*.md"):
        if not SKIP & set(p.relative_to(ROOT).parts):
            yield p


def main() -> int:
    errors = []
    for crate in sorted((ROOT / "crates").iterdir()):
        if not crate.is_dir():
            continue
        spec, readme = (crate / "SPEC.md").exists(), (crate / "README.md").exists()
        if not spec and not readme:
            errors.append(f"{crate.relative_to(ROOT)} has no SPEC.md or README.md")
        elif spec and readme:
            errors.append(
                f"{crate.relative_to(ROOT)} has both SPEC.md and README.md; a converted spec "
                "replaces its SPEC.md, it does not sit beside it"
            )
    for md in markdown_files():
        rel = md.relative_to(ROOT)
        text = md.read_text()
        in_fence = False
        for line in text.splitlines():
            if line.startswith("```"):
                in_fence = not in_fence
            if in_fence:
                continue
            for target in LINK.findall(line):
                if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                    continue
                path = target.split("#")[0]
                if path and not (md.parent / path).resolve().exists():
                    errors.append(f"{rel}: broken link {target}")
        # A crate's own doc needs the header under either name; docs/README.md is an index.
        needs_header = (
            md.name == "SPEC.md"
            or (rel.parts[0] == "crates" and len(rel.parts) == 3)
            or (rel.parts[0] == "docs" and md.name != "README.md")
        )
        if needs_header and not REQUIRED_FRONT.search(text):
            errors.append(f"{rel}: missing 'Status · Owner · Last revised' header")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print("docs ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
