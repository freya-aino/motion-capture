#!/usr/bin/env python3
"""Keep the specs honest: every crate has a SPEC.md and every relative markdown link resolves."""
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
        if crate.is_dir() and not (crate / "SPEC.md").exists():
            errors.append(f"{crate.relative_to(ROOT)} has no SPEC.md")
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
        is_spec = md.name == "SPEC.md" or rel.parts[0] == "docs"
        if is_spec and md.name != "README.md" and not REQUIRED_FRONT.search(text):
            errors.append(f"{rel}: missing 'Status · Owner · Last revised' header")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print("docs ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
