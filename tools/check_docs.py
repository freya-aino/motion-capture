#!/usr/bin/env python3
"""Keep the specs honest: every crate documents itself and every relative markdown link resolves.

A crate's documentation lives in exactly one file. It starts as `SPEC.md`, carrying the
missing-work registry the integration plan orders. When the crate's registry first empties the
spec becomes `README.md` and the SPEC is deleted: the document has stopped being a contract about
work still to do and become a description of what is there. Both at once would be two homes for
the same truth, so it is an error. Either way the file carries the
`Status · Owner · Last revised` header, because a reader needs to know how stale it is and who
answers for it whichever name it goes under.

**That transform is one-way, and the one-way-ness was learnt rather than designed.** The rule
first read "while work is outstanding that file is `SPEC.md`", which made the name a function of
the registry's current contents -- so filing a single item against a finished crate renamed its
documentation, and landing that item renamed it back. `mocap-core` crossed that boundary four
times in two days: `CORE-11` emptied it, `ADD-2` filed `CORE-12`, `CORE-12` landed, `IO-6` filed
`CORE-13`, `CORE-13` landed. Each crossing is a repository-wide edit, because every inbound link
names the file. A document should not change its name because one item was filed against it for an
afternoon, so a `README.md` may carry a registry: the name says "this crate has been complete at
least once", which is a fact that cannot be undone, rather than "this crate has nothing
outstanding", which flips. This script therefore checks that a crate has exactly one of the two
files and never inspects which rows are in it.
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
