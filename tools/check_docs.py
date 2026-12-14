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


ITEM = re.compile(
    r"`((?:CORE|RIG|PHY|RL|STY|RET|NN|BURN|VIS|DATA|TRAIN|IO|DMN|CLI|ADD)-\d+)`"
)
PLAN = "docs/integration-plan.md"
#: Ids a spec names deliberately without them being open work: a renamed or absorbed item
#: discussed in the past tense, or a placeholder for an id that does not exist yet. Each needs
#: a reason, because the point of the check is that an unordered id is work nobody ordered.
EXEMPT = {
    "PHY-7": "absorbed: its finding closed inside mocap-physics' SPEC, the row retired with it",
    "CORE-14": "a placeholder for a future id, named by mocap-core's README to say the registry "
    "stays in that file",
}


def spec_files():
    """Every document that can carry a work-item id."""
    yield from sorted(ROOT.glob("docs/*.md"))
    yield from sorted(ROOT.glob("docs/research/*.md"))
    yield from sorted(ROOT.glob("crates/*/SPEC.md"))
    yield from sorted(ROOT.glob("crates/*/README.md"))
    yield ROOT / "addons" / "blender" / "SPEC.md"


def plan_section(lines, heading):
    """The rows of one `##` section of the integration plan, as first-cell id sets."""
    start = next(i for i, l in enumerate(lines) if l.startswith(heading))
    ids, duplicated = [], []
    for l in lines[start + 1 :]:
        if l.startswith("## ") and not l.startswith(heading):
            break
        if l.startswith("|"):
            for found in ITEM.findall(l.split("|")[1]):
                if found in ids:
                    duplicated.append(found)
                ids.append(found)
    return ids, duplicated


def registry_rows(doc):
    """The ids filed in a component's own **Missing work** table."""
    lines = doc.read_text().splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == "## Missing work")
    except StopIteration:
        return set()
    out = set()
    for l in lines[start + 1 :]:
        if l.startswith("## "):
            break
        if l.startswith("|"):
            out |= set(ITEM.findall(l.split("|")[1]))
    return out


def check_registry(errors):
    """The work registry is the ordering spine: every id is ordered, once, by one owner.

    Three ways it goes wrong, all of them seen in this repo. An id is **ordered** if the plan
    carries it in its appendix (outstanding) or in Progress (landed); referenced and ordered
    nowhere means work nobody planned -- `BURN-8` sat in open-questions' prose alone. An id
    **twice in the appendix** has two owners and two acceptance criteria, which the plan's own
    "one id, one owner" rule forbids -- a copy of `RL-5` was filed under `NN-1`, depending on
    itself. And an id **filed in a crate's registry but absent from the appendix** is work with
    a criterion but no phase, so nothing says when it happens.
    """
    lines = (ROOT / PLAN).read_text().splitlines()
    appendix, duplicated = plan_section(lines, "## Appendix")
    progress, _ = plan_section(lines, "## Progress")
    for dup in sorted(set(duplicated)):
        errors.append(f"{PLAN}: {dup} appears twice in the appendix; one id, one owner")
    ordered = set(appendix) | set(progress)
    referenced = {}
    for doc in spec_files():
        if not doc.exists():
            continue
        for found in ITEM.findall(doc.read_text()):
            referenced.setdefault(found, doc.relative_to(ROOT).as_posix())
    for found, where in sorted(referenced.items()):
        if found not in ordered and found not in EXEMPT:
            errors.append(
                f"{where}: {found} is referenced but ordered nowhere -- file it in "
                f"{PLAN}'s appendix (outstanding) or Progress (landed), or exempt it with a reason"
            )
    for crate in sorted((ROOT / "crates").iterdir()):
        if not crate.is_dir():
            continue
        for doc in (crate / "SPEC.md", crate / "README.md"):
            if not doc.exists():
                continue
            for found in sorted(registry_rows(doc) - set(appendix)):
                errors.append(
                    f"{doc.relative_to(ROOT)}: {found} is filed as missing work but is not in "
                    f"{PLAN}'s appendix, so nothing orders it"
                )


#: A crate named in the first cell of a markdown table row, either bare or as a link.
TABLE_CRATE = re.compile(r"^\|\s*(?:\[)?`?(mocap-[a-z]+)`?(?:\])?[^|]*\|")


def check_crate_tables(errors):
    """Every crate appears in the two tables that are supposed to enumerate all of them.

    architecture.md's table is where each crate's permitted dependencies are declared and
    docs/README.md's index is how a reader finds its spec, so a crate missing from either is
    invisible exactly where it matters. `mocap-burn` was absent from the first.

    This reads table **rows**, not the whole file. A document-wide substring test passes with
    the row deleted, because these documents also name their crates in prose -- which is how
    the first version of this check sat green against a tree with the row removed by hand.
    """
    for rel, what in (
        ("docs/architecture.md", "the crate table"),
        ("docs/README.md", "the component index"),
    ):
        rows = set()
        for line in (ROOT / rel).read_text().splitlines():
            found = TABLE_CRATE.match(line)
            if found:
                rows.add(found.group(1))
        for crate in sorted((ROOT / "crates").iterdir()):
            if crate.is_dir() and crate.name not in rows:
                errors.append(f"{rel}: {crate.name} is missing from {what}")


RETRACTED = "docs/retracted.md"
#: A row of docs/retracted.md: pattern, why, and the files allowed to quote it.
RETRACTED_ROW = re.compile(r"^\|\s*`(.+?)`\s*\|(.+?)\|(.*?)\|\s*$")


def quoted(line, hit):
    """Is this occurrence inside double quotes, i.e. cited rather than asserted?

    These specs retract wording by quoting it -- `the earlier "no Vulkan ICD" wording was
    wrong` -- and that sentence is copied into six files. Without this, the check's own
    evidence is its loudest failure, and the allowlist needed to silence it would cover so
    many files that the check would no longer be checking them.
    """
    before, after = line[: hit.start()], line[hit.end() :]
    if before.count('"') % 2 == 1:
        return True  # an odd number of quotes before it: we are inside a quoted span
    if "~~" in before and "~~" in after:
        return True  # struck through: this repo's own markup for a claim it has withdrawn
    return before.rstrip().endswith("\u201c") and after.lstrip().startswith("\u201d")


def check_retracted(errors):
    """Wording this workspace measured and withdrew must not survive anywhere else.

    The specs retract claims explicitly -- "the earlier X wording was wrong", "is withdrawn" --
    and a retraction only holds where the old wording is gone. The `NN-2` correction landed in
    four files and missed two, which is what this exists to catch. docs/retracted.md carries
    the patterns and, per row, the files that may still quote one because they are where the
    retraction is recorded.
    """
    doc = ROOT / RETRACTED
    if not doc.exists():
        errors.append(f"{RETRACTED} is missing; the retracted-wording check has nothing to read")
        return
    rules = []
    for line in doc.read_text().splitlines():
        found = RETRACTED_ROW.match(line)
        if not found or found.group(1) in ("Pattern", "---"):
            continue
        allowed = {a.strip(" `") for a in found.group(3).split(",") if a.strip()}
        # A markdown table cell must escape its pipes, so `a\|b` reaches us meaning
        # alternation, not a literal pipe. Undo that before compiling or the alternation
        # silently becomes a character nothing matches.
        raw = found.group(1).replace(r"\|", "|")
        try:
            rules.append((raw, re.compile(raw, re.I), allowed))
        except re.error as exc:
            errors.append(f"{RETRACTED}: {found.group(1)!r} is not a regular expression ({exc})")
    if not rules:
        errors.append(f"{RETRACTED}: no patterns found; the table's format must have changed")
    for spec in spec_files():
        if not spec.exists():
            continue
        rel = spec.relative_to(ROOT).as_posix()
        if rel == RETRACTED:
            continue  # the table states every pattern it defines
        in_fence = False
        for line_no, line in enumerate(spec.read_text().splitlines(), 1):
            if line.startswith("```"):
                in_fence = not in_fence
                continue
            # A fence is a command or transcribed output -- `gpu_smoke`'s own diagnostic names
            # both causes, correctly -- and prose must not be edited to contradict a program.
            if in_fence:
                continue
            for raw, pattern, allowed in rules:
                if rel in allowed:
                    continue
                for hit in pattern.finditer(line):
                    if quoted(line, hit):
                        continue  # a citation: these specs retract wording by quoting it
                    errors.append(
                        f"{rel}:{line_no}: retracted wording {raw!r} asserted -- see "
                        f"{RETRACTED}; fix the claim, quote it if you are citing the "
                        f"retraction, or add this file to that row's 'Allowed in'"
                    )
                    break


#: `<!-- absent: mocap-physics::RapierBackend -->` -- the claim is that this symbol does not
#: exist, so the check fails when it starts to.
ABSENT = re.compile(r"<!--\s*absent:\s*(mocap-[a-z]+)::([A-Za-z_][A-Za-z0-9_]*)\s*-->")
#: `<!-- pinned-by: some_test_name -->` -- the claim is asserted by that test, so the check
#: fails when the test is renamed or deleted and the citation stops meaning anything.
PINNED = re.compile(r"<!--\s*pinned-by:\s*([A-Za-z_][A-Za-z0-9_]*)\s*-->")
#: What counts as defining a symbol in Rust.
RUST_DEF = r"\b(?:fn|struct|enum|trait|type|const|static|mod|union)\s+{}\b"


def check_claims(errors):
    """Tagged claims about the code, checked against the code.

    Two tags, both opt-in, because **blanket citation-checking was measured and rejected**:
    of 462 snake_case identifiers the specs cite, 172 resolve to no definition, and almost
    none of those are stale. They are bone names (`foot_l`, `upper_chest`), serde field names
    (`value_coef`, `max_buffer_size`), dataset annotation keys (`joints_vis`) and Blender's own
    API (`matrix_local`). A check needing 172 exemptions is an exemption list with a check
    attached, so instead a spec opts a claim in:

    * `<!-- absent: <crate>::<Symbol> -->` beside a claim that something is unwritten. The
      check fails when the symbol appears, because that is when the claim stops being true.
      `export_weights() -> FoldedWeights` was documented as unwritten for as long as it took
      someone to read the trainer.
    * `<!-- pinned-by: <test> -->` beside a claim a test asserts. The check fails when the
      test is gone, so a renamed test cannot leave the sentence it justified standing alone.
      `export --mode live exits 3 by design` outlived the test that made it true.

    Tags go on the rows that have already gone stale once, not on everything. A spec may
    discuss a renamed test in the past tense -- four do -- and that stays prose, untagged.
    """
    defined = {}
    for crate in sorted((ROOT / "crates").iterdir()):
        if crate.is_dir():
            defined[crate.name] = "\n".join(
                f.read_text(errors="ignore") for f in sorted(crate.rglob("*.rs"))
            )
    tests = set()
    for f in sorted(ROOT.glob("crates/*/**/*.rs")):
        tests |= set(re.findall(r"#\[(?:tokio::)?test\]\s*(?:#\[[^\]]*\]\s*)*(?:async\s+)?fn\s+([a-z0-9_]+)", f.read_text(errors="ignore")))
    for f in sorted(ROOT.glob("addons/blender/**/*.py")):
        tests |= set(re.findall(r"^\s*def (test_[A-Za-z0-9_]+)", f.read_text(errors="ignore"), re.M))

    for spec in spec_files():
        if not spec.exists():
            continue
        rel = spec.relative_to(ROOT).as_posix()
        for line_no, line in enumerate(spec.read_text().splitlines(), 1):
            for crate, symbol in ABSENT.findall(line):
                if crate not in defined:
                    errors.append(f"{rel}:{line_no}: absent: names {crate}, which is not a crate")
                elif re.search(RUST_DEF.format(re.escape(symbol)), defined[crate]):
                    errors.append(
                        f"{rel}:{line_no}: this claims {crate}::{symbol} does not exist, and it "
                        f"now does -- the claim of absence is stale"
                    )
            for test in PINNED.findall(line):
                if test not in tests:
                    errors.append(
                        f"{rel}:{line_no}: pinned-by names {test}, which is not a test -- "
                        f"renamed or deleted, so the claim it justified is unsupported"
                    )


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
    check_registry(errors)
    check_crate_tables(errors)
    check_retracted(errors)
    check_claims(errors)
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print("docs ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
