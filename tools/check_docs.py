#!/usr/bin/env python3
"""Keep the specs honest: every crate documents itself and every relative markdown link resolves.

It also checks the two id spaces the specs are held together by. **Work items** must be ordered
once by one owner (`check_registry`). **Decisions** must be records under `docs/adr/` with a
status, listed in their index, with supersession pointing both ways and gates naming work the
plan actually orders -- and no work item may be landed while a decision it depends on is still
`proposed` (`check_decisions`). That last rule is the one with history: four decisions sat
recorded as open while the items depending on them had landed, with the real answers written out
in prose elsewhere in the same file.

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
    yield from sorted(ROOT.glob("docs/adr/*.md"))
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

    The appendix also has to stay true the other way. An id **in the appendix that no Missing
    work table files** is listed as outstanding with nothing outstanding behind it: either it
    landed and nobody moved it, or its criterion was lost. On 2026-12-15, 73 of the appendix's
    105 rows had landed, `CLI-11` among them: its Progress row was claimed in a commit message
    and never written, and the ordering rule above was then satisfied by refiling it as
    outstanding. An id may sit in both tables only while its owner still files part of it.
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
    filed = set()
    for crate in sorted((ROOT / "crates").iterdir()):
        if not crate.is_dir():
            continue
        for doc in (crate / "SPEC.md", crate / "README.md"):
            if not doc.exists():
                continue
            rows = registry_rows(doc)
            filed |= rows
            for found in sorted(rows - set(appendix)):
                errors.append(
                    f"{doc.relative_to(ROOT)}: {found} is filed as missing work but is not in "
                    f"{PLAN}'s appendix, so nothing orders it"
                )
    filed |= registry_rows(ROOT / "addons" / "blender" / "SPEC.md")
    for found in sorted(set(appendix) - filed - EXEMPT.keys()):
        if found in progress:
            errors.append(
                f"{PLAN}: {found} is in the appendix as outstanding, but Progress files it as "
                f"landed and no Missing work table still files any of it: remove the row"
            )
        else:
            errors.append(
                f"{PLAN}: {found} is in the appendix as outstanding, but no Missing work table "
                f"files it: it landed without a Progress row, or its criterion was lost"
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



#: A decision id, wherever a spec cites one.
DECISION = re.compile(r"`?\bDEC-(\d+)\b`?")

#: The directory of decision records, and the index that must list every one of them.
ADR = "docs/adr"
ADR_INDEX = "docs/adr/README.md"

#: A record's own file name: the id it is cited by, zero-padded, then a slug.
ADR_NAME = re.compile(r"^dec-(\d+)-[a-z0-9-]+\.md$")

#: The closed set of statuses a record may declare. `proposed` is framed but not taken;
#: `superseded` must name the record that replaced it; `withdrawn` means the question stopped
#: existing, which is not the same as answering it.
STATUSES = {"proposed", "taken", "superseded", "withdrawn"}

#: The record's second header line. `Gates` is the load-bearing field: it names the work items
#: the decision blocks, which is what lets a decision's status be checked against the state of
#: the work that cites it.
ADR_FIELDS = re.compile(
    r"^Decided: (?P<decided>[^·]+?) · Gates: (?P<gates>[^·]+?) · "
    r"Supersedes: (?P<supersedes>[^·]+?) · Superseded-by: (?P<superseded_by>.+?)$",
    re.M,
)
ADR_STATUS = re.compile(r"^Status: (?P<status>[a-z]+) · Owner: ", re.M)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def decision_records():
    """Every decision record, as `{id: (path, text)}`, keyed by the number it is cited by."""
    out = {}
    for doc in sorted((ROOT / ADR).glob("*.md")):
        if doc.name == "README.md":
            continue
        found = ADR_NAME.match(doc.name)
        if found:
            out[int(found.group(1))] = (doc, doc.read_text())
    return out


def check_decisions(errors):
    """A decision is a record with a status, and the work citing it must agree.

    Decisions used to be a table inside open-questions.md, and the one thing no document
    checked. Four rows went stale in the direction that matters -- `DEC-1`, `DEC-6`, `DEC-7`
    and `DEC-8` carried no sign of having been taken while `PHY-1`, `VIS-3`, `CORE-2` and
    `CORE-1` had already landed against them, with the answers written out in prose elsewhere
    in the same file. Three more (`DEC-12`..`DEC-14`) existed in that table and nowhere else:
    not in the plan, not in a phase, not cited by the components they blocked.

    The rules here are the ones work items already had -- resolve, once, with an owner -- plus
    the one that catches staleness by itself: an item cannot be landed while a decision it
    depends on is still `proposed`. See docs/adr/dec-15-decision-records.md, which is the
    decision to have these records at all.
    """
    plan_lines = (ROOT / PLAN).read_text().splitlines()
    appendix_items, _ = plan_section(plan_lines, "## Appendix")
    progress_items, _ = plan_section(plan_lines, "## Progress")
    ordered_items = set(appendix_items) | set(progress_items)

    records = decision_records()
    if not records:
        errors.append(f"{ADR}: no decision records; the register cannot be empty")
        return
    for doc in sorted((ROOT / ADR).glob("*.md")):
        if doc.name != "README.md" and not ADR_NAME.match(doc.name):
            errors.append(
                f"{ADR}/{doc.name}: not named dec-<nn>-<slug>.md, so nothing ties it to the id "
                "it is cited by"
            )

    # Every id a spec cites resolves to exactly one record. A citation with no record is the
    # `DEC-12`..`DEC-14` failure: an id that reads as a reference and points at nothing.
    cited = {}
    for doc in spec_files():
        if not doc.exists():
            continue
        for found in DECISION.findall(doc.read_text()):
            cited.setdefault(int(found), doc.relative_to(ROOT).as_posix())
    for num, where in sorted(cited.items()):
        if num not in records:
            errors.append(
                f"{where}: DEC-{num} is cited but has no record in {ADR}/ -- write one, or stop "
                "citing an id that resolves to nothing"
            )

    statuses, supersedes, superseded_by = {}, {}, {}
    for num, (doc, text) in sorted(records.items()):
        rel = doc.relative_to(ROOT).as_posix()
        heading = text.splitlines()[0] if text else ""
        if not heading.startswith(f"# DEC-{num} "):
            errors.append(f"{rel}: first line must be '# DEC-{num} <title>', not {heading!r}")
        found = ADR_STATUS.search(text)
        if not found:
            errors.append(f"{rel}: no 'Status: <status> · Owner: ...' line")
            continue
        status = found.group("status")
        statuses[num] = status
        if status not in STATUSES:
            errors.append(
                f"{rel}: status {status!r} is not one of {'/'.join(sorted(STATUSES))}"
            )
        fields = ADR_FIELDS.search(text)
        if not fields:
            errors.append(
                f"{rel}: no 'Decided: ... · Gates: ... · Supersedes: ... · Superseded-by: ...' "
                "line"
            )
            continue
        decided = fields.group("decided").strip()
        if status == "proposed":
            if decided != "—":
                errors.append(f"{rel}: status is proposed but it carries a Decided date")
        elif not DATE.match(decided):
            errors.append(
                f"{rel}: status is {status} but Decided is {decided!r}; a decision that has "
                "been taken has a date"
            )
        # `Gates` names work items, so they have to be items the plan actually orders --
        # otherwise a record claims to block work nobody filed, which is the mirror of the
        # `BURN-8` case `check_registry` exists for.
        for item in ITEM.findall(fields.group("gates")):
            if item not in ordered_items:
                errors.append(
                    f"{rel}: Gates names {item}, which {PLAN} orders nowhere -- a decision "
                    "cannot gate work that does not exist"
                )
            # The same staleness the appendix sweep below looks for, caught from this side.
            # That sweep reads the appendix, so it stops applying the moment an item lands and
            # moves to Progress -- which is precisely when it matters. `PHY-4` proved the hole:
            # with it landed and `DEC-24` flipped to `proposed`, the checker still said ok.
            # Driving the rule from `Gates` closes it, because a record names the work it gates
            # whether that work is done or not.
            elif item in set(progress_items) and status == "proposed":
                # Progress membership means *something* of the item landed; an id may sit in
                # both tables, which is how this plan records work that landed in part. Either
                # way a record cannot be undecided while work it gates has shipped.
                errors.append(
                    f"{rel}: Gates names {item}, which {PLAN}'s Progress table files as landed "
                    "at least in part, but this record is still proposed -- either the decision "
                    "was taken and its record does not say so, or the item is not done"
                )
        for field, store in (("supersedes", supersedes), ("superseded_by", superseded_by)):
            cell = fields.group(field).strip()
            store[num] = (
                set() if cell == "—" else {int(n) for n in DECISION.findall(cell)}
            )
        for section in ("## Context", "## Options measured", "## Decision", "## Consequences"):
            if section not in text:
                errors.append(f"{rel}: no {section} section")

    # Supersession resolves and points both ways, so a record can never be read as live when
    # something has replaced it.
    for num, targets in sorted(superseded_by.items()):
        for target in sorted(targets):
            if target not in records:
                errors.append(f"DEC-{num}: Superseded-by names DEC-{target}, which has no record")
            elif num not in supersedes.get(target, set()):
                errors.append(
                    f"DEC-{num}: says DEC-{target} supersedes it, but DEC-{target} does not say "
                    "it supersedes DEC-" + str(num)
                )
        if targets and statuses.get(num) != "superseded":
            errors.append(
                f"DEC-{num}: names a record that superseded it but its status is "
                f"{statuses.get(num)!r}"
            )
    for num, targets in sorted(supersedes.items()):
        for target in sorted(targets):
            if target not in records:
                errors.append(f"DEC-{num}: Supersedes names DEC-{target}, which has no record")
            elif num not in superseded_by.get(target, set()):
                errors.append(
                    f"DEC-{num}: says it supersedes DEC-{target}, which does not point back"
                )

    # The index is how a reader finds a record, so a record missing from it is invisible
    # exactly where it matters -- the same reason every crate is checked against two tables.
    # Read the index's table **rows**, not the whole file: the prose above them names records
    # too, and counting those made every id the prose cites look listed three times.
    listed = []
    for line in (ROOT / ADR_INDEX).read_text().splitlines():
        if line.startswith("|"):
            listed += [int(n) for n in DECISION.findall(line.split("|")[1])]
    for num, (doc, _) in sorted(records.items()):
        count = listed.count(num)
        if count == 0:
            errors.append(f"{ADR_INDEX}: DEC-{num} has a record but is not in the index")
        elif count > 1:
            errors.append(f"{ADR_INDEX}: DEC-{num} is listed {count} times; list it once")

    # The rule that catches staleness on its own. An item is landed when it is in the plan's
    # Progress table; if its appendix row still depends on a decision nobody has taken, one of
    # the two is wrong -- which is exactly how `DEC-1` sat 'open' while `PHY-1` was done.
    landed = set(progress_items)
    start = next(i for i, l in enumerate(plan_lines) if l.startswith("## Appendix"))
    for line in plan_lines[start + 1 :]:
        if not line.startswith("|"):
            continue
        cells = line.split("|")
        if len(cells) < 6:
            continue
        item = ITEM.findall(cells[1])
        if not item:
            continue
        for num in {int(n) for n in DECISION.findall(cells[4])}:
            if num not in records:
                continue
            if item[0] in landed and statuses.get(num) == "proposed":
                errors.append(
                    f"{PLAN}: {item[0]} is landed but depends on DEC-{num}, which is still "
                    "proposed -- either the decision was taken and its record does not say so, "
                    "or the item is not done"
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
    check_decisions(errors)
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if not errors:
        print("docs ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
