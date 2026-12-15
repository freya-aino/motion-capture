# DEC-15 — decision records are files with a status

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

Decisions were recorded in four places, in four shapes, and the shape carrying the most weight
was the weakest of them.

- [docs/README.md](../README.md)'s *Decisions taken so far* held six prose bullets with **no
  ids**: the tensor framework, the physics backend, the addon's process boundary, the Canonical
  Rig, the two modes and the workspace layout. Those are the six largest commitments in the
  project and the only record of them was a sentence each — no context, no rejected
  alternative, no consequence, nothing another document could cite.
- [docs/open-questions.md](../open-questions.md) held the `DEC-1`…`DEC-14` table: an id, what it
  settles and the owning spec. It had no status field, no date and no owner per row. A row's
  status was encoded in **bold prose inside a cell** — "taken and closed", "taken, and it needed
  a third option", "implemented inline and the ruling was taken without an owner".
- [docs/integration-plan.md](../integration-plan.md)'s P0 table held a recommendation and a
  consequence per decision, and stopped at `DEC-11`.
- Crate specs held one instance of a fifth shape: `## Decided: the minimum Blender version
  (DEC-10)`.

Four failures followed, and all four are failures this workspace has already diagnosed and
fixed for *work items* and for *test counts*:

1. **`DEC-12`, `DEC-13` and `DEC-14` were ordered nowhere.** They existed only in
   open-questions.md — absent from the integration plan, from every phase, from gate G1, and
   uncited by id in the registries of the three components they block (`mocap-rl`, the Blender
   addon, `mocap-core`). The three decisions that were actually biting were the three least
   visible.
2. **`tools/check_docs.py` checked decision ids zero ways.** Its `ITEM` pattern enumerates
   fifteen work-item prefixes and omits `DEC`. A work-item id had three guarantees — ordered,
   once, by one owner. A decision id had none.
3. **Four rows were stale in the direction that matters.** `DEC-1`, `DEC-6`, `DEC-7` and
   `DEC-8` carried no marker that they had been taken, while `PHY-1`, `VIS-3`, `CORE-2` and
   `CORE-1` had all landed against them — and the answers were written down in the *same file*,
   as struck-through prose in its Architecture and Rig sections. That is one claim stated twice
   and disagreeing with itself, which is the defect `aed1ca6` fixed for test counts.
   `DEC-9` was worse: answered in the plan's recommendation column, shipped in
   `mocap-daemon`, and still asked as an open question in [architecture.md](../architecture.md).
4. **Two lifecycles shared one table.** open-questions.md's own instruction is "Move answers
   into the owning spec and delete from here", but a `DEC` id must persist for as long as any
   spec cites it. `DEC-14`'s row conceded the collision in its own text: it "records it rather
   than asks it". A queue and a ledger cannot be the same file.

Nothing recorded supersession either, though three decisions had already been overturned or
amended by measurement: `DEC-2` was measured unreachable, `DEC-3` needed a third option its row
never offered, and `DEC-1`'s premise named a capsule radius where the body has box half extents.

## Options measured

| Option | Why not |
| --- | --- |
| Keep the table, add a status column | Fixes the staleness and nothing else. The table would still carry two lifecycles, still hold no context or rejected alternatives, and still be unenforced — and the six unnumbered architectural decisions would stay unnumbered |
| One ADR file per decision, no checker | The staleness this replaces was not caused by a bad format. `DEC-1` went stale with a perfectly good row, because nothing failed when it did |
| ADR files, with the same three guarantees work items have, plus a dependency rule | Taken |

## Decision

Each decision is one file under `docs/adr/`, named `dec-<nn>-<slug>.md`, carrying the id it was
first cited by. `DEC-1`…`DEC-14` keep their numbers: twenty-odd citations across the specs name
them, and this workspace's rule is that an id is permanent. New decisions continue the same
sequence, this one included — process decisions and product decisions share an id space,
because a reader following a citation should not have to know which kind it is.

A record carries a two-line header, the first line of which is this repo's standard spec header:

```
Status: proposed | taken | superseded | withdrawn · Owner: <name> · Last revised: <date>
Decided: <date or em dash> · Gates: <work-item ids or em dash> · Supersedes: <ids or em dash> · Superseded-by: <id or em dash>
```

and then, in order: **Context**, **Options measured**, **Decision**, **Consequences** and, where
one exists, **Residual** — what taking it did not settle.

`Gates:` is the load-bearing field. It names the work items the decision blocks, which is what
lets the checker compare a decision's status against the state of the work that cites it.

`tools/check_docs.py` gains `check_decisions`, giving decisions the guarantees work items have:

1. every `DEC-n` referenced in any spec resolves to exactly one record;
2. every record declares a status from the closed set above, and a `Decided:` date whenever its
   status is not `proposed`;
3. every record is listed exactly once in [the index](README.md);
4. `Supersedes` and `Superseded-by` resolve to real records and point back at each other;
5. every work item a record `Gates:` is one the integration plan actually orders, so a record
   cannot claim to block work nobody filed;
6. **no work item may be landed while a decision it depends on is still `proposed`** — read
   from the integration plan's own *Depends on* column against the Progress table.

Each rule was checked against a tree that violates it before being trusted, because a check that
passes vacuously is this workspace's recurring defect: `check_crate_tables` sat green against a
tree with a row deleted by hand, and the first version of rule 3 counted the index's prose and
reported every record three times.

Rule 6 is the one that catches the failure that prompted this, and it was **verified against the
four cases**: with `DEC-1` set back to `proposed` the check fails on `PHY-1`, and likewise on
`VIS-3`/`RL-1` for `DEC-6`, `CORE-2` for `DEC-7` and `CORE-1` for `DEC-8`. It would have failed CI
on each the day that item landed.

Writing it found a sixth stale thing on its own: **`PHY-1` was in no Progress table at all**, so
the plan's own state table said nothing had landed against `DEC-1` while `status.md`,
`architecture.md` and `open-questions.md` all said D1 was fixed and `mocap_physics::grounding`
exists and is routed through by five call sites. The rule could not fire until that row was
filed.

## Consequences

- open-questions.md loses the `DEC` table and keeps only questions nobody has framed as a
  decision yet. Its delete-when-answered discipline becomes true again, because the permanent
  record now lives somewhere else.
- The integration plan's P0 table becomes an index into `docs/adr/` rather than a second copy of
  the recommendations. Its rows stop being able to disagree with the records.
- docs/README.md's *Decisions taken so far* becomes a pointer to the index. The six bullets it
  held are back-filled as `DEC-16`…`DEC-21`, which is where most of the new writing in this
  change went: the decisions with the largest blast radius were the ones with no record at all.
- The records join `spec_files()`, so they are held to the specs' own disciplines rather than
  sitting outside them: a work-item id cited in a record must be one the plan orders, and
  [retracted](../retracted.md)'s patterns are grepped across them too. A record that re-asserted
  withdrawn wording would fail the same check a spec would.
- A decision now costs a file rather than a table row. That is the intended cost — the row was
  cheap enough to leave half-written, and four of them were.
- Taking a decision is now a diff a reviewer can read: a status, a date, and the consequences
  that follow.

## Residual

The back-filled records `DEC-16`…`DEC-21` reconstruct their context from the specs, the surveys
and the commit history. Where a rejected alternative could not be sourced from the repository it
is marked **pending** in the record rather than reconstructed, because a plausible rationale
nobody actually held is worse than an admitted gap — this workspace has `docs/retracted.md`
precisely because invented reasoning is expensive to remove later.
