"""Waiting for work whose duration is not knowable, with a budget on *silence*.

The rule is `DMN-18`'s, which the daemon's own socket tests settled and which `ADD-3` applied
to this side of the socket: **a wall-clock deadline on the whole wait fails for the one reason
that is not a defect** -- the same solve takes longer on a loaded machine than on an idle one.
So nothing here bounds the work. What it bounds is a stretch of *nothing happening*, which a
real bake never has: a bake reports progress through the solve and then streams poses, so
silence is the thing worth watching and the thing a failure can name.

`until` is the one implementation. `test_daemon_launch.py` drains a socket through it and
`test_headless_blender.py`'s real-daemon session pumps Blender's queue through it; a second
copy of the loop would be a second rule.
"""

from __future__ import annotations

import time
from typing import Callable

__all__ = ["Stalled", "until"]

#: The default silence a caller is given before a wait is called stalled. Generous on purpose:
#: it is the gap between two messages of a job that is talking, not the length of the job.
DEFAULT_IDLE = 60.0


class Stalled(AssertionError):
    """Nothing happened for the whole idle budget, so the work being waited for stopped.

    An `AssertionError`, because that is what it means to a test: not "this took too long" but
    "the thing under test fell silent before it was finished".
    """


def until(
    progress,
    done,
    *,
    idle: float = DEFAULT_IDLE,
    what: str | Callable[[], str] = "the work",
    sleep: float = 0.01,
    clock=time.monotonic,
):
    """Call `progress()` until `done()`; raise `Stalled` after `idle` s of no progress.

    `progress()` does one unit of polling and returns something truthy when it saw anything at
    all -- a message, an applied pose, a handled event. That return value is the only clock
    this wait keeps: every truthy answer resets the budget, so work that keeps talking is never
    interrupted however long it runs.

    `done()` is checked after every poll, and *before* the budget is, so a wait that is already
    satisfied never fails. `what` names the wait in the failure; a callable is called then, so
    a description can count what had arrived by that point.

    `clock` exists so `test_waiting.py` can check this rule against a clock of its own instead
    of against real seconds: a test of a timing rule that waits for real time to pass is a test
    that fails on a loaded machine, which is the very thing the rule is here to avoid.
    """
    start = last = clock()
    while True:
        moved = progress()
        if moved:
            last = clock()
        if done():
            return
        if moved:
            # A poll that saw something is not silence, however long the poll itself took, so
            # the budget is not consulted at all: it is only ever a gap between two polls that
            # saw nothing.
            continue
        now = clock()
        if now - last > idle:
            described = what() if callable(what) else what
            raise Stalled(
                f"{described}: {idle} s without progress ({now - start:.1f} s in all), so it "
                f"stopped before this wait's condition was met"
            )
        time.sleep(sleep)
