"""`waiting.until`: the budget is on silence, and the failure says so.

Every case here runs on a clock of its own (`until`'s `clock` seam) rather than on real
seconds. A test of a timing rule that waits for time to pass is a test that fails on a loaded
machine, which is the thing the rule exists to prevent.
"""

from __future__ import annotations

import unittest

import waiting


class Clock:
    """A clock that only moves when it is read, by `tick` seconds a reading."""

    def __init__(self, tick: float = 1.0) -> None:
        self.now = 0.0
        self.tick = tick

    def __call__(self) -> float:
        self.now += self.tick
        return self.now


class Until(unittest.TestCase):
    def test_it_returns_as_soon_as_the_condition_holds(self):
        polls = []
        waiting.until(
            lambda: polls.append(1) or True,
            lambda: len(polls) >= 3,
            idle=30.0,
            sleep=0.0,
            clock=Clock(),
        )
        self.assertEqual(len(polls), 3)

    def test_a_wait_already_satisfied_polls_once_and_returns(self):
        polls = []
        waiting.until(
            lambda: polls.append(1), lambda: True, idle=0.0, sleep=0.0, clock=Clock(tick=99.0)
        )
        self.assertEqual(len(polls), 1)

    def test_work_that_keeps_talking_is_never_interrupted(self):
        """Progress resets the budget, so a job that keeps talking outlives any budget.

        The clock here jumps a day every reading and the budget is a minute, so a wait that
        measured the *duration* of the work -- or the duration of one poll -- would fail on the
        first check. Every poll reports progress, so this one runs to its end, which is the
        whole rule.
        """
        seen = []
        waiting.until(
            lambda: seen.append(1) or 1,
            lambda: len(seen) >= 50,
            idle=60.0,
            sleep=0.0,
            clock=Clock(tick=86400.0),
        )
        self.assertEqual(len(seen), 50)

    def test_silence_fails_with_what_had_happened_by_then(self):
        seen = [1, 2]
        with self.assertRaises(waiting.Stalled) as caught:
            waiting.until(
                lambda: None,
                lambda: False,
                idle=60.0,
                what=lambda: f"{len(seen)} message(s) and then nothing",
                sleep=0.0,
                clock=Clock(tick=31.0),
            )
        message = str(caught.exception)
        self.assertIn("2 message(s) and then nothing", message)
        self.assertIn("without progress", message)

    def test_a_budget_is_a_gap_between_polls_not_a_total(self):
        """Progress on every other poll, each poll costing a good part of the budget.

        Nothing stalls: the longest silence is a single poll, which is inside the budget. A
        wait that summed its gaps rather than measuring the longest one would have failed here
        within a few polls.
        """
        polls = []
        waiting.until(
            lambda: polls.append(1) or len(polls) % 2 == 0,
            lambda: len(polls) >= 20,
            idle=10.0,
            sleep=0.0,
            clock=Clock(tick=6.0),
        )
        self.assertEqual(len(polls), 20)

    def test_stalled_is_an_assertion_failure(self):
        """So an unhandled one reads as a failing test rather than as a broken one."""
        self.assertTrue(issubclass(waiting.Stalled, AssertionError))


if __name__ == "__main__":
    unittest.main()
