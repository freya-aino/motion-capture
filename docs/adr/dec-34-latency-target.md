# DEC-34 — the "~100 ms" latency target is withdrawn until it is measurable

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: — · Supersedes: — · Superseded-by: —

## Context

[modes](../modes.md) carried "End-to-end camera → armature latency target: **≤ ~100 ms**
(proposal; measured in M2 and M6)", and asked in its own open questions whether ~100 ms was right.

[DEC-11](dec-11-reference-machine.md) ruled that there is no reference machine and that a Live
verdict stays *undecided*. A latency figure is a statement about a machine, so the same reasoning
applies to it: with no machine named, no GPU present and no camera, "measured in M2 and M6" names
a measurement nothing can perform. The figure read as a pending verdict when it was an untested
proposal.

## Options measured

| Option | Outcome |
| --- | --- |
| **Withdraw the number** until something can measure it | Taken. It removes a figure nothing backs, and makes the gap visible rather than pending |
| Keep it, recorded as a target rather than a requirement | Rejected, though it is the smaller change: a qualified number is still a number, and this one has no measurement behind it at all |
| Promote it to a hard requirement | Rejected: it would be a gate that cannot be evaluated, which is the exact shape of claim [DEC-11](dec-11-reference-machine.md) exists to prevent |

## Decision

The "~100 ms" figure is removed from [modes](../modes.md), and that pattern is added to
[retracted](../retracted.md) so it cannot drift back in — the mechanism that caught the `NN-2`
correction in a file a hand sweep had missed.

The per-frame deadline **stays**: it is at the camera rate, the simulation ticks at 60 Hz on
timestamps, and Live's lookahead is declared at one intent frame. Those are properties of the
design, not of a machine, and they are asserted by tests.

## Consequences

- [modes](../modes.md) now bounds **causality but not latency**. Live is still defined as causal,
  still bounded in lookahead, and carries no end-to-end figure. That is a real gap in the
  specification and is stated as one.
- The open question "Is ~100 ms end-to-end the right latency target" is deleted along with the
  figure. Its second half, about lookahead, was already answered by the declared one-frame Live
  lookahead.
- The first real camera and a named machine reopen this. A measured number then goes in as a
  measurement, not as a proposal.

## Residual

Withdrawing the figure removes the only latency anchor the design had. Nothing now prevents a
design choice that quietly costs 300 ms, because no document says what is too slow — the budget
governor's quality ladder responds to frame time and resource use, not to end-to-end latency.
