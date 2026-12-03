"""M19: dub.ops.segment.TurnIndex answers what a scan of every turn answers."""

from __future__ import annotations

import random

from dub.contracts.v1 import Turn
from dub.ops.segment import TurnIndex


def _scan(turns: list[Turn], t0: int, t1: int) -> tuple[Turn | None, int]:
    best, best_ov = None, 0
    for t in turns:
        ov = min(t1, t.end_ms) - max(t0, t.start_ms)
        if ov > best_ov:
            best, best_ov = t, ov
    return best, best_ov


def test_the_index_finds_the_turn_a_scan_finds():
    rng = random.Random(7)
    for trial in range(40):
        turns = []
        for _ in range(rng.randint(0, 60)):
            s = rng.randint(0, 20_000)
            # long, short, overlapping, empty and out-of-order turns; equal overlaps happen
            e = s + rng.choice([0, 100, 500, 500, 2000, 9000])
            turns.append(Turn(speaker=f"S{rng.randint(1, 4)}", start_ms=s, end_ms=e))
        index = TurnIndex(turns)
        for _ in range(200):
            t0 = rng.randint(-500, 21_000)
            t1 = t0 + rng.choice([0, 1, 50, 300, 1000, 5000])
            got, ov = index.best(t0, t1)
            want, want_ov = _scan(turns, t0, t1)
            assert ov == want_ov, (trial, t0, t1)
            assert got is want, (trial, t0, t1)  # the same turn object: first in order on a tie
