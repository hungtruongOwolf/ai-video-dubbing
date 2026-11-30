"""How fast each actor says each line, against how fast they usually speak (the line's pace).

The dub's length is planned at the target language's average rate (Langpack.units_per_s), so
an actor who speaks a line in anger at 1.45x their usual rate got a Vietnamese line written
shorter for the slot and read at the usual rate: on the 38-minute drama the dub's rate did not
follow the actor's at all (correlation 0.02 over 203 lines; the actor's p90/p10 spread 2.13,
the dub's 1.31), and the reviewer heard angry lines "flat, at the same tempo".

A line's pace scales the average rate it is planned at: the translator is given room for more
units, the engine is asked for a faster reading, a rewrite only starts above the paced limit.
The floor (timing.min_rate) stays absolute.

pace = clamp((actor's rate in the line / the actor's median rate) ** follow, lo, hi)

The actor's rate: the line's source units over the speech the voice activity detector found
in its slot. Lines with too little speech or too few units, and speakers with too few such
lines, keep pace 1.
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from dub.contracts.v1 import Unit
from dub.ops.timing import count_units


def speech_ms(regions: list[tuple[int, int]], start: int, end: int) -> int:
    return sum(max(0, min(b, end) - max(a, start)) for a, b in regions)


def actor_pace(
    units: list[Unit],
    regions: list[tuple[int, int]],
    src_unit: str,
    *,
    follow: float = 0.7,
    lo: float = 0.85,
    hi: float = 1.25,
    min_speech_ms: int = 800,
    min_units: int = 4,
    min_lines: int = 5,
) -> dict[str, float]:
    """unit id -> pace (only the lines whose pace is not 1)."""
    if follow <= 0:
        return {}
    rate: dict[str, float] = {}
    for u in units:
        ms = speech_ms(regions, u.start_ms, u.end_ms)
        n = count_units(u.text, src_unit)
        if ms >= min_speech_ms and n >= min_units:
            rate[u.id] = n / ms
    by: dict[str, list[float]] = defaultdict(list)
    for u in units:
        if u.id in rate:
            by[u.speaker].append(rate[u.id])
    med = {s: statistics.median(v) for s, v in by.items() if len(v) >= min_lines}
    out = {}
    for u in units:
        if u.id in rate and u.speaker in med:
            p = min(max((rate[u.id] / med[u.speaker]) ** follow, lo), hi)
            if abs(p - 1.0) >= 0.005:
                out[u.id] = round(p, 3)
    return out
