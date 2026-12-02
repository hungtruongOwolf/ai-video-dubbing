"""Timing fit: make each dubbed line fit the time slot of the original line.

The timing ladder (quality first; changing speed is the last resort):
  1. Pick the translation variant {short, target, long} whose PREDICTED length fits the
     slot, or the line's room (the slot and its share of the pauses around it, M14): the
     full wording before the short one (costs no GPU).
  2. Borrow silence on both sides, following the "bounded ripple" rule.
  3. Engines with duration control ("exact") are squeezed only within safe_ratio
     [0.92, 1.08].
  4. (final profile) Ask the LLM for a shorter rewrite, at most 2 times.
  5. Time-stretch the audio. Total speed-up target <= 1.10, hard cap 1.20; beyond that the
     unit is flagged.

Bounded ripple: the silence between two lines is split at its midpoint (minus a 120 ms
minimum pause). A line may only borrow the UNUSED part of its neighbour's half, and that
part is computed from the neighbour's natural length and slot, not from where the
neighbour ended up. So the placement of line i depends only on i-1, i and i+1: editing one
line never re-flows the whole video.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field

from dub.contracts.v1 import Translation
from dub.core.config import TimingCfg

_VOWEL_GROUPS = re.compile(r"[aeiouy]+")
_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
_THAI_BASE = re.compile(r"[ก-ะาำเ-ๆ]")


def _strip_marks(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _syllables(word: str) -> int:
    if word.isdigit():
        return max(1, len(word))  # rough: about one syllable per digit when read aloud
    cjk = len(_CJK.findall(word))
    if cjk:
        return cjk
    plain = _strip_marks(word).lower()
    n = len(_VOWEL_GROUPS.findall(plain))
    if n > 1 and plain.endswith("e") and not plain.endswith(("le", "ee")):
        n -= 1  # English silent e: "cake", "time"
    return max(1, n)


def count_units(text: str, unit: str) -> int:
    """Count "speech units" to estimate how long a line takes to say.

    syllable: syllables (vi: one per word; en/es/...: vowel groups)
    char: characters (zh/ja/ko/th)
    word: words
    """
    if unit == "word":
        return max(1, len(_WORD.findall(text)))
    if unit == "char":
        n = len(_CJK.findall(text)) + len(_THAI_BASE.findall(text))
        latin = [w for w in _WORD.findall(text) if not _CJK.search(w) and not _THAI_BASE.search(w)]
        n += sum(_syllables(w) for w in latin)
        return max(1, n)
    return max(1, sum(_syllables(w) for w in _WORD.findall(text)))


def short_factor(n: int, boost: float, short_units: int) -> float:
    """Length factor of an n-unit line: `boost` up to short_units, fading linearly to 1.0
    at 2 x short_units (Langpack.short_boost)."""
    if boost == 1.0 or short_units <= 0 or n >= 2 * short_units:
        return 1.0
    if n <= short_units:
        return boost
    return boost + (1.0 - boost) * (n - short_units) / short_units


def predict_ms(
    text: str, unit: str, units_per_s: float, boost: float = 1.0, short_units: int = 0
) -> int:
    """Natural length of a line: its units at the average rate, longer for a short line
    (M8: 4-6 syllable Vietnamese lines were understood 67% of the time at the average rate,
    96% at 1.6x; experiments/short_lines.py)."""
    n = count_units(text, unit)
    return round(n / units_per_s * 1000 * short_factor(n, boost, short_units))


# ---------------------------------------------------------------- step 1: pick a variant


FILL_MIN = 0.75  # a target filling less of its slot than this gives way to the long wording
SHORT_MIN = 0.7  # a short wording under this share of the target drops content (numbers, names)
NEAR_FIT = 1.3  # ... and is used only when the target is longer than this times the slot


def pick_variant(
    tr: Translation,
    slot_ms: int,
    predict: Callable[[str], int],
    window: float,
    max_rate: float = 1.10,
    room_ms: int | None = None,
) -> tuple[str, str, int]:
    """Return (variant name, text, predicted length in ms).

    The target wording first: it fits when it can be spoken at most `max_rate` times faster
    than predicted (the timing allows that much), in the slot or, when `room_ms` is given, in
    the line's room: a short wording drops words, and on the drama it dropped meaning where a
    pause after the line had time for the full one ("Anh ta chỉ nói một câu" for "Anh ta bảo
    chỉ nói một câu thôi", 730 ms of silence after it; M14). The long wording only when the
    target would leave a quarter of the slot silent (long wordings padded terse lines: 26 of
    the drama's 96); the short one only when the target does not fit, and not when it is much
    shorter than the target while the target nearly fits (it dropped the sums and names; M10
    review)."""
    candidates = (("target", tr.target), ("short", tr.short), ("long", tr.long))
    opts = {n: (t, predict(t)) for n, t in candidates if t and t.strip()}
    if not opts:
        raise ValueError(f"Empty translation for {tr.unit_id}")
    slot = max(slot_ms, 1)
    room = max(slot, room_ms or 0)
    tol = max(window, max_rate - 1.0)
    if "target" in opts:
        t_text, t_pred = opts["target"]
        if t_pred <= room * (1 + tol):  # room >= slot
            lng = opts.get("long")
            if (t_pred < slot * FILL_MIN and lng and lng[0] != t_text
                    and lng[1] <= slot * (1 + window)):  # fmt: skip
                return "long", lng[0], lng[1]
            return "target", t_text, t_pred
        sh = opts.get("short")
        if sh and sh[1] <= room * (1 + tol):
            if sh[1] >= SHORT_MIN * t_pred or t_pred > room * NEAR_FIT:
                return "short", sh[0], sh[1]
            return "target", t_text, t_pred  # nearly fits: sped up, rewritten or measured
    name = min(opts, key=lambda n: opts[n][1])  # everything is too long: take the shortest
    return name, opts[name][0], opts[name][1]


def room_ms(
    slot_ms: int,
    gap_before_ms: int,
    gap_after_ms: int,
    t: TimingCfg,
    *,
    edge_before: bool = False,
    edge_after: bool = False,
) -> int:
    """The longest a line can run before its placement crowds a neighbour (M14): its slot,
    plus its own half of the pause on each side within the early-start and late-end limits.
    That half is lent whatever the neighbour needs (fit_unit), so the room never promises more
    than the placement gives, and it is known before anything is translated or voiced. An
    edge (the start or the end of the media) lends all of its gap."""
    k = 0.5 if t.strict else 1.0
    gb, ga = max(0, gap_before_ms), max(0, gap_after_ms)
    before = min(t.early_start_ms * k, gb if edge_before else _share(gb, t))
    after = (
        min(t.late_end_ms * k, ga)
        if edge_after
        else min(t.late_end_ms * k, _share(ga, t), max(0.0, ga - t.tail_guard_ms))
    )
    return round(slot_ms + before + after)


def exact_target_ms(
    slot_ms: int,
    natural_ms: int,
    safe: tuple[float, float],
    linear_ms: int | None = None,
    min_rate: float | None = None,
    room_ms: int | None = None,
    comfort_ms: int | None = None,
) -> int:
    """Length to request from an "exact" engine (OmniVoice): as close to the slot as
    possible while staying inside safe_ratio, and never slower than `min_rate` times the
    average rate (`linear_ms`: the line at the average rate). A short line is planned up to
    1.6x longer (short_boost) and the engine filled its slot from there: the 38-minute drama
    had 55 lines read at 0.55-0.8x the average rate, drawn out.

    Never longer than `room_ms` (the most the line can run, timing.room_ms) either: short lines
    planned at 1.6x their linear length in slots of 0.2-0.7 s came out longer than their room
    and were then sped up by up to 1.41x (M15: 23 of 168 short lines over 1.1x)."""
    lo, hi = natural_ms / safe[1], natural_ms / safe[0]
    if linear_ms and linear_ms > natural_ms:
        # M16: the slowest a take may be is measured against the average rate, not against an
        # actor's quick pace (dub.ops.pace): a fast actor who paused a lot left the dub reading
        # 29 syllables in 6.06 s of a 7.15 s slot, 6.2 per voiced second, "rushed"
        hi = linear_ms / safe[0]
    if linear_ms and min_rate:
        hi = min(hi, linear_ms / min_rate)
    if room_ms:
        hi = min(hi, room_ms)
    # M16: not faster than a comfortable rate when the room allows (the drama's rushed lines,
    # 6+ syllables per voiced second, had 1.69x their length of room at the median)
    floor = max(slot_ms, lo, min(comfort_ms or 0, hi))
    return round(min(floor, hi))


# ---------------------------------------------------------------- steps 2 + 5: place and stretch


@dataclass
class Neighbor:
    natural_ms: int  # predicted natural length of the neighbouring line
    slot_ms: int
    gap_ms: int  # silence between this line and the neighbour
    same_speaker: bool


@dataclass
class Fit:
    start_ms: int
    end_ms: int
    stretch: float  # atempo factor applied to the clip (>1 = faster)
    rate: float  # total factor: natural / final length
    room_before_ms: int
    room_after_ms: int
    flags: list[str] = field(default_factory=list)


def _share(gap: int, t: TimingCfg) -> float:
    return max(0.0, (gap - t.min_pause_ms) / 2)


def _need(nb: Neighbor, t: TimingCfg) -> float:
    return max(0.0, nb.natural_ms / t.rate_cap - nb.slot_ms)


def fit_unit(
    *,
    slot_start: int,
    slot_end: int,
    natural_ms: int,
    clip_ms: int,
    prev: Neighbor | None,
    next_: Neighbor | None,
    t: TimingCfg,
    media_end_ms: int | None = None,
    rate_ref_ms: int | None = None,
    min_rate: float | None = None,
    floor_ref_ms: int | None = None,
) -> Fit:
    """Place a clip in its slot. `natural_ms` bounds how much it may be squeezed; the
    reported rate (and the "fast" flag) is measured against `rate_ref_ms` when given: the
    line at the average speaking rate, without the extra time a short line is planned
    (Langpack.short_boost), which would otherwise read as a speed-up.

    With `min_rate`, a clip read slower than that times the average rate is sped up to it
    first. The length asked of an exact engine already stops there (exact_target_ms), but
    the engine's own silence varies around the pad calibrated for its voice: on the 38-minute
    drama, the lines planned at the limit came out 24 ms longer at the median, and 32 of 484
    lines read at 0.69-0.80 (43 voiced from the Vietnamese self-references)."""
    slot = slot_end - slot_start
    k = 0.5 if t.strict else 1.0
    early_cap, late_cap = t.early_start_ms * k, t.late_end_ms * k

    if prev is not None:
        own = _share(prev.gap_ms, t)
        unused = max(0.0, own - _need(prev, t) / 2)
        room_before = min(early_cap, own + (0.0 if prev.same_speaker else unused))
    else:
        room_before = min(early_cap, float(slot_start))

    if next_ is not None:
        own = _share(next_.gap_ms, t)
        if next_.same_speaker:
            room_after = min(late_cap, own)
        else:
            unused = max(0.0, own - _need(next_, t) / 2)
            room_after = min(late_cap, max(0.0, next_.gap_ms - t.tail_guard_ms), own + unused)
    else:
        room_after = late_cap
        if media_end_ms is not None:
            room_after = max(0.0, min(room_after, media_end_ms - slot_end))

    flags: list[str] = []
    eff = clip_ms  # the clip's length once it reads no slower than min_rate
    # the floor's own reference (a short line's planned length, M15), else the rate's
    floor = floor_ref_ms or rate_ref_ms
    if floor and min_rate and clip_ms * min_rate > floor:
        eff = floor / min_rate
    if eff <= slot:
        start, final_len = slot_start, eff
    else:
        extra = eff - slot
        after = min(extra, room_after)  # ending late is less noticeable than starting early
        before = min(extra - after, room_before)
        avail = slot + after + before
        start = round(slot_start - before)
        if eff <= avail:
            final_len = eff
        else:
            allowed = natural_ms / t.rate_cap  # shortest length we accept
            final_len = min(max(avail, allowed), eff)
            if final_len > avail + 1:
                flags.append("overflow")
    stretch = clip_ms / max(final_len, 1)
    rate = (rate_ref_ms or natural_ms) / max(final_len, 1)
    if rate > t.rate_p95 + 1e-9:
        flags.append("fast")
    return Fit(
        start_ms=int(start),
        end_ms=int(round(start + final_len)),
        stretch=round(stretch, 4),
        rate=round(rate, 4),
        room_before_ms=int(room_before),
        room_after_ms=int(room_after),
        flags=flags,
    )
