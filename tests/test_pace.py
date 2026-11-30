"""The actor's pace in a line (dub.ops.pace) and the room it gives the translation."""

from __future__ import annotations

import json

from dub.contracts.v1 import ContextSheet, TranslateReq, Unit
from dub.ops import pace
from dub.providers.claude_cli import translate_prompt


def unit(i: int, spk: str, text: str, start: int, end: int) -> Unit:
    return Unit(id=f"u{i}", speaker=spk, sentence_ids=["s"], start_ms=start, end_ms=end,
                text=text, n_words=len(text))  # fmt: skip


def test_a_line_said_faster_than_the_actors_usual_is_paced_up():
    # S1 says 6 characters in 1.5 s of speech in most lines (4 per second), one line in 1 s
    units = [unit(i, "S1", "我们明天再说", i * 3000, i * 3000 + 1500) for i in range(6)]
    units.append(unit(6, "S1", "你给我出去马上", 20000, 21500))  # 7 chars, 1 s of speech
    regions = [(u.start_ms, u.end_ms) for u in units[:6]] + [(20000, 21000)]
    got = pace.actor_pace(units, regions, "char", follow=0.7, lo=0.85, hi=1.25)
    # (7 / 1.0) / (6 / 1.5) = 1.75 -> 1.75 ** 0.7 = 1.48 -> 1.25 at most
    assert got == {"u6": 1.25}
    # half following, a wider range: 1.75 ** 0.5
    got = pace.actor_pace(units, regions, "char", follow=0.5, lo=0.5, hi=2.0)
    assert abs(got["u6"] - 1.75**0.5) < 0.002
    assert pace.actor_pace(units, regions, "char", follow=0.0) == {}


def test_lines_with_too_little_speech_or_speakers_with_few_lines_keep_pace_one():
    units = [unit(i, "S1", "好的好的好的", i * 3000, i * 3000 + 1500) for i in range(3)]
    regions = [(u.start_ms, u.start_ms + 300 * (i + 1)) for i, u in enumerate(units)]
    assert pace.actor_pace(units, regions, "char") == {}  # 3 lines < min_lines; short speech


def test_the_translator_gets_room_for_more_syllables_at_a_faster_pace():
    u = unit(1, "S1", "你给我出去", 0, 2000)
    req = TranslateReq(src_lang="zh", tgt_lang="vi", units=[u], context=ContextSheet(),
                       units_per_s=4.7, pace={"u1": 1.25})  # fmt: skip
    line = json.loads(translate_prompt(req))["lines"][0]
    assert line["target_units"] == round(2.0 * 4.7 * 1.25)  # 12, against 9 at the average
    assert "pace" not in line
