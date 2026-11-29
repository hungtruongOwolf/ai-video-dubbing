"""The QA gate's end-of-statement check: a Vietnamese statement ending in a level or falling
tone must not rise at its end. Pitch tracks below are from the 38-minute drama's dub."""

from __future__ import annotations

import numpy as np

from dub.contracts.v1 import Word
from dub.ops.intonation import end_rise_f0
from dub.ops.prosody import SR, track
from dub.ops.qa import QaLimits, judge, level_statement

VI_RISING = ["́", "̉", "̃"]


def _f0(*runs: list[float], gap: int = 3) -> np.ndarray:
    """Voiced runs (Hz per 10 ms) separated by unvoiced gaps."""
    out: list[float] = []
    for r in runs:
        out += list(r) + [np.nan] * gap
    return np.array(out[:-gap] if gap else out, dtype=float)


def test_a_real_rise_on_a_falling_tone_is_measured():
    # "Cố lên, anh biết rồi." (u0763590): 95 -> 137 Hz on "rồi", a huyền syllable
    rise = end_rise_f0(_f0([100] * 20, [95, 96, 98, 99, 99, 99, 101, 122, 127, 130, 132, 134,
                                         137, 137, 136, 134, 107], gap=0))  # fmt: skip
    assert rise is not None and rise > 4


def test_tracker_spikes_at_the_end_are_not_a_rise():
    # u1726660: 85 Hz falling, then four frames at 410-471 Hz (the tracker, not the voice)
    contour = [90] * 20 + [85, 84, 82, 80, 79, 79, 78, 79, 82, 84, 86, 86, 457, 471, 471, 410]
    rise = end_rise_f0(np.array(contour, dtype=float))
    assert rise is not None and rise < 1


def test_octave_errors_are_folded_back():
    # u1094060: a woman at ~190 Hz read for 5 frames at 95 (half her pitch)
    contour = [192] * 30 + [95] * 5 + [193, 193, 200, 195, 195, 195, 195, 195, 195, 193, 193,
                                       193, 193, 193, 193, 190, 188, 188, 186, 184]  # fmt: skip
    rise = end_rise_f0(np.array(contour, dtype=float))
    assert rise is not None and rise < 0


def test_too_little_voice_has_no_measure():
    assert end_rise_f0(np.array([120.0] * 10 + [np.nan] * 20)) is None


def test_audio_rising_at_its_end_against_flat():
    t = np.arange(int(1.2 * SR)) / SR
    end = t > 0.9
    for semitones, lo, hi in ((0.0, -0.5, 0.5), (4.0, 2.5, 4.5)):
        f = np.where(end, 120 * 2 ** (semitones * (t - 0.9) / 0.3 / 12), 120.0)
        phase = 2 * np.pi * np.cumsum(f) / SR
        x = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.3
        rise = end_rise_f0(track(x, SR)[0])
        assert rise is not None and lo <= rise <= hi, (semitones, rise)


def test_which_lines_are_statements_that_should_not_rise():
    assert level_statement("Cố lên, anh biết rồi.", VI_RISING)  # huyền
    assert level_statement("Ngày mai tạm thời không tổ chức nữa mẹ.", VI_RISING)  # nặng
    assert level_statement("Anh muốn sống cùng em.", VI_RISING)  # ngang
    assert not level_statement("Anh đi nhé.", VI_RISING)  # sắc: rises
    assert not level_statement("Em có thai rồi?", VI_RISING)  # a question
    assert not level_statement("Nên cô ấy mới lừa...", VI_RISING)  # trails off
    assert not level_statement("Thì nói câu đó với nó đi", VI_RISING)  # cut mid-sentence
    assert not level_statement("Anh muốn sống cùng em.", None)  # language not checked


def test_a_rising_statement_fails_the_gate_and_scores_lower():
    text = "Cố lên, anh biết rồi."
    words = [Word(w=w, start_ms=i * 200, end_ms=i * 200 + 180)
             for i, w in enumerate(text.split())]  # fmt: skip
    limits = QaLimits(end_rise_max=2.0)
    rising = judge(text, words, " ", None, None, None, limits, end_rise=5.2)
    level = judge(text, words, " ", None, None, None, limits, end_rise=0.4)
    unmeasured = judge(text, words, " ", None, None, None, limits, end_rise=None)
    assert not rising.passed and rising.reasons[0].startswith("intonation")
    assert level.passed and unmeasured.passed
    assert rising.score < level.score
    off = judge(text, words, " ", None, None, None, QaLimits(), end_rise=5.2)
    assert off.passed  # end_rise_max 0: no check
