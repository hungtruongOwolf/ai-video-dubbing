"""The fast Vietnamese back-check (ChunkFormer-CTC) and the confirmation of what it fails."""

from __future__ import annotations

import asyncio

from dub.contracts.v1 import TranscribeReq, Word, WordTimeline
from dub.core.pipeline import _back_check
from dub.core.router import RoutingError
from dub.providers.asr_ctc import FRAME_MS, words_from_path


def test_words_come_from_the_ctc_path_with_their_frames_and_confidence():
    pieces = {1: "▁cô", 2: "▁trả", 3: "▁ti", 4: "ền", 5: "▁cô"}
    # frames: blank, cô cô, blank, trả, ti, ền ền, blank, cô (the same piece again after a blank)
    ids = [0, 1, 1, 0, 2, 3, 4, 4, 0, 5]
    probs = [0.9, 0.8, 0.6, 0.9, 0.7, 0.9, 0.5, 0.7, 0.9, 1.0]
    words = words_from_path(ids, probs, pieces)
    assert [w.w for w in words] == ["cô", "trả", "tiền", "cô"]
    assert (words[0].start_ms, words[0].end_ms) == (1 * FRAME_MS, 3 * FRAME_MS)
    assert (words[2].start_ms, words[2].end_ms) == (5 * FRAME_MS, 8 * FRAME_MS)
    assert words[0].conf == 0.7 and words[2].conf == round((0.9 + 0.5 + 0.7) / 3, 3)
    assert [w.space_before for w in words] == [False, True, True, True]
    assert words_from_path([0, 0, 0], [1.0, 1.0, 1.0], pieces) == []


def test_a_repeated_piece_without_a_blank_between_is_one_emission():
    pieces = {7: "▁à"}
    assert [w.w for w in words_from_path([7, 7, 7], [1.0] * 3, pieces)] == ["à"]
    assert [w.w for w in words_from_path([7, 0, 7], [1.0] * 3, pieces)] == ["à", "à"]


class _Router:
    def __init__(self, confirm: bool):
        self.confirm = confirm

    def route(self, op, facts):
        if op == "asr.confirm" and not self.confirm:
            raise RoutingError("no chain")


class _Cx:
    def __init__(self, confirm: bool, heard: dict[str, str]):
        self.router, self.facts, self.heard, self.calls = _Router(confirm), {}, heard, []

    async def call(self, op, req, subject=None):
        self.calls.append(op)
        return WordTimeline(lang="vi", words=[Word(w=w, start_ms=0, end_ms=100)
                                              for w in self.heard[op].split()])  # fmt: skip


def _run(cx, fails):
    req = TranscribeReq(audio_key="k" * 32 + ".wav", lang="vi", expected_text="nhanh lên")
    return asyncio.run(_back_check(cx, req, "u1", fails))


def test_what_the_fast_reader_fails_is_heard_again_and_that_verdict_stands():
    def fails(tl):
        return " ".join(w.w for w in tl.words) != "nhanh lên"

    cx = _Cx(True, {"asr.backcheck": "nhanh này", "asr.confirm": "nhanh lên"})
    assert [w.w for w in _run(cx, fails).words] == ["nhanh", "lên"]
    assert cx.calls == ["asr.backcheck", "asr.confirm"]
    cx = _Cx(True, {"asr.backcheck": "nhanh lên", "asr.confirm": "x"})
    _run(cx, fails)
    assert cx.calls == ["asr.backcheck"]  # passed: heard once
    cx = _Cx(False, {"asr.backcheck": "nhanh này"})  # a language without asr.confirm
    assert [w.w for w in _run(cx, fails).words] == ["nhanh", "này"]
    assert cx.calls == ["asr.backcheck"]
