"""Phrase timing: a dubbed line pauses where its actor pauses (dub.ops.phrases)."""

from __future__ import annotations

import numpy as np

from dub.contracts.v1 import PhraseReq
from dub.ops import phrases
from dub.ops.audio_io import read_wav, write_wav
from dub.store.cas import CAS
from tests.conftest import requires_ffmpeg


def test_the_take_pauses_where_the_actor_pauses():
    # the actor: 1 s, a 500 ms pause, 1 s; the take pauses at the same share of its speech
    p = phrases.plan([(0, 1000), (1500, 2500)], [(20, 1000), (1150, 2100)], end_max_ms=2600)
    assert p is not None and p.matched == 1
    first, second = p.pieces
    assert first.out0 == 20 and second.out0 == 1500  # the second phrase starts with the actor's
    # one rate for the whole take: its 1930 ms of speech over the actor's 1980
    assert abs(first.rate - 1930 / 1980) < 0.005 and abs(second.rate - first.rate) < 0.005
    assert abs(second.out1 - 2500) <= 30


def test_the_whole_take_plays_at_one_rate():
    # the actor's first phrase is longer than the take's (0.92x to fill it), the second shorter
    # (1.08x): one rate for both, no slow first half and fast second half; the first half
    # ends early and leaves a longer pause
    p = phrases.plan([(0, 1200), (1500, 2100)], [(0, 1100), (1250, 1900)], end_max_ms=2200)
    assert p is not None and p.matched == 1
    rates = [pc.rate for pc in p.pieces]
    assert max(rates) / min(rates) < 1.01 and abs(rates[0] - 1750 / 1800) < 0.005
    first, second = p.pieces
    assert first.out1 < 1200 and second.out0 == 1500 and second.out1 <= 2200


def test_the_rate_range_counts_the_fits_stretch():
    assert phrases.rate_bounds(1.0, (0.9, 1.1)) == (0.9, 1.1)
    lo, hi = phrases.rate_bounds(1.05, (0.9, 1.1))  # sped up 5% to its slot: 5% more at most
    assert abs(lo - 0.9 / 1.05) < 1e-9 and abs(hi - 1.1 / 1.05) < 1e-9
    assert phrases.rate_bounds(1.2, (0.9, 1.1)) == (0.75, 1.0)  # not sped up more
    assert phrases.rate_bounds(3.4, (0.9, 1.1)) == (0.75, 1.0)  # nor slowed past 0.75


def test_a_long_pause_the_actor_speaks_through_is_shortened():
    p = phrases.plan([(0, 2000)], [(0, 900), (1300, 2000)], end_max_ms=2100)
    assert p is not None and p.shortened == 1 and p.matched == 0
    first, second = p.pieces
    assert second.out0 - first.out1 == 100  # 400 ms of silence -> 100 ms
    assert abs(first.rate - 0.9) < 0.01  # slowed down, but no more than the floor


def test_the_texts_own_breaks_keep_their_pauses_where_the_actor_speaks_through():
    # "Ừ. Chuyện đính hôn, thật sự xin lỗi cô.": two breaks; the take pauses at both (400 and
    # 300 ms) and once more (250 ms) where the text has none; the actor speaks through all
    take = [(0, 500), (900, 1500), (1800, 2400), (2650, 3000)]
    p = phrases.plan([(0, 3100)], take, end_max_ms=3200)
    assert p is not None and p.shortened == 3
    p = phrases.plan([(0, 3100)], take, end_max_ms=3200, keep_breaks=2)
    assert p is not None and p.shortened == 1  # only the pause the text does not mark
    assert phrases.text_breaks("Ừ. Chuyện đính hôn, thật sự xin lỗi cô.") == 2
    assert phrases.text_breaks("Ngồi xuống đi.") == 0 and phrases.text_breaks("Hả?! Sao...") == 1


def test_a_take_is_not_slowed_below_min_rate_to_meet_its_actor():
    # as above, the take is slowed to fill the actor's phrase: 0.9x at most
    take = [(0, 900), (1300, 2000)]
    free = phrases.plan([(0, 2000)], take, end_max_ms=2100)
    assert abs(free.pieces[0].rate - 0.9) < 0.01
    # its 1600 ms of speech may last 1700 ms at most (the line at timing.min_rate)
    p = phrases.plan([(0, 2000)], take, end_max_ms=2100, speech_max_ms=1700)
    assert all(abs(pc.rate - 1600 / 1700) < 0.01 for pc in p.pieces)
    # far from the limit: as without it
    assert phrases.plan([(0, 2000)], take, end_max_ms=2100, speech_max_ms=3000) == free


def test_nothing_changes_without_pauses_to_match_or_shorten():
    assert phrases.plan([(0, 2000)], [(0, 2000)], end_max_ms=2100) is None
    assert phrases.plan([(0, 2000)], [(0, 900), (1000, 2000)], end_max_ms=2100) is None
    # a stop consonant's 50 ms of silence is not a cut point
    assert phrases.plan([(0, 900), (1400, 2000)], [(0, 1000), (1050, 2000)],
                        end_max_ms=2100) is None  # fmt: skip


def test_a_pause_far_from_the_takes_silences_stays_unmatched():
    # the actor pauses at 20% of the speech, the take only at 80%: no match, no change
    assert phrases.plan([(0, 400), (900, 2500)], [(0, 1600), (1700, 2000)],
                        end_max_ms=2600) is None  # fmt: skip


def test_the_line_never_ends_later_than_allowed():
    # the second phrase of the take is far longer than the actor's: re-timed, it would overrun
    assert phrases.plan([(0, 1000), (1500, 1800)], [(0, 1000), (1100, 3000)],
                        end_max_ms=3050) is None  # fmt: skip


def test_matching_is_monotonic_and_prefers_the_closest_silence():
    pairs = phrases.match([0.3, 0.7], [0.1, 0.32, 0.5, 0.69], [200, 200, 200, 200],
                          max_shift=0.15)  # fmt: skip
    assert pairs == [(0, 1), (1, 3)]


def test_the_back_checks_words_follow_the_pieces():
    pieces = [(20, 1000, 20, 1000), (1150, 2100, 1500, 2500)]
    assert phrases.warp(pieces, 500) == 500
    assert phrases.warp(pieces, 1100) == 1500  # in the cut silence: where the piece starts
    assert 1500 < phrases.warp(pieces, 1600) < 2000
    assert phrases.warp(pieces, 2100) == 2500


@requires_ffmpeg
def test_align_moves_the_second_phrase_to_the_actors(tmp_path):
    sr = 48000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    take = np.concatenate([tone[: sr * 98 // 100], np.zeros(sr * 15 // 100, np.float32),
                           tone[: sr * 95 // 100]])  # fmt: skip
    cas = CAS(tmp_path / "cas")
    src = tmp_path / "take.wav"
    write_wav(src, take, sr)
    key = cas.put_file(src)
    res = phrases.align(
        PhraseReq(audio_key=key, actor=[(0, 1000), (1500, 2500)], end_max_ms=2600), cas
    )
    assert res.matched == 1 and res.audio_key != key
    out, _ = read_wav(cas.path(res.audio_key))
    env = np.abs(out[:, 0])
    ms = lambda a, b: env[a * sr // 1000 : b * sr // 1000].max()  # noqa: E731
    assert ms(1100, 1450) < 0.01  # silent through the actor's pause
    assert ms(1550, 2400) > 0.1  # speaking with the actor again
    assert abs(res.dur_ms - 2500) < 60


def test_breaks_split_into_sentence_breaks_and_commas():
    assert phrases.split_breaks("Ừ. Chuyện đính hôn, thật sự xin lỗi cô.") == (1, 1)
    assert phrases.split_breaks("Hả?! Sao... thế à, anh") == (2, 1)
    assert phrases.split_breaks("Sao?!") == (0, 0)


def test_the_longest_silences_are_the_breaks_and_are_lengthened():
    # silences of 300, 150 and 90 ms; one sentence break and one comma
    regions = [(0, 1000), (1300, 2000), (2150, 2500), (2590, 3000)]
    adds = phrases.pause_adds(regions, 1, 1, 600, 400, 2000)
    assert adds == [(1000, 1300, 300), (2000, 2150, 250)]
    # not enough room: both in proportion
    adds = phrases.pause_adds(regions, 1, 1, 600, 400, 275)
    assert adds == [(1000, 1300, 150), (2000, 2150, 125)]
    # a silence already long enough, or too short to be a pause, is left alone
    assert phrases.pause_adds([(0, 500), (1200, 1500)], 1, 0, 600, 400, 2000) == []
    assert phrases.pause_adds([(0, 500), (600, 900)], 1, 0, 600, 400, 2000) == []
    assert phrases.pause_adds(regions, 1, 1, 600, 400, 20) == []


def test_words_move_with_the_silences_inserted_before_them():
    ins = [(1150, 300), (2075, 250)]
    assert phrases.shifted(1000, ins) == 1000
    assert phrases.shifted(1300, ins) == 1600
    assert phrases.shifted(2200, ins) == 2750


def test_lengthen_pauses_inserts_silence_inside_the_pause(tmp_path):
    from dub.contracts.v1 import PauseReq

    sr = 24000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    take = np.concatenate([tone, np.zeros(sr * 3 // 10, np.float32), tone[: sr // 2]])
    cas = CAS(tmp_path / "cas")
    src = tmp_path / "take.wav"
    write_wav(src, take, sr)
    key = cas.put_file(src)
    res = phrases.lengthen_pauses(
        PauseReq(audio_key=key, stops=1, commas=0, stop_ms=600, comma_ms=400, max_ms=3000), cas
    )
    assert res.audio_key != key and len(res.inserts) == 1
    pos, add = res.inserts[0]
    assert 1000 < pos < 1300 and add == 300 and abs(res.dur_ms - 2100) < 15
    out, _ = read_wav(cas.path(res.audio_key))
    env = np.abs(out[:, 0])
    ms = lambda a, b: env[a * sr // 1000 : b * sr // 1000].max()  # noqa: E731
    assert ms(1010, 1590) < 0.01  # one pause of 600 ms
    assert ms(1620, 2050) > 0.1  # the second sentence, later
    # no room: unchanged
    same = phrases.lengthen_pauses(
        PauseReq(audio_key=key, stops=1, commas=0, stop_ms=600, comma_ms=400, max_ms=1800), cas
    )
    assert same.audio_key == key and not same.inserts
