"""A take cut off at its end (dub.ops.media.end_level, qa.QaResult.mark_cut): M15."""

from __future__ import annotations

import numpy as np

from dub.contracts.v1 import AudioReq
from dub.ops import media
from dub.ops.audio_io import write_wav
from dub.ops.qa import QaResult
from dub.store.cas import CAS

SR = 24000


def _put(cas: CAS, x: np.ndarray) -> str:
    p = cas.tmp_path(".wav")
    write_wav(p, x.astype(np.float32), SR)
    return cas.put_file(p, move=True)


def _voice(ms: int) -> np.ndarray:
    t = np.arange(SR * ms // 1000) / SR
    return 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * np.sin(2 * np.pi * 4 * t))


def test_a_voice_that_fades_out_is_not_cut_and_one_that_stops_loud_is(tmp_path):
    cas = CAS(tmp_path / "cas")
    fade = _voice(600)
    fade[-SR // 10 :] *= np.linspace(1, 0, SR // 10) ** 3  # the last 100 ms die away
    ends_well = np.concatenate([fade, np.zeros(SR // 10)])  # then the engine's silence
    cut = _voice(600)  # the voice runs to the last sample
    got_ok = media.end_level(AudioReq(audio_key=_put(cas, ends_well)), cas).db
    got_cut = media.end_level(AudioReq(audio_key=_put(cas, cut)), cas).db
    assert got_ok is not None and got_ok < -40
    assert got_cut is not None and got_cut > -3
    assert media.end_level(AudioReq(audio_key=_put(cas, np.zeros(SR))), cas).db is None


def test_a_cut_take_fails_and_loses_to_one_that_is_not():
    a = QaResult(cer=0.0, sim_ratio=0.9, tail=1.0, passed=True)
    b = QaResult(cer=0.05, sim_ratio=0.85, tail=1.0, passed=False)
    a.mark_cut(-1.0)
    assert not a.passed and a.cut and "cut off" in a.reasons[0]
    assert b.score > a.score  # among takes that all fail, the cut one is not kept
