"""M19: speaker turns decoded side by side give the words of one after another, in order."""

from __future__ import annotations

import types

import numpy as np

from dub.contracts.v1 import TranscribeReq
from dub.core.provider_api import RunCtx
from dub.ops.audio_io import write_wav
from dub.providers import asr_whisper as aw


def test_runs_cover_every_clip_in_order_with_balanced_audio():
    clips = [[i * 1000, i * 1000 + (500 if i % 3 else 2500)] for i in range(30)]
    runs = aw._runs(clips, 3)
    assert [c for r in runs for c in r] == clips and len(runs) == 3
    lengths = [sum(e - s for s, e in r) for r in runs]
    assert max(lengths) - min(lengths) <= 2500
    assert aw._runs(clips[:1], 4) == [clips[:1]]


class _FakeModel:
    """One word per clip, named by the clip's start; records the clips of each call."""

    def __init__(self):
        self.model = types.SimpleNamespace(model_is_loaded=True)
        self.calls: list[int] = []

    def transcribe(self, audio, clip_timestamps=None, **kw):
        assert kw["condition_on_previous_text"] is False
        starts = clip_timestamps[0::2]
        self.calls.append(len(starts))

        def segments():
            for s in starts:
                w = types.SimpleNamespace(word=f" w{s}", start=s, end=s + 0.2, probability=0.9)
                yield types.SimpleNamespace(words=[w])

        return segments(), types.SimpleNamespace(language="zh")


def _transcribe(tmp_path, workers, monkeypatch):
    from dub.core.config import load_config
    from dub.store import Workspace

    cfg = load_config()
    ws = Workspace.open(tmp_path / "ws")
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(16000 * 40, dtype=np.float32), 16000)
    key = ws.cas.put_file(wav)
    monkeypatch.setattr(aw, "TURN_WORKERS", workers)
    m = cfg.providers["whisper_large_v3"]
    asr = aw.FasterWhisperASR(m)
    asr.model = _FakeModel()
    clips = [(i * 1000, i * 1000 + 800) for i in range(36)]
    req = TranscribeReq(audio_key=key, lang="zh", clips=clips)
    ctx = RunCtx(cas=ws.cas, manifest=m, params=m.params, prompts_dir=cfg.prompts_dir,
                 log=lambda _: None)  # fmt: skip
    return asr._transcribe("asr.transcribe", req, ctx), asr.model.calls


def test_turns_side_by_side_give_the_same_words_as_one_after_another(tmp_path, monkeypatch):
    one, t1 = _transcribe(tmp_path / "a", 1, monkeypatch)
    three, t3 = _transcribe(tmp_path / "b", 3, monkeypatch)
    assert [w.model_dump() for w in three.words] == [w.model_dump() for w in one.words]
    assert len(one.words) == 36 and t1 == [36] and len(t3) == 3 and sum(t3) == 36
