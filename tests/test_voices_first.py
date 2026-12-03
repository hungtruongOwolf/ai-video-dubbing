"""M19: with several voices the source is transcribed turn by turn only."""

from __future__ import annotations

import json
import shutil

import pytest

from tests.conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _run(demo_files, tmp_path, name: str, *extra: str) -> tuple[list, list[str]]:
    from dub.cli import main

    folder = tmp_path / name
    folder.mkdir()
    video = folder / demo_files.name  # the video alone: no transcript to replay
    shutil.copy2(demo_files, video)
    ws = tmp_path / f"ws-{name}"
    args = ["run", str(video), "--to", "vi", "--from", "en", "--fake", "--speakers", "2",
            "--no-hardsubs", "--workspace", str(ws), *extra]  # fmt: skip
    assert main(args) == 0
    job = next(p for p in (ws / "jobs").iterdir() if p.is_dir())
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    trace = json.loads((job / "trace.json").read_text(encoding="utf-8"))["traceEvents"]
    ops = [e["name"] for e in trace if e.get("ph") == "X"]
    dub = [(u["unit"], u.get("translation"), (u.get("placement") or {}).get("audio_key"))
           for u in units]  # fmt: skip
    return dub, ops


@pytest.mark.parametrize("voices", [1, 2])
def test_the_whole_file_pass_only_when_one_voice(demo_files, tmp_path, monkeypatch, voices):
    """Two voices on the separated speech: no whole-file pass. One (the mix counted two):
    the whole file is transcribed after all. The same dub either way."""
    from dub.contracts.v1 import Diarization, Turn
    from dub.providers import fake

    real = fake.FakeDiarizer.op_audio_diarize

    def diarize(self, req, ctx):
        d = real(self, req, ctx)
        if voices == 1:
            return d
        turns = [Turn(speaker=f"S{i % 2 + 1}", start_ms=t.start_ms, end_ms=t.end_ms)
                 for i, t in enumerate(d.turns)]  # fmt: skip
        return Diarization(turns=turns, speakers=sorted({t.speaker for t in turns}))

    monkeypatch.setattr(fake.FakeDiarizer, "op_audio_diarize", diarize)
    dub, ops = _run(demo_files, tmp_path, "first")
    dub_both, ops_both = _run(demo_files, tmp_path, "both",
                              "--param", "dub.throughput.voices_first=false")  # fmt: skip
    skipped = 1 if voices == 2 else 0
    assert ops_both.count("asr.transcribe") == ops.count("asr.transcribe") + skipped
    assert dub == dub_both
