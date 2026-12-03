"""Can the speaker turns be transcribed side by side without changing a word? (M19, 2026-12-03)

With several speakers the source is transcribed again turn by turn (pipeline stage 3: a
whole-file pass merged words across turns). The turns are decoded one after another: ~105 s
of the drama's 218 s "who speaks" stage, the GPU 40% busy. Batched decoding was twice as fast
but moved word timings (eval zh-short-drama overflow 5 -> 12), so it is off.

Each turn is decoded on its own either way (condition_on_previous_text is off, no initial
prompt): the turns can be split into N runs of consecutive turns, each run decoded by its own
CTranslate2 worker (`num_workers`: N workers on one GPU share one copy of the weights, each on
its own CUDA stream), the decoding of every turn unchanged. Only the first turn of each run
starts without the previous turn's last word time, which faster-whisper uses to trim an
overlong first word.

Arms: sequential twice (what any rerun moves: the temperature fallback samples), then 2, 3 and
4 workers. Per arm: wall seconds, and against the first sequential run the words whose text
differs and those whose start or end moved by more than 20 ms.

Pod (asr env):
    cd /workspace/dub/repo && DUB_LOCAL_STORE=/dub-local ../envs/asr/bin/python \\
        experiments/turn_asr_parallel.py AUDIO_KEY CLIPS.json [--lang zh]
CLIPS.json: [[start_ms, end_ms], ...] (dub.ops.segment.turn_clips of the job's turns).
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dub.contracts.v1 import AudioReq  # noqa: E402
from dub.core.config import load_config  # noqa: E402
from dub.ops import media  # noqa: E402
from dub.ops.audio_io import read_wav  # noqa: E402
from dub.store import Workspace, local_store  # noqa: E402


def runs_of(clips: list[list[int]], n: int) -> list[list[list[int]]]:
    """n runs of consecutive clips with about the same speech in each."""
    total = sum(e - s for s, e in clips)
    out: list[list[list[int]]] = [[]]
    acc = 0
    for c in clips:
        if acc >= total * len(out) / n and len(out) < n:
            out.append([])
        out[-1].append(c)
        acc += c[1] - c[0]
    return [r for r in out if r]


def decode(model, audio, clips: list[list[int]], lang: str) -> list[tuple[str, int, int]]:
    segments, _info = model.transcribe(
        audio, language=lang, word_timestamps=True, vad_filter=False, beam_size=5,
        condition_on_previous_text=False,
        clip_timestamps=[round(t / 1000, 3) for c in clips for t in c],
    )  # fmt: skip
    return [(w.word.strip(), round(w.start * 1000), round(w.end * 1000))
            for seg in segments for w in seg.words or [] if w.word.strip()]  # fmt: skip


def compare(ref: list[tuple[str, int, int]], got: list[tuple[str, int, int]]) -> dict:
    sm = difflib.SequenceMatcher(a=[w for w, _, _ in ref], b=[w for w, _, _ in got],
                                 autojunk=False)  # fmt: skip
    same = sum(b.size for b in sm.get_matching_blocks())
    moved = 0
    for b in sm.get_matching_blocks():
        for k in range(b.size):
            r, g = ref[b.a + k], got[b.b + k]
            moved += abs(r[1] - g[1]) > 20 or abs(r[2] - g[2]) > 20
    return {"words": len(got), "text_differs": max(len(ref), len(got)) - same, "moved": moved}


def main() -> None:
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("audio_key")
    ap.add_argument("clips", type=Path)
    ap.add_argument("--lang", default="zh")
    data = Path(os.environ.get("DUB_EXP_DATA", "/workspace/dub/experiments"))
    ap.add_argument("--out", type=Path, default=data / "results" / "turn_asr_parallel.json")
    a = ap.parse_args()
    cfg = load_config()
    ws = Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                        db_path=Path("/tmp/exp.sqlite"), local=local_store())  # fmt: skip
    k16 = media.to_mono16k(AudioReq(audio_key=a.audio_key), ws.cas)
    audio, sr = read_wav(ws.cas.path(k16.audio_key))
    audio = audio.mean(axis=1)
    clips = json.loads(a.clips.read_text(encoding="utf-8"))
    p = cfg.providers["whisper_large_v3"].params
    path = snapshot_download(p["model"], revision=p.get("revision"),
                             cache_dir=os.environ.get("DUB_HF_CACHE"))  # fmt: skip
    print(len(clips), "turns,", round(sum(e - s for s, e in clips) / 1000), "s of speech",
          flush=True)  # fmt: skip
    res: dict = {"turns": len(clips), "arms": {}}
    ref = None
    for arm, n in (("seq", 1), ("seq_again", 1), ("par2", 2), ("par3", 3), ("par4", 4)):
        model = WhisperModel(path, device="cuda", compute_type="float16", num_workers=n)
        decode(model, audio, clips[:3], a.lang)  # warm-up
        runs = runs_of(clips, n)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(n) as ex:
            parts = list(ex.map(decode, [model] * n, [audio] * n, runs, [a.lang] * n))
        wall = time.perf_counter() - t0
        words = [w for part in parts for w in part]
        if ref is None:
            ref = words
        row = {"workers": n, "wall_s": round(wall, 1), **compare(ref, words)}
        res["arms"][arm] = row
        print(arm, json.dumps(row), flush=True)
        del model
        gc.collect()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
