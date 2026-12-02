"""Speaker turns transcribed one after another or in batches: time and agreement (2026-12-02, M19)

A video with several speakers is transcribed again turn by turn (E10: a whole-file pass merges
words across turns). One after another this took 110 s on the 38-minute drama. faster-whisper's
BatchedInferencePipeline decodes the same clips in batches (each clip on its own, as before:
the sequential path does not condition on the previous text either). Here both ways on the same
clips (the job's source lines, as the turns): seconds, words, and the character agreement of the
two transcripts (CER of the batched one against the sequential one), per clip and overall.

Pod (workers running):
    envs/core/bin/python experiments/asr_clips.py --job ../ws/jobs/<job> [--batch 16]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402


def main() -> None:
    from dub.ops.align import cer

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--provider", default="whisper_large_v3")
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", default="asr_clips.json")
    a = ap.parse_args()
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    key = json.loads((a.job / "emotion.json").read_text(encoding="utf-8"))["vocals16_key"]
    clips = sorted({(u["unit"]["start_ms"], u["unit"]["end_ms"]) for u in units})
    out = {}
    for name, bs in (("sequential", 0), ("batched", a.batch), ("sequential2", 0)):
        t0 = time.time()
        res = run_worker("asr", a.provider, "asr.transcribe",
                         {"audio_key": key, "lang": a.lang, "clips": clips},
                         {"clips_batch_size": bs, "batch_all_clips": bs > 0})  # fmt: skip
        secs = round(time.time() - t0, 1)
        words = res["words"]
        per = [" ".join(w["w"] for w in words if s <= w["start_ms"] < e) for s, e in clips]
        out[name] = {"seconds": secs, "words": len(words), "per_clip": per}
        print(f"{name:<12} {secs:6.1f} s  {len(words)} words", flush=True)
    seq, bat, seq2 = (out[k]["per_clip"] for k in ("sequential", "batched", "sequential2"))
    joined = "".join
    print(
        f"batched vs sequential: CER {cer(joined(seq), joined(bat)):.4f}; clips that differ "
        f"{sum(x != y for x, y in zip(seq, bat, strict=True))} of {len(clips)}"
    )
    print(f"sequential vs itself:  CER {cer(joined(seq), joined(seq2)):.4f}; clips that differ "
          f"{sum(x != y for x, y in zip(seq, seq2, strict=True))}")  # fmt: skip
    path = data_dir() / "results" / a.out
    save_json(path, {"clips": clips, **out})
    print("saved", path)


if __name__ == "__main__":
    main()
