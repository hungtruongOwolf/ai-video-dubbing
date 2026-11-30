"""Why are the English dub's lines cut off and sped up? (2026-11-30)

On the eval's vi-documentary case (Vietnamese narration dubbed into English) 9 of 20 lines
were cut off at the length they were planned at (the M15 cut-off check), retaken 1.25x
longer and then played 1.18-1.25x fast to fit; no other case has more than one. Two
suspects: the narrator speaks slowly (~3.0 syllables/s in Vietnamese) and OmniVoice, which
continues its prompt, reads English in that voice slower than the 4.2 syllables/s the
English langpack plans every voice at; or English at 4.2/s is too fast for OmniVoice in any
voice.

The same 20 English lines, voiced by OmniVoice from two references:
  job     the narrator's clip the dub used (Vietnamese, ~3.2 syllables/s)
  native  the en-address case's speaker (English, ~5 syllables/s)
at lengths f x the planned length (units / langpack rate), f in 1.0 .. 1.5, and once with no
length (OmniVoice's own estimate). Per take: the end level of the raw take (cut off above
qa.cut_end_db), the voice's length after trimming, its rate, Whisper's CER.

Pod (workers running):
    envs/core/bin/python experiments/en_cut.py --job ws/jobs/<vi->en job> --native ws/jobs/<en job>
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

FACTORS = [None, 1.0, 1.15, 1.3, 1.5]
SEEDS = [1, 2]


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


def main() -> None:
    import argparse

    from dub.contracts.v1 import AudioReq, TrimReq, Word
    from dub.core.config import load_config
    from dub.ops import media
    from dub.ops.align import cer
    from dub.ops.timing import count_units, predict_ms

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True, help="the vi->en job dir")
    ap.add_argument("--native", type=Path, required=True, help="a job with an English speaker")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="en_cut.json")
    a = ap.parse_args()
    cas = _ws().cas
    cfg = load_config()
    lp = cfg.langpack("en")
    cut_db = cfg.dub.qa.cut_end_db

    def ref_of(job: Path) -> dict:
        return json.loads((job / "refs.json").read_text(encoding="utf-8"))["refs"][0]

    refs = {"job": ref_of(a.job), "native": ref_of(a.native)}
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    lines = [u for u in units if u.get("placement") and u["placement"]["variant"] != "original"]

    def one(j):
        arm, u, f, seed = j
        text = u["placement"]["text"]
        pred = predict_ms(text, lp.speech_unit, lp.units_per_s)
        ref = refs[arm]
        req = {"unit_id": f"exp-{u['unit']['id']}", "text": text, "lang": "en",
               "speaker": "S1", "seed": seed, "voice_key": ref["audio_key"],
               "voice_text": ref["text"]}  # fmt: skip
        if f is not None:
            req["target_ms"] = round(pred * f)
        try:
            key = run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]
            end = media.end_level(AudioReq(audio_key=key), cas).db
            tr = media.trim(TrimReq(audio_key=key), cas)
            k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
            heard = run_worker("asr", "whisper_large_v3", "asr.backcheck",
                               {"audio_key": k16, "lang": "en", "expected_text": text})  # fmt: skip
            words = [Word.model_validate(w) for w in heard["words"]]
            said = " ".join(w.w for w in words)
        except Exception as e:  # noqa: BLE001 - reported per take
            return {"arm": arm, "unit": u["unit"]["id"], "f": f, "seed": seed,
                    "error": str(e)[:200]}  # fmt: skip
        n = count_units(text, lp.speech_unit)
        return {"arm": arm, "unit": u["unit"]["id"], "f": f, "seed": seed, "text": text,
                "units": n, "pred_ms": pred, "target_ms": req.get("target_ms"),
                "end_db": end, "cut": end is not None and end > cut_db,
                "speech_ms": tr.dur_ms, "rate": round(n / max(1, tr.dur_ms) * 1000, 2),
                "cer": round(min(1.0, cer(text, said)), 3), "heard": said,
                "audio_key": tr.audio_key}  # fmt: skip

    jobs = [(arm, u, f, s) for arm in refs for f in FACTORS for u in lines for s in SEEDS]
    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, jobs))
    out = data_dir() / "results" / a.out
    save_json(out, {"refs": {k: {"text": v["text"], "seconds": v["seconds"]}
                             for k, v in refs.items()}, "rows": rows})  # fmt: skip
    for arm in refs:
        for f in FACTORS:
            sel = [r for r in rows if r["arm"] == arm and r["f"] == f and "error" not in r]
            n = max(1, len(sel))
            err = sum(1 for r in rows if r["arm"] == arm and r["f"] == f and "error" in r)
            print(f"{arm:<7} f={f!s:<5} takes {len(sel):3d}  cut {sum(r['cut'] for r in sel):3d}  "
                  f"CER {sum(r['cer'] for r in sel) / n:.3f}  "
                  f"rate {sum(r['rate'] for r in sel) / n:.2f}/s  "
                  f"speech/pred {sum(r['speech_ms'] / r['pred_ms'] for r in sel) / n:.2f}  "
                  f"errors {err}", flush=True)  # fmt: skip
    print("saved", out)


if __name__ == "__main__":
    main()
