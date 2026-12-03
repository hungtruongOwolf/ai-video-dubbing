"""How fast, and how faithful, is the back-check ASR in cheaper settings? (M19, 2026-12-03)

After OmniVoice's FlashInfer path, the GPU's ASR lane is the longest of a dub (818 s busy on
the 38-minute drama against 578 s of TTS): every take is transcribed by PhoWhisper-large
(CTranslate2, float16, beam 5) to check that it says its text. Here the same takes of a
finished dub go through the production back-check path (FasterWhisperASR.run_batch, batches
of 16) in each arm:

  f16_b5    float16, beam 5 (the dub's setting)
  f16_b1    float16, greedy
  i8_b5     int8_float16, beam 5
  i8_b1     int8_float16, greedy

Per arm: seconds per take, CER against the text, and how many QA verdicts (CER over
qa.cer_max) differ from f16_b5's.

Pod (asr env, the repo's src on the path; `dub exp` runs the core env, without CTranslate2):
    cd /workspace/dub/repo && DUB_LOCAL_STORE=/dub-local ../envs/asr/bin/python \\
        experiments/backcheck_speed.py ../ws/jobs/<job> [--takes 160]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dub.contracts.v1 import AudioReq, TranscribeReq, Word  # noqa: E402
from dub.core.config import load_config  # noqa: E402
from dub.core.provider_api import RunCtx  # noqa: E402
from dub.ops import media  # noqa: E402
from dub.ops.align import cer  # noqa: E402
from dub.ops.qa import plausible  # noqa: E402
from dub.providers.asr_whisper import FasterWhisperASR  # noqa: E402
from dub.store import Workspace, local_store  # noqa: E402

ARMS = {
    "f16_b5": {"compute_type": "float16", "beam_size": 5},
    "f16_b1": {"compute_type": "float16", "beam_size": 1},
    "i8_b5": {"compute_type": "int8_float16", "beam_size": 5},
    "i8_b1": {"compute_type": "int8_float16", "beam_size": 1},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--takes", type=int, default=160)
    data = Path(os.environ.get("DUB_EXP_DATA", "/workspace/dub/experiments"))
    ap.add_argument("--out", type=Path, default=data / "results" / "backcheck_speed.json")
    a = ap.parse_args()
    cfg = load_config()
    cas = Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                         db_path=Path("/tmp/exp.sqlite"), local=local_store()).cas  # fmt: skip
    rows = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    takes = []
    for r in rows:
        p = r.get("placement")
        if p and p["variant"] != "original" and cas.exists(p["audio_key"]):
            k16 = media.to_mono16k(AudioReq(audio_key=p["audio_key"]), cas)
            takes.append((p["text"], k16.audio_key, k16.dur_ms))
        if len(takes) >= a.takes:
            break
    print(len(takes), "takes", flush=True)
    m = cfg.providers["phowhisper_large_ct2"]
    cer_max = cfg.dub.qa.cer_max
    res: dict = {"takes": len(takes), "arms": {}}
    verdicts: dict[str, list[bool]] = {}
    for arm, over in ARMS.items():
        asr = FasterWhisperASR(m)
        ctx = RunCtx(cas=cas, manifest=m, params={**m.params, **over},
                     prompts_dir=cfg.prompts_dir, log=lambda _: None)  # fmt: skip
        reqs = [TranscribeReq(audio_key=k, lang="vi", expected_text=t) for t, k, _ in takes]
        asr.run_batch("asr.backcheck", reqs[:16], ctx)  # load + warm-up
        t0 = time.time()
        out = []
        for i in range(0, len(reqs), 16):
            out += asr.run_batch("asr.backcheck", reqs[i : i + 16], ctx)
        wall = time.time() - t0
        cers = []
        for (text, _k, dur), tl in zip(takes, out, strict=True):
            words = plausible([Word.model_validate(w.model_dump()) for w in tl.words], dur,
                              text, "syllable", " ")  # fmt: skip
            cers.append(round(min(1.0, cer(text, " ".join(w.w for w in words), "vi")), 3))
        verdicts[arm] = [c > cer_max for c in cers]
        res["arms"][arm] = {
            "ms_per_take": round(wall / len(takes) * 1000, 1),
            "cer_mean": round(sum(cers) / len(cers), 4),
            "over_cer_max": sum(verdicts[arm]),
            "verdicts_differ_from_f16_b5": sum(
                x != y for x, y in zip(verdicts[arm], verdicts["f16_b5"], strict=True)),
        }  # fmt: skip
        print(arm, json.dumps(res["arms"][arm]), flush=True)
        del asr
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
