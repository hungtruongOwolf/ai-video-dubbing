"""Does a slower Vietnamese reference make OmniVoice speak slower? (2026-12-02, M16)

Asked for more time, OmniVoice lengthened its pauses, not its speech: the drama's voiced rate
stayed at 5.5 syllables per second (p90 6.6) when lines were given up to their room. It
continues its prompt, and the self-references are the actor's clip saying two sentences at
the planned rate (units / 4.7 per second, pauses included).

The drama's lines (those with 8 or more syllables), each voiced twice at the same length, text
and seed, from:
  now   the clip's self-reference as the dub has it
  slow  the same two sentences re-voiced from the same clip at units / --slow per second
Per take: syllables per voiced second, the pauses inside (dub.ops via experiments/pauses.py),
CER, p(vi), likeness.

Pod (workers running):
    envs/core/bin/python experiments/ref_rate.py --job ../ws/jobs/<drama job> [--slow 3.9]
"""

from __future__ import annotations

import json
import os
import random
import re
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402
from experiments.pauses import silences  # noqa: E402

SEED = 1
REF_SEED = 11
LEAD_MS = 250


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


def main() -> None:
    import argparse

    from dub.contracts.v1 import AudioReq, JoinReq, TrimReq, Word
    from dub.core.config import load_config
    from dub.ops import media
    from dub.ops import self_ref as sr_ops
    from dub.ops.align import cer
    from dub.ops.audio_io import read_wav
    from dub.ops.qa import cosine, plausible
    from dub.ops.timing import count_units

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--slow", type=float, default=3.9)
    ap.add_argument("--lines", type=int, default=120)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="ref_rate.json")
    a = ap.parse_args()
    cas = _ws().cas
    lp = load_config().langpack("vi")
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    rows_sr = json.loads((a.job / "self_refs.json").read_text(encoding="utf-8"))["rows"]
    main_ref = {r["speaker"]: r for r in refs["refs"]}
    style = {s["unit_id"]: s for s in refs.get("styles", []) if s.get("unit_id")}
    by_clip = {r["clip"]: r for r in rows_sr if r.get("ref")}

    def clip_of(u):
        return style.get(u.get("voice_ref") or "") or main_ref[u["unit"]["speaker"]]

    lines = [u for u in units if u.get("placement") and u["placement"]["variant"] != "original"
             and u["unit"]["speaker"] in main_ref and clip_of(u)["audio_key"] in by_clip
             and count_units(u["placement"]["text"], "syllable") >= 8]  # fmt: skip
    random.Random(20261202).shuffle(lines)
    lines = lines[: a.lines]
    clips = {clip_of(u)["audio_key"]: clip_of(u) for u in lines}
    print(f"lines {len(lines)}, clips {len(clips)}", flush=True)

    def tts(text, key, ptext, target, seed, uid):
        req = {"unit_id": f"exp-{uid}", "text": text, "lang": "vi", "speaker": "S",
               "seed": seed, "voice_key": key, "voice_text": ptext,
               "target_ms": target}  # fmt: skip
        return run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]

    def slow_ref(k):
        row, c = by_clip[k], clips[k]
        texts = [row["candidates"][i]["text"] for i in row["kept"]]
        keys = []
        for j, t in enumerate(texts):
            n = count_units(t, lp.speech_unit)
            out = tts(t, k, c.get("text"), round(n / a.slow * 1000), REF_SEED, f"slowref-{j}")
            keys.append(media.trim(TrimReq(audio_key=out), cas).audio_key)
        joined = sr_ops.join(JoinReq(audio_keys=keys), cas)
        return k, (joined.audio_key, " ".join(texts))

    with ThreadPoolExecutor(4) as ex:
        slow = dict(ex.map(slow_ref, list(clips)))

    def voiced_rate(key):
        x, sr = read_wav(cas.path(key))
        return silences(x, sr)

    def one(job):
        arm, u = job
        p, uid = u["placement"], u["unit"]["id"]
        k = clip_of(u)["audio_key"]
        if arm == "now":
            row = by_clip[k]
            pkey = row["ref"]
            ptext = " ".join(row["candidates"][i]["text"] for i in row["kept"])
        else:
            pkey, ptext = slow[k]
        try:
            out = tts(p["text"], pkey, ptext, p["clip_ms"] + LEAD_MS, SEED, uid)
            tr = media.trim(TrimReq(audio_key=out), cas)
            k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
            heard = run_worker("asr", "phowhisper_large_ct2", "asr.backcheck",
                               {"audio_key": k16, "lang": "vi"})  # fmt: skip
            words = [Word.model_validate(w) for w in heard["words"]]
            kept = plausible(words, tr.dur_ms, p["text"], "syllable", " ")
            lid = run_worker("asr", "whisper_large_v3", "asr.transcribe",
                             {"audio_key": k16, "lang": "auto", "detect_only": True})  # fmt: skip
            r = main_ref[u["unit"]["speaker"]]
            vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16})
            gaps, voiced, span = voiced_rate(tr.audio_key)
        except Exception as e:  # noqa: BLE001
            return {"arm": arm, "unit": uid, "error": str(e)[:200]}
        n = len(re.findall(r"\w+", p["text"]))
        return {"arm": arm, "unit": uid, "words": n, "voiced_ms": voiced, "gaps": gaps,
                "rate": round(n / max(0.3, voiced / 1000), 2),
                "cer": round(min(1.0, cer(p["text"], " ".join(w.w for w in kept))), 3),
                "p_vi": round((lid.get("lang_probs") or {}).get("vi", 0.0), 4),
                "sim": round(cosine(vec["vectors"][0], r["centroid"]) / r["self_sim"], 3),
                }  # fmt: skip

    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, [(arm, u) for arm in ("now", "slow") for u in lines]))
    summary = {}
    for arm in ("now", "slow"):
        sel = [r for r in rows if r["arm"] == arm and "error" not in r]
        rates = sorted(r["rate"] for r in sel)
        gaps = [g for r in sel for g in r["gaps"]]
        summary[arm] = {"takes": len(sel), "rate_p50": st.median(rates),
                        "rate_p90": rates[int(0.9 * (len(rates) - 1))],
                        "pause_p50": st.median(gaps) if gaps else None,
                        "pauses_per_line": round(len(gaps) / max(1, len(sel)), 2),
                        "cer": round(st.mean(r["cer"] for r in sel), 3),
                        "p_vi": round(st.mean(r["p_vi"] for r in sel), 3),
                        "sim": round(st.mean(r["sim"] for r in sel), 3)}  # fmt: skip
        print(arm, json.dumps(summary[arm]), flush=True)
    out = data_dir() / "results" / a.out
    save_json(out, {"slow": a.slow, "summary": summary, "rows": rows})
    print("saved", out)


if __name__ == "__main__":
    main()
