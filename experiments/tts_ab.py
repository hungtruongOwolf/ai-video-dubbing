"""Which TTS voices a cloned Vietnamese line most naturally? (2026-11-30)

The owner finds the cloned voices "not quite natural yet" and asked to try other models, e.g.
hynt/F5-TTS-Vietnamese-ViVoice. The same lines of the 38-minute drama's dub (its translations,
its voices' Vietnamese self-references as the prompt, the same requested length) voiced by:

  omni      OmniVoice, the incumbent (k2-fsa/OmniVoice)
  khanh     KhanhTTS: OmniVoice fine-tuned on ~1500 h of Vietnamese + English
  f5        F5-TTS fine-tuned on ~6000 h of Vietnamese (hynt, 2026-11 checkpoint)
  f5_free   F5 at its own length (no length asked): its rhythm when not squeezed

Each take asks for the length the dub's own clip has (+ OmniVoice's usual lead silence, the
same for every engine). Per take: PhoWhisper's CER, Whisper's p(vi), ECAPA likeness to the
speaker over its self-similarity (the QA gate's sim_ratio), the end level (cut off above
qa.cut_end_db), the speech's length against the dub's clip. Naturalness: DNSMOS on the laptop
(tools/dnsmos.py) and the owner's ears (tools/listening_kit.py).

Pod (workers running):
    envs/core/bin/python experiments/tts_ab.py --job ../ws/jobs/<drama job> [--lines 48]
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

ARMS = {  # arm -> (worker env, provider, length asked[, params])
    "omni": ("tts", "omnivoice", True),
    "khanh": ("tts", "khanhtts_omnivoice", True),
    "f5": ("f5", "f5_vi_vivoice", True),
    "f5_free": ("f5", "f5_vi_vivoice", False),
    "gomni": ("tts", "g_omnivoice", True),  # gated: only with --arms ...,gomni and HF_TOKEN
    # 2026-12-02 (speed): OmniVoice with fewer diffusion steps (the dub uses 32)
    "omni16": ("tts", "omnivoice", True, {"num_step": 16}),
    "omni12": ("tts", "omnivoice", True, {"num_step": 12}),
    "omni8": ("tts", "omnivoice", True, {"num_step": 8}),
    # M19: the backbone's unused KV cache off (same computation, should be the same takes)
    "omni_nocache": ("tts", "omnivoice", True, {"llm_cache": False}),
}
LEAD_MS = 250  # OmniVoice leaves ~250-340 ms of silence inside the length it is asked for
SEED = 1


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


_SYL = re.compile(r"[^\W\d_]+")


def d_count(text: str) -> int:
    return sum(1 for w in _SYL.findall(text.lower()) if w.startswith("đ"))


def d_ok(ref: str, hyp: str) -> list[int]:
    """Per syllable of `ref` starting with đ: (đ syllables heard with đ, đ syllables aligned
    to a heard syllable), aligning the syllables (difflib)."""
    import difflib

    r, h = _SYL.findall(ref.lower()), _SYL.findall(hyp.lower())
    ok = n = 0
    sm = difflib.SequenceMatcher(a=[x[1:] or x for x in r], b=[x[1:] or x for x in h])
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag in ("equal", "replace") and i1 - i0 == j1 - j0:
            for i, j in zip(range(i0, i1), range(j0, j1), strict=True):
                if r[i].startswith("đ"):
                    n += 1
                    ok += h[j].startswith("đ")
    return [ok, n]


def length_class(n: int) -> str:
    return "short" if n <= 6 else "medium" if n <= 15 else "long"


def main() -> None:
    import argparse

    from dub.contracts.v1 import AudioReq, TrimReq, Word
    from dub.core.config import load_config
    from dub.ops import media
    from dub.ops.align import cer
    from dub.ops.qa import cosine, plausible
    from dub.ops.timing import count_units

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--lines", type=int, default=48)
    ap.add_argument("--arms", default="omni,khanh,f5,f5_free")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="tts_ab.json")
    # 2026-12-02: the owner hears "đâu" as "tâu", "được" with a t: lines with at least this
    # many syllables starting with đ, and Whisper's reading of each take (PhoWhisper's language
    # model writes the word it expects)
    ap.add_argument("--min-d", type=int, default=0)
    a = ap.parse_args()
    arms = a.arms.split(",")
    cas = _ws().cas
    cut_db = load_config().dub.qa.cut_end_db
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    rows_sr = json.loads((a.job / "self_refs.json").read_text(encoding="utf-8"))["rows"]
    main_ref = {r["speaker"]: r for r in refs["refs"]}

    def self_of(row: dict) -> tuple[str, str] | None:
        if not row or not row.get("kept") or not row.get("ref"):
            return None
        return row["ref"], " ".join(row["candidates"][i]["text"] for i in row["kept"])

    by_unit = {r["unit_id"]: r for r in rows_sr if r.get("unit_id")}
    main_self = {r["speaker"]: self_of(r) for r in rows_sr if r["kind"] == "reference"}

    def prompt_for(u: dict) -> tuple[str, str] | None:
        return self_of(by_unit.get(u.get("voice_ref") or "")) or main_self.get(
            u["unit"]["speaker"])  # fmt: skip

    # lines the dub voiced, without digits (F5 reads raw text), each with a Vietnamese prompt;
    # by speaker in proportion and by length class
    cands = [u for u in units if u.get("placement") and u["placement"]["variant"] != "original"
             and not re.search(r"\d", u["placement"]["text"])
             and u["unit"]["speaker"] in main_ref and prompt_for(u)
             and cas.exists(prompt_for(u)[0])  # its prompt still in the CAS (gc)
             and d_count(u["placement"]["text"]) >= a.min_d]  # fmt: skip
    rng = random.Random(20261130)
    rng.shuffle(cands)
    groups = defaultdict(list)
    for u in cands:
        n = count_units(u["placement"]["text"], "syllable")
        groups[(u["unit"]["speaker"], length_class(n))].append(u)
    picked: list[dict] = []
    while len(picked) < min(a.lines, len(cands)):
        for g in sorted(groups, key=lambda k: -len(groups[k])):
            if groups[g] and len(picked) < a.lines:
                picked.append(groups[g].pop())

    def measure(key: str, text: str, speaker: str) -> dict:
        end = media.end_level(AudioReq(audio_key=key), cas).db
        tr = media.trim(TrimReq(audio_key=key), cas)
        k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
        heard = run_worker("asr", "phowhisper_large_ct2", "asr.backcheck",
                           {"audio_key": k16, "lang": "vi"})  # fmt: skip
        words = [Word.model_validate(w) for w in heard["words"]]
        kept = plausible(words, tr.dur_ms, text, "syllable", " ")
        lid = run_worker("asr", "whisper_large_v3", "asr.transcribe",
                         {"audio_key": k16, "lang": "auto", "detect_only": True})  # fmt: skip
        r = main_ref[speaker]
        sim = None
        if tr.dur_ms >= 600 and r.get("centroid"):
            vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16})
            sim = round(cosine(vec["vectors"][0], r["centroid"]) / r["self_sim"], 3)
        d = {}
        if a.min_d:
            wh = run_worker("asr", "whisper_large_v3", "asr.transcribe",
                            {"audio_key": k16, "lang": "vi"})  # fmt: skip
            heard_w = " ".join(w["w"] for w in wh["words"])
            d = {"heard_whisper": heard_w, "d_ok_whisper": d_ok(text, heard_w),
                 "d_ok_pho": d_ok(text, " ".join(w.w for w in words))}  # fmt: skip
        return {**d, "audio_key": tr.audio_key, "raw_key": key, "speech_ms": tr.dur_ms,
                "end_db": end, "cut": end is not None and end > cut_db, "sim_ratio": sim,
                "p_vi": round((lid.get("lang_probs") or {}).get("vi", 0.0), 4),
                "cer": round(min(1.0, cer(text, " ".join(w.w for w in kept))), 3),
                "heard": " ".join(w.w for w in words)}  # fmt: skip

    def synth(j):
        arm, u = j
        env, pid, exact, *more = ARMS[arm]
        p = u["placement"]
        key, ptext = prompt_for(u)
        req = {"unit_id": f"exp-{u['unit']['id']}", "text": p["text"], "lang": "vi",
               "speaker": u["unit"]["speaker"], "seed": SEED, "voice_key": key,
               "voice_text": ptext}  # fmt: skip
        if exact:
            req["target_ms"] = p["clip_ms"] + (LEAD_MS if pid != "f5_vi_vivoice" else 0)
        try:
            out = run_worker(env, pid, "tts.synthesize", req, more[0] if more else None)
            return arm, u, req, out["audio_key"], None
        except Exception as e:  # noqa: BLE001 - reported per take
            return arm, u, req, None, str(e)[:300]

    def one(x):
        arm, u, req, out, err = x
        p = u["placement"]
        if err is None:
            try:
                m = measure(out, p["text"], u["unit"]["speaker"])
            except Exception as e:  # noqa: BLE001 - reported per take
                err = str(e)[:300]
        if err is not None:
            return {"arm": arm, "unit": u["unit"]["id"], "error": err}
        return {"arm": arm, "unit": u["unit"]["id"], "speaker": u["unit"]["speaker"],
                "text": p["text"], "units": count_units(p["text"], "syllable"),
                "clip_ms": p["clip_ms"], "dub_key": p["audio_key"],
                "target_ms": req.get("target_ms"), **m}  # fmt: skip

    # each arm's takes are voiced on their own, all at once (the worker batches what is
    # queued), timed: the GPU's throughput per arm; then everything is measured
    import time

    voiced, secs = [], {}
    for arm in arms:
        t0 = time.time()
        with ThreadPoolExecutor(a.threads) as ex:
            voiced += list(ex.map(synth, [(arm, u) for u in picked]))
        secs[arm] = round(time.time() - t0, 1)
        print(f"{arm:<8} voiced {len(picked)} lines in {secs[arm]} s", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, voiced))
    out = data_dir() / "results" / a.out
    save_json(out, {"lines": [u["unit"]["id"] for u in picked], "rows": rows, "seconds": secs})
    for arm in arms:
        sel = [r for r in rows if r["arm"] == arm and "error" not in r]
        n = max(1, len(sel))
        sims = [r["sim_ratio"] for r in sel if r["sim_ratio"] is not None]
        errs = [r["error"] for r in rows if r["arm"] == arm and "error" in r]
        print(f"{arm:<8} {secs[arm]:6.1f} s  takes {len(sel):3d}  "
              f"CER {sum(r['cer'] for r in sel) / n:.3f}  "
              f"p(vi) {sum(r['p_vi'] for r in sel) / n:.3f}  "
              f"sim {sum(sims) / max(1, len(sims)):.3f}  cut {sum(r['cut'] for r in sel):2d}  "
              f"speech/clip {sum(r['speech_ms'] / r['clip_ms'] for r in sel) / n:.2f}  "
              f"errors {len(errs)} {errs[:1]}", flush=True)  # fmt: skip
        if a.min_d:
            for k in ("d_ok_whisper", "d_ok_pho"):
                ok, n_d = (sum(r[k][i] for r in sel) for i in (0, 1))
                print(f"         {k}: {ok} of {n_d} đ syllables heard with đ", flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
