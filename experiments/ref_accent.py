"""Does the voice reference make the dub sound foreign? (2026-11-30)

The user hears some lines of the 38-minute zh drama's Vietnamese dub as "lơ lớ" (a foreign
accent) and suspects the cloned voices' references are too short. On that dub, lines cloned
from a reference under 3 s were less like their speaker (sim_ratio 0.785 against 0.89-0.94).

The same lines of the same speakers, voiced with the reference changed:
  short    one clean clip of the speaker, the shortest of its style bank (2.4-3.3 s)
  mid      the clip closest to 5.5 s
  long     the longest clean clip (6.4-9.6 s)
  concat   the three longest joined (15-25 s)
  selfref  Vietnamese in the speaker's cloned voice: four neutral sentences voiced from
           `long`, the two that sound most Vietnamese (Whisper p(vi); CER <= 0.1) joined
  native   a native Vietnamese voice (VieNeu's own voice) reading two sentences: the floor of
           the accent, not the actor's voice
  vieneu   VieNeu cloning `long` (the engine of the drama's short lines)
Per take: Whisper large-v3 language probabilities (p(vi), p(zh)); PhoWhisper CER;
ECAPA similarity to the speaker's centroid over its self_sim (the QA gate's sim_ratio). The
takes' keys are saved for DNSMOS on the laptop.

Pod (workers running):
    envs/core/bin/python experiments/ref_accent.py --job ws/jobs/<job dir>
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

SPEAKERS = ["S2", "S5", "S1", "S4"]
LINES_PER_SPEAKER = 10
SEEDS = [1, 2]
UNITS_PER_S = 4.7
SELF_SENTENCES = [
    "Anh đã nói với em rồi, chuyện này không đơn giản như vậy.",
    "Mẹ vừa gọi điện, bảo cuối tuần cả nhà về ăn cơm.",
    "Em cứ nghỉ ngơi cho khỏe, mọi việc để anh lo.",
    "Hôm qua tôi về muộn vì phải ở lại làm thêm một chút.",
]


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


def main() -> None:
    import argparse

    from dub.contracts.v1 import AudioReq, TrimReq, Word
    from dub.ops import media
    from dub.ops.align import cer
    from dub.ops.audio_io import read_wav, write_wav
    from dub.ops.qa import cosine, plausible
    from dub.ops.timing import count_units

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    cas = _ws().cas
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    main_ref = {r["speaker"]: r for r in refs["refs"]}

    def linear_ms(text: str) -> int:
        return round(count_units(text, "syllable") / UNITS_PER_S * 1000)

    def measure(key: str, text: str, speaker: str) -> dict:
        tr = media.trim(TrimReq(audio_key=key), cas)
        k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
        lid = run_worker("asr", "whisper_large_v3", "asr.transcribe",
                         {"audio_key": k16, "lang": "auto", "detect_only": True})  # fmt: skip
        heard = run_worker("asr", "phowhisper_large_ct2", "asr.backcheck",
                           {"audio_key": k16, "lang": "vi"})  # fmt: skip
        words = [Word.model_validate(w) for w in heard["words"]]
        kept = plausible(words, tr.dur_ms, text, "syllable", " ")
        e = min(1.0, cer(text, " ".join(w.w for w in kept)))
        vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16})
        r = main_ref[speaker]
        sim = (
            cosine(vec["vectors"][0], r["centroid"]) / r["self_sim"] if r.get("centroid") else None
        )
        probs = lid.get("lang_probs") or {}
        return {
            "audio_key": tr.audio_key, "dur_ms": tr.dur_ms, "lang": lid["lang"],
            "p_vi": probs.get("vi", 0.0), "p_zh": probs.get("zh", 0.0), "cer": round(e, 3),
            "sim_ratio": None if sim is None else round(sim, 3),
            "heard": " ".join(w.w for w in words),
        }  # fmt: skip

    def omni(text: str, key: str, ref_text: str | None, seed: int, speaker: str) -> str:
        req = {"unit_id": f"exp-{speaker}", "text": text, "lang": "vi", "speaker": speaker,
               "seed": seed, "voice_key": key, "voice_text": ref_text,
               "target_ms": linear_ms(text)}  # fmt: skip
        return run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]

    def vieneu(text: str, key: str | None, seed: int, speaker: str) -> str:
        req = {"unit_id": f"exp-{speaker}", "text": text, "lang": "vi", "speaker": speaker,
               "seed": seed, "voice_key": key}  # fmt: skip
        return run_worker("tts2", "vieneu_v3_turbo", "tts.synthesize", req)["audio_key"]

    def join(keys: list[str], gap_ms: int = 250) -> str:
        parts = []
        sr0 = None
        for k in keys:
            x, sr = read_wav(cas.path(k))
            sr0 = sr0 or sr
            assert sr == sr0, (sr, sr0)
            parts += [x.mean(axis=1), np.zeros(int(sr * gap_ms / 1000), dtype=np.float32)]
        tmp = cas.tmp_path(".wav")
        write_wav(tmp, np.concatenate(parts[:-1]), sr0)
        return cas.put_file(tmp, move=True)

    def pool(fn, items):
        with ThreadPoolExecutor(a.threads) as ex:
            return list(ex.map(fn, items))

    # a native Vietnamese voice (VieNeu's own), two sentences joined: the accent's floor
    nat = [media.trim(TrimReq(audio_key=vieneu(s, None, 7, "native")), cas).audio_key
           for s in SELF_SENTENCES[:2]]  # fmt: skip
    native = (join(nat), " ".join(SELF_SENTENCES[:2]))

    conds: dict[str, dict[str, tuple]] = {}
    lines: dict[str, list[str]] = {}
    for spk in SPEAKERS:
        styles = sorted((s for s in refs["styles"] if s["speaker"] == spk),
                        key=lambda s: s["seconds"])  # fmt: skip
        short, long_ = styles[0], styles[-1]
        mid = min(styles, key=lambda s: abs(s["seconds"] - 5.5))
        top3 = styles[-3:]
        concat = (join([s["audio_key"] for s in top3]), "，".join(s["text"] for s in top3),
                  round(sum(s["seconds"] for s in top3) + 0.5, 1))  # fmt: skip
        # selfref: Vietnamese voiced from `long`, the two most Vietnamese-sounding takes
        cands = pool(lambda s, lk=long_, sp=spk: (s, measure(omni(s, lk["audio_key"], lk["text"],
                                                                  11, sp), s, sp)),
                     SELF_SENTENCES)  # fmt: skip
        good = sorted(cands, key=lambda c: (c[1]["cer"] > 0.1, -c[1]["p_vi"]))[:2]
        selfref = (join([c[1]["audio_key"] for c in good]), " ".join(c[0] for c in good),
                   round(sum(c[1]["dur_ms"] for c in good) / 1000 + 0.25, 1))  # fmt: skip
        conds[spk] = {
            "short": (short["audio_key"], short["text"], short["seconds"]),
            "mid": (mid["audio_key"], mid["text"], mid["seconds"]),
            "long": (long_["audio_key"], long_["text"], long_["seconds"]),
            "concat": concat,
            "selfref": selfref,
            "native": (native[0], native[1], None),
            "vieneu": (long_["audio_key"], None, long_["seconds"]),
        }
        texts, seen = [], set()
        for u in units:
            p = u["placement"]
            t = p["text"].strip()
            if (u["unit"]["speaker"] == spk and p["variant"] != "original" and t not in seen
                    and 8 <= count_units(t, "syllable") <= 20):  # fmt: skip
                texts.append(t)
                seen.add(t)
        step = max(1, len(texts) // LINES_PER_SPEAKER)
        lines[spk] = texts[::step][:LINES_PER_SPEAKER]
        print(
            spk,
            {c: v[2] for c, v in conds[spk].items()},
            "selfref from",
            [round(c[1]["p_vi"], 3) for c in cands],
            flush=True,
        )

    jobs = [(spk, c, li, seed) for spk in SPEAKERS for c in conds[spk]
            for li in range(len(lines[spk])) for seed in SEEDS]  # fmt: skip

    def one(j):
        spk, c, li, seed = j
        key, ref_text, secs = conds[spk][c]
        text = lines[spk][li]
        k = vieneu(text, key, seed, spk) if c == "vieneu" else omni(text, key, ref_text, seed, spk)
        return {"speaker": spk, "cond": c, "ref_s": secs, "line": text, "seed": seed,
                **measure(k, text, spk)}  # fmt: skip

    rows = pool(one, jobs)
    out = data_dir() / "results" / "ref_accent.json"
    save_json(out, {"conds": {s: {c: list(v) for c, v in d.items()} for s, d in conds.items()},
                    "lines": lines, "rows": rows})  # fmt: skip
    print(f"\n{'condition':<9} {'ref s':>6} {'p(vi)':>6} {'p(vi)<0.9':>9} {'p(zh)':>6} "
          f"{'CER':>6} {'sim':>6}")  # fmt: skip
    for c in conds[SPEAKERS[0]]:
        sel = [r for r in rows if r["cond"] == c]
        secs = [r["ref_s"] for r in sel if r["ref_s"]]
        sims = [r["sim_ratio"] for r in sel if r["sim_ratio"] is not None]
        p_vi = st.fmean(r["p_vi"] for r in sel)
        print(f"{c:<9} {st.fmean(secs) if secs else 0:6.1f} {p_vi:6.3f} "
              f"{sum(r['p_vi'] < 0.9 for r in sel) / len(sel):9.0%} "
              f"{st.fmean(r['p_zh'] for r in sel):6.3f} {st.fmean(r['cer'] for r in sel):6.3f} "
              f"{st.fmean(sims) if sims else 0:6.3f}", flush=True)  # fmt: skip
    print("saved", out)


if __name__ == "__main__":
    main()
