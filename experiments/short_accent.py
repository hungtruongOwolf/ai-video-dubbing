"""Why do the dub's short lines sound foreign ("đớt", "lơ lớ")? (2026-11-30)

On the 38-minute zh drama the reviewer hears the accent mostly in short lines. Those (up to 6
syllables in slots up to 1.6 s, `short-line-vi` in configs/dub.yaml) are voiced by VieNeu
cloning the actor's Chinese clip; the longer ones by OmniVoice from the actor's Vietnamese
self-reference (voice.self_ref). On the dub's own back-check, the short lines' syllables were
heard with another tone 2.1-2.3% of the time against 0.1-0.6% for OmniVoice's longer lines,
and 0% for the 15 short lines OmniVoice voiced in longer slots.

The same short lines, voiced four ways (2 seeds each, native 1):
  vieneu_zh    VieNeu cloning the clip the dub used (Chinese): the dub as it is
  vieneu_self  VieNeu cloning the same clip's Vietnamese self-reference
  omni_self    OmniVoice from the self-reference, at the length the timing plans (1.6x a
               short line's linear length, the slot within safe_ratio, never under min_rate)
  native       VieNeu's own voice: a native speaker's floor (not the actor)
Per take: PhoWhisper's transcript (tone errors are counted on the laptop), CER, ECAPA
similarity to the speaker over its self_sim (the QA gate's sim_ratio), length against the slot.

Pod (workers running):
    envs/core/bin/python experiments/short_accent.py --job ws/jobs/<job dir> [--lines 100]
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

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
    from dub.ops.qa import cosine, plausible
    from dub.ops.timing import count_units, exact_target_ms, predict_ms

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--lines", type=int, default=100)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    cas = _ws().cas
    cfg = load_config()
    lp, t = cfg.langpack("vi"), cfg.dub.timing
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    rows_sr = json.loads((a.job / "self_refs.json").read_text(encoding="utf-8"))["rows"]
    main_ref = {r["speaker"]: r for r in refs["refs"]}

    def self_of(row: dict) -> tuple[str, str] | None:
        if not row.get("kept") or not row.get("ref"):
            return None
        return row["ref"], " ".join(row["candidates"][i]["text"] for i in row["kept"])

    by_unit = {r["unit_id"]: r for r in rows_sr if r.get("unit_id")}
    main_self = {r["speaker"]: self_of(r) for r in rows_sr if r["kind"] == "reference"}

    # the short lines the dub voiced with VieNeu, a few per speaker in proportion
    cands = []
    for u in units:
        p = u["placement"]
        if not p or p["variant"] == "original":
            continue
        n = count_units(p["text"], "syllable")
        slot = u["unit"]["end_ms"] - u["unit"]["start_ms"]
        if n <= lp.short_units and slot <= 1600 and u["unit"]["speaker"] in main_ref:
            cands.append(u)
    rng = random.Random(20261130)
    rng.shuffle(cands)
    by_spk = defaultdict(list)
    for u in cands:
        by_spk[u["unit"]["speaker"]].append(u)
    quota = {s: max(1, round(a.lines * len(v) / len(cands))) for s, v in by_spk.items()}
    picked = [u for s, v in by_spk.items() for u in v[: quota[s]]]

    def clip_for(u: dict) -> tuple[str, tuple[str, str] | None]:
        """The Chinese clip the dub voiced the line from, and its self-reference."""
        spk = u["unit"]["speaker"]
        row = by_unit.get(u.get("voice_ref") or "")
        if row:
            return row["clip"], self_of(row) or main_self.get(spk)
        return main_ref[spk]["audio_key"], main_self.get(spk)

    def measure(key: str, text: str, speaker: str) -> dict:
        tr = media.trim(TrimReq(audio_key=key), cas)
        k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
        heard = run_worker("asr", "phowhisper_large_ct2", "asr.backcheck",
                           {"audio_key": k16, "lang": "vi"})  # fmt: skip
        words = [Word.model_validate(w) for w in heard["words"]]
        kept = plausible(words, tr.dur_ms, text, "syllable", " ")
        r = main_ref[speaker]
        sim = None
        if tr.dur_ms >= 600 and r.get("centroid"):
            vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16})
            sim = round(cosine(vec["vectors"][0], r["centroid"]) / r["self_sim"], 3)
        return {"audio_key": tr.audio_key, "dur_ms": tr.dur_ms, "sim_ratio": sim,
                "cer": round(min(1.0, cer(text, " ".join(w.w for w in kept))), 3),
                "heard": " ".join(w.w for w in words)}  # fmt: skip

    def tts(arm: str, u: dict, seed: int) -> str:
        p = u["placement"]
        spk = u["unit"]["speaker"]
        text = p["text"]
        zh, selfref = clip_for(u)
        req = {"unit_id": f"exp-{u['unit']['id']}", "text": text, "lang": "vi",
               "speaker": spk, "seed": seed}  # fmt: skip
        if arm == "omni_self":
            slot = u["unit"]["end_ms"] - u["unit"]["start_ms"]
            pred = predict_ms(text, "syllable", lp.units_per_s, lp.short_boost, lp.short_units)
            req.update(voice_key=selfref[0], voice_text=selfref[1],
                       target_ms=exact_target_ms(slot, pred, t.safe_ratio,
                                                 predict_ms(text, "syllable", lp.units_per_s),
                                                 t.min_rate))  # fmt: skip
            return run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]
        req["voice_key"] = {"vieneu_zh": zh, "vieneu_self": selfref[0] if selfref else None,
                            "native": None}[arm]  # fmt: skip
        return run_worker("tts2", "vieneu_v3_turbo", "tts.synthesize", req)["audio_key"]

    jobs = [(arm, u, s) for u in picked for arm in ("vieneu_zh", "vieneu_self", "omni_self")
            for s in SEEDS] + [("native", u, 7) for u in picked]  # fmt: skip

    def one(j):
        arm, u, seed = j
        try:
            k = tts(arm, u, seed)
            m = measure(k, u["placement"]["text"], u["unit"]["speaker"])
        except Exception as e:  # noqa: BLE001 - reported per take
            return {"arm": arm, "unit": u["unit"]["id"], "seed": seed, "error": str(e)[:200]}
        return {"arm": arm, "unit": u["unit"]["id"], "speaker": u["unit"]["speaker"],
                "seed": seed, "text": u["placement"]["text"],
                "slot_ms": u["unit"]["end_ms"] - u["unit"]["start_ms"],
                "dub_key": u["placement"]["audio_key"], **m}  # fmt: skip

    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, jobs))
    out = data_dir() / "results" / "short_accent.json"
    save_json(out, {"lines": len(picked), "quota": quota, "rows": rows})
    for arm in ("vieneu_zh", "vieneu_self", "omni_self", "native"):
        sel = [r for r in rows if r["arm"] == arm and "error" not in r]
        sims = [r["sim_ratio"] for r in sel if r["sim_ratio"] is not None]
        n = max(1, len(sel))
        err = sum(1 for r in rows if r["arm"] == arm and "error" in r)
        print(f"{arm:<12} takes {len(sel):4d}  CER {sum(r['cer'] for r in sel) / n:.3f}  "
              f"sim {sum(sims) / max(1, len(sims)):.3f}  "
              f"len/slot {sum(r['dur_ms'] / r['slot_ms'] for r in sel) / n:.2f}  errors {err}",
              flush=True)  # fmt: skip
    print("saved", out)


if __name__ == "__main__":
    main()
