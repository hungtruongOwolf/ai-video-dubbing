"""Emotion references in the LINE's emotion, for the lines the dub still voices flat (2026-12-02,
M16, after experiments/emo_ref.py).

With voice.self_ref_emotion, a delivery clip whose own line has a clear emotion says sentences
of that emotion. On the 38-minute drama that covers 50 of the 136 lines whose source emotion
is clear; 76 are still voiced from a neutral reference (a neutral delivery clip, or the
speaker's main reference) and 10 from a clip in another emotion (a happy line from a sad
clip). Here those 86 lines, voiced by OmniVoice with the same text, length and seed:
  self  what the dub uses now
  line  the same clip (keeping the voice and delivery the dub chose) saying the langpack's
        self_ref_emotion sentences of the LINE's emotion: the two most in that emotion among
        those that sound Vietnamese and say their words, joined; one reference per (clip,
        emotion), shared by the lines that need it
Measures as in emo_ref.py: the dub's probability of the source emotion and label match,
emotion_cos and prosody agreement, and the cost (p(vi), CER, likeness).

Pod (workers running):
    envs/core/bin/python experiments/emo_line.py --job ../ws/jobs/<drama job>
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

ARMS = ("self", "line")
SEED = 1
REF_SEED = 11
LEAD_MS = 250
CLEAR_P = 0.5


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


def main() -> None:  # noqa: C901 - one experiment, read top to bottom
    import argparse

    from dub.contracts.v1 import AudioReq, JoinReq, ProsodyReq, TrimReq, Word
    from dub.core.config import load_config
    from dub.ops import emotion as emo_ops
    from dub.ops import media
    from dub.ops import prosody as pros_ops
    from dub.ops import self_ref as sr_ops
    from dub.ops.align import cer
    from dub.ops.qa import cosine, plausible
    from dub.ops.timing import predict_ms

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="emo_line.json")
    a = ap.parse_args()
    cas = _ws().cas
    lp = load_config().langpack("vi")
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    rows_sr = json.loads((a.job / "self_refs.json").read_text(encoding="utf-8"))["rows"]
    emo = json.loads((a.job / "emotion.json").read_text(encoding="utf-8"))
    labels, v16 = emo["labels"], emo["vocals16_key"]
    main_ref = {r["speaker"]: r for r in refs["refs"]}
    style = {s["unit_id"]: s for s in refs.get("styles", []) if s.get("unit_id")}

    def self_of(row: dict | None) -> tuple[str, str] | None:
        if not row or not row.get("kept") or not row.get("ref"):
            return None
        return row["ref"], " ".join(row["candidates"][i]["text"] for i in row["kept"])

    sr_by_unit = {r["unit_id"]: r for r in rows_sr if r.get("unit_id") and r["kind"] == "delivery"}
    sr_main = {r["speaker"]: r for r in rows_sr if r["kind"] == "reference"}

    def clip_of(u: dict) -> dict:
        return style.get(u.get("voice_ref") or "") or main_ref[u["unit"]["speaker"]]

    def row_of(u: dict) -> dict | None:
        return sr_by_unit.get(u.get("voice_ref") or "") or sr_main.get(u["unit"]["speaker"])

    def label(scores: list[float]) -> str:
        lab, p = emo_ops.top(scores, labels)
        return lab if lab and lab != "neutral" and p >= CLEAR_P else "neutral"

    # the clear lines the dub does not voice in their own emotion
    lines, need = [], Counter()
    for u in units:
        uid = u["unit"]["id"]
        if not u.get("placement") or u["placement"]["variant"] == "original":
            continue
        if uid not in emo["lines"] or u["unit"]["speaker"] not in main_ref:
            continue
        lab = label(emo["lines"][uid]["source"])
        row = row_of(u)
        if lab == "neutral" or lab not in lp.self_ref_emotion or not self_of(row):
            continue
        if row.get("emotion") == lab:
            continue  # already voiced in its emotion
        u["_label"] = lab
        lines.append(u)
        need[(clip_of(u)["audio_key"], lab)] += 1
    print(f"lines: {len(lines)}, (clip, emotion) references to build: {len(need)} "
          f"{dict(Counter(lab for _, lab in need))}", flush=True)  # fmt: skip

    def measure(key: str, text: str, speaker: str) -> dict:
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
        return {"audio_key": tr.audio_key, "k16": k16, "dur_ms": tr.dur_ms, "sim_ratio": sim,
                "p_vi": round((lid.get("lang_probs") or {}).get("vi", 0.0), 4),
                "cer": round(min(1.0, cer(text, " ".join(w.w for w in kept))), 3)}  # fmt: skip

    def tts(text, key, ptext, target, seed, uid) -> str:
        req = {"unit_id": f"exp-{uid}", "text": text, "lang": "vi", "speaker": "S",
               "seed": seed, "voice_key": key, "voice_text": ptext}  # fmt: skip
        if target:
            req["target_ms"] = target
        return run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]

    def emotions(keys):
        out_v, out_s = [], []
        for i in range(0, len(keys), 64):
            res = run_worker("emo", "emotion2vec_plus", "audio.emotion",
                             {"items": [list(k) for k in keys[i : i + 64]]})  # fmt: skip
            out_v += res["vectors"]
            out_s += res["scores"]
        return out_v, out_s

    clips = {clip_of(u)["audio_key"]: clip_of(u) for u in lines}

    def build(pair):
        k, lab = pair
        c = clips[k]
        cands = []
        for j, text in enumerate(lp.self_ref_emotion[lab]):
            pred = predict_ms(text, lp.speech_unit, lp.units_per_s)
            try:
                key = tts(text, k, c.get("text"), pred, REF_SEED, f"emoline-{lab}-{j}")
                cands.append({"text": text, **measure(key, text, c["speaker"])})
            except Exception as e:  # noqa: BLE001
                cands.append({"text": text, "error": str(e)[:120]})
        ok = [x for x in cands if "error" not in x and x["p_vi"] >= 0.98 and x["cer"] <= 0.1]
        if not ok:
            return pair, {"label": lab, "ref": None, "passed": 0}
        _, sc = emotions([(x["k16"], 0, 0) for x in ok])
        for x, s in zip(ok, sc, strict=True):
            x["p_emotion"] = round(s[labels.index(lab)], 3) if s else 0.0
        ok.sort(key=lambda x: -x["p_emotion"])
        kept = ok[:2]
        joined = sr_ops.join(JoinReq(audio_keys=[x["audio_key"] for x in kept]), cas)
        return pair, {"label": lab, "ref": joined.audio_key, "passed": len(ok),
                      "text": " ".join(x["text"] for x in kept),
                      "p_emotion": [x["p_emotion"] for x in kept]}  # fmt: skip

    with ThreadPoolExecutor(max(1, a.threads // 2)) as ex:
        built = dict(ex.map(build, list(need)))
    print(f"references built: {sum(1 for v in built.values() if v['ref'])} of {len(built)}",
          flush=True)  # fmt: skip

    def prompt(arm: str, u: dict) -> tuple[str, str | None, str]:
        if arm == "line":
            b = built.get((clip_of(u)["audio_key"], u["_label"]))
            if b and b["ref"]:
                return b["ref"], b["text"], f"line:{u['_label']}"
        key, text = self_of(row_of(u))
        return key, text, "self"

    def one(job):
        arm, u = job
        p, uid = u["placement"], u["unit"]["id"]
        key, ptext, used = prompt(arm, u)
        try:
            out = tts(p["text"], key, ptext, p["clip_ms"] + LEAD_MS, SEED, uid)
            m = measure(out, p["text"], u["unit"]["speaker"])
        except Exception as e:  # noqa: BLE001
            return {"arm": arm, "unit": uid, "error": str(e)[:200]}
        return {"arm": arm, "unit": uid, "speaker": u["unit"]["speaker"], "prompt": used,
                "text": p["text"], "src_label": u["_label"],
                "from": "delivery" if u.get("voice_ref") else "main", **m}  # fmt: skip

    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, [(arm, u) for arm in ARMS for u in lines]))
    good = [r for r in rows if "error" not in r]

    by_id = {u["unit"]["id"]: u for u in lines}
    sv, ssc = emotions([(v16, by_id[i]["unit"]["start_ms"], by_id[i]["unit"]["end_ms"])
                        for i in by_id])  # fmt: skip
    src_vec = dict(zip(by_id, zip(sv, ssc, strict=True), strict=True))
    sp = pros_ops.spans(
        ProsodyReq(
            audio_key=v16,
            spans=[(by_id[i]["unit"]["start_ms"], by_id[i]["unit"]["end_ms"]) for i in by_id],
        ),
        cas,
    ).features
    src_pros = dict(zip(by_id, sp, strict=True))
    dv, dsc = emotions([(r["k16"], 0, 0) for r in good])
    for r, v, sc in zip(good, dv, dsc, strict=True):
        r["vec"], r["scores"] = v, sc
        f = pros_ops.spans(ProsodyReq(audio_key=r["k16"]), cas).features
        r["pros"] = f[0] if f else None

    summary = {}
    for arm in ARMS:
        sel = [r for r in good if r["arm"] == arm]
        erows = [(r["unit"], r["speaker"], src_vec[r["unit"]][0], r["vec"], src_vec[r["unit"]][1],
                  r["scores"]) for r in sel if r["vec"] and src_vec[r["unit"]][0]]  # fmt: skip
        s = dict(emo_ops.agreement(erows, labels))
        s.update(pros_ops.agreement([(r["speaker"], src_pros[r["unit"]], r["pros"]) for r in sel
                                     if r["pros"] and src_pros.get(r["unit"])]))  # fmt: skip
        sc = [r for r in sel if r.get("scores")]
        s["p_src_emotion"] = round(sum(r["scores"][labels.index(r["src_label"])]
                                       for r in sc) / max(1, len(sc)), 3)  # fmt: skip
        n = max(1, len(sel))
        sims = [r["sim_ratio"] for r in sel if r["sim_ratio"] is not None]
        s.update({"takes": len(sel), "p_vi": round(sum(r["p_vi"] for r in sel) / n, 3),
                  "cer": round(sum(r["cer"] for r in sel) / n, 3),
                  "sim": round(sum(sims) / max(1, len(sims)), 3),
                  "changed": sum(1 for r in sel if r["prompt"] != "self"),
                  "errors": sum(1 for r in rows if r["arm"] == arm and "error" in r)})  # fmt: skip
        summary[arm] = s
        print(arm, json.dumps(s), flush=True)
    for r in good:
        r.pop("vec", None)
    out = data_dir() / "results" / a.out
    save_json(out, {"labels": labels, "lines": [u["unit"]["id"] for u in lines],
                    "refs": {f"{k}|{lab}": v for (k, lab), v in built.items()},
                    "summary": summary, "rows": rows})  # fmt: skip
    print("saved", out)


if __name__ == "__main__":
    main()
