"""Where does the dub lose the actor's emotion, and do emotion-matched references bring it back?
(2026-12-02, M16)

On the 38-minute drama the dub's pitch follows the actor's line to line at -0.04 and its
emotion (emotion2vec, centred per speaker) at 0.10; the M13 drama, voiced from the actors'
clips before the Vietnamese self-references, reached 0.45 and 0.26. A delivery clip (M12/M13:
the actor's line closest to how a line is said) becomes its self-reference by saying eight
neutral sentences, which may flatten it.

The drama's lines whose source emotion is clear (emotion2vec: a class other than neutral at
0.5 or more), plus some neutral lines as a control, voiced by OmniVoice three ways, same text,
same length, same seed:
  self  the prompt the dub uses: the line's clip's self-reference (neutral sentences)
  clip  the clip itself (the actor's Chinese line: its emotion, and its accent)
  emo   an emotion self-reference: the clip says the langpack's sentences of the clip's own
        emotion (self_ref_emotion), the two most in that emotion among those that sound
        Vietnamese and say their words, joined; clips without a clear emotion keep `self`
Per arm: emotion agreement with the source (emotion_cos, label match on the clear lines, the
dub's probability of the source's emotion), pitch / range / level agreement (dub.ops.prosody,
centred per speaker), and the cost: p(vi), CER, likeness to the speaker.

Pod (workers running):
    envs/core/bin/python experiments/emo_ref.py --job ../ws/jobs/<drama job> [--neutral 40]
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

ARMS = ("self", "clip", "emo")
SEED = 1
REF_SEED = 11  # the pipeline's SELF_REF_SEED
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
    ap.add_argument("--neutral", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="emo_ref.json")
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

    sr_by_unit = {r["unit_id"]: r for r in rows_sr if r.get("unit_id")}
    sr_main = {r["speaker"]: self_of(r) for r in rows_sr if r["kind"] == "reference"}

    def clip_of(u: dict) -> dict:
        return style.get(u.get("voice_ref") or "") or main_ref[u["unit"]["speaker"]]

    def self_prompt(u: dict) -> tuple[str, str] | None:
        return self_of(sr_by_unit.get(u.get("voice_ref") or "")) or sr_main.get(
            u["unit"]["speaker"])  # fmt: skip

    # the lines: clear source emotion, and a neutral control
    placed = [u for u in units if u.get("placement") and u["placement"]["variant"] != "original"
              and u["unit"]["id"] in emo["lines"] and u["unit"]["speaker"] in main_ref
              and self_prompt(u)]  # fmt: skip
    src_top = {u["unit"]["id"]: emo_ops.top(emo["lines"][u["unit"]["id"]]["source"], labels)
               for u in placed}  # fmt: skip
    clear = [u for u in placed if src_top[u["unit"]["id"]][0] not in ("", "neutral")
             and src_top[u["unit"]["id"]][1] >= CLEAR_P]  # fmt: skip
    rest = [u for u in placed if u not in clear]
    random.Random(20261202).shuffle(rest)
    lines = clear + rest[: a.neutral]
    print(f"lines: {len(clear)} clear + {min(a.neutral, len(rest))} neutral", flush=True)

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

    def tts(text: str, key: str, ptext: str | None, target: int | None, seed: int,
            uid: str) -> str:  # fmt: skip
        req = {"unit_id": f"exp-{uid}", "text": text, "lang": "vi", "speaker": "S",
               "seed": seed, "voice_key": key, "voice_text": ptext}  # fmt: skip
        if target:
            req["target_ms"] = target
        return run_worker("tts", "omnivoice", "tts.synthesize", req)["audio_key"]

    def emotions(keys: list[tuple[str, int, int]]) -> tuple[list, list]:
        out_v, out_s = [], []
        for i in range(0, len(keys), 64):
            res = run_worker("emo", "emotion2vec_plus", "audio.emotion",
                             {"items": [list(k) for k in keys[i : i + 64]]})  # fmt: skip
            out_v += res["vectors"]
            out_s += res["scores"]
        return out_v, out_s

    # each clip's own emotion
    clips = {}
    for u in lines:
        c = clip_of(u)
        clips[c["audio_key"]] = c
    ckeys = list(clips)
    _, csc = emotions([(k, 0, 0) for k in ckeys])
    clip_label = {}
    for k, sc in zip(ckeys, csc, strict=True):
        lab, p = emo_ops.top(sc, labels) if sc else ("", 0.0)
        if lab in lp.self_ref_emotion and p >= CLEAR_P:
            clip_label[k] = lab
    per = defaultdict(int)
    for lab in clip_label.values():
        per[lab] += 1
    print(f"clips: {len(ckeys)}, with a clear emotion: {len(clip_label)} {dict(per)}", flush=True)

    # emotion self-references for those clips
    def build(k: str) -> dict:
        c, lab = clips[k], clip_label[k]
        cands = []
        for j, text in enumerate(lp.self_ref_emotion[lab]):
            pred = predict_ms(text, lp.speech_unit, lp.units_per_s)
            try:
                key = tts(text, k, c.get("text"), pred, REF_SEED, f"emoref-{j}")
                m = measure(key, text, c["speaker"])
            except Exception as e:  # noqa: BLE001
                cands.append({"text": text, "error": str(e)[:120]})
                continue
            cands.append({"text": text, **m})
        ok = [x for x in cands if "error" not in x and x["p_vi"] >= 0.98 and x["cer"] <= 0.1]
        if ok:
            _, sc = emotions([(x["k16"], 0, 0) for x in ok])
            i_lab = labels.index(lab)
            for x, s in zip(ok, sc, strict=True):
                x["p_emotion"] = round(s[i_lab], 3) if s else 0.0
            ok.sort(key=lambda x: -x["p_emotion"])
            kept = ok[:2]
            joined = sr_ops.join(JoinReq(audio_keys=[x["audio_key"] for x in kept]), cas)
            text = " ".join(x["text"] for x in kept)
            return {"label": lab, "ref": joined.audio_key, "text": text,
                    "kept": [x["text"] for x in kept], "passed": len(ok), "tried": len(cands),
                    "p_emotion": [x["p_emotion"] for x in kept]}  # fmt: skip
        return {"label": lab, "ref": None, "passed": 0, "tried": len(cands)}

    with ThreadPoolExecutor(max(1, a.threads // 2)) as ex:
        emo_refs = dict(zip(clip_label, ex.map(build, list(clip_label)), strict=True))
    built = {k: v for k, v in emo_refs.items() if v.get("ref")}
    print(f"emotion references built: {len(built)} of {len(clip_label)}", flush=True)

    def prompt(arm: str, u: dict) -> tuple[str, str | None, str]:
        c = clip_of(u)
        if arm == "clip":
            return c["audio_key"], c.get("text"), "clip"
        if arm == "emo" and c["audio_key"] in built:
            b = built[c["audio_key"]]
            return b["ref"], b["text"], f"emo:{b['label']}"
        key, text = self_prompt(u)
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
                "text": p["text"], "src_label": src_top[uid][0], **m}  # fmt: skip

    jobs = [(arm, u) for arm in ARMS for u in lines]
    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, jobs))
    good = [r for r in rows if "error" not in r]

    # the source's emotion vectors and prosody of the same lines; the takes'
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
    clear_ids = {u["unit"]["id"] for u in clear}
    for arm in ARMS:
        sel = [r for r in good if r["arm"] == arm]
        erows = [(r["unit"], r["speaker"], src_vec[r["unit"]][0], r["vec"], src_vec[r["unit"]][1],
                  r["scores"]) for r in sel if r["vec"] and src_vec[r["unit"]][0]]  # fmt: skip
        s = dict(emo_ops.agreement(erows, labels))
        prow = [(r["speaker"], src_pros[r["unit"]], r["pros"]) for r in sel
                if r["pros"] and src_pros.get(r["unit"])]  # fmt: skip
        s.update(pros_ops.agreement(prow))
        cl = [r for r in sel if r["unit"] in clear_ids and r["scores"]]
        if cl:
            s["p_src_emotion_clear"] = round(sum(
                r["scores"][labels.index(r["src_label"])] for r in cl) / len(cl), 3)  # fmt: skip
        n = max(1, len(sel))
        sims = [r["sim_ratio"] for r in sel if r["sim_ratio"] is not None]
        s.update({"takes": len(sel), "p_vi": round(sum(r["p_vi"] for r in sel) / n, 3),
                  "cer": round(sum(r["cer"] for r in sel) / n, 3),
                  "sim": round(sum(sims) / max(1, len(sims)), 3),
                  "errors": sum(1 for r in rows if r["arm"] == arm and "error" in r)})  # fmt: skip
        summary[arm] = s
        print(arm, json.dumps(s), flush=True)
    for r in good:
        r.pop("vec", None)
    out = data_dir() / "results" / a.out
    ids = [u["unit"]["id"] for u in lines]
    save_json(out, {"labels": labels, "clear": len(clear), "lines": ids, "emo_refs": emo_refs,
                    "summary": summary, "rows": rows})  # fmt: skip
    print("saved", out)


if __name__ == "__main__":
    main()
