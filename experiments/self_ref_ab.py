"""A/B of the Vietnamese self-references (voice.self_ref) on a whole dub. (2026-11-30)

Two final-profile jobs of the 38-minute zh drama with the same translations (the LLM calls
come from the cache): A voiced from the Chinese clips (as before), B from the Vietnamese
self-references. Per dubbed line, on the clip that went into the dub:
- p(vi), p(zh): Whisper large-v3's language probabilities (the accent; a native voice 0.999);
- the closest of the drama's speaker centroids (ECAPA), and its margin over the next;
- the voice classifier's gender (audio.voice_profile) against the cast sheet;
and, from the jobs' units.json: back-check CER, voice similarity (sim_ratio), the QA verdict.
The clips' keys are saved for DNSMOS on the laptop.

Pod (workers running), after both jobs:
    envs/core/bin/python experiments/self_ref_ab.py --a ws/jobs/<A> --b ws/jobs/<B>
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402


def main() -> None:
    import argparse

    from dub.contracts.v1 import AudioReq
    from dub.ops import media
    from dub.ops.qa import cosine
    from dub.store import Workspace

    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    cas = Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                         db_path=Path("/tmp/exp.sqlite")).cas  # fmt: skip
    refs = json.loads((a.a / "refs.json").read_text(encoding="utf-8"))
    cast = json.loads((a.a / "cast.json").read_text(encoding="utf-8"))["cast"]["speakers"]
    gender = {c["id"]: c["gender"] for c in cast}
    cents = {r["speaker"]: r["centroid"] for r in refs["refs"] if r.get("centroid")}

    def lines(job: Path) -> dict[str, dict]:
        out = {}
        for u in json.loads((job / "units.json").read_text(encoding="utf-8")):
            p = u["placement"]
            if p["variant"] == "original" or not p["audio_key"]:
                continue
            q = u.get("qa") or {}
            out[p["unit_id"]] = {
                "speaker": p["speaker"], "text": p["text"], "audio_key": p["audio_key"],
                "dur_ms": p["end_ms"] - p["start_ms"], "rate": p["rate"],
                "cer": u.get("backcheck_cer"), "sim_ratio": q.get("sim_ratio"),
                "qa_passed": q.get("passed"), "reasons": q.get("reasons", []),
                "voice_ref": u.get("voice_ref"),
            }  # fmt: skip
        return out

    jobs = {"A": lines(a.a), "B": lines(a.b)}

    def measure(item):
        arm, uid = item
        r = jobs[arm][uid]
        k16 = media.to_mono16k(AudioReq(audio_key=r["audio_key"]), cas)
        req = {"audio_key": k16.audio_key, "lang": "auto", "detect_only": True}
        lid = run_worker("asr", "whisper_large_v3", "asr.transcribe", req)
        probs = lid.get("lang_probs") or {}
        vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16.audio_key})
        sims = {s: cosine(vec["vectors"][0], c) for s, c in cents.items()}
        best = max(sims, key=sims.get)
        spk = r["speaker"]
        other = max(v for s, v in sims.items() if s != spk) if spk in sims else None
        prof = run_worker("tts", "voice_agender", "audio.voice_profile",
                          {"audio_key": k16.audio_key, "spans": [[0, k16.dur_ms]],
                           "speakers": [spk]})  # fmt: skip
        v = (prof.get("voices") or [{}])[0]
        return arm, uid, {
            "lang": lid["lang"], "p_vi": probs.get("vi", 0.0), "p_zh": probs.get("zh", 0.0),
            "closest": best, "margin": None if other is None else round(sims[spk] - other, 3),
            "gender": v.get("gender", "unknown"), "clip16_ms": k16.dur_ms,
        }  # fmt: skip

    # the same job twice (--a X --b X): one job's numbers, measured once (an arm whose audio
    # the cache no longer has is compared from its saved results instead)
    same = a.a.resolve() == a.b.resolve()
    items = [(arm, uid) for arm in (["B"] if same else jobs) for uid in jobs[arm]]
    with ThreadPoolExecutor(a.threads) as ex:
        for arm, uid, m in ex.map(measure, items):
            jobs[arm][uid].update(m)
    if same:
        jobs["A"] = {k: dict(v) for k, v in jobs["B"].items()}
    metrics = {arm: json.loads((p / "metrics.json").read_text(encoding="utf-8"))
               for arm, p in (("A", a.a), ("B", a.b))}  # fmt: skip
    self_refs = (a.b / "self_refs.json").read_text(encoding="utf-8")
    save_json(data_dir() / "results" / "self_ref_ab.json",
              {"jobs": jobs, "metrics": metrics, "self_refs": json.loads(self_refs)})  # fmt: skip

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return st.fmean(xs) if xs else float("nan")

    long = 1500  # language ID is meaningful on clips this long (the QA gate's lid_min_ms)
    print(f"{'':3} {'lines':>5} {'p(vi)':>6} {'<0.9':>5} {'not vi':>6} {'p(vi)>=1.5s':>11} "
          f"{'CER':>6} {'sim':>6} {'own':>5} {'gender':>6} {'QA ok':>6}")  # fmt: skip
    for arm, rows in jobs.items():
        rs = list(rows.values())
        lg = [r for r in rs if r["clip16_ms"] >= long]
        known = [r for r in rs if gender.get(r["speaker"]) in ("male", "female")]
        right = sum(r["gender"] == gender[r["speaker"]] for r in known) / max(1, len(known))
        print(f"{arm:3} {len(rs):5d} {mean(r['p_vi'] for r in rs):6.3f} "
              f"{sum(r['p_vi'] < 0.9 for r in rs) / len(rs):5.0%} "
              f"{sum(r['lang'] != 'vi' for r in rs):6d} {mean(r['p_vi'] for r in lg):11.3f} "
              f"{mean(r['cer'] for r in rs):6.3f} {mean(r['sim_ratio'] for r in rs):6.3f} "
              f"{sum(r['closest'] == r['speaker'] for r in rs) / len(rs):5.0%} {right:6.0%} "
              f"{sum(bool(r['qa_passed']) for r in rs) / len(rs):6.0%}")  # fmt: skip

    both = [u for u in jobs["A"] if u in jobs["B"]]
    same = [u for u in both if jobs["A"][u]["text"] == jobs["B"][u]["text"]]
    print(f"\npaired: {len(both)} lines in both, {len(same)} with the same text")
    for key, better_up in (("p_vi", True), ("cer", False), ("sim_ratio", True)):
        d = [jobs["B"][u][key] - jobs["A"][u][key] for u in same
             if jobs["A"][u][key] is not None and jobs["B"][u][key] is not None]  # fmt: skip
        up = sum(x > 0.005 for x in d) / len(d)
        dn = sum(x < -0.005 for x in d) / len(d)
        print(f"  {key:9} B-A {st.fmean(d):+.3f}  better {up if better_up else dn:.0%}  "
              f"worse {dn if better_up else up:.0%}")  # fmt: skip

    print("\nper speaker: lines, p(vi) A -> B, sim A -> B, own-closest A -> B")
    by = defaultdict(list)
    for u in same:
        by[jobs["A"][u]["speaker"]].append(u)
    for spk, us in sorted(by.items(), key=lambda kv: -len(kv[1])):

        def f(arm, key, us=us):
            return mean(jobs[arm][u][key] for u in us)

        own = {arm: sum(jobs[arm][u]["closest"] == spk for u in us) / len(us) for arm in jobs}
        print(f"  {spk:4} {len(us):4d}  {f('A', 'p_vi'):.3f} -> {f('B', 'p_vi'):.3f}   "
              f"{f('A', 'sim_ratio'):.3f} -> {f('B', 'sim_ratio'):.3f}   "
              f"{own['A']:.0%} -> {own['B']:.0%}")  # fmt: skip

    keys = ["qa_passed", "voice_sim_ratio_p50", "voice_sim_ratio_p10", "backcheck_cer_p95",
            "prosody_f0_corr", "prosody_f0_range_corr", "prosody_energy_corr", "emotion_cos",
            "emotion_label_match", "end_rise_failed", "overflow", "speedup_p95"]  # fmt: skip
    print("\njob metrics A -> B")
    for k in keys:
        print(f"  {k:22} {metrics['A'].get(k)} -> {metrics['B'].get(k)}")
    print("  self_refs", metrics["B"].get("self_refs"))


if __name__ == "__main__":
    main()
