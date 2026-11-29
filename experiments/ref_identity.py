"""Do the voices of experiments/ref_accent.py stay their speakers? (2026-11-30)

For every take of that experiment (and each self-reference itself): which of the drama's
speakers its voice is closest to (ECAPA, cosine to each speaker's centroid of refs.json), and
the gender and age the voice classifier hears (audio.voice_profile), against the cast sheet.
A Vietnamese self-reference must keep its actor's gender and stay apart from the others (two
young women, S1 and S5, among them).

Pod (workers running), after ref_accent.py:
    envs/core/bin/python experiments/ref_identity.py --job ws/jobs/<job dir>
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict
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
    ap.add_argument("--job", type=Path, required=True)
    a = ap.parse_args()
    cas = Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                         db_path=Path("/tmp/exp.sqlite")).cas  # fmt: skip
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    cast = json.loads((a.job / "cast.json").read_text(encoding="utf-8"))["cast"]["speakers"]
    gender = {c["id"]: c["gender"] for c in cast}
    cents = {r["speaker"]: r["centroid"] for r in refs["refs"] if r.get("centroid")}
    res = json.loads((data_dir() / "results" / "ref_accent.json").read_text(encoding="utf-8"))
    rows = [r for r in res["rows"] if r["cond"] in ("long", "short", "selfref", "native")]
    items = [(r["cond"], r["speaker"], r["audio_key"]) for r in rows]
    for spk, conds in res["conds"].items():  # the self-references themselves
        items.append(("selfref clip", spk, conds["selfref"][0]))
        items.append(("long clip (Chinese)", spk, conds["long"][0]))

    def one(it):
        cond, spk, key = it
        k16 = media.to_mono16k(AudioReq(audio_key=key), cas)
        vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16.audio_key})
        sims = {s: cosine(vec["vectors"][0], c) for s, c in cents.items()}
        best = max(sims, key=sims.get)
        other = max(v for s, v in sims.items() if s != spk)
        prof = run_worker(
            "tts",
            "voice_agender",
            "audio.voice_profile",
            {"audio_key": k16.audio_key, "spans": [[0, k16.dur_ms]], "speakers": [spk]},
        )
        v = (prof.get("voices") or [{}])[0]
        return {
            "cond": cond,
            "speaker": spk,
            "closest": best,
            "margin": round(sims[spk] - other, 3),
            "gender": v.get("gender", "unknown"),
            "gender_conf": v.get("gender_conf", 0.0),
            "age": v.get("age_band", "unknown"),
        }

    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(one, items))
    save_json(data_dir() / "results" / "ref_identity.json", out)

    print(f"{'condition':<20} {'own voice closest':>17} {'margin':>7} {'gender right':>12}  "
          "confused with")  # fmt: skip
    for cond in dict.fromkeys(o["cond"] for o in out):
        sel = [o for o in out if o["cond"] == cond]
        own = sum(o["closest"] == o["speaker"] for o in sel) / len(sel)
        right = sum(o["gender"] == gender.get(o["speaker"]) for o in sel) / len(sel)
        wrong = [o for o in sel if o["closest"] != o["speaker"]]
        conf = Counter(f"{o['speaker']}->{o['closest']}" for o in wrong)
        print(f"{cond:<20} {own:17.0%} {st.fmean(o['margin'] for o in sel):+7.3f} {right:12.0%}  "
              f"{dict(conf.most_common(4))}")  # fmt: skip
    print("\nper speaker (cast gender): gender heard, by condition")
    by = defaultdict(Counter)
    for o in out:
        by[(o["speaker"], o["cond"])][f"{o['gender']}/{o['age']}"] += 1
    for spk in res["conds"]:
        print(spk, gender.get(spk), {c: dict(by[(spk, c)]) for c in
                                     ("long", "short", "selfref", "selfref clip")})  # fmt: skip


if __name__ == "__main__":
    main()
