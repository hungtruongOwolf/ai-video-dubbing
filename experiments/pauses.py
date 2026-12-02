"""Are the dub's pauses at full stops too short and its speech hurried? (2026-12-02, M16)

The owner: "the pause at a full stop is too short, the speech feels rushed". Between lines the
dub keeps the source's gaps (median ratio 0.97-1.00 on the 38-minute drama), so this looks at
the inside of a line. For the dub's lines that hold a sentence break (. ? ! …) or a comma
inside, three versions of the same text:
  dub     the clip the dub placed (after its timing: exact length, phrase rate, stretch)
  free    OmniVoice from the same prompt and seed at its own length (no length asked)
  source  the actor's line (the separated vocals in its slot)
Per version: the internal silences (10 ms frames under the line's peak - 35 dB, 80 ms or
longer); the K longest, K = the sentence breaks inside the text, as "full-stop pauses", the
next ones as comma pauses; the speaking rate over the voiced time (syllables per second,
Vietnamese words; the source's in characters per second, for the actor's own pace).

Pod (workers running):
    envs/core/bin/python experiments/pauses.py --job ../ws/jobs/<drama job>
"""

from __future__ import annotations

import json
import os
import re
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import data_dir, run_worker, save_json  # noqa: E402

FRAME_MS = 10
REL_DB = 35.0
MIN_SIL_MS = 80
SEED = 1
SENT = re.compile(r"[.!?…]+(?=\s+\S)")
COMMA = re.compile(r"[,;:](?=\s+\S)")


def _ws():
    from dub.store import Workspace

    return Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                          db_path=Path("/tmp/exp.sqlite"))  # fmt: skip


def silences(x: np.ndarray, sr: int) -> tuple[list[int], int, int]:
    """Internal silences (ms, in order), the voiced time (ms) and the voice's span (ms)."""
    mono = x.mean(axis=1) if x.ndim > 1 else x
    hop = sr * FRAME_MS // 1000
    n = len(mono) // hop
    if n < 5:
        return [], 0, 0
    f = mono[: n * hop].reshape(n, hop).astype(np.float64)
    db = 20 * np.log10(np.sqrt((f**2).mean(axis=1)) + 1e-9)
    voiced = db > db.max() - REL_DB
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return [], 0, 0
    a, b = idx[0], idx[-1] + 1
    gaps, run = [], 0
    for v in voiced[a:b]:
        if not v:
            run += 1
        else:
            if run * FRAME_MS >= MIN_SIL_MS:
                gaps.append(int(run * FRAME_MS))
            run = 0
    span = int((b - a) * FRAME_MS)
    return gaps, span - sum(gaps), span


def main() -> None:
    import argparse

    from dub.ops.audio_io import read_wav

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="pauses.json")
    a = ap.parse_args()
    cas = _ws().cas
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    refs = json.loads((a.job / "refs.json").read_text(encoding="utf-8"))
    rows_sr = json.loads((a.job / "self_refs.json").read_text(encoding="utf-8"))["rows"]
    emo = json.loads((a.job / "emotion.json").read_text(encoding="utf-8"))
    v16 = emo["vocals16_key"]
    main_ref = {r["speaker"]: r for r in refs["refs"]}

    def self_of(row):
        if not row or not row.get("kept") or not row.get("ref"):
            return None
        return row["ref"], " ".join(row["candidates"][i]["text"] for i in row["kept"])

    sr_unit = {r["unit_id"]: r for r in rows_sr if r.get("unit_id") and r["kind"] == "delivery"}
    sr_main = {r["speaker"]: r for r in rows_sr if r["kind"] == "reference"}

    def prompt(u):
        p = self_of(sr_unit.get(u.get("voice_ref") or "")) or self_of(
            sr_main.get(u["unit"]["speaker"]))  # fmt: skip
        if p:
            return p
        r = main_ref[u["unit"]["speaker"]]
        return r["audio_key"], r.get("text")

    lines = []
    for u in units:
        p = u.get("placement")
        if not p or p["variant"] == "original" or u["unit"]["speaker"] not in main_ref:
            continue
        k_sent, k_comma = len(SENT.findall(p["text"])), len(COMMA.findall(p["text"]))
        if k_sent or k_comma:
            lines.append((u, k_sent, k_comma))
    print(f"lines: {len(lines)} ({sum(1 for _, s, _ in lines if s)} with a sentence break)",
          flush=True)  # fmt: skip

    def measure_key(key: str) -> tuple[list[int], int, int]:
        x, sr = read_wav(cas.path(key))
        return silences(x, sr)

    def one(item):
        u, k_sent, k_comma = item
        p = u["placement"]
        words = len(re.findall(r"\w+", p["text"]))
        out = {"unit": u["unit"]["id"], "text": p["text"], "k_sent": k_sent, "k_comma": k_comma,
               "words": words, "tempo": p.get("tempo"), "rate": p.get("rate")}  # fmt: skip
        try:
            key, ptext = prompt(u)
            free = run_worker("tts", "omnivoice", "tts.synthesize", {
                "unit_id": f"exp-{u['unit']['id']}", "text": p["text"], "lang": "vi",
                "speaker": "S", "seed": SEED, "voice_key": key, "voice_text": ptext,
            })["audio_key"]  # fmt: skip
            for name, k in (("dub", p["audio_key"]), ("free", free)):
                gaps, voiced, span = measure_key(k)
                out[name] = {"gaps": gaps, "voiced_ms": voiced, "span_ms": span}
            x, sr = read_wav(cas.path(v16))
            s0, s1 = (int(t * sr / 1000) for t in (u["unit"]["start_ms"], u["unit"]["end_ms"]))
            gaps, voiced, span = silences(x[s0:s1], sr)
            out["source"] = {"gaps": gaps, "voiced_ms": voiced, "span_ms": span,
                             "chars": len(re.sub(r"\W", "", u["unit"]["text"]))}  # fmt: skip
        except Exception as e:  # noqa: BLE001
            out["error"] = str(e)[:200]
        return out

    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(one, lines))
    good = [r for r in rows if "error" not in r]

    def stop_pauses(r, name):
        g = sorted(r[name]["gaps"], reverse=True)
        return g[: r["k_sent"]] + [0] * max(0, r["k_sent"] - len(g))

    def comma_pauses(r, name):
        g = sorted(r[name]["gaps"], reverse=True)[r["k_sent"] :]
        return g[: r["k_comma"]] + [0] * max(0, r["k_comma"] - len(g))

    summary = {}
    for name in ("dub", "free", "source"):
        sp = [x for r in good if r["k_sent"] for x in stop_pauses(r, name)]
        cp = [x for r in good if r["k_comma"] for x in comma_pauses(r, name)]
        s = {"stop_pause_p50": st.median(sp) if sp else None,
             "stop_pause_p25": sorted(sp)[len(sp) // 4] if sp else None,
             "stop_pause_under_200ms": round(sum(x < 200 for x in sp) / max(1, len(sp)), 3),
             "comma_pause_p50": st.median(cp) if cp else None,
             "comma_pause_missing": round(sum(x == 0 for x in cp) / max(1, len(cp)), 3),
             }  # fmt: skip
        if name != "source":
            rates = [r["words"] / (r[name]["voiced_ms"] / 1000) for r in good
                     if r[name]["voiced_ms"] > 300]  # fmt: skip
            s["syll_per_s_voiced_p50"] = round(st.median(rates), 2)
            s["syll_per_s_voiced_p90"] = round(sorted(rates)[int(0.9 * (len(rates) - 1))], 2)
        summary[name] = s
        print(name, json.dumps(s), flush=True)
    lr = [r["dub"]["span_ms"] / max(1, r["free"]["span_ms"]) for r in good if r["free"]["span_ms"]]
    summary["dub_over_free_length_p50"] = round(st.median(lr), 3)
    print("dub length / free length p50:", summary["dub_over_free_length_p50"], flush=True)
    out = data_dir() / "results" / a.out
    save_json(out, {"summary": summary, "rows": rows})
    print("saved", out)


if __name__ == "__main__":
    main()
