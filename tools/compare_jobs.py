"""Two or more dubs of the same video, side by side (an A/B on the laptop).

    uv run python tools/compare_jobs.py A=JOB_DIR B=JOB_DIR [--lang vi] [--dnsmos]

Per dub: the eval gate's measures (dub.eval.measure), the job's delivery measures (likeness,
pitch / energy / emotion agreement with the source), the short lines the back-check heard
exactly, and with --dnsmos the mean DNSMOS of every line (the clips come from the local cache
or the running pod, tools/clips.py). A job dir name does not change with --param: copy it
before running the other arm.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

EXTRA = ("voice_sim_ratio_p10", "prosody_f0_corr", "prosody_energy_corr", "emotion_cos",
         "emotion_label_match", "pace_lines", "phrase_lines", "retake_longer")  # fmt: skip


def _words(t: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", t.lower()))


def heard_exactly(rows: list[dict], unit: str, max_units: int) -> float | None:
    """Share of the short lines whose back-check is the line itself, word for word."""
    from dub.ops.timing import count_units

    short = [r for r in rows if r.get("placement") and r["placement"]["variant"] != "original"
             and count_units(r["placement"]["text"], unit) <= max_units
             and r.get("backcheck_text") is not None]  # fmt: skip
    if not short:
        return None
    ok = sum(_words(r["placement"]["text"]) == _words(r["backcheck_text"]) for r in short)
    return round(ok / len(short), 3)


def main() -> None:
    from dub import eval as ev
    from dub.core.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", help="LABEL=JOB_DIR")
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--dnsmos", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    lp = cfg.langpack(a.lang)
    table: dict[str, dict] = {}
    for spec in a.jobs:
        label, d = spec.split("=", 1)
        job = Path(d)
        m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
        rows = json.loads((job / "units.json").read_text(encoding="utf-8"))
        col = ev.measure(job, cfg, a.lang) | {k: m.get(k) for k in EXTRA}
        col["short_heard_exactly"] = heard_exactly(rows, lp.speech_unit, lp.short_units)
        if a.dnsmos:
            from clips import fetch
            from dnsmos import load16, score

            placed = [r["placement"] for r in rows if r.get("placement")]
            keys = [p["audio_key"] for p in placed
                    if p["variant"] != "original" and p["audio_key"]]  # fmt: skip
            files = fetch(keys)
            s = [score(load16(files[k])) for k in keys if k in files]
            col["dnsmos_ovrl"] = round(st.fmean(x[2] for x in s), 3)
            col["dnsmos_sig"] = round(st.fmean(x[0] for x in s), 3)
            col["dnsmos_bak"] = round(st.fmean(x[1] for x in s), 3)
        table[label] = col
    keys = list(dict.fromkeys(k for c in table.values() for k in c))

    def fmt(v) -> str:
        return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    print(f"{'':22}" + "".join(f"{lab:>12}" for lab in table))
    for k in keys:
        print(f"{k:22}" + "".join(f"{fmt(c.get(k)):>12}" for c in table.values()))


if __name__ == "__main__":
    main()
