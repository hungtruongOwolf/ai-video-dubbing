"""How fast each dubbed line reads, measured on the audio that went into the dub. (2026-11-30)

`timing.min_rate` 0.8: never slower than 0.8x the language's average rate (the user's limit:
beyond it a line sounds drawn out). The jobs report a rate per line (units.json, placement.rate),
but it is the timing's own number, measured before M11 re-times a line to its actor's pauses.
This reads the final clip of every line instead: its speech regions (the take's frames within
35 dB of its loud ones, ops/phrases.take_regions), joined across silences shorter than
`timing.phrase_pause_ms` (250 ms); the pauses longer than that are left out, whether the TTS
or M11 put them there. rate = the line at the average rate (langpack units_per_s, no short-line
boost) / that speech time.

Pod (the jobs' audio in the CAS), one or more jobs:
    envs/core/bin/python repo/experiments/slow_lines.py A=ws/jobs/<a> B=ws/jobs/<b> [--lang vi]
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import _config, data_dir, save_json  # noqa: E402


def main() -> None:
    import argparse

    from dub.ops.audio_io import read_wav
    from dub.ops.phrases import join, take_regions
    from dub.ops.timing import predict_ms
    from dub.store import Workspace

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", help="name=job_dir")
    ap.add_argument("--lang", default="vi")
    args = ap.parse_args()
    arms = dict(j.split("=", 1) for j in args.jobs)
    cfg = _config()
    lp = cfg.langpack(args.lang)
    pause = cfg.dub.timing.phrase_pause_ms
    floor = cfg.dub.timing.min_rate
    cas = Workspace.open(Path(os.environ.get("DUB_ROOT", "/workspace/dub")) / "ws",
                         db_path=Path("/tmp/slow_lines.sqlite")).cas  # fmt: skip
    out: dict[str, list[dict]] = {}
    for arm, job in arms.items():
        job = Path(job)
        rows = []
        for u in json.loads((job / "units.json").read_text(encoding="utf-8")):
            p = u["placement"]
            if p["variant"] == "original" or not p["audio_key"] or not p["text"]:
                continue
            x, sr = read_wav(cas.path(p["audio_key"]))
            mono = x.mean(axis=1)
            speech = sum(b - a for a, b in join(take_regions(mono, sr), pause))
            linear = predict_ms(p["text"], lp.speech_unit, lp.units_per_s)
            rows.append({
                "unit_id": p["unit_id"], "speaker": p["speaker"], "text": p["text"],
                "audio_key": p["audio_key"], "speech_ms": speech, "linear_ms": linear,
                "rate": round(linear / max(1, speech), 4), "fit_rate": p["rate"],
                "phrases": "phrases" in p["flags"],
            })  # fmt: skip
        out[arm] = rows
    save_json(data_dir() / "results" / "slow_lines.json", out)

    print(f"rate = the line at the average rate / its speech (pauses >= {pause} ms left out)")
    print(f"{'':4} {'lines':>5} {'p05':>5} {'p50':>5} {f'<{floor}':>5} {'<0.75':>5} "
          f"{'<0.7':>5} {f'fit<{floor}':>8}  slowest speakers (<{floor})")  # fmt: skip
    for arm, rows in out.items():
        rs = sorted(r["rate"] for r in rows)
        slow = [r for r in rows if r["rate"] < floor]
        by = Counter(r["speaker"] for r in slow).most_common(4)
        print(f"{arm:4} {len(rows):5d} {rs[len(rs) // 20]:5.2f} {st.median(rs):5.2f} "
              f"{len(slow):5d} {sum(x < 0.75 for x in rs):5d} {sum(x < 0.7 for x in rs):5d} "
              f"{sum(r['fit_rate'] < floor for r in rows):8d}  "
              + ", ".join(f"{s} {n}" for s, n in by))  # fmt: skip
        ph = [r for r in slow if r["phrases"]]
        print(f"     of the slow ones re-timed to the actor's pauses (M11): {len(ph)}")


if __name__ == "__main__":
    main()
