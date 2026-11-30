"""Turn an experiment's takes into job-like folders, one per arm, for the laptop tools.

    uv run python tools/exp_jobs.py RESULTS.json --job JOB_DIR --out DIR [--key audio_key]

RESULTS.json has `rows`, each with `arm`, `unit` (a unit id of JOB_DIR) and an audio key
(`audio_key` by default). DIR/<arm>/units.json is JOB_DIR's units.json reduced to the lines of
that arm, each placement pointing at the arm's take: tools/listening_kit.py and
tools/compare_jobs.py then work on an experiment as on dubs (experiments/tts_ab.py).
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key", default="audio_key")
    a = ap.parse_args()
    rows = json.loads(a.results.read_text(encoding="utf-8"))["rows"]
    units = {u["unit"]["id"]: u for u in json.loads((a.job / "units.json").read_text("utf-8"))}
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if "error" in r or r["unit"] not in units:
            continue
        u = copy.deepcopy(units[r["unit"]])
        u["placement"]["audio_key"] = r[a.key]
        if r.get("speech_ms"):
            u["placement"]["clip_ms"] = r["speech_ms"]
        by_arm[r["arm"]].append(u)
    for arm, us in by_arm.items():
        d = a.out / arm
        d.mkdir(parents=True, exist_ok=True)
        (d / "units.json").write_text(json.dumps(us, ensure_ascii=False), encoding="utf-8")
        (d / "metrics.json").write_text("{}", encoding="utf-8")  # compare_jobs reads one
        print(f"{arm}: {len(us)} lines -> {d}")


if __name__ == "__main__":
    main()
