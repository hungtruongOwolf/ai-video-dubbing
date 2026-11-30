"""A blind listening kit: the same lines from several dubs, each take rated on its own (1-5).

    uv run python tools/listening_kit.py --video VIDEO --job A=JOB_DIR --job B=JOB_DIR \\
        [--name NAME] [--label A="what A is"] [--n 12] [--max-units 6 | --min-ms 1500] \\
        [--repeats 3] [--question "..."] [--scale "..."] --out KIT_DIR

Lines are picked among those voiced in every job with different audio, a few per speaker in
proportion, at random (seeded). Each line shows the actor's original (cut from VIDEO) and the
takes in a random order, loudness matched; `--repeats` lines hear one take twice, which
measures how consistent the ratings are. The page reveals the key after rating and gives a
summary to paste back; the key is also saved to dub-workspace/kits/<name>.key.json, never
next to the kit.

Why this design: the first kit (two takes, "which is better") measured the order they were
heard in (the second won 17 of 20) instead of the dubs (docs/m15-review-feedback.md).
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from clips import fetch  # noqa: E402

from dub.ops.audio_io import read_wav, write_wav  # noqa: E402
from dub.ops.timing import count_units  # noqa: E402


def level(x: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """The same loudness for every take: RMS of the frames within 30 dB of the loudest."""
    m = x.mean(axis=1) if x.ndim > 1 else x
    f = m[: len(m) // 240 * 240].reshape(-1, 240)
    db = 10 * np.log10((f**2).mean(axis=1) + 1e-12)
    rms = np.sqrt((f[db > db.max() - 30] ** 2).mean())
    return np.clip(m * (10 ** (target_db / 20) / max(rms, 1e-6)), -1, 1).astype(np.float32)


def pick(jobs: dict[str, dict], n: int, max_units: int | None, min_ms: int, unit: str, seed: int):
    first = next(iter(jobs.values()))
    cands = []
    for uid, r in first.items():
        rows = [j.get(uid) for j in jobs.values()]
        if any(x is None or x["placement"]["variant"] == "original" for x in rows):
            continue
        if len({x["placement"]["audio_key"] for x in rows}) < 2:
            continue  # the same take in every dub: nothing to compare
        p = r["placement"]
        if max_units and count_units(p["text"], unit) > max_units:
            continue
        if p["end_ms"] - p["start_ms"] < min_ms:
            continue
        cands.append(uid)
    rng = random.Random(seed)
    rng.shuffle(cands)
    by = defaultdict(list)
    for uid in cands:
        by[first[uid]["unit"]["speaker"]].append(uid)
    quota = {s: max(1, round(n * len(v) / max(1, len(cands)))) for s, v in by.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    picked = [u for s, v in by.items() for u in v[: quota[s]]]
    return sorted(picked, key=lambda u: first[u]["unit"]["start_ms"]), rng


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--job", action="append", required=True, help="LABEL=JOB_DIR")
    ap.add_argument("--label", action="append", default=[], help='LABEL="what it is"')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-units", type=int, default=None)
    ap.add_argument("--min-ms", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--title", default="Nghe thử: chấm từng bản")
    ap.add_argument("--question", default="nghe có tự nhiên như người bản xứ nói không?")
    ap.add_argument("--scale", default="1 = lơ lớ, khó nghe · 3 = nghe được nhưng hơi lạ · "
                                       "5 = như người bản xứ nói")  # fmt: skip
    a = ap.parse_args()

    from dub.core.config import load_config

    unit = load_config().langpack(a.lang).speech_unit
    jobs = {}
    for spec in a.job:
        label, d = spec.split("=", 1)
        rows = json.loads((Path(d) / "units.json").read_text(encoding="utf-8"))
        jobs[label] = {r["unit"]["id"]: r for r in rows if r.get("placement")}
    names = {k: k for k in jobs} | dict(x.split("=", 1) for x in a.label)
    picked, rng = pick(jobs, a.n, a.max_units, a.min_ms, unit, a.seed)
    files = fetch([jobs[k][u]["placement"]["audio_key"] for k in jobs for u in picked])
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    repeat_at = set(rng.sample(range(len(picked)), min(a.repeats, len(picked))))
    items, key = [], []
    for i, uid in enumerate(picked, 1):
        order = [k for k in jobs if jobs[k][uid]["placement"]["audio_key"] in files]
        rng.shuffle(order)
        if i - 1 in repeat_at:
            order.insert(rng.randrange(1, len(order) + 1), rng.choice(order))
        for j, arm in enumerate(order, 1):
            x, sr = read_wav(files[jobs[arm][uid]["placement"]["audio_key"]])
            write_wav(out / f"c{i:02d}_{j}.wav", level(x), sr)
        un = next(iter(jobs.values()))[uid]["unit"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{un['start_ms'] / 1000:.3f}",
                        "-to", f"{un['end_ms'] / 1000 + 0.15:.3f}", "-i", str(a.video), "-vn",
                        "-ac", "1", "-ar", "24000", str(out / f"c{i:02d}_goc.wav")],
                       check=True)  # fmt: skip
        text = next(iter(jobs.values()))[uid]["placement"]["text"]
        at = f"{un['start_ms'] // 60000}:{un['start_ms'] // 1000 % 60:02d}"
        items.append({"n": i, "unit": uid, "speaker": un["speaker"], "text": text,
                      "k": len(order), "at": at})  # fmt: skip
        key.append(order)
    rows = []
    for it in items:
        n = it["n"]
        clips = "\n".join(
            f'    <div class="clip"><div class="clip-head"><span class="tag">Bản {j}</span>'
            f'<audio controls preload="none" src="c{n:02d}_{j}.wav"></audio></div>\n'
            f'      <div class="scale" role="radiogroup" aria-label="Bản {j}">'
            + "".join(
                f'<label><input type="radio" name="r{n}_{j}" value="{s}"><span>{s}</span></label>'
                for s in range(1, 6)
            )  # fmt: skip
            + "</div></div>"
            for j in range(1, it["k"] + 1)
        )
        rows.append(
            f'<section class="item" data-n="{n}" data-k="{it["k"]}">\n'
            f'  <header><span class="num">{n:02d}</span><span class="meta">{it["speaker"]} · '
            f'phút {it["at"]}</span></header>\n  <p class="line">{it["text"]}</p>\n'
            f'  <div class="orig"><span class="tag">Gốc</span><audio controls preload="none" '
            f'src="c{n:02d}_goc.wav"></audio></div>\n{clips}\n  <div class="reveal" hidden></div>\n'
            "</section>"
        )
    name = a.name or out.name
    b64 = lambda o: base64.b64encode(json.dumps(o, ensure_ascii=False).encode()).decode()  # noqa: E731
    html = (ROOT / "tools" / "templates" / "rating_kit.html").read_text(encoding="utf-8")
    for k, v in {"%%ROWS%%": "\n".join(rows), "%%KEY%%": b64(key), "%%NAMES%%": b64(names),
                 "%%N%%": str(len(items)), "%%TITLE%%": a.title, "%%QUESTION%%": a.question,
                 "%%SCALE%%": a.scale, "%%STORE%%": f"kit-{name}"}.items():  # fmt: skip
        html = html.replace(k, v)
    (out / f"{name}.html").write_text(html, encoding="utf-8")
    keys = ROOT / "dub-workspace" / "kits"
    keys.mkdir(parents=True, exist_ok=True)
    (keys / f"{name}.key.json").write_text(
        json.dumps({"items": items, "key": key, "names": names}, ensure_ascii=False, indent=1),
        encoding="utf-8")  # fmt: skip
    print(
        f"{len(items)} lines, repeats at {sorted(x + 1 for x in repeat_at)} -> "
        f"{out / (name + '.html')}"
    )


if __name__ == "__main__":
    main()
