"""A sound before a take's first word: measure it, and build a kit for the owner's ears.

The owner heard an extra sound at the start of 2 of 10 takes that both readers passed
(kit nghe-du-chu, 2026-12-03). Two shapes, from those takes' energy (20 ms frames, dB below the
take's peak):

  island  a short burst (<= ISLAND_MAX_MS) then a silence (>= GAP_MIN_MS) before the line,
          where the line's first word has no punctuation after it (no pause is written)
          - take 02: 140 ms at -6 dB, then 760 ms of digital silence
  lead    a quiet sound (between LEAD_LOW and LEAD_HIGH dB) for >= LEAD_MIN_MS before the
          first loud frame - take 10: 200 ms at -32 dB (but take 04, heard clean, has 220 ms
          at -22..-44: hence the ears)

Usage (the clips come from the laptop cache or the running pod, tools/clips.py):
    uv run python tools/lead_noise.py --units A/units.json B/units.json ... \\
        [--kit "E:/.../nghe-dau-cau" --n-random 12]
Prints each rule's count; with --kit, a page with every flagged take and n random unflagged
ones in random order (the answer key in dub-workspace/kits/<name>.key.json).
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

FRAME_MS = 20
LOUD_DB = -20.0  # a frame of the line itself: within this of the peak
ISLAND_MAX_MS = 300
GAP_MIN_MS = 250
SILENT_DB = -45.0
SYLLABLE_MIN_MS = 70  # the shortest a Vietnamese syllable is said (fast speech)
LEAD_LOW, LEAD_HIGH, LEAD_MIN_MS = -45.0, -25.0, 150


def envelope(x: np.ndarray, sr: int) -> np.ndarray:
    hop = max(1, int(sr * FRAME_MS / 1000))
    n = len(x) // hop
    rms = np.sqrt(np.array([np.mean(x[i * hop : (i + 1) * hop] ** 2) for i in range(n)]))
    db = 20 * np.log10(rms + 1e-9)
    return db - (db.max() if n else 0.0)


def _segments(loud: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate([*loud, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def features(db: np.ndarray, text: str) -> dict:
    """The shapes above, in ms (None when absent)."""
    words = text.split()
    # the words up to the first written pause ("Anh ơi, ..." -> 2): a burst long enough to
    # say them before a silence is that pause, not a stray sound
    upto = next((i + 1 for i, w in enumerate(words) if re.search(r"[,.!?…:;—-]$", w)),
                len(words))  # fmt: skip
    segs = _segments(db > SILENT_DB)
    island = gap = None
    pause_written = False
    if len(segs) >= 2:
        (a0, a1), (b0, _b1) = segs[0], segs[1]
        if (a1 - a0) * FRAME_MS <= ISLAND_MAX_MS and (b0 - a1) * FRAME_MS >= GAP_MIN_MS:
            island, gap = (a1 - a0) * FRAME_MS, (b0 - a1) * FRAME_MS
            pause_written = upto <= island / SYLLABLE_MIN_MS
    first_loud = next((i for i, v in enumerate(db) if v > LOUD_DB), 0)
    quiet = [v for v in db[:first_loud] if LEAD_LOW < v < LEAD_HIGH]
    lead = len(quiet) * FRAME_MS
    return {
        "island_ms": island if not pause_written else None,
        "gap_ms": gap if not pause_written else None,
        "lead_ms": lead,
        "flags": [
            f
            for f, on in (
                ("island", island is not None and not pause_written),
                ("lead", lead >= LEAD_MIN_MS),
            )
            if on
        ],  # fmt: skip
    }


def main() -> None:
    from clips import fetch

    from dub.ops.audio_io import read_wav

    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", type=Path, required=True)
    ap.add_argument("--kit", type=Path, default=None)
    ap.add_argument("--n-random", type=int, default=8, help="takes of the lead and clean groups")
    ap.add_argument("--per-group", type=int, default=6, help="takes of each island group")
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    rows = []
    for f in a.units:
        if not f.exists():
            print(f"skipped (missing): {f}")
            continue
        for u in json.loads(f.read_text(encoding="utf-8")):
            p = u.get("placement")
            if p and p["variant"] != "original":
                rows.append({"job": f.parent.name, "unit": p["unit_id"], "text": p["text"],
                             "key": p["audio_key"]})  # fmt: skip
    files = fetch([r["key"] for r in rows])
    for r in rows:
        if r["key"] not in files:
            continue
        audio, sr = read_wav(files[r["key"]])
        r.update(features(envelope(audio.mean(axis=1), sr), r["text"]))
    rows = [r for r in rows if "flags" in r]
    flagged = [r for r in rows if r["flags"]]
    print(f"{len(rows)} takes; island {sum('island' in r['flags'] for r in rows)}, "
          f"lead {sum('lead' in r['flags'] for r in rows)}, either {len(flagged)}")  # fmt: skip
    for r in flagged:
        print(f"  {','.join(r['flags']):12s} island {r['island_ms']} gap {r['gap_ms']} "
              f"lead {r['lead_ms']:4d}  {r['text'][:60]}")  # fmt: skip
    if a.kit is None:
        return
    rng = random.Random(a.seed)

    def group(r: dict) -> str:
        if "island" in r["flags"]:
            ms = r["island_ms"]
            return "island_short" if ms <= 60 else "island_mid" if ms < 200 else "island_long"
        return "lead" if r["flags"] else "clean"

    for r in rows:
        r["group"] = group(r)
    quota = {"island_short": a.per_group, "island_mid": a.per_group, "island_long": a.per_group,
             "lead": a.n_random, "clean": a.n_random}  # fmt: skip
    picked = []
    for g, n in quota.items():
        pool = [r for r in rows if r["group"] == g]
        picked += rng.sample(pool, min(n, len(pool)))
    rng.shuffle(picked)
    a.kit.mkdir(parents=True, exist_ok=True)
    name = a.kit.name
    opts = ["Đúng chữ", "Dư âm ở đầu", "Dư âm ở cuối", "Sai / thiếu chữ", "Không chắc"]
    items, key = [], []
    for i, r in enumerate(picked, 1):
        n = f"{i:02d}"
        shutil.copyfile(files[r["key"]], a.kit / f"{n}.wav")
        radios = "".join(f'<label><input type="radio" name="q{n}" value="{o}"> {o}</label> '
                         for o in opts)  # fmt: skip
        items.append(f'<div class="it"><b>{n}.</b> Câu cần đọc: <i>{html.escape(r["text"])}'
                     f'</i><br><audio controls preload="none" src="{n}.wav"></audio><br>'
                     f"{radios}</div>")  # fmt: skip
        key.append({"n": n, **{k: r[k] for k in ("job", "unit", "text", "key", "flags", "group",
                                                  "island_ms", "gap_ms", "lead_ms")}})  # fmt: skip
    page = f"""<!doctype html><meta charset="utf-8"><title>{name}</title>
<style>body{{font:16px system-ui;max-width:760px;margin:24px auto;padding:0 16px}}
.it{{margin:18px 0;padding:12px;border:1px solid #ccc;border-radius:8px}}
audio{{width:100%;margin:6px 0}}label{{margin-right:10px;white-space:nowrap}}</style>
<h2>Đầu câu có âm thừa không?</h2>
<p>Nghe từng câu, so với chữ in nghiêng; để ý nhất là <b>đầu câu</b>: có tiếng gì trước chữ
đầu tiên (một âm lạ, tiếng thở, tiếng "ư", một chữ không có trong câu) không? Xong bấm "Xem
kết quả" và dán dòng kết quả cho Claude.</p>
{"".join(items)}
<button onclick="r()">Xem kết quả</button><pre id="o"></pre>
<script>function r(){{let s=[];for(let i=1;i<={len(picked)};i++){{const n=String(i).padStart(2,'0');
const c=document.querySelector('input[name=q'+n+']:checked');s.push(n+': '+(c?c.value:'-'))}}
document.getElementById('o').textContent='{name} | '+s.join(' | ')}}</script>"""
    (a.kit / f"{name}.html").write_text(page, encoding="utf-8")
    kdir = ROOT / "dub-workspace" / "kits"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f"{name}.key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1),
                                           encoding="utf-8")  # fmt: skip
    by = {g: sum(r["group"] == g for r in picked) for g in quota}
    print(f"kit: {a.kit / (name + '.html')} ({len(picked)} takes: {by})")


if __name__ == "__main__":
    main()
