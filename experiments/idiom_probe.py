"""Chengyu and sayings: does the translator use a Vietnamese saying where the source has one,
keep its point, and leave plain lines plain? (experiments/idiom_probe.json)

Each scene of the probe is translated as one window (its cast sheet, the style text of the
configs given), once per arm and repeat; the same prompt and model otherwise. An arm is a
configs folder: `--arm old=SOME/configs --arm new=configs` compares two versions of the style
guides. Prints every line's renderings; the judging is by a native reader (`--kit` writes a
blind page: each rendering rated on its own, arms in a random order).

Laptop (needs the `claude` CLI logged in):
    uv run python experiments/idiom_probe.py --arm old=DIR --arm new=configs --repeats 2 \\
        --out results/idiom_probe.json [--kit "E:/.../doc-thanh-ngu"]
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dub.contracts.v1 import (  # noqa: E402
    AddressTerms,
    CastSheet,
    CastSpeaker,
    ContextSheet,
    Relation,
    TranslateReq,
    Unit,
)
from dub.core.config import load_config  # noqa: E402
from dub.core.provider_api import RunCtx  # noqa: E402
from dub.ops import style as style_ops  # noqa: E402
from dub.providers.claude_cli import ClaudeCLI  # noqa: E402
from dub.store import Workspace  # noqa: E402

MS_PER_CHAR = 280  # a Chinese drama line's pace, about 3.5 characters a second


def scene_units(k: int, scene: dict) -> list[tuple[Unit, dict]]:
    out, at = [], 0
    for i, (spk, text, kind, want) in enumerate(scene["lines"]):
        ms = max(1500, MS_PER_CHAR * len(text))
        uid = f"u{k}{i:02d}-{spk}"
        out.append((Unit(id=uid, speaker=spk, sentence_ids=[f"s{uid}"], start_ms=at,
                         end_ms=at + ms, text=text, n_words=len(text)),
                    {"kind": kind, "want": want, "scene": k}))  # fmt: skip
        at += ms + 400
    return out


def sheet(scene: dict) -> ContextSheet:
    speakers = [CastSpeaker(id=i, name=n, gender=g, age_band=a, role=r, conf=1.0)
                for i, n, g, a, r in scene["cast"]]  # fmt: skip
    rel = [Relation(speaker=s, listener=lis, relation=d, formality="unknown", conf=1.0,
                    address={"vi": AddressTerms(self_term=me, other_term=you)})
           for s, lis, d, me, you in scene["relations"]]  # fmt: skip
    return ContextSheet(summary=scene["summary"], cast=CastSheet(speakers=speakers, relations=rel))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=CONFIGS_DIR")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261204)
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm)
    probe = json.loads((ROOT / "experiments/idiom_probe.json").read_text(encoding="utf-8"))
    cfg = load_config()
    lp = cfg.langpack("vi")
    m = cfg.providers["claude_cli"]
    ws = Workspace.open(ROOT / "dub-workspace")
    run_ctx = RunCtx(cas=ws.cas, manifest=m, params=m.params, prompts_dir=cfg.prompts_dir,
                     log=lambda s: None)  # fmt: skip
    scenes = [scene_units(k, s) for k, s in enumerate(probe["scenes"])]
    meta = {u.id: {"src": u.text, **x} for sc in scenes for u, x in sc}

    def run(job: tuple[str, int, int]) -> tuple[str, int, dict]:
        arm, rep, k = job
        units = [u for u, _ in scenes[k]]
        req = TranslateReq(
            src_lang="zh", tgt_lang="vi", units=units, context=sheet(probe["scenes"][k]),
            speech_unit=lp.speech_unit, units_per_s=lp.units_per_s,
            style=style_ops.compose(Path(arms[arm]), "zh", "vi", " ".join(u.text for u in units)),
        )  # fmt: skip
        for _ in range(3):
            try:
                res = ClaudeCLI(m).run("mt.translate", req, run_ctx)
                return arm, rep, {t.unit_id: t.target for t in res.items}
            except Exception as e:  # noqa: BLE001 - retried, then reported
                err = e
        print(f"  {arm} r{rep} scene {k}: {err}")
        return arm, rep, {}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    got: dict = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    todo = [(arm, r, k) for arm in arms for r in range(a.repeats) for k in range(len(scenes))
            if not all(u.id in got.get(arm, {}).get(str(r), {}) for u, _ in scenes[k])]  # fmt: skip
    with ThreadPoolExecutor(8) as ex:
        for arm, rep, tr in ex.map(run, todo):
            got.setdefault(arm, {}).setdefault(str(rep), {}).update(tr)
    a.out.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")

    for uid, x in meta.items():
        print(f"\n[{x['kind']}] {x['src']}   want: {x['want']}")
        for arm in arms:
            for r in range(a.repeats):
                print(f"  {arm}{r}: {got.get(arm, {}).get(str(r), {}).get(uid, '-')}")
    if a.kit:
        write_kit(a.kit, meta, got, list(arms), a.repeats, a.seed)
    return 0


def write_kit(out: Path, meta: dict, got: dict, arms: list[str], reps: int, seed: int) -> None:
    """A blind page: each line's renderings (first repeat of each arm; identical ones shown
    once) in a random order, each rated 1-5 on its own. The key goes to dub-workspace/kits."""
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    name = out.name
    items, key = [], []
    for n, (uid, x) in enumerate(meta.items(), 1):
        texts: dict[str, list[str]] = {}
        for arm in arms:
            t = got.get(arm, {}).get("0", {}).get(uid)
            if t:
                texts.setdefault(t, []).append(arm)
        opts = list(texts.items())
        rng.shuffle(opts)
        rows = "".join(
            f'<div class="r"><span class="t">{html.escape(t)}</span><span class="s">'
            + "".join(
                f'<label><input type="radio" name="q{n}_{j}" value="{v}">{v}</label>'
                for v in range(1, 6)
            )  # fmt: skip
            + "</span></div>"
            for j, (t, _) in enumerate(opts)
        )
        items.append(f'<div class="it"><b>{n:02d}.</b> <span class="src">{html.escape(x["src"])}'
                     f'</span><div class="m">Ý câu gốc: {html.escape(x["gloss"])}</div>{rows}</div>'
                     if "gloss" in x else
                     f'<div class="it"><b>{n:02d}.</b> <span class="src">{html.escape(x["src"])}'
                     f"</span>{rows}</div>")  # fmt: skip
        key.append({"n": n, "unit": uid, "kind": x["kind"], "src": x["src"],
                    "options": [{"text": t, "arms": arms_} for t, arms_ in opts]})  # fmt: skip
    page = f"""<!doctype html><meta charset="utf-8"><title>{name}</title>
<style>body{{font:16px system-ui;max-width:820px;margin:24px auto;padding:0 16px}}
.it{{margin:16px 0;padding:12px;border:1px solid #ccc;border-radius:8px}}.src{{color:#555}}
.r{{display:flex;justify-content:space-between;gap:12px;margin:8px 0;align-items:center}}
.t{{flex:1}}label{{margin-left:6px;white-space:nowrap}}</style>
<h2>Câu thoại có thành ngữ: chấm từng câu dịch</h2>
<p>Mỗi câu gốc tiếng Trung có một hoặc hai bản dịch, thứ tự ngẫu nhiên. Chấm từng bản riêng:
<b>người Việt có nói tự nhiên như vậy không, và có đúng ý không</b> (1 = sai ý hoặc rất gượng ·
3 = được nhưng hơi lạ · 5 = tự nhiên, đúng ý). Xong bấm "Xem kết quả" và dán dòng kết quả cho
Claude.</p>
{"".join(items)}
<button onclick="r()">Xem kết quả</button><pre id="o"></pre>
<script>function r(){{let s=[];document.querySelectorAll('.it').forEach((d,i)=>{{
const n=String(i+1).padStart(2,'0');let v=[];d.querySelectorAll('.r').forEach((x,j)=>{{
const c=x.querySelector('input:checked');v.push(c?c.value:'-')}});s.push(n+':'+v.join('/'))}});
document.getElementById('o').textContent='{name} | '+s.join(' | ')}}</script>"""
    (out / f"{name}.html").write_text(page, encoding="utf-8")
    kdir = ROOT / "dub-workspace" / "kits"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f"{name}.key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1),
                                           encoding="utf-8")  # fmt: skip
    print(f"kit: {out / (name + '.html')} ({len(items)} lines)")


if __name__ == "__main__":
    raise SystemExit(main())
