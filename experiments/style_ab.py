"""Does the translator follow the style guides and the reviewer's lessons (dub.ops.style)?

A job's lines translated again, window by window as the pipeline does (same context sheet,
same neighbours), once without the style text and once with it; the same prompt, model and
cast otherwise. Each arm is saved as a job folder (units.json with the full wording voiced,
cast.json) that experiments/judge_translations.py can rank, and both are counted on the
reviewer's patterns:
- a word said twice in a line (an intensifier: lắm, quá, rất; or any word of 2+ letters
  repeated, names and particles aside);
- a kinship-like address term (cô, chú, bác, anh, chị, em) to the listener with no self-term
  said in the line;
- "rồi" in a line whose source has no "already" (了 / 已经 / 过) but has 了 as a sentence
  particle (a candidate for the 了 -> rồi trap; counted, read by hand);
- "Nhà tôi <Name>" where Vietnamese says "<Name> nhà tôi";
- length: syllables against target_units.

Laptop (needs the `claude` CLI logged in):
    uv run python experiments/style_ab.py JOB_DIR --from zh --to vi --out DIR
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dub.contracts.v1 import ContextSheet, TranslateReq, Unit  # noqa: E402
from dub.core.config import load_config  # noqa: E402
from dub.core.provider_api import RunCtx  # noqa: E402
from dub.ops import style as style_ops  # noqa: E402
from dub.providers.claude_cli import ClaudeCLI  # noqa: E402
from dub.store import Workspace  # noqa: E402

AMBIG = {"cô", "chú", "bác", "anh", "chị", "em"}
INTENS = {"lắm", "quá", "rất"}
SKIP = {"anh", "em", "chị", "cô", "chú", "bác", "mẹ", "bố", "con", "cháu", "tôi", "mình", "thì",
        "là", "mà", "cũng", "không", "có", "đi", "nhé", "rồi", "của", "cho", "người", "này",
        "đó", "đấy", "với", "được", "chứ", "nhà", "một", "hai"}  # fmt: skip


def syll(t: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", t.lower())


def patterns(src: str, text: str, tr: dict, names: set[str]) -> list[str]:
    out = []
    s = syll(text)
    ints = [w for w in s if w in INTENS]
    if len(ints) >= 2:
        out.append("repeat:intensifier")
    rep = {w for w in s if s.count(w) >= 2 and len(w) >= 2 and w not in SKIP and w not in names}
    if rep:
        out.append("repeat:word")
    other = (tr.get("other_term") or "").lower()
    self_t = (tr.get("self_term") or "").lower()
    if other in AMBIG and other in s and not (self_t and self_t in s):
        out.append("address:no-self-term")
    if "rồi" in s and "了" in src and not re.search(r"已经|过", src):
        out.append("roi:check")
    if re.search(r"\bnhà tôi [A-ZÀ-Ỹ]", text):
        out.append("order:nha-toi-name")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--to", dest="tgt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--arms",
        default="nostyle,style",
        help="nostyle, style, or NAME=CONFIGS_DIR (the style text of that configs)",
    )
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    cfg = load_config()
    lp = cfg.langpack(a.tgt)
    rows = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r.get("placement") and r["placement"].get("variant") != "original"]
    units = [Unit.model_validate(r["unit"]) for r in rows]
    sheet = ContextSheet.model_validate_json((a.job / "cast.json").read_text(encoding="utf-8"))
    tcfg = cfg.dub.translate
    size, ctx_n = tcfg.window_units, tcfg.context_units
    windows = [list(range(i, min(i + size, len(units)))) for i in range(0, len(units), size)]
    m = cfg.providers["claude_cli"]
    ws = Workspace.open(ROOT / "dub-workspace")
    run_ctx = RunCtx(cas=ws.cas, manifest=m, params=m.params, prompts_dir=cfg.prompts_dir,
                     log=lambda s: None)  # fmt: skip
    names = {w for g in sheet.glossary for w in syll(getattr(g, "target", "") or "")}
    names |= {w for s in sheet.cast.speakers for w in syll(s.name or "")}

    roots = {x.split("=", 1)[0]: Path(x.split("=", 1)[1]) for x in a.arms.split(",") if "=" in x}
    roots.setdefault("style", cfg.root)

    def translate(arm: str, idx: list[int]) -> dict:
        part = a.out / arm / "windows" / f"{idx[0]:05d}.json"  # kept: a stopped run resumes
        if part.exists():
            return json.loads(part.read_text(encoding="utf-8"))
        win = [units[i] for i in idx]
        before = units[max(0, idx[0] - ctx_n) : idx[0]]
        after = units[idx[-1] + 1 : idx[-1] + 1 + ctx_n]
        req = TranslateReq(
            src_lang=a.src, tgt_lang=a.tgt, units=win, before=before, after=after,
            context=sheet.subset_for(before + win + after), speech_unit=lp.speech_unit,
            units_per_s=lp.units_per_s,
            style=style_ops.compose(roots[arm], a.src, a.tgt, " ".join(u.text for u in win),
                                    tcfg.max_lessons) if arm in roots else "",
        )  # fmt: skip
        for _attempt in range(3):
            try:
                res = ClaudeCLI(m).run("mt.translate", req, run_ctx)
                got = {t.unit_id: t.model_dump() for t in res.items}
                part.parent.mkdir(parents=True, exist_ok=True)
                part.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
                return got
            except Exception as e:  # noqa: BLE001 - retried, then reported
                err = e
        print(f"  {arm} window {idx[0]}: {err}")
        return {}

    summary = {}
    for arm in [x.split("=", 1)[0] for x in a.arms.split(",")]:
        d = a.out / arm
        f = d / "translations.json"
        if f.exists():
            got = json.loads(f.read_text(encoding="utf-8"))
        else:
            with ThreadPoolExecutor(a.workers) as ex:
                parts = list(ex.map(lambda w, arm=arm: translate(arm, w), windows))
            got = {k: v for p in parts for k, v in p.items()}
            d.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        out_rows, counts, length = [], {}, []
        for r, u in zip(rows, units, strict=True):
            tr = got.get(u.id)
            if not tr:
                continue
            text = tr["target"]
            found = patterns(u.text, text, tr, names)
            for p in found:
                counts[p] = counts.get(p, 0) + 1
            tu = max(1, round(u.slot_ms / 1000 * lp.units_per_s))
            length.append(len(syll(text)) / tu)
            out_rows.append({"unit": r["unit"], "translation": tr, "patterns": found,
                             "placement": {"text": text, "variant": "target"}})  # fmt: skip
        (d / "units.json").write_text(json.dumps(out_rows, ensure_ascii=False, indent=1),
                                      encoding="utf-8")  # fmt: skip
        (d / "cast.json").write_text((a.job / "cast.json").read_text(encoding="utf-8"),
                                     encoding="utf-8")  # fmt: skip
        length.sort()
        summary[arm] = {"lines": len(out_rows), **dict(sorted(counts.items())),
                        "len_ratio_p50": round(length[len(length) // 2], 3),
                        "len_ratio_mean": round(sum(length) / len(length), 3)}  # fmt: skip
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
