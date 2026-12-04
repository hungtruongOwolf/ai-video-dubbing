"""The regression gate: short excerpts dubbed on the pod, measured against a saved baseline.

`dub eval` cuts each case of configs/eval.yaml (and eval.local.yaml at the repository root,
for videos that are yours) to a short excerpt, dubs them with the final profile on the pod, and
reads the quality measures of each job (metrics.json and units.json). With `--save-baseline`
they become this machine's baseline (dub-workspace/eval/baseline.json); otherwise each measure
is compared with it and one worse than its tolerance fails the gate (exit code 1).

Why: changes to the pipeline were measured on a whole 38-minute drama only, and two of them
broke it there (a job failed on an atempo of 0.35; 148 lines were rewritten instead of 16). A
few minutes of excerpts in four languages catch that before a full run.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from dub.ops.media import run_ffmpeg
from dub.ops.timing import count_units

UA = {"User-Agent": "ai-video-dubbing-eval/1.0 (regression test; low volume)"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


@dataclass
class Case:
    name: str
    to: str
    source: str = ""  # a local file
    commons: str = ""  # or a Wikimedia Commons file title
    start: float = 0.0
    seconds: float = 120.0
    src: str = "auto"


def load_cases(config_dir: Path, repo_root: Path) -> tuple[list[Case], dict[str, list]]:
    """The cases of configs/eval.yaml, then eval.local.yaml's (a name there replaces one)."""
    base = yaml.safe_load((config_dir / "eval.yaml").read_text(encoding="utf-8"))
    secs = float(base.get("seconds", 120))
    rows = {c["name"]: c for c in base.get("cases", [])}
    local = repo_root / "eval.local.yaml"
    if local.exists():
        extra = yaml.safe_load(local.read_text(encoding="utf-8")) or {}
        rows.update({c["name"]: c for c in extra.get("cases", [])})
    cases = [Case(**{"seconds": secs, **c}) for c in rows.values()]
    return cases, {k: list(v) for k, v in base.get("checks", {}).items()}


def _get(url: str) -> bytes:
    """GET with polite retries: Wikimedia answers 429 when downloads come too fast."""
    import urllib.error

    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 0) or 30 * (attempt + 1))
    raise RuntimeError("unreachable")


def _commons_url(title: str) -> tuple[str, str]:
    """URL and extension of the lightest copy of a Commons file that keeps its audio."""
    q = urllib.parse.urlencode({"action": "query", "titles": "File:" + title, "prop": "videoinfo",
                                "viprop": "derivatives|url", "format": "json"})  # fmt: skip
    info = next(iter(json.loads(_get(f"{COMMONS_API}?{q}"))["query"]["pages"].values()))
    info = info["videoinfo"][0]
    best = (None, 1 << 62, "")
    for d in info.get("derivatives", []):
        key = d.get("transcodekey", "")
        if key in ("ogg", "mp3") or key.startswith(("144p", "240p", "360p")):
            rank = {"ogg": 0, "mp3": 1}.get(key, 2 + int(d.get("width") or 9999))
            if rank < best[1]:
                best = (d["src"], rank, "." + key.split(".")[-1])
    if best[0]:
        return best[0], best[2]
    return info["url"], Path(urllib.parse.urlparse(info["url"]).path).suffix


def excerpt(case: Case, root: Path, log: Callable[[str], None] = print) -> Path:
    """The case cut to its excerpt (made once: the same file, the same cache keys)."""
    root.mkdir(parents=True, exist_ok=True)
    if case.commons:
        # its excerpt cut before: no need to ask Commons again (2026-12-04: the laptop's
        # connection to Wikimedia was reset and the whole eval stopped before its first job)
        cut = root / f"{case.name}.{int(case.start)}-{int(case.seconds)}.mka"
        if cut.exists():
            return cut
        url, ext = _commons_url(case.commons)
        full = root / f"{case.name}.full{ext}"
        if not full.exists():
            log(f"[eval] downloading {case.name} from Wikimedia Commons")
            full.write_bytes(_get(url))
    else:
        full = Path(case.source).expanduser()
        if not full.exists():
            raise FileNotFoundError(f"{case.name}: {full} not found")
    video = full.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm") and not case.commons
    out = root / f"{case.name}.{int(case.start)}-{int(case.seconds)}{'.mp4' if video else '.mka'}"
    if not out.exists():
        maps = ["-map", "0:v:0?", "-map", "0:a:0"] if video else ["-map", "0:a:0", "-vn"]
        run_ffmpeg(["-ss", f"{case.start:.2f}", "-i", str(full), "-t", f"{case.seconds:.2f}",
                    *maps, "-c", "copy", "-map_metadata", "-1", "-fflags", "+bitexact",
                    str(out)])  # fmt: skip
    return out


def measure(job_dir: Path, cfg, tgt_lang: str) -> dict[str, float]:
    """The gate's measures of one job (see `checks` in configs/eval.yaml)."""
    m = json.loads((job_dir / "metrics.json").read_text(encoding="utf-8"))
    rows = json.loads((job_dir / "units.json").read_text(encoding="utf-8"))
    tgt = cfg.langpack(tgt_lang)
    placed = [r for r in rows if r.get("placement")]
    voiced = [r for r in placed if r["placement"]["variant"] != "original"]
    t = cfg.dub.timing
    tempos = [r["placement"]["tempo"] for r in voiced if r["placement"].get("tempo") is not None]
    slow = sum(1 for r in voiced
               if count_units(r["placement"]["text"], tgt.speech_unit) > tgt.short_units
               and r["placement"]["rate"] < t.min_rate - 1e-3)  # fmt: skip
    return {
        "lines": len(voiced),
        "qa_failed": sum(1 for r in voiced if (r.get("qa") or {}).get("passed") is False),
        "cer_p95": m.get("backcheck_cer_p95", 0.0),
        "sim_p50": m.get("voice_sim_ratio_p50", 0.0),
        "cut_off": m.get("cut_off", 0),
        "retake_longer": m.get("retake_longer", 0),  # informational: not a check
        # from the lines (as the pipeline's metrics, with 0.01 of slack for rounding)
        "tempo_over_1_1": sum(1 for x in tempos if x > 1.11),
        "tempo_under_0_9": sum(1 for x in tempos if x < 0.89),
        "slow_lines": slow,
        "overflow": m.get("overflow", 0),
        "onset_p95_ms": m.get("onset_err_ms_p95", 0),
        "untranslated": sum(1 for r in placed if "untranslated" in r["placement"]["flags"]),
        "end_rise_failed": m.get("end_rise_failed", 0),
    }


NOISE_MIN_RUNS = 5  # runs of a case before its spread is trusted


def noise(root: Path) -> dict[str, dict[str, float]]:
    """{case: {measure: standard deviation}} over the eval runs kept in `root` (baseline*.json,
    last*.json, each run once). The runs span code versions, so this is an upper bound of the
    run-to-run noise; a case with fewer than NOISE_MIN_RUNS runs has none.

    Why (M19, 2026-12-04): sim_p50's tolerance (0.02) is under the spread of the cases with few,
    short lines (zh-drama: sd 0.037 over 11 runs), so the gate failed on noise."""
    seen: set[tuple] = set()
    vals: dict[str, dict[str, list[float]]] = {}
    for f in sorted(root.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("cases"), dict):
            continue
        for case, ms in d["cases"].items():
            key = (case, d.get("at"), json.dumps(ms, sort_keys=True))
            if key in seen:  # the baseline is also the "last" run it was saved from
                continue
            seen.add(key)
            for k, v in ms.items():
                if isinstance(v, int | float):
                    vals.setdefault(case, {}).setdefault(k, []).append(float(v))
    out = {case: {k: statistics.stdev(xs) for k, xs in ms.items() if len(xs) >= NOISE_MIN_RUNS}
           for case, ms in vals.items()}  # fmt: skip
    return {case: sds for case, sds in out.items() if sds}


def compare(
    base: dict[str, dict],
    now: dict[str, dict],
    checks: dict[str, list],
    spread: dict[str, dict[str, float]] | None = None,
) -> tuple[list[tuple], int]:
    """(case, measure, baseline, now, verdict) rows, and how many measures got worse.

    A check [better, tolerance, k] widens its tolerance to k standard deviations of the case's
    own run-to-run spread (`noise`) where that is wider: a case that varies more by itself
    needs a bigger change to count as worse."""
    out, bad = [], 0
    for case, vals in now.items():
        b = base.get(case)
        for k, (better, tol, *rest) in checks.items():
            v = vals.get(k)
            if v is None:
                continue
            if b is None or b.get(k) is None:
                out.append((case, k, None, v, "new"))
                continue
            sd = (spread or {}).get(case, {}).get(k)
            if rest and sd is not None:
                tol = max(float(tol), float(rest[0]) * sd)
            delta = (v - b[k]) if better == "lower" else (b[k] - v)
            worse = delta > float(tol) + 1e-9
            bad += worse
            verdict = "WORSE" if worse else ("better" if delta < -1e-9 else "ok")
            if rest and sd is not None and verdict != "ok":
                verdict += f" (tolerance {float(tol):.3f})"
            out.append((case, k, b[k], v, verdict))
    return out, bad


def run_eval(
    cases: list[Case],
    checks: dict[str, list],
    ws,
    cfg,
    run_case: Callable[[Case, Path], Path],
    save: bool = False,
    parallel: int = 3,
    log: Callable[[str], None] = print,
) -> int:
    """Dub every case (run_case(case, excerpt) -> its job dir), then save or compare."""
    root = ws.root / "eval"
    files = {c.name: excerpt(c, root, log) for c in cases}
    failed: dict[str, str] = {}

    def one(c: Case) -> Path | None:
        """A case that fails is reported and the others are still measured (M19: one dropped
        download hid the results of seven finished cases)."""
        try:
            return run_case(c, files[c.name])
        except Exception as e:  # noqa: BLE001 - reported below, the eval goes on
            failed[c.name] = f"{type(e).__name__}: {e}"
            return None

    with ThreadPoolExecutor(max(1, parallel)) as ex:
        dirs = dict(zip(files, ex.map(one, cases), strict=True))
    for name, why in failed.items():
        log(f"[eval] {name} FAILED: {why[:300]}")
    lang = {c.name: c.to for c in cases}
    now = {name: measure(d, cfg, lang[name]) for name, d in dirs.items() if d is not None}
    stamp = time.strftime("%Y-%m-%d %H:%M")
    (root / "last.json").write_text(json.dumps({"at": stamp, "cases": now}, indent=1),
                                    encoding="utf-8")  # fmt: skip
    base_path = root / "baseline.json"
    if save and failed:
        log("[eval] baseline NOT saved: a case failed")
        return 1
    if save:
        base_path.write_text(json.dumps({"at": stamp, "cases": now}, indent=1), encoding="utf-8")
        log(f"[eval] baseline saved ({len(now)} cases): {base_path}")
        _print_table([(c, k, None, v, "saved") for c, vals in now.items()
                      for k, v in vals.items()], log)  # fmt: skip
        return 0
    if not base_path.exists():
        log("[eval] no baseline yet: run `dub eval --save-baseline` on a version you trust")
        return 2
    base = json.loads(base_path.read_text(encoding="utf-8"))
    rows, bad = compare(base["cases"], now, checks, noise(root))
    _print_table(rows, log)
    verdict = "PASS" if not bad else f"FAIL ({bad} measures worse than their tolerance)"
    if failed:
        verdict = f"FAIL ({len(failed)} case(s) did not finish: {', '.join(failed)})" + (
            f"; {bad} measures worse" if bad else "")  # fmt: skip
    log(f"[eval] baseline of {base.get('at')}: {verdict}")
    return 1 if bad or failed else 0


def _print_table(rows: list[tuple], log: Callable[[str], None]) -> None:
    def fmt(x: Any) -> str:
        return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))

    log(f"{'case':<18} {'measure':<16} {'baseline':>9} {'now':>9}  verdict")
    for case, k, b, v, verdict in rows:
        log(f"{case:<18} {k:<16} {fmt(b):>9} {fmt(v):>9}  {verdict}")
