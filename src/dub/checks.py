"""Checks before posting: the checklist of configs/publish_checks.yaml, judged per video.

Two kinds of input. What the platforms' own checks said (YouTube Studio's Checks, Meta's reel
copyright check, TikTok's music check...), run on the owner's secondary accounts, read in the
browser and recorded with `dub check VIDEO --set youtube.copyright=clean`; and what only the
uploader knows (whose voices, whose footage, the music), answered once per folder. Each rule
gives one outcome:

    block    fix it before posting          todo     a switch to turn on when posting
    reduced  fewer ads or less reach        ok       nothing found
    unknown  not checked yet                na       does not apply

A video is *ok* when nothing blocks and every required platform check and every question has
an answer; *fix* when something blocks; *partial* or *none* until then. The record lives in
<workspace>/checks.json, shared by the library page, the CLI and the MCP server.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SEVERITY = ["block", "todo", "reduced", "unknown", "ok", "na"]  # worst first


def norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def video_key(path: str | Path) -> str:
    """The same id the library page gives a video (dub.ui.library.video_id)."""
    return hashlib.sha1(norm(path).encode("utf-8")).hexdigest()[:12]


def folder_key(path: str | Path) -> str:
    """Answers are kept per folder: the episodes of a series share them."""
    return norm(Path(path).parent)


def load_rules(config_dir: Path) -> dict:
    cfg = yaml.safe_load((Path(config_dir) / "publish_checks.yaml").read_text(encoding="utf-8"))
    for r in cfg["rules"]:
        r.setdefault("checked", str(cfg["checked"]))
        r.setdefault("optional", False)
    return cfg


class Store:
    """<workspace>/checks.json: {"context": {folder: answers}, "videos": {id: record}}. Read
    again when another process (the CLI, the MCP server) wrote it."""

    def __init__(self, ws: Path):
        self.path = Path(ws) / "checks.json"
        self.lock = threading.Lock()
        self._data: dict = {"context": {}, "videos": {}}
        self._mtime = -1.0

    def _fresh(self) -> dict:
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return self._data
        if m != self._mtime:
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
                self._data.setdefault("context", {})
                self._data.setdefault("videos", {})
            except ValueError:
                pass
            self._mtime = m
        return self._data

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
        self._mtime = self.path.stat().st_mtime

    def answers(self, video: str | Path) -> dict:
        with self.lock:
            return dict(self._fresh()["context"].get(folder_key(video), {}))

    def record(self, video: str | Path) -> dict:
        with self.lock:
            return json.loads(json.dumps(self._fresh()["videos"].get(video_key(video), {})))

    def answer(self, video: str | Path, answers: dict) -> dict:
        with self.lock:
            ctx = self._fresh()["context"].setdefault(folder_key(video), {})
            for k, v in answers.items():
                if v is None:
                    ctx.pop(k, None)
                else:
                    ctx[k] = v
            self._write()
            return dict(ctx)

    def set_result(self, video: str | Path, platform: str, field: str, value: str | None,
                   **info: Any) -> dict:  # fmt: skip
        with self.lock:
            rec = self._fresh()["videos"].setdefault(video_key(video), {"path": str(video)})
            results = rec.setdefault("results", {})
            if value is None:
                results.pop(f"{platform}.{field}", None)
            else:
                results[f"{platform}.{field}"] = {
                    "value": value, "at": time.time(),
                    **{k: v for k, v in info.items() if v not in (None, "")},
                }  # fmt: skip
            self._write()
            return json.loads(json.dumps(rec))


def validate(cfg: dict, platform: str, field: str, value: str | None) -> None:
    allowed = cfg["results"].get(platform, {}).get(field)
    if allowed is None:
        raise ValueError(f"no check {platform}.{field}; known: " + ", ".join(
            f"{p}.{f}" for p, fs in cfg["results"].items() for f in fs))  # fmt: skip
    if value is not None and value not in allowed:
        raise ValueError(f"{platform}.{field} is one of {', '.join(allowed)}, not {value!r}")


def validate_answers(cfg: dict, answers: dict) -> None:
    for k, v in answers.items():
        if k == "platforms":
            bad = [p for p in v or [] if p not in cfg["platforms"]]
            if bad:
                raise ValueError(f"unknown platforms: {bad}")
            continue
        allowed = cfg["questions"].get(k)
        if allowed is None:
            raise ValueError(f"no question {k!r}; known: {', '.join(cfg['questions'])}")
        if v is not None and v not in allowed:
            raise ValueError(f"{k} is one of {', '.join(allowed)}, not {v!r}")


# ---------------------------------------------------------------------- the rules, judged


@dataclass
class Facts:
    answers: dict
    results: dict
    duration_s: float | None

    def a(self, key: str) -> str | None:
        return self.answers.get(key)

    def r(self, key: str) -> str | None:
        got = self.results.get(key)
        return got.get("value") if got else None


Outcome = tuple[str, str]
JUDGES: dict[str, Callable[[Facts], Outcome]] = {}


def judge(rule_id: str):
    def put(fn):
        JUDGES[rule_id] = fn
        return fn

    return put


def _tool(value: str | None, outcomes: dict[str, Outcome]) -> Outcome:
    if value is None:
        return "unknown", "Chưa có kết quả kiểm tra của nền tảng"
    return outcomes[value]


@judge("YT-CID")
def _(f: Facts) -> Outcome:
    return _tool(f.r("youtube.copyright"), {
        "clean": ("ok", "Checks: không thấy vấn đề bản quyền"),
        "claim_monetized": ("reduced", "Có claim: doanh thu về chủ quyền hoặc được chia"),
        "claim_blocked_some": ("reduced", "Có claim: bị chặn ở một số quốc gia"),
        "claim_blocked_all": ("block", "Có claim: bị chặn toàn cầu"),
    })  # fmt: skip


@judge("YT-SHORTS-1MIN")
def _(f: Facts) -> Outcome:
    if f.a("youtube_format") is None:
        return "unknown", "Chưa chọn đăng video dài hay Shorts"
    if f.a("youtube_format") != "short":
        return "na", "Đăng dạng video dài"
    if f.duration_s is None:
        return "unknown", "Chưa đọc được độ dài video"
    s = f.duration_s
    length = f"{s:.0f} giây" if s < 120 else f"{s / 60:.0f} phút"
    if s <= 60:
        return "ok", f"Dài {length}, không quá 1 phút"
    c = f.r("youtube.copyright")
    if c is None:
        return "unknown", f"Dài {length}: cần kết quả Checks"
    if c == "clean":
        return "ok", f"Dài {length} nhưng không có claim"
    return "block", f"Dài {length} và có claim: Short bị chặn toàn cầu, không kiếm tiền"


@judge("YT-ADS")
def _(f: Facts) -> Outcome:
    v = f.r("youtube.ads")
    if v is None:
        return "unknown", "Chưa có kết quả (Checks chỉ chấm quảng cáo cho kênh đã bật kiếm tiền)"
    return {"clean": ("ok", "Phù hợp quảng cáo"),
            "limited": ("reduced", "Hạn chế hoặc không có quảng cáo")}[v]  # fmt: skip


@judge("YT-REUSED")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời hình và clip là của ai"),
        "own": ("ok", "Hình và clip là của bạn"),
        "licensed": ("reduced", "Luật này áp dụng cả khi được phép: người xem phải thấy "
                                "khác biệt đáng kể so với bản gốc"),
        "others": ("reduced", "Hình của người khác: kênh có thể bị xét nội dung tái sử dụng"),
    }[f.a("footage")]  # fmt: skip


@judge("YT-ALTERED")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời giọng trong video là của ai"),
        "own": ("ok", "Nhân bản giọng của chính mình để lồng tiếng không cần khai báo"),
        "others": ("todo", "Khi tải lên: chọn Có ở mục nội dung bị chỉnh sửa hoặc tổng hợp "
                           "(Altered content)"),
    }[f.a("voices")]  # fmt: skip


@judge("FB-COPYRIGHT")
def _(f: Facts) -> Outcome:
    return _tool(f.r("facebook.copyright"), {
        "clean": ("ok", "Không thấy nội dung trùng khớp"),
        "match": ("block", "Có nội dung trùng khớp: chủ quyền có thể chặn, thu tiền hoặc theo dõi"),
    })  # fmt: skip


@judge("FB-ORIGINAL")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời hình và clip là của ai"),
        "own": ("ok", "Nội dung của bạn"),
        "licensed": ("reduced", MINOR_EDITS),
        "others": ("reduced", MINOR_EDITS),
    }[f.a("footage")]  # fmt: skip


MINOR_EDITS = ("Chỉ thêm phụ đề, đổi tốc độ, viền hay watermark không được tính là "
               "nguyên bản")  # fmt: skip


def _ai_label(_: Facts) -> Outcome:
    return "todo", "Khi đăng: bật nhãn AI (giọng lồng tiếng do AI tạo, nghe như thật)"


judge("FB-AI-LABEL")(_ai_label)
judge("IG-AI-LABEL")(_ai_label)
judge("TT-AI-LABEL")(_ai_label)


@judge("IG-COPYRIGHT")
def _(f: Facts) -> Outcome:
    return _tool(f.r("instagram.copyright"), {
        "clean": ("ok", "Không thấy vấn đề bản quyền"),
        "match": ("block", "Có nội dung trùng khớp bản quyền"),
        "muted": ("block", "Âm thanh bị tắt vì bản quyền"),
        "removed": ("block", "Video bị gỡ vì bản quyền"),
    })  # fmt: skip


@judge("TT-MUSIC")
def _(f: Facts) -> Outcome:
    return _tool(f.r("tiktok.music"), {
        "clean": ("ok", "Kiểm tra nhạc: không thấy vấn đề"),
        "issue": ("block", "Nhạc có thể bị tắt tiếng hoặc video bị gỡ"),
    })  # fmt: skip


@judge("TT-FYF")
def _(f: Facts) -> Outcome:
    v = f.r("tiktok.fyf")
    if v is None:
        return "unknown", "Chưa có kết quả kiểm tra nội dung"
    return {"clean": ("ok", "Đủ điều kiện lên For You"),
            "not_eligible": ("reduced", "Không đủ điều kiện lên For You")}[v]  # fmt: skip


@judge("TT-CML")
def _(f: Facts) -> Outcome:
    acct, promo = f.a("tiktok_account"), f.a("promotional")
    if acct is None or promo is None:
        return "unknown", "Chưa trả lời loại tài khoản TikTok hoặc có quảng bá không"
    if acct != "business" and promo != "yes":
        return "na", "Tài khoản cá nhân, bài không quảng bá"
    return {
        None: ("unknown", "Chưa trả lời nguồn nhạc nền"),
        "none_or_own": ("ok", "Không có nhạc của người khác"),
        "licensed": ("ok", "Nhạc có giấy phép (phải cho dùng thương mại trên TikTok)"),
        "free_library": ("unknown", "Xem giấy phép của thư viện có cho dùng thương mại trên "
                                    "TikTok không"),
        "unknown": ("block", "Bài quảng bá hoặc tài khoản doanh nghiệp: nhạc phải từ Commercial "
                             "Music Library hoặc có giấy phép thương mại"),
    }[f.a("music")]  # fmt: skip


@judge("FOOTAGE")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời hình và clip là của ai"),
        "own": ("ok", "Của bạn"),
        "licensed": ("ok", "Có giấy phép"),
        "others": ("block", "Hình hoặc clip của người khác cần giấy phép của chủ sở hữu"),
    }[f.a("footage")]  # fmt: skip


@judge("MUSIC")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời nguồn nhạc nền"),
        "none_or_own": ("ok", "Không có nhạc của người khác"),
        "licensed": ("ok", "Có giấy phép"),
        "free_library": ("ok", "Thư viện miễn phí bản quyền"),
        "unknown": ("reduced", "Nhạc không rõ nguồn dễ bị claim: xem kết quả kiểm tra của "
                               "từng nền tảng"),
    }[f.a("music")]  # fmt: skip


@judge("SPONSOR")
def _(f: Facts) -> Outcome:
    return {
        None: ("unknown", "Chưa trả lời có tài trợ hay link sản phẩm không"),
        "no": ("ok", "Không có quảng cáo trả phí"),
        "yes": ("todo", "Khi đăng: bật nhãn quảng cáo trả phí hoặc nội dung thương hiệu trên "
                        "từng nền tảng"),
    }[f.a("promotional")]  # fmt: skip


def report(cfg: dict, answers: dict, record: dict, duration_s: float | None) -> dict:
    """Every rule's outcome for the chosen platforms, and the video's verdict."""
    platforms = answers.get("platforms") or list(cfg["platforms"])
    results = record.get("results", {})
    facts = Facts(answers, results, duration_s)
    items = []
    for r in cfg["rules"]:
        if r["platform"] != "all" and r["platform"] not in platforms:
            continue
        status, why = JUDGES[r["id"]](facts)
        items.append({**r, "status": status, "why": why})
    count = {s: sum(1 for i in items if i["status"] == s) for s in SEVERITY}
    open_items = [i for i in items if i["status"] == "unknown" and not i["optional"]]
    tools = [k for k in cfg["required"] if k.split(".")[0] in platforms]
    recorded = [k for k in tools if k in results]
    if count["block"]:
        verdict = "fix"
    elif not open_items:
        verdict = "ok"
    elif not recorded and not answers.get("voices") and not answers.get("footage"):
        verdict = "none"
    else:
        verdict = "partial"
    return {
        "platforms": platforms,
        "items": items,
        "count": count,
        "verdict": verdict,
        "missing_tools": [k for k in tools if k not in results],
        "results": results,
        "answers": answers,
    }


def summary(rep: dict) -> dict:
    c = rep["count"]
    return {"verdict": rep["verdict"], "block": c["block"], "todo": c["todo"],
            "reduced": c["reduced"], "unknown": c["unknown"],
            "missing_tools": rep["missing_tools"]}  # fmt: skip


VERDICT_TEXT = {"ok": "ổn", "fix": "phải xử lý", "partial": "kiểm dở", "none": "chưa kiểm"}
MARK = {"block": "✗", "todo": "!", "reduced": "~", "unknown": "?", "ok": "✓", "na": "-"}


def text(rep: dict, cfg: dict) -> str:
    """The report for a terminal or a chat."""
    lines = [f"verdict: {rep['verdict']} ({VERDICT_TEXT[rep['verdict']]})"]
    if rep["missing_tools"]:
        lines.append("platform checks still to record: " + ", ".join(rep["missing_tools"]))
    for p in [*rep["platforms"], "all"]:
        items = [i for i in rep["items"] if i["platform"] == p]
        if not items:
            continue
        lines.append(f"\n{cfg['platforms'][p]['name'] if p != 'all' else 'All platforms'}")
        for i in items:
            lines.append(f"  {MARK[i['status']]} {i['id']:<15} {i['status']:<8} {i['why']}")
    return "\n".join(lines)
