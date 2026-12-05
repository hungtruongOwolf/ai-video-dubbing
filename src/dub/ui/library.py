"""The video folders as the page shows them: each video, and what became of it.

A video is *done* when its dub sits where `dub run` writes it by default
(`<folder>/<name>.dub/<name>.<lang>.<ext>`), *queued* while it waits in the page's queue,
*running* while a dub of it is alive (dub.runs), and *failed* or *stopped* when its last dub
ended without the video. Nothing here is stored per video: the folders and the runs' logs are
the record, so a dub started from Claude (MCP) or the terminal shows up too.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from dub import runs

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".ts"}
SKIP_DIRS = {"__pycache__", "node_modules", "$RECYCLE.BIN", "System Volume Information"}
MAX_DEPTH = 4

# Two videos per `dub run`: two videos on one pod took 323 s against 379 s one after the other
# (docs/roadmap.md). More at once is not measured, and the laptop reads each video's burned-in
# subtitles while they run.
BATCH = 2

# The estimate the page shows before a dub (docs/m19-speed.md): a pod boots in 219-274 s with
# the weights on the volume; the fresh 38-minute drama took 476 s on an RTX PRO 4500 ($0.72/h),
# the GPU pod.local.yaml tries first, an RTX 4090 the next one ($0.89/h).
BOOT_S = 250
DUB_S_PER_VIDEO_S = 476 / (38 * 60)
PRICE_PER_H = (0.72, 0.89)

NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # ffmpeg without a console window popping up


def norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def video_id(path: str | Path) -> str:
    return hashlib.sha1(norm(path).encode("utf-8")).hexdigest()[:12]


def outputs(video: Path, to: str) -> list[Path]:
    """The dubbed video `dub run` writes by default (runner.finish), whatever its container."""
    d = video.parent / f"{video.stem}.dub"
    return [d / f"{video.stem}.{to}{ext}" for ext in sorted(VIDEO_EXT) if
            (d / f"{video.stem}.{to}{ext}").is_file()]  # fmt: skip


def skip_dir(name: str) -> bool:
    # <name>.dub holds a video's dub; <name>.dub-<tag> the copies kept from experiments
    return name.startswith(".") or name in SKIP_DIRS or name.endswith(".dub") or ".dub-" in name


@dataclass
class Video:
    id: str
    path: str
    name: str
    root: str
    folder: str  # relative to its root, "" for the root itself
    size_mb: float
    mtime: float
    duration_s: float | None = None
    status: str = "new"  # new | queued | running | done | failed | stopped
    output: str = ""
    done_at: float | None = None
    run_id: str = ""
    stage: str = ""
    step: int | None = None
    steps: int | None = None
    error: str = ""


def scan(roots: list[str], empty: list[tuple[str, str]] | None = None) -> list[Video]:
    """Every video under the roots (MAX_DEPTH folders down), dub outputs left out. `empty`
    collects the folders with nothing in them yet (root, folder): somewhere to drop videos."""
    seen: set[str] = set()
    found: list[Video] = []
    for root in roots:
        r = Path(root)
        if not r.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(r):
            depth = len(Path(dirpath).relative_to(r).parts)
            dirnames[:] = [] if depth >= MAX_DEPTH else sorted(
                d for d in dirnames if not skip_dir(d))  # fmt: skip
            if empty is not None and not filenames and not dirnames:
                rel = Path(dirpath).relative_to(r).as_posix()
                empty.append((str(r), "" if rel == "." else rel))
            for f in sorted(filenames, key=str.casefold):
                p = Path(dirpath) / f
                if p.suffix.lower() not in VIDEO_EXT:
                    continue
                vid = video_id(p)
                if vid in seen:  # a root inside another root
                    continue
                seen.add(vid)
                try:
                    st = p.stat()
                except OSError:
                    continue
                rel = Path(dirpath).relative_to(r).as_posix()
                found.append(Video(
                    id=vid, path=str(p), name=f, root=str(r), folder="" if rel == "." else rel,
                    size_mb=round(st.st_size / 1e6, 1), mtime=st.st_mtime,
                ))  # fmt: skip
    return found


_READ: dict[str, tuple] = {}  # run id -> (log mtime and size, progress, per video)


def read_run(run: runs.Run) -> tuple[dict, dict]:
    """The run's state and each video's step; an ended run's log is read once."""
    try:
        st = os.stat(run.log)
        sig: tuple = (st.st_mtime, st.st_size)
    except OSError:
        sig = (0, 0)
    got = _READ.get(run.id)
    if got and got[0] == sig and got[1]["state"] != "running":
        return got[1], got[2]
    p, each = runs.progress(run, tail=1), runs.per_video(run)
    _READ[run.id] = (sig, p, each)
    return p, each


def last_runs(ws: Path, to: str) -> dict[str, dict]:
    """For each video (by norm path): its latest dub into `to`, alive or how it ended."""
    out: dict[str, dict] = {}
    for run in sorted(runs.recent(ws, None), key=lambda r: (r.started, r.id)):
        if to not in [t.strip() for t in run.to.split(",")]:
            continue
        p, each = read_run(run)
        for v in run.all_videos():
            out[norm(v)] = {"run": run, "state": p["state"], "exit": p.get("exit"), **each[v]}
    return out


def mark(videos: list[Video], ws: Path, to: str, queue: list[dict]) -> None:
    """Set each video's status for the target language `to`."""
    queued = {norm(q["video"]) for q in queue if q["to"] == to}
    latest = last_runs(ws, to)
    for v in videos:
        key = norm(v.path)
        outs = outputs(Path(v.path), to)
        out_mtime = outs[0].stat().st_mtime if outs else None
        r = latest.get(key)
        if r and r["state"] == "running" and not (out_mtime and out_mtime >= r["run"].started):
            v.status, v.run_id = "running", r["run"].id
            v.stage, v.step, v.steps = r["stage"] or "", r["step"], r["steps"]
        elif outs:
            v.status, v.output, v.done_at = "done", str(outs[0]), out_mtime
        elif key in queued:
            v.status = "queued"
        elif r and r["state"] in ("failed", "stopped", "done"):  # done: ended, but no video
            v.status = "stopped" if r["state"] == "stopped" else "failed"
            v.run_id, v.stage = r["run"].id, r["stage"] or ""
            v.step, v.steps = r["step"], r["steps"]
            v.error = r["error"] or ("" if r["state"] == "stopped" else f"exit {r['exit']}")


def next_batch(queue: list[dict], n: int = BATCH) -> list[dict]:
    """The first queued videos that can go in one `dub run`: one target language, and file
    names that differ in their first 24 characters (how the log tells their lines apart)."""
    if not queue:
        return []
    to, batch, tags = queue[0]["to"], [], set()
    for q in queue:
        tag = Path(q["video"]).stem[:24]
        if q["to"] != to or tag in tags:
            continue
        batch.append(q)
        tags.add(tag)
        if len(batch) >= n:
            break
    return batch


BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def clean_name(name: str) -> str:
    """A file or folder name safe on Windows, or ValueError."""
    n = BAD_NAME.sub("_", name).strip().rstrip(".")
    if not n or n.startswith(".") or n.upper().split(".")[0] in WIN_RESERVED or len(n) > 150:
        raise ValueError(f"not a usable name: {name!r}")
    return n


WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}  # fmt: skip


def inside(root: str, folder: str) -> Path:
    """root/folder, refusing a folder that climbs out of the root or into a dub's output."""
    base = Path(root).resolve()
    parts = [x for x in folder.replace("\\", "/").split("/") if x not in ("", ".")]
    if any(x == ".." or skip_dir(x) for x in parts):
        raise ValueError(f"not a library folder: {folder!r}")
    d = base.joinpath(*parts).resolve()
    if d != base and base not in d.parents:
        raise ValueError(f"not a library folder: {folder!r}")
    return d


def free_name(folder: Path, name: str) -> Path:
    """folder/name, or folder/"name (2)" and on when that file exists."""
    p, k = folder / name, 2
    while p.exists() or p.with_name(p.name + ".part").exists():
        p, k = folder / f"{Path(name).stem} ({k}){Path(name).suffix}", k + 1
    return p


def estimate(durations_s: list[float]) -> dict:
    """Minutes on the pod and its price range for dubbing videos this long (one pod boot)."""
    s = BOOT_S + DUB_S_PER_VIDEO_S * sum(durations_s)
    lo, hi = (round(s / 3600 * p, 2) for p in PRICE_PER_H)
    return {"minutes": round(s / 60), "usd": [lo, hi], "per_h": list(PRICE_PER_H)}


# ---------------------------------------------------------------- probing (ffprobe, ffmpeg)


class Probe:
    """Durations and thumbnails, made once per file version and kept in <ws>/ui/."""

    def __init__(self, ui_dir: Path):
        self.dir = ui_dir
        self.thumbs = ui_dir / "thumbs"
        self.path = ui_dir / "probe.json"
        try:
            self.cache: dict = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.cache = {}

    @staticmethod
    def key(v: Video) -> str:
        return f"{v.id}-{int(v.mtime)}-{int(v.size_mb * 10)}"

    def duration(self, v: Video) -> float | None:
        return (self.cache.get(self.key(v)) or {}).get("duration_s")

    def thumb(self, v: Video) -> Path | None:
        p = self.thumbs / f"{self.key(v)}.jpg"
        return p if p.is_file() else None

    def pending(self, v: Video) -> bool:
        return self.key(v) not in self.cache

    def run(self, v: Video) -> None:
        """ffprobe the duration and grab a frame at a tenth of the video (at most 30 s in)."""
        rec: dict = {"duration_s": None}
        try:
            p = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                 "default=nw=1:nk=1", v.path],
                capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW,
            )  # fmt: skip
            rec["duration_s"] = round(float(p.stdout.strip().splitlines()[0]), 1)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
        self.thumbs.mkdir(parents=True, exist_ok=True)
        out = self.thumbs / f"{self.key(v)}.jpg"
        at = min(30.0, (rec["duration_s"] or 10) / 10)
        for t in (at, 0.0):
            try:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", v.path,
                     "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "5", str(out)],
                    capture_output=True, timeout=60, creationflags=NO_WINDOW,
                )  # fmt: skip
            except (OSError, subprocess.TimeoutExpired):
                break
            if out.is_file():
                break
        self.cache[self.key(v)] = rec
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache), encoding="utf-8")
        os.replace(tmp, self.path)


def as_dict(v: Video, probe: Probe) -> dict:
    d = asdict(v)
    d["duration_s"] = probe.duration(v)
    d["thumb"] = probe.thumb(v) is not None
    d["has_subs"] = bool(v.output) and Path(v.output).with_suffix(".srt").is_file()
    return d
