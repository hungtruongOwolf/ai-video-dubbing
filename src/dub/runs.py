"""Dubs started in the background and followed by polling (for the MCP server, src/dub/mcp.py).

A 40-minute video takes ~25 minutes from the command to the dub, longer than an MCP client
keeps a tool call open, so `start` launches `dub run ...` as a detached process that outlives
its caller and writes everything to a log; `progress` reads that log: the stage the pipeline
printed last, and at the end the video, the subtitles, the job folder and the exit code.

    dub-workspace/runs/<id>.json   what was asked, the pid, the log
    dub-workspace/runs/<id>.log    the run's output, `[exit] N` as its last line
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

EXIT = re.compile(r"^\[exit\] (-?\d+)\s*$")
STAGE = re.compile(r"\[(\d+)/(\d+)\]\s*(.*)$")
RESULT = re.compile(r"^(video|subtitles|report|review):\s+(.+?)\s*$")


@dataclass
class Run:
    id: str
    video: str
    to: str
    args: list[str]
    log: str
    started: float = field(default_factory=time.time)
    pid: int | None = None
    videos: list[str] = field(default_factory=list)  # all of them, for `dub run A B`

    def all_videos(self) -> list[str]:
        return self.videos or [self.video]

    def save(self, runs_dir: Path) -> None:
        runs_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), ensure_ascii=False, indent=1)
        (runs_dir / f"{self.id}.json").write_text(text, encoding="utf-8")


def runs_dir(ws_root: Path) -> Path:
    return Path(ws_root) / "runs"


def run_args(video: str | list[str], to: str, profile: str, out_dir: str | None, remote: bool,
             keep_on_pod: bool = False, series: str | None = None) -> list[str]:  # fmt: skip
    videos = [video] if isinstance(video, str) else list(video)
    args = ["run", *videos, "--to", to, "--profile", profile]
    if remote:
        args.append("--remote")
    if out_dir:
        args += ["--out-dir", out_dir]
    if keep_on_pod:
        args.append("--keep-on-pod")
    if series:
        args += ["--series", series]
    return args


def start(ws_root: Path, repo_root: Path, video: str | list[str], to: str = "vi",
          profile: str = "final", out_dir: str | None = None, remote: bool = True,
          keep_on_pod: bool = False, series: str | None = None) -> Run:  # fmt: skip
    """Launch `dub run` detached (it survives the MCP server and the client closing). Several
    videos run as one `dub run A B` (they share the pod: one is analysed while another is
    translated or voiced)."""
    d = runs_dir(ws_root)
    d.mkdir(parents=True, exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S")
    log = d / f"{rid}.log"
    args = run_args(video, to, profile, out_dir, remote, keep_on_pod, series)
    videos = [video] if isinstance(video, str) else list(video)
    run = Run(id=rid, video=videos[0], to=to, args=args, log=str(log),
              videos=videos if len(videos) > 1 else [])  # fmt: skip
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "dub.runs", str(log), *run.args]
    kw: dict = {"cwd": str(repo_root), "env": env, "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}  # fmt: skip
    if os.name == "nt":
        # its own process group, so closing the client does not kill it; a console of its own
        # without a window (not DETACHED_PROCESS: then each ffmpeg it starts would open one)
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    run.pid = subprocess.Popen(cmd, **kw).pid  # noqa: S603 - our own CLI, arguments as a list
    run.save(d)
    return run


def load(ws_root: Path, run_id: str) -> Run:
    p = runs_dir(ws_root) / f"{run_id}.json"
    if not re.fullmatch(r"[0-9-]+", run_id) or not p.exists():
        raise KeyError(f"no run {run_id!r}")
    return Run(**json.loads(p.read_text(encoding="utf-8")))


def recent(ws_root: Path, n: int | None = 5) -> list[Run]:
    """The latest `n` runs (all with None), newest first."""
    d = runs_dir(ws_root)
    files = sorted(d.glob("*.json"), reverse=True)[:n] if d.exists() else []
    return [Run(**json.loads(f.read_text(encoding="utf-8"))) for f in files]


def alive(run: Run) -> bool:
    """Is the run's process still there? A run killed with its window (or the laptop shut
    down) never writes `[exit]`; and Windows reuses process ids soon, so a process that
    started well after the run is another program."""
    if not run.pid:
        return False
    if os.name == "nt":
        return _alive_nt(run.pid, run.started)
    try:
        os.kill(run.pid, 0)  # signal 0 only asks (on Windows os.kill would terminate it)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _alive_nt(pid: int, started: float) -> bool:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return False
        t = [wintypes.FILETIME() for _ in range(4)]
        if not k32.GetProcessTimes(h, *(ctypes.byref(x) for x in t)):
            return True
        created = ((t[0].dwHighDateTime << 32) | t[0].dwLowDateTime) / 1e7 - 11644473600
        return created <= started + 60
    finally:
        k32.CloseHandle(h)


def _lines(run: Run) -> list[str]:
    p = Path(run.log)
    return p.read_text(encoding="utf-8", errors="replace").splitlines() if p.exists() else []


def per_video(run: Run) -> dict[str, dict]:
    """Each video of the run: the step it reached and its error. With several videos the CLI
    starts each of their lines with `[<the file name, 24 characters>] `."""
    videos = run.all_videos()
    out: dict[str, dict] = {v: {"stage": None, "step": None, "steps": None, "error": None}
                            for v in videos}  # fmt: skip
    tags = {Path(v).stem[:24]: v for v in videos}
    for ln in _lines(run):
        if len(videos) == 1:
            v, body = videos[0], ln
        else:
            m = re.match(r"^\[([^\]]+)\] (.*)$", ln)
            if not m or m.group(1) not in tags:
                continue
            v, body = tags[m.group(1)], m.group(2)
        if m := STAGE.search(body):
            out[v].update(stage=m.group(3).strip(), step=int(m.group(1)), steps=int(m.group(2)))
        if body.startswith("error:"):
            out[v]["error"] = body[len("error:") :].strip()
    return out


def progress(run: Run, tail: int = 15) -> dict:
    """running | done | failed | stopped (its process gone without an exit code), the last
    stage line, the last lines, and the results."""
    lines = _lines(run)
    out: dict = {"id": run.id, "video": run.video, "to": run.to, "state": "running",
                 "minutes": round((time.time() - run.started) / 60, 1)}  # fmt: skip
    stage = None
    results: dict[str, list[str]] = {}
    key = None
    for ln in lines:
        if m := STAGE.search(ln):
            stage = f"{m.group(1)}/{m.group(2)} {m.group(3).strip()}"
        if m := RESULT.match(ln):
            key = m.group(1)
            results.setdefault(key, []).append(m.group(2))
        elif key == "subtitles" and ln.startswith(" " * 6) and ln.strip():
            results[key].append(ln.strip())
        else:
            key = None
        if m := EXIT.match(ln):
            out["exit"] = int(m.group(1))
            out["state"] = "done" if out["exit"] == 0 else "failed"
    if out["state"] == "running" and run.pid and not alive(run):
        out["state"] = "stopped"
    out["stage"] = stage
    out["last_lines"] = [ln[-240:] for ln in lines[-tail:]]
    if results.get("video"):
        out["video_file"] = results["video"][0]
    if results.get("subtitles"):
        out["subtitles"] = results["subtitles"]
    if results.get("report"):
        out["job_dir"] = str(Path(results["report"][0]).parent)
    return out


def job_summary(job_dir: Path, risks: int = 15) -> dict:
    """The measures a reviewer looks at first and the lines worth a listen (report.md)."""
    job_dir = Path(job_dir)
    m = json.loads((job_dir / "metrics.json").read_text(encoding="utf-8"))
    keys = ("qa_passed", "units_voiced", "cut_off", "tempo_over_1_1", "overflow",
            "backcheck_cer_p95", "voice_sim_ratio_p50", "onset_err_ms_p95")  # fmt: skip
    out: dict = {"job_dir": str(job_dir), "metrics": {k: m[k] for k in keys if k in m}}
    report = job_dir / "report.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        sec = text.split("## Residual risks", 1)[-1].split("\n## ", 1)[0]
        rows = [ln[2:].strip() for ln in sec.splitlines()  # the lines, not the call counts
                if re.match(r"-\s+[\d.]+ s `", ln) or ln.startswith("- ... ")]  # fmt: skip
        head = [ln.strip() for ln in sec.splitlines() if ln.startswith("Residual risks")]
        out["review"] = {"summary": head[0] if head else "", "lines": rows[:risks]}
    return out


def _main(argv: list[str]) -> int:
    """`python -m dub.runs LOG ARGS...`: dub.cli.main(ARGS) with its output in LOG."""
    log_path, args = argv[0], argv[1:]
    with open(log_path, "a", encoding="utf-8", buffering=1) as f:
        sys.stdout = sys.stderr = f
        code = 1
        try:
            from dub.cli import main

            code = main(args) or 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        except Exception as e:  # noqa: BLE001 - written to the log for the poller
            print(f"error: {type(e).__name__}: {e}", flush=True)
        print(f"[exit] {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
