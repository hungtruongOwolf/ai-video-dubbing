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

    def save(self, runs_dir: Path) -> None:
        runs_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), ensure_ascii=False, indent=1)
        (runs_dir / f"{self.id}.json").write_text(text, encoding="utf-8")


def runs_dir(ws_root: Path) -> Path:
    return Path(ws_root) / "runs"


def run_args(video: str, to: str, profile: str, out_dir: str | None, remote: bool,
             keep_on_pod: bool = False, series: str | None = None) -> list[str]:  # fmt: skip
    args = ["run", video, "--to", to, "--profile", profile]
    if remote:
        args.append("--remote")
    if out_dir:
        args += ["--out-dir", out_dir]
    if keep_on_pod:
        args.append("--keep-on-pod")
    if series:
        args += ["--series", series]
    return args


def start(ws_root: Path, repo_root: Path, video: str, to: str = "vi", profile: str = "final",
          out_dir: str | None = None, remote: bool = True,
          keep_on_pod: bool = False, series: str | None = None) -> Run:  # fmt: skip
    """Launch `dub run` detached (it survives the MCP server and the client closing)."""
    d = runs_dir(ws_root)
    d.mkdir(parents=True, exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S")
    log = d / f"{rid}.log"
    args = run_args(video, to, profile, out_dir, remote, keep_on_pod, series)
    run = Run(id=rid, video=video, to=to, args=args, log=str(log))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "dub.runs", str(log), *run.args]
    kw: dict = {"cwd": str(repo_root), "env": env, "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}  # fmt: skip
    if os.name == "nt":  # no console, its own process group: closing the client does not kill it
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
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


def recent(ws_root: Path, n: int = 5) -> list[Run]:
    d = runs_dir(ws_root)
    files = sorted(d.glob("*.json"), reverse=True)[:n] if d.exists() else []
    return [Run(**json.loads(f.read_text(encoding="utf-8"))) for f in files]


def progress(run: Run, tail: int = 15) -> dict:
    """running | done | failed, the last stage line, the last lines, and the results."""
    p = Path(run.log)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines() if p.exists() else []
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
