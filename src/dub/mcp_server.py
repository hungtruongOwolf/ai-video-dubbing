"""The MCP server (stdio): Claude Code, Claude Desktop or any MCP client dubs videos with tools.

    uv run --directory <repo> dub mcp

Each tool runs the `dub` CLI of this checkout as a subprocess (the stdio transport owns this
process's stdout: nothing the pipeline prints may reach it) or reads its files. A dub takes
minutes to an hour, so `dub_start` launches it in the background (dub.runs) and the client
follows it with `dub_progress`. The pod is the user's own Runpod account and the translation
their own Claude plan: the instructions ask the client to confirm the price first.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from dub import runs

WAIT_POLL_S = 15  # dub_progress(wait_minutes): how often the log is read again

INSTRUCTIONS = """\
Dubs videos into another language (mostly Chinese dramas into Vietnamese) with the
ai-video-dubbing pipeline, on a GPU pod rented on the user's Runpod account (about $0.6-0.9/h;
a 40-minute video takes ~25 min). Once the dubbed video is written, its audio is deleted from
the pod (the translation stays): a re-render after corrections redoes the voices (~15-20 min),
unless dub_start(keep_on_pod=True) kept it (then 5-12 min). Rules:
- Before dub_start, tell the user the price and how long, and get their yes.
- Follow a dub with dub_progress(run_id, wait_minutes=5..10): the call returns when it ends.
- When it is done: give the video and subtitle paths and the review lines (job_report), then
  call pod_down and say what the day cost.
- A user correcting translated lines: find each line (find_lines), understand the rule behind
  the correction, record it with lesson_add (the reason as a general rule), then re-render
  with dub_start (only the changed lines are redone).
- Problems with the machine or the account: setup_check says what is missing and the fix.
"""


def repo_root() -> Path:
    """The checkout this server runs from (src/dub/mcp_server.py -> the repository)."""
    return Path(__file__).resolve().parents[2]


def workspace() -> Path:
    return repo_root() / "dub-workspace"


def cli(*args: str, timeout: float = 900) -> tuple[int, str]:
    """`dub ARGS` in this checkout, its output captured (never this process's stdout)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-c", "from dub.cli import main; raise SystemExit(main())", *args]
    try:
        p = subprocess.run(cmd, cwd=repo_root(), env=env, capture_output=True, text=True,  # noqa: S603
                           encoding="utf-8", errors="replace", timeout=timeout,
                           stdin=subprocess.DEVNULL,
                           # no console window when the caller has none (Claude Desktop)
                           creationflags=0x08000000 if os.name == "nt" else 0)  # fmt: skip
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s"
    out = (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    return p.returncode, out[-6000:]


def job_dir(job: str) -> Path:
    """A job folder from its name (dub-workspace/jobs/<name>) or its path."""
    p = Path(job)
    if not p.is_absolute():
        if not re.fullmatch(r"[\w.\-]+", job):
            raise ValueError(f"not a job name: {job!r}")
        p = workspace() / "jobs" / job
    if not (p / "units.json").exists():
        raise ValueError(f"no job at {p}")
    return p


def find_in_job(job: str, text: str, limit: int = 8) -> list[dict[str, Any]]:
    """Dubbed lines whose dub text or source text contains `text` (case-insensitive)."""
    rows = json.loads((job_dir(job) / "units.json").read_text(encoding="utf-8"))
    q = text.casefold().strip()
    out = []
    for r in rows:
        u, p, tr = r["unit"], r.get("placement") or {}, r.get("translation") or {}
        hay = " ".join([u.get("text", ""), p.get("text", ""), tr.get("target", "")]).casefold()
        if q and q in hay:
            out.append({
                "unit_id": u["id"], "time_s": round(u["start_ms"] / 1000, 1),
                "speaker": u.get("speaker"), "source": u.get("text"), "dubbed": p.get("text"),
                "listener": tr.get("listener"), "self_term": tr.get("self_term"),
                "other_term": tr.get("other_term"),
            })  # fmt: skip
            if len(out) >= limit:
                break
    return out


def build() -> Any:
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    read = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    server = MCPServer("ai-dubbing", instructions=INSTRUCTIONS)

    @server.tool(annotations=read)
    def setup_check() -> str:
        """Check this machine and the Runpod account (tools, API key, volume, Claude secret);
        each missing item comes with its fix."""
        return cli("setup", timeout=120)[1]

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
    def status() -> dict:
        """The GPU pod (running or not, its price so far), its workers, and the dubs started
        here recently with their state."""
        code, text = cli("status", timeout=120)
        recent = [{k: p.get(k) for k in ("id", "video", "to", "state", "stage", "minutes")}
                  for p in map(runs.progress, runs.recent(workspace()))]  # fmt: skip
        return {"pod": text, "recent_dubs": recent}

    @server.tool(annotations=ToolAnnotations(destructive_hint=False, open_world_hint=True))
    def dub_start(video: str, to: str = "vi", out_dir: str | None = None,
                  profile: str = "final", keep_on_pod: bool = False,
                  series: str | None = None) -> dict:  # fmt: skip
        """Start dubbing a video (a file path or a link) into `to` (vi, en, ...; several:
        "vi,en") on the rented GPU pod. COSTS MONEY (~$0.6-0.9/h): confirm with the user first.
        Returns a run id at once; follow it with dub_progress. out_dir: where the dubbed video
        goes (default: next to the source). The video's audio is deleted from the pod once the
        dubbed video is written (its translation stays); keep_on_pod=True keeps it for a quick
        re-render (corrections expected soon). series: the name of the series this video is an
        episode of, when the user wants its actors' voices made once and reused (off unless
        the user asks)."""
        if not re.match(r"https?://", video) and not Path(video).expanduser().exists():
            raise ValueError(f"no such file: {video}")
        run = runs.start(
            workspace(),
            repo_root(),
            video,
            to,
            profile,
            out_dir,
            keep_on_pod=keep_on_pod,
            series=series,
        )
        return {"run_id": run.id, "log": run.log, "next": "dub_progress(run_id) in a few minutes"}

    @server.tool(annotations=read)
    async def dub_progress(run_id: str | None = None, wait_minutes: float = 0) -> dict:
        """State of a dub started with dub_start (the latest if no id): the pipeline stage and
        its last log lines; when done, the video, subtitles, measures and review lines.
        wait_minutes (0-10): hold this call until the dub ends or that much time passed, one
        call instead of many (use 5-10 while it runs)."""
        recent = runs.recent(workspace(), 1)
        run = runs.load(workspace(), run_id) if run_id else (recent[0] if recent else None)
        if run is None:
            return {"state": "none", "note": "no dub started from here yet"}
        deadline = time.monotonic() + max(0.0, min(10.0, wait_minutes)) * 60
        p = runs.progress(run)
        while p["state"] == "running" and time.monotonic() < deadline:
            await asyncio.sleep(min(WAIT_POLL_S, max(0.1, deadline - time.monotonic())))
            p = runs.progress(run)
        if p["state"] == "done" and p.get("job_dir"):
            p["report"] = runs.job_summary(Path(p["job_dir"]))
        return p

    @server.tool(annotations=read)
    def job_report(job: str) -> dict:
        """Measures and the lines worth a listen of a finished dub. job: the job folder's name
        (dub-workspace/jobs/<name>, printed by dub_progress) or its path."""
        return runs.job_summary(job_dir(job))

    @server.tool(annotations=read)
    def find_lines(job: str, text: str, limit: int = 8) -> list:
        """Find dubbed lines of a job by a piece of their dubbed or source text: unit id, time,
        speaker, source, dubbed wording, who speaks to whom. Use before lesson_add."""
        return find_in_job(job, text, limit)

    @server.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=True))
    def lesson_add(video: str, src_text: str, bad: str, good: str, why: str,
                   src_lang: str = "zh", tgt_lang: str = "vi", unit_id: str | None = None,
                   scene: str | None = None) -> str:  # fmt: skip
        """Record a reviewer's correction of a translated line so later translations of this
        language pair follow it. why: the rule behind it, stated so it holds beyond this line.
        Never invent a correction the user did not make."""
        args = ["lessons", "add", video, "--from", src_lang, "--to", tgt_lang,
                "--src-text", src_text, "--bad", bad, "--good", good, "--why", why]  # fmt: skip
        if unit_id:
            args += ["--unit", unit_id]
        if scene:
            args += ["--scene", scene]
        return cli(*args, timeout=60)[1]

    @server.tool(annotations=read)
    def check_report(video: str) -> str:
        """The checklist before posting a video (configs/publish_checks.yaml): each rule's
        outcome per platform, what the platforms' own checks said so far, the verdict."""
        return cli("check", video, timeout=60)[1]

    @server.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=True))
    def check_record(video: str, platform: str, field: str, value: str, file: str = "orig",
                     account: str | None = None, evidence: str | None = None) -> str:  # fmt: skip
        """Record what a platform's own check said about a video, read on a secondary
        account: youtube.copyright (clean, claim_monetized, claim_blocked_some,
        claim_blocked_all), youtube.ads (clean, limited), facebook.copyright (clean, match),
        instagram.copyright (clean, match, muted, removed), tiktok.music (clean, issue),
        tiktok.fyf (clean, not_eligible). file: orig or dub; evidence: the platform's words.
        Record only what the platform showed."""
        args = ["check", video, "--set", f"{platform}.{field}={value}", "--file", file]
        if account:
            args += ["--account", account]
        if evidence:
            args += ["--evidence", evidence]
        return cli(*args, timeout=60)[1]

    @server.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=True))
    def check_answer(video: str, answers: dict) -> str:
        """Record the uploader's answers for the video's folder: voices (own, others), footage
        (own, licensed, others), music (none_or_own, licensed, free_library, unknown),
        promotional (no, yes), tiktok_account (personal, business), youtube_format (long,
        short). Only answers the user gave."""
        args = ["check", video]
        for k, v in answers.items():
            args += ["--answer", f"{k}={v}"]
        return cli(*args, timeout=60)[1]

    @server.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    def pod_down() -> str:
        """Terminate the GPU pod (the network volume and its cache stay) and report today's
        spend. Call it when the dubs are done."""
        return "\n".join(cli(c, timeout=180)[1] for c in ("down", "billing"))

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
    def billing(days: int = 1) -> str:
        """Runpod spend per day over the last `days` days (pods, storage)."""
        return cli("billing", "--days", str(max(1, min(31, days))), timeout=60)[1]

    return server


def serve() -> None:
    build().run("stdio")


DESKTOP_KEY = "ai-dubbing"


def desktop_config_path() -> Path:
    if sys.platform == "win32":
        # the Microsoft Store / MSIX build keeps its AppData inside its package folder: the
        # owner's laptop had no %APPDATA%\Claude at all, and its config was here
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        for pkg in sorted(local.glob("Packages/Claude_*")):
            roaming = pkg / "LocalCache" / "Roaming" / "Claude"
            if roaming.is_dir():
                return roaming / "claude_desktop_config.json"
        return Path(os.environ["APPDATA"]) / "Claude" / "claude_desktop_config.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Claude" / (
            "claude_desktop_config.json")  # fmt: skip
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def desktop_entry(uv: str, repo: Path) -> dict:
    return {"command": uv, "args": ["run", "--directory", str(repo), "dub", "mcp"]}


def install_desktop(path: Path, uv: str, repo: Path) -> Path:
    """Add (or update) this server in Claude Desktop's config, keeping everything else."""
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cfg.setdefault("mcpServers", {})[DESKTOP_KEY] = desktop_entry(uv, repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.with_suffix(".json.bak").write_text(path.read_text(encoding="utf-8"), "utf-8")
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
