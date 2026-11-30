"""Talk to the MCP server the way a client does: start it on stdio, list its tools, call the
read-only ones. No GPU, no money (status and billing read the Runpod API).

    uv run python tools/mcp_smoke.py [--job JOB_NAME] [--find TEXT] [--plugin]

By default it starts `uv run --directory <repo> dub mcp`, the command Claude Desktop uses;
--plugin starts it the way the Claude Code plugin does.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def text_of(res) -> str:
    if getattr(res, "structured_content", None):
        return json.dumps(res.structured_content, ensure_ascii=False)[:600]
    return " ".join(getattr(c, "text", "") for c in res.content)[:600]


async def main() -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default=None)
    ap.add_argument("--find", default=None)
    ap.add_argument(
        "--dub", default=None, help="also dub this video end to end (rents a GPU pod: costs money)"
    )
    ap.add_argument("--to", default="vi")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plugin", action="store_true",
                    help="through the plugin's launcher (claude-plugin/launch.py)")  # fmt: skip
    a = ap.parse_args()
    uv = shutil.which("uv") or "uv"
    cmd = [uv, "run", "--directory", str(ROOT), "dub", "mcp"]
    if a.plugin:
        cmd = [uv, "run", "--no-project", "--quiet", str(ROOT / "claude-plugin" / "launch.py")]
    params = StdioServerParameters(command=cmd[0], args=cmd[1:])
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        init = await s.initialize()
        print("server:", init.server_info.name, "| instructions:", len(init.instructions or ""),
              "chars")  # fmt: skip
        tools = (await s.list_tools()).tools
        print("tools:", ", ".join(t.name for t in tools))
        calls = [("setup_check", {}), ("status", {}), ("dub_progress", {}), ("billing", {})]
        if a.job:
            calls.append(("job_report", {"job": a.job}))
            if a.find:
                calls.append(("find_lines", {"job": a.job, "text": a.find, "limit": 2}))
        bad = 0
        for name, args in calls:
            res = await s.call_tool(name, args)
            bad += bool(res.is_error)
            print(f"\n== {name} {'ERROR' if res.is_error else 'ok'}\n{text_of(res)}")
        if a.dub:
            bad += await dub(s, a.dub, a.to, a.out_dir)
    return 1 if bad else 0


async def dub(s, video: str, to: str, out_dir: str | None) -> int:
    """dub_start, then dub_progress(wait_minutes=10) until it ends, job_report, pod_down."""
    res = await s.call_tool("dub_start", {"video": video, "to": to, "out_dir": out_dir})
    if res.is_error:
        print("dub_start ERROR", text_of(res))
        return 1
    run_id = json.loads(res.content[0].text)["run_id"]
    print(f"\n== dub_start ok: run {run_id}", flush=True)
    while True:
        res = await s.call_tool("dub_progress", {"run_id": run_id, "wait_minutes": 10})
        p = json.loads(res.content[0].text)
        print(f"   {p['minutes']} min: {p['state']} | {p.get('stage')}", flush=True)
        if p["state"] != "running":
            break
    keys = ("state", "exit", "video_file", "subtitles", "job_dir")
    print(json.dumps({k: p.get(k) for k in keys}, ensure_ascii=False, indent=1))
    if p.get("report"):
        print(json.dumps(p["report"], ensure_ascii=False, indent=1)[:1500])
    else:
        print("\n".join(p["last_lines"][-8:]))
    res = await s.call_tool("pod_down", {})
    print("\n== pod_down", "ERROR" if res.is_error else "ok", "\n" + text_of(res))
    return 0 if p["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
