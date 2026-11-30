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
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
