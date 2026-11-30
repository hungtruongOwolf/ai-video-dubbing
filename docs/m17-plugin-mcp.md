# M17: dub from any chat - the MCP server and the Claude Code plugin

The owner asked (2026-11-30) whether the pipeline could be a skill of its own for Claude or
ChatGPT, and an MCP server. Done: an MCP server in the repository and a Claude Code plugin
that carries it with a `dub` skill. Usage is in the README ("From Claude Code anywhere, or
Claude Desktop").

## Design

- **The CLI stays the engine.** Each tool runs `dub ...` of the checkout in a subprocess
  (`dub.mcp_server.cli`): the stdio transport owns the server's stdout, and the pipeline
  prints freely. The server needs the checkout (configs, cache, `pod.local.yaml`), never a copy.
- **Long work is start + poll.** A dub takes 5-60 minutes; `dub_start` launches it detached
  (`dub.runs`, its own process group: it survives the client closing) and returns a run id;
  `dub_progress` reads its log (the `[k/7]` stage, then the video, subtitles and job folder the
  CLI prints, and `[exit] N`). Small results: no tool returns more than a few KB.
- **Nine tools**, the instructions say the rules a chat must keep (price and a yes before
  `dub_start`, `pod_down` at the end, no invented corrections): `setup_check`, `status`,
  `dub_start`, `dub_progress`, `job_report`, `find_lines`, `lesson_add`, `pod_down`, `billing`.
  Annotations mark the read-only ones.
- **The plugin** (`claude-plugin/`, listed by `.claude-plugin/marketplace.json`): installed from
  GitHub, Claude Code copies only that folder to its cache, so its `.mcp.json` starts
  `launch.py` (standard library), which finds the checkout: `$DUB_HOME`, then the path saved by
  `dub mcp --register`, then the folder above the plugin.
- **Claude Desktop**: `dub mcp --install-desktop` merges the entry into its config (a `.bak`
  copy kept). Any client: `dub mcp --print-config`.
- **mcp 2.x** (`mcp.server.MCPServer`; FastMCP is gone in 2.x, client results are snake_case).
  A default dependency group, laptop only: the pod never installs it.

## Checked

- `tools/mcp_smoke.py`: a stdio client lists the 9 tools and calls the read-only ones, directly
  and through the plugin's launcher: all ok (setup, status, billing, a job's report, a line).
- A detached run on a missing file: `failed`, exit 2, its error in the last lines.
- `claude plugin validate`: passes (warning: no author). Installed for the owner from GitHub
  (`/plugin marketplace add hungtruongOwolf/ai-video-dubbing`): `claude mcp list` shows
  `plugin:ai-dubbing:ai-dubbing ... Connected`. A local-path marketplace was refused by Claude
  Code for this checkout's path ("couldn't be checked").
- A fresh `claude -p` in another folder used `status`, `billing` and `find_lines` and answered
  correctly (pod off, the day's spend, the line's source and wording).
- A whole dub through the plugin's server (`tools/mcp_smoke.py --plugin --dub`, the 2-minute
  cartoon excerpt): `dub_start` returned at once; the first try failed because no GPU of the
  list was in stock in EU-RO-1 (fixed: `dub up` now tries the list again every 60 s for up to
  15 min, nothing billed while waiting); the second got a pod in the first round, one
  `dub_progress(wait_minutes=10)` call returned `done` after 2.3 min with the video, the
  subtitles, the measures and the one line worth a listen; `pod_down` terminated the pod.
  (The review list also carried the report's call counts: fixed.)

## Not done

- **ChatGPT**: it reaches MCP servers only over the internet. This server would need HTTPS and
  authentication (its tools rent GPUs on the owner's account) and an upload path for videos.
- **Claude Desktop** is not installed on the owner's laptop: `--install-desktop` is covered by a
  unit test (the merge), not by a session.
- A model in a chat deciding on its own to start a paid dub: not run unattended (a headless
  session told "the user agreed" was refused by the harness, rightly). The owner's first dub
  from a chat is that test.
