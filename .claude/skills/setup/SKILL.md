---
name: setup
description: Set up the dubbing pipeline on a new machine and a new Runpod account (their own account and Claude plan) - tools, API key, network volume, the Claude secret, the first pod boot, the eval baseline. Use when someone clones the repository for the first time or dub setup reports something missing.
---

# First-time setup

What a person needs: Windows/macOS/Linux with git, Python via uv, ffmpeg, Claude Code logged in
(translation runs `claude -p` on their Claude plan), a Runpod account with credit, and a fork or
clone of this repository they can push to (the pod checks out the pushed commit).

1. `uv sync` (its default groups: OCR of burned-in subtitles and onnxruntime for
   tools/dnsmos.py, video links, the MCP server).
2. `uv run dub setup` - checks and says what is missing, with the fix for each:
   - **RUNPOD_API_KEY**: Runpod console > Settings > API Keys; set it in the environment.
   - **Network volume**: pick a data center that has the GPUs of configs/pod.yaml in stock, tell
     the user the price (50 GB STANDARD = $3.50/month, until deleted), and with their yes:
     `uv run dub setup --create-volume --data-center <id> --size-gb 50`. It writes
     `pod.local.yaml` (git-ignored). An existing volume: put `volume_id` and `data_center` there.
   - **Claude secret**: the user runs `claude setup-token`, then
     `uv run dub setup --claude-token-stdin` and pastes it (stored as the Runpod secret
     `claude_code_oauth_token`, never on disk, never shown).
   - **Their repository**: in a fork, set `repo:` in pod.local.yaml to the fork's URL.
3. `uv run dub up` - the first boot installs the environments and downloads the model weights
   into the volume (on the owner's volume they take ~35 GB with the caches; the first boot is
   much longer than the ~3 min of later ones); `dub up` prints the GPU and its price.
4. `uv run dub eval --save-baseline` - dubs the eval excerpts once and keeps this account's
   baseline (~10 min). Add their own videos in `eval.local.yaml` (see configs/eval.yaml).
5. `uv run dub down`, `uv run dub billing`.
6. Optional, to dub from any chat: `uv run dub mcp --register`, then the plugin
   (`claude plugin marketplace add ./` and `claude plugin install ai-dubbing@ai-video-dubbing`)
   and/or Claude Desktop (`uv run dub mcp --install-desktop`, then restart it). Check with
   `uv run python tools/mcp_smoke.py --plugin`. A Hugging Face token (gated models only):
   `uv run dub setup --hf-token-stdin`.

Then: the `dub-video` skill. Rules for working in this repository are in CLAUDE.md.
