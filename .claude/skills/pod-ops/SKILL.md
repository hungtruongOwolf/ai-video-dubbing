---
name: pod-ops
description: Operate the Runpod GPU pod and its network volume safely - rent and stop it, run an experiment on it, fetch files from it, free the volume, read the spend. Use for any pod work outside a plain dub run, or when a job fails on disk space.
---

# The pod and its volume

- **Rent / stop / inspect**: `uv run dub up` (waits for every model), `uv run dub down`,
  `uv run dub status`. Say the price first (about $0.72/h). Always `dub down` at the end and
  report `uv run dub billing [--days N]`.
- The pod terminates itself after 5 idle minutes (`idle_minutes` in configs/pod.yaml); a long
  command on it is kept alive by `pod/busy.sh`. Pushing new code makes the next run recreate
  the pod at the new commit (a new pod id).
- **Run an experiment on the pod** (experiments/*.py call the pod's model workers):
  ```
  uv run dub exp experiments/X.py --fetch results/X.json -- --job ../ws/jobs/<job>
  ```
  It runs from the pod's checkout, follows the log, downloads the fetched files to
  dub-workspace/exp/. Jobs on the pod are in `../ws/jobs/<job>`; copy a job dir there before
  an A/B the same way as on the laptop.
- **A job's clips**: `tools/clips.py` (the laptop cache, else the running pod's CAS).
- **Volume full** (a job dies with "Disk quota exceeded", usually at the mix):
  1. `uv run dub gc --remote` deletes files no stored result points to (safe; minutes on the
     network filesystem).
  2. Not enough: ask the user to choose between evicting old audio results
     (`dub gc --remote --older-than-hours 12`: transcripts and translations stay, old videos'
     audio is recomputed if re-dubbed; it also drops the audio of old A/B arms) and growing the
     volume ($0.07/GB/month, a standing charge).
  3. NEVER delete the volume itself. With the software on the volume (`software_on_volume:
     true`, the default) NEVER delete `/workspace/dub/uv-cache` (the environments symlink into
     it) or the `hf` model cache. With it on the pod's own disk (false), the volume holds
     `ws/` (the cache and jobs), `logs/`, `experiments/` and the model weights (`hf/`,
     `models/`; never delete them: a boot that has to download them can hang for 25 min).
- **Secrets**: the Claude token is the Runpod secret `claude_code_oauth_token`; never echo it,
  never set ANTHROPIC_API_KEY on the pod.

If the Runpod MCP tools are connected they can do the same reads (pods, billing, exec); the CLI
above needs only RUNPOD_API_KEY and works in any terminal.
