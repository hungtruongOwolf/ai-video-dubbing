# ai-video-dubbing: notes for a Claude session

A pipeline that dubs videos into other languages (any-to-any; mostly Chinese dramas into
Vietnamese so far): separation, ASR, speakers, LLM translation (`claude -p` on the user's own
plan), voice-cloned TTS, timing, QA, mixing. The laptop runs the CLI (`dub`); the models run
on a Runpod GPU pod. Start with README.md; docs/architecture.md is the design; docs/m*.md are
the milestones, each with what was measured.

## How to work here (the owner's rules)

- **Run everything yourself**: pod runs, tests, measurements. Do not hand the user commands.
- **Measure every claim**: a change is "better" only with numbers from real audio, before and
  after, on the same translations. Report a failure or a regression as plainly as a win.
- **Do not narrow the scope silently**: say what was left out and why.
- **Repository content in English** (code, comments, docs, commits); talk to the user in their
  language.
- Commit messages say what changed and what it measured; end with
  `Co-Authored-By: Claude <noreply@anthropic.com>`.

## Money and safety (Runpod)

- Say the hourly price before renting a pod (about $0.72/h on the RTX PRO 4500 it got lately;
  `dub up` prints the GPU and its price). `dub down` when the pod work is done, and report
  `dub billing`.
- The pod stops itself after 5 idle minutes; pushing new code makes `dub run` / `dub eval`
  recreate it at the new commit (the pod runs the **pushed** HEAD: commit and push first).
- With the software on the volume (`software_on_volume: true`, the default) NEVER delete
  `/workspace/dub/uv-cache`: the environments symlink into it. This account runs it on the
  pod's own disk (pod.local.yaml): the volume holds `ws/`, `logs/`, `experiments/` and the
  model weights (`hf/`, `models/`, ~15 GB: a boot that downloaded them could hang for 25 min).
- Freeing the volume: `dub gc --remote` deletes only unreferenced files; evicting old audio
  results (`--older-than-hours N`) needs the user's yes. Growing the volume is a monthly charge:
  ask first.
- The Claude token lives only in the Runpod secret `claude_code_oauth_token`; never set
  ANTHROPIC_API_KEY on the pod; never print RUNPOD_API_KEY or any token.

## Skills (procedures, in .claude/skills/)

| Skill | When |
|---|---|
| `dub-video` | dub a video for the user, end to end |
| `apply-review` | the user corrects lines or the style of the translation |
| `measure-change` | any change to the pipeline: tests, the eval gate, an A/B on a full video |
| `listening-kit` | the user should judge dubs by ear |
| `pod-ops` | pod, volume, cost, running an experiment on the pod |
| `setup` | a new machine or a new Runpod account |
| `publish-check` | check a video before posting: platforms' own checks on secondary accounts (Claude in Chrome), recorded with `dub check` |

## Commands you will use

```
uv run dub setup                      # checks the machine and the account
uv run dub up | down | status | billing
uv run dub run VIDEO --to vi --remote --profile final [--out-dir DIR] [--keep-on-pod]
                                      # the video's audio is deleted from the pod when done
uv run dub eval [--save-baseline]     # the regression gate (configs/eval.yaml + eval.local.yaml)
uv run dub exp experiments/X.py --fetch results/X.json -- ARGS   # an experiment on the pod
uv run dub lessons add|list|harvest --from zh --to vi ...        # reviewer corrections
uv run python tools/compare_jobs.py A=JOB_DIR B=JOB_DIR [--dnsmos]
uv run python tools/listening_kit.py --video V --job A=DIR --job B=DIR --out DIR
uv run dub mcp [--register | --install-desktop | --print-config]   # the MCP server
uv run dub ui [--folder DIR] [--shortcut]   # the owner's library page (127.0.0.1:8767): folders,
                                      # status per video, drag to dub; its queue starts `dub run`s
                                      # and runs `dub down` when empty (src/dub/ui/)
uv run dub check VIDEO [--set youtube.copyright=clean --evidence "..."] [--answer voices=own]
                                      # the checklist before posting (dub-workspace/checks.json)
uv run dub up --candidates            # a pod with the candidate engines (status: candidate)
```

The plugin (`claude-plugin/`, marketplace in `.claude-plugin/`) gives other chats the MCP
tools of `src/dub/mcp_server.py` and a `dub` skill; background dubs are `dub.runs`
(`dub-workspace/runs/`). Check the server with `uv run python tools/mcp_smoke.py [--plugin]`.

Tests: `uv run python -c "import pytest; raise SystemExit(pytest.main(['-q']))"` (on this
Windows machine `uv run pytest` has exited silently); lint: `uv run ruff check src tests tools`
and `uv run ruff format src tests`. Set `PYTHONIOENCODING=utf-8` for Vietnamese output.

## Where things are

- `configs/dub.yaml`: every setting, each with the measurement that chose it.
- `configs/langpacks/<lang>.yaml`: per-language rates, sentences, routes; adding a language =
  adding a file. `configs/prompts/`: LLM prompts; `configs/prompts/style/`: how dialogue is
  spoken per language and pair; `configs/lessons/`: the reviewer's corrections.
- `src/dub/core/pipeline.py`: the job; `src/dub/ops/`: one module per step; providers in
  `src/dub/providers/` with manifests in `configs/providers/`.
- `experiments/`: measurements that run on the pod (`dub exp`); `tools/`: on the laptop.
- `dub-workspace/` (git-ignored): cache, jobs (`jobs/<job>/units.json`, `metrics.json`,
  `report.md`), eval baseline, kits' keys. `pod.local.yaml`, `eval.local.yaml`: per account.

## Gotchas

- A job dir's name does not change with `--param`: copy it before running the other arm.
- The cache key includes a request's fields: a prompt, style guide or lesson change re-runs
  the translation; a code-only change in the pipeline re-runs nothing that was cached.
- Lines of up to 6 syllables are planned 1.6x longer on purpose (M8); their speed floor is
  measured against that.
- Some measures are noisy at one excerpt; trust a change across the eval's cases, not one.
