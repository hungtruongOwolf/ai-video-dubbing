---
name: dub-video
description: Dub a video (a file or a link) into another language for the user, end to end, on the Runpod pod - from the price to the finished video and the list of lines worth a listen. Use when the user gives a video to dub or asks for a new render.
---

# Dub a video

1. **Check**: `uv run dub setup` (all `[ok]`; else follow the `setup` skill). The code the pod
   runs is the pushed HEAD: `git status` clean and pushed.
2. **Price**: tell the user the pod costs about $0.72/h and roughly how long (a 38-minute
   drama: ~25 min from the command to the dub on a fresh cache; a cached rerun: 5-12 min).
   Once the dubbed video is written, the run deletes the video's audio from the pod (the
   owner's rule, 2026-12-02: no space spent on finished videos; translations and transcripts
   stay). A re-render after corrections then redoes the voices (~15-20 min). Add
   `--keep-on-pod` when a re-render is planned soon (corrections, a listening kit, an
   experiment on the job), and free it later with another run without it.
3. **Run** (the pod is rented by the run itself):
   ```
   PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 uv run dub run "VIDEO" --to vi --remote \
       --profile final --out-dir "OUT_DIR" > run.log 2>&1
   ```
   - Long runs: run in the background and follow `run.log`; the job itself runs on the pod
     and survives the laptop side being stopped.
   - Several languages: `--to vi,en`. A link: `dub run URL ...` downloads it first.
   - A Chinese video with burned-in subtitles: the laptop reads them (OCR) while the pod works.
4. **Report** from the job dir printed at the end (`dub-workspace/jobs/<job>/`):
   - `report.md`: the residual risks (lines worth a listen, with times) - give the user that
     short list, it is their review list;
   - `metrics.json`: `qa_passed`, `cut_off`, `tempo_over_1_1`, `overflow`, `backcheck_cer_p95`,
     `voice_sim_ratio_p50`;
   - the video path (`OUT_DIR/<name>.<lang>.mp4`) and the subtitles.
5. **Stop the pod**: `uv run dub down`; report the spend: `uv run dub billing`.

## If the user then corrects lines

Text corrections -> the `apply-review` skill (they become lessons). Timing, voice or a speaker
-> `dub edit VIDEO --to vi ...` or the review page (`dub review VIDEO --to vi --remote`), then
the same `dub run` (only what changed is redone).

## Pitfalls

- A job failing with "Disk quota exceeded": the network volume is full (`pod-ops` skill).
- Translation needs the user's Claude plan on the pod (the `claude_code_oauth_token` secret);
  a usage limit pauses and retries, finished windows stay cached.
