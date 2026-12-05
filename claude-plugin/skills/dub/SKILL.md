---
name: dub
description: Dub a video into another language with the ai-dubbing MCP tools (the ai-video-dubbing pipeline on the user's own Runpod GPU) - start it after the user agrees to the price, follow it, hand over the video and the lines worth a listen, stop the pod; and turn the user's corrections of translated lines into lessons. Use when the user gives a video (a path or a link) to dub, asks how a dub is going, or corrects dubbed lines.
---

# Dub a video with the ai-dubbing tools

The tools run the pipeline of the user's checkout of ai-video-dubbing (see `setup_check`).
The GPU is rented on the user's Runpod account and the translation uses their Claude plan.

## A new dub

1. `setup_check` once per session; if something is missing, give the user the fix it prints
   (a Runpod API key, the network volume, the Claude secret) - do not work around it.
2. Tell the user the cost and the time before starting: a GPU pod at about $0.6-0.9/h; a
   40-minute video ~25 min from start to finish on a fresh cache. Its audio is deleted from
   the pod once the dubbed video is written (translations stay), so a re-render after
   corrections takes ~15-20 min; `dub_start(..., keep_on_pod=True)` keeps it when the user
   plans corrections now (a re-render then takes 5-12 min). Wait for their yes.
3. `dub_start(video, to)` - `to` is the target language (`vi`, `en`, `vi,en`). A local file
   path or a link. It returns a run id at once.
4. `dub_progress(run_id, wait_minutes=10)`: the call returns when the dub ends or after 10
   minutes (then call it again). Do not poll faster: each call costs tokens. Tell the user the
   stage now and then.
5. Done (`state: done`): give the user the video and subtitle paths, the summary of the
   review lines (`report.review`: each with its time in seconds) and say these are the lines
   worth a listen. Failed: quote the last log lines; an error saying the commit is not pushed
   or a disk quota means the checkout needs attention (`setup_check`, or open Claude Code in
   the repository, whose CLAUDE.md covers it).
6. `pod_down` when no other dub is planned now, and say what the day cost.

## The user corrects lines

1. `find_lines(job, text)` for each corrected line: its unit id, source text, who speaks to
   whom. The job is the `job_dir` name from `dub_progress` (or `job_report`).
2. Understand the rule behind the correction; when it conflicts with who speaks to whom, say
   so and let the user decide. Never invent a correction the user did not make; a line listed
   without a comment is asked about.
3. `lesson_add(video, src_text, bad, good, why, src_lang, tgt_lang, unit_id, scene)` - `why`
   is the rule, stated so that it holds for other lines too.
4. Re-render with `dub_start` on the same video (only what changed is redone), after saying
   the cost again.

## Checking a video before posting

The user runs each platform's own check (YouTube Studio's Checks, Meta's reel copyright check,
TikTok's music check) on secondary accounts. With Claude in Chrome: upload there privately or
as a draft (posting waits for the user's yes), read what the platform shows, and record it
with `check_record(video, platform, field, value, file, account, evidence)`. The user's own
answers (whose voices, footage, music...) go in with `check_answer`, only as they gave them.
`check_report(video)` gives the verdict and what is still missing; never type passwords.

## Not here

Changing the pipeline itself (timing, engines, measurements, the eval gate) is done in Claude
Code opened in the repository: its CLAUDE.md and project skills cover that work.
