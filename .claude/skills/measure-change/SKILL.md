---
name: measure-change
description: Make and prove a change to the dubbing pipeline (timing, TTS routing, QA, prompts, configs) - unit tests, the dub eval regression gate on short excerpts, then an A/B on a full video with numbers from real audio. Use for any code or config change that affects what the dub sounds like.
---

# Change the pipeline and prove it

The owner's rule: a change is better only with numbers, before and after, on real audio; a
regression is reported as plainly as a gain. Two changes once broke the 38-minute drama and
were only seen after a full run; the gate exists so that does not happen again.

1. **Find the cause first, with data.** Measure the complaint on the existing job before
   changing anything (`units.json` placements: `rate`, `tempo`, `flags`, `clip_ms`; QA reasons;
   the clips via `tools/clips.py`). State the cause with its number.
2. **Change + unit tests** (tests/test_<module>.py, the behaviour and the regression that
   motivated it). Run all tests and ruff (see CLAUDE.md).
3. **Commit and push** (the pod runs the pushed HEAD).
4. **The gate**: `PYTHONIOENCODING=utf-8 uv run dub eval` (8 excerpts: 5 public Commons cases
   + the user's in eval.local.yaml; ~5-10 min, ~$0.10). It prints baseline -> now per measure
   and exits 1 when one got worse than its tolerance (configs/eval.yaml).
   - Worse: fix or revert. Different on purpose (a trade-off): show the table and decide with
     the user. Better and trusted: `uv run dub eval --save-baseline`.
   - To measure a policy, keep the measurement independent of it (M15: turning the cut-off
     check off also turned its measure off - the comparison was void).
   - A setting A/B: push the variant on a branch (`exp/...`), run the eval there, compare
     `dub-workspace/eval/last.json` of both, delete the branch.
5. **Full video A/B** when the change matters for one (copy the job dir first: its name does
   not change with --param):
   ```
   cp -r dub-workspace/jobs/<job> dub-workspace/jobs/<job>-before
   uv run dub run VIDEO --to vi --remote --profile final --out-dir OUT
   uv run python tools/compare_jobs.py before=dub-workspace/jobs/<job>-before \
       now=dub-workspace/jobs/<job> --dnsmos
   ```
   Pod-side measures (language ID, likeness per line): `uv run dub exp
   experiments/self_ref_ab.py --fetch results/self_ref_ab.json -- --a ../ws/jobs/A --b ../ws/jobs/B`.
6. **Document**: the milestone doc (docs/m*.md) gets the cause, the change, the table; the
   setting's comment in configs/dub.yaml gets the number that chose it.
7. **Listen** when the measures cannot decide (delivery, accent): the `listening-kit` skill.

Pitfalls: the eval cases are short, one case can move by noise - judge across cases; DNSMOS
needs the same clips' sources; pace/emotion metrics move with re-translation, so compare
delivery on fixed translations.
