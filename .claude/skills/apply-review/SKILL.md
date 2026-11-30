---
name: apply-review
description: Turn a native reviewer's corrections of a dub's translation (lines pasted in chat, or lines re-written on the review page) into lessons the translator learns, check the translator follows them on lines nobody corrected, and re-render. Use when the user corrects the wording, forms of address, particles or style of dubbed lines.
---

# Apply a reviewer's corrections

The translator does not learn by itself between runs. What persists is in the repository:
`configs/prompts/style/<tgt>.md` and `<src>-<tgt>.md` (how dialogue is spoken, the source
language's traps) and `configs/lessons/<src>-<tgt>.jsonl` (each correction with its reason).
Both go into the translator's and the rewriter's system prompt (`dub.ops.style`).

1. **Find each corrected line's source** in the job (`dub-workspace/jobs/<job>/units.json`:
   `unit.text` is the source, `placement.text` the voiced wording, `translation.listener` /
   `self_term` / `other_term` who speaks to whom; `cast.json` has the people).
2. **Understand the rule behind each correction** before recording it. Say it back to the user
   when the correction conflicts with the cast (example: the reviewer asked for "cháu" towards
   a woman the cast makes a peer; the rule was "say the self-term when the address term alone
   reads as kinship", and "tôi" was used - the user was told and could overrule it).
3. **Record** each one (the reason as a rule that holds beyond the line):
   ```
   uv run dub lessons add "VIDEO" --from zh --to vi --unit UNIT_ID --src-text "SOURCE" \
       --bad "WORDING REJECTED" --good "CORRECTION" --scene "who to whom, where" --why "RULE"
   ```
   Lines re-written on the review page: `uv run dub lessons harvest "VIDEO" --from zh --to vi`
   (then add the reasons). A rule that is general belongs in the style guide too.
4. **Measure** that it generalizes, not only that the corrected lines change:
   `uv run python experiments/style_ab.py JOB_DIR --from zh --to vi --out DIR` (the job's lines
   translated again with and without the style text, same prompt/model/cast), then a blind
   ranking: `uv run python experiments/judge_translations.py nostyle=DIR/nostyle
   style=DIR/style --judges opus,fable`. Report: the corrected lines, the judges' preference
   on the lines worded differently, examples on uncorrected lines, length unchanged.
   (M15: 4/4 corrected lines right; judges preferred the style text on 62% of 380 lines.)
5. **Re-render** with the `dub-video` skill: a new lesson changes the translation requests, so
   the run translates and voices the video again (the rest is cached).
6. **Commit** the guide/lesson changes (English; the lesson's Vietnamese text as it is).

Never invent a correction the user did not make; a line the user listed without a comment
is asked about, not "fixed".
