# M18: pauses at full stops, rushed lines, emotion retakes, and the open items

On 2026-12-02 the owner heard the M16 video (dub-m16b) and said it was better; a little more
would be welcome, and every item still open should be done. This milestone does the pacing
and emotion work that the M16 numbers pointed at, and goes through the open items of M14-M17.

All numbers are from the 38-minute drama (503 units, 484 voiced), dubbed twice from the same
translations: M18 off (`--param dub.timing.pause_lengthen=false --param
dub.timing.rushed_short=false --param dub.voice.emotion_retakes=0 --param
dub.translate.check_rewrite=false`; identical to dub-m16b on every measure) and M18 on.
Pauses and speech rate are measured on the final takes by `experiments/pauses.py` (the 197
lines with a break inside).

## What M16 left

| | the actor | dub-m16b |
|---|---|---|
| full-stop pause p50 / p25 | 800 / 540 ms | 640 / 460 ms |
| full-stop pauses under 200 ms | 1.3% | 2.5% |
| comma pause p50 | 505 ms | 400 ms |
| syllables per voiced second p50 / p90 | | 5.39 / 6.15 |
| clear-emotion lines heard in the source's emotion | | 32 of 136 |

Of the 136 lines with a clear emotion (emotion2vec, a class other than neutral at p >= 0.5),
the dub was heard **neutral** on 68: sad 19 of 34, angry 17 of 28, surprised 10 of 19. The
dub's probability of the source's emotion was 0.007 at the median. The dub is heard "happy"
more often than the source (93 lines against 61), so emotion2vec has some bias on Vietnamese,
but the flat sad and angry lines are the dub's.

## The changes

**Pauses lengthened at text breaks** (`timing.pause_lengthen`, `dub.ops.phrases.lengthen_pauses`).
The take's longest silences at its text's breaks (as many as the line has full stops, then
commas; `split_breaks`) are lengthened to the langpack's `pause_stop_ms` / `pause_comma_ms`
(vi 600 / 400 ms) by inserting silence at their quietest 10 ms. The time comes from the
line's own half of the gap after it, shared with the M16 slowdown, which now runs after it.
A silence under 120 ms is not taken for a pause. The back-check's words move with the
inserted silences (`shifted`).

**Rushed lines from their checked short wording** (`timing.rushed_short`). A take of the
full wording faster than the langpack's `rushed_voiced_per_s` (vi 6.2 syllables per voiced
second, at the actor's pace when he is faster than usual) is voiced from its short wording
too. Every short wording has been checked by the LLM against the full one since M14
(`mt.check_short`: one that loses meaning was replaced by the checker's corrected wording or
by the full one), so the short one says the same. It is kept when it is heard right (or the
full one was not), does not overrun, and speaks at least 0.3 syllables per second slower.

**Emotion retakes** (`voice.emotion_retakes`). A line with a clear emotion whose take
emotion2vec hears with p(that emotion) < 0.3 gets 2 more takes at once, in the line's own
voice (its delivery clip in its emotion, M16; `synth_request(same_voice=True)`), other seeds.
The take heard most in the emotion is kept among those that pass the QA gate, when it gains
at least 0.15.

**Rewrites checked for meaning** (`translate.check_rewrite`). A fast line shortened while
voicing (`mt.rewrite`) was checked for its forms of address only. It now goes through the
same check as the short wordings. A rewrite that loses meaning takes the checker's corrected
wording, if that is shorter and keeps the forms of address. Otherwise the line keeps its
wording: it is sped up, or runs into its pauses.

**A cut inside the fade** (`phrases.align`). The re-timed take's buffer was sized for the
air after the voice at 1.2x. A take slowed below 0.83x was cut inside its fade-out, and the
line ended at full voice. The buffer is now as long as its pieces. No drama line had hit it
(M18 off is identical to dub-m16b).

## Results

| | dub-m16b / M18 off | M18 |
|---|---|---|
| full-stop pause p50 / p25 (the actor: 800 / 540) | 640 / 460 ms | 660 / **620** ms |
| full-stop pauses under 200 ms (the actor: 1.3%) | 2.5% | **1.3%** |
| comma pause p50 (the actor: 505) | 400 ms | **440** ms |
| syllables per voiced second p50 / p90 | 5.39 / 6.15 | 5.38 / 6.15 |
| clear-emotion lines heard in the source's emotion | 32 of 136 | **41** of 136 |
| ...heard neutral | 68 | 64 |
| same top emotion (all lines) / emotion cosine | 0.235 / 0.155 | **0.301** / 0.172 |
| QA failed / CER p95 | 10 / 0.100 | 10 / 0.100 |
| likeness p50 | 0.831 | 0.824 |
| cut off / overflow / tempo over 1.1 | 6 / 3 / 3 | 6 / 3 / 3 |
| onset p95 | 150 ms | 139 ms |

- Pauses: 102 pauses on 79 lines lengthened, +160 ms at the median. The shortest full-stop
  pauses are now the actor's (p25 620 ms against 540; under 200 ms at his 1.3%). The speech
  rate did not rise, although the pauses take part of the room the slowdown used.
- Rushed lines: 30 lines were above 6.2. On 21 of them the short wording was kept. The 8 of
  these with a break inside went 6.1 -> 5.9 syllables per voiced second. The other 9 had
  short wordings that were not slower or not heard right.
- Emotion: 101 lines were retaken and 19 kept a retake. Likeness fell by 0.007 at the
  median. The owner has twice traded likeness for emotion by ear (M16 kits: 3.73 -> 4.75,
  4.71 -> 4.88).
- Rewrites: of 44 checked, 35 kept the meaning, 5 were corrected and 4 lost it. Those 4 kept
  their wording.

The speech rate's tail (p90 6.15) barely moved. OmniVoice reads at 5.5-5.9 syllables per
voiced second whatever it is given (M16), so a faster line is one whose wording is long for
its time. Only shorter wordings move it further.

`dub eval` (8 cases), first run: FAIL by 2, one more cut-off each on ja-conversation and
zh-short-drama. Both lines had a rewrite that the meaning check corrected, and the corrected
wording's take failed QA, cut off at its end. The fix follows the rule used after voicing
(`_worse_rewrite`): a line rewritten before voicing and heard wrong is voiced from the
wording it replaced, and kept when that one is heard right. A fast line beats a misheard one
(metric `rewrite_reverted`).

Second run: zh-short-drama is back to the baseline. ja-conversation keeps its extra cut-off:
"デジタル庁ができたのも多分", half a sentence in a 1.54 s slot. Its rewrite lost meaning, the
corrected wording was cut off, and the full wording is heard right but plays at 1.30x and
still ends at full voice. Accepted (FAIL by 1) as the price of meaning first, and the
baseline was saved. Better: ja-conversation tempo under 0.9, 1 -> 0. The other cases are
unchanged. No drama line took this path: the final drama re-run hit the cache on every call.

## The open items of M14-M17

| Item | Now |
|---|---|
| Rewrites not meaning-checked (M14) | done (above) |
| Emotion in the QA gate (M15) | done as emotion retakes (above) |
| Claude Desktop (M17: "not installed") | it was installed, from the Microsoft Store: the MSIX build keeps its config in `%LOCALAPPDATA%\Packages\Claude_*\LocalCache\Roaming\Claude`. `dub mcp --install-desktop` now finds it. The server was added and started with Desktop's exact command (9 tools) |
| Whisper's "by bwd6" costing ~3 min of retries per run (M14) | gone: since the line is kept as background without a subtitle (M15), the translation step of a cached drama run takes about a minute (60-68 s, the self-references included) |
| One more cut-off on the eval's en-address (M16) | in the baseline since M16 (accepted then); a related bug was found and fixed (the cut inside the fade above) |
| Lines on screen or off it (M14) | measured, not wired (below) |
| ChatGPT (M17) | not done: ChatGPT reaches MCP servers only over HTTPS from the internet, so the laptop's server, which spends the owner's Runpod money, would have to be exposed to it |
| Back-to-back dialogue with no time to spare (M14) | unchanged: no wording or timing gives time that is not there |
| The short-wording checker rejecting a harmless short (M14, once) | unchanged: rare, and the line is then voiced from its full wording |

### On screen or off it

`experiments/on_screen.py` (laptop; MediaPipe's face landmarker, Apache-2.0) looks for a
speaking mouth in each line: faces tracked across 6 frames per second, a mouth "speaking"
when its jawOpen moves more than the 90th percentile of faces in stretches with no speech
(threshold 0.016). On the drama it called 307 of 484 lines off screen. By eye, 7 of 8
sampled "off-screen" lines show the speaker's face talking. In 4 of them the landmarker
found no face; in 4 jawOpen barely moved (0.0005-0.010) on mouths that do. Giving those
lines more room would move a visible mouth out of sync. The idea needs an active-speaker
model (face plus voice), not a mouth-opening threshold, and the drama keeps its speakers on
screen most of the time. Not wired. MediaPipe also stops on a non-ASCII path ("Kiếm tiền"):
the model is read from memory and the script runs from an ASCII directory.

## Listening kit

`video gốc/nghe-m18/nghe-m18.html`: 14 lines blind, dub-m16b against M18, each take rated
1-5, 2 repeats. 10 lines have lengthened pauses, 4 were slowed, 2 were retaken for emotion,
2 took the short wording. The key is in `dub-workspace/kits/nghe-m18.key.json`.

### What the owner heard

| | dub-m16b (A) | M18 (B) |
|---|---|---|
| mean rating | **4.57** (14) | 4.13 (16) |
| lines B better / same / worse | | 2 / 7 / 5 (sign test p = 0.45) |
| repeats (lines 4 and 6, both B) | | 0.00 apart |

M18 lost by ear. Per line, against what M18 changed in it:

| line | A -> B | what M18 changed | cause |
|---|---|---|---|
| 4 "Trông hai người hợp nhau lắm đấy..." | 4 -> 2, 2 | emotion retake, a comma lengthened | the retake passed QA heard as "hở ngầm" (CER 0.14); the first take was word-perfect |
| 10 "Nhưng giờ anh được ở đây với em." | 5 -> 4 | short wording (rushed) | "với em" dropped, the short take drawn out x0.63 |
| 11 "Thế em cứ ăn xong đã rồi hãy góp ý cho anh nhé." | 5 -> 4 | rewritten to "Thế em ăn xong đã rồi góp ý cho anh." | the rushed search stopped at the short wording it left, so the fuller wording that m16b took for this underfilled line was never tried; the target was then rewritten |
| 5, 6 | 5 -> 4 (6: twice) | a comma pause lengthened (210 -> 440, 150 -> 410 ms) | a comma pause in a line said in one breath |
| 3, 8 | 4 -> 5 | a comma (200 -> 450 ms) / a full stop (300 -> 620 ms) lengthened | |
| 1, 2, 7, 9, 12, 13, 14 | same | pauses (1, 2, 7, 13, 14), short wording (9), emotion retake (12) | |

By change: full stops lengthened 1 better, 2 the same; commas lengthened 1 better, 2 worse, 3
the same; short wordings the same or worse; the one emotion retake heard right the same. The
likeness measure disagreed with the ear on line 4 (0.849 -> 0.996); the back-check agreed.

## M18b: what the ear kept (commit 42f2bf6)

- **An emotion retake must be heard at least as right as the take it replaces** (back-check
  CER not higher). 2 of the drama's 19 retakes were heard worse (line 4 and "Còn nữa, đừng
  lén làm gì một mình nhé" heard with "nén").
- **Commas as voiced**: vi `pause_comma_ms` unset. The code no longer falls back to the full
  stop's 600 ms for an unset comma value. Full stops stay at 600 ms.
- **`timing.rushed_short` off by default.** The words a short wording drops ("với em", "nhé",
  "hãy") are worth more to the owner than 0.2 syllables per voiced second. Its search no
  longer stops at a short wording it left (the other wordings are still judged), for anyone
  who turns it on.

The drama dubbed again (`video dài.dub-m18b`; 55 of 503 lines differ from dub-m16b: 32
with a lengthened full-stop pause, 17 with an emotion retake, 8 others where the timing or
a wording went another way; kit lines 4, 10 and 11 are m16b's takes again):

| | dub-m16b | M18 | **M18b** |
|---|---|---|---|
| full-stop pause p50 / p25 (the actor: 800 / 540) | 640 / 460 ms | 660 / 620 | **665 / 620** |
| full-stop pauses under 200 ms (the actor: 1.3%) | 2.5% | 1.3% | **1.3%** |
| comma pause p50 (the actor: 510) | 400 ms | 440 | 400 |
| syllables per voiced second p50 / p90 | 5.39 / 6.15 | 5.38 / 6.15 | 5.39 / 6.15 |
| clear-emotion lines heard in the source's emotion | 32 of 136 | 41 | **40** |
| same top emotion (all lines) / emotion cosine | 0.235 / 0.155 | 0.301 / 0.172 | 0.294 / 0.173 |
| emotion retakes kept | | 19 | 18 |
| QA failed / CER p95 / cut off / overflow | 10 / 0.100 / 6 / 3 | same | same |
| likeness p50 | 0.831 | 0.824 | 0.826 |

One retake is still heard a little worse than m16b's take of the line ("đừng lén" as "đừng
nén", CER 0.037): the take itself was heard right; the slip came after it was slowed, and
m16b had voiced another wording of the line.

`video gốc/nghe-m18b/nghe-m18b.html`: 14 of those 55 lines blind, dub-m16b against M18b (6
lengthened full stops, 5 emotion retakes, 3 others), 3 repeats; key in
`dub-workspace/kits/nghe-m18b.key.json`.

### What the owner heard of M18b (kit nghe-m18b)

| | dub-m16b (A) | M18b (B) |
|---|---|---|
| mean rating | **4.69** (16) | 4.53 (15) |
| lines B better / same / worse | | 1 / 10 / 3 |
| repeats (3 lines) | | 0.00 apart |

| change | lines | better / same / worse |
|---|---|---|
| a full-stop pause lengthened | 6 | 1 / 5 / 0 |
| an emotion retake | 5 | 0 / 2 / 3 |
| other (timing) | 3 | 0 / 3 / 0 |

The retakes emotion2vec liked best were the ones heard worse: "Mai anh đừng đến muộn nhé"
(source happy; the retake heard happy 1.00, m16b's take neutral 0.57) went 4 -> 3, its
likeness 0.845 -> 0.693. "Lục Thần nhà tôi cái gì cũng được, mỗi tội ít nói" was rated 3 in
both versions. Over both kits: emotion retakes 7 lines, 0 better, 4 worse, 3 the same; full
stops lengthened 9 lines, 2 better, 0 worse, 7 the same.

The kits ask "does it sound natural, like a native speaker?". A take nearer the source's
emotion by emotion2vec was not heard as more natural; whether it was heard as nearer the
emotion was not asked. emotion2vec's label is no target to choose takes by: the owner's
ears are.

## M18c: what stays (commit 4bbcd38)

`voice.emotion_retakes` 0 by default. What M18 leaves in the dub: the full-stop pauses
(vi `pause_stop_ms` 600), the rewrite meaning check, a misheard rewrite falling back to the
wording it replaced, the buffer fix of `phrases.align`, and Claude Desktop's MSIX config.

The drama dubbed with it (`video dài.dub-m18c`): 42 of 503 lines differ from dub-m16b, 33
of them by a lengthened full-stop pause (36 pauses, +180 ms at the median); likeness 0.835
(m16b 0.831); QA failed, CER, cut-offs, overflow, tempo and onsets as in m16b; clear-emotion
lines heard in their emotion 31 of 136 (m16b 32). `dub eval`: PASS, baseline saved.
