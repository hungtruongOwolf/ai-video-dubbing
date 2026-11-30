# M15: a native reviewer's feedback on the 38-minute drama (2026-11-30)

After the self-references and the rate floor ([accent-references.md](accent-references.md)), the
reviewer took a blind listening test, read the script and listened to the dub. What they said,
what was measured and what changed.

## The blind listening test said nothing about the two dubs

24 lines, each voiced from the Chinese references (A, the dub before) and from the Vietnamese
self-references with the rate floor (B, the dub now), in a random order as X and Y, with the
actor's line; B was X in exactly 12 pairs. Two questions per pair: which sounds more like
standard Vietnamese, which sounds more like the actor.

| | B wins | A wins | same |
|---|---:|---:|---:|
| more standard Vietnamese | 12 | 8 | 4 |
| more like the actor | 9 | 10 | 5 |

By position: Y won 17 of the 20 decided "standard Vietnamese" pairs and 18 of the 19 decided
"like the actor" pairs (17 of 20 or more by chance: p = 0.0013). The files were checked against
the key (each X/Y file correlated with the take it should be: 24 of 24). The reviewer's own
words: "Y is better: it pauses at the punctuation, it is not mumbled". The second take heard
wins: the listener knows the words by then. The two questions got the same answer in 21 of 24
pairs. The A/B difference is smaller than this order effect; a next kit needs each take rated
on its own scale, in a random order, with a hidden repeat to measure the listener's consistency.

## Translation: style guides and the reviewer's corrections

The reviewer corrected four lines (zh -> vi):

| Source | Machine | Reviewer | The rule |
|---|---|---|---|
| 具体你们聊 | Cụ thể hai người trao đổi. | Cụ thể hai người cứ trao đổi. | a suggestion with no Chinese marker needs a Vietnamese one (cứ, đi, nhé) |
| ...就是主意多 | Nhà tôi Hứa Niệm ... lắm chủ kiến lắm. | (asked for natural speech) Hứa Niệm nhà tôi ... mỗi tội hơi lắm chủ kiến. | no word twice in a line; the name before "nhà tôi" |
| 嗯订婚的事对不起 | ... thật sự xin lỗi cô nhiều. | (heard as speaking to an aunt) ... tôi thật lòng xin lỗi cô. | say the self-term when the listener's term has a family reading |
| 都坐下了 就别一道谢了 | Ngồi xuống rồi, ... | Ngồi xuống đi, ... | 了 is not always "rồi" |

The reviewer asked for "cháu" in the third line; the cast sheet makes the two women peers (the
ex-girlfriend to the fiancée, tôi/cô), so the self-term is "tôi": the reviewer can overrule it.

What changed (`dub.ops.style`): the translator's and the rewriter's system prompt get
- `configs/prompts/style/<tgt>.md`: how dialogue is spoken in the target language (vi, en, es,
  ja, th, zh);
- `configs/prompts/style/<src>-<tgt>.md`: the source language's traps (zh-vi, en-vi, ja-vi,
  ko-vi, es-vi);
- `configs/lessons/<src>-<tgt>.jsonl`: every correction of the reviewer, with its reason.

The guides were drawn from the Netflix Vietnamese Timed Text Style Guide and its Vietnamese
"Creative Excellence in Dubbing" page, the Prime Video dubbing guidelines, Ứng & Nguyễn (2025)
on the errors of zh -> vi subtitles, a Hoa Lư University study of Chinese and Vietnamese modal
particles, Spiteri Miggiani (2021) on English dubbing, and Netflix's Japanese and Thai guides
(77 rules collected, each with its source or marked as inference). A correction is recorded
with `dub lessons add` (said in chat) or `dub lessons harvest VIDEO` (the lines re-written on
the review page). The text travels in the request: a new lesson translates the video again.

Measured (`experiments/style_ab.py`): the drama's 484 lines translated again, the same prompt,
model (sonnet), cast and windows, without and with the style text:
- the four corrected lines came out as corrected with it; without it, "Ngồi xuống rồi" and
  "cũng cái gì cũng" again;
- two blind judges (`experiments/judge_translations.py`, opus and fable, no style text) on the
  380 lines worded differently: the line with the style text best 236 / 233 times, without
  144 / 145 (62%);
- lines with a word said twice 63 -> 53, "rồi" where the source's 了 is no "already" 34 -> 30
  (both counted by pattern, noisy), length against target_units unchanged (0.961 -> 0.964).
Examples it got right on lines nobody corrected: 想好了 "Nghĩ kỹ chưa?" (was "Nghĩ kỹ rồi?"),
那就这个周末吧... "Thế thì cuối tuần này đi" (was "... nhé ... rồi đính hôn luôn").

## Tempo inside a line: one rate per re-timed line

The reviewer: "some lines go fast, then slow, because of the speed adjustment". Only the
re-timed lines change speed (M11, [m11-phrase-timing.md](m11-phrase-timing.md)): the 312 others
were placed at the engine's own pace (clip / placed length 1.000 at p5 and p95). M11 cut 172
lines at the actor's pauses and gave each stretch its own rate between 0.87 and 1.15; their
length changed by 0.74x-1.39x (p5-p95), 95 of them outside 0.9-1.1.

Now the whole take plays at one rate, within `timing.phrase_rate` 0.9-1.1 of the engine's own
pace (the fit's stretch included): the pauses still move to the actor's, and a stretch that ends
before its phrase leaves a longer pause instead of being slowed to fill it.

## Tempo and emotion: the dub did not follow the actor

The reviewer: "an angry line is fast in the original, the dub is flat and at the same tempo".
Per line, the actor's rate (source characters per second of the slot) and the dub's (syllables
per second of speech), both against the speaker's median, 203 lines of the main speakers:
correlation 0.018. Where the actor spoke 1.45x faster than usual, the dub was 1.00x its usual;
the actor's p90/p10 spread 2.13, the dub's 1.31. The length plan used one rate
(Langpack.units_per_s) for every line, so a fast line got a shorter translation read at the
usual rate. The delivery follows the actor little too (correlation with the source line,
before -> now: pitch range 0.003 -> 0.044, energy 0.198 -> 0.124, emotion2vec cos 0.140 -> 0.121).

Now (`dub.ops.pace`) a line is planned at the actor's pace in it, (their rate in the line / their
median) ** 0.7 within 0.85-1.25 (`timing.pace_follow`, `timing.pace_range`), the actor's rate
measured on the speech the voice activity detector found in the slot: the translator gets room
for more syllables, the engine is asked for a faster reading, a rewrite starts only above
rate_p95 times the pace. `timing.min_rate` stays the absolute floor.
