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

## The accent in short lines: VieNeu cloning the Chinese clip

The reviewer: "Vietnamese said like a foreigner, mumbled ('đớt'), mostly in short lines; long
lines are clear". On the dub's own back-check (PhoWhisper), syllables heard with the right
letters and another tone: 2.1-2.3% in the lines of up to 6 syllables, 0.1-0.6% in OmniVoice's
longer lines; words misheard 1.4-3.9% against 1.0%. Those short lines (in slots up to 1.6 s)
were routed to VieNeu cloning the actor's Chinese clip (`short-line-vi`, M8: with the Chinese
references OmniVoice was understood on 35% of them, VieNeu on 64%); the self-references came
later and only reached OmniVoice.

`experiments/short_accent.py`: 100 of the drama's short lines (each speaker in proportion), 2
seeds, four ways:

| Voice | Heard exactly | Words wrong / syllable | Tone wrong / syllable | CER | Like the actor | Length / slot |
|---|---:|---:|---:|---:|---:|---:|
| VieNeu, the Chinese clip (the dub until now) | 55% | 15.7% | 1.3% | 0.134 | 0.632 | 1.06 |
| VieNeu, the Vietnamese self-reference | 68% | 9.4% | 2.2% | 0.081 | 0.600 | 1.07 |
| OmniVoice, the Vietnamese self-reference | 82% | 5.8% | 1.1% | 0.039 | 0.726 | 1.11 |
| a native Vietnamese voice (VieNeu's own, not the actor) | 84% | 3.6% | 1.7% | 0.025 | | 1.12 |

Same line and seed: OmniVoice heard exactly where VieNeu from the Chinese clip was not 61
times, the other way 10. Tone errors are alike in all four, the native voice's included: on a
second of speech the ASR confuses tones about as often whoever speaks. The accent the reviewer
heard is words said wrong. 6 OmniVoice takes failed: S10 has no self-reference.

Changed: `short-line-vi` is off, short lines go to OmniVoice (planned at 1.6x their linear
length as before), and VieNeu (still the accent retry) clones the self-reference
(`caps.ref_accent`).

A second listening kit for the reviewer (`nghe-cau-ngan`): 12 of these lines, the four voices
in a random order per line, each rated on its own scale (1 "lơ lớ, đớt" - 5 "như người Việt
nói"), the original line to compare, and one voice heard twice in 3 lines to measure how
consistent the ratings are.

## The drama dubbed again with all of it

The 38-minute drama with the style guides and the lessons, one rate per re-timed line, the
actor's pace, the short lines on OmniVoice, and two timing fixes the first run showed were
needed (below). A is the dub from the Chinese references, B4 the one before this round
(self-references and the rate floor), M15 now; the same measures as in
[accent-references.md](accent-references.md) (`experiments/self_ref_ab.py`; DNSMOS, the speech
per line and the tempo on the laptop):

| | A | B4 | M15 |
|---|---:|---:|---:|
| p(vi), lines of 1.5 s or more | 0.913 | 0.985 | 0.983 |
| ... of them with p(vi) < 0.9 | 32 | 3 | 6 |
| any line heard as another language | 87 | 62 | 52 |
| back-check CER (mean) | 0.025 | 0.015 | 0.013 |
| lines failing the QA gate | 16 | 5 | 6 |
| voice similarity to the actor (mean / p10) | 0.895 / 0.722 | 0.857 / 0.667 | 0.844 / 0.669 |
| closest of the 11 speakers is its own | 88% | 89% | 92% |
| DNSMOS OVRL / SIG / BAK | 2.831 / 3.313 / 3.625 | 2.847 / 3.300 / 3.677 | 2.895 / 3.314 / 3.730 |
| short lines (up to 6 syllables) heard exactly | 76% | 81% | 84% |
| lines of 7+ syllables read slower than 0.8 (audio) | 6 | 0 | 1 |
| lines not re-timed, sped up more than 1.1x | | 2 of 312 | 3 of 254 |
| re-timed lines (M11), the most their pieces' rates differ | 0.87-1.15 each | | 1.05 |
| lines starting more than 50 ms off their slot (onset p95) | 18 (20 ms) | 24 (50 ms) | 54 (140 ms) |
| lines past their room (overflow) | | 1 | 6 |

The short lines' gain in the job (81% -> 84%) is smaller than in the experiment (55% -> 82%):
the job keeps the best of 3 takes heard by the QA gate, which already rescued most of VieNeu's.
The onset error grew: short lines planned at 1.6x their linear length now borrow the pause
before them (VieNeu read them shorter).

Two fixes the first run needed:
- an exact take is never planned longer than its line's room (`exact_target_ms(room_ms=)`):
  short lines in slots of 0.2-0.7 s came out longer than the room and were sped up afterwards,
  23 of 168 by more than 1.1x, up to 1.41x;
- the min_rate floor of a short line is measured against its planned length
  (`fit_unit(floor_ref_ms=)`): against the average rate it sped a lone "Không." or "Dạ."
  (360-380 ms, 266 at 0.8x the average) up by 1.3-1.4x (22 of 171 short lines). Only the floor:
  passing the planned length as the rate reference also made short lines look fast, and 148
  lines were rewritten (16 before) in the run that tried it.

The actor's pace, on lines of 8+ source characters (203): where the actor speaks at 1.2x their
median or more (51 lines), the dub is now placed at 1.03x the average rate against 0.89x
before (6% more syllables); where the actor speaks under 0.8x (39 lines), 0.84x against 0.86x:
fast and slow lines were 4% apart, now 23%. On the audio, though, the speech itself is only 2%
faster on those lines (syllables per second of speech, pauses of 250 ms or more left out): the
engine keeps its pace and shortens its pauses. The correlation between the actor's rate and
the dub's on the audio: 0.02 -> 0.10 (A's: 0.13).

Pitch from line to line follows the source a little in every dub (dub.ops.prosody.agreement,
on the original mix, short / long lines): A -0.04 / 0.04, B4 0.11 / 0.10, M15 -0.08 / 0.07. The
short lines lost what VieNeu's clone of each line's delivery clip carried. The job's own
measure (on the separated vocals): f0 0.185 -> -0.043, energy 0.124 -> 0.117, emotion2vec cos
0.121 -> 0.091. The reviewer's "flat" delivery is not solved by this round.

## Not done

- The delivery: every reference speaks the langpack's neutral sentences (the self-references,
  even those voiced from an angry delivery clip). Next: Vietnamese sentences of the clip's
  emotion for a delivery clip's self-reference, measured on emotion2vec agreement and pitch.
- The pace on the audio: a fast line gets more syllables and a shorter plan, but OmniVoice
  shortens its pauses before it speeds up its speech.
- The reviewer's ratings of the short-line kit (`nghe-cau-ngan`).

## Stability: voices cut off, and a regression gate

The reviewer, rating the short-line kit (`nghe-cau-ngan`, 12 lines rated 1-5 each, three hidden
repeats 0.67 apart on average): OmniVoice from the self-reference 4.33, a native voice 4.20,
VieNeu from the self-reference 3.92, VieNeu from the Chinese clip 3.75; OmniVoice better on 5
lines, the same on 7, worse on none. And: "some lines are cut too early, the voice is lost".
Two of the kit's OmniVoice takes ended at full voice ("Được thôi", "Lục Thần": 0 dB under
their peak in the last 30 ms), as did "Giờ sao rồi?" and "Em không cần" in the drama's dub,
whose back-check still heard every word: the tail check (`qa.tail_min`, on the ASR) passes them.

`media.end_level` measures the last 30 ms of a clip against its loudest 10 ms. Every placed line
is measured (`cut_off` in metrics.json); with `qa.cut_retake`, an exact engine's take within
`qa.cut_end_db` (-20 dB) fails, loses to any uncut take, and its retakes are asked 25% more time
(`retake_longer`). Each placement also carries its `tempo`: the fit's stretch times the
re-timing's rate (`tempo_over_1_1`, `tempo_under_0_9`).

`dub eval` (src/dub/eval.py, configs/eval.yaml): short excerpts dubbed with the final profile
on the pod, measured from their job (QA failures, CER p95, likeness, cut-off lines, tempo
outside 0.9-1.1, slow lines, overflow, onset p95, untranslated lines, rising statements),
saved as this machine's baseline or compared with it; a measure worse than its tolerance fails
(exit 1). Five public cases from Wikimedia Commons (English address, Chinese interview,
Japanese conversation, Spanish spontaneous speech, a Vietnamese documentary into English) and
your own in `eval.local.yaml` (here: 3 minutes of the drama, the cartoon, the short drama).
Run on the same commit twice, it gave the same numbers.

The cut-off retake, measured with it (8 excerpts, 211 lines, the same measures):

| | cut off | played over 1.1x | under 0.9x | QA failures |
|---|---:|---:|---:|---:|
| no retake | 23 | 6 | 8 | 14 |
| retake with 25% more time (kept) | 6 | 16 | 7 | 18 |
| ... and rewrite a line squeezed past 1.1x (reverted) | 9 | 11 | 11 | 16 |

Without the retake 12 of the 20 English lines (Vietnamese documentary into English) end at full
voice; with it 2, but 10 are then squeezed into their room at 1.22-1.25x. Shortening those by
the LLM fixed some English lines and broke Japanese ones (cut off 1 -> 5), so it was reverted.
Open: English lines need more time than the plan gives OmniVoice (`units_per_s` 4.2 for en, or
its voices' silence pad).

The 38-minute drama dubbed again with the cut-off retake (the video in `video dài.dub-m15`):
lines ending at full voice 19 -> 7 (the same measure as above, on the placed clips), "Giờ sao
rồi?" and "Em không cần" no longer among them (the second voiced from a retake given more
time; 4 lines are). The tempo counts take 0.01 of slack: the re-timing sits at its 0.9 floor
by design and millisecond rounding put 25 lines at 0.895-0.899; 2 lines are under 0.89.

## Sayings: 成语 and 俗语 as Vietnamese thành ngữ (2026-12-04)

The owner asked whether the translator uses the sayings of spoken Vietnamese ("rượu mời không
uống lại muốn uống rượu phạt" for 敬酒不吃吃罚酒), without overdoing it. The guides said only
"an idiom becomes the target language's idiom". `experiments/idiom_probe.py`: 32 drama lines in
5 scenes (modern office, family, romance; a period drama), 11 sayings named in the new guide,
10 not named in it, a false friend, 11 plain lines; the old guide twice, the new one three times:

| | old guide | new guide |
|---|---|---|
| a Vietnamese saying for a source saying (21 lines) | nearly always (the model knows them) | the same |
| 亡羊补牢，犹未为晚 (it is not too late to fix) as "mất bò mới lo làm chuồng" (blame for acting late) | 2 of 2 | 0 of 3 |
| two sayings stacked in one line (船到桥头自然直 + a calque of 车到山前必有路) | 2 of 2 | 0 of 3 |
| a saying with another point (偷鸡不成蚀把米 as "tham bát bỏ mâm") | 1 of 2 | 0 of 3 |
| a saying added to a plain line (11 lines) | 0 | 0 |

On the 38-minute drama translated again with each guide (`experiments/style_ab.py` with
NAME=CONFIGS arms, a blind judge listing the lines that hold a saying): 2 and 5 of 484 lines,
each for an idiomatic source phrase (吃饭的家伙 "cần câu cơm", 你跑不了 "anh chạy đằng trời",
怀着孩子到处出差 "bụng mang dạ chửa đi công tác khắp nơi"); the reviewer's patterns equal.
Eval: the four cut-offs and zh-short-drama's 7 overflows flagged are within each case's own
history (ja-conversation and es-spontaneous have 1 cut-off in most runs, zh-short-drama
overflow 3-12); none of the cut-off lines holds a saying. That run is the baseline now
(the one before: `baseline_1204_1320.json`).
