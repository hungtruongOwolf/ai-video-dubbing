# M14: Meaning first

The translator never matched words one for one: each line's length came from its time. The
translator was told the seconds of the slot and how many syllables a natural reading of them
holds, so a slow line got more Vietnamese per Chinese character than a fast one (0.82 to 1.5
syllables per character on the drama, p10 to p90, for actors speaking 2.3 to 6.2 characters a
second). Each line also came in three wordings (short, target, long), and the timing could
start a line 200 ms early, end it 500 ms late and speed it up to 1.2 times.

What was still rigid:
- The translator and the variant picker saw the slot alone, not the pauses around it.
- The picker predicted each wording's length at a fixed rate. When the target looked too
  long, the short wording was voiced; it filled the slot, so the target was never tried.

On the drama, 21 of 95 lines were shortened or sped up:
- 17 were back-to-back dialogue (the next line starts 60 ms after), where no time exists:
  Chinese carries a meaning in every syllable, Vietnamese needs particles ("多少钱" in 0.42 s
  became "Bao nhiêu ạ?" for "Được bao nhiêu tiền ạ?", clear in the scene).
- 2 lost meaning while 520-730 ms of silence followed them: "Anh ta **bảo** chỉ nói một câu
  **thôi**" (he said he would only say one sentence) became "Anh ta chỉ nói một câu" (he only
  said one sentence), and "Hôm nay thiếu gia **còn** chưa bú no" lost "still".
- 1 short wording made a sum misheard: "một năm mười hai lạng" (twelve taels a year) became
  "năm mười hai lạng", heard as fifty-two taels; the prompt warns of exactly this hazard.

## How it works

1. **A line's room** (`timing.room_ms`): its slot plus its own half of the pause on each side
   (minus the 120 ms minimum pause), within the early-start and late-end limits; the start
   and the end of the media lend all their gap. The bounded ripple of the placement lends
   each line at least that half, whatever its neighbour needs, so the room never promises
   more than the placement gives, and it is known before anything is translated.
2. **The full wording first** (`timing.variant_room`): the target is voiced when it fits the
   room (at up to the 1.10 speed-up the timing allows); the short one only when it does not.
   When a short wording was voiced and measured, its full wording may replace it even when it
   ends farther from the slot's length, as long as it stays in the room.
3. **The translator is told the room** (`translate.room_hint`, prompt `mt_translate.v3`): a
   line whose pauses hold at least one more syllable gets `max_units`. The target may run up
   to it when the meaning needs it (who said it, a number, a name, a negation, "still",
   "only", a reason), never to pad.
4. **A meaning check of short wordings** (final profile, `translate.check_short`, op
   `mt.check_short`, prompt `mt_check_short.v1`): one LLM call per 60 lines checks every short
   wording against its target, with the lines around it as context. A short is rejected when
   it drops or changes a number, a name or a vocative, a negation, a question, who did or said
   something, a word that changes the claim ("still", "only", "again"), the forms of address,
   or when it can be misheard. A rejected short is replaced by the checker's corrected one
   when that is shorter than the target and keeps the forms of address, else by the target
   (the timing then speeds it up, rewrites it or lets it run into its room).

`units.json` records each replaced short (`short_check`: was, problem, now); `metrics.json`
counts the variants voiced (`variants`) and the shorts checked, flagged and corrected.

## Measured

Same translations as M13's default run (prompt v2: the translation calls are cache hits), on
the pod, `--profile final`. The windows are 250 ms windows inside each dubbed line's slot or
take, where one mix is 10 dB louder than the other (the same music bed is in both). This is a
rebuilt measure (the M11 script was lost), so its counts are not those of M11-M13; both
columns use it.

| Drama (89 dubbed lines) | M13 | **M14** |
|---|---:|---:|
| Lines voiced from another wording | | 5 |
| Short wordings checked / rejected / corrected by the checker | | 83 / 9 / 6 |
| Lines voiced from a short wording | 13 | 9 |
| The three known meaning losses | 3 | **0** |
| QA passed | 0.966 | 0.966 |
| Back-check CER p95 | 0.143 | 0.143 |
| Pitch follows the source (correlation) | 0.45 | 0.45 |
| Emotion follows the source (`emotion_cos`) | 0.24 | 0.26 |
| Lines over their slot (overflow) | 3 | 3 |
| Lines ending more than 150 ms after their slot | 4 | 6 |
| Onset error p95 | 150 ms | 190 ms |
| Dub silent while the actor speaks, in the take / after it | 116 / 36 | 115 / 36 |
| Dub speaking over a silent actor | 144 | 145 |

The five lines:
- "一年十二两" (51.5 s): "năm mười hai lạng" (heard as 52) -> "**một** năm mười hai lạng".
- "今日少爷还没吃饱" (174.7 s): "chưa bú no" -> "**còn** chưa bú no", ending 370 ms into
  the pause after it (its short one had been planned 2234 ms and spoke in 1580: the full one
  was tried at that pace).
- "他说就说一句话" (246.0 s): "Anh ta chỉ nói một câu" -> "Anh ta **bảo** chỉ nói một câu
  **thôi**", 166 ms into the 730 ms pause after it.
- "我怎么听说这么小的娃光吃米糊" (79.7 s): "Anh nghe nói bé thế này chỉ ăn bột gạo thôi à?"
  -> "**Sao** anh nghe nói bé nhỏ thế **mà** chỉ ăn bột gạo?" (the surprise of "怎么" kept).
- "我想着" (210.8 s): "Em đang nghĩ là" -> "Em cứ đang nghĩ là": the target came first, left a
  third of its slot silent, and the long wording filled it (the M10 rule). The one change that
  adds nothing.

The cartoon (10 dubbed lines) has pauses everywhere: no line needed its short wording, the
checker rejected none of its 8, and its dub is unchanged.

What it costs: two lines end 166 and 370 ms after the actor stops, in a pause, and one LLM call
per 60 lines (two on the drama, about 23 s, while the first lines are already being voiced).

## Three things found on the way

- **The room hint to the translator did almost nothing.** With `max_units` (prompt v3) the
  drama's targets were as long as before (877 -> 859 syllables; on the 48 lines with room,
  467 -> 468), and the targets over their slot on those lines went from 4 to 7. But every line
  was translated again, and a new translation moves the delivery measures by itself: in
  Vietnamese the tones of the words set much of a line's pitch, so the pitch agreement went
  0.45 -> 0.31 and the emotion agreement 0.24 -> 0.15 with M14's choices turned off, on the new
  translations alone. The hint is off by default (`translate.room_hint`; to try it, use it
  with `mt_translate.v3.md`). A comparison of pitch or emotion agreement across two
  translation sets says little; within one set (M12, M13, here) it holds.
- **A full wording overran by a second.** The first version let a short line's full wording
  replace it even when it ran past the room ("Làm vú nuôi có vất vả không?", 2 s in a 840 ms
  slot, ending 1022 ms late). It now replaces it only without an overflow.
- **`dub up` gave up on a full machine.** Runpod answered "This machine does not have the
  resources to deploy your pod", which was not read as out of stock: the next GPU of the list
  was never tried. It is now.

A source note: the drama must be dubbed from its video. Its audio alone, extracted again, has
another content key, so the burned-in subtitles read from the picture (219 cues) are not found
and the segmentation differs (58 units instead of 95).

## Not done

- **Lines on screen or off it** (the speaker's mouth visible, shot cuts): where nobody sees the
  mouth, a line may run longer. Waits for test videos with close-ups.
- **Back-to-back dialogue** still has no time to spare: 9 lines keep a short wording, checked.
- **Rewrites are not meaning-checked**: a shortening rewrite (5 on the drama) is checked for
  the forms of address only.
- The checker can reject a short whose loss it describes as harmless ("em gầy rồi" for "em
  gầy đi nhiều rồi", once on the drama); that line was voiced from its long wording anyway.
