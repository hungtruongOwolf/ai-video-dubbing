# M11: Phrase timing

A dubbed line used to be one take fitted to its slot as a whole. The TTS paused at its own
places, a comma or between two sentences, and spoke on through the actor's pauses. After M10,
the drama still had 112 windows of 250 ms where the dub was silent while the actor spoke,
inside lines whose level matched the original's (median -1.2 dB). Each one is a mouth moving
with no voice.

## How it works (`dub.ops.phrases`)

The fix works on the signal only. No new translation and no new take: the cache and the takes
the QA gate passed are kept.

1. **The actor's phrases.** Speech regions of the separated vocals inside the slot (the job's
   VAD, 10 ms), joined across pauses shorter than 250 ms.
2. **The take's cut points.** Silences of the take of at least 80 ms. A cut there never splits
   a syllable: a stop consonant's closure is shorter.
3. **Matching.** Each pause of the actor is matched to the take's silence at the same share of
   speech. The matching is monotonic (dynamic programming) and allows a shift of at most 0.15.
   A silence of 150 ms or more is preferred: it is a real break. A pause with no silence near
   it stays unmatched.
4. **Re-timing.** The take is cut at the matched silences. Each group of pieces starts where
   its phrase of the actor starts and is sped up or slowed down, within 0.87-1.15, to end
   where the phrase ends.
5. **Long pauses the actor speaks through.** A silence of the take that matched no pause and
   is longer than 220 ms is shortened to 100 ms.

The line keeps its onset, which the timing fit placed. It never ends later than before or later
than its slot. Each piece is stretched with the same engine as the whole take (rubberband),
with 5 ms fades at the cuts.

**Heard again.** A re-timed take goes through the back-check and the voice check again. If a
take that was heard right is no longer heard right, the line keeps its take as it was. That
happened to 2 of the drama's 37 re-timed lines and 1 of the cartoon's 4. The subtitles and
word times use what the second back-check heard.

`units.json` flags the re-timed lines (`phrases`). `metrics.json` counts them:
`phrase_lines`, `phrase_pauses_matched`, `phrase_pauses_shortened`, `phrase_reverted`. In
`dub.yaml`: `timing.phrase_align`, `phrase_pause_ms`, `phrase_rate`.

## Measured

Each count is a 250 ms window inside a dubbed line's slot, comparing the dub with the original
(both are mixed with the same music bed, so only the voice differs). Same translations and
takes in every column.

| Drama (89 lines) | M10 follow-up | Phrase timing |
|---|---:|---:|
| Dub silent while the actor speaks, during the line | 112 | **63** |
| Dub silent after the line ended, the actor still speaking | 67 | 56 |
| Dub speaking over a silent actor | 151 | 134 |
| Mean sync error (take vs slot) | 292 ms | 263 ms |
| Lines re-timed / pauses matched / pauses shortened | | 35 / 20 / 59 |
| QA passed | 0.966 | 0.966 |

| Cartoon (10 dubbed lines) | M10 follow-up | Phrase timing |
|---|---:|---:|
| Windows under the original by 10 dB or more (whole video) | 15 (3.75 s) | **10 (2.5 s)** |
| Mean sync error | 271 ms | 190 ms |

The drama's remaining windows are spread over long lines (7-11 s) with many phrases. The most
are in a grieving line ("A Đậu mất rồi...") where the actor sobs louder than the dub speaks.
That is the emotion of the voice, not its timing (see M10, references chosen by emotion).

## Not done

- **Phrases cut at word boundaries.** Cut points are silences only. A pause of the actor where
  the take has no silence (no comma) stays unmatched. The back-check's word times could add
  cut points between words.
- **Phrase-aware translation.** The LLM could mark where its wording breaks, phrase for phrase
  with the source, so the dub's pauses fall where the actor's do by meaning, not by share of
  speech.
- **A wider shift for long lines** (0.15 now). Untested.

## Correction (2026-11-30): the stretch made voices robotic

On the 38-minute drama the dub sounded robotic and noisy ("like a radio"). Scored with DNSMOS
P.835 (Microsoft; SIG speech distortion, BAK background noise, OVRL overall, 1-5), the 151
lines warped by this milestone scored OVRL 2.52 against 2.76 for untouched takes, and every
dub line scored below the reference clip it was cloned from (2.68 against 3.09; the noise did
not come from the references: correlation 0.07).

A controlled test on 80 untouched lines, the same lines before and after a stretch:

| Stretch | OVRL change | Lines worse by > 0.1 |
|---|---:|---:|
| rubberband, pitchq=quality, transients=smooth (as used), 0.87x | -0.40 | 78% |
| same, 1.15x | -0.56 | 88% |
| same, 0.95x | -0.27 | 70% |
| rubberband, transients=crisp, formant preserved, 0.87x | -0.10 | 42% |
| atempo (WSOLA), 0.87x | +0.15 | 9% |
| atempo (WSOLA), 1.15x | +0.05 | 18% |

The voice is now stretched with atempo (`timing.stretch_engine`), and an exact engine is never
asked to read slower than 0.8x the average rate (`timing.min_rate`; short lines planned 1.6x
longer had been read at down to 0.55x). The drama again, same translations:

| | Before | After |
|---|---:|---:|
| DNSMOS OVRL, all 484 voiced lines | 2.68 | 2.83 |
| ... the 151 lines that were phrase-warped | 2.52 | 2.97 (85% better by > 0.1) |
| ... OmniVoice lines longer than 2.5 s | | 3.10 (their references: 3.09) |
| Lines read slower than 0.7x / 0.8x the average rate | 24 / 55 | 0 / 32 |

The 32 lines still under 0.8x (0.73 at the lowest) come out longer than asked: the voice's own
silence is added to the request. Since then a take read slower than `min_rate` is sped up to it
after trimming: no OmniVoice line under 0.8x on the drama, measured on the final audio. The
re-timing does not slow the take's speech past the line's length at `min_rate` either
(`PhraseReq.speech_max_ms`; see
[accent-references.md](accent-references.md#in-the-pipeline-voiceself_ref)). VieNeu and OmniVoice score the same at the same line length
(VieNeu's lower mean comes from voicing the short lines, which DNSMOS scores lower for both).
Statements ending in a level or falling tone rise by more than 1.5 semitones at their end in
13% of the lines, with either engine and either reference, before and after: not the stretch
and not the references.

### Statements that rise at their end

That rise comes from the TTS itself, so the QA gate now checks it (`dub.ops.intonation`,
`qa.end_rise_max_st`): a statement (a line ending with a full stop) whose last syllable has a
level or falling tone (ngang, huyền, nặng) fails a take that rises more than 2 semitones over
its last 300 ms of voice, and the final profile tries another seed. The pitch tracker's
errors are cleaned first: 4 of the first 13 "rises" were octave jumps or spikes of 400-500 Hz
in the last frames, read as 11-15 semitones. Cleaned, the level statements of the drama change
by -0.75 semitones at the median, and the statements ending in a rising tone (sắc, ngã) by
+2.24: the measure tells the tones apart.

The drama again (20 more syntheses, 189 s on the pod):

| | Before | After |
|---|---:|---:|
| Level statements rising > 2 semitones at their end | 12 of 151 | 0 of 146 |
| ... their median change | -0.75 | -0.95 |
| DNSMOS OVRL of the 15 lines with a new take | 2.85 | 3.01 |
| Back-check CER of those lines | 0.021 | 0.015 |
