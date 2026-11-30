# Why some dub lines sound foreign: the length of a cross-lingual reference

Some lines of the 38-minute zh drama's Vietnamese dub sound "lơ lớ": Vietnamese said with a
foreign accent. The suspicion was that the voice references (clips of each actor, which the
TTS clones) were too short. Measured, it is the other way round: the longer the Chinese
reference, the more Chinese the Vietnamese.

## Measure

`experiments/ref_accent.py` voices the same 10 lines (8-20 syllables) of each of the four main
speakers (S2, S5, S1, S4), 2 seeds each, with OmniVoice (language `vi`, same planned length)
and the reference changed. Per take:
- p(vi): Whisper large-v3's probability that the take is Vietnamese (`asr.transcribe`,
  `detect_only`, which now returns the five likeliest languages). A native Vietnamese voice
  scores 0.999, so a lower p(vi) is a take that sounds less Vietnamese;
- CER of PhoWhisper's transcript; voice similarity to the speaker (ECAPA, the QA gate's
  sim_ratio: 1.0 = as close as the actor's own lines); DNSMOS OVRL (on the laptop).

| Reference | Length | p(vi) | p(vi) < 0.9 | heard as another language | CER | similarity | OVRL |
|---|---:|---:|---:|---:|---:|---:|---:|
| shortest clean clip | 2.8 s | 0.986 | 1% | 1 of 80 | 0.021 | 0.936 | 3.06 |
| clip near 5.5 s | 5.6 s | 0.778 | 31% | 14 | 0.035 | 0.966 | 3.02 |
| longest clean clip (as the dub's main reference) | 8.4 s | 0.627 | 42% | 29 | 0.065 | 1.011 | 3.05 |
| three longest joined | 23.7 s | 0.111 | 100% | 67 | 0.204 | 1.061 | 3.06 |
| Vietnamese self-reference (below) | 4.9 s | 0.997 | 0% | 0 | 0.019 | 0.911 | 2.99 |
| a native Vietnamese voice (control) | | 0.999 | 0% | 0 | 0.010 | 0.103 | 3.31 |
| VieNeu cloning the 8.4 s clip | 8.4 s | 0.992 | 0% | 0 | 0.075 | 0.817 | 3.12 |

p(vi) by speaker, from the shortest to the joined reference: S2 0.99 / 0.55 / 0.26 / 0.00,
S4 1.00 / 0.87 / 0.58 / 0.10, S1 0.96 / 0.87 / 0.81 / 0.12, S5 0.99 / 0.83 / 0.86 / 0.22.

OmniVoice clones by continuing its prompt (the reference audio and its transcript): the more
Chinese speech it is given, the more of the speaker it copies (similarity 0.94 -> 1.06) and the
more of the language too (p(zh) 0.004 -> 0.417, CER 0.021 -> 0.204). The dub's main references
are 5.5-9.6 s, and the lines voiced from 7-11 s references had the highest CER (0.035).

**Vietnamese self-reference**: four neutral Vietnamese sentences voiced from the speaker's
longest clip; the two that sound most Vietnamese (p(vi), CER <= 0.1) are joined into the new
reference. The lines voiced from it sound as Vietnamese as a native voice (p(vi) 0.997) and
stay close to the actor (similarity 0.911, against 0.936 for the short clip and 1.011 for the
long one).

The self-referenced voices stay their speakers (`experiments/ref_identity.py`: the closest of the
drama's 11 speaker centroids, ECAPA; gender and age from `audio.voice_profile`, against the
cast sheet):

| Voice | Closest to its own speaker | Margin over the next | Gender as cast |
|---|---:|---:|---:|
| short Chinese clip | 92% | +0.098 | 100% |
| long Chinese clip | 98% | +0.144 | 100% |
| Vietnamese self-reference | 95% | +0.118 | 100% |
| ... the self-references themselves (4) | 100% | +0.141 | 100% |
| a native Vietnamese voice (control) | 0% | -0.151 | 25% |

The confusions are the two mothers (S4 heard closer to S7: 2 takes of 20 with the long clip, 3
with the self-reference) and once S5 -> S10; the two young women S1 and S5 were never confused
with a self-reference.

## In the pipeline: `voice.self_ref`

`dub.ops.self_ref` and `_self_refs` in the pipeline (on by default, `configs/dub.yaml`). While
the script is translated, every clip a line is voiced from (each speaker's reference, and the
delivery clips of M12) says the langpack's eight `self_ref` sentences. A sentence is kept when
Whisper hears it as Vietnamese (p >= 0.98), the back-check hears its words (CER <= 0.1), its
voice is closer to its own speaker's centroid than to any other by 0.02, and the voice
classifier hears the cast sheet's gender. The two kept sentences closest to the actor, joined
(4.4-5.4 s), become the clip's reference with their Vietnamese text. A speaker's clip without
one is used as it is; a delivery clip without one is voiced as its speaker's reference. Only
engines with `caps.ref_accent` (OmniVoice) use them. The job writes `self_refs.json` (every
candidate and its checks) and `metrics.self_refs`.

A/B on the whole drama (`experiments/self_ref_ab.py`, DNSMOS on the laptop): final-profile
jobs with the same translations (every LLM call from the cache), measured on the 484 dubbed
clips that went into each dub. The third column adds the rate floor that came after (below):

| | Chinese references (before) | Vietnamese self-references | ... and the rate floor (now) |
|---|---:|---:|---:|
| p(vi), lines of 1.5 s or more (239 / 246 / 238) | 0.913 | 0.982 | 0.985 |
| ... of them with p(vi) < 0.9 | 32 (13%) | 5 (2%) | 3 (1%) |
| any line heard as another language | 87 | 62 | 62 |
| back-check CER (mean) | 0.025 | 0.015 | 0.015 |
| lines failing the QA gate | 16 | 5 | 5 |
| voice similarity to the actor (sim_ratio, mean) | 0.895 | 0.857 | 0.857 |
| ... p10 of the job | 0.722 | 0.674 | 0.667 |
| closest of the 11 speakers is its own | 88% | 89% | 89% |
| gender heard as cast | 93% | 93% | 93% |
| DNSMOS OVRL / SIG / BAK | 2.831 / 3.313 / 3.625 | 2.856 / 3.308 / 3.680 | 2.847 / 3.300 / 3.677 |
| pitch follows the source (f0 corr) | 0.093 | 0.169 | 0.185 |
| emotion follows the source (cos / label match) | 0.140 / 0.133 | 0.114 / 0.157 | 0.121 / 0.163 |
| lines starting more than 50 ms off their slot (onset error p95) | 18 (20 ms) | 27 (80 ms) | 24 (50 ms) |
| lines read slower than `timing.min_rate` 0.8, as the timing measures them | 32 | 43 | 0 |
| OmniVoice lines slower than 0.8 on the final audio (`experiments/slow_lines.py`) | 11 | 7 | 0 |

Per speaker, lines of 1.5 s or more, before -> now:

| Speaker | Lines | p(vi) | p(vi) < 0.9 | similarity |
|---|---:|---|---|---|
| S2 | 60 | 0.923 -> 0.993 | 10% -> 0% | 0.950 -> 0.891 |
| S5 | 53 | 0.927 -> 0.997 | 11% -> 0% | 0.893 -> 0.891 |
| S1 | 34 | 0.950 -> 0.999 | 6% -> 0% | 0.950 -> 0.885 |
| S4 | 20 | 0.866 -> 0.998 | 30% -> 0% | 0.964 -> 0.884 |
| S10 | 14 | 0.793 -> 0.796 | 29% -> 29% | 0.761 -> 0.785 |
| S7 | 9 | 0.977 -> 0.998 | 11% -> 0% | 0.765 -> 0.794 |

S10 has no self-reference: its voice is close to S5's and S4's, and no sentence was closer to
it than to them by 0.02. Lines under 1.5 s are left out of the p(vi) rows: Whisper's language
ID is unreliable there (p(vi) 0.673 before, 0.721 after; the QA gate's `lid_min_ms` is 1500).

The design came from two earlier A/B runs of the same jobs:
1. Four sentences, the two most Vietnamese kept, the silence pad calibrated again on the
   self-reference, and the speaker's shortest clean clip when no sentence passed: p(vi) 0.992,
   but similarity 0.810 (S2 and S4 had one passing sentence each, 2.3-2.7 s references), S2's
   pad went 135 -> 600 ms and OmniVoice filled it with speech (80 lines slower than 0.8, onset
   p95 100 ms), and S10's shortest clip made it closest to itself on 12% of its lines (56%).
2. Eight sentences, the closest to the actor kept, the pad calibrated on the speaker's clip
   kept, no short-clip fallback: similarity 0.848, slow lines 43; S10's references passed by
   0.002-0.017 and its lines were heard closest to S10 17% of the time (61% before). Hence the
   0.02 margin.

Building them (60 clips x 8 sentences, each checked) took 3.3-3.9 min on the RTX PRO 4500 with
the translation cached; in a fresh run they are built while the LLM translates.

Slow lines. With the self-references, 43 lines read slower than `timing.min_rate` (S2: 6 ->
25, mostly 0.77-0.80). The pad was not too long: the takes voiced from a self-reference carry
less silence than those from the Chinese clip (S2's speech came out 18 ms shorter than planned
at the median, against 60 ms), and many lines are planned right at the limit: S2's 25 slow
ones came out 24 ms longer than planned at the median. A take read slower than
`min_rate` is now sped up to it after trimming (`timing.fit_unit`, atempo; 1.03x at the
median, 1.15x at most). Measured on the final audio, pauses of 250 ms or more left out
(`experiments/slow_lines.py`): no OmniVoice line under 0.8 (0.803 at the lowest; 11 before
the self-references, 7 with them); those 41 sped-up lines scored DNSMOS OVRL +0.027 against
their slower takes. The 25 lines under 0.8 left are VieNeu's (the engine without duration
control voices the lines of 1-5 syllables), the same clips in all three dubs: a lone
"Không." lasts 300-600 ms against 213 ms at the average rate, and short lines read at the
average rate were understood 67% of the time against 96% at 1.6x longer (M8).

The "now" column also had M11 kept from slowing a piece of a line below `min_rate`, with the
floor taken from the line's placed rate (`min_rate / rate`). That rate counts the TTS's own
pauses as speech: the floor held back 85 re-timed lines, none of which read slower than 0.82
on the audio before, sped them up from 1.03 to 1.10 at the median and lowered their OVRL by
0.07 (the dub's from 2.856 to 2.847). M11's floor now measures the take's speech instead
(`PhraseReq.speech_max_ms`: the line at `min_rate`, silences shorter than the actor's pauses
joined in, as `slow_lines.py` measures it); judging by their audio with the self-references
alone (0.82 at the slowest), it should not bind on those 85 lines. Not run on the drama yet:
the network volume was full (each dub of it leaves a 436 MB mix behind).

The drama with M11's corrected floor, the blind listening test of the two dubs (it measured
the order the takes were heard in, not the dubs) and the next round: [m15-review-feedback.md](m15-review-feedback.md).
