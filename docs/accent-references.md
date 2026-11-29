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

Not done yet: a reference choice in the pipeline (short clips or self-references, also for the
delivery-matched clips of M12) and its A/B on the whole drama.
