# M16: English self-references, and candidate engines for natural Vietnamese

Two requests of 2026-11-30: finish the open English issue of M15 (lines of the vi->en eval
case cut off, then played 1.22-1.25x fast), and try other models for a more natural cloned
Vietnamese voice (the owner named hynt/F5-TTS-Vietnamese-ViVoice).

## English: the reference, not the planned rate

`experiments/en_cut.py`: the 20 English lines of the eval's `vi-documentary` case voiced by
OmniVoice from two references, at f x the planned length (units / 4.2 per s) and at OmniVoice's
own length, 2 seeds; a take is cut off when its last 30 ms are above `qa.cut_end_db` (-20 dB).

| Reference | own length | f 1.0 | 1.15 | 1.3 | 1.5 |
|---|---|---|---|---|---|
| the Vietnamese narrator's clip (the dub's) | 22/40 | 29/40 | 19/40 | 13/40 | 12/40 |
| a native English speaker (en-address case) | 0/40 | 0/40 | 0/40 | 0/40 | 0/40 |

Cloned from the narrator, OmniVoice speaks English to the very end of whatever length it is
given (the last word is heard in 88 of 95 "cut" takes, its decay truncated at -10..-20 dB), so
the M15 retake 1.25x longer did not help: it only made the line play 1.22-1.25x fast. It also
read numbers in Vietnamese ("496,021,000 VND" heard as "Vũ Ham Đần Giá 16"). The English rate
of 4.2/s is fine: the native voice was never cut, even at f 1.0.

Fix: `self_ref` sentences in configs/langpacks/en.yaml, so an English dub clones the actor's
voice saying English (voice.self_ref, as for Vietnamese since M14). `dub eval`, vi-documentary
(20 lines; the other seven cases unchanged):

| | before | after |
|---|---|---|
| cut off | 2 | 0 |
| retaken longer | 9 | 0 |
| played over 1.1x | 10 | 1 |
| QA failed | 3 | 0 |
| likeness (sim_ratio p50) | 0.850 | 0.767 |
| CER p95 | 0.072 | 0.122 |

The CER rise is Vietnamese names said the English way ("Phổ Lại" heard "Four Light"). The
trade-off is the one chosen for Vietnamese; the owner kept it, and the eval baseline was saved
with it.

## Candidate engines for Vietnamese

Survey (model cards and repositories, 2026-11-30): only OmniVoice fine-tunes and F5/ZipVoice
fine-tunes clone Vietnamese with an exact length, which the timing needs.

| Model | Data | Exact length | Licence | Status here |
|---|---|---|---|---|
| hynt/F5-TTS-Vietnamese-ViVoice, 6000 h checkpoint (2026-11) | Vietnamese | yes (`duration` in frames) | CC BY-NC-SA 4.0 | `f5_vi_vivoice`, candidate |
| kjanh/KhanhTTS-OmniVoice | ~1500 h vi + en | yes (OmniVoice) | Apache-2.0 card, NC base | `khanhtts_omnivoice`, candidate |
| g-group-ai-lab/g-omnivoice | not stated | yes (OmniVoice) | gated on Hugging Face | needs the owner's HF token |
| contextboxai/ViZipvoice | ~6500 h vi + 500 h en | through `model.sample` only | Apache-2.0 | not wired |
| openbmb/VoxCPM2 | 30 languages | no | Apache-2.0 | not wired |

`dub.providers.tts_f5` asks F5 for the reference's frames plus the frames of the line, so the
new speech has the requested length exactly; F5 needs the reference's transcript and a
Vietnamese reference, i.e. the self-reference. Both candidates download their weights to the
pod's container disk (`cache_dir`): the 60 GB volume hit its quota installing the f5 env (the
owner approved evicting audio older than 12 h again: 4.6 GB freed).

`experiments/tts_ab.py` voices 48 lines of a drama dub with omni / khanh / f5 / f5 at its own
length, from the same self-references and lengths; `tools/exp_jobs.py` turns its takes
into job folders for `tools/listening_kit.py` and `tools/compare_jobs.py --dnsmos`.

### Results (48 lines of the zh drama's 3-minute eval excerpt, one seed)

The 38-minute drama's self-references were evicted by the gc, so the lines come from the eval
excerpt (`zh-drama`, dubbed the same day). Same translations, prompts (the Vietnamese
self-references) and requested lengths (the dub's clip, + 250 ms for OmniVoice's lead silence).

| Engine | CER | p(vi) | sim_ratio | cut off | speech / dub clip | DNSMOS OVRL |
|---|---|---|---|---|---|---|
| the dub's own clips (OmniVoice) | - | - | - | - | - | 3.038 |
| omni: OmniVoice | 0.010 | 0.877 | 0.733 | 4 | 1.04 | 3.039 |
| khanh: KhanhTTS | 0.022 | 0.874 | 0.759 | 0 | 1.05 | 3.055 |
| f5: F5 Vietnamese 6000 h | 0.043 | 0.924 | 0.754 | 3 | 0.78 | 2.852 |
| f5_free: F5 at its own length | 0.074 | 0.880 | 0.768 | 10 | 0.70 | 2.750 |

- F5 sounds the most Vietnamese to Whisper (p(vi) +0.05) but says more words wrong and its
  audio scores 0.19 lower on DNSMOS; asked for the dub's length it leaves ~22% of it silent
  (its own reading is 30% shorter than the dub's clips).
- KhanhTTS is OmniVoice within noise on every measure (likeness +0.026, no cut-off, DNSMOS
  +0.016).
- Two bugs on the way: the fork's DiT defaults to the v1 architecture (F5 spoke fluent
  Vietnamese of other words, CER 0.99, until `text_mask_padding: False, pe_attn_head: 1`), and
  its numpy<=1.26.4 pin needs datasets 3.6 / pyarrow 17.
- Naturalness, the owner's ears (blind kit: 14 lines x 3 engines in random order, rated 1-5
  each, 3 hidden repeats; key in dub-workspace/kits/giong-moi.key.json):

  | Engine | mean | ratings |
  |---|---|---|
  | OmniVoice | 4.79 | 14 |
  | KhanhTTS | 4.75 | 16 |
  | F5 | 4.60 (4.86 without line 13) | 15 |

  The repeats were rated identically (mean difference 0.00). Almost every take got a 4 or a 5:
  on single lines the three sound native and the differences (<= 0.2) are within what 14
  ratings can tell apart. F5's only low rating is line 13, "Sao?" in a 300 ms slot: F5 said
  something else, cut off at full voice (CER 1.0, end -4 dB; at its own length it invented a
  sentence) - the fork's known short-line failure (its issue #9).

- G-OmniVoice (gated; run 2026-12-02 once the owner's Hugging Face token was a Runpod secret),
  same 48 lines, prompts and lengths: CER 0.021, p(vi) 0.887, sim_ratio 0.717, cut off 0,
  speech / dub clip 1.03, DNSMOS OVRL 2.977 - OmniVoice within noise again (likeness -0.016,
  DNSMOS -0.06), despite its card's 3x lower Vietnamese WER (on its own test set). Not added to
  the listening kit: nothing in the measures sets it apart.

**Decision: OmniVoice stays.** No candidate beats it by ear or by measure; F5 would need its
short lines routed elsewhere and loses 0.19 DNSMOS; KhanhTTS equals it. The candidates stay
`status: candidate` for later checkpoints. Since single lines already rate 4.8/5, what still
sounds "not quite natural" in a whole dub is more likely the delivery across lines (emotion,
pace: M15's open items) than the voice engine.

## A cliff in the self-references (fixed)

Re-dubbing the 38-minute drama on 2026-12-02 (its audio had been evicted by the gc) gave 24
QA failures where the run before gave 10, with the same code for Vietnamese. 20 of them were
the lead's (S2): none of his eight self-reference sentences reached p(vi) 0.98 this time
(0.94-0.98, CER 0; 0.99 in the run before, same seed: OmniVoice's batches are not bit-exact),
so his lines were cloned from the Chinese clip again. A threshold had turned a 0.002 difference
into 20 failed lines.

Now, when no candidate passes, the best ones that failed only on the language are kept from
p(vi) 0.9 up (`voice.self_ref_lid_floor`, `dub.ops.self_ref.pick_relaxed`; the row is marked
`relaxed`). Same drama, re-run:

| | run before | the cliff | relaxed pick |
|---|---|---|---|
| QA failed | 10 | 24 | **11** |
| back-check CER p95 | 0.091 | 0.125 | 0.111 |
| likeness p50 | 0.850 | 0.859 | 0.842 |
| pitch follows the actor (corr.) | -0.04 | 0.10 | -0.01 |
| emotion follows the actor (cos) | 0.10 | 0.14 | 0.13 |

The run with S2 cloned from his Chinese clip followed the actors' pitch and emotion better:
the neutral self-reference sentences flatten the delivery they are cloned from (the emotion
experiment below).

## Emotion self-references (experiment)

`experiments/emo_ref.py` on the re-dubbed drama: 136 lines whose source emotion is clear
(emotion2vec, a class other than neutral at 0.5 or more) and 40 neutral ones, voiced by
OmniVoice from the same text, length and seed with three prompts. 24 of the 46 clips those
lines use have a clear emotion of their own (11 happy, 7 angry, 5 sad, 1 fearful); for those,
`emo` is the clip saying the langpack's `self_ref_emotion` sentences of its emotion (the two
most in that emotion among those at p(vi) >= 0.98 and CER <= 0.1, joined). All 24 were built.

On the 69 lines voiced from those clips:

| Prompt | p(source emotion) | same top emotion | pitch range (st) | p(vi) | CER | likeness |
|---|---|---|---|---|---|---|
| self: neutral self-reference (now) | 0.247 | 0.26 | 6.25 | **0.983** | **0.005** | 0.801 |
| emo: emotion self-reference | 0.314 | 0.31 | 6.37 | 0.950 | 0.018 | 0.749 |
| clip: the Chinese clip itself | **0.344** | **0.40** | 5.95 | 0.694 | 0.106 | **0.882** |

On all 176 lines: emotion_cos 0.074 / 0.095 / 0.143, label match 0.20 / 0.20 / 0.27, pitch
correlation -0.02 / 0.02 / -0.08 (self / emo / clip). The other 107 lines are the same prompt
in `self` and `emo` and differ only by OmniVoice's run-to-run noise.

- The neutral sentences do flatten: the clip itself carries the most emotion, and its accent
  (p(vi) 0.69) is why the self-references exist.
- The emotion sentences win back about 70% of the gap in emotion (0.247 -> 0.314 of 0.344)
  at a small cost in accent and words, and a larger one in likeness (-0.05).
- Many kept angry sentences did not sound angry to emotion2vec (0.10-0.20): only an emotion
  reference that is itself in its emotion should replace the neutral one.
- The measure is emotion2vec, the same model that picks the clips. The owner's ears decided:
  blind kit `nghe-cam-xuc` (14 of the 69 lines, A = now, B = emotion reference, 3 hidden
  repeats; key dub-workspace/kits/cam-xuc.key.json), "does the dub keep the actor's emotion",
  1-5: **A 3.73, B 4.75**; B better on 9 lines, equal on 3, worse on 2; the repeats rated
  identically. emotion2vec's own probability of the reference's emotion did not predict the
  ears: B won lines whose reference scored ~0 ("Thần ơi.", sad reference at 0.0: 5 vs 3). The
  two losses were lines voiced from a clip in another emotion than the line (a happy line from
  a sad clip): the clip choice, not the reference.

### In the pipeline

`voice.self_ref_emotion` (on): a delivery clip whose own line has a clear emotion says the
langpack's `self_ref_emotion` sentences of that emotion, voiced after the neutral ones (whose
cache keys stay); of those that pass the usual checks, the two most in their emotion are
joined, with no floor on that probability (the ears above); none passing: the neutral pick,
then the relaxed one. Main references stay neutral: they voice every ordinary line of their
speaker (in the experiment 3 main references got an emotion reference, 6 of the 69 lines).
`self_refs.json` rows carry `emotion`; `metrics.self_refs.delivery.in_emotion` counts them.

The 38-minute drama, same translations, without and with (19 of 39 delivery references in
their emotion: 9 happy, 5 angry, 4 sad, 1 fearful; 84 lines voiced from them):

| | without | with |
|---|---|---|
| QA failed | 11 | 10 |
| back-check CER p95 | 0.111 | 0.105 |
| played over 1.1x | 5 | 3 |
| cut off / overflow | 7 / 2 | 8 / 3 |
| likeness p50 | 0.842 | 0.825 |
| emotion follows the source (cos), all lines | 0.131 | 0.148 |
| p(source emotion), the 60 clear lines of the 84 | 0.252 | 0.284 |
| same top emotion, those 60 | 0.28 | 0.28 |
| pitch follows the source (corr.) | -0.01 | -0.04 |

`dub eval` with it (and the relaxed self-reference pick): PASS, nothing worse than its
tolerance; better: qa_failed (es-spontaneous 2 -> 1, zh-short-drama 6 -> 5), zh-interview CER
p95 0.193 -> 0.174, likeness (zh-drama 0.788 -> 0.815, zh-short-drama 0.747 -> 0.788),
tempo over 1.1 (ja 3 -> 2, short drama 1 -> 0), short drama overflow 6 -> 4. Baseline saved.

## Emotion references in the line's own emotion (experiment)

With the delivery clips' emotion references, 50 of the drama's 136 clear-emotion lines are
voiced in their emotion; 39 still come from a neutral delivery clip, 37 from the speaker's
(neutral) main reference, 10 from a clip in another emotion. `experiments/emo_line.py`: those
84 lines with the same clip saying the sentences of the LINE's emotion (one reference per
(clip, emotion): 44 needed, 38 built; 74 lines changed), against what the dub uses now:

| | now | line's emotion |
|---|---|---|
| p(source emotion) | 0.131 | **0.256** |
| same top emotion | 0.11 | **0.26** |
| emotion_cos | 0.098 | 0.116 |
| pitch range follows the source (corr.) | 0.07 | **0.30** |
| pitch spread, dub / source | 0.54 | **0.74** |
| p(vi) | 0.881 | 0.886 |
| CER | 0.038 | 0.040 |
| likeness | 0.773 | 0.751 |

From delivery clips (43 lines) p(source emotion) 0.067 -> 0.231; from main references (31)
0.178 -> 0.294. No cost in accent or words this time; likeness -0.02. Blind kit for the owner:
`nghe-cam-xuc-2` (14 of the 74 lines, key dub-workspace/kits/cam-xuc-2.key.json). Pending.

## Pauses at full stops, and rushed speech

The owner, after the emotion work: "the pause at a full stop is too short, the speech feels
rushed". Between lines the dub keeps the source's gaps (median ratio 0.97-1.00 for gaps of
0.4-3 s on the drama), so `experiments/pauses.py` measures inside the lines: the 199 lines with
a break inside (65 with a sentence break), internal silences of 80 ms or more (10 ms frames
under the peak - 35 dB); the longest K as the K full stops, the next as the commas.

| (199 lines) | full stop p50 | p25 | under 200 ms | comma p50 | voiced syl/s p50 | p90 |
|---|---|---|---|---|---|---|
| the actor | 800 | 540 | 1.3% | 505 | | |
| OmniVoice at its own length | 330 | 260 | 13.8% | 200 | 5.94 | 6.90 |
| dub before | 655 | 420 | 8.7% | 275 | 5.45 | 6.45 |
| + text breaks kept (`timing.phrase_keep_punct`) | 635 | 440 | 5.0% | **405** | 5.60 | 6.63 |
| + emotion lines, comfortable rate | 640 | 470 | 3.7% | 395 | 5.56 | 6.58 |
| + slowest bound at the average rate | **685** | **490** | 3.7% | 395 | 5.51 | 6.58 |

- **Cause 1, fixed: M11 cut the text's pauses.** A take's silence over 220 ms that the actor
  speaks through was shortened to 100 ms: 208 on the drama (172 matched to the actor), many
  at Vietnamese full stops and commas where the Chinese actor does not pause. Now as many of
  the take's longest silences as the text has breaks (. ! ? … , ; : followed by words) are kept
  (`dub.ops.phrases.text_breaks`): 111 shortened; the comma pause 275 -> 405 ms.
- **Cause 2: the actor's quick pace capped lines inside long slots.** A line's slowest bound
  was its paced natural length / 0.85: a fast actor who paused a lot left the dub reading 29
  syllables in 6.06 s of a 7.15 s slot. Now that bound uses the line at the average rate when
  it is longer (`exact_target_ms`). And `timing.comfort` asks at least the line at the
  langpack's `comfort_units_per_s` (vi 4.2, at the actor's pace) within its room: the rushed
  lines had 1.69x their length of room at the median, all lines used 52% of theirs.
- **But OmniVoice spends extra time on pauses, not on slower speech**: the voiced rate moved
  5.60 -> 5.51 while the full-stop pause grew 635 -> 685 ms (as in M15's pace work). Its
  speaking rate follows its prompt; `experiments/ref_rate.py` tests slower self-references.

Job measures across the three runs: QA failed 10 / 10 / 10, CER p95 0.105 / 0.100 / 0.100,
likeness 0.823 / 0.835 / 0.840, overflow 3 / 3 / 3, onset p95 150 ms throughout, same top
emotion 0.184 / 0.235 / 0.243.

### What was kept (final, 2026-12-02)

The comfortable exact length (`comfort_units_per_s`) and the average-rate slowest bound were
reverted after the eval gate: both barely slowed the speech (OmniVoice spends extra time on
pauses) and their longer takes started lines up to 200 ms ahead of the actor (isolated on
en-address: onset p95 200 ms with `timing.comfort`, 120 ms without; emotion lines and kept
breaks did not move it). What slows the speech is the **slowdown after placement**: a take
faster than the langpack's `comfort_voiced_per_s` (vi 5.2 syllables per voiced second) is
played slower with atempo, at the actor's pace when above 1, never under 0.9x in all
(`timing.phrase_rate`), never past its own half of the gap after it, and dropped when it
would end the take at full voice (`dub.ops.phrases.comfort_slowdown`, flag `slowed`).
`experiments/ref_rate.py` showed a slower reference does not help (5.75 -> 5.66).

The 38-minute drama, the video delivered after the emotion references (dub-m16) against the
final one (dub-m16b): kept breaks, emotion references per line, the slowdown (125 lines).

| | dub-m16 | dub-m16b |
|---|---|---|
| QA failed | 10 | 10 |
| CER p95 | 0.105 | 0.100 |
| likeness p50 | 0.825 | 0.831 |
| cut off | 8 | 6 |
| tempo under 0.9 / over 1.1 | 4 / 3 | 3 / 3 |
| overflow / onset p95 | 3 / 150 ms | 3 / 150 ms |
| same top emotion as the source | 0.199 | **0.235** |
| pauses the phrase step shortened | 208 | 110 |
| full-stop pause p50 / p25 (the actor: 800 / 540) | 655 / 420 | 640 / 460 |
| full-stop pauses under 200 ms | 8.7% | 2.5% |
| comma pause p50 (the actor: 505) | 275 | **400** |
| syllables per voiced second p50 / p90 | 5.45 / 6.45 | 5.39 / 6.15 |

`dub eval` (FAIL by 2, accepted as trade-offs, baseline saved): en-address one more line ending
at full voice (from the kept breaks, isolated; none more on the drama) and zh-cartoon likeness
0.575 -> 0.541 (10 lines, 5 voiced from a line-emotion reference: the likeness the owner traded
for emotion); better: QA failed on zh-interview 3 -> 2 and the short drama 5 -> 4, CER p95
0.174 -> 0.163 and 0.300 -> 0.200, ja cut-offs 1 -> 0.
