# M19: speed, a clean pod, and what the ears said about M18

On 2026-12-02 the owner asked for three things after hearing M18: a 60-minute video dubbed in
about 5 minutes ("a 1-hour video takes about an hour"), each finished video deleted from the
pod with the final video kept on the laptop, and no libraries or models loaded that nothing
uses. Everything runs on the pod (the laptop is too weak). Numbers below are from the RTX PRO
4500 Blackwell pod ($0.72/h) and the 38-minute drama unless said otherwise.

## Where the time went before M19

The last fresh run (M14 code, docs/m5-throughput.md): 24.1 minutes from the command to the dub.

| Step | Wall |
|---|---:|
| laptop: rent the pod, extract the audio, read the subtitles, upload | 194 s |
| separate ∥ transcribe | 119 s |
| who speaks when (turn-by-turn ASR, 3 LLM readings on Fable) | 332 s |
| summary, glossary, cast (LLM) | 37 s |
| translate, forms of address, meaning checks (LLM) | 389 s |
| voice and fit | 306 s |
| mix | 40 s |

About half waits on the LLM (`claude -p` on the owner's subscription), and most of the rest is
the GPU voicing.

## What changed

| Change | Measured | Quality |
|---|---|---|
| OmniVoice 32 -> 16 diffusion steps | 64 lines 32 s -> 14-20 s | owner, blind (kit nghe-toc-do): 32 steps 4.81, 16 steps 4.86, never below 32 on a line; 8 steps 4.53 (rejected) |
| OmniVoice backbone KV cache off (`llm_cache: false`) | 64 lines 13.9 -> 12.5 s | the same takes: CER 0.014 / 0.013, likeness 0.791 / 0.790, same cut-offs |
| Speaker turns decoded in batches when subtitles in the picture correct the words | 503 turns 94 s -> 46 s | against the subtitle-corrected text CER 0.169 -> 0.176, so only under subtitles; sequential runs agree with each other at CER 0.0004 |
| VieNeu off (the accent retry no longer fired: 0 of 2361 drama takes since M15/M16) | its worker gone from every pod: 1.2 GB GPU memory, 2.3 GB RAM | none (it was never used) |
| `dub run` deletes the video's audio from the pod when the dub is written (`--keep-on-pod` keeps it) | stems, takes, tiles of each finished video | translations and transcripts stay; a re-render after corrections redoes the voices (~15-20 min instead of 5-12) |
| Dead envs and models removed from the volume (f5 and tts2 envs, now candidate-only; sat-3l-sm; whisper-tiny) | 9.7 GB | none |
| SaT repaired (wtpsplit 2.2.3, transformers pinned at 5.25.0) | | it had been crashing since a tts env reinstall pulled transformers 5.25, and the boundaries silently fell back to punctuation rules |

Measured and not changed:
- `claude -p` costs about 2.5 s for a one-word answer, ~1.3 s of it the CLI starting;
  `--safe-mode` gives nothing (dubd already runs it from `/`). The LLM steps are slow because
  of what they write, not because of the CLI.
- Importing torch from the network volume takes 28 s cold, 16 s warm; every worker does it at
  boot. Boot is mostly off the critical path: a job starts at once and needs the TTS worker
  only after the LLM steps (minutes later).
- Speaker readings stay on Fable (M9: B-cubed F1 0.711 -> 0.782).
- OmniVoice's FlashInfer path (~2-2.9x by its README) is only on its git master (0.2.1 has
  none) and needs flashinfer 0.6.15 on sm_120: not tried yet.

## The volume filled up

The first fresh benchmark stopped at the voicing: `Disk quota exceeded` on the 80 GB volume
(25 GB of audio results, 25 GB uv cache, 16 GB models, 22 GB of envs). The envs held 8.9 GB in
two candidate-only envs (f5, tts2) that candidate pods now install on their own disk. The next
pod could not even fetch the code. Removed: those envs, two unused models, 1 GB of
unreferenced files (`dub gc --remote`).

## Algorithms and data structures (the owner: "it works, but is it optimised?")

Profiled from the fresh run's trace (`dub bench speed`): the CPU lane was busy 26% of the job,
the GPU lanes 53% (TTS) and 65% (ASR), and the volume ran out twice. So the changes go where
the time and the bytes are, not into the CPU code (whose pitch tracker, for one, is already a
vectorised FFT YIN).

| Problem | Change | Measured |
|---|---|---|
| A batch of TTS lines is padded to its longest line: 0.5 s and 8 s lines in one batch spend most of it on padding | the worker fills a batch with the queued lines closest in length to the oldest one (`limits.batch_by_length`; the oldest is always taken, so nothing starves) | (below) |
| Every voice clip voiced all 8 neutral sentences (and 8 per emotion) before 2 were picked: 1096 of the job's 2021 TTS calls, each with an ASR, a language ID and an embedding | candidates in rounds (`voice.self_ref_rounds`): a clip stops once 2 of a group pass; 0 keeps the old exhaustive search, byte-identical (343 call keys checked on a fake-engine scenario) | (below) |
| The clean-up read 126 142 memo entries and 41 748 CAS files one at a time on network storage (each a round trip): 10-20 minutes, past the pod's idle limit | the reads and stats run in 32 threads | 126 142 entries read in 29 s; a whole forget + sweep in 31-54 s |
| A full-length WAV of the dub (≈105 MB per 38 minutes) was stored for every run, read only by the mastering | `audio.export` joins the tiles into a temporary file and masters it; only the .m4a is stored | 96 such WAVs held 10.1 GB of the 80 GB volume |
| The pod's job database lived in /tmp: a video dubbed on an earlier pod could not be forgotten (0 results found) | each job folder keeps its call keys (`calls.txt`) on the volume | |
| The idle watchdog did not count a running clean-up | it does | |

## What the measurements kept and dropped

Runs A and B (RTX 5090, $1.39/h; the PRO 4500 was out of stock), and `dub eval` with
`--param` (new) for one-setting A/Bs on the same translations:

| Change | Result | Kept? |
|---|---|---|
| Self-references in rounds of 4 (B against A, same translations) | TTS calls 2022 -> 1776 (-12%), but likeness p50 0.843 -> 0.832 and QA failed 8 -> 14: the pair picked from fewer candidates is worse | no (`self_ref_rounds: 0`) |
| 16 against 32 OmniVoice steps (eval, same translations) | cut-offs 7 / 7, QA failed 16 / 18, likeness higher at 16 on 5 of 8 cases | yes (16) |
| Speaker turns decoded in batches (eval zh cases, same code otherwise) | zh-short-drama overflow 5 -> 12, onset p95 90 -> 200 ms, zh-drama likeness 0.799 -> 0.707 | no (one after another) |
| The back-check's CER with numbers spelled out (num2words) | the eval's "regressions" on ja-conversation (CER p95 0.274) and vi-documentary (0.371) were lines heard right: "năm 2022" read as "hai nghìn không hai mươi hai", the English ASR writing "31,789,000" for "Thirty-one million..." (0.53 -> 0.05). The next eval still failed two vi-documentary lines at CER 0.21: Whisper had written "1 ,371" and "31 ,789 ,000" (a space before each separator) and num2words says "three hundred and seventy-one" where the text says "three hundred seventy-one"; both are now read either way (CER 0.21 -> under 0.05) | yes |
| Speaker windows in parallel from a cast read first | on the hand-labelled zh short drama (first 120 s: 84 labelled cues, 3 people) with windows of 20 lines, so that there are several: one 300-line window B-cubed F1 0.988 (turn changes 1.000); 20-line windows one after the other 0.988 (1.000); at the same time 0.966 (0.966). The op took 135.6 s of LLM time one after the other, 56.5 s at the same time (3 readings each). On the 38-minute drama (791 lines, 3 windows of 300, after the fresh run below): the readings took 81 s instead of 176 s; the voted attribution against the one-after-the-other one B-cubed 0.975, which is what one reading moves from the next (0.975 one after the other, 0.971 at once; the readings agree on every line for 98.0% / 97.7% of the lines) | yes, for scripts of more than one window (`speakers.parallel_windows`; the request carries the cast prompt's hash, so short videos keep their cache) |
| OmniVoice KV cache back on (eval zh-drama, against off) | cut-offs 1 against 3, likeness p50 0.742 against 0.795: within what the takes alone move (zh-drama likeness 0.707-0.811 and cut-offs 0-3 over seven runs). One cut-off line is in every arm: "Lát mẹ đưa đến cho", a translation that stops on "cho" | off (as measured above) |
| A candidate self-reference's checks cheapest first, none after its first failure (`voice.self_ref_cascade`) | on the drama (run A) 379 of 1056 candidates failed on the speaker embedding and 79 more on the words: 379 back-checks and 458 language passes of the GPU saved; the references kept are the same by construction (only candidates passing every check are kept, and those are measured in full; test_self_ref) | yes |
| `claude -p` calls in flight 8 -> 16 (`limits.max_concurrency`) | on the pod, 16 translations of 10 drama lines per arm, twice: 79-98 calls/min at 8, 149-159 at 16, latency p50 4.7-5.0 s and 5.1-5.3 s, no errors (the subscription did not throttle) | yes |
| Two GPUs (TTS alone on GPU 0) | built (`gpu_count`, `DUB_GPU_COUNT`); a pod of two costs twice as much an hour, so it pays only if the job runs twice as fast, and about half of it waits on the LLM (the GPU 28% busy while the speakers are read). At best the ~600 s of GPU work would shrink: ~20-25% less time for ~50% more per video. The owner: multi-GPU raises the cost; stopped after 6 minutes | no (`gpu_count: 1`); optimisations that remove work instead, which cut the time and the cost |

### The regression gate after M19

`dub eval` against the M18c baseline (2026-12-02 14:28), after the number fixes: qa_failed
over the eight cases 13 -> 7, cut-offs 5 -> 6, overflow 8 -> 11, lines over 1.1x 7 -> 5. It
still "failed" on six measures, each within what one run moves from the next on the same code
(zh-short-drama overflow 5 and 7, zh-interview likeness 0.827 and 0.797 on two runs a few
minutes apart; es-spontaneous's 3 failures are one speaker's likeness at 0.39-0.46). The
cut-offs of zh-drama are the exception: 1-3 in every run since (16 or 32 steps, KV cache on
or off), 0 at the baseline. The SaT repair is not the cause: the cases' boundaries come from
the cache, computed before SaT broke. The baseline is now this M19 run (2026-12-03 05:27;
the M18c one is kept as `baseline_m18c.json`).

## Fresh runs of the drama (every step computed again)

`dub bench speed "video dài.mp4" --remote --profile final --fresh`, RTX PRO 4500 Blackwell.

| Step | 2026-12-02, 1 GPU | 2026-12-03 code 889546f, 1 GPU | fdbd74e (cascade, speaker windows at once, 16 LLM calls), 1 GPU, cold pod |
|---|---:|---:|---:|
| separate ∥ transcribe | 126 s | 99 s | 222 s (the pod had just booted: separation 159 s instead of ~70) |
| who speaks when (3 LLM readings) | 281 s | 315 s | 269 s (readings 87 s instead of 176) |
| summary, glossary, cast | 42 s | 42 s | 46 s |
| translate (LLM) | 150 s | 292 s | 122 s (16 in flight) |
| voice and fit | 537 s | 342 s | 519 s |
| mix | 37 s | 33 s | 37 s |
| **job** | **1178 s** | **1128 s** | **1219 s** (997 s without the cold separation's step, against 1029 s) |

Translation took twice as long on 12-03 (74 calls in 262 s: the LLM was slower), and the GPU
used that time for the self-references (94% busy while translating), so the voicing step
shrank by as much. The GPU work after the separation is about 600 s either way: with one GPU,
that is the floor once the LLM steps are fast. Lanes on 12-03: ASR 770 s busy (back-checks
2042, transcriptions 1743 of which ~1000 language passes of self-reference candidates), TTS
583 s, LLM 662 s.

The LLM steps got 216 s faster, and the voicing 177 s slower: the GPU no longer had the
translation's minutes to build the self-references in. Translation and voicing together took
634 s and 641 s. On one GPU the work of the GPU is the critical path now: only making it
lighter or faster shortens the job (the cascade saved 203 back-checks and 256 transcription
calls here; the TTS made 1949 takes). A cold pod costs about 2 minutes more (the workers still
loading when the job starts), and a new video always meets a cold pod.

Language identification in batches was tried and dropped: Whisper large-v3 pads every take to
a 30 s window, so each check is a full encoder pass, but one pass already fills the GPU: 64
self-reference takes took 72 ms each one at a time and 75 ms each in batches of 16 (and the
batched probabilities did not match). The language checks cost ~72 s of GPU per drama.

## OmniVoice's FlashInfer path (probe, not in the dub yet)

`experiments/tts_flashinfer_env.sh` on the RTX PRO 4500 Blackwell: OmniVoice at its FlashInfer
commit (master 28bc088; PyPI 0.2.1 has none) in an env of its own on the pod's container disk.
On sm_120 FlashInfer needs CUDA 12.9 (torch 2.8.0+cu129 and its cu129 prebuilt kernels), and
`CUDA_HOME` pointing away from the image's nvcc 12.8, which it reads first.

64 lines of the drama (its translations, prompts and lengths), batches of 16, 16 steps:

| | plain | FlashInfer |
|---|---:|---:|
| wall (150 s of speech) | 21.2 s | 5.9 s (3.6x) |
| CER mean / lines over 0.1 | 0.0143 / 4 | 0.0192 / 3 (paired: 3 better, 10 worse) |
| p(vi) mean / under 0.98 | 0.871 / 14 | 0.871 / 15 |
| likeness (sim_ratio) mean | 0.799 | 0.801 (paired: 34 better, 29 worse) |
| cut off | 0 | 0 |

The takes are not the same samples (another numerical path), and measure the same within
what a resample moves. Not in the dub yet: the owner's ears first (kit nghe-flashinfer, 16
lines), and the env adds ~9.5 GB (torch for CUDA 12.9 and FlashInfer's 2.9 GB of kernels) to a
network volume with ~8 GB free.

### FlashInfer in the dub, and the CPU quota

A/B on one pod (f5f3aff, fresh runs one after the other): voicing 667 s without FlashInfer,
655 s with it, although the TTS calls waited 28% less in total (131 765 -> 95 089 s summed)
and the back-checks 69% less. That pod was slow everywhere (job 1459 s against 1128 s on an
earlier pod; decoding 2x, the CPU steps 2-7x slower: pitch tracking 37 s a call against 5).
It saw 100 host cores under a cgroup quota of 21.25 CPUs: every library sized its threads for
100 cores, the job ran up to 256 CPU steps at once, and the kernel throttled the container in
8.5% of its periods (98 CPU-minutes held back over the two runs; the ASR worker alone burnt
122 CPU-minutes). The workers feeding the GPU starved with the rest: the GPU was 44% busy
while voicing. Now (dub.core.cpus): CPU steps at once = the quota less a core per model worker
(15 there), BLAS/OpenMP threads 1 in dubd and quota/workers (1-4) in each model worker.
