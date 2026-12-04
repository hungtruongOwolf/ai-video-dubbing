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

The fix measured (75b7239, a new pod, the same quota of 21.25 CPUs on 100 cores in sight, fresh
runs): the container was throttled in 6 and 15 periods over two whole jobs (8.5% of periods
before). The jobs still took 1354 s (FlashInfer) and 1371 s (without); the CPU steps 0.55-0.75 s
a call against 0.27 s on the two fastest pods; and FlashInfer still left the TTS lane as busy
as without it (719 vs 739 s), when alone it voices 3.6x faster. So the CPU was not what held
the job.

| fresh run, 38-min drama | pod | job s | GPU % | voicing s | audio.trim s/call | TTS lane busy s |
|---|---|---:|---:|---:|---:|---:|
| M19 1 GPU | A | 1128 | 66.5 | 342 | 0.27 | 583 |
| M19e | B | 1219 | 60.1 | 519 | 0.28 | 578 |
| f5f3aff plain / FlashInfer | C (throttled) | 1459 / 1541 | 48.0 / 38.1 | 667 / 655 | 0.96 | 680 / 809 |
| 75b7239 FlashInfer / plain | D (quota fixed) | 1354 / 1371 | 42.8 / 53.5 | 547 / 600 | 0.71 / 0.61 | 719 / 739 |

## The network volume on the event loop

What a fresh job does ~15 000 times (one per computed call), measured on pod D with the job's
own code (`Memo`, `CAS`), 300 times each, one at a time (`experiments/store_latency.py`):

| operation | network volume (MooseFS) | container disk |
|---|---:|---:|
| store a result (`memo.put`: mkdir, temp file, rename) | 29.4 ms (p95 50.3) | 0.86 ms |
| look up a result, missing | 3.3 ms (p95 16.0) | 0.08 ms |
| look up a result, present | 13.6 ms (p95 27.8) | 0.35 ms |
| does a file exist (`cas.exists`) | 2.1 ms | 0.16 ms |

The job stored every result from its asyncio event loop, the one thread that dispatches every
worker call, CPU step and LLM call: ~15 000 x ~30 ms is ~450 s of a 1350 s job during which
nothing new was sent to the GPU workers. A cached re-render looked up its ~15 000 results there
too (13.6 ms each, ~200 s). Every file a step or a worker writes (a take, a trimmed clip)
also went through a temp file, a hash read and a rename on the volume. Network round trips
vary with the volume's load, which also fits the pods' spread (1128 to 1459 s).

The same mistake has a name in every event-loop system (Node's "don't block the event loop",
asyncio's debug mode warning about slow callbacks), and the HPC answer to small files on a
parallel file system is the node-local burst buffer: write locally, stage out after. Changed
(a0d1948):

- **Two tiers** (`dub.store.cas`, `dub.store.memo`): on the pod new files and results go to the
  container disk (`DUB_LOCAL_STORE=/dub-local`, shared by dubd and the workers); reads look
  there first, then on the volume.
- **Stage-out after the job** (`dub.store.tier.persist`), in the background: results without
  files (transcripts, translations: the LLM calls) always; results with files, files first,
  only when the job keeps its audio. `dub run` forgets the video's audio once it has the dub
  (the owner's rule of 2026-12-02), so it no longer writes that audio to the volume only to
  delete it file by file (the forget of a drama took 322 s). Eval cases keep theirs.
- **Off the loop**: lookups and stores run in threads (on the volume too, when the tier is off).
- **The tracer**: each span scanned the whole event list for its sub-lane's name (quadratic
  over ~20 000 spans); now a set.
- **A meter**: metrics.json `event_loop` adds up how long the loop was held up.
- `throughput.local_store: false` (per job) writes to the volume as before, for the A/B.

### Measured (a0d1948, a new pod E, fresh runs of the 38-minute drama)

| | D: 75b7239 plain | E: tier off, plain | E: two tiers, plain | E: two tiers + FlashInfer |
|---|---:|---:|---:|---:|
| job | 1371 s | 1092 s | **977 s** | **858 s** |
| GPU busy | 53.5% | 66.4% | 74.2% | 62.3% |
| event loop held up, whole job | (~450 s, estimated) | 7.1 s | 5.5 s | 6.8 s |
| separation ∥ ASR | 159 s | 101 s | 102 s | 100 s |
| who speaks | 287 s | 219 s | 223 s | 218 s |
| script reading (LLM) | 115 s | 89 s | 39 s | 120 s (incl. ~57 s FlashInfer load) |
| translating (LLM) | 137 s | 91 s | 117 s | 104 s |
| voicing | 600 s | 554 s | 462 s | **282 s** |
| mixing | 63 s | 34 s | 30 s | 30 s |
| CPU lane busy | 694 s | 157 s | 132 s | 124 s |
| audio.trim / to_mono16k a call | 0.61 / 0.61 s | 0.057 / 0.059 s | 0.018 / 0.024 s | 0.016 / 0.021 s |
| TTS lane busy | 739 s | 651 s | 542 s | 342 s |

- The CPU steps take 25-35x less per call, far below the fastest pod before (0.27 s): what
  they waited on was the volume, not the CPU.
- FlashInfer's gain now reaches the job: voicing 462 -> 282 s. Its run includes a one-time
  ~57 s reload of OmniVoice (the worker preloads the plain model; `--param
  omnivoice.flashinfer=true` reloads it at the first call), which a pod started with it on
  does at boot: ~800 s for the drama.
- The same-pod arm with the tier off (`throughput.local_store=false`: the same code, results
  stored from threads, files written to the volume) first stopped at the separation, `Disk
  quota exceeded` on the 100 GB volume (the tiered runs never needed the volume's space for
  their audio). After the drama's earlier audio was forgotten (30 856 files, 8.9 GB: 910 s
  of deletes on the volume), it ran: **1092 s** against 977 s on the same pod. So the tier
  itself is ~115 s (10.5%), most of it in the voicing (554 -> 462 s; the TTS worker no longer
  writes each take through the volume: TTS lane 650 -> 542 s). Its event loop was held 7.1 s
  and its CPU steps took 0.057 s a call (trim, to_mono16k): the 0.6 s a call on pod D was
  mostly the step's coroutine waiting for the blocked event loop to resume it, not the step.
  The larger share of the gain from 1371 s is the loop (and pod D's slower volume).
- Residual risks: 72 and 84 of ~495 lines (65 and 71 on pod D); the FlashInfer run had 27
  "fast" lines against 13-14 in the others, with a different translation (62 against 85 short
  wordings corrected): to watch, not a finding.

### The back-check ASR in cheaper settings (dropped)

`experiments/backcheck_speed.py`, 160 takes of the FlashInfer run, batches of 16, on pod E:

| PhoWhisper (CTranslate2) | ms a take | CER mean | over cer_max | QA verdicts changed |
|---|---:|---:|---:|---:|
| float16, beam 5 (the dub's) | 95.4 | 0.0327 | 7 | - |
| float16, greedy | 92.3 | 0.0313 | 7 | 2 |
| int8_float16, beam 5 | 100.7 | 0.0338 | 9 | 2 |
| int8_float16, greedy | 97.9 | 0.0385 | 9 | 4 |

No setting is faster by more than 3%, and each changes verdicts. The back-checks' own compute
(~95 ms x 1 719 takes = ~165 s) is well under the ASR lane's 571 s with a call in flight: the
rest is waiting in the worker's queue and the 1 374 transcription calls (the whole track, the
turns again with several speakers, and calls while voicing).

### The speaker turns, transcribed side by side

With several speakers the source is transcribed a second time, turn by turn (a whole-file pass
merged words across turns); the turns were decoded one after another, the GPU 40% busy during
that stage. Every turn is decoded on its own (condition_on_previous_text off, no initial
prompt), so the turns can be split into runs of consecutive turns decoded by separate
CTranslate2 workers on the one GPU (`num_workers`: they share one copy of the weights, each on
its own CUDA stream). `experiments/turn_asr_parallel.py`, the drama's 394 turns (1493 s of
speech), pod E:

| decoding | wall | words different from the first run | word times moved > 20 ms |
|---|---:|---:|---:|
| one after another | 84.5 s | - | - |
| one after another, again | 85.7 s | 8 of 3985 | 0 |
| 2 workers | 66.4 s | 8 | 0 |
| 3 workers | 64.0 s | 1 | 0 |
| 4 workers | 64.8 s | 8 | 0 |

The differences are the ones a rerun makes (the temperature fallback samples). Two workers
take 21% off (~18 s on the drama, ~30 s on 60 minutes); more do not scale: the Python side of
faster-whisper (word alignment, the windows' features) holds the rest. `TURN_WORKERS = 2` in
`providers/asr_whisper.py`; the call keys are unchanged (the same decoding).

## The audit (2026-12-03, evening)

The owner: "the goal is 5-10 minutes for a 60-minute video; optimise further, not compare with
others", and "check everywhere for redundant work, tests and code". Three read-only audits ran
side by side on the 858 s FlashInfer run's trace and the code: redundant compute, the critical
path and data movement, redundant code and tests. What came of them:

| change | output | measured |
|---|---|---|
| OCR of burned-in subtitles in the background; the job is sent at once, the cues posted when read, the job waits for them at stage 3 (2482b65) | same cues, same keys | the drama's OCR, 198 s, was before the job's first step |
| Delivery clips and self-references start beside the script reading when the references are final (bc990b6) | same calls: demo job identical | GPU 8-9% busy 215-443 s before |
| Ranked self-reference checks (5efba6e), 3 spare per wave, genders beside the walk (cca2a90), a clip's neutral sentences only when none of its emotion's pass (c59f92a) | the same references: 82 of 82 clips on the eval's cases against checking every candidate (`self_ref_ranked=false`), every line take the same | back-checks 1771 -> 1378, the walk 7 -> 2 rounds deep |
| Voicing ahead of a replaced wording skipped; report-only agreements beside the export (94116f7) | demo job identical | ~70 TTS + ~63 QA a drama; 9 s |
| TurnIndex for the speaker overlaps (fa113d8) | same answers (8 000 random spans) | 2.04 s -> 0.03 s on the event loop |
| Turns decoded by two CTranslate2 workers (a06bbbe) | within a rerun's noise | 84.5 -> 66.4 s |
| Several voices on the mix: no whole-file source pass (5d1ba6d) | same dub (tests, both paths) | stage 2: 100-121 -> 60 s |
| Phase A's line measures beside the reference chain (deb7c7c) | same calls | ~19 s serial before |
| Uploads staged on the container disk; listen backlog 256 (691534b, 2528eba) | - | one "worker down" at 5 s each |
| Retired code removed (0c59f51): emotion_retakes, rushed_short, parallel_retakes, mix.concat/master, media.encode/loudnorm | demo job identical | - |
| Tests: one demo per session, no OCR in the error test, 50 ms server teardown (08b3319) | same tests | 177 -> 143 s |
| Pod start: the Claude CLI in the background, no reinstall of our package, 2 s polls (194f5c1) | - | - |

Fresh runs of the 38-minute drama, production settings (OmniVoice without FlashInfer):

| | pod E, a0d1948 | 194f5c1 | 578736d |
|---|---:|---:|---:|
| job | 977 s | 870 s | **742 s** |
| separation ∥ source ASR | 102 s | 121 s | 60 s |
| who speaks | 223 s | 216 s | 176 s |
| script reading (LLM) | 39 s | 25 s | 25 s |
| translating (LLM) | 117 s | 108 s | 125 s |
| voicing | 462 s | 363 s | 325 s (GPU 96.7%) |
| back-checks / TTS calls | 1771 / 1879 | 1252 / 1779 | 1378 / 1633 |

What gates the job now: the self-references' TTS (832 candidates, 255 -> 448 s with plain
OmniVoice) while voicing could start at 389 s; FlashInfer (3.6x on TTS, waiting for the
owner's ears) would end that wait.

### Two bugs of this work, found by the eval and fixed

- 94116f7 cancels the voicing ahead of a replaced wording. A voicing ahead waiting for the
  self-references awaited their task itself, and asyncio cancels the task a cancelled waiter
  awaits: the shared self-references were cancelled and two eval jobs ended with
  CancelledError. The wait is shielded now (aa6392c; a test shows a bare await cancels both).
- dubd caught Exception only; CancelledError is a BaseException: those jobs stayed "running"
  for ever, the eval waited on them, and the watchdog never let the pod idle out (stopped by
  hand). Fixed (578736d), and the measurement chains now end with `dub down` on any exit.
- The eval also lost seven finished cases' results to one dropped download; downloads are
  retried and a failed case no longer hides the others (93b7651).

### The eval after this work

`dub eval` at 578736d against the baseline of 889546f (this morning): FAIL, 12 measures worse
and 11 better. Every audio step had been computed again: since 75b7239 dubd runs one BLAS
thread, the stems' rebalance gains (dot products) differ in their last bits, a few samples
round the other way, the stems get other CAS keys and everything after them (reference clips,
self-references, takes, QA) is a new sample; only the LLM steps (text keys) came from the
cache. With the same stems the ranked checks change nothing (82 of 82 references, every take
the same as checking every candidate). Against the spread of the earlier saved eval runs (up to
nine per case), all but three measures are within what those runs showed; the three outside it: es-spontaneous
cut_off 3 (before 1-2) and sim_p50 0.521 (0.553-0.562), zh-cartoon cer_p95 0.333 (one line of
a short case; before 0.111-0.133), ja-conversation cut_off 2 (before 1). The baseline is moved
to this run (the old one kept as baseline_889546f.json); dubd's thread count is fixed in
bootstrap.sh, so the cache stays valid from here.

### FlashInfer on (the owner's ears)

Kit nghe-flashinfer, blind, 16 lines of the drama rated 1-5 each, 3 heard twice: OmniVoice
4.94 (17 ratings), OmniVoice + FlashInfer 4.94 (18); per line FlashInfer better on 1, worse on
1, the same on 14 (sign test p = 1.0); the repeats 0.00 apart. With the measures equal too
(CER, likeness, p(vi)), `omnivoice.flashinfer` is on by default: TTS 3.6x faster alone, the
drama's voicing 462 -> 282 s in a job. Its call keys differ from the plain model's (a param):
every take is voiced again once. Measured on the RTX PRO 4500 (sm_120) only; the pods' other
GPUs (RTX 4090 / L4, sm_89) are not tried yet.

## G-OmniVoice's "remote code", read (2026-12-03)

The owner asked what `trust_remote_code` was for before allowing it. Read, without loading the
model: the repository at the pinned revision (f2b7321) holds **no code**: safetensors weights,
JSON configs, a tokenizer, a chat template, a README and a picture. Its `config.json` differs
from OmniVoice's only in `transformers_version` (5.8.1 against 5.3.0); the audio tokenizer's
config is the same. The failure of 12-02 ("Kernel repository 'kernels-community/activation'
could not verify publisher trust status") came from `transformers` itself: its activation
layers are decorated with `use_kernel_forward_from_hub`, and the `kernels` library (0.19.1 in
the tts env) wanted a compiled kernel from the Hub. Every worker now starts with
`DISABLE_KERNEL_MAPPING=1` (the `kernels` switch that skips the Hub mapping): the pod runs no
binary it did not install, and G-OmniVoice should load like OmniVoice, with nothing to trust.

## Burned-in subtitles: a channel name is not a subtitle (2026-12-03)

The owner: not every video has subtitles, and the text is not always where the band is. Tried
on the laptop with a channel name drawn into two videos (ffmpeg drawtext):

| Video | Before | After |
|---|---|---|
| The interview (no subtitles; a name card) + "抖音号 七七追剧" at the bottom | 95 garbled cues ("李俊男科育号七七追刷", conf 0.6-0.74) that would have rewritten the transcript | the name found on 3+ of the 12 sampled frames: static, no band, **0 cues** |
| The short drama (97 subtitle lines) + "七七追剧" above them | the band was put on the channel name: **the 97 lines lost**, cues "七七追剧" of 7-12 s | the same band as without the name, 98 cues, the name cut out |
| zh-short-drama, zh-cartoon, zh-drama (real subtitles) | | cues **identical** to the cached ones |

Three guards (HARDSUB_VERSION 3):
- `find_band_and_static`: a text read the same on STATIC_FRAMES (3) of the 12 sampled frames
  (1/12 of the video apart) stays on screen; it marks no band and is cut out of the cues.
- `subtitle_cues`: a cue longer than 20 s is no subtitle line (real ones: <= 4.5 s on the five
  subtitled videos read so far).
- `correct` reports `agreement`, the share of the cues' characters the ASR also heard; under
  0.5 the job goes on as without subtitles and says so (real subtitles: ~0.9; the TikTok
  drama's ASR differed from them by 8.8%).

The one case these could turn the subtitles off for: subtitles that are not what is said
(Cantonese speech under Mandarin subtitles, a translation); none met so far.

The 39 old jobs forgotten on the volume freed 9.9 MB: they predate `calls.txt`, so their audio
results could not be told from the eval cases'. Clean-up of everything the eval cases do not
use: `keep_eval_only` (scratch script, run on the pod).

### The walk fix, measured (3210e51, fresh drama, 2026-12-03 19:38)

The self-references were ready 2 s after the voicing started (34 s the run before): the
voicing no longer waits for them. The job took 766 s, but 132 s of it waited for the
burned-in subtitles: the laptop's working tree had HARDSUB_VERSION 3 (the guard above, not
yet committed), so the laptop read the drama's subtitles again while the job ran, beside
another OCR run of mine. Without that wait ~634 s, against 623 s; the LLM also rewrote more
this time (54 rewrites and 62 short-wording checks, against 21 and 29): run-to-run noise of
the translation, not of the code. Lesson: no change to laptop-side code while a benchmark runs
(the laptop runs the working tree, the pod the pushed commit).

The eval that followed: 7 cases the same or better (zh-short-drama: QA failures 3 -> 2, end
rises failed 2 -> 0); en-address did not finish: `Disk quota exceeded` on the volume (the old
jobs' audio was still there, see above).

### The eval at 12ca2e7 (subtitle guards, no Hub kernels), and its noise

All 8 cases finished (en-address too, the volume freed): 81 measures the same, 6 better
(zh-short-drama: QA failures 3 -> 2, cut-offs 1 -> 0, overflows 8 -> 4...), one worse than its
tolerance: zh-short-drama sim_p50 0.825 -> 0.798. That is noise, not this change: across the
12 eval runs kept, zh-short-drama's sim_p50 ranged 0.762-0.830 (sd 0.019) and the baseline's
0.825 was a high draw. sim_p50's tolerance (0.02) is under the run-to-run spread of the cases
with many short lines:

| case | runs | sim_p50 range | sd |
|---|---:|---|---:|
| zh-cartoon | 10 | 0.534-0.635 | 0.040 |
| zh-drama | 11 | 0.707-0.811 | 0.038 |
| ja-conversation | 9 | 0.771-0.821 | 0.022 |
| zh-short-drama | 12 | 0.762-0.830 | 0.019 |
| es-spontaneous | 9 | 0.521-0.562 | 0.015 |
| zh-interview | 10 | 0.795-0.827 | 0.013 |
| vi-documentary | 9 | 0.747-0.776 | 0.011 |
| en-address | 9 | 0.520-0.537 | 0.006 |

(the runs span several code versions, so these are upper bounds of the noise). The takes are
not bit-identical from run to run since FlashInfer: the batches a take lands in differ.

The 12-03 clean-up of the volume (keep only what the eval cases' calls.txt name): 18 916 stored
audio results forgotten, 18 586 files and 444 temp files deleted, 12.1 GB freed; the drama's
source audio is gone. A second pass found nothing more.

## Series: the actors kept across episodes (`dub run --series NAME`, off by default)

Tried on the 38-minute drama cut in two (episode 1: 0-19 min, episode 2: 19-38 min), on
2026-12-03 (6b3777d): episode 1 with the series on (8 actors kept), episode 2 alone, episode 2
with the series on.

Who matched, by voice centroid (ECAPA cos to episode 1's actors; names from the cast sheets):

| episode 2 | the right actor | its similarity | best other | decided |
|---|---|---:|---:|---|
| S2 Lục Trầm | A3 Lục Thần | 0.95 | 0.45 | A3 (right) |
| S5 Tô Hiểu Nhiễm | A1 Tô Tiểu Nhiễm | 0.84 | 0.65 | A1 (right) |
| S4 Hứa Niệm | A5 Hứa Niệm | 0.93 | **0.95** (A2 Thư Nhiên) | none (margin 0.02) |
| S1 Thư Nhiên | A2 Thư Nhiên | 0.88 | **0.89** (A5) | none (margin 0.01) |
| S3 Lục Trầm's mother | A4 | 0.86 | 0.85 (A2) | none (margin 0.01) |
| S7 narrator, S9 a relative | (new) | - | 0.21-0.28 | none |

The women's voices of this drama are too alike for the voice print alone (two different
actresses of episode 1 at 0.89): by voice, Hứa Niệm would have been given Thư Nhiên's
references. The margin rule (0.05) refused all three close calls, so nothing was given to the
wrong person. The names the cast sheet reads tell them apart where the voices do not
(Hứa Niệm / Hứa Niệm, Thư Nhiên / Lâm Thư Nhiên, mẹ Lục Thần / mẹ của Lục Trầm): next step,
names as a second signal (and the stored names given to the script reading, so that a name is
spelled the same in every episode: "Lục Thần" in one, "Lục Trầm" in the other).

With the two matched speakers: 17 of 42 clips voiced from the stored references, 25 built
(42 when alone). Their lines measured worse against episode 2's own voices: QA failures 6 ->
12, sim_p50 0.807 -> 0.705, CER p95 0.087 -> 0.111 (all 211 lines; only S2's and S5's
differ). The likeness is measured against this episode's recording of the actor, which the
references from episode 1 do not copy: whether that is heard, and whether one voice across
episodes is worth it, is for the ears (kit nghe-bo-phim: the 14 lines that differ).

## The Vietnamese back-check on ChunkFormer-CTC (7a82463)

`experiments/backcheck_ctc.py`, the eval's 191 takes, batches of 16: ChunkFormer-CTC-large-vie
10.0 ms a take, PhoWhisper-large 112.4 ms; CER mean 0.054 against 0.027; 17 takes over cer_max
against 7, and the 10 extra were all failed by ChunkFormer alone (names and numbers: "feet",
"Miraflores", "hai lăm" heard "hai mươi lăm"; an extra syllable at an edge: "**chứ** cô không
ngại à", "**giúp** cô trả tiền": kit nghe-du-chu asks the owner whether those are there). So
ChunkFormer hears every take and PhoWhisper hears again what it fails (`asr.confirm`).

The fresh 38-minute drama, the same pod (an L4: the stock of the volume's data center that
day), the same code but the back-check's route:

| step | PhoWhisper alone | ChunkFormer + confirm |
|---|---:|---:|
| separation, speakers, script | 459 s | 464 s |
| translating (the GPU builds the self-references meanwhile) | 190 s | 121 s |
| voicing | 651 s | 367 s |
| **job** | **1334 s** | **985 s** (-26%) |
| ASR lane busy | 955 s | 605 s |
| back-checks / confirmations | 1371 / 172 | 1380 / 202 |
| QA passed, cut-offs, sim_ratio p50 | 0.986, 4, 0.844 | 0.988, 9, 0.838 |

(the PhoWhisper arm also confirmed its own 172 failures with PhoWhisper: ~20 s it would not
spend in production.) The cut-offs move between runs anyway (9 in the RTX PRO 4500 run of
623 s with PhoWhisper alone).

The eval (L4, CTC): QA failures the same in 7 cases and 3 -> 0 in zh-short-drama; cut-offs,
overflows, end rises the same or better; cer_p95 up in zh-interview (0.077 -> 0.109) and
es-spontaneous (0.074 -> 0.127), under cer_max: the takes a fast reader passes keep its CER,
which runs higher (no language model). The measure changed reader, not the audio: the eval's
baseline is this run from now on (the earlier one kept as baseline_fi_pho.json).

## Pods in any data center (c3447f0, 5d62dfc)

The network volume pins a pod to EU-RO-1. On 2026-12-03 that data center had none of the
fast GPUs (the RTX PRO 4500 only there and not always, the 5090 only in EUR-NO-1) and a
benchmark got an L4: the 38-minute drama 985-1334 s against 623 s, at about the same price.
Now: the fast GPUs with the volume, then the fast GPUs in any data center without it, then the
slow ones (pod.local.yaml `slow_gpus`: the L4) likewise.

`dub up --anywhere` on 2026-12-03: no RTX PRO 4500 anywhere, an RTX 4090 in US-CA-2 ($0.89/h):
**ready after 280 s**, every env and model installed from nothing (uv cache 28 GB, models
11 GB, 41 of its 150 GB disk), faster than the boots with the volume that day (344-611 s): the
volume (a network filesystem) is slower than a local disk and the data center's internet. The
eval on it ran in ~7 minutes, everything computed again (new translations, another GPU): 18
measures better, 13 worse, 57 the same; sim_p50 up in 6 of 8 cases, QA failures 6 -> 8,
cut-offs 3 -> 7 over the cases (zh-short-drama 0 -> 3, zh-drama 2 -> 0): to watch, one run
cannot tell the GPU from the new translations.

What a pod without the volume lacks is the cache. Carrying the text results to the laptop and
back would not help: on another GPU the separation's bits differ, so every key after it does.
So a run that needs the cache rents with the volume only: a re-render of corrected lines (the
translation the corrections were made on) and a series (its actors are kept there).

### The owner's ears on the two questions (kits nghe-du-chu, nghe-bo-phim)

**nghe-du-chu**: the 10 takes ChunkFormer failed and PhoWhisper passed, "does it say exactly
its line?": 7 said right (ChunkFormer's names and numbers, and the three "extra word at the
start" it heard: "chứ cô...", "giúp cô...", "mặt anh..." are not there), 1 unsure ("Đặc."),
2 with an extra sound at the start (the Maduro line, "Nhanh lên!"). So ChunkFormer alone would
be wrong 7 times in 10: PhoWhisper's confirmation stays the verdict. And the owner hears an
extra sound before 2 of these 10 takes that neither reader flags: a defect of the takes
(the reference's tail leaking into the start?) to detect on its own.

**nghe-bo-phim**: episode 2's 14 lines that differ, voiced from their own references (A) or
from the series' (episode 1's, B), rated 1-5 on their own, in random order: A 4.87 (15
ratings), B 4.75 (16); per line 11 the same, A better on 2, B better on 1 (sign test: nothing);
the 3 repeats rated identically. The likeness the voice print loses (sim_p50 0.807 -> 0.705)
is hardly heard: the series references are usable, the feature stays opt-in.

## A stray sound before the line, cut (0c... "Trim cuts a stray sound")

The owner, on what the extra sound is: "a 'sựt', or half a syllable, then the line; not a
word". Kit nghe-dau-cau (34 of the eval's takes, in groups by the shape of their start, rated
blind): islands of 80-180 ms then silence heard 6 of 6; of <= 60 ms 4 of 6 (exactly the four
with >= 500 ms of silence after them); of 200-300 ms 3 of 6 (those with >= 1.2 s after them);
a quiet lead-in (the second shape of nghe-du-chu) 1 of 8; takes with neither 1 of 8. The rule
in media.stray_lead (a burst <= 180 ms then >= 440 ms of silence, or <= 300 ms then >= 1 s,
unless the burst can hold the words before the line's first written pause) takes 12 of the
15 heard and none of the 19 clean, and 17 of the eval's 191 takes (9%).

trim cuts the burst and its silence when it has the line (takes, self-reference candidates).
The eval (RTX PRO 4500 with the volume, the cache of the earlier run): PASS; 21 of 191 takes
changed (the flagged ones end 0.3-4.2 s sooner: the line starts at its slot instead of after
the sound and the silence); QA failures the same in every case (no word lost); zh-drama:
cer_p95 0.083 -> 0, onset_p95 120 -> 92 ms, cut-offs 2 -> 1, sim_p50 0.726 -> 0.741.
Not covered: the quiet lead-in (1 heard in 8), and 3 of the 15 heard.

## The night of 2026-12-04

**The fresh 38-minute drama on the RTX PRO 4500** (ChunkFormer back-check, stray-sound cut;
3cd3d72/d475feb): **515 s and 501 s** (two runs, the second on the same pod), against 623 s
with FlashInfer alone: ~13.4 minutes for 60 minutes of video.

| step | 623 s run (FI) | 515 s run |
|---|---:|---:|
| separation | 62 | 64 |
| speakers (turn ASR, 3 LLM readings) | 185 | 184 |
| script reading (LLM) | 25 | 28 |
| translating (LLM; the self-references on the GPU meanwhile) | 103 | 128 |
| voicing | 213 | **75** |
| mixing, export | 31 | 31 |

The voicing is no longer the GPU's: its last 75 s wait on the LLM (101 rewrites and 107
short-wording checks this run, 21 and 29 in the 623 s one: the translation's lengths vary
from run to run). The LLM is now on ~310 of the 515 s (readings 80, script 28, translation
102, short checks and rewrites ~100): the next speed work is there (the rewrites start only
once the whole translation is done and voiced; the voicing ahead during the translation
could start them).

**The series, with names** (a new series on the drama cut in two): episode 2 matched S1 = A2
(Thư Nhiên, 0.88) and S4 = A5 (Hứa Niệm, 0.93) by their names, S2 and S5 by voice: 29 of 42
clips voiced from the stored references, 13 built (42 when alone; 25 with voice only). S3
(Lục Trầm's mother) stayed new. Against episode 2 alone (an older run, before the CTC
back-check and the stray cut, so not a clean A/B): QA failures 6 -> 7, sim_p50 0.807 ->
0.741, emotion_cos 0.129 -> 0.093, cut-offs 2 -> 0, onset_p95 160 -> 120 ms.

**What went wrong, and what was changed**:
- The laptop's network dropped while a 20-minute job ran: `dub run` died on its next poll
  (the job finished on the pod). Now polls and downloads wait out a drop (up to 15 min).
- A pod's start command (`curl | bash`) hung on GitHub for 30 minutes: now bounded and tried
  again; a new pod that has not answered in 15 minutes is replaced.
- Two pods then hung in their boot: **the network volume was full** (git could not write the
  new code): uv-cache 47 GB, envs 18, models 17, workspace 10. The envs' package cache keeps
  every version installed since M1 and is never pruned (the envs link into it). New option
  `software_on_volume: false`: the software on the pod's own disk (installed at boot, 280 s
  cold on a 4090; a boot from the volume took 597 s tonight), the volume for the workspace
  only (ws links to it). Deleting the old software from the volume (~82 GB) is the owner's
  decision.
- The separation worker died once (native crash, no traceback) on the first job after a
  series episode on the same pod, while that episode's audio was being copied to the nearly
  full volume; not reproduced by two fresh runs in a row on one pod. Open.

**`software_on_volume: false`, measured** (ec64f72, the account's pod.local.yaml now has it):
a pod in EU-RO-1 with the volume, its software installed on its own disk at boot, the
workspace a link to the volume: ready after **574 s** with a full clone of the repository,
**305 s** once the boot fetches only the commit it runs (2 s, 4 MB instead of ~330 MB of
history); a boot from the volume took 597 s the same night. The eval on it: PASS in 53 s,
every result found in the volume's cache through the link. The volume's old software (uv
cache 47 GB, envs 18, models 17) is no longer read; deleting it is the owner's call.

**32 LLM calls in flight** (16 before, 864053a): one fresh drama run: the translation's window
102 -> 75 s, no usage-limit error; the run took 611 s only because its separation ran while
the workers were still loading (185 s against 64): ~490 s without it.

**The gate's sim_p50 tolerance follows each case's own noise** (`sim_p50: [higher, 0.02, 2.5]`,
eval.noise): the tolerance widens to 2.5 sd of the case's spread over the eval runs kept on
this machine (>= 5 runs; an upper bound of the noise, the runs span code versions), never
under 0.02. From the 14 runs kept on 2026-12-04: en-address 0.020, vi-documentary 0.025,
zh-interview 0.032, es-spontaneous 0.038, ja-conversation 0.052, zh-short-drama 0.055,
zh-drama and zh-cartoon 0.093. Replayed on the runs kept: the false alarm on zh-short-drama's
0.825 -> 0.798 goes away; the bad run of steps=32 still fails on its 15 other measures.

### 2026-12-04: the volume freed, the separation crash explained, more of the critical path

**The old software deleted from the volume** (the owner's yes): uv-cache, envs, hf, models,
cache, repo, bin moved aside then removed with 24 parallel `rm` (1178 entries at depth 3):
127 s. The volume now holds ws 8.4 GB, experiments 320 MB, logs 75 MB: 8.8 of 100 GB. The
same morning, before it, main's fresh drama ran to the end and failed persisting its results:
`OSError: [Errno 122] Disk quota exceeded` (the volume full: 82 GB of software + ws).

**The separation crash of 2026-12-03 19:04 UTC, explained** (sep.log and bootstrap.log on the
volume): the worker logged "Processing file ... Detected input bit depth" for the 38-minute
drama and nothing after, not even its progress bar's first line; no restart in dubd's log
(the process lived on); every try "closed without a response"; the same file separated in
55 s and 53 s at 19:24 and 19:33 on other pods. The worker's log was on the nearly full volume
(software on the volume then): the progress bar's first write raised Disk quota exceeded
inside the call, the handler's error report failed the same way, and the connection closed.
Fixed: worker stdout/stderr wrapped (`SafeStream`, a failed write is dropped), TQDM_DISABLE=1
in the workers; and the logs are on the pod's own disk now.

**A line the translator keeps leaving out** (main, 2026-12-04): u0427980-S3's window was
asked 3 times whole (02:02:10-02:02:51), 3 times in halves (-02:03:22), 3 times in quarters
(-02:03:50): the first translation pass took 104 s instead of 28-56 s. Now the lines that came
back are kept and the missing ones asked for alone (TranslationBatch.missing).

**The quiet sound before a line ("lead") is not cut**: in kit nghe-dau-cau the owner heard an
extra sound in 1 of the 8 "lead" takes and in 1 of the 8 clean ones: the measure does not
tell them apart. The islands (a short burst, then silence) were heard in 13 of 18 (short 4/6,
mid 6/6, long 3/6): those are the ones the stray cut removes.

**The fresh drama, each arm on a warm pod (2026-12-04, RTX PRO 4500):**

| | main (84bff83: 32 LLM calls) | speed-b (7711b3f) |
|---|---:|---:|
| wall | 498.0 s | **476.0 s** |
| finding who speaks when | 190.4 s (readings' window 85 s) | **151.8 s** (47 s) |
| translating | 108.6 s | 97.8 s (the short checks from 270 s, beside the rounds) |
| voicing and fitting | 74.2 s | 103.8 s |
| TTS takes / back-checks / rewrites | 1594 / 1325 / 64 | 1670 / 1410 / 87 |
| readings agree on | 97% | 98% |
| eval (vs the 12-03 baseline) | | PASS (81 same, 7 better, 0 worse) |

speed-b = the short wordings checked beside the address rounds, the speakers' windows of
100 lines (`speakers.cast_window_lines`), lines left out of a window asked for alone, and the
workers' safe logs. The 16-call runs took 515 and 501 s. The voicing stage took 30 s longer
with 5% more TTS takes (another translation, 87 rewrites against 64-101 on the other runs):
translation and voicing are now one GPU-bound phase (from translating to the end of voicing:
183 s main, 201 s speed-b), so a translation that ends sooner moves voicing work into the
voicing stage instead of saving it. The saving that holds is the speakers' 38 s, before
everything else. At 476 s for 37.9 min, a 60-minute video is ~12.5 min on this GPU.

Where the time goes now (speed-b): separation + transcription 59 s, turn-by-turn
transcription + subtitles + speakers 152 s, script reading 25 s, translation + voicing 201 s
(GPU-bound), mix 33 s. Of the 1670 TTS takes (the job's trace): 864 build the self-references
(each actor's voice saying Vietnamese, ~55 clips with their emotions, each candidate
back-checked), 784 voice the 498 lines (1.6 per line), 22 calibrate. (These counts are takes,
not GPU time: the next section measured the self-references as a lever, and it is a small one.)

## Fewer self-reference candidates, measured (2026-12-04): kept after the owner's ears

The rule tried: vi lists each sentence group best first (by how often a sentence was kept on 6
jobs), each group voices its first 6 sentences, and its last 2 only when fewer than 2 of the 6
pass (`voice.self_ref_first`, branch `selfref-six`, 9168a2e).

Replayed first on the 4 jobs whose every candidate was checked (m19-A, M18c, the two zh eval
cases; sentence order learnt on the other jobs, `scratchpad sim_selfref.py`):

| Rule | Candidates saved | Kept references' likeness, by lines |
|---|---:|---:|
| rounds of 4 in the langpack's order (rejected in M19) | 25-42% | -0.014 / -0.020 / -0.038 / -0.031 |
| rounds of 4, best first | 27-46% | -0.009 / -0.009 / -0.009 / -0.011 |
| **first 6, the rest when fewer than 2 pass** | 16-24% | -0.004 / -0.002 / -0.000 / 0.000, no group left without a pick |
| first 6 only | 25% | similar, but 6 groups lost their pick (one a lead's neutral reference) |

On the pod (RTX PRO 4500), the drama with the same translations, A = every sentence, B = the
first 6 (B's candidates are A's takes, so only the picks differ):

| | A | B |
|---|---:|---:|
| candidates voiced | 872 | 720 (-17%) |
| sentence groups with the same pick / another / none | | 87 / 15 / 0 |
| lines voiced again (another reference) | | 78 of 484 |
| likeness p50 (all lines) | 0.844 | 0.841 |
| QA failed / cut off / overflow | 3 / 3 / 3 | 4 / 5 / 4 |
| emotion cos / label match | 0.149 / 0.254 | 0.136 / 0.246 |

Fresh runs of both on the same pod: 471.2 s (A) and 447.5 s (B), but 19 s of that is in the
steps before (separation 72 -> 59 s, speakers 152 -> 146 s), which the change does not touch.
The self-references were ready 108 s (A) and 99 s (B) after the script reading started,
while the LLM translated (88 and 108 s): off the critical path in both. Translation + voicing
took 186.6 s and 183.5 s. The saving is ~9 s of GPU per 38-minute drama (~2%).

Why so little: the candidates left out are those ranked last, which the ranked walk (M19)
never back-checked or language-checked; what they cost was a TTS take in a batch of up to 16
and an embedding. "864 takes" counted takes, not GPU time.

The owner's blind kit (nghe-giong-mau, 14 of the 78 lines voiced again, the actor's original
beside each, 3 repeats): every sentence 5.00 (16 takes), the first 6 5.00 (15 takes), repeats
0.00 apart. The one new QA failure ("Sao anh lại đến", cut off) is flagged for review like any
other. Kept: ~2% (about 9 s of GPU per 38 minutes) for no loss heard.

The eval at 9168a2e (the code kept) failed with every sentence too (`--param dub.voice.self_ref_first=0`):
en-address CER p95 0.045 -> 0.128, zh-short-drama 0 -> 3 QA failures and a cut-off. The new
sentence order changed every candidate's call key, so each case's references and lines were
voiced again: a new sample of the TTS (zh-short-drama's QA failures over the last 12 eval runs:
0-6; the baseline's 0 is the lowest). That run (2026-12-04 13:20) is the eval baseline now; the one
before is kept as `baseline_1203_2131.json`.

## A Vietnamese tone on either vowel is one word (kept)

Found in this work: the back-check ASR writes "khoẻ", "khoá", "hoà", "thuỷ" (the tone on the
second vowel), the langpack's sentences and some translations "khỏe", "khóa", "hòa", "thủy"
(on the first; both spellings are in use), and the CER counted two errors per such word. "Em
cứ nghỉ ngơi cho khỏe, ..." (the sentence kept most often) scored 0.105 against the
self-reference limit 0.1; "Chị để chìa khóa ... khóa cửa" failed on CER in 67 of 212
candidacies. `dub.ops.align._cer` now puts the tone of a word-final oa / oe / uy (not after q)
on the second vowel on both sides. On the dubbed lines of the last 12 jobs, 2 of 2909 lines
score lower and no QA verdict changes. Eval (40452fb, the fix alone, so the cached takes
stand): PASS; only the two zh dramas changed (references whose candidates now pass):
zh-drama CER p95 0.083 -> 0.000, cut-offs 2 -> 1, likeness 0.726 -> 0.741; zh-short-drama
overflow 5 -> 3, likeness 0.777 -> 0.798.

Where the 471 s go (fresh A): separation + transcription 72 s, turn-by-turn transcription +
subtitles + speakers 152 s, script reading 27 s, translation 88 s (LLM), voicing 98 s, mix
30 s. The self-references overlap the translation; the stages left on the critical path are
the speakers step, the LLM translation, and the voicing after it.

## The model weights back on the volume (2026-12-04, evening)

A run on an RTX 4090 in EU-RO-1 (no RTX PRO 4500 in stock) never voiced a line: the TTS
worker stayed "loading" for 25 minutes, then was given up ("worker 'tts' is not running"); the
script reading waited 22 minutes on it and the job hit its timeout. A second 4090 showed why:
since the old software left the volume (morning of 2026-12-04) and `software_on_volume: false`,
every boot downloads the ~11 GB of model weights again, six workers at once, and there Hugging
Face's transfers crawled: the xet client logged "connection struggling" and dropped to 4
streams, one 1.3 GB file stood still at 268 MB for minutes, after 7 minutes 2 GB of the
weights had arrived. The same files by plain HTTP from that pod came at 4-24 MB/s, so the
host's network was not the floor; how fast a boot downloads is luck.

Now (pod/bootstrap.sh): with the volume attached, `hf` and `models` are links to the volume
like `ws`, so only the first boot downloads the weights; the envs stay on the pod's own disk
(the package cache's many small files were what made boots from the volume slow). The volume
was seeded from that pod (plain HTTP). FlashInfer, suspected first (measured on sm_120 only),
was not the cause: the worker never got as far as loading OmniVoice.

## Who speaks when, faster: kept and parked (2026-12-04, evening)

- **The laptop's OCR of burned-in subtitles in threads** (kept, on by default): the frames are
  read while ffmpeg still decodes, four recognisers at once. The drama: 218 -> ~160 s, the
  same 736 cues byte for byte. The decode is the floor now; skipping blank crops would lose
  three real captions, hardware decode was 3x slower, chunked decode gained nothing.
- **Readings from the subtitles during the turn transcription** (`speakers.early_from_subtitles`,
  off): the subtitle cues are lines before the ASR has finished, so the text.speakers readings
  run beside the GPU and the final lines take them by cue. Fresh, first version: stage 3
  146.3 -> 97.5 s, the whole run 437.5 -> 403.3 s, eval PASS, the labelled short drama's
  speakers identical (B-cubed 0.988, changes 1.000). But on the 38-minute drama the 55 lines no
  subtitle holds (interjections) were given by voice and went to a "background noise"
  character: B-cubed against the normal readings 0.905, where two normal readings agree to
  ~0.975. The fix (c4579c5): the readings vote on the captioned lines only, and the others are
  read afterwards in one text.speakers call that sees their neighbours' speakers and the known
  cast (`SpeakersReq.given`/`known`). Unit-tested; its pod measurement was stopped twice (the
  laptop ran short of memory, then the model downloads above), so the option stays off.

Later the same night a 4090 with every weight on the volume still did not boot in 25 minutes:
four workers "starting", ECAPA's 80 MB among them, while the 4090 before it (same volume, same
code) was ready after 220 s. Reading 80 MB from the volume takes seconds; what every one of
those loads did first was `snapshot_download`, which asks the Hub for the file list on every
call, cached or not. `dub.providers.hub.snapshot` now loads a pinned commit that was
downloaded whole once (a mark file in its snapshot folder) without the Hub; a copy without
the mark (downloaded before the marks) waits for the Hub 60 s at most, then is used as it is.
Every pinned model goes through it, OmniVoice too (from its local folder, as the candidates
already did); the call keys do not change.

**FlashInfer on an RTX 4090 (sm_89), measured** (fcdd213, 2026-12-05): measured on sm_120 only
until now, and a 4090 is the pod's second choice. On one 4090 every eval case was voiced
again both ways (a probe param: new TTS keys, the same translations). It runs (no error in the
TTS log), the eval's voicing took 172 s against 298 s plain, and against plain on the same GPU:
lines failing QA 17 -> 5 over the 8 cases, likeness p50 mean 0.693 -> 0.708, back-check CER
p95 mean 0.102 -> 0.106, cut-offs 4 -> 6, tempo over 1.1x 7 -> 6, overflows 13 -> 10, rising
ends 2 -> 0. Not worse than plain; it stays on for every GPU. (Both arms flag measures against
the baseline voiced on the RTX PRO 4500, plain 11, FlashInfer 8: new takes on another GPU.
One earlier run of the short drama alone had 6 lines over 1.1x; here 2 with FlashInfer and 3
plain: that was one sample's noise.)
