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
| Speaker windows in parallel from a cast read first | built, off (`--param claude_cli.parallel_windows_speakers=true`); attribution quality to measure against the drama's hand labels | not yet |
| Two GPUs (TTS alone on GPU 0) | built (`gpu_count`, `DUB_GPU_COUNT`) | not yet measured |
