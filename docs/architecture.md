# Architecture

## Goals

1. Low GPU cost: no idle GPU, no model reloads, batch where possible.
2. Maximum parallelism, low latency.
3. Easy to extend and to edit: adding a language or a model is a config change. Fixing one line re-renders one line.
4. Route per case: different models for different languages, content and line shapes.

The levers for speed and cost are scheduling, model residency, batching and model choice, not the programming language. 95–99% of the run time is inside CUDA/C++ kernels and ffmpeg, so everything here is Python.

## Where things run

```
LAPTOP                                   GPU POD (RunPod, from M1)            EXTERNAL
video file                               dubd: the pipeline (this repo)
  │ ffmpeg -vn -c:a copy (audio only)    workers: one process per model       Claude (claude -p,
  ├────────── audio (60–90 MB/h) ──────► family, all models resident in VRAM  your subscription)
  │                                      network volume: cache, weights
  ◄──── dubbed audio + subtitles ────────┤
ffmpeg -c:v copy: mux into the original video
```

- **The video never leaves the laptop.** Only the audio track is processed; the final mux copies the original video stream, so it takes seconds and never re-encodes.
- In M0 the pipeline runs on the laptop with fake providers. From M1 the same code runs on the pod with real models.

## The pipeline

`src/dub/core/pipeline.py`, phases from the design:

| Phase | Steps | Notes |
|---|---|---|
| A: analysis | decode → separate ∥ ASR → diarize (ECAPA) → (several speakers: ASR again, turn by turn) → VAD on the vocals → boundary probabilities (SaT) → segment → speaker embedding + purity per unit → reference voice per speaker, a pool of clean clips per speaker and the delivery (pitch, range, level, voicing) and emotion (emotion2vec, M13) of every line | whole file; GPU-bound |
| Barrier | `mt.context`: one LLM pass over the whole transcript, then the user's cast corrections | summary, glossary, **cast sheet**; `--confirm-cast` stops here |
| B: per unit | translate windows → forms-of-address check (re-translate flagged windows) → meaning check of the short wordings (M14) → wording that fits the line's room → TTS takes → trim → QA gate (back-check ASR + voice) → timing fit → stretch | units run concurrently |
| Tail | 30 s mix tiles → subtitles timed on the dub; on export: concat → loudness → AAC → (laptop) mux | tiles are cached one by one |

Granularity: sentence ⊇ dub unit ⊇ subtitle cue.

- A **dub unit** is one speaker and 1–15 s long. It is the unit we translate, voice, fit and edit.

## The call context and the cache

Every step goes through one doorway, `Ctx` (`src/dub/core/ctx.py`):

```python
words = await cx.call("asr.transcribe", TranscribeReq(...))                       # a model
seg   = await cx.local("text.segment", segment_ops.segment, SegmentReq(...), Segmentation)  # CPU
```

1. The router picks a provider chain for the op.
2. A **call key** is computed: `blake2b(canonical_json({op, provider, impl_version, weights_rev, params, seed, request}))`.
3. If `memo/<key>.json` exists and every file it references is in the CAS, the stored result is returned (a cache hit).
4. Otherwise the provider runs, its result is stored, and returned.

Consequences:

- **Resume** after a crash is just a rerun: finished steps are hits.
- **Early cutoff:** if a step produces byte-identical output, every key downstream is unchanged.
- **Cheap edits:** changing one unit's text changes only the keys that depend on it.
- **Code changes are tracked:**
  - CPU steps include a hash of their module source in the key.
  - Providers use `impl_version` from the manifest (`auto` = source hash, used for fakes).
  - LLM prompts are hashed into the key.

Storage (`src/dub/store/`):

| Store | Holds | Source of truth? |
|---|---|---|
| `cas/` | Files named by content hash (`<hash>.wav`), written atomically | yes |
| `memo/` | One JSON per call key: small results + CAS keys | yes |
| `dub.sqlite` | Index of jobs and calls | no, rebuildable |

## Routing

`src/dub/core/router.py`. For each call the router builds a chain of providers. First match wins:

1. CLI overrides: `--use mt.*=claude_cli`, `--fake`.
2. Rules in `dub.yaml` `routes:`, matched on facts about the job and the unit (`tgt_lang`, `unit.slot_ms`, `unit.words`, `unit.asr_conf`, …). A rule can `use` specific providers or `require` a capability.
3. The chain in the langpack: source language for separation, ASR and diarization; target language otherwise.
4. `defaults:` in `dub.yaml`.

Every candidate then passes the **capability filter**:

- serves the op;
- supports the language;
- `max_out_s` is long enough for the unit;
- not a `candidate` (experiments only);
- satisfies the rule's `require`;
- can actually run here (binary on PATH, module importable).

Each decision is written to `routes.jsonl` with the rejected candidates and why, and summarised in `report.md`. `dub doctor` prints the matrix for every language.

## Providers (plugins)

A provider is one adapter per model family, described by `configs/providers/<id>.yaml`:

```yaml
id: claude_cli
op: [mt.context, mt.translate, mt.rewrite]
impl: dub.providers.claude_cli:ClaudeCLI     # class(manifest).run(op, req, ctx) -> result
caps: {langs: "*", duration_control: none}
limits: {max_concurrency: 4}
on_error: {usage_limit: pause_then_retry, retry_wait_s: [60, 300]}
```

Rules, checked by `tests/test_architecture.py`:

- `run` is a pure function of (request, params, seed).
- The core (`core/`, `store/`, `contracts/`, `ops/`) never imports `dub.providers`. Adding a model never touches the core.
- Errors are classified (`usage_limit`, `auth`, `timeout`, `bad_output`, `crash`), so the core can pause and retry or fall back to the next provider in the chain.

Runtimes:

- `inproc` (M0): the class runs in a worker thread.
- `http` (M1): the same request body is sent to a worker process on the pod, which reads and writes the shared CAS.

## Data contracts

`src/dub/contracts/v1.py`. Every request and result is a pydantic model, exported with `dub schema`. Large data never travels inside a contract: audio is referenced by CAS key. The main contracts:

| Contract | Produced by | Used by |
|---|---|---|
| `MediaInfo` | decode | everything |
| `Stems` | separate | ASR, diarize, mix |
| `WordTimeline` | ASR | segment |
| `Diarization` | diarize | segment, context |
| `Segmentation` | segment | context, translate, dub |
| `ContextSheet` + `CastSheet` | `mt.context` | translate |
| `TranslationBatch` | `mt.translate` | dub |
| `SynthRes` | TTS | fit |
| `Placement` | timing fit | mix, subtitles |
| `SubtitleTrack` | subtitles | mux |

## Segmentation (priority 1)

`src/dub/ops/segment.py`. Every ASR word gets a **boundary probability**, P(a sentence ends
right after it), from the `text.boundaries` op: SaT (`sat_12l_sm`, wtpsplit, 85 languages,
trained to cope with text without punctuation) on the pod, punctuation rules as the fallback.
Providers calibrate their output so that 0.5 is their decision threshold.

1. **Hard boundaries:** a speaker change, or a pause of at least 1.5 s.
2. **Sentences:** where the boundary probability reaches the langpack's `segment.threshold`.
3. **Over-long sentences** (more than 15 s): split by dynamic programming. A cut costs
   -log(p) minus a bonus for the pause there; units aim at 7 s.
4. **Tiny units** (under 1 s) are merged into a neighbour of the same speaker.
5. **Snapping:** unit edges move onto the speech found by an energy VAD on the separated
   vocals. Whisper starts the first word of a phrase 300–500 ms early, inside the pause
   before it; an edge in silence moves to the nearest speech (up to 800 ms), an edge inside
   speech to the edge of its region (up to 400 ms).

Measured in [m3-segmentation-timing.md](m3-segmentation-timing.md) (experiment E4).

## Timing fit (priority 2)

`src/dub/ops/timing.py`. The ladder puts quality first; changing speed is the last resort:

1. **Text first:**
   - The LLM returns `{short, target, long}` for each line.
   - A rate model (speech units per second, per language, measured for OmniVoice in E7) predicts how long each variant takes to say.
   - Pick the variant within ±8% of the slot; otherwise the longest variant that fits; otherwise the shortest.
2. **Borrow silence:** start up to 0.2 s early or end up to 0.5 s late, under the **bounded ripple** rule:
   - The gap between two lines is split at its midpoint, minus a 120 ms minimum pause.
   - A line may only borrow the unused part of its neighbour's half.
   - That part is computed from the neighbour's natural length and slot, never from where the neighbour was placed. So editing line *i* only re-fits *i−1, i, i+1*.
3. **Exact-duration engines** (OmniVoice) receive `target_ms`, kept within `safe_ratio` [0.85, 1.10] of the natural length (E3). The clip is then **trimmed to the voice** (the engine leaves ~30 ms before and ~130 ms after it), so the voice starts exactly where the clip is placed.
4. **Rewrite** (profile `final`): ask the LLM for a shorter line, at most 2 times.
5. **Stretch:**
   - pitch-preserving time stretch (ffmpeg `atempo` in M0; rubberband on the pod);
   - total speed-up target ≤ 1.10, hard cap 1.20;
   - beyond the cap the unit is flagged `overflow`.
6. **Phrases** (M11, `src/dub/ops/phrases.py`): the placed take is cut at its own silences and
   re-timed so that it pauses where its actor pauses (matched by share of speech), each piece
   within 0.87-1.15. Long pauses that the actor speaks through are shortened. The re-timed take
   is heard again, and the take as it was stays if the back-check misses it.

Every placement records its speed-up `rate` and flags. The report lists the units to review first.

`metrics.json` (and the report's "Sync and quality" table) measures the result: onset error
(|dubbed onset − original onset|), speed-up p50/p95/max, unit lengths, back-check CER, end
drift and subtitle reading speed.

## Subtitles

`src/dub/ops/subs.py`, `src/dub/ops/script.py`, `src/dub/ops/align.py`.

- **Layout per script:** breaks at spaces; between BudouX phrases for Chinese and Japanese,
  with kinsoku (no line starts with "。" or "」"); for Thai only where PyThaiNLP and BudouX
  both see a word boundary, with zero-width spaces as break hints. Right-to-left lines start
  with a RIGHT-TO-LEFT MARK. Widths follow the Netflix guides (tone marks take no width,
  half-width characters count half in CJK).
- **Timing follows the voice:** every dubbed line is transcribed again (`asr.backcheck`, the
  target language's ASR chain); the line's characters are aligned to the recognised words,
  and cue boundaries inside a line go in the pause between the words. Source subtitles use
  the original ASR words the same way. Cues may linger 0.5 s, keep a 2-frame gap and last at
  least 5/6 s when there is room.

## Forms of address: the cast sheet

LLMs translate in windows of about 12 lines. Without shared knowledge of who is male or female, who is older, and how two people relate, each window guesses differently. Typical failures: the same two people switch from "anh/em" to "tôi/bạn"; a woman's line gets masculine agreement in Spanish; 她 becomes "anh ấy".

The barrier step `mt.context` reads the whole transcript once and returns a **cast sheet**:

- per speaker: name, gender + confidence, age band, role, style, evidence;
- per ordered pair: relation, formality, and target-language address terms (`self_term`, `other_term`), with `since_ms` because relations can change;
- the audience address term;
- people who are mentioned but do not speak;
- `needs_confirmation`: uncertain points, phrased as questions for the user.

Evidence ranks, strongest first:

1. user edits;
2. explicit dialogue (titles, kinship words, gendered words);
3. the voice model;
4. context.

Gender is never inferred from a name alone.

Each translation window receives only the cast rows of the speakers present (`CastSheet.rows_for`). Its cache key therefore changes only when those rows change.

After translation, `src/dub/ops/address.py` checks every line: the listener (a vocative in the line first, then turn-taking), the expected self/other terms of the pair, generic pronouns where the pair uses kinship terms (`address_generic` in the langpack), and consistency over the whole script. Flagged windows are translated again with the problem stated (profile `final`, up to two rounds); length rewrites receive the terms and are dropped if they break them. User corrections (`dub edit … cast`, the review page, `dub run --confirm-cast`) lock the corrected rows. Results: [m4-speakers-routing.md](m4-speakers-routing.md).

## Speakers and the QA gate

- **Diarization** (`ecapa_cluster`): ECAPA embeddings of 1.5 s VAD windows, average-linkage clustering (cosine threshold 0.85; clusters under 5% of the speech are absorbed), then turns re-cut at the VAD pauses. With more than one speaker the ASR runs again turn by turn, so no word crosses a speaker change.
- **Purity** of a unit: the share of its time spoken by its speaker (risk score, `metrics.json`).
- **Reference voice**: per speaker, the pure 3–10 s line closest to the speaker's centroid.
- **QA gate** (`src/dub/ops/qa.py`) for every take: back-check CER, truncation (the end of the line is heard), and voice: the take must be closer to its own speaker than to any other and keep at least half the speaker's own similarity. The `final` profile tries up to `takes` seeds and keeps the best.

## Human edits

Edits are stored on the laptop and sent with every run. Each kind enters the pipeline where it re-runs the least:
- split and merge are applied before translation, using windows cut on the unedited units;
- text replaces a translation;
- speaker, nudge and seed are applied after translation.

Together with per-tile mixing, a one-line fix redoes one TTS call and one or two tiles. See [m2-edit-loop.md](m2-edit-loop.md).

## Throughput (M5)

- **Continuous batching in the workers.** One runner thread per worker runs the models; calls queued while it is busy, with the same provider, op and params, run as one batch (`run_batch`, up to `limits.max_batch`). OmniVoice, the back-check ASR and ECAPA batch; nothing waits for a batch to fill.
- **LLM in parallel with TTS.** Each translated window is voiced ahead while the other windows are still being translated; the voicing pass then finds those takes in the cache.
- **Single flight.** Identical calls in flight at the same time (two target languages of one video, a line voiced ahead and then for real) are computed once.
- **24 GB profile.** After phase A the models only phase A needs (separation, sentence boundaries, the source ASR unless it is also the back-check) are unloaded on GPUs under 40 GB; workers hand cached GPU memory back after every batch, and out-of-memory errors are retried.
- **Measuring.** dubd samples GPU utilisation during every job (`gpu.csv`); `dub bench speed` splits the wall time into stages, lanes and ops. Details: [m5-throughput.md](m5-throughput.md).

## Design rules

- The scheduler may change **when** work runs, never **what** is produced (ADR-014). Results are reproducible, so resume and golden tests work.
  One measured exception (M5): GPU batching. A line synthesised in a batch can come out as a different (equally valid) take than the same line alone, because batched kernels round differently and the diffusion sampler amplifies it; each line still samples from its own seeded generator. Every take is stored, so reruns, resumes and edits reuse it; only a line recomputed without its cache entry can change. The trade buys 3.9x TTS throughput.
- No new abstraction without two concrete users.
- Defaults change only through measured comparisons (the "swap gate").
- Never infer gender from names.
- Everything in the repo is English; the code is Python only.
