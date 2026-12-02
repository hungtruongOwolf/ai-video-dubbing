# Configuration

Everything that decides *what* runs lives in `configs/`. The code decides *how*.

```
configs/
  dub.yaml                 profiles, timing, mix, translation windows, defaults, routing rules
  langpacks/<lang>.yaml    one file per language
  providers/<id>.yaml      one manifest per model / adapter
  prompts/*.md             LLM prompts (hashed into the cache key)
```

Set `DUB_CONFIG_DIR` or pass `--config-dir` to use another folder.

## Add a language

Create `configs/langpacks/<lang>.yaml`:

```yaml
lang: ko
name: Korean
iso639_2: kor
speech_unit: char        # syllable | char | word: what the rate model counts
units_per_s: 7.0         # natural TTS speaking rate (see experiments/tts_rate.py, E7)
joiner: " "              # "" for languages written without spaces
segment: {max_unit_s: 15, target_unit_s: 7, min_unit_s: 1.0, hard_pause_s: 1.5, threshold: 0.5}
subs: {cpl: 18, cps: 12, max_lines: 2}  # cpl in display width (CJK half-width counts half)
address_generic: []     # pronouns that are wrong where a pair uses kinship terms (vi: tôi, bạn...)
chains:
  asr.transcribe: [whisper_large_v3]
  tts.synthesize: [omnivoice]
```

Languages without a langpack use `langpacks/default.yaml`.

- `address_generic` feeds the forms-of-address checker: a line with one of these words is
  flagged when the cast sheet gives that pair kinship or title terms. Leave it empty for
  languages without such a system.

- `segment.threshold` applies to *calibrated* boundary probabilities: every boundary provider
  maps its own decision threshold to 0.5 (SaT: `threshold` in its manifest, chosen by E4).
  Lower it for a language where sentences are under-split.
- Subtitle layout needs no setting: line breaks follow the script (spaces; BudouX phrases for
  zh/ja; dictionary words for Thai), see `src/dub/ops/script.py`.

## Add a model

1. Write an adapter class in `src/dub/providers/` with `__init__(self, manifest)` and `run(self, op, req, ctx)`. The request and result types for each op are in `src/dub/contracts/v1.py`. `src/dub/providers/fake.py` is the simplest example.
2. Add `configs/providers/<id>.yaml`:

```yaml
id: my_tts
op: [tts.synthesize]
impl: dub.providers.my_tts:MyTTS
impl_version: "1"          # bump when a code change alters the output ("auto" = source hash)
weights: {hf: org/model, revision: "<commit sha>"}
params: {steps: 32}        # part of the cache key
caps:
  langs: [en, zh, vi]      # or "*"
  duration_control: exact  # exact | relative | rate | none | preserving
  max_out_s: 15
  needs_ref_text: false
limits: {max_concurrency: 4}
status: candidate          # candidates are used only in experiments until they win the swap gate
```

3. Reference it from a langpack chain, a rule, or `--use tts.synthesize=my_tts`.

`dub doctor` shows whether it can run here, and why not.

## Add a routing rule

Rules in `dub.yaml` are checked before the langpack chain; the first match wins.

```yaml
routes:
  tts.synthesize:
    - {id: short-line, when: {unit.slot_ms: {lt: 1300}}, require: {duration_control: exact}}
    - {id: zh-drama,   when: {tgt_lang: zh, profile: final}, use: [fish_s2_pro, omnivoice]}
```

`when` facts available today:

- job: `src_lang`, `tgt_lang`, `profile`;
- unit (for `tts.synthesize`): `unit.slot_ms`, `unit.words`, `unit.asr_conf`.

Conditions:

- a value means equality;
- a list means membership;
- a dict uses operators: `{lt, lte, gt, gte, eq, ne, in}`.

`use` replaces the candidates; `require` filters them by capability.

## Profiles

```yaml
profiles:
  draft: {tts_chain: incumbent_only, llm_rewrite: false, max_rewrites: 0}
  final: {tts_chain: langpack,       llm_rewrite: true,  max_rewrites: 2, takes: 3}
```

A profile only changes what happens after the text layer. Lines you fix in a draft survive the switch to final.

`params` lays provider parameters over the manifest's, per profile. Drafts use it for
OmniVoice's diffusion steps (experiment E9):

```yaml
  draft: {tts_chain: incumbent_only, llm_rewrite: false, max_rewrites: 0, params: {omnivoice: {num_step: 16}}}
```

`backcheck: true` (the default in both) transcribes every dubbed line again with the target
language's ASR: subtitle cues then follow the new voice, and the line's CER feeds the risk
score. Set it to `false` to save one ASR call per line.

`takes` (final: 3) is how many seeds a line may try until a take passes the QA gate; the
best-scoring take is kept when none passes. With `takes: 1` the gate still runs and its
verdict goes to the report and the review page. The final profile also re-translates
windows flagged by the forms-of-address checker (up to two rounds).

## QA gate

```yaml
qa:
  cer_max: 0.15        # back-check character error rate
  sim_ratio_min: 0.5   # voice similarity, relative to the speaker's own lines
  other_margin: 0.05   # fail when the take sounds more like another speaker
  voice_min_ms: 1200   # shorter takes are not judged on voice
  tail_min: 0.6        # share of the line's last quarter the ASR heard (truncation)
  end_rise_max_st: 2.0 # a statement may rise this much at its end (semitones; 0 = no check)
```

Why these values: [m4-speakers-routing.md](m4-speakers-routing.md#voices-and-the-qa-gate).
The end-of-statement check runs for languages whose langpack lists `rising_tone_marks`
(Vietnamese: sắc, hỏi, ngã): a line ending with a full stop whose last syllable has none of
them must not rise at its end
([m11-phrase-timing.md](m11-phrase-timing.md#statements-that-rise-at-their-end)).

Two timing settings guard the sound of the voice: `timing.stretch_engine: atempo` (the
rubberband stretch made voices robotic) and `timing.min_rate: 0.8` (an exact engine is never
asked to read slower than 0.8x the average rate, a take that comes out slower is sped up to it,
and M11 does not slow a take's speech past it to meet the actor's phrases; a short line's floor
is measured against its planned length). `timing.phrase_rate: [0.9, 1.1]` is the one rate a
re-timed line (M11) plays at, its fit's stretch included. `timing.pace_follow: 0.7` and
`timing.pace_range: [0.85, 1.25]` plan each line at its actor's pace (`dub.ops.pace`; 0 = every
line at the average rate). See [m15-review-feedback.md](m15-review-feedback.md).

## Cast corrections

The cast sheet the LLM writes can be corrected; corrected rows are locked and only the
translation windows of those speakers are translated again:

```bash
dub run VIDEO --to vi --confirm-cast                 # stop after the cast sheet, print it
dub edit VIDEO --to vi cast S2 gender=female name=Linda
dub edit VIDEO --to vi cast S1>S2 self_term=mẹ other_term=con
dub run VIDEO --to vi                                 # the analysis is reused
```

The review page has the same fields in its cast panel.

## Switch the TTS engine of a language

Engines are chosen per language by the langpack chain (profile `final`) or by `defaults`.
To voice Vietnamese with VieNeu-TTS instead of OmniVoice, in `configs/langpacks/vi.yaml`:

```yaml
chains:
  tts.synthesize: [vieneu_v3_turbo, omnivoice]   # first runnable wins, OmniVoice as fallback
```

and in `configs/providers/vieneu_v3_turbo.yaml` set `status: active` (a `candidate` is
only used when named explicitly: `--use tts.synthesize=vieneu_v3_turbo`). Its env (`tts2`) is
installed by dubd on the next `dub up`.

## Throughput

```yaml
throughput:
  units_in_flight: 24          # lines voiced at the same time; bounds the TTS batch
  free_phase_a_models: auto    # unload separation / source ASR / SaT after phase A (GPUs < 40 GB)
```

A provider batches when its manifest allows it and its adapter has `run_batch`:

```yaml
limits: {max_concurrency: 32, max_batch: 16}   # calls in flight per job / largest batch
```

With `batch_by_length: true` in `limits` (OmniVoice), the worker fills a batch with the queued
calls closest in length to the oldest one (`target_ms`, else characters of text) instead of in
arrival order, because the model pads every item of a batch to the longest one.

One run can override provider parameters without editing a manifest (the values are part of
the cache keys, so the variant is cached apart):

```bash
dub run VIDEO --to vi --remote --param whisper_large_v3.batch_size=16
dub bench speed VIDEO --to vi --remote --profile final --fresh   # time it, nothing from cache
dub run VIDEO --to vi,es,ja --remote                             # three languages, one analysis
dub run VIDEO --to vi --remote --param dub.voice.audition=4      # a dub.yaml setting, this run only
```

## Voice and mix

```yaml
voice:
  audition: 1                  # reference clips tried per speaker (1 = off; M7 measured no gain)
  audition_cer_slack: 0.05     # intelligible: back-check CER within this of the best clip
  self_ref: true               # a Vietnamese reference in each actor's own voice (OmniVoice)
  self_ref_lid_min: 0.98       # ...from sentences Whisper hears as Vietnamese at least this sure
  self_ref_cer_max: 0.1        # ...that say their words
  self_ref_margin_min: 0.02    # ...closer to their own speaker than to the next by this
  self_ref_keep: 2             # ...this many joined (~5 s)
mix:
  match_level: true            # each line at the level of the original line
  level_max_dev_db: 10.0       # original level, at most this far from the speaker's median
  level_max_gain_db: 24.0
```

- **Audition** (off by default, no gain measured in M7): before voicing, each speaker's candidate reference clips (the most typical
  ones) say the langpack's `calibration` sentences. Among the clips whose takes are
  intelligible, the one whose takes sound closest to the speaker (embedding similarity) is
  kept. The same takes measure the silence an exact-duration engine adds inside the length
  it is asked for; every later request for that voice is lengthened by it.
- **Self-references** (`voice.self_ref`): OmniVoice clones by continuing its prompt, so a
  Chinese reference gives Vietnamese with a Chinese accent, the more so the longer it is.
  While the script is translated, each clip a line is voiced from (each speaker's reference
  and the delivery clips of M12) says the langpack's eight `self_ref` sentences; those heard
  as Vietnamese, saying their words, closest to their own speaker by `self_ref_margin_min`
  and with the cast gender are kept, and the two closest to the actor, joined, become the
  clip's Vietnamese reference. A clip with none keeps its own (a delivery clip: its speaker's).
  Only engines with `caps.ref_accent` use them (VieNeu does not copy the language). The job
  writes `self_refs.json` (every candidate and its checks) and `metrics.self_refs`.
  See `docs/accent-references.md`.
- **Level**: OmniVoice returns every line at about its reference clip's level. Each line
  gets the gain that brings it to the level of the original line in the separated vocals
  (`ops/level.py`).

## Timing

See `timing:` in `dub.yaml` and the ladder in [architecture.md](architecture.md#timing-fit-priority-2).
- `strict: true` halves the borrowing limits, for content that must stay tightly in sync.

## Prompts

`configs/prompts/mt_context.v1.md`, `mt_translate.v1.md` and `mt_rewrite.v1.md` are the system prompts of the `claude_cli` provider.

- Editing a prompt changes the cache key, so the affected calls re-run.
- The translator's and the rewriter's prompt also get the language pair's style guides,
  `configs/prompts/style/<tgt>.md` and `<src>-<tgt>.md`, and the reviewer's corrections,
  `configs/lessons/<src>-<tgt>.jsonl` (`translate.style`, `translate.max_lessons`; the lessons
  closest to the window when there are more). Record a correction with
  `dub lessons add VIDEO --from zh --to vi --src-text ... --bad ... --good ... --why ...`, or
  turn the lines re-written on the review page into lessons with
  `dub lessons harvest VIDEO --from zh --to vi`. A new lesson re-translates the video on its
  next run ([m15-review-feedback.md](m15-review-feedback.md#translation-style-guides-and-the-reviewers-corrections)).
- Keep the old file and create `v2` if you want to compare the two versions.
