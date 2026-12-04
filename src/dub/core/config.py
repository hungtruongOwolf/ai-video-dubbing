"""Load the YAML configuration from the `configs/` directory.

configs/
  dub.yaml              global settings: profiles, timing, routing rules, defaults
  langpacks/<lang>.yaml one file per language: speaking rate, subtitles, preferred chains
  providers/<id>.yaml   one manifest per model: which ops it serves and its capabilities
  prompts/*.md          LLM prompts (the prompt text is part of the cache key)

Adding a language = adding a langpack. Adding a model = adding a manifest (+ an adapter).
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from dub.contracts.v1 import SegmentParams


class Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- providers


class Caps(Cfg):
    langs: list[str] | Literal["*"] = "*"
    duration_control: Literal["exact", "relative", "rate", "none", "preserving"] = "none"
    max_out_s: float | None = None
    needs_ref_text: bool = False
    # clones by continuing its prompt: the reference's language carries into the output (a
    # Chinese reference gives Vietnamese with a Chinese accent; voice.self_ref)
    ref_accent: bool = False
    sample_rate: int | None = None


class Limits(Cfg):
    max_concurrency: int = 4  # calls in flight from one job (the executor's semaphore)
    max_batch: int = 1  # worker: queued calls run together when the provider has run_batch
    # worker: fill a batch with the queued calls closest in length to the oldest one (target_ms,
    # else characters of text) instead of in arrival order; for models that pad every item
    # of a batch to its longest one
    batch_by_length: bool = False


class OnError(Cfg):
    usage_limit: Literal["fail", "pause_then_retry"] = "fail"
    retry_wait_s: list[float] = Field(default_factory=lambda: [30.0, 120.0])


class ProviderManifest(Cfg):
    id: str
    op: list[str]
    runtime: Literal["inproc", "cli", "http"] = "inproc"
    impl: str | None = None  # "module.path:ClassName" for the inproc runtime
    env: str | None = None  # http runtime: name of the worker env (its venv, pod/envs/<env>.txt)
    # The worker process (default: the env's). A provider given its own worker runs in its own
    # process from the same venv, so its calls do not queue behind the env's other models (M10:
    # a 10 ms speaker embedding waited behind OmniVoice batches, back-checks behind Whisper).
    worker: str | None = None
    preload: bool = True  # http runtime: load the model when the worker starts
    requires_bin: list[str] = Field(default_factory=list)  # programs that must be on PATH
    impl_version: str = "1"  # bump when an adapter change alters its output
    # packages pinned in pod/envs/<env>.txt whose versions are part of every result key
    libs: list[str] = Field(default_factory=list)
    weights: dict[str, Any] | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    # per-op params on top of `params` (e.g. a stronger LLM for one op only)
    op_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # op -> file in prompts/; "op+param" -> a prompt the op reads only with that param on
    prompt_files: dict[str, str] = Field(default_factory=dict)
    caps: Caps = Field(default_factory=Caps)
    limits: Limits = Field(default_factory=Limits)
    on_error: OnError = Field(default_factory=OnError)
    status: Literal["active", "candidate"] = "active"
    fake: bool = False  # fake provider, selected by --fake
    license: str | None = None
    description: str = ""

    @property
    def weights_rev(self) -> str | None:
        if not self.weights:
            return None
        return str(self.weights.get("revision") or self.weights.get("hf") or "")


# ---------------------------------------------------------------- langpacks


def worker_of(m: ProviderManifest) -> str:
    """The worker process that hosts an http provider: its own, or its env's."""
    return m.worker or m.env or ""


class SegmentCfg(Cfg):
    max_unit_s: float = 15.0
    target_unit_s: float = 7.0
    min_unit_s: float = 1.0
    hard_pause_s: float = 1.5
    threshold: float = 0.5  # calibrated boundary probability at which a sentence ends


class SubsCfg(Cfg):
    cpl: int = 42  # characters per line
    cps: float = 17.0  # characters per second
    max_lines: int = 2


class Langpack(Cfg):
    lang: str
    name: str = ""
    iso639_2: str = "und"  # 3-letter code for container metadata
    speech_unit: Literal["syllable", "char", "word"] = "syllable"
    units_per_s: float = 4.5  # average speaking rate (estimate; E7 in M3 measures it)
    # A comfortable rate for a dub (pauses included): a line that would run faster gets more
    # of its room (timing.comfort); None = the slot as before
    comfort_units_per_s: float | None = None
    # ...and a voiced rate (pauses left out) the dub's speech is slowed down to (atempo, never
    # under timing.phrase_rate's floor in all), into the silence after the line; None = off
    comfort_voiced_per_s: float | None = None
    # M18: the shortest pause at a sentence break and at a comma inside a dubbed line (the
    # silence after the line pays for it, timing.pause_lengthen); None = as voiced
    pause_stop_ms: int | None = None
    pause_comma_ms: int | None = None
    joiner: str = " "  # "" for zh/ja/th
    # M8: a short line takes longer than its units at the average rate (the onset, the
    # lengthened last syllable). Its planned length is multiplied by short_boost up to
    # short_units units, the boost fading to none at twice that. 1.0 = linear only.
    short_boost: float = 1.0
    short_units: int = 0
    segment: SegmentCfg = Field(default_factory=SegmentCfg)
    subs: SubsCfg = Field(default_factory=SubsCfg)
    chains: dict[str, list[str]] = Field(default_factory=dict)  # op -> preferred providers
    # Pronouns that are wrong where a relation calls for kinship terms (dub.ops.address).
    address_generic: list[str] = Field(default_factory=list)
    # Two plain sentences in the language: each voice speaks them once so we can measure the
    # silence the TTS adds inside the length we ask for, and ask for that much more.
    calibration: list[str] = Field(default_factory=list)
    # neutral sentences voiced from each actor's clip into a target-language reference
    # (voice.self_ref)
    self_ref: list[str] = Field(default_factory=list)
    # The lists (self_ref, self_ref_emotion) are ordered best first by measurement, so that
    # voice.self_ref_first may voice only the first of them
    self_ref_ordered: bool = False
    # The same per emotion (emotion2vec's classes: angry, sad, happy, fearful, surprised,
    # disgusted): a delivery clip heard in that emotion says these instead of the neutral ones,
    # so its reference keeps the emotion (M16 experiment, experiments/emo_ref.py)
    self_ref_emotion: dict[str, list[str]] = Field(default_factory=dict)
    # A line made only of these (laughter, a cry, a filler: 哈哈, 啊, "uh-huh") keeps its
    # original audio: dubbed, "Ha" sounds fake and rarely fits a 20 ms slot. A regex matched
    # against the whole line, lower-cased, without spaces and punctuation; "" = none.
    interjections: str = ""
    # Sentence-final particles the back-check ASR swaps for one another with no change of
    # meaning or of mouth shape ("Nó ăn được à?" heard as "nó ăn được hả"): a line ending in
    # one that is heard ending in another of its group is not misheard (dub.ops.qa).
    final_particles: list[list[str]] = Field(default_factory=list)
    # Combining tone marks of a syllable that rises (vi: sắc, hỏi, ngã). Set, the QA gate
    # checks that a statement ending in any other syllable does not rise at its end
    # (qa.end_rise_max_st); unset, no such check ([] checks every statement).
    rising_tone_marks: list[str] | None = None

    def is_interjection(self, text: str) -> bool:
        if not self.interjections:
            return False
        bare = re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", text).lower())
        return bool(bare) and re.fullmatch(self.interjections, bare) is not None

    def segment_params(self) -> SegmentParams:
        s = self.segment
        return SegmentParams(
            max_unit_ms=int(s.max_unit_s * 1000),
            target_unit_ms=int(s.target_unit_s * 1000),
            min_unit_ms=int(s.min_unit_s * 1000),
            hard_pause_ms=int(s.hard_pause_s * 1000),
            joiner=self.joiner,
            threshold=s.threshold,
        )


# ---------------------------------------------------------------- dub.yaml


class Profile(Cfg):
    tts_chain: Literal["incumbent_only", "langpack"] = "langpack"
    llm_rewrite: bool = False
    max_rewrites: int = 2
    backcheck: bool = True  # transcribe every dubbed line again: subtitle timing + CER
    takes: int = 1  # QA gate: up to this many takes (seeds) per line; 1 = check and flag only
    # Per-provider params laid over the manifest's, e.g. {omnivoice: {num_step: 16}}.
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class TimingCfg(Cfg):
    variant_window: float = 0.08  # a variant predicted within ±8% of the slot "fits"
    safe_ratio: tuple[float, float] = (0.85, 1.10)  # how far an exact engine may be squeezed (E3)
    # the slowest an exact engine is asked to read a line, against the average rate
    min_rate: float = 0.8
    # time stretch of the voice: "atempo" (WSOLA) or "rubberband" (when ffmpeg has it). On 80
    # lines of the 38-minute drama, DNSMOS OVRL fell 0.40 (0.87x) and 0.56 (1.15x) with
    # rubberband (pitchq=quality, transients=smooth); atempo did not lower it
    stretch_engine: str = "atempo"
    rate_p95: float = 1.10  # faster than this => try a rewrite (if the profile allows)
    rate_cap: float = 1.20  # hard ceiling; beyond it the unit is flagged "overflow"
    early_start_ms: int = 200  # max early start
    late_end_ms: int = 500  # max late end
    min_pause_ms: int = 120  # minimum pause kept between two lines
    tail_guard_ms: int = 150  # space kept before the next line
    strict: bool = False  # tightly synced content: halve the borrowing limits
    # M14: a wording fits when it fits the line's room (the slot and its share of the pauses
    # around it): the full wording before the short one
    variant_room: bool = True
    # M11: a take pauses where its actor pauses (dub.ops.phrases): the take cut at its
    # silences and played at one rate, within phrase_rate of the TTS's own pace (the fit's
    # stretch included)
    phrase_align: bool = True
    phrase_pause_ms: int = 250  # the actor's pauses shorter than this are not pauses
    phrase_rate: tuple[float, float] = (0.9, 1.1)
    # M16: the take's pauses at the text's own breaks (. ! ? … , ; : inside the line) are not
    # shortened where the actor speaks through them
    phrase_keep_punct: bool = True
    # M16: an exact engine is asked for at least the line at the langpack's comfortable rate
    # (comfort_units_per_s, at the actor's pace), within the line's room
    comfort: bool = True
    # M18: pauses at the text's breaks lengthened to the langpack's pause_stop_ms /
    # pause_comma_ms, into the line's own half of the gap after it, before the slowdown
    pause_lengthen: bool = True
    # A line is planned at the actor's pace in it (dub.ops.pace): (their rate in the line /
    # their median rate) ** pace_follow, within pace_range; 0 = every line at the average rate
    pace_follow: float = 0.7
    pace_range: tuple[float, float] = (0.85, 1.25)


class QaCfg(Cfg):
    cer_max: float = 0.15  # back-check character error rate
    # M15: a clip whose last 30 ms are within this many dB of its loudest frame was cut off
    # (dub.ops.media.end_level); every placed line is measured (metrics cut_off). With
    # cut_retake, an exact engine's take cut off fails and its retakes get 25% more time
    cut_end_db: float = -20.0
    cut_retake: bool = True
    sim_ratio_min: float = 0.5  # voice similarity / the speaker's own similarity
    other_margin: float = 0.05  # fail when another speaker's centroid is closer by this much
    twin_sim: float = 0.8  # ...unless the two centroids are this close (similar voices)
    # M8: fail a take that Whisper (language auto) hears as the SOURCE language: a cloned
    # voice carrying its actor's accent. Takes shorter than lid_min_ms are not judged
    # (language identification is unreliable on a second of speech).
    source_lid: bool = False
    lid_min_ms: int = 1500
    voice_min_ms: int = 1200  # shorter takes are not judged on voice
    tail_min: float = 0.6  # share of the line's last quarter that the ASR heard
    # semitones a statement may rise over its last 300 ms (langpacks with rising_tone_marks);
    # 0 = no check
    end_rise_max_st: float = 2.0


class MixCfg(Cfg):
    bed_gain_db: float = 0.0
    loudness_lufs: float = -16.0
    # each line at the level of the original line (separated vocals), see ops/level.py
    match_level: bool = True
    level_max_dev_db: float = 10.0
    level_max_gain_db: float = 24.0
    # Laughter, cries, screams between the lines (no words heard in them) stay in the dub
    # (dub.ops.nonverbal); gaps shorter than nonverbal_min_ms are left out.
    keep_nonverbal: bool = True
    # Scale the separated stems so that they add up to the mix (the separator normalises each)
    rebalance_stems: bool = True
    nonverbal_min_ms: int = 200  # M10: a 250 ms cry between the song and a line was left out
    nonverbal_pad_ms: int = 150


class ThroughputCfg(Cfg):
    # Units voiced at the same time. Workers batch what is queued, so this is also the
    # largest batch the TTS can see (with its manifest's limits.max_batch).
    units_in_flight: int = 8
    # After phase A, unload the models only phase A uses (separation, source ASR, sentence
    # boundaries) so the TTS batches have room. "auto": on GPUs under 30 GB (24 GB cards).
    free_phase_a_models: bool | Literal["auto"] = "auto"
    # dubd: jobs analysing at once (separation, ASR, speakers); the others translate or voice
    analyses_at_once: int = 1
    # CPU steps (ffmpeg, numpy) a job runs at once; 0: from the container's CPU quota less a
    # core per model worker (dub.core.cpus, M19: 256 at once on a 21-CPU quota throttled it)
    cpu_steps_in_flight: int = 0
    # M19: count the voices on the mix first; with several, the source is transcribed turn by
    # turn only (its whole-file pass served only the language); false: both passes, as before
    voices_first: bool = True
    # M19: on the pod, write the job's files and results to the container disk and copy what
    # outlives the pod to the network volume after the job (dub.store.tier); false: straight
    # to the volume, ~30 ms a write (the laptop has no second tier: no effect there)
    local_store: bool = True


class TranslateCfg(Cfg):
    window_units: int = 12  # units per LLM call
    context_units: int = 3  # neighbouring units sent along as context
    # M14: tell the translator how long each line may run with the pauses around it (max_units,
    # prompt mt_translate.v3.md); off: the translator barely used it
    room_hint: bool = False
    # M14 (final profile): an LLM checks every short wording against the full one; a short
    # that loses or changes the meaning is corrected, or dropped when nothing shorter keeps it
    check_short: bool = True
    # M18: a rewrite (a fast line shortened while voicing) is checked the same way: one that
    # loses meaning takes the LLM's corrected wording, else the line keeps its wording
    check_rewrite: bool = True
    check_short_items: int = 60  # lines per call
    # the language pair's style guides and the reviewer's corrections in the translator's and
    # the rewriter's prompt (dub.ops.style); past max_lessons, the ones closest to the window
    style: bool = True
    max_lessons: int = 60


class RouteRule(Cfg):
    id: str
    when: dict[str, Any] = Field(default_factory=dict)
    use: list[str] | None = None
    require: dict[str, Any] = Field(default_factory=dict)


class VoiceCfg(Cfg):
    # Reference clips auditioned per speaker before voicing (1 = take the most typical clip).
    # Each says the langpack's two calibration sentences; the clip whose takes sound most like
    # the speaker (embedding similarity), among the intelligible ones, is kept.
    audition: int = 1  # off by default: no gain measured (M7, docs/m7-quality-pass.md)
    audition_cer_slack: float = 0.05  # intelligible: back-check CER within this of the best
    # M12: each line voiced from the speaker's clean clip whose delivery (pitch, range, level,
    # voicing) is closest to the line's own, out of up to `styles` clips (ops/prosody.py); a
    # pool clip only when closer than the usual reference by `style_margin` (z units)
    emotion_refs: bool = True
    styles: int = 12
    style_margin: float = 0.5
    # M13: what "closest delivery" means: prosody (pitch, range, level, voicing), emotion
    # (emotion2vec embeddings) or both; in the last two a clip must beat the usual reference
    # by style_margin_rel (median units)
    style_by: str = "both"  # M13 A/B: see docs/m13-emotion2vec.md
    style_margin_rel: float = 0.25
    # Engines with caps.ref_accent voice every line from a reference in the target language,
    # in the actor's own cloned voice: the langpack's `self_ref` sentences voiced from the
    # actor's clip, those that pass the checks (language >= self_ref_lid_min, CER <=
    # self_ref_cer_max, closest to their own speaker by self_ref_margin_min, gender as cast),
    # the `self_ref_keep` closest to the actor joined (dub.ops.self_ref; accent-references.md)
    self_ref: bool = False
    self_ref_lid_min: float = 0.98
    self_ref_cer_max: float = 0.1
    self_ref_margin_min: float = 0.02
    # dub run --series: a speaker is an actor of the series when its voice centroid is this
    # close to the actor's (ECAPA cos; voices closer than qa.twin_sim 0.8 count as near-twins
    # elsewhere) and closer than to any other actor by series_margin
    series_match_min: float = 0.8
    series_margin: float = 0.05
    self_ref_keep: int = 2
    # None passed: keep the best that failed only on the language, from this p(lang) up
    # (dub.ops.self_ref.pick_relaxed); 0 = off (the actor's clip as it is)
    self_ref_lid_floor: float = 0.9
    # Voice a clip's candidates in rounds of this many sentences per group (the neutral ones,
    # each emotion's), stopping a group once self_ref_keep of it pass; 0 = all at once
    self_ref_rounds: int = 0
    # M19: a candidate's checks cheapest first (speaker embedding, back-check, language),
    # none after its first failure; the references kept are the same
    self_ref_cascade: bool = True
    # M19: the back-check and the language pass only for the candidates each pick ranks first,
    # until it is decided (the same picks as checking all of them)
    self_ref_ranked: bool = True
    # M19: with a langpack whose lists are ordered best first (self_ref_ordered), each group's
    # first N sentences are voiced, and the rest only for a group with fewer than
    # self_ref_keep of them passing; 0 = every sentence at once
    self_ref_first: int = 0
    # A delivery clip whose line has a clear emotion (emotion2vec, not neutral, >= 0.5) says
    # the langpack's self_ref_emotion sentences of that emotion; the neutral ones flattened it
    # (M16: owner's blind rating of emotion 3.73 -> 4.75 on 14 lines)
    self_ref_emotion: bool = True
    # ...and every line with a clear emotion is voiced from its clip saying sentences of the
    # LINE's emotion (one reference per clip and emotion), the clip's own emotion aside
    self_ref_emotion_lines: bool = True


class SpeakersCfg(Cfg):
    # Readings of the script by the LLM (text.speakers), voted line by line (ops/speakers.py).
    votes: int = 3
    # M19: a script longer than one window of text.speakers is read cast first, then every
    # window at once (SpeakersReq.cast_first)
    parallel_windows: bool = False
    # M19: the lines of each window read at once (0: the engine's own window_lines); smaller
    # windows answer sooner. Only scripts read cast first (longer than one engine window).
    cast_window_lines: int = 0
    # M19: with burned-in subtitles, the readings start from the subtitle cues while the turns
    # are being transcribed (pipeline._early_readings)
    early_from_subtitles: bool = False


class DubConfig(Cfg):
    version: int = 1
    profile: str = "draft"
    profiles: dict[str, Profile] = Field(default_factory=lambda: {"draft": Profile()})
    timing: TimingCfg = Field(default_factory=TimingCfg)
    qa: QaCfg = Field(default_factory=QaCfg)
    mix: MixCfg = Field(default_factory=MixCfg)
    voice: VoiceCfg = Field(default_factory=VoiceCfg)
    speakers: SpeakersCfg = Field(default_factory=SpeakersCfg)
    translate: TranslateCfg = Field(default_factory=TranslateCfg)
    throughput: ThroughputCfg = Field(default_factory=ThroughputCfg)
    defaults: dict[str, list[str]] = Field(default_factory=dict)
    routes: dict[str, list[RouteRule]] = Field(default_factory=dict)


# ---------------------------------------------------------------- loader

# Ops whose chain comes from the SOURCE language; every other op uses the TARGET language.
SOURCE_SIDE_OPS = {
    "audio.separate",
    "asr.transcribe",
    "asr.align",
    "audio.diarize",
    "text.boundaries",
    "text.speakers",
}
# An op without its own chain in a langpack or in `defaults:` uses the chain of this op.
CHAIN_FALLBACK = {"asr.backcheck": "asr.transcribe"}


class Config:
    def __init__(
        self,
        root: Path,
        dub: DubConfig,
        langpacks: dict[str, Langpack],
        providers: dict[str, ProviderManifest],
    ):
        self.root = root
        self.dub = dub
        self.langpacks = langpacks
        self.providers = providers

    @property
    def prompts_dir(self) -> Path:
        return self.root / "prompts"

    def langpack(self, lang: str) -> Langpack:
        if lang in self.langpacks:
            return self.langpacks[lang]
        base = self.langpacks.get("default", Langpack(lang="default"))
        return base.model_copy(update={"lang": lang})

    def profile(self, name: str | None = None) -> Profile:
        name = name or self.dub.profile
        if name not in self.dub.profiles:
            raise KeyError(f"Profile '{name}' is not defined in dub.yaml")
        return self.dub.profiles[name]

    def fake_provider_for(self, op: str) -> str | None:
        for p in self.providers.values():
            if p.fake and op in p.op:
                return p.id
        return None


def default_config_dir() -> Path:
    env = os.environ.get("DUB_CONFIG_DIR")
    if env:
        return Path(env)
    # src/dub/core/config.py -> <repo root>/configs
    return Path(__file__).resolve().parents[3] / "configs"


def _load_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(root: Path | None = None) -> Config:
    root = Path(root) if root else default_config_dir()
    if not (root / "dub.yaml").exists():
        raise FileNotFoundError(f"{root / 'dub.yaml'} not found (set DUB_CONFIG_DIR?)")
    dub = DubConfig.model_validate(_load_yaml(root / "dub.yaml"))
    langpacks: dict[str, Langpack] = {}
    for p in sorted((root / "langpacks").glob("*.yaml")):
        lp = Langpack.model_validate(_load_yaml(p))
        langpacks[lp.lang] = lp
    providers: dict[str, ProviderManifest] = {}
    for p in sorted((root / "providers").glob("*.yaml")):
        m = ProviderManifest.model_validate(_load_yaml(p))
        if m.id in providers:
            raise ValueError(f"Duplicate provider id '{m.id}' ({p})")
        providers[m.id] = m
    return Config(root=root, dub=dub, langpacks=langpacks, providers=providers)
