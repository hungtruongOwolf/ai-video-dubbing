"""The standard cascade: audio -> separate -> ASR -> diarize -> segment -> context (cast
sheet) -> translate -> TTS -> timing fit -> mix + subtitles.

This runs where the models are: on the laptop with fake providers in M0, on the GPU pod
from M1. It only ever sees the AUDIO track. The laptop keeps the video and does the final
mux (see `dub.laptop`).

Phases (from the design):
  Phase A  analysis of the whole file (separate, ASR, diarize, segment)
  Barrier  one LLM context pass over the whole transcript: summary, glossary, cast sheet
  Phase B  per-unit streaming: translate windows -> TTS -> fit -> stretch; then mix
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import statistics
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dub.contracts.v1 import (
    Attribution,
    AudioReq,
    AudioRes,
    Boundaries,
    BoundaryReq,
    ContextReq,
    ContextSheet,
    CutReq,
    DecodeReq,
    Diarization,
    DiarizeReq,
    Edit,
    Embeddings,
    EmbedReq,
    EmotionReq,
    Emotions,
    EndLevel,
    EndRise,
    ExportReq,
    HardsubCue,
    HardsubFix,
    HardsubReq,
    JoinReq,
    JoinRes,
    LineLevel,
    LineLevelReq,
    MediaInfo,
    PauseReq,
    PauseRes,
    PhraseReq,
    PhraseRes,
    Placement,
    ProsodyReq,
    ProsodyRes,
    RebalanceReq,
    RefBank,
    RefsReq,
    RewriteReq,
    Segmentation,
    SegmentReq,
    SeparateReq,
    ShortCheck,
    ShortCheckReq,
    ShortItem,
    SpeakerLine,
    SpeakersReq,
    SpeakerVoice,
    SpeechRegions,
    Stems,
    StretchReq,
    SubItem,
    SubsReq,
    SubtitleTrack,
    SynthReq,
    SynthRes,
    Tile,
    TileReq,
    TranscribeReq,
    TranslateReq,
    Translation,
    TranslationBatch,
    TrimReq,
    TrimRes,
    Turn,
    Unit,
    VadReq,
    VoicedRes,
    VoiceProfileReq,
    VoiceProfiles,
    VoiceRef,
    Word,
    WordTimeline,
    join_words,
)
from dub.core.config import Config, Langpack, ProviderManifest
from dub.core.ctx import Ctx
from dub.core.executor import Executor
from dub.core.provider_api import ProviderError
from dub.core.router import Router, RoutingError
from dub.core.trace import LoopLag, Tracer
from dub.ops import address as address_ops
from dub.ops import diarize as diar_ops
from dub.ops import edits as edits_ops
from dub.ops import emotion as emotion_ops
from dub.ops import hardsubs as hardsub_ops
from dub.ops import intonation as intonation_ops
from dub.ops import level as level_ops
from dub.ops import media as media_ops
from dub.ops import mix as mix_ops
from dub.ops import nonverbal as nonverbal_ops
from dub.ops import pace as pace_ops
from dub.ops import phrases as phrase_ops
from dub.ops import prosody as prosody_ops
from dub.ops import qa as qa_ops
from dub.ops import refs as refs_ops
from dub.ops import risk as risk_ops
from dub.ops import segment as segment_ops
from dub.ops import self_ref as selfref_ops
from dub.ops import series as series_ops
from dub.ops import speakers as speaker_ops
from dub.ops import style as style_ops
from dub.ops import subs as subs_ops
from dub.ops import vad as vad_ops
from dub.ops.align import cer
from dub.ops.script import base_lang
from dub.ops.timing import (
    FILL_MIN,
    Fit,
    Neighbor,
    count_units,
    exact_target_ms,
    fit_unit,
    pick_variant,
    predict_ms,
    room_ms,
)
from dub.store import Workspace


@dataclass
class JobSpec:
    audio_key: str  # CAS key of the original audio track (sent by the laptop)
    source_name: str  # file name, used for the job id and the report
    tgt_lang: str
    src_lang: str = "auto"
    profile: str | None = None
    transcript_key: str | None = None  # optional transcript to replay (fake ASR, tests)
    speakers_hint: int | None = None
    subs_only: bool = False  # path P5: subtitles only, no TTS
    edits: list[Edit] = field(default_factory=list)  # human edits (see dub.ops.edits)
    export: bool = True  # False: stop after the mixed tiles (fast preview while editing)
    analysis_only: bool = False  # stop after segmentation (benchmarks: dub bench seg)
    confirm_cast: bool = False  # stop after the cast sheet, for the user to correct it
    fresh: bool = False  # recompute every step, ignoring the cache (dub bench speed --fresh)
    params: dict[str, dict[str, Any]] = field(default_factory=dict)  # provider -> overrides
    hardsubs: list[HardsubCue] = field(default_factory=list)  # burned-in subtitles (laptop OCR)
    series: str | None = None  # the actors kept across a series' episodes (dub.ops.series)


@dataclass
class JobResult:
    job_id: str
    job_dir: Path
    src_lang: str
    tgt_lang: str
    dub_audio_key: str | None
    dub_m4a_key: str | None  # same audio as AAC, small enough to download
    subs: dict[str, str]  # lang -> CAS key of the .srt
    placements: list[Placement] = field(default_factory=list)
    tiles: list[Tile] = field(default_factory=list)
    a48k_key: str | None = None  # original audio, 48 kHz (for side-by-side previews)
    warnings: list[str] = field(default_factory=list)
    redone: dict[str, int] = field(default_factory=dict)  # op -> calls that actually ran
    metrics: dict[str, Any] = field(default_factory=dict)  # sync and quality numbers (report)
    calls: int = 0
    cache_hits: int = 0


def parse_params(items: list[str]) -> dict[str, dict[str, Any]]:
    """["whisper_large_v3.batch_size=16"] -> {"whisper_large_v3": {"batch_size": 16}}.
    Values are read as JSON when they parse (numbers, true/false), else kept as text."""
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        target, _, value = item.partition("=")
        pid, _, key = target.partition(".")
        if not pid or not key or not _:
            raise ValueError(f"--param wants PROVIDER.KEY=VALUE, got {item!r}")
        try:
            v: Any = json.loads(value)
        except json.JSONDecodeError:
            v = value
        out.setdefault(pid, {})[key] = v
    return out


def with_settings(cfg: Config, settings: dict[str, Any]) -> Config:
    """dub.yaml settings overridden for one run: --param dub.voice.audition=1 gives
    {"voice.audition": 1}. Unknown keys are an error, like in dub.yaml."""
    data = cfg.dub.model_dump()
    for path, value in settings.items():
        *parents, leaf = path.split(".")
        node = data
        for k in parents:
            if not isinstance(node.get(k), dict):
                raise ValueError(f"--param dub.{path}: no section {k!r} in dub.yaml")
            node = node[k]
        if leaf not in node:
            raise ValueError(f"--param dub.{path}: no setting {leaf!r} in dub.yaml")
        node[leaf] = value
    return Config(cfg.root, type(cfg.dub).model_validate(data), cfg.langpacks, cfg.providers)


def job_id_for(spec: JobSpec, profile: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "-", Path(spec.source_name).stem).strip("-").lower() or "job"
    return f"{stem[:40]}-{spec.tgt_lang}-{profile}-{spec.audio_key[:8]}"


async def run_job(
    cfg: Config,
    ws: Workspace,
    spec: JobSpec,
    *,
    overrides: list[tuple[str, list[str]]] | None = None,
    log: Callable[[str], None] = print,
    phase_a_done: Callable[[], None] | None = None,
    hardsubs_wait: Callable[[], list[HardsubCue] | None] | None = None,
) -> JobResult:
    """One job. `phase_a_done` is called when the analysis (separation, ASR, speakers,
    sentences) is over: dubd lets the next job's analysis start then (several videos at once).
    `hardsubs_wait`: the burned-in subtitles are still being read on the laptop; it blocks
    until they arrive (None: they did not) and is called where the job first needs them."""
    # Every worker call and CPU step holds a thread while it waits (asyncio.to_thread). The
    # default pool (32 threads) was full 29-40% of the voicing time, so fewer lines reached
    # the GPU workers to batch than were in flight.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=JOB_THREADS, thread_name_prefix="job")
    )
    if "dub" in spec.params:  # --param dub.SECTION.KEY=VALUE: a dub.yaml setting, this run only
        cfg = with_settings(cfg, spec.params["dub"])
        spec = dataclasses.replace(
            spec, params={k: v for k, v in spec.params.items() if k != "dub"}
        )
    # M19: on the pod the job's files and results go to the container disk; what outlives
    # the pod is copied to the volume after the job (dub.store.tier). Off: to the volume.
    ws = ws.view(write_local=cfg.dub.throughput.local_store)
    # dub run --series: the actors kept from the series' earlier episodes (dub.ops.series)
    series_path = series_ops.path_for(ws.root, spec.series) if spec.series else None
    series_actors: list[series_ops.Actor] = (
        await asyncio.to_thread(series_ops.load, series_path) if series_path else [])  # fmt: skip
    series_matched: dict[str, tuple[str, float]] = {}  # speaker -> (actor, similarity)
    series_reused: list[str] = []  # clips voiced from an actor's stored reference
    lag = LoopLag().start()
    profile_name = spec.profile or cfg.dub.profile
    profile = cfg.profile(profile_name)
    t = cfg.dub.timing
    job_id = job_id_for(spec, "analysis" if spec.analysis_only else profile_name)
    job_dir = ws.job_dir(job_id)
    tracer = Tracer()
    router = Router(cfg, profile=profile_name, overrides=overrides)
    cx = Ctx(
        cfg=cfg,
        ws=ws,
        router=router,
        executor=Executor(cfg, ws.cas, log=log),
        tracer=tracer,
        job_id=job_id,
        log=log,
        facts={"src_lang": spec.src_lang, "tgt_lang": spec.tgt_lang, "profile": profile_name},
        fresh=spec.fresh,
        params=spec.params,
    )
    ws.db.upsert_job(
        job_id,
        source=spec.source_name,
        src_lang=spec.src_lang,
        tgt_lang=spec.tgt_lang,
        profile=profile_name,
        status="running",
    )

    def stage(msg: str) -> None:
        """A pipeline stage starts: log it, and mark it on the trace (dub bench speed)."""
        log(msg)
        tracer.instant(msg, "stages")

    # ---------------------------------------------------------------- Phase A
    stage("[1/7] decoding audio")
    media: MediaInfo = await cx.local(
        "media.decode", media_ops.decode, DecodeReq(src_key=spec.audio_key), MediaInfo
    )
    stage("[2/7] separating speech from background + transcribing (in parallel)")
    separating = asyncio.create_task(
        cx.call("audio.separate", SeparateReq(audio_key=media.a48k_key))
    )
    whole = TranscribeReq(
        audio_key=media.a16k_key, lang=spec.src_lang, replay_key=spec.transcript_key
    )
    # M19: with several speakers the source is transcribed again turn by turn (stage 3) and the
    # whole-file pass serves only its language: on the 38-minute drama 96 s of the ASR worker,
    # the longest part of this stage. A first count of the voices on the mix (the diarizer, a
    # few seconds) decides: several, and only the language is found now (Whisper's detection,
    # the same VAD and first 30 s as the whole pass); one, and the whole pass runs as before.
    # A wrong count costs time only: the turns' count on the separated voices decides below.
    guess = await _voices_on_the_mix(cx, media, spec) if cfg.dub.throughput.voices_first else None
    whole_skipped = guess is not None and guess > 1
    if whole_skipped:
        lang = spec.src_lang
        if lang in ("", "auto"):
            found: WordTimeline = await cx.call(
                "asr.transcribe",
                TranscribeReq(audio_key=media.a16k_key, lang="auto", detect_only=True),
            )
            lang = found.lang
        words: WordTimeline = WordTimeline(lang=lang, words=[])
        log(f"      {guess} voices on the mix: the turns will be transcribed, not the whole file")
    else:
        words = await cx.call("asr.transcribe", whole)
    stems: Stems = await separating
    if cfg.dub.mix.rebalance_stems:
        stems = await cx.local(
            "audio.rebalance",
            mix_ops.rebalance,
            RebalanceReq(mix_key=media.a48k_key, vocals_key=stems.vocals_key,
                         instrumental_key=stems.instrumental_key),
            Stems,
        )  # fmt: skip
    src_lang = words.lang
    cx.facts["src_lang"] = src_lang
    src_lp, tgt_lp = cfg.langpack(src_lang), cfg.langpack(spec.tgt_lang)

    stage("[3/7] finding who speaks when")
    vocals16: AudioRes = await cx.local(
        "audio.to_mono16k", media_ops.to_mono16k, AudioReq(audio_key=stems.vocals_key), AudioRes
    )
    diar: Diarization = await cx.call(
        "audio.diarize",
        DiarizeReq(
            audio_key=vocals16.audio_key,
            speakers_hint=spec.speakers_hint,
            replay_key=spec.transcript_key,
        ),
    )
    # the burned-in subtitles still being read on the laptop: waited for once, by whoever needs
    # them first (the early readings below, or the correction after the transcription)
    cues_task: asyncio.Task | None = None
    if hardsubs_wait is not None and base_lang(src_lang) == "zh":
        cues_task = asyncio.create_task(asyncio.to_thread(hardsubs_wait))
    # M19 (speakers.early_from_subtitles): who says each line, read from the subtitles while
    # the turns are transcribed (the LLM beside the GPU); the lines take those readings after
    early_task: asyncio.Task | None = None
    if (
        cfg.dub.speakers.early_from_subtitles
        and not spec.speakers_hint
        and not spec.transcript_key
        and base_lang(src_lang) == "zh"
        and (spec.hardsubs or cues_task is not None)
    ):
        early_task = asyncio.create_task(_early_readings(
            cx, diar, spec.hardsubs, cues_task, src_lang, src_lp.joiner, vocals16.audio_key, log,
        ))  # fmt: skip
    try:
        if whole_skipped and not (len(diar.speakers) > 1 and not spec.transcript_key):
            words = await cx.call("asr.transcribe", whole)  # one voice after all: the whole file
        if len(diar.speakers) > 1 and not spec.transcript_key:
            # Several speakers: transcribe again turn by turn. A whole-file pass merges words
            # across turns ("...keep my promises dad" took the next speaker's "Dad,") and the
            # translator then picks the wrong listener (measured on the drama, E10).
            log(f"      {len(diar.speakers)} speakers: transcribing turn by turn")
            words = await cx.call(
                "asr.transcribe",
                TranscribeReq(
                    audio_key=media.a16k_key,
                    lang=src_lang,
                    clips=segment_ops.turn_clips(diar.turns, media.duration_ms),
                    # M19: decoded one after another. Batched (twice as fast) under subtitles, the
                    # eval's zh cases got worse word timings: zh-short-drama overflow 5 -> 12, onset
                    # p95 90 -> 200 ms, zh-drama likeness 0.799 -> 0.707 (same code otherwise)
                    batch_clips=False,
                ),
            )
        asr_words = segment_ops.normalize_words(
            sorted((w for w in words.words if w.w.strip()), key=lambda w: (w.start_ms, w.end_ms))
        )
        hardsub_stats: dict[str, Any] = {}
        hardsub_ignored: dict[str, Any] = {}  # subtitles read but not the dialogue (reported only)
        if cues_task is not None:
            t_wait = time.perf_counter()
            cues = await _await_shared(cues_task)
            waited = time.perf_counter() - t_wait
            if cues is None:
                log(
                    "      the burned-in subtitles did not arrive from the laptop: going on without"
                )
            else:
                spec = dataclasses.replace(spec, hardsubs=cues)
            if waited >= 1:
                log(f"      waited {waited:.0f} s for the burned-in subtitles (read on the laptop)")
        if spec.hardsubs:  # a text on screen for minutes is no subtitle line (a logo)
            spec = dataclasses.replace(spec, hardsubs=hardsub_ops.subtitle_cues(spec.hardsubs))
        if spec.hardsubs and base_lang(src_lang) == "zh":  # the subtitles in the picture win
            fix: HardsubFix = await cx.local(
                "text.hardsubs", hardsub_ops.correct,
                HardsubReq(lang=src_lang, words=asr_words, cues=spec.hardsubs), HardsubFix,
                with_cas=False,
            )  # fmt: skip
            if fix.agreement < hardsub_ops.AGREE_MIN:
                # not the dialogue (a logo, a caption in another language): as if no subtitles
                log(f"      text in the picture ignored: only {fix.agreement:.0%} of it is "
                    f"heard in the speech, so it is not the dialogue's subtitles")  # fmt: skip
                hardsub_ignored = {"hardsub_cues": len(spec.hardsubs), "hardsub_ignored": True,
                                   "hardsub_agreement": fix.agreement}  # fmt: skip
                spec = dataclasses.replace(spec, hardsubs=[])
            else:
                asr_words = fix.words
                hardsub_stats = {"hardsub_cues": len(spec.hardsubs),
                                 "hardsub_corrected": fix.corrected,
                                 "hardsub_inserted": fix.inserted,
                                 "hardsub_coverage": fix.coverage,
                                 "hardsub_agreement": fix.agreement}  # fmt: skip
                missed = f", {fix.inserted} lines the ASR missed added" if fix.inserted else ""
                log(f"      burned-in subtitles: {fix.corrected} characters of the transcript "
                    f"corrected{missed} (the subtitles cover {fix.coverage:.0%} of the speech, "
                    f"{fix.agreement:.0%} of their text heard)")  # fmt: skip
        # M8: who says each line, read from the script. The diarizer merges similar voices and
        # misses quick exchanges; the turns it gave are replaced by one per line of dialogue.
        speaker_stats: dict[str, Any] = {}
        if not spec.speakers_hint and not spec.transcript_key:
            covered = hardsub_stats.get("hardsub_coverage", 0) >= hardsub_ops.CAPTIONED_MIN
            cues = spec.hardsubs if covered else None
            early = None
            if early_task is not None and not cues:  # the lines are made of the words alone
                early_task.cancel()
            elif early_task is not None:
                try:
                    early = await early_task
                except Exception as e:  # noqa: BLE001 - the readings are made the usual way
                    log(f"      who says each line: the early readings failed ({str(e)[:200]})")
                if early is not None and not (cues and early.cues == list(cues)):
                    early = None  # not the subtitles the lines are made of (or not the dialogue)
            diar, speaker_stats = await _attribute_speakers(
                cx, diar, asr_words, cues, src_lang, src_lp.joiner, vocals16.audio_key, log, early
            )
    except BaseException:  # a job ending here leaves nothing running behind it
        for t in (cues_task, early_task):
            if t is not None and not t.done():
                t.cancel()
        raise
    speech: SpeechRegions = await cx.local(
        "audio.vad",
        vad_ops.speech_regions,
        VadReq(audio_key=vocals16.audio_key),
        SpeechRegions,
    )
    bounds: Boundaries = await cx.call(
        "text.boundaries",
        BoundaryReq(
            lang=src_lang,
            words=[w.w for w in asr_words],
            space_before=[w.space_before for w in asr_words] if not src_lp.joiner else [],
            joiner=src_lp.joiner,
            pauses_ms=_pauses(asr_words) if _wants_pauses(cx, "text.boundaries") else [],
        ),
    )
    seg: Segmentation = await cx.local(
        "text.segment",
        segment_ops.segment,
        SegmentReq(
            lang=src_lang,
            words=asr_words,
            turns=diar.turns,
            params=src_lp.segment_params(),
            probs=bounds.probs,
            speech=speech.regions,
            smooth=not speaker_stats.get("applied"),
        ),
        Segmentation,
        with_cas=False,
    )
    base_units = seg.units
    if spec.analysis_only:
        if phase_a_done:
            phase_a_done()
        n_words, n_sent = len(words.words), len(seg.sentences)
        log(f"      {n_words} words -> {n_sent} sentences -> {len(seg.units)} units")
        return _analysis_result(cx, tracer, ws, job_id, job_dir, spec, seg, src_lang, media)
    edits = edits_ops.effective(spec.edits)
    ue = edits_ops.UnitEdits.from_edits(edits)
    worded = segment_ops.assign_speakers(asr_words, diar.turns)
    units, warnings = edits_ops.apply_structure(base_units, worded, edits, src_lp.joiner)
    for w in warnings:
        log(f"      edit skipped: {w}")
    if speaker_stats.get("failed"):
        warnings = [*warnings, "speaker attribution failed: speakers from the voices alone"]
    voiced = ue.apply_to_units(units)  # speaker and slot edits
    auto = _not_dialogue(voiced, spec.hardsubs, hardsub_stats, speaker_stats)
    cries = [u.id for u in voiced if src_lp.is_interjection(u.text) and u.id not in auto]
    cries_set = {
        u.id for u in voiced if src_lp.is_interjection(u.text) and u.id not in ue.dub_forced
    }
    auto = [uid for uid in auto + cries if uid not in ue.dub_forced]
    ue.original.update(auto)
    unsubtitled = _without_subtitle(auto, voiced, spec.hardsubs, hardsub_stats)
    if cries:
        speaker_stats["interjections_original"] = len(cries)
    if hardsub_stats or speaker_stats.get("applied") or cries:
        speaker_stats["auto_original"] = len(auto)
        if auto:
            log(f"      {len(auto)} lines kept original (songs, background voices, "
                f"{len(cries)} laughs and cries)")  # fmt: skip
    # Purity: share of a line spoken by its speaker.
    purity = {
        u.id: 1.0
        if u.id in ue.speaker
        else round(diar_ops.purity(u.start_ms, u.end_ms, u.speaker, diar.turns), 3)
        for u in voiced
    }

    # M19: each line's delivery, its emotion and the voice hints need only the separated voices
    # and the lines: they run beside the embedding -> references chain below, not after it
    # (on the drama ~19 s of awaits one after another before the script reading).
    async def prosody_of() -> dict[str, list[float]]:
        """M12: each line's delivery (pitch, range, level, voicing)."""
        if not (voiced and not spec.subs_only):  # also measured with emotion_refs off (A/B)
            return {}
        pros: ProsodyRes = await cx.local(
            "audio.prosody", prosody_ops.spans,
            ProsodyReq(audio_key=vocals16.audio_key,
                       spans=[(u.start_ms, u.end_ms) for u in voiced]),
            ProsodyRes,
        )  # fmt: skip
        return {u.id: f for u, f in zip(voiced, pros.features, strict=True) if f}

    async def emotion_of() -> tuple[dict[str, tuple[list[float], list[float]]], list[str]]:
        """M13: each line's emotion (emotion2vec), also measured with emotion_refs off (A/B)."""
        if not (voiced and not spec.subs_only):
            return {}, []
        try:
            emo: Emotions = await cx.call(
                "audio.emotion",
                EmotionReq(items=[(vocals16.audio_key, u.start_ms, u.end_ms) for u in voiced]),
            )
        except (RoutingError, ProviderError) as e:
            log(f"      emotion of the lines skipped: {str(e)[:160]}")
            return {}, []
        return {u.id: (v, s) for u, v, s in
                zip(voiced, emo.vectors, emo.scores, strict=True) if v}, emo.labels  # fmt: skip

    async def voices_of() -> list | None:
        """Voice hints for the cast sheet (age, gender): weak evidence, the dialogue outranks
        it."""
        spans, span_speakers = _voice_spans(voiced, purity)
        if not spans:
            return None
        try:
            prof: VoiceProfiles = await cx.call(
                "audio.voice_profile",
                VoiceProfileReq(audio_key=vocals16.audio_key, spans=spans, speakers=span_speakers),
            )
        except (RoutingError, ProviderError) as e:
            log(f"      voice hints skipped: {str(e)[:200]}")
            return None
        return prof.voices

    measures = asyncio.gather(prosody_of(), emotion_of(), voices_of())
    # Speaker embedding of every line: picks the most typical reference clip per speaker and
    # gives the QA gate each speaker's centroid.
    emb: Embeddings = await cx.call(
        "audio.embed",
        EmbedReq(audio_key=vocals16.audio_key, spans=[(u.start_ms, u.end_ms) for u in voiced]),
    )
    unit_vectors = dict(zip((u.id for u in voiced), emb.vectors, strict=True))
    refs: RefBank = await cx.local(
        "voice.extract_refs",
        refs_ops.extract_refs,
        RefsReq(
            vocals_key=stems.vocals_key,
            # lines kept original (a song) never give a speaker their voice
            units=[u for u in voiced if u.id not in ue.original] or voiced,
            unit_vectors=unit_vectors,
            purity=purity,
            # M8: a few clips per speaker; the one whose words the ASR hears as the line wins
            candidates=1 if spec.subs_only else max(REF_CANDIDATES, cfg.dub.voice.audition),
            # M12: clean clips in several deliveries, one picked per line (ops/prosody.py)
            styles=cfg.dub.voice.styles if cfg.dub.voice.emotion_refs and not spec.subs_only else 0,
        ),  # fmt: skip
        RefBank,
    )
    if not spec.subs_only:
        refs = await _retranscribe_refs(
            cx, refs, src_lang, src_lp.joiner, log, keep_alternates=cfg.dub.voice.audition > 1
        )
    line_prosody, (line_emotion, emotion_labels), hint_voices = await measures
    if hint_voices is not None:
        diar = diar.model_copy(update={"voices": hint_voices})
    if edits:
        log(f"      {len(edits)} human edits applied")
    if _free_phase_a(cfg):  # 24 GB GPUs: room for the TTS batches of phase B
        # Whisper stays when the accent check (language ID of every take) needs it: freed, it
        # was restored again by the first take
        keep = ["asr.backcheck", "tts.synthesize", "audio.embed"]
        keep += ["asr.transcribe"] if cfg.dub.qa.source_lid else []
        freed = await cx.free_models(
            ["audio.separate", "asr.transcribe", "text.boundaries", "audio.voice_profile"],
            keep_ops=keep,
        )
        if freed:
            log(f"      GPU memory freed: {', '.join(freed)}")
    log(f"      {len(words.words)} words -> {len(seg.sentences)} sentences -> {len(units)} units")

    if phase_a_done:
        phase_a_done()

    def lid_ok() -> bool:
        """The source ASR detects the language (PhoWhisper, Kotoba force theirs)."""
        try:
            pid = cx.router.route("asr.transcribe", dict(cx.facts)).chain[0]
        except Exception:  # noqa: BLE001 - no ASR: no accent check
            return False
        return not cx.params_for(cfg.providers[pid], "asr.transcribe").get("language")

    # ---------------------------------------------------------------- Barrier: context pass
    stage("[4/7] reading the whole script: summary, glossary, cast sheet")
    # Meanwhile, each voice is calibrated: how much silence its takes carry (see below).
    calib = (
        asyncio.create_task(
            _audition_voices(cx, refs, tgt_lp, spec.tgt_lang, cfg.dub.voice.audition_cer_slack)
        )
        if not spec.subs_only and not spec.confirm_cast
        else None
    )
    vc = cfg.dub.voice
    style_by = vc.style_by if line_emotion or vc.style_by == "prosody" else "prosody"

    async def delivery_refs(bank: RefBank) -> tuple[list[VoiceRef], dict[str, VoiceRef]]:
        """The delivery pool's clean clips, and the clip each line is voiced from."""
        st = await _clean_styles(cx, bank, src_lang, src_lp.joiner) if (
            bank.styles and vc.emotion_refs) else []  # fmt: skip
        lr = _line_refs(
            voiced, bank, st, line_prosody,
            emotion_ops.centred({k: v for k, (v, _) in line_emotion.items()},
                                {u.id: u.speaker for u in voiced}),
            style_by, vc.style_margin, vc.style_margin_rel,
        )  # fmt: skip
        return st, lr

    # Engines that copy the reference's language (OmniVoice): a reference in the target
    # language per clip, built while the LLM works (it leaves the GPU free); voicing waits for
    # it. `genders`: the cast sheet's, or a future of them (the self-references start before
    # the script reading ends; only their last check needs the genders).
    line_label: dict[str, str] = {}  # line -> its clear emotion, for its reference (M16)

    def launch_self_refs(
        refs: RefBank,
        line_refs: dict[str, VoiceRef],
        genders: dict[str, str] | asyncio.Future,
        names: dict[str, str] | asyncio.Future,
    ) -> asyncio.Task | None:
        if not (vc.self_ref and not spec.subs_only):
            return None
        used = {r.speaker for r in refs.refs if any(u.speaker == r.speaker for u in voiced)}
        clips = [r for r in refs.refs if r.speaker in used]
        seen = {r.audio_key for r in clips}
        for r in line_refs.values():
            if r.audio_key not in seen:
                seen.add(r.audio_key)
                clips.append(r)
        clip_emotion: dict[str, str] = {}
        if vc.self_ref_emotion and tgt_lp.self_ref_emotion and line_emotion:
            main_keys = {r.audio_key for r in refs.refs}
            for r in clips:
                if r.audio_key in main_keys or r.unit_id not in line_emotion:
                    continue
                lab, p = emotion_ops.top(line_emotion[r.unit_id][1], emotion_labels)
                if lab in tgt_lp.self_ref_emotion and p >= emotion_ops.CLEAR_P:
                    clip_emotion[r.audio_key] = lab
        line_needs: dict[str, set[str]] = {}
        if vc.self_ref_emotion and vc.self_ref_emotion_lines and tgt_lp.self_ref_emotion:
            for u in voiced:
                if u.id not in line_emotion:
                    continue
                lab, p = emotion_ops.top(line_emotion[u.id][1], emotion_labels)
                clip = line_refs.get(u.id) or refs.for_speaker(u.speaker)
                if lab in tgt_lp.self_ref_emotion and p >= emotion_ops.CLEAR_P and clip:
                    line_label[u.id] = lab
                    line_needs.setdefault(clip.audio_key, set()).add(lab)

        def build(cs: list[VoiceRef]) -> asyncio.Task:
            return asyncio.create_task(_self_refs(
                cx, refs, cs, tgt_lp, spec.tgt_lang, lid_ok(), genders, log, clip_emotion,
                emotion_labels, line_needs,
            ))  # fmt: skip

        series_matched.clear()
        if not series_actors:
            return build(clips)
        # dub run --series: the actors heard in earlier episodes. A voice clearly one actor's
        # is that actor now; a voice near several (similar voices: two actresses of the drama
        # at 0.89) waits for the cast sheet's names (dub.ops.series.by_name)
        cents = {r.speaker: r.centroid for r in refs.refs if r.speaker in used and r.centroid}
        series_matched.update(series_ops.match(cents, series_actors, vc.series_match_min,
                                               vc.series_margin))  # fmt: skip
        maybe = {s: c for s, c in series_ops.candidates(cents, series_actors,
                                                         vc.series_match_min).items()
                 if s not in series_matched and c}  # fmt: skip
        now = build([c for c in clips if c.speaker not in series_matched
                     and c.speaker not in maybe])  # fmt: skip

        async def with_series() -> SelfRefs:
            late: asyncio.Task | None = None
            try:
                if maybe:
                    got = names if isinstance(names, dict) else await names
                    taken = {a for a, _ in series_matched.values()}
                    series_matched.update(series_ops.by_name(maybe, got, series_actors, taken))
                    rest = [c for c in clips if c.speaker in maybe
                            and c.speaker not in series_matched]  # fmt: skip
                    late = build(rest) if rest else None
                reuse = [c for c in clips if c.speaker in series_matched]
                series_reused[:] = [c.audio_key for c in reuse]
                found = ", ".join(f"{s} = {a} ({sim:.2f})"
                                  for s, (a, sim) in sorted(series_matched.items()))  # fmt: skip
                log(f"      series {spec.series!r}: {found or 'nobody known'}; {len(reuse)} "
                    f"clips voiced from the actors' stored references, "
                    f"{len(clips) - len(reuse)} clips get theirs built")  # fmt: skip
                parts = [await now] + ([await late] if late is not None else [])
            except BaseException:
                for t in (now, late):
                    if t is not None:
                        t.cancel()
                raise
            by_key, by_emotion = series_ops.given(reuse, series_matched, series_actors,
                                                  clip_emotion)  # fmt: skip
            out = SelfRefs({}, [], {})
            for b in parts:
                out.by_key.update(b.by_key)
                out.rows.extend(b.rows)
                out.by_emotion.update(b.by_emotion)
            out.by_key.update(by_key)
            out.by_emotion.update(by_emotion)
            return out

        return asyncio.create_task(with_series())

    # M19: the audition changes a speaker's reference only when it has other clips to try. With
    # none (voice.audition 1) the references are final now, so the delivery clips and the
    # self-references (GPU) are built beside the script reading (LLM), not after it: on the
    # drama the GPU sat ~9% busy for ~120 s there, and voicing then waited 74 s for the
    # self-references. The same calls with the same requests: the same references.
    early = calib is not None and not refs.alternates
    cast_genders: asyncio.Future = asyncio.get_running_loop().create_future()
    cast_names: asyncio.Future = asyncio.get_running_loop().create_future()  # dub run --series
    early_voices: asyncio.Task | None = None
    self_task: asyncio.Task | None = None
    if early:

        async def voices_now() -> tuple[list[VoiceRef], dict[str, VoiceRef], asyncio.Task | None]:
            st, lr = await delivery_refs(refs)
            return st, lr, launch_self_refs(refs, lr, cast_genders, cast_names)

        early_voices = asyncio.create_task(voices_now())

    async def drop_early() -> None:
        """A job ending here (or run again) leaves nothing running behind it."""
        cast_genders.cancel()
        cast_names.cancel()
        for t in (calib, early_voices):
            if t is not None:
                t.cancel()
        if early_voices is not None and early_voices.done() and not early_voices.cancelled():
            if early_voices.exception() is None and (t := early_voices.result()[2]) is not None:
                t.cancel()

    try:
        sheet: ContextSheet = await cx.call(
            "mt.context",
            ContextReq(src_lang=src_lang, tgt_lang=spec.tgt_lang, units=base_units,
                       voices=diar.voices),
        )  # fmt: skip
    except BaseException:
        await drop_early()
        raise
    sheet = edits_ops.apply_cast(sheet, edits)  # the user's corrections win
    cast_genders.set_result({c.id: c.gender for c in sheet.cast.speakers})
    cast_names.set_result({c.id: c.name or c.role or "" for c in sheet.cast.speakers})
    finer = None if speaker_stats.get("applied") else _finer_diarization(cx, sheet, spec)
    if finer is not None:  # one voice holds several people: cluster again, finer (once)
        await drop_early()
        merged = ", ".join(f"{s.id} ({s.characters})" for s in sheet.cast.speakers
                           if s.characters > 1)  # fmt: skip
        log(f"      the cast sheet finds several people under one voice: {merged}; "
            f"finding who speaks when again (threshold {finer})")  # fmt: skip
        diar_params = {**spec.params.get("ecapa_cluster", {}), "threshold": finer,
                       "min_share": DIAR_FINER_MIN_SHARE}  # fmt: skip
        spec = dataclasses.replace(spec, params={**spec.params, "ecapa_cluster": diar_params})
        return await run_job(cfg, ws, spec, overrides=overrides, log=log)
    if spec.confirm_cast:
        return _cast_result(cx, tracer, ws, job_id, job_dir, spec, sheet, voiced, src_lang, media,
                            diar.voices, profile_name)  # fmt: skip

    auditions: list[Audition] = []
    tts_pad: dict[str, int] = {}
    if calib is not None:
        refs, tts_pad, auditions = await calib
    for a in auditions:
        sim = a.sims[a.chosen]
        log(
            f"      voice {a.speaker}: clip {a.chosen + 1} of {len(a.sims)}"
            + (
                f" (similarity {sim:.3f}, first clip {a.sims[0]:.3f})"
                if sim is not None and a.sims[0] is not None
                else ""
            )
            + (f", silence pad {a.pad_ms} ms" if a.pad_ms else "")
        )
    if early_voices is not None:
        styles, line_refs, self_task = await early_voices
    else:
        styles, line_refs = await delivery_refs(refs)
    if styles:
        n_style = sum(1 for u in voiced if u.id in line_refs)
        log(
            f"      voices by delivery ({style_by}): {len(styles)} clean clips, {n_style} of "
            f"{len(voiced)} lines voiced from a clip closer to their delivery than the usual one"
        )

    # ---------------------------------------------------------------- Phase B: translate
    stage("[5/7] translating")
    tcfg = cfg.dub.translate
    translations: dict[str, Translation] = {}

    # Windows are cut on the base (unedited) units, so a split or merge only changes the
    # window that holds it; neighbours come from the base units too.
    size, ctx_n = tcfg.window_units, tcfg.context_units
    base_index = {u.id: i for i, u in enumerate(base_units)}
    groups: dict[int, list[Unit]] = {}
    for u in units:
        groups.setdefault(base_index.get((u.parent_ids or [u.id])[0], 0) // size, []).append(u)

    q = cfg.dub.qa
    limits = qa_ops.QaLimits(
        cer_max=q.cer_max,
        sim_ratio_min=q.sim_ratio_min,
        tail_min=q.tail_min,
        other_margin=q.other_margin,
        twin_sim=q.twin_sim,
        voice_min_ms=q.voice_min_ms,
        end_rise_max=q.end_rise_max_st,
    )

    accent_note: list[str] = []  # logged once: why the accent retry could not run

    async def engine_retry(
        u: Unit, text: str, pred: int, seed: int, facts: dict, best, fact: str = "take.accent_retry"
    ):
        """One more take from the engine a retry route names, when the line's own engine
        failed it. `take.accent_retry`: every take carried the actor's accent (heard as the
        source language); M8, experiments/accent.py on a zh drama: OmniVoice clones were
        heard as Chinese on 22% of the lines (18% best of 3 seeds), VieNeu-TTS on 3.7%, at a
        similar likeness (0.51 vs 0.53). `take.qa_retry`: every take failed the QA gate (VieNeu
        read "hứng" as "hơn" in 9 takes out of 9). Kept when it passes the gate or scores
        better; skipped when the route names the engine that already failed."""
        try:
            pid = cx.router.route("tts.synthesize", {**cx.facts, **facts, fact: True}).chain[0]
        except RoutingError:
            return best
        if pid == best[1].provider:
            return best
        try:
            take: SynthRes = await cx.call(
                "tts.synthesize",
                lambda m: synth_request(u, text, pred, seed, m, take=1),
                facts={**facts, fact: True},
                subject=u.id,
            )
        except (RoutingError, ProviderError) as e:
            if not accent_note:
                accent_note.append(str(e))
                log(f"      {fact.split('.')[1].replace('_', ' ')} unavailable: {str(e)[:160]}")
            return best
        trim: TrimRes = await cx.local(
            "audio.trim", media_ops.trim, TrimReq(audio_key=take.audio_key, text=text),
            TrimRes, subject=u.id,
        )  # fmt: skip
        res, words_r = await qa_take(u, trim.audio_key, text)
        if res.passed or res.score > best[0].score:
            return (res, take, trim, words_r)
        return best

    async def qa_take(u: Unit, audio_key: str, text: str) -> tuple[qa_ops.QaResult, list[Word]]:
        """Back-check ASR + speaker embedding of one take, judged against the QA limits."""
        ref = refs.for_speaker(u.speaker)
        clip16: AudioRes = await cx.local(
            "audio.to_mono16k",
            media_ops.to_mono16k,
            AudioReq(audio_key=audio_key),
            AudioRes,
            subject=u.id,
        )

        # The three checks are independent: run them at the same time (awaited one by one they
        # took p50 7.1 s per take on the drama for under 0.5 s of model work).
        async def backcheck() -> WordTimeline:
            def fails(tl: WordTimeline) -> bool:  # the text checks of qa_ops.judge
                heard = qa_ops.plausible(tl.words, clip16.dur_ms, text, tgt_lp.speech_unit,
                                         tgt_lp.joiner)  # fmt: skip
                return not qa_ops.judge(
                    text, heard, tgt_lp.joiner, None, None, None, limits, dur_ms=clip16.dur_ms,
                    particles=tgt_lp.final_particles, lang=base_lang(spec.tgt_lang),
                ).passed  # fmt: skip

            return await _back_check(
                cx, TranscribeReq(audio_key=clip16.audio_key, lang=spec.tgt_lang,
                                  expected_text=text), u.id, fails,
            )  # fmt: skip

        async def embed() -> list[float] | None:
            if not (ref and ref.centroid):
                return None
            e: Embeddings = await cx.call(
                "audio.embed", EmbedReq(audio_key=clip16.audio_key), subject=u.id
            )
            return e.vectors[0]

        async def language() -> WordTimeline | None:
            if not (
                q.source_lid
                and clip16.dur_ms >= q.lid_min_ms
                and base_lang(src_lang) != base_lang(spec.tgt_lang)
                and lid_ok()
            ):
                return None
            try:
                return await cx.call(
                    "asr.transcribe",
                    TranscribeReq(audio_key=clip16.audio_key, lang="auto", detect_only=True),
                    subject=u.id,
                )
            except (RoutingError, ProviderError) as e:
                log(f"      accent check skipped for {u.id}: {str(e)[:120]}")
                return None

        async def rise() -> float | None:
            """A statement that should not rise at its end: how much it does."""
            if not (limits.end_rise_max and qa_ops.level_statement(text, tgt_lp.rising_tone_marks)):
                return None
            r: EndRise = await cx.local(
                "audio.end_rise", intonation_ops.end_rise, AudioReq(audio_key=clip16.audio_key),
                EndRise, subject=u.id,
            )  # fmt: skip
            return r.rise_st

        check, vec, lid, end = await asyncio.gather(backcheck(), embed(), language(), rise())
        # what a clip this short can hold (Whisper invents text on sub-second clips)
        heard = qa_ops.plausible(check.words, clip16.dur_ms, text, tgt_lp.speech_unit,
                                 tgt_lp.joiner)  # fmt: skip
        res = qa_ops.judge(
            text,
            heard,
            tgt_lp.joiner,
            vec,
            ref.centroid if ref else None,
            ref.self_sim if ref else None,
            limits,
            speaker=u.speaker,
            centroids={r.speaker: r.centroid for r in refs.refs if r.centroid},
            dur_ms=clip16.dur_ms,
            particles=tgt_lp.final_particles,
            end_rise=end,
            lang=base_lang(spec.tgt_lang),
        )
        if lid is not None and base_lang(lid.lang) == base_lang(src_lang):
            res.mark_foreign(lid.lang)
        return res, heard

    # LLM in parallel with TTS (M5): as soon as a window is translated, its lines are voiced
    # ahead (take 0, trimmed, QA'd when the profile judges takes inline). The real voicing
    # pass below makes exactly the same calls, so it finds them in the cache; only lines whose
    # translation changes later (forms of address) are voiced again.
    def predict(text: str) -> int:
        return predict_ms(text, tgt_lp.speech_unit, tgt_lp.units_per_s,
                          tgt_lp.short_boost, tgt_lp.short_units)  # fmt: skip

    # M14: how long each line may run, with its share of the pauses around it (the
    # neighbours dub_unit places it between)
    rooms = _rooms(voiced, t, media.duration_ms)
    # the actor's pace in each line (dub.ops.pace): the line is planned at the average rate
    # times its pace, and rewritten only above rate_p95 times its pace
    pace = pace_ops.actor_pace(
        voiced, speech.regions, src_lp.speech_unit,
        follow=t.pace_follow, lo=t.pace_range[0], hi=t.pace_range[1],
    )  # fmt: skip

    def pace_of(u: Unit) -> float:
        return pace.get(u.id, 1.0)

    def predict_for(u: Unit, text: str) -> int:
        """The line's natural length at its actor's pace."""
        return round(predict(text) / pace_of(u))

    def choose(u: Unit, tr: Translation) -> tuple[str, str, int]:
        if u.id in ue.text:
            return ("edit", ue.text[u.id], predict_for(u, ue.text[u.id]))
        return pick_variant(tr, u.slot_ms, lambda x: predict_for(u, x), t.variant_window,
                            t.rate_p95, rooms.get(u.id) if t.variant_room else None)  # fmt: skip

    def unit_facts(u: Unit) -> dict[str, Any]:
        return {"unit.slot_ms": u.slot_ms, "unit.words": u.n_words, "unit.asr_conf": u.asr_conf}

    def line_facts(u: Unit, text: str) -> dict[str, Any]:
        """The unit's facts and the length of the line to voice (routes by line length)."""
        return {**unit_facts(u), "line.units": count_units(text, tgt_lp.speech_unit)}

    def synth_request(
        u: Unit,
        text: str,
        pred: int,
        seed: int,
        m: ProviderManifest,
        take: int = 0,
        longer: float = 1.0,
    ) -> SynthReq:
        # take 0 in the delivery of the line (M12); retakes and other engines in the speaker's
        # usual voice, the safe one when a take failed the QA gate
        ref = (line_refs.get(u.id) if take == 0 else None) or refs.for_speaker(u.speaker)
        if ref is not None and m.caps.ref_accent:  # a reference in the target language
            lab = line_label.get(u.id)  # M16: in the line's own emotion when it has a clear one
            ref = (self_refs.by_emotion.get((ref.audio_key, lab)) if lab else None) or (
                self_refs.by_key.get(ref.audio_key, ref))  # fmt: skip
        exact = m.caps.duration_control == "exact"
        return SynthReq(
            unit_id=u.id,
            # composed form: a decomposed Vietnamese tone mark is a separate token to a TTS
            text=unicodedata.normalize("NFC", text),
            lang=spec.tgt_lang,
            speaker=u.speaker,
            seed=seed,
            voice_key=ref.audio_key if ref else None,
            voice_text=unicodedata.normalize("NFC", ref.text) if ref and ref.text else None,
            # the voice's own silence comes on top, so its speech fills the planned length
            # `longer`: a retake after a take that was cut off gets more time (M15)
            target_ms=round(exact_len(u, pred, text) * longer) + tts_pad.get(u.speaker, 0)
            if exact
            else None,
        )

    def engine_exact(u: Unit) -> bool:
        """Does the TTS this line routes to take an exact duration (OmniVoice)?"""
        try:
            pid = cx.router.route("tts.synthesize", {**cx.facts, **unit_facts(u)}).chain[0]
        except Exception:  # noqa: BLE001 - no runnable engine: the voicing pass reports it
            return False
        return cfg.providers[pid].caps.duration_control == "exact"

    def linear(text: str) -> int:
        """The line at the average rate: what speed-ups are measured against."""
        return predict_ms(text, tgt_lp.speech_unit, tgt_lp.units_per_s)

    def floor_ref(text: str) -> int:
        """What timing.min_rate is measured against: the line at the average rate, and for a
        short line (up to short_units) its planned length (short_boost, M8: 4-6 syllables
        understood 67% at the average rate, 96% at 1.6x). M15: with short lines on OmniVoice,
        the floor sped a lone "Không." / "Dạ." (360-380 ms, 266 at 0.8x the average rate) up
        by 1.3-1.4x (22 of 171 short lines over 1.1x)."""
        if count_units(text, tgt_lp.speech_unit) <= tgt_lp.short_units:
            return predict(text)
        return linear(text)

    # each line's own half of the silence after it (60 ms kept), for timing.comfort (M16)
    after_room = {
        a.id: max(0, (b.start_ms - a.end_ms) // 2 - 60)
        for a, b in zip(units, units[1:], strict=False)
    }

    def exact_len(u: Unit, pred: int, text: str | None) -> int:
        """The length asked of an exact engine: exact_target_ms, and never longer than the
        line can run (its room). M15: short lines planned at 1.6x their linear length in slots
        of 0.2-0.7 s came out longer than their room and were then sped up by up to 1.41x (23
        of 168 short lines over 1.1x); the engine reads them faster itself instead."""
        comfort = None
        if t.comfort and tgt_lp.comfort_units_per_s and text:
            n = count_units(text, tgt_lp.speech_unit)
            comfort = round(n / (tgt_lp.comfort_units_per_s * pace_of(u)) * 1000)
            # only into the silence after the line (its own half): taken before it, the line
            # started 200 ms ahead of its actor (eval en-address, onset p95 120 -> 200 ms)
            after = after_room.get(u.id)
            if after is not None:
                comfort = min(comfort, u.slot_ms + after)
        return exact_target_ms(u.slot_ms, pred, t.safe_ratio, floor_ref(text) if text else None,
                               t.min_rate, rooms.get(u.id), comfort)  # fmt: skip

    def planned_fit(u: Unit, pred: int, prev, nxt, text: str | None = None) -> Fit:
        """The fit of an exact-duration take, known before synthesis: its length is planned."""
        return fit_unit(
            slot_start=u.start_ms, slot_end=u.end_ms, natural_ms=pred,
            clip_ms=exact_len(u, pred, text),
            prev=prev, next_=nxt, t=t,
            media_end_ms=media.duration_ms, rate_ref_ms=linear(text) if text else None,
            floor_ref_ms=floor_ref(text) if text else None,
            min_rate=t.min_rate,
        )  # fmt: skip

    def will_rewrite(u: Unit, text: str, pred: int) -> bool:
        """Sure to be rewritten (final): even with all the room around it, too fast. Voicing
        such a line ahead would be wasted."""
        return (
            profile.llm_rewrite
            and not ue.is_protected(u.id)
            and count_units(text, tgt_lp.speech_unit) > NO_REWRITE_UNITS
            and engine_exact(u)
            and planned_fit(u, pred, None, None, text).rate > t.rate_p95 * pace_of(u)
        )

    voiced_by_id = {u.id: u for u in voiced}
    prefetched: dict[str, asyncio.Task] = {}
    prefetch_sem = asyncio.Semaphore(cfg.dub.throughput.units_in_flight)
    inline_qa = profile.takes > 1 and profile.backcheck

    async def prefetch(u: Unit, tr: Translation) -> None:
        async with prefetch_sem:
            try:
                _variant, text, pred = choose(u, ue.apply_to_translation(tr))
                if will_rewrite(u, text, pred) or u.id in ue.original:
                    return
                seed = ue.seed.get(u.id, 0)
                await self_refs_ready()
                if stale(u, tr, text):
                    return
                take: SynthRes = await cx.call(
                    "tts.synthesize",
                    lambda m: synth_request(u, text, pred, seed, m),
                    facts=line_facts(u, text),
                    subject=u.id,
                )
                trimmed: TrimRes = await cx.local(
                    "audio.trim", media_ops.trim, TrimReq(audio_key=take.audio_key, text=text),
                    TrimRes, subject=u.id,
                )  # fmt: skip
                if inline_qa and not stale(u, tr, text):
                    await qa_take(u, trimmed.audio_key, text)
            except Exception as e:  # noqa: BLE001 - the voicing pass redoes it and reports
                log(f"      voicing ahead of {u.id} failed: {e}")

    def stale(u: Unit, tr: Translation, text: str) -> bool:
        """The line was translated again (forms of address) or its short wording corrected
        since this voicing ahead started, and its first take would now say something else:
        the voicing pass would throw the take away (M19: ~70 TTS and ~63 QA runs a drama)."""
        cur = translations.get(u.id)
        return cur is not None and cur is not tr and (
            choose(u, ue.apply_to_translation(cur))[1] != text)  # fmt: skip

    # The self-references (the launch is in launch_self_refs): started beside the script
    # reading when the references were final by then (M19), else here, beside the translation.
    self_refs = SelfRefs({}, [])
    if not early:
        self_task = launch_self_refs(
            refs,
            line_refs,
            {c.id: c.gender for c in sheet.cast.speakers},
            {c.id: c.name or c.role or "" for c in sheet.cast.speakers},
        )

    async def self_refs_ready() -> None:
        nonlocal self_refs, self_task
        task = self_task
        if task is None:
            return
        try:
            built: SelfRefs | Exception = await _await_shared(task)
        except (RoutingError, ProviderError) as e:
            built = e
        if self_task is task:  # the first waiter to wake sets them up
            self_task = None
            if isinstance(built, SelfRefs):
                self_refs = built
            else:
                log(f"      self-references skipped: {str(built)[:200]}")

    lost: set[str] = set()  # lines the translator kept leaving empty: kept in the original audio

    async def translate_window(k: int, win: list[Unit], feedback: dict | None = None) -> None:
        i = k * size
        await translate_units(
            win, base_units[max(0, i - ctx_n) : i], base_units[i + size : i + size + ctx_n],
            feedback, f"w{k:04d}",
        )  # fmt: skip

    async def translate_units(
        win: list[Unit], before: list[Unit], after: list[Unit], feedback: dict | None, subject: str
    ) -> None:
        """One window. Lines the translator left out while it translated the others are asked
        for again alone, with the window around them as context (M19). When every try leaves
        lines out (the 38-minute drama: Whisper heard "by bwd6" in a 520 ms gap with no
        subtitle, and the translator rightly left it empty, three times), its two halves are
        asked again; a single line still left empty is kept in the original audio and flagged,
        instead of failing the job."""
        before, after = before[-ctx_n:] if ctx_n else [], after[:ctx_n]
        req = TranslateReq(
            src_lang=src_lang,
            tgt_lang=spec.tgt_lang,
            units=win,
            before=before,
            after=after,
            context=sheet.subset_for(before + win + after),
            speech_unit=tgt_lp.speech_unit,
            units_per_s=tgt_lp.units_per_s,
            feedback={u.id: feedback[u.id] for u in win if feedback and u.id in feedback},
            wordless=[u.id for u in win if u.id in cries_set],
            room_ms={u.id: rooms[u.id] for u in win if u.id in rooms} if tcfg.room_hint else {},
            pace={u.id: pace[u.id] for u in win if u.id in pace},
            style=style_ops.compose(cfg.root, src_lang, spec.tgt_lang,
                                    " ".join(u.text for u in win), tcfg.max_lessons)
            if tcfg.style else "",
        )  # fmt: skip
        try:
            batch: TranslationBatch = await cx.call("mt.translate", req, subject=subject)
        except ProviderError as e:
            if "bad_output" not in e.causes:
                raise
            if len(win) == 1:
                lost.add(win[0].id)
                log(f"      {win[0].id} \"{win[0].text[:40]}\" not translated: kept in the "
                    "original audio")  # fmt: skip
                return
            h = len(win) // 2
            await asyncio.gather(
                translate_units(win[:h], before, win[h:] + after, feedback, f"{subject}a"),
                translate_units(win[h:], before + win[:h], after, feedback, f"{subject}b"),
            )
            return
        for tr in batch.items:
            translations[tr.unit_id] = tr
            u_v = voiced_by_id.get(tr.unit_id)
            if u_v is not None and not spec.subs_only:
                old = prefetched.get(tr.unit_id)
                if old is not None and not old.done():
                    old.cancel()  # voicing ahead of the translation this one replaces
                prefetched[tr.unit_id] = asyncio.create_task(prefetch(u_v, tr))
        left = [i for i, u in enumerate(win) if u.id in set(batch.missing)]
        if left and len(left) < len(win):
            log(f"      {len(left)} of {len(win)} lines left out of {subject}: asked for alone")
            await asyncio.gather(*(
                translate_units([win[i]], before + win[:i], win[i + 1 :] + after, feedback,
                                f"{subject}m{i}")
                for i in left
            ))  # fmt: skip

    await asyncio.gather(*(translate_window(k, w) for k, w in sorted(groups.items())))

    # Forms of address: rule check per line + whole-script consistency; the final profile
    # translates the windows with problems again, telling the translator what was wrong.
    generic = {g.lower() for g in tgt_lp.address_generic}

    foreign = _foreign_script(spec.tgt_lang)

    def address_issues() -> dict[str, str]:
        found: dict[str, str] = {}
        for u in units:  # a TTS reads leftover source characters aloud (M8)
            tr = translations.get(u.id)
            if tr and u.id not in ue.text and foreign:
                text = " ".join(v or "" for v in (tr.target, tr.short, tr.long))
                bad = sorted(set(foreign.findall(text)))
                if bad:
                    found[u.id] = (f"untranslated characters {''.join(bad[:8])}: write every word "
                                   f"in {spec.tgt_lang}, names transliterated")  # fmt: skip
        for u in units:
            tr = translations.get(u.id)
            if tr and u.id not in ue.text:
                # every variant: the timing fit may pick the short or the long one
                probs = []
                for variant in dict.fromkeys((tr.target, tr.short, tr.long)):
                    for why in address_ops.check_line(
                        u, variant, tr, sheet.cast, spec.tgt_lang, generic
                    ):
                        if why not in probs:
                            probs.append(why)
                if probs:
                    why = "; ".join(probs)
                    found[u.id] = f"{found[u.id]}; {why}" if u.id in found else why
        for uid, why in address_ops.listener_issues(units, translations).items():
            if uid not in ue.text:
                found[uid] = f"{found[uid]}; {why}" if uid in found else why
        for uid, why in address_ops.consistency(units, translations, sheet.cast).items():
            if uid not in ue.text:
                found[uid] = f"{found[uid]}; {why}" if uid in found else why
        return found

    checking = profile.llm_rewrite and tcfg.check_short and not spec.subs_only
    checked: dict[str, Translation] = {}  # line -> the translation its short was checked on

    async def check_shorts(ids: set[str]) -> tuple[dict[str, dict[str, Any]], set[str]]:
        """M14: every short wording checked against its full translation by the LLM. The
        drama's shorts had dropped who said it ("Anh ta bảo chỉ nói một câu thôi" -> "Anh ta
        chỉ nói một câu"), "still" ("còn chưa" -> "chưa") and made a sum misheard ("một năm
        mười hai lạng" -> "năm mười hai lạng", heard as 52). A short that loses meaning takes
        the LLM's corrected one (shorter than the target, forms of address kept), else the
        target: the timing then speeds it up, rewrites it or lets it run into the pauses.

        Of the lines `ids`; returns the problems found and the lines checked. A line translated
        again while its check ran keeps the new translation (and is checked again later)."""
        unit = tgt_lp.speech_unit
        todo = [
            u for u in voiced
            if u.id in ids and u.id in translations and u.id not in lost and u.id not in ue.text
            and u.id not in ue.original and translations[u.id].short.strip()
            and translations[u.id].short.strip() != translations[u.id].target.strip()
        ]  # fmt: skip
        if not todo:
            return {}, set()
        sent = {u.id: translations[u.id] for u in todo}
        items = [
            ShortItem(
                unit_id=u.id, speaker=u.speaker, start_ms=u.start_ms, source_text=u.text,
                target=translations[u.id].target, short=translations[u.id].short,
                target_units=count_units(translations[u.id].target, unit),
                short_units=count_units(translations[u.id].short, unit),
            )
            for u in todo
        ]  # fmt: skip
        n = max(1, tcfg.check_short_items)
        chunks = [items[i : i + n] for i in range(0, len(items), n)]
        try:
            results: list[ShortCheck] = await asyncio.gather(*(
                cx.call("mt.check_short", ShortCheckReq(
                    src_lang=src_lang, tgt_lang=spec.tgt_lang, speech_unit=unit,
                    summary=sheet.summary, items=chunk,
                ), subject=f"s{k:04d}")
                for k, chunk in enumerate(chunks)
            ))  # fmt: skip
        except (RoutingError, ProviderError) as e:
            log(f"      short wordings not checked: {e}")
            return {}, set()
        by_id = {u.id: u for u in todo if translations.get(u.id) is sent[u.id]}

        def breaks_address(uid: str, text: str) -> bool:
            tr = translations[uid]
            return bool(address_ops.check_line(by_id[uid], text, tr, sheet.cast,
                                               spec.tgt_lang, generic))  # fmt: skip

        verdicts = [v for res in results for v in res.items if v.unit_id in by_id]
        found = _apply_short_verdicts(
            translations, verdicts, lambda s: count_units(s, unit), breaks_address
        )
        for uid in by_id:
            checked[uid] = translations[uid]
        return found, set(by_id)

    # M19: the short wordings are checked while the forms of address are being fixed (~20 s of
    # the drama's critical path): every line but those of the windows translated again, then,
    # once those are final, the lines whose translation changed since (or was never checked).
    addr = address_issues()
    early: asyncio.Task | None = None
    if checking:
        held = {u.id for w in groups.values() if any(x.id in addr for x in w) for u in w}
        early = asyncio.create_task(check_shorts({u.id for u in voiced} - held))
    try:
        for _round in range(2 if profile.llm_rewrite else 0):
            if not addr:
                break
            log(f"      forms of address: {len(addr)} lines to fix, translating their windows "
                "again")  # fmt: skip
            todo = {k: w for k, w in groups.items() if any(u.id in addr for u in w)}
            await asyncio.gather(*(translate_window(k, w, addr) for k, w in sorted(todo.items())))
            addr = address_issues()
    except BaseException:
        if early is not None:
            early.cancel()
        raise
    untranslated = {u.id for u in units if u.id not in translations}
    ue.original.update(lost)
    for u in units:  # never crash on a window the LLM answered partially: flag it instead
        if u.id in untranslated:
            translations[u.id] = Translation(unit_id=u.id, short=u.text, target=u.text, long=u.text)

    short_checks: dict[str, dict[str, Any]] = {}
    n_short_checked = 0
    if checking:
        found_early, ids_early = await early if early is not None else ({}, set())
        late = {u.id for u in voiced if u.id not in untranslated
                and checked.get(u.id) is not translations.get(u.id)}  # fmt: skip
        found_late, ids_late = await check_shorts(late)
        short_checks = {**{k: v for k, v in found_early.items() if k not in ids_late},
                        **found_late}  # fmt: skip
        n_short_checked = len(ids_early | ids_late)
        if short_checks:
            n_fixed = sum(1 for c in short_checks.values() if c["now"])
            log(
                f"      short wordings: {len(short_checks)} of {n_short_checked} lose meaning "
                f"({n_fixed} corrected, {len(short_checks) - n_fixed} voiced from the full one)"
            )
    translations = {uid: ue.apply_to_translation(tr) for uid, tr in translations.items()}

    choices = {u.id: choose(u, translations[u.id]) for u in voiced}
    units = voiced
    # lines kept in the original audio cover their real sound (a song the ASR squeezed into
    # 300 ms went silent): their cues and the vocal sound around them, up to the dubbed lines
    extents = nonverbal_ops.original_extents(
        [(u.id, u.start_ms, u.end_ms, u.text) for u in units], set(ue.original),
        [(c.start_ms, c.end_ms, c.text) for c in (spec.hardsubs if hardsub_stats else [])],
        speech.regions,
    )  # fmt: skip

    placements: list[Placement] = []
    checks: dict[str, WordTimeline] = {}  # unit id -> back-check words (relative to the clip)
    qas: dict[str, qa_ops.QaResult] = {}
    trims: dict[str, TrimRes] = {}
    # unit id -> each wording voiced for it: variant, length, fill, rate, QA, the decision
    wordings: dict[str, list[dict[str, Any]]] = {}
    phrased: dict[str, PhraseRes] = {}  # lines re-timed to their actor's pauses
    slowed: dict[str, float] = {}  # lines played slower to a comfortable rate (M16)
    paused: dict[str, PauseRes] = {}  # lines whose pauses at text breaks were lengthened (M18)
    rewrite_checks: dict[str, str] = {}  # line -> kept | corrected | lost (M18)
    rewrite_reverted: list[str] = []  # rewritten before voicing, heard wrong: the old wording
    prosody_stats: dict[str, Any] = {}
    agreement: asyncio.Task | None = None  # report-only measures, beside the mix (M19)
    dub_emotion: dict[str, list[float]] = {}
    phrase_reverted: list[str] = []  # ...whose re-timed take the back-check no longer heard
    levels: dict[str, LineLevel] = {}  # unit id -> its level and the original's (mix gains)
    by_id = {u.id: u for u in units}
    backchecks: list[asyncio.Task] = []

    async def backcheck(p: Placement) -> None:
        """QA of the final clip when it was not checked take by take (one-take profiles)."""
        res, words_p = await qa_take(by_id[p.unit_id], p.audio_key, p.text)
        qas[p.unit_id] = res
        checks[p.unit_id] = WordTimeline(lang=spec.tgt_lang, words=words_p)

    async def dub_and_check(i: int) -> Placement:
        p = await dub_unit(i)
        if profile.backcheck and p.unit_id not in qas and p.variant != "original":
            backchecks.append(asyncio.create_task(backcheck(p)))
        return p

    engine = "atempo" if t.stretch_engine == "atempo" else media_ops.stretch_engine()
    if not spec.subs_only:
        stage(f"[6/7] voicing and fitting {len(units)} units")
        await self_refs_ready()
        sem = asyncio.Semaphore(cfg.dub.throughput.units_in_flight)

        def neighbor(u: Unit, other: Unit, gap: int) -> Neighbor:
            return Neighbor(
                natural_ms=choices[other.id][2],
                slot_ms=other.slot_ms,
                gap_ms=max(0, gap),
                same_speaker=other.speaker == u.speaker,
            )

        async def dub_unit(i: int) -> Placement:
            u = units[i]
            p95 = t.rate_p95 * pace_of(u)  # the speed-up a rewrite starts above, at its pace
            prev = neighbor(u, units[i - 1], u.start_ms - units[i - 1].end_ms) if i > 0 else None
            nxt = (
                neighbor(u, units[i + 1], units[i + 1].start_ms - u.end_ms)
                if i + 1 < len(units)
                else None
            )
            variant, text, pred = choices[u.id]
            if u.id in ue.original:  # not voiced: the original vocals of the line, as they are
                a0, b0 = extents.get(u.id, (u.start_ms, u.end_ms))
                b0 = max(b0, a0 + 10)  # covered by the line before it: a 10 ms sliver
                orig: AudioRes = await cx.local(
                    "audio.cut", media_ops.cut,
                    CutReq(audio_key=stems.vocals_key, start_ms=a0, end_ms=b0),
                    AudioRes, subject=u.id,
                )  # fmt: skip
                # its subtitle: the full translation (no voice to fit into the slot)
                tr_o = translations.get(u.id)
                if tr_o and variant in VARIANT_ORDER and tr_o.target:
                    text = tr_o.target
                return Placement(
                    unit_id=u.id, speaker=u.speaker, slot_start_ms=u.start_ms,
                    slot_end_ms=u.end_ms, start_ms=a0, end_ms=a0 + orig.dur_ms,
                    natural_ms=orig.dur_ms, clip_ms=orig.dur_ms, rate=1.0, variant="original",
                    text=text, flags=["original"], audio_key=orig.audio_key,
                )  # fmt: skip
            rewrites = 0
            tr_u = translations.get(u.id)
            base_seed = ue.seed.get(u.id, 0)
            if u.id in prefetched:  # its first take may still be in flight: do not redo it
                await prefetched[u.id]
            qa: qa_ops.QaResult | None = None
            check_words: list[Word] = []

            async def rewrite(text: str, rate: float) -> str | None:
                """A shorter line from the LLM; None when it breaks the forms of address."""
                cur = count_units(text, tgt_lp.speech_unit)
                rw = await cx.call(
                    "mt.rewrite",
                    RewriteReq(
                        unit_id=u.id,
                        tgt_lang=spec.tgt_lang,
                        source_text=u.text,
                        text=text,
                        current_units=cur,
                        target_units=max(1, int(cur * p95 / rate)),
                        self_term=tr_u.self_term if tr_u else None,
                        other_term=tr_u.other_term if tr_u else None,
                        style=style_ops.compose(
                            cfg.root, src_lang, spec.tgt_lang, u.text, cfg.dub.translate.max_lessons
                        )
                        if cfg.dub.translate.style
                        else "",
                    ),
                    subject=u.id,
                )
                if tr_u and address_ops.check_line(
                    u, rw.text, tr_u, sheet.cast, spec.tgt_lang, generic
                ):
                    return None
                if tcfg.check_rewrite:
                    return await meaning_kept(text, rw.text)
                return rw.text

            async def meaning_kept(text: str, new: str) -> str | None:
                """M18: a rewrite checked against the wording it shortens, as the short
                wordings are (mt.check_short): until now only its forms of address were (39
                rewrites on the 38-minute drama). One that loses meaning takes the checker's
                corrected wording when that is shorter and keeps the forms of address; else
                None: the line keeps its wording and is sped up or runs into its pauses."""
                unit = tgt_lp.speech_unit
                try:
                    res: ShortCheck = await cx.call("mt.check_short", ShortCheckReq(
                        src_lang=src_lang, tgt_lang=spec.tgt_lang, speech_unit=unit,
                        summary=sheet.summary, items=[ShortItem(
                            unit_id=u.id, speaker=u.speaker, start_ms=u.start_ms,
                            source_text=u.text, target=text, short=new,
                            target_units=count_units(text, unit),
                            short_units=count_units(new, unit),
                        )],
                    ), subject=u.id)  # fmt: skip
                except (RoutingError, ProviderError):
                    return new  # unchecked, as before M18
                v = next((x for x in res.items if x.unit_id == u.id), None)
                if v is None or v.ok:
                    rewrite_checks[u.id] = "kept"
                    return new
                fix = (v.short or "").strip()
                if fix and count_units(fix, unit) < count_units(text, unit) and not (
                    tr_u and address_ops.check_line(u, fix, tr_u, sheet.cast, spec.tgt_lang,
                                                    generic)
                ):  # fmt: skip
                    rewrite_checks[u.id] = "corrected"
                    return fix
                rewrite_checks[u.id] = "lost"
                return None

            async with sem:
                # Exact-duration engines: the fit is known before synthesis, so a line that is
                # too fast is rewritten first and voiced once.
                # a line of a few syllables is not shortened: one word less is worse to hear
                # than a line that runs a little into the pause
                short = count_units(text, tgt_lp.speech_unit) <= NO_REWRITE_UNITS
                rewritable = profile.llm_rewrite and not ue.is_protected(u.id) and not short
                unwritten = None  # the wording a rewrite before voicing replaced (M18)
                if rewritable and engine_exact(u):
                    while rewrites < profile.max_rewrites:
                        planned = planned_fit(u, pred, prev, nxt, text)
                        if planned.rate <= p95:
                            break
                        rewrites += 1
                        new = await rewrite(text, planned.rate)
                        if new is None:
                            break
                        unwritten = unwritten or (text, variant, pred)
                        text, variant, pred = new, "rewrite", predict_for(u, new)

                async def one_take(text: str, pred: int, k: int, longer: float = 1.0):
                    def make_req(
                        m: ProviderManifest, text=text, pred=pred, seed=base_seed + 1000 * k
                    ) -> SynthReq:
                        return synth_request(u, text, pred, seed, m, take=k, longer=longer)

                    take: SynthRes = await cx.call(
                        "tts.synthesize", make_req, facts=line_facts(u, text), subject=u.id
                    )
                    # Fit the voice, not the clip: silence the engine left around it would
                    # shift the onset and waste the slot.
                    take_trim: TrimRes = await cx.local(
                        "audio.trim",
                        media_ops.trim,
                        TrimReq(audio_key=take.audio_key, text=text),
                        TrimRes,
                        subject=u.id,
                    )
                    if not inline_qa:
                        return (None, take, take_trim, [])
                    res, words_k = await qa_take(u, take_trim.audio_key, text)
                    if take.exact and q.cut_end_db and q.cut_retake:
                        # the engine filled the time it was given and the voice is still
                        # loud at the end: cut off (the back-check often hears it all)
                        end: EndLevel = await cx.local(
                            "audio.end_level", media_ops.end_level,
                            AudioReq(audio_key=take.audio_key), EndLevel, subject=u.id,
                        )  # fmt: skip
                        if end.db is not None and end.db > q.cut_end_db:
                            res.mark_cut(end.db)
                    res.longer = longer
                    return (res, take, take_trim, words_k)

                async def voice(text: str, pred: int):
                    # Up to `takes` deterministic takes (seed, seed+1000, ...): keep the first
                    # that passes the QA gate, else the best one (flagged). Take 0 alone first
                    # (most lines pass on it); when it fails, the other takes run at once, not
                    # one after another: a hard line's retakes in series were the tail of the
                    # drama's voicing (13 rounds, ~120 s; M10).
                    takes = [await one_take(text, pred, 0)]
                    n = max(1, profile.takes) if inline_qa else 1
                    for k in range(1, n):
                        if any(b[0].passed for b in takes):
                            break
                        # after a take cut off at its end, the retakes get 25% more time
                        cut = any(b[0] is not None and b[0].cut for b in takes)
                        longer = 1.25 if cut else 1.0
                        takes.append(await one_take(text, pred, k, longer))
                    passing = [b for b in takes if b[0] is not None and b[0].passed]
                    best = passing[0] if passing else takes[0]
                    if not passing:
                        for b in takes[1:]:  # the best score; the earlier take on a tie
                            if (
                                b[0] is not None
                                and best[0] is not None
                                and (b[0].score > best[0].score)
                            ):
                                best = b
                    lf = line_facts(u, text)
                    if inline_qa and best[0] is not None and best[0].foreign:
                        best = await engine_retry(u, text, pred, base_seed, lf, best)
                    if inline_qa and best[0] is not None and not best[0].passed:
                        best = await engine_retry(
                            u, text, pred, base_seed, lf, best, fact="take.qa_retry"
                        )
                    return best

                def fit_of(best, text: str, pred: int) -> Fit:
                    synth, trimmed = best[1], best[2]
                    return fit_unit(
                        slot_start=u.start_ms,
                        slot_end=u.end_ms,
                        natural_ms=pred if synth.exact else trimmed.dur_ms,
                        clip_ms=trimmed.dur_ms,
                        prev=prev,
                        next_=nxt,
                        t=t,
                        media_end_ms=media.duration_ms,
                        rate_ref_ms=linear(text) if synth.exact else None,
                        floor_ref_ms=floor_ref(text) if synth.exact else None,
                        min_rate=t.min_rate if synth.exact else None,
                    )

                def note(name: str, text: str, best, fit: Fit, decision: str) -> None:
                    qa = best[0]
                    wordings.setdefault(u.id, []).append({
                        "variant": name, "text": text, "ms": fit.end_ms - fit.start_ms,
                        "fill": round((fit.end_ms - fit.start_ms) / max(1, u.slot_ms), 2),
                        "rate": round(fit.rate, 3), "flags": list(fit.flags),
                        "qa": None if qa is None else qa.passed,
                        "cer": None if qa is None else round(qa.cer, 3),
                        "decision": decision,
                    })  # fmt: skip

                async def measured_variant(text: str, variant: str, pred: int, best, fit):
                    """Variants voiced and measured, not only predicted: (1) an engine without
                    duration control (VieNeu) got the short variant on a prediction, and the
                    full line may fit after all ("Không hứng" for "Không hứng thú"); (2) every
                    take failed the QA gate: another wording may be heard right; (3) the line
                    fills under FILL_MIN of its slot: the mouth goes on moving with no voice
                    (10.25-11.14 s of the cartoon), a fuller wording may fill it; (4) M14: an
                    engine with duration control voiced the short one on a prediction, and at
                    the pace it measured the full one fits the line's room ("Hôm nay thiếu gia
                    chưa bú no" ended 230 ms before its slot did: "còn chưa" fits)."""
                    cands: list[tuple[str, str]] = []
                    if variant == "short" and (not best[1].exact or (
                        t.variant_room and _fits_at_pace(
                            best[2].dur_ms, count_units(text, tgt_lp.speech_unit),
                            count_units(tr_u.target, tgt_lp.speech_unit),
                            rooms.get(u.id, u.slot_ms), p95,
                        )
                    )):  # fmt: skip
                        cands.append(("target", tr_u.target))
                    fill = (fit.end_ms - fit.start_ms) / max(1, u.slot_ms)
                    if fill < FILL_MIN and variant in ("short", "target"):
                        cands += [("target", tr_u.target)] if variant == "short" else []
                        cands.append(("long", tr_u.long))
                    if inline_qa and best[0] is not None and not best[0].passed:
                        cands += [("target", tr_u.target), ("short", tr_u.short),
                                  ("long", tr_u.long)]  # fmt: skip
                    note(variant, text, best, fit, "first")
                    tried = {text}
                    alts: list[tuple[str, str]] = []
                    for name, alt in cands:
                        if alt and alt not in tried:
                            tried.add(alt)
                            alts.append((name, alt))
                    for name, alt in alts:
                        alt_pred = predict_for(u, alt)
                        alt_best = await voice(alt, alt_pred)
                        alt_fit = fit_of(alt_best, alt, alt_pred)
                        fuller = VARIANT_ORDER[name] > VARIANT_ORDER[variant]
                        # never trade a take that fits its slot for one that overruns it (a
                        # fuller wording for an underfilled line overran on 5 drama lines)
                        overruns = "overflow" in alt_fit.flags and "overflow" not in fit.flags
                        # a take heard right is replaced only by one about as close to its
                        # slot's length (fuller wordings for underfilled lines ran past the
                        # slot on 14 drama lines, against 5). In milliseconds, as the eye
                        # sees it: in ratios, "Có sữa?" 100 ms past a 420 ms slot (1.24) had
                        # lost to "Sữa?" 70 ms short of it
                        farther = _farther(alt_fit.end_ms - alt_fit.start_ms,
                                           fit.end_ms - fit.start_ms, u.slot_ms)  # fmt: skip
                        # ...except the full wording of a line voiced from its short one: it
                        # keeps the meaning, and may run into the pauses as far as its room
                        # ("Làm vú nuôi có vất vả không?" ran 1 s past a 840 ms slot: overflow)
                        restores = _restores(variant, name, alt_fit.flags, t.variant_room)
                        if best[0] is not None and best[0].passed and farther and not restores:
                            overruns = True
                        if not overruns and _prefer_take(alt_best[0], alt_fit.rate, best[0],
                                                         fit.rate, p95, fuller):  # fmt: skip
                            note(name, alt, alt_best, alt_fit, "taken")
                            text, variant, pred, best, fit = alt, name, alt_pred, alt_best, alt_fit
                        else:
                            why = (
                                "overruns the slot" if "overflow" in alt_fit.flags
                                else "farther from the slot's length" if overruns
                                else "too fast" if alt_fit.rate > max(p95, fit.rate)
                                else "not better"
                            )  # fmt: skip
                            note(name, alt, alt_best, alt_fit, f"left: {why}")
                        if best[0] is None or best[0].passed:
                            break
                    return text, variant, pred, best, fit

                before_rewrite = None
                while True:
                    best = await voice(text, pred)
                    fit = fit_of(best, text, pred)
                    if unwritten is not None and best[0] is not None and not best[0].passed:
                        # M18: a line rewritten before voicing and heard wrong (a corrected
                        # rewrite cut off on two eval lines) is voiced from the wording it
                        # replaced, kept when that one is heard right: fast beats misheard
                        o_text, o_variant, o_pred = unwritten
                        unwritten = None
                        o_best = await voice(o_text, o_pred)
                        if o_best[0] is not None and o_best[0].passed:
                            note("rewrite", text, best, fit, "left: misheard")
                            text, variant, pred, best = o_text, o_variant, o_pred, o_best
                            fit = fit_of(best, text, pred)
                            rewrite_reverted.append(u.id)
                    if before_rewrite is not None and _worse_rewrite(before_rewrite[3][0], best[0]):
                        # a shorter wording that the back-check no longer hears right does not
                        # replace a take that was only fast ("Vú nuôi vất vả à?" failed QA
                        # where the short line it replaced had passed)
                        note("rewrite", text, best, fit, "left: misheard")
                        text, variant, pred, best, fit = before_rewrite
                        qa, synth, trimmed, check_words = best
                        natural = pred if synth.exact else trimmed.dur_ms
                        break
                    if tr_u and variant in VARIANT_ORDER and not ue.is_protected(u.id):
                        text, variant, pred, best, fit = await measured_variant(
                            text, variant, pred, best, fit
                        )
                    qa, synth, trimmed, check_words = best
                    natural = pred if synth.exact else trimmed.dur_ms
                    if (
                        fit.rate > p95
                        and count_units(text, tgt_lp.speech_unit) > NO_REWRITE_UNITS
                        and profile.llm_rewrite
                        and rewrites < profile.max_rewrites
                        and not ue.is_protected(u.id)
                    ):
                        rewrites += 1
                        # A shorter line must not break the forms of address: keep the old
                        # one (and stop rewriting) when the rewrite does.
                        new = await rewrite(text, fit.rate)
                        if new is None:
                            break
                        before_rewrite = (text, variant, pred, best, fit)
                        text, variant, pred = new, "rewrite", predict_for(u, new)
                        continue
                    break
                stretched: AudioRes = await cx.local(
                    "audio.stretch",
                    media_ops.stretch,
                    StretchReq(audio_key=trimmed.audio_key, rate=fit.stretch, engine=engine),
                    AudioRes,
                    subject=u.id,
                )
                trims[u.id] = trimmed
                pieces: list[tuple[int, int, int, int]] = []
                heard_again: list[Word] | None = None
                if t.phrase_align and not ue.is_protected(u.id):
                    # the take pauses where its actor pauses (dub.ops.phrases)
                    actor = [
                        (max(a, u.start_ms) - fit.start_ms, min(b, u.end_ms) - fit.start_ms)
                        for a, b in speech.regions
                        if a < u.end_ms and b > u.start_ms
                    ]
                    end_max = max(fit.start_ms + stretched.dur_ms, u.end_ms) - fit.start_ms
                    rate_lo, rate_hi = phrase_ops.rate_bounds(fit.stretch, t.phrase_rate)
                    ph: PhraseRes = await cx.local(
                        "audio.phrases", phrase_ops.align,
                        PhraseReq(audio_key=stretched.audio_key, actor=actor,
                                  end_max_ms=end_max, pause_ms=t.phrase_pause_ms,
                                  rate_lo=rate_lo, rate_hi=rate_hi,
                                  speech_max_ms=round(floor_ref(text) / t.min_rate)
                                  if synth.exact and t.min_rate else None,
                                  engine=engine,
                                  keep_breaks=phrase_ops.text_breaks(text)
                                  if t.phrase_keep_punct else 0),
                        PhraseRes, subject=u.id,
                    )  # fmt: skip
                    if ph.pieces and qa is not None and qa.passed:
                        # heard again as re-timed: a take heard right stays heard right, or
                        # the line keeps its take as it was
                        qa2, heard_again = await qa_take(u, ph.audio_key, text)
                        if not qa2.passed:
                            phrase_reverted.append(u.id)
                            ph = PhraseRes(audio_key=stretched.audio_key, dur_ms=stretched.dur_ms)
                        else:
                            qa = qa2
                    if ph.pieces:
                        phrased[u.id] = ph
                        pieces = ph.pieces
                        stretched = AudioRes(audio_key=ph.audio_key, dur_ms=ph.dur_ms)
                nxt_start = units[i + 1].start_ms if i + 1 < len(units) else u.end_ms + 2000
                max_end = min(nxt_start - 120, max(u.end_ms, (u.end_ms + nxt_start) // 2))
                stops, commas = phrase_ops.split_breaks(text)
                comma_ms = tgt_lp.pause_comma_ms or 0  # None: the commas as voiced
                if t.pause_lengthen and tgt_lp.pause_stop_ms and (stops or comma_ms and commas):
                    # M18: the owner heard full stops too short: a pause at a text break is
                    # lengthened first, into the line's own half of the gap after it
                    pz: PauseRes = await cx.local(
                        "audio.pauses", phrase_ops.lengthen_pauses,
                        PauseReq(audio_key=stretched.audio_key, stops=stops, commas=commas,
                                 stop_ms=tgt_lp.pause_stop_ms, comma_ms=comma_ms,
                                 max_ms=max(stretched.dur_ms, max_end - fit.start_ms)),
                        PauseRes, subject=u.id,
                    )  # fmt: skip
                    if pz.inserts:
                        paused[u.id] = pz
                        stretched = AudioRes(audio_key=pz.audio_key, dur_ms=pz.dur_ms)
                if t.comfort and tgt_lp.comfort_voiced_per_s:
                    # M16: OmniVoice reads ~5.5-5.7 syllables per voiced second, "rushed": a
                    # faster line is played slower into the silence after it (own half of the
                    # gap), never under the phrase floor in all
                    tempo_now = fit.stretch
                    if pieces:
                        tempo_now *= (pieces[0][1] - pieces[0][0]) / max(
                            1, pieces[0][3] - pieces[0][2])  # fmt: skip
                    vo: VoicedRes = await cx.local(
                        "audio.voiced", phrase_ops.voiced,
                        AudioReq(audio_key=stretched.audio_key), VoicedRes, subject=u.id,
                    )  # fmt: skip
                    # at the actor's pace: a line the actor says fast (anger) is not slowed
                    # below it (the first run slowed them: same top emotion 0.243 -> 0.213)
                    slow = phrase_ops.comfort_slowdown(
                        count_units(text, tgt_lp.speech_unit), vo.voiced_ms,
                        tgt_lp.comfort_voiced_per_s * max(1.0, pace_of(u)), tempo_now,
                        stretched.dur_ms, max(stretched.dur_ms, max_end - fit.start_ms),
                        t.phrase_rate[0],
                    )  # fmt: skip
                    if slow < 1.0:
                        slower: AudioRes = await cx.local(
                            "audio.stretch", media_ops.stretch,
                            StretchReq(audio_key=stretched.audio_key, rate=slow, engine=engine),
                            AudioRes, subject=u.id,
                        )  # fmt: skip
                        cut_after = False
                        if q.cut_end_db:  # never a cut-off the slowing made (atempo's tail)
                            e0, e1 = await asyncio.gather(*(cx.local(
                                "audio.end_level", media_ops.end_level, AudioReq(audio_key=k),
                                EndLevel, subject=u.id,
                            ) for k in (stretched.audio_key, slower.audio_key)))  # fmt: skip
                            cut_after = (e1.db is not None and e1.db > q.cut_end_db) and not (
                                e0.db is not None and e0.db > q.cut_end_db)  # fmt: skip
                        if not cut_after:
                            stretched = slower
                            slowed[u.id] = slow
                if qa is not None:
                    qas[u.id] = qa
                    words = _scale(check_words, 1 / max(fit.stretch, 1e-6))
                    if pieces and heard_again is not None:
                        words = heard_again
                    elif pieces:
                        words = [w.model_copy(update={
                            "start_ms": round(phrase_ops.warp(pieces, w.start_ms)),
                            "end_ms": round(phrase_ops.warp(pieces, w.end_ms)),
                        }) for w in words]  # fmt: skip
                    if u.id in paused:
                        ins = paused[u.id].inserts
                        words = [w.model_copy(update={
                            "start_ms": round(phrase_ops.shifted(w.start_ms, ins)),
                            "end_ms": round(phrase_ops.shifted(w.end_ms, ins)),
                        }) for w in words]  # fmt: skip
                    if u.id in slowed:
                        words = _scale(words, 1 / slowed[u.id])
                    checks[u.id] = WordTimeline(lang=spec.tgt_lang, words=words)
            if cfg.dub.mix.match_level:  # its level and the original's (gains at the end)
                levels[u.id] = await cx.local(
                    "audio.line_level",
                    level_ops.line_level,
                    LineLevelReq(
                        vocals_key=stems.vocals_key, slot_start_ms=u.start_ms,
                        slot_end_ms=u.end_ms, audio_key=stretched.audio_key,
                    ),
                    LineLevel,
                    subject=u.id,
                )  # fmt: skip
            flags = list(fit.flags) + (["untranslated"] if u.id in untranslated else [])
            # the voice as placed: its speed against the engine's own reading, and its end
            tempo = fit.stretch
            if pieces:
                s0, s1, o0, o1 = pieces[0]
                tempo *= (s1 - s0) / max(1, o1 - o0)
            tempo *= slowed.get(u.id, 1.0)
            if q.cut_end_db:
                end_p: EndLevel = await cx.local(
                    "audio.end_level", media_ops.end_level,
                    AudioReq(audio_key=stretched.audio_key), EndLevel, subject=u.id,
                )  # fmt: skip
                if end_p.db is not None and end_p.db > q.cut_end_db:
                    flags.append("cut_off")
            if u.id in addr:
                flags.append("address")
            if qa is not None and not qa.passed:
                flags.append("qa_failed")
            if qa is not None and qa.longer > 1:
                flags.append("retake_longer")  # voiced from a retake given more time (M15)
            if u.id in phrased:
                flags.append("phrases")
            if u.id in slowed:
                flags.append("slowed")  # played slower to a comfortable rate (M16)
            if u.id in paused:
                flags.append("paused")  # pauses at its text's breaks lengthened (M18)
            return Placement(
                unit_id=u.id,
                speaker=u.speaker,
                slot_start_ms=u.start_ms,
                slot_end_ms=u.end_ms,
                start_ms=fit.start_ms,
                end_ms=fit.start_ms + stretched.dur_ms,
                natural_ms=natural,
                clip_ms=trimmed.dur_ms,
                rate=fit.rate,
                variant=variant,
                text=text,
                rewrites=rewrites,
                flags=flags,
                audio_key=stretched.audio_key,
                tempo=round(tempo, 3),
            )

        placements = list(await asyncio.gather(*(dub_and_check(i) for i in range(len(units)))))

        async def agree() -> dict[str, Any]:
            """How the dub's prosody and emotion follow the source: metrics.json and
            emotion.json only, so measured while the tiles are mixed and exported (M19: 9 s
            before the mix on the drama)."""
            st = await _prosody_agreement(cx, placements, line_prosody)
            st.update(await _emotion_agreement(cx, placements, line_emotion, emotion_labels,
                                               log, dub_emotion))  # fmt: skip
            return st

        agreement = asyncio.create_task(agree())
        if styles:
            prosody_stats["style_lines"] = sum(1 for p in placements if p.unit_id in line_refs)
            prosody_stats["style_by"] = style_by
        # voicing ahead that is still running is of no use now
        for t in prefetched.values():
            t.cancel()
        await asyncio.gather(*prefetched.values(), return_exceptions=True)

    # Post-hoc checks (one-take profiles) started as each line was placed; they finish while
    # the tiles are mixed, and feed subtitles, risk and the report.
    checking = asyncio.gather(*backchecks)

    # ---------------------------------------------------------------- mix + subtitles
    stage("[7/7] mixing and writing subtitles")
    dub_audio_key = None
    dub_m4a_key = None
    tiles: list[Tile] = []
    level_stats: dict[str, Any] = {}
    if placements and levels:
        gains = level_ops.gains_for(
            levels,
            {p.unit_id: p.speaker for p in placements},
            cfg.dub.mix.level_max_dev_db,
            cfg.dub.mix.level_max_gain_db,
        )
        placements = [
            p.model_copy(update={"gain_db": gains.get(p.unit_id, 0.0)}) for p in placements
        ]
        level_stats = level_ops.level_metrics(levels, gains)
    export: asyncio.Task | None = None
    nonverbal: list[Placement] = []
    nonverbal_stats: dict[str, Any] = {}
    if placements and cfg.dub.mix.keep_nonverbal:
        nonverbal, nv_stats = await _nonverbal_events(
            cx, cfg, speech.regions, voiced,
            spec.hardsubs if hardsub_stats else [], stems.vocals_key, vocals16.audio_key,
            src_lang, src_lp, log, kept=list(extents.values()),
        )  # fmt: skip
        nonverbal_stats = nv_stats
    if placements:
        mixed = placements + nonverbal
        tile_reqs = [
            TileReq(
                bed_key=stems.instrumental_key,
                start_ms=a,
                end_ms=b,
                placements=[p for p in mixed if p.start_ms < b and p.end_ms > a],
                bed_gain_db=cfg.dub.mix.bed_gain_db,
            )
            for a, b in mix_ops.plan_tiles(media.duration_ms)
        ]
        tiles = list(
            await asyncio.gather(
                *(
                    cx.local(
                        "audio.mix_tile",
                        mix_ops.mix_tile,
                        r,
                        Tile,
                        subject=f"t{r.start_ms // 1000:05d}",
                    )
                    for r in tile_reqs
                )
            )
        )
        if spec.export:  # in the background: the subtitles are written meanwhile

            async def export_audio(keys: list[str]) -> tuple[str | None, str]:
                # M19: joined and mastered in one step; the full-length WAV is not stored
                m4a: AudioRes = await cx.local(
                    "audio.export",
                    mix_ops.export,
                    ExportReq(keys=keys, loudness_lufs=cfg.dub.mix.loudness_lufs),
                    AudioRes,
                )
                return None, m4a.audio_key

            export = asyncio.create_task(export_audio([x.audio_key for x in tiles]))
        await checking
        tgt_items = [
            SubItem(
                start_ms=p.start_ms,
                end_ms=p.end_ms,
                text=p.text,
                words=_shift(checks[p.unit_id].words, p.start_ms) if p.unit_id in checks else [],
            )
            for p in placements
            if p.unit_id not in cries_set  # a cry kept as it is needs no subtitle
            and p.unit_id not in lost  # nor a line nobody could translate
            and p.unit_id not in unsubtitled  # nor one the source left without a subtitle
        ]
    else:
        await checking
        tgt_items = [
            SubItem(start_ms=u.start_ms, end_ms=u.end_ms, text=choices[u.id][1]) for u in units
        ]

    async def subs_for(lang: str, items: list[SubItem]) -> SubtitleTrack:
        lp = cfg.langpack(lang)
        req = SubsReq(
            lang=lang, items=items, cpl=lp.subs.cpl, cps=lp.subs.cps, max_lines=lp.subs.max_lines
        )
        return await cx.local("subs.render", subs_ops.render, req, SubtitleTrack, subject=lang)

    src_items = [
        SubItem(
            start_ms=u.start_ms,
            end_ms=u.end_ms,
            text=u.text,
            words=[
                w for w in worded if w.start_ms >= u.start_ms - 50 and w.end_ms <= u.end_ms + 50
            ],
        )
        for u in units
    ]
    tgt_track, src_track = await asyncio.gather(
        subs_for(spec.tgt_lang, tgt_items), subs_for(src_lang, src_items)
    )
    if export is not None:
        dub_audio_key, dub_m4a_key = await export
    if agreement is not None:
        prosody_stats.update(await agreement)

    # ---------------------------------------------------------------- outputs for review
    backcheck_text = {uid: join_words(c.words, tgt_lp.joiner) for uid, c in checks.items()}
    backcheck_cer = {
        p.unit_id: round(
            cer(
                p.text,
                qa_ops.fold_particles(p.text, backcheck_text[p.unit_id], tgt_lp.final_particles),
                base_lang(spec.tgt_lang),
            ),
            3,
        )  # fmt: skip
        for p in placements
        if p.unit_id in backcheck_text
    }
    metrics = sync_metrics(
        units,
        placements,
        trims,
        backcheck_cer,
        tgt_track,
        tgt_lp,
        spec.tgt_lang,
        seg,
        media.duration_ms,
        tiles,
    )
    metrics.update(speaker_metrics(diar, purity, qas, refs))
    metrics.update(level_stats)
    metrics.update(hardsub_stats)
    metrics.update(hardsub_ignored)
    metrics.update(nonverbal_stats)
    metrics.update(prosody_stats)
    if phrased:
        metrics["phrase_lines"] = len(phrased)
        metrics["phrase_pauses_matched"] = sum(p.matched for p in phrased.values())
        metrics["phrase_pauses_shortened"] = sum(p.shortened for p in phrased.values())
        # the rate each re-timed take plays at, and how far its pieces differ (1.0: one rate)
        rates = sorted(
            (s1 - s0) / max(1, o1 - o0) for p in phrased.values() for s0, s1, o0, o1 in p.pieces[:1]
        )
        spread = sorted(
            max(r) / min(r)
            for p in phrased.values()
            if (r := [(s1 - s0) / max(1, o1 - o0) for s0, s1, o0, o1 in p.pieces])
        )
        metrics["phrase_rate_p5"] = round(rates[len(rates) // 20], 3)
        metrics["phrase_rate_p95"] = round(rates[min(len(rates) - 1, len(rates) * 19 // 20)], 3)
        metrics["phrase_rate_spread_max"] = round(spread[-1], 3)
    if pace:
        ps = sorted(pace.values())
        metrics["pace_lines"] = len(ps)
        metrics["pace_p5"], metrics["pace_p95"] = (
            ps[len(ps) // 20],
            ps[min(len(ps) - 1, len(ps) * 19 // 20)],
        )
    if phrase_reverted:
        metrics["phrase_reverted"] = len(phrase_reverted)
    if paused:  # M18
        adds = sorted(sum(a for _, a in p.inserts) for p in paused.values())
        metrics["pauses_lengthened_lines"] = len(paused)
        metrics["pauses_lengthened"] = sum(len(p.inserts) for p in paused.values())
        metrics["pause_added_ms_p50"] = adds[len(adds) // 2]
    if rewrite_checks:
        for k in ("kept", "corrected", "lost"):
            metrics[f"rewrite_{k}"] = sum(1 for v in rewrite_checks.values() if v == k)
    if rewrite_reverted:
        metrics["rewrite_reverted"] = len(rewrite_reverted)
    metrics.update({f"speakers_{k}": v for k, v in speaker_stats.items()
                    if k not in ("names", "kinds", "auto_original", "unsure_spans",
                                 "attribution")})  # fmt: skip
    if "auto_original" in speaker_stats:
        metrics["auto_original"] = speaker_stats["auto_original"]
    if auditions:  # how much the audition changed the voices (see _audition_voices)
        metrics["audition_switched"] = sum(1 for a in auditions if a.chosen)
        gains = [
            a.sims[a.chosen] - a.sims[0]
            for a in auditions
            if a.sims[a.chosen] is not None and a.sims[0] is not None
        ]
        if gains:
            metrics["audition_sim_gain"] = round(sum(gains) / len(gains), 4)
    metrics["address_flagged"] = len(addr)
    metrics["variants"] = dict(Counter(p.variant for p in placements))
    if n_short_checked:
        metrics["short_checked"] = n_short_checked
        metrics["short_flagged"] = len(short_checks)
        metrics["short_corrected"] = sum(1 for c in short_checks.values() if c["now"])
    if lost:
        metrics["untranslated_original"] = len(lost)
    if self_refs.rows:
        metrics["self_refs"] = _self_ref_metrics(self_refs)
    if series_path is not None and not spec.subs_only:
        metrics["series"] = await asyncio.to_thread(
            _keep_series, ws, series_path, spec.series or "", series_matched, refs.refs,
            self_refs, {c.id: (c.name or c.role or "", c.gender) for c in sheet.cast.speakers},
            job_id, len(series_reused), log,
        )  # fmt: skip
    metrics["event_loop"] = lag.stop()
    result = JobResult(
        job_id=job_id,
        job_dir=job_dir,
        src_lang=src_lang,
        tgt_lang=spec.tgt_lang,
        dub_audio_key=dub_audio_key,
        dub_m4a_key=dub_m4a_key,
        subs={spec.tgt_lang: tgt_track.srt_key, f"{src_lang}.src": src_track.srt_key},
        placements=placements,
        tiles=tiles,
        a48k_key=media.a48k_key,
        warnings=warnings,
        redone=dict(Counter(st.op for st in cx.stats if not st.hit)),
        metrics=metrics,
        calls=len(cx.stats),
        cache_hits=sum(1 for s in cx.stats if s.hit),
    )
    summary = _write_outputs(
        job_dir,
        cx,
        tracer,
        seg,
        units,
        ue,
        sheet,
        translations,
        placements,
        tiles,
        tgt_track,
        tgt_lp,
        metrics,
        backcheck_cer,
        backcheck_text,
        {uid: q.as_dict() for uid, q in qas.items()},
        purity,
        addr,
        _unsure_units(units, speaker_stats.get("unsure_spans", [])),
        wordings,
        {uid: r.unit_id or r.audio_key for uid, r in line_refs.items()},
        short_checks,
    )
    log(f"      {summary}")
    # the voice references used (clip key, transcript): review, experiments, re-voicing
    (job_dir / "refs.json").write_text(refs.model_dump_json(indent=1), encoding="utf-8")
    if speaker_stats.get("attribution"):
        (job_dir / "speakers.json").write_text(
            json.dumps(speaker_stats["attribution"], ensure_ascii=False), encoding="utf-8"
        )
    if self_refs.rows:
        (job_dir / "self_refs.json").write_text(
            json.dumps({"rows": self_refs.rows}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    if line_emotion:  # each line's emotion, source and dub (analysis, experiments)
        emo_file = {
            "labels": emotion_labels, "vocals16_key": vocals16.audio_key,
            "lines": {uid: {"source": [round(x, 4) for x in sc],
                            "dub": [round(x, 4) for x in dub_emotion.get(uid, [])]}
                      for uid, (_, sc) in line_emotion.items()},
        }  # fmt: skip
        (job_dir / "emotion.json").write_text(json.dumps(emo_file), encoding="utf-8")
    cx.flush_stats()
    ws.db.upsert_job(
        job_id,
        source=spec.source_name,
        src_lang=src_lang,
        tgt_lang=spec.tgt_lang,
        profile=profile_name,
        status="done",
    )
    return result


# -------------------------------------------------------------------- report


def _analysis_result(cx, tracer, ws, job_id, job_dir, spec, seg, src_lang, media) -> JobResult:
    """Phase A only: the segmentation and the routes that produced it."""
    tracer.save(job_dir / "trace.json")
    with open(job_dir / "routes.jsonl", "w", encoding="utf-8") as f:
        for r in cx.routes:
            f.write(r.model_dump_json() + "\n")
    (job_dir / "segmentation.json").write_text(seg.model_dump_json(indent=1), encoding="utf-8")
    lens = [u.slot_ms for u in seg.units]
    metrics = {
        "units": len(seg.units),
        "sentences": len(seg.sentences),
        "unit_s_max": round(max(lens) / 1000, 2) if lens else 0,
        "units_over_15s": sum(1 for x in lens if x > 15000),
        "units_under_1s": sum(1 for x in lens if x < 1000),
    }
    (job_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    cx.flush_stats()
    ws.db.upsert_job(
        job_id, source=spec.source_name, src_lang=src_lang, tgt_lang=spec.tgt_lang,
        profile="analysis", status="done",
    )  # fmt: skip
    return JobResult(
        job_id=job_id, job_dir=job_dir, src_lang=src_lang, tgt_lang=spec.tgt_lang,
        dub_audio_key=None, dub_m4a_key=None, subs={}, a48k_key=media.a48k_key,
        metrics=metrics, redone=dict(Counter(st.op for st in cx.stats if not st.hit)),
        calls=len(cx.stats), cache_hits=sum(1 for s in cx.stats if s.hit),
    )  # fmt: skip


def cast_markdown(
    sheet: ContextSheet, units: list[Unit], tgt_lang: str, voices: list | None = None
) -> str:
    """The cast sheet for a human to check: who is who (with talk time and first lines, to
    recognise them) and how each pair addresses each other in the target language."""
    talk: dict[str, list[Unit]] = {}
    for u in units:
        talk.setdefault(u.speaker, []).append(u)
    head = "| id | name | gender | age | role | voice says | talk | first lines |"
    out = ["# Cast sheet", "", head, "|---|---|---|---|---|---|---|---|"]
    rows = {s.id: s for s in sheet.cast.speakers}
    hint = {v.speaker: v for v in voices or []}
    for spk in sorted(set(rows) | set(talk)):
        s = rows.get(spk)
        us = talk.get(spk, [])
        secs = sum(u.end_ms - u.start_ms for u in us) / 1000
        first = " / ".join(u.text for u in us[:2]).replace("|", "/")
        cells = [spk, s.name or "" if s else "", s.gender if s else "", s.age_band if s else "",
                 (s.role or "").replace("|", "/") if s else ""]  # fmt: skip
        mark = " (confirmed)" if s and s.locked else ""
        v = hint.get(spk)
        said = f"{v.gender} ({v.gender_conf:.2f}), {v.age_band}" if v else ""
        talked = f"{secs:.0f} s, {len(us)} lines"
        out.append(f"| {' | '.join(cells)}{mark} | {said} | {talked} | {first[:120]} |")
    out += [
        "",
        f"## How they address each other ({tgt_lang})",
        "",
        "| speaker > listener | relation | self | other | since |",
        "|---|---|---|---|---|",
    ]
    for r in sheet.cast.relations:
        a = r.address.get(tgt_lang)
        out.append(
            f"| {r.speaker} > {r.listener} | {(r.relation or '').replace('|', '/')} | "
            f"{a.self_term if a else ''} | {a.other_term if a else ''} | "
            f"{r.since_ms / 1000:.0f} s |"
        )
    return "\n".join(out) + "\n"


def _cast_result(cx, tracer, ws, job_id, job_dir, spec, sheet, units, src_lang, media,
                 voices, profile_name) -> JobResult:  # fmt: skip
    """Stop at the cast sheet (`dub run --confirm-cast`): everything so far is cached, so the
    full run after the corrections starts at translation."""
    tracer.save(job_dir / "trace.json")
    (job_dir / "cast.json").write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    (job_dir / "cast.md").write_text(
        cast_markdown(sheet, units, spec.tgt_lang, voices), encoding="utf-8"
    )
    metrics = {"speakers": len(sheet.cast.speakers), "units": len(units)}
    (job_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    cx.flush_stats()
    ws.db.upsert_job(
        job_id, source=spec.source_name, src_lang=src_lang, tgt_lang=spec.tgt_lang,
        profile=profile_name, status="cast",
    )  # fmt: skip
    return JobResult(
        job_id=job_id, job_dir=job_dir, src_lang=src_lang, tgt_lang=spec.tgt_lang,
        dub_audio_key=None, dub_m4a_key=None, subs={}, a48k_key=media.a48k_key,
        metrics=metrics, redone=dict(Counter(st.op for st in cx.stats if not st.hit)),
        calls=len(cx.stats), cache_hits=sum(1 for s in cx.stats if s.hit),
    )  # fmt: skip


CALIB_MAX_PAD_MS = 800
# Diarization again when the cast sheet finds several people under one speaker id (M8: a
# TikTok drama of ~6 characters came out as 2 voices at 0.85; 0.75 gave 5).
FREE_PHASE_A_BELOW_MIB = 30000  # "auto": free phase-A models on GPUs under this
JOB_THREADS = 256  # threads a job may hold waiting on workers and CPU steps (M10)
REF_CANDIDATES = 3  # reference clips tried per speaker (M8)
NO_REWRITE_UNITS = 3  # lines this short are never shortened by the LLM (M8)
REF_TEXT_OK = 0.15  # a clip heard within this CER of its line's text is clean
VARIANT_ORDER = {"short": 0, "target": 1, "long": 2}  # the translator's wordings, by length
SYNC_TOL_MS = 150  # lip sync off by less than this goes unseen (the usual 100-200 ms)


def _apply_short_verdicts(
    translations: dict[str, Translation],
    verdicts: list,
    units_of: Callable[[str], int],
    breaks_address: Callable[[str, str], bool],
) -> dict[str, dict[str, Any]]:
    """Replace each short wording the meaning check rejected (in place): by the checker's
    corrected one when it is shorter than the target, new, and keeps the forms of address,
    else by the target itself (nothing shorter keeps the meaning). Returns, per line, the
    short it was, the problem and the short it is now (None: the target)."""
    found: dict[str, dict[str, Any]] = {}
    for v in verdicts:
        tr = translations.get(v.unit_id)
        if v.ok or tr is None:
            continue
        fixed = (v.short or "").strip() or None
        if fixed and (
            units_of(fixed) >= units_of(tr.target)
            or fixed == tr.short.strip()
            or breaks_address(v.unit_id, fixed)
        ):
            fixed = None
        found[v.unit_id] = {"was": tr.short, "problem": v.problem, "now": fixed}
        translations[v.unit_id] = tr.model_copy(update={"short": fixed or tr.target})
    return found


def _fits_at_pace(
    short_ms: int, short_units: int, target_units: int, room_ms: int, max_rate: float
) -> bool:
    """Would the full wording fit the line's room, spoken at the pace its short wording was
    measured at (at most `max_rate` faster)? A prediction at the average rate can be far off:
    the drama's "Hôm nay thiếu gia chưa bú no." was planned 2234 ms and spoke in 1580."""
    if target_units <= short_units:
        return False
    return short_ms * target_units / max(1, short_units) <= room_ms * max_rate


def _restores(variant: str, name: str, flags: list[str], variant_room: bool) -> bool:
    """Does a full wording, measured after its line's short one, restore the meaning within
    the line's room? Then it may end farther from the slot's length than the short one."""
    return variant_room and variant == "short" and name == "target" and "overflow" not in flags


def _rooms(units: list[Unit], t, media_end_ms: int) -> dict[str, int]:
    """Each line's room (timing.room_ms) between the neighbours dub_unit places it between."""
    out: dict[str, int] = {}
    last = len(units) - 1
    for i, u in enumerate(units):
        gb = u.start_ms - units[i - 1].end_ms if i else u.start_ms
        ga = units[i + 1].start_ms - u.end_ms if i < last else media_end_ms - u.end_ms
        out[u.id] = room_ms(u.slot_ms, gb, ga, t, edge_before=i == 0, edge_after=i == last)
    return out


def _farther(new_ms: int, cur_ms: int, slot_ms: int) -> bool:
    """Is a take of `new_ms` farther from its slot's length than one of `cur_ms`, by more than
    the eye sees? Then a fuller wording does not replace a take heard right."""
    return abs(new_ms - slot_ms) > abs(cur_ms - slot_ms) + SYNC_TOL_MS


def _worse_rewrite(before: qa_ops.QaResult | None, after: qa_ops.QaResult | None) -> bool:
    """A rewrite's take is worse when the back-check heard the take it replaces right and
    does not hear the rewrite right: a fast line that is heard beats a fitting one that is not."""
    return before is not None and after is not None and before.passed and not after.passed


def _prefer_take(
    new: qa_ops.QaResult | None,
    new_rate: float,
    cur: qa_ops.QaResult | None,
    cur_rate: float,
    max_rate: float,
    fuller: bool,
) -> bool:
    """Is another wording's take better than the current one? It must fit (no faster than the
    timing allows, or than the current one); then a take heard right beats one that is not,
    the fuller wording wins between two good ones, the higher QA score between two bad ones."""
    if new_rate > max(max_rate, cur_rate):
        return False
    if new is None or cur is None:  # no QA gate: the fuller line when it fits
        return fuller
    if new.passed != cur.passed:
        return new.passed
    return fuller if new.passed else new.score > cur.score


async def _await_shared(task: asyncio.Task) -> Any:
    """Await a task several waiters share. asyncio cancels the task a cancelled waiter awaits:
    a voicing ahead cancelled because its line was translated again (M19) cancelled the
    self-references every line waits for, and the job failed (an eval case, 2026-12-03)."""
    return await asyncio.shield(task)


# M19: candidates checked at once beyond those a ranked pick still needs (see _self_refs). On
# the drama's 952 candidates (self_refs.json): back-checks ~310 / ~420 / ~479 / 697 and the
# deepest walk 7 / 3 / 2 / 1 rounds with 0 / 2 / 3 / all spare; the voicing waits meanwhile.
WALK_SPARE = 3

DIAR_STEP = 0.1
DIAR_FLOOR = 0.7
DIAR_FINER_MIN_SHARE = 0.03


def _unsure_units(units: list[Unit], spans: list[tuple[int, int]]) -> set[str]:
    """Units holding most of a line whose speaker the attribution only guessed."""
    out = set()
    for s0, e0 in spans:
        for u in units:
            ov = min(u.end_ms, e0) - max(u.start_ms, s0)
            if ov > 0.5 * max(1, e0 - s0):
                out.add(u.id)
    return out


def _without_subtitle(
    kept: list[str], units: list[Unit], cues: list[HardsubCue], hardsub_stats: dict[str, Any]
) -> set[str]:
    """Lines kept in the original audio that the burned-in subtitles leave out: the dub gives
    them no subtitle either. Whisper heard "by bwd6" in a gap of the 38-minute drama; kept as
    background, it still showed its translation, "bi bi đê bê", for a second."""
    if not hardsub_stats:
        return set()
    return set(kept) & set(hardsub_ops.uncaptioned(units, cues, hardsub_stats["hardsub_coverage"]))


def _not_dialogue(
    units: list[Unit],
    cues: list[HardsubCue],
    hardsub_stats: dict[str, Any],
    speaker_stats: dict[str, Any],
) -> list[str]:
    """Lines kept in the original audio: songs, and voices that are not part of the speech.

    With lines attributed (text.speakers): a song is never dubbed; a background voice (a
    crowd, a TV) is not when no subtitle carries it; a person's line always is, subtitled or
    not ("没谁啊", an answer the subtitles left out, had stayed in Chinese). Without it: a line
    with no subtitle over it, when the subtitles carry the dialogue elsewhere.
    """
    uncaptioned: set[str] = set()
    if hardsub_stats:
        uncaptioned = set(hardsub_ops.uncaptioned(units, cues, hardsub_stats["hardsub_coverage"]))
    if not speaker_stats.get("applied"):
        return [u.id for u in units if u.id in uncaptioned]
    kinds = speaker_stats.get("kinds", {})
    return [
        u.id
        for u in units
        if kinds.get(u.speaker) == "singing"
        or (kinds.get(u.speaker) == "background" and u.id in uncaptioned)
    ]


def _turn_spans(turns: list[Turn], per_speaker: int = 5) -> tuple[list[tuple[int, int]], list[str]]:
    """The longest turns of each diarizer speaker (1.5-15 s), for the voice hints."""
    by: dict[str, list[Turn]] = {}
    for t in turns:
        if 1500 <= t.end_ms - t.start_ms <= 15000:
            by.setdefault(t.speaker, []).append(t)
    spans, speakers = [], []
    for spk, ts in sorted(by.items()):
        for t in sorted(ts, key=lambda x: x.start_ms - x.end_ms)[:per_speaker]:
            spans.append((t.start_ms, t.end_ms))
            speakers.append(spk)
    return spans, speakers


async def _nonverbal_events(
    cx: Ctx,
    cfg: Config,
    regions: list[tuple[int, int]],
    units: list[Unit],
    cues: list[HardsubCue],
    vocals_key: str,
    vocals16_key: str,
    src_lang: str,
    src_lp,
    log: Callable[[str], None],
    kept: list[tuple[int, int]] | None = None,
) -> tuple[list[Placement], dict[str, Any]]:
    """Laughter, cries, screams between the lines, kept in the original audio (see
    dub.ops.nonverbal): vocal sound where no line and no subtitle is, in which the source ASR
    hears no words (or only laughter and cries). A gap with words is dropped: it would leak the
    source language."""
    m = cfg.dub.mix
    busy = [(u.start_ms, u.end_ms) for u in units] + [(c.start_ms, c.end_ms) for c in cues]
    busy += kept or []  # lines kept original already cover their sound
    found = nonverbal_ops.gaps(regions, busy, pad_ms=m.nonverbal_pad_ms,
                               min_ms=m.nonverbal_min_ms)  # fmt: skip

    async def judge(span: tuple[int, int]) -> Placement | None:
        a, b = span
        clip: AudioRes = await cx.local(
            "audio.cut", media_ops.cut, CutReq(audio_key=vocals16_key, start_ms=a, end_ms=b),
            AudioRes, subject=f"nv{a:07d}",
        )  # fmt: skip
        try:
            heard: WordTimeline = await cx.call(
                "asr.transcribe", TranscribeReq(audio_key=clip.audio_key, lang=src_lang),
                subject=f"nv{a:07d}",
            )  # fmt: skip
        except (RoutingError, ProviderError) as e:
            log(f"      non-verbal sound at {a / 1000:.1f}s not checked: {str(e)[:120]}")
            return None
        text = join_words(heard.words, src_lp.joiner)
        if not nonverbal_ops.wordless(text, src_lp.is_interjection):
            return None
        orig: AudioRes = await cx.local(
            "audio.cut", media_ops.cut, CutReq(audio_key=vocals_key, start_ms=a, end_ms=b),
            AudioRes, subject=f"nv{a:07d}",
        )  # fmt: skip
        return Placement(
            unit_id=f"nv{a:07d}", speaker="-", slot_start_ms=a, slot_end_ms=b, start_ms=a,
            end_ms=a + orig.dur_ms, natural_ms=orig.dur_ms, clip_ms=orig.dur_ms, rate=1.0,
            variant="original", text=text, flags=["original", "nonverbal"],
            audio_key=orig.audio_key,
        )  # fmt: skip

    judged = await asyncio.gather(*(judge(s) for s in found))
    kept = [p for p in judged if p is not None]
    kept_s = sum(p.end_ms - p.start_ms for p in kept) / 1000
    if found:
        log(f"      non-verbal sounds kept: {len(kept)} of {len(found)} vocal gaps "
            f"({kept_s:.1f} s); {len(found) - len(kept)} held words and stay out")  # fmt: skip
    return kept, {"nonverbal_kept": len(kept), "nonverbal_kept_s": round(kept_s, 1),
                  "nonverbal_dropped": len(found) - len(kept)}  # fmt: skip


async def _speaker_voices(
    cx: Ctx, diar: Diarization, vocals16_key: str, log: Callable[[str], None]
) -> list[SpeakerVoice]:
    """Each diarizer voice's gender and age (hints for text.speakers)."""
    spans, span_speakers = _turn_spans(diar.turns)
    if not spans:
        return []
    try:
        prof: VoiceProfiles = await cx.call(
            "audio.voice_profile",
            VoiceProfileReq(audio_key=vocals16_key, spans=spans, speakers=span_speakers),
        )
        return prof.voices
    except (RoutingError, ProviderError) as e:
        log(f"      voice hints for the speakers skipped: {str(e)[:200]}")
        return []


async def _speaker_readings(
    cx: Ctx, lines: list[SpeakerLine], voices: list[SpeakerVoice], src_lang: str,
    log: Callable[[str], None],
) -> list[Attribution]:  # fmt: skip
    """speakers.votes readings of the lines by text.speakers, at once (those that answered)."""
    cast_first = _cast_first(cx, len(lines))
    cast_window = (cx.cfg.dub.speakers.cast_window_lines or None) if cast_first else None

    async def reading(k: int) -> Attribution | None:
        try:
            return await cx.call(
                "text.speakers",
                SpeakersReq(lang=src_lang, lines=lines, voices=voices, sample=k,
                            cast_first=cast_first, cast_window=cast_window),
            )  # fmt: skip
        except (RoutingError, ProviderError) as e:
            log(f"      who says each line: reading {k + 1} failed ({str(e)[:200]})")
            return None

    n = max(1, cx.cfg.dub.speakers.votes)
    got = [a for a in await asyncio.gather(*(reading(k) for k in range(n))) if a is not None]
    return [a for a in got if len(a.speaker) == len(lines)]


@dataclasses.dataclass
class EarlyReadings:
    """text.speakers on the lines of the subtitles alone (no words yet), see _early_readings."""

    cues: list[HardsubCue]  # the subtitle cues the lines were made of
    groups: list[int | None]  # each line's cue group (speaker_ops.lines_with_groups)
    readings: list[Attribution]


async def _early_readings(
    cx: Ctx, diar: Diarization, cues_now: list[HardsubCue], cues_task: asyncio.Task | None,
    src_lang: str, joiner: str, vocals16_key: str, log: Callable[[str], None],
) -> EarlyReadings | None:  # fmt: skip
    """M19: who says each line, read while the turns are still being transcribed. With
    burned-in subtitles the lines of the dialogue are the subtitle cues: their text is the
    subtitles' and their voice the diarizer's, so the readings need no transcript. Only the
    times differ from the lines read after the transcription (the cue's instead of its words'),
    and the lines no subtitle holds are missing: those take the character their voice carries
    (dub.ops.speakers.carry_over). On the 38-minute drama the readings took 43 s after the
    87 s of the turns' transcription."""
    cues = cues_now or (await _await_shared(cues_task) if cues_task is not None else None)
    cues = hardsub_ops.subtitle_cues(cues) if cues else []
    if not cues:
        return None
    try:
        cx.router.route("text.speakers", dict(cx.facts))
    except RoutingError:
        return None
    voices = await _speaker_voices(cx, diar, vocals16_key, log)
    lines, groups = speaker_ops.lines_with_groups([], diar.turns, cues, joiner)
    if len(lines) < 2:
        return None
    got = await _speaker_readings(cx, lines, voices, src_lang, log)
    return EarlyReadings(cues=cues, groups=groups, readings=got) if got else None


async def _carried_readings(
    cx: Ctx, early: EarlyReadings, groups: list[int | None], lines: list[SpeakerLine],
    voices: list[SpeakerVoice], src_lang: str, log: Callable[[str], None],
) -> tuple[Attribution, float, int]:  # fmt: skip
    """The early readings given to the lines made with the words: voted on the lines of the
    subtitles, then one reading of the lines no subtitle holds, each shown with the lines
    around it and their speakers (text.speakers with `given`). On the 38-minute drama those
    were 55 of 791 lines, mostly 嗯/好/耶: by their voice alone they went to a character the
    readings made of the background sounds (A/B against reading every line: B-cubed 0.905).
    Returns the attribution, the readings' agreement and how many lines were read after."""
    at = {g: i for i, g in enumerate(early.groups) if g is not None}
    cap = [i for i, g in enumerate(groups) if g is not None and g in at]
    sub = [
        Attribution(characters=a.characters, speaker=[a.speaker[at[groups[i]]] for i in cap],
                    sure=[a.sure[at[groups[i]]] for i in cap])
        for a in early.readings
    ]  # fmt: skip
    voted, agreement = speaker_ops.vote(sub)
    given = [""] * len(lines)
    sure = [False] * len(lines)
    for k, i in enumerate(cap):
        given[i], sure[i] = voted.speaker[k], voted.sure[k]
    todo = [i for i, g in enumerate(given) if not g]
    chars = list(voted.characters)
    if todo:
        try:
            fill: Attribution = await cx.call(
                "text.speakers",
                SpeakersReq(lang=src_lang, lines=lines, voices=voices, given=given, known=chars),
            )
            have = {c.id for c in chars}
            chars += [c for c in fill.characters if c.id not in have]
            for i in todo:
                given[i], sure[i] = fill.speaker[i], fill.sure[i]
        except (RoutingError, ProviderError) as e:
            log(f"      who says each line: the lines no subtitle holds go by their voice "
                f"({str(e)[:160]})")  # fmt: skip
            by_voice = speaker_ops.carry_over(
                Attribution(characters=chars, speaker=[given[i] for i in cap],
                            sure=[sure[i] for i in cap]),
                [groups[i] for i in cap], groups, lines,
            )  # fmt: skip
            for i in todo:
                given[i] = by_voice.speaker[i]
    used = set(given)
    return (
        Attribution(characters=[c for c in chars if c.id in used] or chars, speaker=given,
                    sure=sure),
        agreement,
        len(todo),
    )  # fmt: skip


async def _attribute_speakers(
    cx: Ctx,
    diar: Diarization,
    words: list[Word],
    cues: list[HardsubCue] | None,
    src_lang: str,
    joiner: str,
    vocals16_key: str,
    log: Callable[[str], None],
    early: EarlyReadings | None = None,
) -> tuple[Diarization, dict[str, Any]]:
    """`text.speakers` on the lines of the dialogue, fused with the diarizer's voices
    (dub.ops.speakers). Returns the diarization to segment with, and stats for the report.
    `early`: readings made from the subtitles before the transcript was there (the same
    `cues`), given to these lines instead of reading them again."""
    try:
        cx.router.route("text.speakers", dict(cx.facts))
    except RoutingError:
        return diar, {}
    voices = await _speaker_voices(cx, diar, vocals16_key, log)
    lines, groups = speaker_ops.lines_with_groups(words, diar.turns, cues, joiner)
    if len(lines) < 2:
        return diar, {}
    filled = 0
    if early is not None:
        attr, agreement, filled = await _carried_readings(
            cx, early, groups, lines, voices, src_lang, log
        )
        got = early.readings
    else:
        got = await _speaker_readings(cx, lines, voices, src_lang, log)
    if not got:
        # Not silent: on the drama the voices alone catch 4-24% of the speaker changes
        log(
            "      WARNING: who says each line could not be read; the speakers come from the "
            "voices alone, which merge similar voices (check them on the review page)"
        )
        return diar, {"failed": True}
    if early is None:
        attr, agreement = speaker_ops.vote(got)
    turns, stats = speaker_ops.fuse(lines, attr, voices)
    stats["readings"] = len(got)
    stats["agreement"] = round(agreement, 3)
    if early is not None:
        stats["early"] = True
        stats["lines_read_after"] = filled
    # each line and who says it (analysis, A/Bs of the readings): job_dir/speakers.json
    stats["attribution"] = {"lines": [ln.model_dump() for ln in lines], "speaker": attr.speaker,
                            "sure": attr.sure}  # fmt: skip
    if turns is None:
        n_bad, n = stats.get("gender_conflicts", 0), stats["lines"]
        log(f"      who says each line: not used ({stats.get('rejected')}: "
            f"{n_bad} of {n} lines would change gender)")  # fmt: skip
        return diar, stats
    people = ", ".join(f"{k} {v}" for k, v in stats["names"].items())
    log(f"      who says each line: {stats['characters']} people in {stats['lines']} lines, "
        f"{stats['moved']} lines moved off the voice clusters ({people}); "
        f"{len(got)} readings agree on {agreement:.0%} of the lines")  # fmt: skip
    if early is not None:
        log(f"      (read from the subtitles while the turns were transcribed; the {filled} "
            f"lines no subtitle holds read afterwards)")  # fmt: skip
    speakers = sorted({t.speaker for t in turns}, key=lambda s: int(s[1:]))
    return Diarization(turns=turns, speakers=speakers), {**stats, "applied": True}


CAST_PROMPT = "text.speakers+parallel_windows_speakers"  # the cast-first prompt (claude_cli)


def _cast_first(cx: Ctx, n_lines: int) -> str | None:
    """The cast prompt's hash when `speakers.parallel_windows` is on and the script is longer
    than one window of the speakers' engine (M19, the 38-minute drama's 791 lines: the windows
    at once took 81 s instead of 176 s, and the attribution moved by what one reading moves
    from the next, B-cubed 0.975); None otherwise, so a short video keeps its call keys."""
    if not cx.cfg.dub.speakers.parallel_windows:
        return None
    try:
        m = cx.cfg.providers[cx.router.route("text.speakers", dict(cx.facts)).chain[0]]
    except Exception:  # noqa: BLE001 - no engine: the call itself reports it
        return None
    prompt = m.prompt_files.get(CAST_PROMPT)
    window = int(cx.params_for(m, "text.speakers").get("window_lines", 0) or 0)
    if not prompt or not window or n_lines <= window:
        return None
    return cx.prompt_hash(prompt)


def _finer_diarization(cx: Ctx, sheet: ContextSheet, spec: JobSpec) -> float | None:
    """The next, finer clustering threshold when the cast sheet says one speaker id holds
    several people; None when there is nothing to do (or no finer step left)."""
    if spec.speakers_hint or spec.transcript_key:
        return None
    if not any(s.characters > 1 and not s.locked for s in sheet.cast.speakers):
        return None
    try:
        pid = cx.router.route("audio.diarize", dict(cx.facts)).chain[0]
    except Exception:  # noqa: BLE001 - no diarizer: nothing to refine
        return None
    if pid != "ecapa_cluster":
        return None
    cur = float(cx.params_for(cx.cfg.providers[pid], "audio.diarize").get("threshold", 0.85))
    nxt = round(cur - DIAR_STEP, 2)
    return nxt if nxt >= DIAR_FLOOR - 1e-9 else None


_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


def _foreign_script(tgt_lang: str) -> re.Pattern | None:
    """Characters that never belong in a line of this target language (CJK in vi, en...)."""
    return None if base_lang(tgt_lang) in ("zh", "ja", "ko") else _CJK


async def _retranscribe_refs(
    cx: Ctx,
    refs: RefBank,
    lang: str,
    joiner: str,
    log: Callable[[str], None],
    keep_alternates: bool = True,
) -> RefBank:
    """Each reference's transcript, from the cut clip itself (M8), and the cleanest clip.

    OmniVoice is primed with the reference audio *and* its text; when they disagree (a unit's
    text for a clip whose edges moved, or several lines joined) the clone can speak part of
    the reference text, in the source language, inside the dub. The source ASR hears the
    clip again; an empty result keeps the old text.

    A clip the ASR hears far from its line's text holds something else too: a laugh, another
    voice, the edge of the next line. Every take of the master's lines of a zh drama began
    with two extra syllables ("sát nhến") from a reference clip with laughter (CER 0.31 between
    clip and line). So, of a speaker's candidate clips in rank order, the first heard within
    REF_TEXT_OK of its line is used, else the one heard closest."""

    async def one(ref: VoiceRef) -> VoiceRef:
        clip16: AudioRes = await cx.local(
            "audio.to_mono16k", media_ops.to_mono16k, AudioReq(audio_key=ref.audio_key),
            AudioRes, subject=f"ref-{ref.speaker}",
        )  # fmt: skip
        try:
            heard: WordTimeline = await cx.call(
                "asr.transcribe",
                TranscribeReq(audio_key=clip16.audio_key, lang=lang),
                subject=f"ref-{ref.speaker}",
            )
        except (RoutingError, ProviderError) as e:
            log(f"      reference of {ref.speaker}: transcript kept ({str(e)[:120]})")
            return ref
        text = join_words(heard.words, joiner).strip()
        return ref.model_copy(update={"text": text}) if text else ref

    olds = [*refs.refs, *refs.alternates]
    news = list(await asyncio.gather(*(one(r) for r in olds)))
    by: dict[str, list[tuple[float, VoiceRef]]] = {}
    for old, new in zip(olds, news, strict=True):  # refs first: rank order per speaker
        by.setdefault(new.speaker, []).append((cer(old.text, new.text), new))
    chosen: list[VoiceRef] = []
    rest: list[VoiceRef] = []
    for r in refs.refs:
        cands = by[r.speaker]
        ok = [i for i, (e, _) in enumerate(cands) if e <= REF_TEXT_OK]
        k = ok[0] if ok else min(range(len(cands)), key=lambda i: cands[i][0])
        err, best = cands[k]
        chosen.append(best)
        rest += [c for i, (_, c) in enumerate(cands) if i != k]
        if k or err > 0:
            which = f"clip {k + 1} of {len(cands)}" if len(cands) > 1 else "the clip"
            log(f"      reference of {r.speaker}: {which}, heard as its line within CER "
                f"{err:.2f}; its transcript is what the ASR heard")  # fmt: skip
    return RefBank(refs=chosen, alternates=rest if keep_alternates else [], styles=refs.styles)


async def _clean_styles(cx: Ctx, refs: RefBank, lang: str, joiner: str) -> list[VoiceRef]:
    """The clips of the delivery pool whose transcript is what they say (M8's rule for the
    reference: a clip heard far from its line holds a laugh or another voice, and the clone
    speaks it), with the transcript the ASR heard."""

    async def one(ref: VoiceRef) -> VoiceRef | None:
        clip16: AudioRes = await cx.local(
            "audio.to_mono16k", media_ops.to_mono16k, AudioReq(audio_key=ref.audio_key),
            AudioRes, subject=f"ref-{ref.speaker}",
        )  # fmt: skip
        try:
            heard: WordTimeline = await cx.call(
                "asr.transcribe", TranscribeReq(audio_key=clip16.audio_key, lang=lang),
                subject=f"ref-{ref.speaker}",
            )  # fmt: skip
        except (RoutingError, ProviderError):
            return None
        text = join_words(heard.words, joiner).strip()
        if not text or cer(ref.text, text) > REF_TEXT_OK:
            return None
        return ref.model_copy(update={"text": text})

    kept = await asyncio.gather(*(one(r) for r in refs.styles))
    return [r for r in kept if r is not None]


def _line_refs(
    units: list[Unit],
    refs: RefBank,
    styles: list[VoiceRef],
    prosody: dict[str, list[float]],
    emotion: dict[str, list[float]],
    style_by: str,
    margin: float,
    margin_rel: float,
) -> dict[str, VoiceRef]:
    """Unit id -> the clip to voice it from, for the lines whose delivery a pool clip is
    closer to than the speaker's usual reference.

    `style_by`:
    - "prosody": pitch, range, level and voicing in z units (dub.ops.prosody.pick, margin);
    - "emotion": cosine distance of the centred emotion2vec embeddings (M13);
    - "both": the mean of the two, each divided by its median over the speaker's
      (line, clip) pairs.
    In "emotion" and "both" a clip replaces the usual reference when it scores lower by
    `margin_rel` (median units)."""
    out: dict[str, VoiceRef] = {}
    need_p = style_by in ("prosody", "both")
    need_e = style_by in ("emotion", "both")
    by_speaker: dict[str, list[VoiceRef]] = {}
    for s in styles:
        if (not need_p or s.unit_id in prosody) and (not need_e or s.unit_id in emotion):
            by_speaker.setdefault(s.speaker, []).append(s)
    for spk, pool in by_speaker.items():
        default = refs.for_speaker(spk)
        if default is None:
            continue
        own = [prosody[u.id] for u in units if u.speaker == spk and u.id in prosody]
        if len(own) < 3:
            continue
        mean, sd = prosody_ops.norms(own)
        clips = [(s.audio_key, s.unit_id) for s in pool if s.unit_id]
        if default.unit_id and default.audio_key not in {k for k, _ in clips}:
            clips.append((default.audio_key, default.unit_id))
        by_key = {s.audio_key: s for s in pool}
        mine = [u for u in units if u.speaker == spk]
        if style_by == "prosody":
            cands = [(k, prosody[uid]) for k, uid in clips if uid in prosody]
            for u in mine:
                key = prosody_ops.pick(prosody.get(u.id), cands, default.audio_key, mean, sd,
                                       margin)  # fmt: skip
                if key != default.audio_key and key in by_key:
                    out[u.id] = by_key[key]
            continue

        def d_pros(uid: str, cid: str, sd: list[float] = sd) -> float | None:
            if uid in prosody and cid in prosody:
                return prosody_ops.distance(prosody[uid], prosody[cid], sd)
            return None

        def d_emo(uid: str, cid: str) -> float | None:
            if uid in emotion and cid in emotion:
                return 1.0 - emotion_ops.cos(emotion[uid], emotion[cid])
            return None

        def median(vals: list[float]) -> float:
            vals = sorted(v for v in vals if v > 0)
            return vals[len(vals) // 2] if vals else 1.0

        pairs = [(u.id, cid) for u in mine for _, cid in clips]
        med_p = median([d for a, b in pairs if (d := d_pros(a, b)) is not None])
        med_e = median([d for a, b in pairs if (d := d_emo(a, b)) is not None])
        for u in mine:
            scores: dict[str, float] = {}
            for key, cid in clips:
                e = d_emo(u.id, cid)
                p = d_pros(u.id, cid)
                if e is None or (style_by == "both" and p is None):
                    continue
                scores[key] = e / med_e if style_by == "emotion" else (e / med_e + p / med_p) / 2
            key = emotion_ops.choose(scores, default.audio_key, margin_rel)
            if key != default.audio_key and key in by_key:
                out[u.id] = by_key[key]
    return out


async def _emotion_agreement(
    cx: Ctx,
    placements: list[Placement],
    source: dict[str, tuple[list[float], list[float]]],
    labels: list[str],
    log: Callable[[str], None],
    dub_scores: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Does the dub's emotion follow the source's, line by line (dub.ops.emotion)?
    `dub_scores` receives each dubbed line's class probabilities (emotion.json)."""
    dubbed = [p for p in placements if p.variant != "original" and p.unit_id in source]
    if len(dubbed) < 3:
        return {}
    try:
        res: Emotions = await cx.call(
            "audio.emotion", EmotionReq(items=[(p.audio_key, 0, 0) for p in dubbed])
        )
    except (RoutingError, ProviderError) as e:
        log(f"      emotion of the dub not measured: {str(e)[:160]}")
        return {}
    rows = [
        (p.unit_id, p.speaker, source[p.unit_id][0], v, source[p.unit_id][1], sc)
        for p, v, sc in zip(dubbed, res.vectors, res.scores, strict=True)
        if v
    ]
    if dub_scores is not None:
        dub_scores.update({r[0]: r[5] for r in rows})
    return emotion_ops.agreement(rows, labels or res.labels)


async def _prosody_agreement(
    cx: Ctx, placements: list[Placement], source: dict[str, list[float]]
) -> dict[str, Any]:
    """How closely the dubbed lines follow the source's delivery (dub.ops.prosody)."""
    dubbed = [p for p in placements if p.variant != "original" and p.unit_id in source]
    if len(dubbed) < 3:
        return {}
    res = await asyncio.gather(*(
        cx.local("audio.prosody", prosody_ops.spans, ProsodyReq(audio_key=p.audio_key),
                 ProsodyRes, subject=p.unit_id)
        for p in dubbed
    ))  # fmt: skip
    rows = [
        (p.speaker, source[p.unit_id], r.features[0])
        for p, r in zip(dubbed, res, strict=True)
        if r.features and r.features[0]
    ]
    return prosody_ops.agreement(rows)


@dataclass
class Audition:
    speaker: str
    chosen: int  # index of the kept clip among the candidates (0 = the most typical one)
    sims: list[float | None]  # per candidate: mean similarity of its takes to the speaker
    cers: list[float | None]  # per candidate: mean back-check CER of its takes
    pad_ms: int  # silence added to every request for this voice (exact engines)


async def _audition_voices(
    cx: Ctx, refs: RefBank, lp: Langpack, lang: str, slack: float
) -> tuple[RefBank, dict[str, int], list[Audition]]:
    """Before voicing: which reference clip each speaker clones best, and how much silence an
    exact-duration TTS adds inside the length we ask for.

    Silence: OmniVoice fills the requested duration with speech plus some silence, mostly at
    the start; after trimming, the speech is squeezed (on a 60-minute speech: 90% of the
    requested length at p50, 76% for lines under 2 s, ~340 ms lead silence). The median
    silence trimmed off the kept clip's test takes is added to every later request for it.

    Audition: every candidate clip (the reference and RefBank.alternates) says the langpack's
    two calibration sentences; each take is back-checked (ASR) and embedded. Among the
    candidates whose takes are intelligible (mean CER within `slack` of the best), the one
    whose takes come out closest to the speaker's centroid is kept. Cached like any call, so
    runs stay reproducible.
    """
    if not lp.calibration:
        return refs, {}, []
    try:
        pid = cx.router.route("tts.synthesize", dict(cx.facts)).chain[0]
    except Exception:  # noqa: BLE001 - no TTS: nothing to audition
        return refs, {}, []
    exact = cx.cfg.providers[pid].caps.duration_control == "exact"
    cands: dict[str, list[VoiceRef]] = {}
    for r in [*refs.refs, *refs.alternates]:
        if r.audio_key:
            cands.setdefault(r.speaker, []).append(r)
    if not exact and all(len(c) < 2 for c in cands.values()):
        return refs, {}, []
    sentences = lp.calibration[:2]

    async def take(ref: VoiceRef, k: int, text: str, judge: bool):
        subject = f"calibration-{k}"
        pred = predict_ms(text, lp.speech_unit, lp.units_per_s)
        req = SynthReq(
            unit_id=f"calibration-{ref.speaker}-{k}", text=text, lang=lang, speaker=ref.speaker,
            seed=0, voice_key=ref.audio_key, voice_text=ref.text,
            target_ms=pred if exact else None,
        )  # fmt: skip
        synth: SynthRes = await cx.call("tts.synthesize", req, subject=subject)
        tr: TrimRes = await cx.local(
            "audio.trim", media_ops.trim, TrimReq(audio_key=synth.audio_key), TrimRes,
            subject=subject,
        )  # fmt: skip
        sim = err = None
        if judge:
            clip16: AudioRes = await cx.local(
                "audio.to_mono16k", media_ops.to_mono16k, AudioReq(audio_key=tr.audio_key),
                AudioRes, subject=subject,
            )  # fmt: skip
            try:
                chk = await _back_check(
                    cx, TranscribeReq(audio_key=clip16.audio_key, lang=lang, expected_text=text),
                    subject, lambda tl: cer(text, join_words(tl.words, lp.joiner))
                    > cx.cfg.dub.qa.cer_max,
                )  # fmt: skip
                err = cer(text, join_words(chk.words, lp.joiner))
            except (RoutingError, ProviderError):
                pass
            if ref.centroid:
                try:
                    e: Embeddings = await cx.call(
                        "audio.embed", EmbedReq(audio_key=clip16.audio_key), subject=subject
                    )
                    sim = refs_ops.cos_sim(e.vectors[0], ref.centroid)
                except (RoutingError, ProviderError):
                    pass
        return tr.lead_ms + tr.tail_ms, sim, err

    def mean(xs: list) -> float | None:
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    async def one(spk: str, rs: list[VoiceRef]) -> tuple[VoiceRef, Audition]:
        judge = len(rs) > 1
        out = await asyncio.gather(
            *(take(r, k, t, judge) for r in rs for k, t in enumerate(sentences))
        )
        n = len(sentences)
        rows = [out[i * n : (i + 1) * n] for i in range(len(rs))]
        sims = [mean([x[1] for x in row]) for row in rows]
        cers = [mean([x[2] for x in row]) for row in rows]
        chosen = 0
        if judge and any(x is not None for x in sims):
            known = [c for c in cers if c is not None]
            ok = [
                i for i, c in enumerate(cers) if not known or c is None or c <= min(known) + slack
            ]
            chosen = max(ok, key=lambda i: (sims[i] if sims[i] is not None else -1.0, -i))
        pad = min(CALIB_MAX_PAD_MS, int(statistics.median(x[0] for x in rows[chosen])))
        return rs[chosen], Audition(spk, chosen, sims, cers, pad if exact else 0)

    picked = await asyncio.gather(*(one(s, rs) for s, rs in cands.items()))
    kept = {ref.speaker: ref for ref, _ in picked}
    new_refs = [kept.get(r.speaker, r) for r in refs.refs]
    used = {r.audio_key for r in new_refs}
    others = [r for r in [*refs.refs, *refs.alternates] if r.audio_key not in used]
    pads = {a.speaker: a.pad_ms for _, a in picked} if exact else {}
    return (
        RefBank(refs=new_refs, alternates=others, styles=refs.styles),
        pads,
        [a for _, a in picked],
    )


SELF_REF_SEED = 11


@dataclass
class SelfRefs:
    by_key: dict[str, VoiceRef]  # clip key -> the reference to voice from instead
    rows: list[dict[str, Any]]  # per clip: the candidates, what failed, what was used
    # (clip key, emotion) -> the clip saying sentences of that emotion (M16)
    by_emotion: dict[tuple[str, str], VoiceRef] = field(default_factory=dict)


async def _self_refs(
    cx: Ctx,
    refs: RefBank,
    clips: list[VoiceRef],
    lp: Langpack,
    lang: str,
    lid: bool,
    genders: dict[str, str] | asyncio.Future,
    log: Callable[[str], None],
    clip_emotion: dict[str, str] | None = None,
    emotion_labels: list[str] | None = None,
    line_needs: dict[str, set[str]] | None = None,
) -> SelfRefs:
    """A reference in the target language for each clip a line is voiced from (the speakers'
    references first, then the delivery clips of M12), in the actor's own cloned voice
    (dub.ops.self_ref, docs/accent-references.md): the langpack's `self_ref` sentences voiced
    from the clip, checked (language, CER, closest speaker, gender as cast), the best joined.
    With voice.self_ref_rounds N, a clip's sentences of each group (the neutral ones, each
    emotion's) are voiced N at a time, and no more once self_ref_keep of the group pass.

    When no sentence passes, a speaker's clip is used as it is (its shortest clean clip
    instead, on the drama: S10 heard closest to itself on 12% of its lines, 56% before) and a
    delivery clip as what its speaker's reference became. Only for engines whose clone copies
    the reference's language (caps.ref_accent)."""
    none = SelfRefs({}, [])
    try:
        pid = cx.router.route("tts.synthesize", dict(cx.facts)).chain[0]
    except Exception:  # noqa: BLE001 - no TTS: nothing to voice from
        return none
    m = cx.cfg.providers[pid]
    if not (m.caps.ref_accent and lp.self_ref and clips):
        return none
    exact = m.caps.duration_control == "exact"
    vc = cx.cfg.dub.voice
    cents = {r.speaker: r.centroid for r in refs.refs if r.centroid}
    tgt = base_lang(lang)
    c16s: dict[tuple[int, int], AudioRes] = {}

    # M19 (voice.self_ref_ranked): the back-check and the language pass only for the candidates
    # the picks rank first, until each pick is decided (see `walk`); the others are voiced,
    # embedded and classified as before
    ranked = vc.self_ref_ranked and vc.self_ref_cascade and not vc.self_ref_rounds
    rest_of: dict[tuple[int, int], Callable[[], Awaitable[None]]] = {}

    async def candidate(ref: VoiceRef, j: int, k: int, text: str) -> selfref_ops.Candidate:
        subject = f"self-ref-{ref.speaker}"
        req = SynthReq(
            unit_id=f"self-ref-{ref.speaker}-{k}", text=unicodedata.normalize("NFC", text),
            lang=lang, speaker=ref.speaker, seed=SELF_REF_SEED, voice_key=ref.audio_key,
            voice_text=unicodedata.normalize("NFC", ref.text) if ref.text else None,
            target_ms=predict_ms(text, lp.speech_unit, lp.units_per_s) if exact else None,
        )  # fmt: skip
        synth: SynthRes = await cx.call("tts.synthesize", req, subject=subject)
        tr: TrimRes = await cx.local(
            "audio.trim", media_ops.trim, TrimReq(audio_key=synth.audio_key, text=text),
            TrimRes, subject=subject,
        )  # fmt: skip
        c16: AudioRes = await cx.local(
            "audio.to_mono16k", media_ops.to_mono16k, AudioReq(audio_key=tr.audio_key),
            AudioRes, subject=subject,
        )  # fmt: skip

        async def heard() -> WordTimeline:
            def fails(tl: WordTimeline) -> bool:  # the words check of selfref_ops.check
                words = qa_ops.plausible(tl.words, c16.dur_ms, text, lp.speech_unit, lp.joiner)
                return cer(text, join_words(words, lp.joiner), tgt) > vc.self_ref_cer_max

            return await _back_check(
                cx, TranscribeReq(audio_key=c16.audio_key, lang=lang, expected_text=text),
                subject, fails,
            )  # fmt: skip

        async def vec() -> list[float] | None:
            if not cents:
                return None
            e: Embeddings = await cx.call(
                "audio.embed", EmbedReq(audio_key=c16.audio_key), subject=subject
            )
            return e.vectors[0]

        async def lang_id() -> WordTimeline | None:
            if not lid:
                return None
            return await cx.call(
                "asr.transcribe",
                TranscribeReq(audio_key=c16.audio_key, lang="auto", detect_only=True),
                subject=subject,
            )

        c = selfref_ops.Candidate(text=text, audio_key=tr.audio_key, dur_ms=tr.dur_ms, cer=None)

        def speaker_of(v: list[float] | None) -> None:
            if v is not None:
                sims = {s: qa_ops.cosine(v, cv) for s, cv in cents.items()}
                c.sim = round(sims.get(ref.speaker, 0.0), 4)
                others = [x for s, x in sims.items() if s != ref.speaker]
                if others and ref.speaker in sims:
                    c.closest = max(sims, key=sims.get)
                    c.margin = round(sims[ref.speaker] - max(others), 4)

        def words_of(chk: WordTimeline) -> None:
            words = qa_ops.plausible(chk.words, c16.dur_ms, text, lp.speech_unit, lp.joiner)
            c.cer = round(min(1.0, cer(text, join_words(words, lp.joiner), tgt)), 3)

        def lang_of(li: WordTimeline | None) -> None:
            if li is not None and li.lang_probs:
                c.p_lang = round(li.lang_probs.get(tgt, 0.0), 4)

        def failed_so_far() -> bool:
            # the checks of selfref_ops.check on what is measured so far (the gender comes
            # later, for the whole round): a candidate failing one is never kept
            return bool(selfref_ops.check(c, ref.speaker, "unknown", tgt, vc.self_ref_lid_min,
                                          vc.self_ref_cer_max, vc.self_ref_margin_min))  # fmt: skip

        async def rest() -> None:
            if not failed_so_far():
                words_of(await heard())
                if not failed_so_far():
                    lang_of(await lang_id())

        if vc.self_ref_cascade:
            # M19: cheapest check first, and none after the first failure: the speaker
            # embedding (milliseconds), the back-check (an ASR decode), the language (a Whisper
            # encoder pass). On the drama 36% of the 1056 candidates failed on the speaker and
            # 79 more on the words: their back-checks and language passes were wasted GPU time.
            # Kept references are the same: only candidates passing every check are kept, and
            # those (and the ones failing on the language alone, `pick_relaxed`) are measured
            # in full.
            speaker_of(await vec())
            if ranked:
                rest_of[(j, k)] = rest  # run by `walk` if the candidate ranks high enough
            else:
                await rest()
        else:
            chk, v, li = await asyncio.gather(heard(), vec(), lang_id())
            words_of(chk)
            lang_of(li)
            speaker_of(v)
        c16s[(j, k)] = c16
        return c

    # each clip says the neutral sentences; a delivery clip in a clear emotion (M16) also says
    # that emotion's, after them (the neutral takes keep their cache keys)
    clip_emotion = clip_emotion or {}
    line_needs = line_needs or {}
    said: list[list[tuple[str, str | None]]] = []
    for r in clips:
        labs = sorted(({clip_emotion.get(r.audio_key)} | line_needs.get(r.audio_key, set()))
                      - {None})  # fmt: skip
        extra = [(t, lab) for lab in labs for t in lp.self_ref_emotion.get(lab, [])]
        said.append([(t, None) for t in lp.self_ref] + extra)
    # a clip's sentence groups, as indexes into said[j]: the neutral ones, then each emotion's
    groups: list[list[list[int]]] = []
    for s in said:
        by_lab: dict[str | None, list[int]] = {}
        for k, (_, lab) in enumerate(s):
            by_lab.setdefault(lab, []).append(k)
        groups.append(list(by_lab.values()))
    step = max(0, vc.self_ref_rounds)
    # M19 (voice.self_ref_first): the langpack's best sentences of each group first, the rest
    # only where too few of them pass
    first = max(0, vc.self_ref_first) if lp.self_ref_ordered and not step else 0
    voiced: dict[tuple[int, int], selfref_ops.Candidate] = {}
    unchecked: set[str] = set()  # checks a round could not make (logged once)

    def unchecked_once(what: str, e: Exception) -> None:
        if what not in unchecked:
            unchecked.add(what)
            log(f"      self-references: {what} ({str(e)[:120]})")

    def next_of(j: int, ks: list[int]) -> list[int]:
        """The sentences of a clip's group voiced next: all at once (self_ref_rounds 0), else
        the next `step` of them until self_ref_keep of the group pass."""
        left = [k for k in ks if (j, k) not in voiced]
        if not step:
            own = clip_emotion.get(clips[j].audio_key)
            if ranked and own and left and said[j][left[0]][1] is None:
                # M19: a clip in a clear emotion of its own falls back on its neutral sentences
                # only when none of its emotion's pass (pick_emotion, then pick): they are
                # voiced in a second round, and only then (on the drama 136 of 976 candidates)
                mine = [k for k, (_, lab) in enumerate(said[j]) if lab == own]
                if any((j, k) not in voiced for k in mine):
                    return []
                if any(not voiced[(j, k)].failed for k in mine):
                    return []
            if first and len(left) == len(ks):  # the group's first round: its best sentences
                return left[:first]
            if first and left:  # the rest, for a group short of self_ref_keep passing (the
                # ranked walk checked every candidate of such a group: none is "unranked")
                passed = sum(1 for k in ks if (j, k) in voiced and not voiced[(j, k)].failed)
                return [] if passed >= vc.self_ref_keep else left
            return left
        passed = sum(1 for k in ks if (j, k) in voiced and not voiced[(j, k)].failed)
        return [] if passed >= vc.self_ref_keep else left[:step]

    async def voice_round(order: list[tuple[int, int]]) -> None:
        """Voice these (clip, sentence) candidates and check them: emotion and gender in one
        call each for the whole round."""
        flat = await asyncio.gather(*(candidate(clips[j], j, k, said[j][k][0]) for j, k in order))
        for (j, k), c in zip(order, flat, strict=True):
            c.emotion = said[j][k][1]
            voiced[(j, k)] = c
        emo_jk = [(j, k) for j, k in order if said[j][k][1]]
        if emo_jk and emotion_labels:
            try:
                res: Emotions = await cx.call(
                    "audio.emotion",
                    EmotionReq(items=[(c16s[jk].audio_key, 0, 0) for jk in emo_jk]),
                    subject="self-ref",
                )  # fmt: skip
                labels = res.labels or emotion_labels
                for jk, sc in zip(emo_jk, res.scores, strict=True):
                    lab = said[jk[0]][jk[1]][1]
                    if sc and lab in labels:
                        voiced[jk].p_emotion = round(sc[labels.index(lab)], 4)
            except (RoutingError, ProviderError) as e:
                unchecked_once("emotion of the takes not measured", e)

        # gender: every candidate of the round in one call of the voice classifier (a span each).
        # The cast sheet's genders may still be coming (the self-references start beside the
        # script reading): this is the first step that needs them. M19: measured beside the
        # ranked walk (12.8 s on the drama, before it); a verdict waits for it.
        cast = genders if isinstance(genders, dict) else await genders

        async def gender_of() -> None:
            if not any(cast.get(r.speaker) in selfref_ops.GENDERS for r in clips):
                return
            try:
                whole: JoinRes = await cx.local(
                    "audio.join", selfref_ops.join,
                    JoinReq(audio_keys=[c16s[jk].audio_key for jk in order]), JoinRes,
                    subject="self-ref",
                )  # fmt: skip
                prof: VoiceProfiles = await cx.call(
                    "audio.voice_profile",
                    VoiceProfileReq(audio_key=whole.audio_key, spans=whole.spans,
                                    speakers=[str(i) for i in range(len(order))]),
                    subject="self-ref",
                )  # fmt: skip
                for voice in prof.voices:
                    voiced[order[int(voice.speaker)]].gender = voice.gender
            except (RoutingError, ProviderError) as e:
                unchecked_once("gender not checked", e)

        gendered = asyncio.create_task(gender_of())

        def verdict(jk: tuple[int, int]) -> list[str]:
            spk = clips[jk[0]].speaker
            return selfref_ops.check(
                voiced[jk], spk, cast.get(spk, "unknown"), tgt, vc.self_ref_lid_min,
                vc.self_ref_cer_max, vc.self_ref_margin_min,
            )  # fmt: skip

        if not ranked:
            await gendered
            for jk in order:
                voiced[jk].failed = verdict(jk)
            return
        # Each pick (selfref_ops.pick, pick_emotion; pick_relaxed only when nothing passed)
        # keeps the `self_ref_keep` passing candidates it ranks first. Checked in that order
        # until they are found, with every candidate tied with the last one kept: the same
        # picks as checking all. On the drama's 952 candidates the walk needs ~280 of the 697
        # back-checks and ~250 of the 641 language passes.
        checked: set[tuple[int, int]] = set()

        async def check_one(jk: tuple[int, int]) -> bool:
            if jk in rest_of:
                await rest_of.pop(jk)()
            await gendered
            checked.add(jk)
            voiced[jk].failed = verdict(jk)
            return not voiced[jk].failed

        checking: dict[tuple[int, int], asyncio.Task] = {}

        async def full(jk: tuple[int, int]) -> bool:
            """A candidate checked once, whichever walk asks first (a clip's walks run at once)."""
            if jk not in checking:
                checking[jk] = asyncio.create_task(check_one(jk))
            return await _await_shared(checking[jk])

        async def walk(jks: list[tuple[int, int]], score: Callable[[Any], float | None]) -> int:
            """Check in rank order until `keep` pass (and the ties of the last); passes."""

            def key(jk: tuple[int, int]) -> float:
                return score(voiced[jk]) or 0.0

            todo = sorted(jks, key=lambda jk: (-key(jk), jk[1]))
            keep = vc.self_ref_keep
            passed: list[tuple[int, int]] = []  # in rank order
            i = 0
            while i < len(todo):
                if len(passed) >= keep:
                    bound = key(passed[keep - 1])
                    if key(todo[i]) != bound:  # past the last one kept
                        break
                    # every candidate tied with the last one kept, at once (emotion
                    # probabilities tie at 1.0 often: one at a time they made long chains)
                    wave = [jk for jk in todo[i:] if key(jk) == bound]
                else:
                    # M19: WALK_SPARE more than still needed at once: fewer rounds one after
                    # another (on the drama's candidates the deepest walk is 7 rounds with none
                    # spare, 2 with 3; the walk took 75 s with none). A candidate checked past
                    # the picks changes none of them.
                    wave = todo[i : i + keep - len(passed) + WALK_SPARE]
                oks = await asyncio.gather(*(full(jk) for jk in wave))
                passed += [jk for jk, ok in zip(wave, oks, strict=True) if ok]
                i += len(wave)
            return len(passed)

        async def clip_walk(j: int) -> None:
            ks = [k for jj, k in order if jj == j]
            own = clip_emotion.get(clips[j].audio_key)

            def of(lab: str | None) -> list[tuple[int, int]]:
                return [(j, k) for k in ks if voiced[(j, k)].emotion == lab]

            async def own_then_neutral() -> None:
                got = await walk(of(own), lambda c: c.p_emotion) if own else 0
                if not got:  # the neutral pick (a walk with no pass checks them all: relaxed)
                    await walk(of(None), lambda c: c.sim)

            # M19: the emotions the clip's lines need are other candidates: walked beside it,
            # not after it (one after another a clip needing three emotions took 6+ rounds; the
            # drama's walk 100 s). Its own emotion is the first walk's: when nothing of it
            # passed, that walk checked every one of them already.
            needs = sorted(line_needs.get(clips[j].audio_key, set()) - {own})
            await asyncio.gather(
                own_then_neutral(), *(walk(of(lab), lambda c: c.p_emotion) for lab in needs)
            )

        await asyncio.gather(*(clip_walk(j) for j in sorted({j for j, _ in order})))
        await gendered
        for jk in order:
            if jk not in checked:
                voiced[jk].failed = verdict(jk) or ["unranked"]

    # all the candidates in one round (self_ref_rounds 0); else rounds of `step` sentences of
    # each group still short of self_ref_keep passing
    rounds = 0
    while order := [(j, k) for j, gs in enumerate(groups) for ks in gs for k in next_of(j, ks)]:
        await voice_round(order)
        rounds += 1
    # a clip's candidates are the sentences voiced, in their order: `kept` indexes this list
    cands = [[voiced[(j, k)] for k in range(len(s)) if (j, k) in voiced]
             for j, s in enumerate(said)]  # fmt: skip
    if step:
        log(f"      self-references: {len(voiced)} of {sum(map(len, said))} sentences voiced "
            f"({rounds} round{'s' * (rounds > 1)} of up to {step} per clip and group)")  # fmt: skip
    elif first:
        log(f"      self-references: {len(voiced)} of {sum(map(len, said))} sentences voiced "
            f"(the first {first} of each group, the rest where fewer than "
            f"{vc.self_ref_keep} passed; {rounds} round{'s' * (rounds > 1)})")  # fmt: skip

    by_key: dict[str, VoiceRef] = {}
    by_emotion: dict[tuple[str, str], VoiceRef] = {}
    rows: list[dict[str, Any]] = []
    main_keys = {r.audio_key for r in refs.refs}
    for j, ref in enumerate(clips):
        cs = cands[j]
        neutral = [c if not c.emotion else dataclasses.replace(c, failed=["emotion"])
                   for c in cs]  # fmt: skip
        own = clip_emotion.get(ref.audio_key)
        kept = selfref_ops.pick_emotion(cs, vc.self_ref_keep, own) if own else []
        in_emotion = bool(kept)
        if not kept:
            kept = selfref_ops.pick(neutral, vc.self_ref_keep)
        relaxed = False
        if not kept and vc.self_ref_lid_floor:
            kept = selfref_ops.pick_relaxed(neutral, vc.self_ref_keep, tgt,
                                            vc.self_ref_lid_floor)  # fmt: skip
            relaxed = bool(kept)
        main = ref.audio_key in main_keys
        row: dict[str, Any] = {
            "speaker": ref.speaker, "kind": "reference" if main else "delivery",
            "clip": ref.audio_key, "unit_id": ref.unit_id, "seconds": ref.seconds,
            "candidates": [dataclasses.asdict(c) for c in cs], "kept": kept,
        }  # fmt: skip
        if relaxed:
            row["relaxed"] = True
        if in_emotion:
            row["emotion"] = cs[kept[0]].emotion
        if kept:
            joined: JoinRes = await cx.local(
                "audio.join", selfref_ops.join,
                JoinReq(audio_keys=[cs[i].audio_key for i in kept]), JoinRes,
                subject=f"self-ref-{ref.speaker}",
            )  # fmt: skip
            new = ref.model_copy(update={
                "audio_key": joined.audio_key, "seconds": round(joined.dur_ms / 1000, 2),
                "text": " ".join(cs[i].text for i in kept),
            })  # fmt: skip
            by_key[ref.audio_key] = new
            row["ref"] = new.audio_key
            row["ref_seconds"] = new.seconds
            if in_emotion:
                by_emotion[(ref.audio_key, own)] = new
        elif not main:
            row["fallback"] = "reference"
        # the clip in each emotion its lines need (M16)
        for lab in sorted(line_needs.get(ref.audio_key, set()) - ({own} if in_emotion else set())):
            k2 = selfref_ops.pick_emotion(cs, vc.self_ref_keep, lab)
            if not k2:
                continue
            j2: JoinRes = await cx.local(
                "audio.join", selfref_ops.join,
                JoinReq(audio_keys=[cs[i].audio_key for i in k2]), JoinRes,
                subject=f"self-ref-{ref.speaker}",
            )  # fmt: skip
            by_emotion[(ref.audio_key, lab)] = ref.model_copy(update={
                "audio_key": j2.audio_key, "seconds": round(j2.dur_ms / 1000, 2),
                "text": " ".join(cs[i].text for i in k2),
            })  # fmt: skip
            row.setdefault("emotions", {})[lab] = {"kept": k2, "ref": j2.audio_key}
        rows.append(row)
    for ref in clips:  # delivery clips without one: voiced as their speaker's reference
        main_ref = refs.for_speaker(ref.speaker)
        if ref.audio_key not in by_key and ref.audio_key not in main_keys and main_ref:
            by_key[ref.audio_key] = by_key.get(main_ref.audio_key, main_ref)

    # The silence pad stays the one calibrated on the speaker's clip: calibrated again on the
    # self-reference (two sentences), S2's went 135 -> 600 ms on the drama, and OmniVoice
    # filled it with speech: 32 of its 159 lines read slower than timing.min_rate (4 before).
    for row in rows:
        if row["kind"] != "reference":
            continue
        cs = row["candidates"]
        spk = row["speaker"]
        if "ref" in row:
            got = ", ".join(
                (f"p({tgt}) {cs[i]['p_lang']:.2f} " if cs[i]["p_lang"] is not None else "")
                + f"CER {cs[i]['cer']:.2f}"
                for i in row["kept"]
            )
            relax = ""
            if row.get("relaxed"):
                relax = f", none at p({tgt}) {vc.self_ref_lid_min}: the best"
            log(f"      voice {spk}: {tgt} reference from {len(row['kept'])} of {len(cs)} "
                f"sentences ({got}{relax}), {row['ref_seconds']:.1f} s")  # fmt: skip
        else:
            why = "; ".join(sorted({w for c in cs for w in c["failed"]}))[:160]
            log(f"      voice {spk}: no {tgt} reference ({why}): its clip as it is")
    deliv = [r for r in rows if r["kind"] == "delivery"]
    if deliv:
        emo = Counter(r["emotion"] for r in deliv if r.get("emotion"))
        said_emo = f" ({sum(emo.values())} in their emotion: {dict(emo)})" if emo else ""
        log(f"      delivery clips: {sum('ref' in r for r in deliv)} of {len(deliv)} with a "
            f"{tgt} reference{said_emo}, the rest voiced as their speaker's")  # fmt: skip
    if by_emotion:
        per = Counter(lab for _, lab in by_emotion)
        log(f"      references in a line's emotion: {len(by_emotion)} (clip, emotion) "
            f"{dict(per)}")  # fmt: skip
    return SelfRefs(by_key, rows, by_emotion)


async def _back_check(
    cx: Ctx, req: TranscribeReq, subject: str, fails: Callable[[WordTimeline], bool]
) -> WordTimeline:
    """A dubbed clip heard, to check that it says its text. M19: the language's first reader
    may be a fast one without a language model (ChunkFormer-CTC for Vietnamese,
    dub.providers.asr_ctc), which fails some clips heard right (names, numbers); what it
    `fails` is heard again by asr.confirm (PhoWhisper), whose words stand. A language without
    an asr.confirm chain keeps its one reader."""
    first: WordTimeline = await cx.call("asr.backcheck", req, subject=subject)
    if not fails(first):
        return first
    try:
        cx.router.route("asr.confirm", dict(cx.facts))
    except RoutingError:
        return first
    return await cx.call("asr.confirm", req, subject=subject)


_SERIES_LOCK = threading.Lock()  # dubd runs several episodes at once: one writer at a time


def _keep_series(
    ws: Workspace,
    path: Path,
    name: str,
    matched: dict[str, tuple[str, float]],
    speakers: list[VoiceRef],
    self_refs: SelfRefs,
    names: dict[str, tuple[str, str]],
    job_id: str,
    reused: int,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """The series after this episode, on the volume (its actors' audio copied there too: on a
    pod the job's files are on the container disk). Read again under the lock: an episode
    dubbed at the same time may have added actors."""
    built = series_ops.built_refs(self_refs.rows, self_refs.by_key, self_refs.by_emotion)
    with _SERIES_LOCK:
        actors, new = series_ops.updated(series_ops.load(path), matched, speakers, built,
                                         names, job_id)  # fmt: skip
        for k in series_ops.keys(actors):
            ws.cas.upload(k)
        series_ops.save(path, actors, name)
    log(f"      series {name!r}: {len(actors)} actors kept ({len(new)} new: "
        f"{', '.join(new) or 'none'})")  # fmt: skip
    return {"name": name, "actors": len(actors), "new": new, "clips_reused": reused,
            "matched": {s: [a, sim] for s, (a, sim) in sorted(matched.items())}}  # fmt: skip


async def _voices_on_the_mix(cx: Ctx, media: MediaInfo, spec: JobSpec) -> int | None:
    """How many voices the diarizer finds on the mix (before separation), for the plan of the
    source ASR; None when it cannot tell (a replayed transcript is the whole pass)."""
    if spec.transcript_key:
        return None
    if spec.speakers_hint:
        return spec.speakers_hint
    try:
        d: Diarization = await cx.call("audio.diarize", DiarizeReq(audio_key=media.a16k_key))
    except (RoutingError, ProviderError):
        return None
    return len(d.speakers)


def _self_ref_metrics(sr: SelfRefs) -> dict[str, Any]:
    """How many clips got a target-language reference, and how those sound."""
    out: dict[str, Any] = {}
    for kind in ("reference", "delivery"):
        rows = [r for r in sr.rows if r["kind"] == kind]
        if not rows:
            continue
        kept = [r["candidates"][i] for r in rows for i in r["kept"]]
        tried = [c for r in rows for c in r["candidates"]]
        out[kind] = {
            "clips": len(rows),
            "built": sum("ref" in r for r in rows),
            "fallback": sum("fallback" in r for r in rows),
            "relaxed": sum(bool(r.get("relaxed")) for r in rows),
            "in_emotion": dict(Counter(r["emotion"] for r in rows if r.get("emotion"))),
            "candidates_passed": round(sum(not c["failed"] for c in tried) / len(tried), 3),
        }
        langs = [c["p_lang"] for c in kept if c["p_lang"] is not None]
        if langs:
            out[kind]["kept_p_lang"] = round(sum(langs) / len(langs), 4)
        fails = Counter(w.split()[0] for c in tried for w in c["failed"])
        if fails:
            out[kind]["failed"] = dict(fails)
    return out


def _voice_spans(
    units: list[Unit], purity: dict[str, float], per_speaker: int = 5
) -> tuple[list[tuple[int, int]], list[str]]:
    """The longest clean lines of each speaker (one voice, 2-15 s), for the voice hints."""
    by: dict[str, list[Unit]] = {}
    for u in units:
        if purity.get(u.id, 1.0) >= 0.9 and 2000 <= u.slot_ms <= 15000:
            by.setdefault(u.speaker, []).append(u)
    spans, speakers = [], []
    for spk, us in sorted(by.items()):
        for u in sorted(us, key=lambda x: -x.slot_ms)[:per_speaker]:
            spans.append((u.start_ms, u.end_ms))
            speakers.append(spk)
    return spans, speakers


def _pauses(words: list[Word]) -> list[int]:
    """Silence after each word, up to the next one (0 after the last)."""
    return [max(0, b.start_ms - a.end_ms) for a, b in zip(words, words[1:], strict=False)] + [0]


def _wants_pauses(cx: Ctx, op: str) -> bool:
    """Only providers that read pauses get them: SaT's call keys (and cache) stay as they were."""
    try:
        pid = cx.router.route(op, dict(cx.facts)).chain[0]
    except Exception:  # noqa: BLE001 - routing errors surface at the call itself
        return False
    m = cx.cfg.providers[pid]
    return bool(cx.params_for(m, op).get("reads_pauses"))  # --param can switch it off


def _free_phase_a(cfg: Config) -> bool:
    v = cfg.dub.throughput.free_phase_a_models
    if v == "auto":
        mem = os.environ.get("DUB_GPU_MEM_MIB")  # set by dubd from nvidia-smi
        # 24 GB cards only: the 5-min drama peaks at 16 GB on a 32 GB card, where freeing cost
        # a 3.5 s stall on the critical path and restores later
        return bool(mem) and int(mem) < FREE_PHASE_A_BELOW_MIB
    return bool(v)


def _scale(words: list[Word], factor: float) -> list[Word]:
    """Word times of a take, after the take was time-stretched by 1/factor."""
    return [
        w.model_copy(
            update={"start_ms": round(w.start_ms * factor), "end_ms": round(w.end_ms * factor)}
        )
        for w in words
    ]


def speaker_metrics(diar, purity, qas, refs) -> dict[str, Any]:
    """Speakers found, line purity, and the QA gate's verdicts."""
    m: dict[str, Any] = {"speakers": len(diar.speakers)}
    vals = list(purity.values())
    if vals:
        m["units_impure"] = sum(1 for v in vals if v < 0.8)
        m["purity_p10"] = round(sorted(vals)[len(vals) // 10], 3)
    if qas:
        ratios = sorted(q.sim_ratio for q in qas.values() if q.sim_ratio is not None)
        m["qa_passed"] = round(sum(1 for q in qas.values() if q.passed) / len(qas), 3)
        m["qa_truncated"] = sum(1 for q in qas.values() if any("ending" in r for r in q.reasons))
        rises = [q.end_rise for q in qas.values() if q.end_rise is not None]
        if rises:  # statements that should not rise at their end, as voiced
            m["end_rise_checked"] = len(rises)
            m["end_rise_failed"] = sum(1 for q in qas.values() if q.rising)
        if ratios:
            m["voice_sim_ratio_p50"] = round(ratios[len(ratios) // 2], 3)
            m["voice_sim_ratio_p10"] = round(ratios[len(ratios) // 10], 3)
    m["ref_sim"] = {r.speaker: r.sim for r in refs.refs}
    return m


def _shift(words: list[Word], offset_ms: int) -> list[Word]:
    return [
        w.model_copy(update={"start_ms": w.start_ms + offset_ms, "end_ms": w.end_ms + offset_ms})
        for w in words
    ]


def sync_metrics(
    units, placements, trims, backcheck_cer, tgt_track, tgt_lp, tgt_lang, seg, media_ms, tiles
) -> dict[str, Any]:
    """The numbers behind priorities 1 and 2 (segmentation, timing) and the subtitles.

    onset error: |where the dubbed voice starts - where the original voice starts|. Clips are
    trimmed to the voice, so the dubbed onset is the placement start.
    """
    m: dict[str, Any] = {}
    lens = [u.slot_ms for u in seg.units]
    m["units"] = len(seg.units)
    m["unit_s_max"] = round(max(lens) / 1000, 2) if lens else 0
    m["units_over_15s"] = sum(1 for x in lens if x > 15000)
    m["units_under_1s"] = sum(1 for x in lens if x < 1000)
    if placements:
        by_id = {u.id: u for u in units}
        onset = [abs(p.start_ms - by_id[p.unit_id].start_ms) for p in placements]
        rates = [p.rate for p in placements]
        m["onset_err_ms_p50"] = round(statistics.median(onset))
        m["onset_err_ms_p95"] = round(_pct(onset, 0.95))
        m["speedup_p50"] = round(statistics.median(rates), 3)
        m["speedup_p95"] = round(_pct(rates, 0.95), 3)
        m["speedup_max"] = round(max(rates), 3)
        m["overflow"] = sum(1 for p in placements if "overflow" in p.flags)
        # M15: the voice as heard: lines cut off at their end, and lines played faster or
        # slower than the engine read them by more than timing.phrase_rate allows
        m["cut_off"] = sum(1 for p in placements if "cut_off" in p.flags)
        m["retake_longer"] = sum(1 for p in placements if "retake_longer" in p.flags)
        tempos = [p.tempo for p in placements if p.tempo is not None]
        if tempos:
            # 0.01 of slack: the re-timing sits at its 0.9 floor by design, and the pieces'
            # millisecond rounding put 25 of the drama's lines at 0.895-0.899
            m["tempo_over_1_1"] = sum(1 for x in tempos if x > 1.11)
            m["tempo_under_0_9"] = sum(1 for x in tempos if x < 0.89)
            m["tempo_max"] = round(max(tempos), 3)
        # How fast the dub really speaks (units per second of placed voice), against the
        # language's natural rate: the speed-up above compares with a prediction, this does not.
        spoken = [
            count_units(p.text, tgt_lp.speech_unit) / ((p.end_ms - p.start_ms) / 1000)
            for p in placements
            if p.end_ms - p.start_ms > 300
        ]
        if spoken:
            m["speech_rate_p50"] = round(statistics.median(spoken), 2)
            m["speech_rate_p90"] = round(_pct(spoken, 0.90), 2)
            m["speech_rate_natural"] = tgt_lp.units_per_s
        if trims:
            lead = [t.lead_ms for t in trims.values()]
            tail = [t.tail_ms for t in trims.values()]
            m["tts_silence_ms_p50"] = {
                "lead": round(statistics.median(lead)),
                "tail": round(statistics.median(tail)),
            }
    if backcheck_cer:
        vals = list(backcheck_cer.values())
        m["backcheck_cer_p50"] = round(statistics.median(vals), 3)
        m["backcheck_cer_p95"] = round(_pct(vals, 0.95), 3)
    if tiles:
        m["drift_ms"] = abs(tiles[-1].end_ms - media_ms)
    m["subs_cues"] = len(tgt_track.cues)
    m["subs_cps_violations"] = subs_ops.cps_violations(tgt_track.cues, tgt_lp.subs.cps, tgt_lang)
    return m


def _write_outputs(
    job_dir,
    cx: Ctx,
    tracer: Tracer,
    seg,
    units,
    ue,
    sheet,
    translations,
    placements,
    tiles,
    tgt_track,
    tgt_lp,
    metrics,
    backcheck_cer,
    backcheck_text,
    qa_rows,
    purity,
    addr,
    speaker_unsure: set[str] | None = None,
    wordings: dict[str, list[dict[str, Any]]] | None = None,
    voice_refs: dict[str, str] | None = None,
    short_checks: dict[str, dict[str, Any]] | None = None,
) -> str:
    tracer.save(job_dir / "trace.json")
    with open(job_dir / "routes.jsonl", "w", encoding="utf-8") as f:
        for r in cx.routes:
            f.write(r.model_dump_json() + "\n")
    (job_dir / "cast.json").write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    by_id = {p.unit_id: p for p in placements}
    rows = []
    for u in units:
        tr = translations.get(u.id)
        p = by_id.get(u.id)
        edited = u.id in ue.text or u.id in ue.seed or u.id in ue.speaker or u.id in ue.nudge
        risk, why = risk_ops.score(
            u, p, tr, edited=edited, cer=backcheck_cer.get(u.id), qa=qa_rows.get(u.id),
            purity=purity.get(u.id), address=addr.get(u.id),
            speaker_unsure=u.id in (speaker_unsure or set()),
        )  # fmt: skip
        rows.append(
            {
                "unit": u.model_dump(),
                "translation": tr.model_dump() if tr else None,
                "placement": p.model_dump() if p else None,
                "risk": risk,
                "risk_reasons": why,
                "edited": edited,
                "locked": ue.is_protected(u.id),
                "seed": ue.seed.get(u.id, 0),
                "backcheck_cer": backcheck_cer.get(u.id),
                "backcheck_text": backcheck_text.get(u.id),
                "qa": qa_rows.get(u.id),
                "purity": purity.get(u.id),
                "address_issue": addr.get(u.id),
                "wordings": (wordings or {}).get(u.id),
                # M12: the line whose delivery take 0 was cloned from (None: the usual voice)
                "voice_ref": (voice_refs or {}).get(u.id),
                # M14: the short wording the meaning check replaced (was, problem, now)
                "short_check": (short_checks or {}).get(u.id),
            }
        )
    (job_dir / "tiles.json").write_text(
        json.dumps([t.model_dump() for t in tiles], indent=1), encoding="utf-8"
    )
    (job_dir / "units.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (job_dir / "segmentation.json").write_text(seg.model_dump_json(indent=1), encoding="utf-8")
    (job_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    report = render_report(cx, seg, sheet, placements, tgt_track, tgt_lp, metrics)
    risks = residual_risks(rows)
    gap = "\n\n"
    head, _, rest = report.partition(gap)  # the risks right under the title
    (job_dir / "report.md").write_text(head + gap + "\n".join(risks) + gap + rest, encoding="utf-8")
    return risk_summary(rows)


RISK_REVIEW = 3.0  # a line this risky is worth a listen


def _risk_kind(reason: str) -> str:
    """The family of a risk reason, for the summary."""
    for key, kind in (
        ("failed the QA gate", "failed QA"),
        ("CER", "words"),
        ("voice", "voice"),
        ("fills ", "short fill"),
        ("end of the line", "cut off"),
        ("who says it", "speaker guessed"),
        ("another voice", "mixed voices"),
        ("sped up", "fast"),
        ("does not fit", "overflow"),
        ("forms of address", "address"),
        ("not translated", "untranslated"),
    ):
        if key in reason:
            return kind
    return "other"  # fmt: skip


def risk_summary(rows: list[dict]) -> str:
    """One line for the end of a run: how many lines are worth a listen, and why."""
    risky = [r for r in rows if r["risk"] >= RISK_REVIEW and not r["edited"]]
    if not risky:
        return f"residual risks: none of {len(rows)} lines above {RISK_REVIEW:g}"
    # lines per kind (a line counts once per kind; minor reasons are not listed)
    kinds = Counter(k for r in risky for k in {_risk_kind(x) for x in r["risk_reasons"]}
                    if k != "other")  # fmt: skip
    why = ", ".join(f"{n} {k}" for k, n in kinds.most_common())
    return f"residual risks: {len(risky)} of {len(rows)} lines worth a listen ({why})"


def residual_risks(rows: list[dict], top: int = 15) -> list[str]:
    """The report's first section: what is left to check after a one-pass run (M8)."""
    out = ["## Residual risks", "", risk_summary(rows).capitalize() + ".", ""]
    risky = sorted((r for r in rows if r["risk"] >= RISK_REVIEW and not r["edited"]),
                   key=lambda r: -r["risk"])  # fmt: skip
    for r in risky[:top]:
        u = r["unit"]
        text = (r["placement"] or {}).get("text") or u["text"]
        out.append(f"- {u['start_ms'] / 1000:7.1f} s `{u['id']}` risk {r['risk']}: {text[:60]} "
                   f"({'; '.join(r['risk_reasons'])})")  # fmt: skip
    if len(risky) > top:
        out.append(f"- ... {len(risky) - top} more in units.json (the review page sorts by risk)")
    return out


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def render_report(cx: Ctx, seg, sheet, placements, tgt_track, tgt_lp, metrics=None) -> str:
    lines = [f"# Job report: {cx.job_id}", ""]
    hits = sum(1 for s in cx.stats if s.hit)
    lines += [
        f"- Calls: {len(cx.stats)} (cache hits: {hits})",
        f"- Sentences: {len(seg.sentences)}, dub units: {len(seg.units)}",
        "",
    ]

    lines += [
        "## Calls per op",
        "",
        "| op | provider | calls | cache hits | run time (s) |",
        "|---|---|---:|---:|---:|",
    ]
    agg: dict[tuple[str, str], list] = {}
    for s in cx.stats:
        a = agg.setdefault((s.op, s.provider), [0, 0, 0.0])
        a[0] += 1
        a[1] += int(s.hit)
        a[2] += s.dur_ms / 1000
    for (op, prov), (n, h, sec) in sorted(agg.items()):
        lines.append(f"| {op} | {prov} | {n} | {h} | {sec:.2f} |")

    lines += ["", "## Routing", ""]
    seen: Counter = Counter()
    reasons: dict[tuple[str, str], str] = {}
    for r in cx.routes:
        seen[(r.op, r.source, r.rule_id or "-", r.chain[0])] += 1
        for rej in r.rejected:
            reasons[(r.op, rej.provider)] = rej.reason
    lines += ["| op | source | rule | chosen | times |", "|---|---|---|---|---:|"]
    for (op, src, rule, chosen), n in sorted(seen.items()):
        lines.append(f"| {op} | {src} | {rule} | {chosen} | {n} |")
    if reasons:
        lines += ["", "Rejected candidates:", ""]
        lines += [f"- `{op}` / `{p}`: {why}" for (op, p), why in sorted(reasons.items())]

    if placements:
        rates = [p.rate for p in placements]
        flags = Counter(f for p in placements for f in p.flags)
        lines += [
            "",
            "## Timing",
            "",
            f"- Speed-up factor: p50 {statistics.median(rates):.2f}, "
            f"p95 {_pct(rates, 0.95):.2f}, max {max(rates):.2f}",
            f"- Variants used: {dict(Counter(p.variant for p in placements))}",
            f"- Flags: {dict(flags) if flags else 'none'}",
        ]
        worst = sorted(placements, key=lambda p: -p.rate)[:5]
        lines += ["", "Units to review first (highest speed-up):", ""]
        lines += [f"- `{p.unit_id}` x{p.rate:.2f} {p.flags}: {p.text}" for p in worst]

    if metrics:
        lines += ["", "## Sync and quality", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in metrics.items()]

    lines += ["", "## Cast sheet", ""]
    for s in sheet.cast.speakers:
        lines.append(
            f"- {s.id}: name={s.name}, gender={s.gender} ({s.conf:.2f}), "
            f"age={s.age_band}, role={s.role}"
        )
    for r in sheet.cast.relations:
        terms = {k: v.model_dump(exclude_none=True) for k, v in r.address.items()}
        lines.append(f"- {r.speaker} -> {r.listener}: {r.relation or ''} [{r.formality}] {terms}")
    if sheet.flags:
        lines += ["", "Needs confirmation:", ""] + [f"- {f}" for f in sheet.flags]

    bad = subs_ops.cps_violations(tgt_track.cues, tgt_lp.subs.cps, tgt_lp.lang)
    lines += ["", "## Subtitles", "", f"- {len(tgt_track.cues)} cues, {bad} read too fast", ""]
    return "\n".join(lines)
