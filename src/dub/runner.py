"""Run the pipeline for one video, locally or on the GPU pod, and return where the results are.

Shared by `dub run` and the review page. Both always send the current human edits.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dub import laptop
from dub.contracts.v1 import HardsubCue, Word
from dub.core.config import default_config_dir, load_config
from dub.core.pipeline import JobSpec, parse_params, run_job
from dub.edits import EditStore
from dub.pod.server import overrides_for
from dub.store import Workspace


@dataclass
class RunOptions:
    video: Path
    tgt: str
    src: str = "auto"
    profile: str | None = None
    remote: bool = False
    fake: bool = False
    use: list[str] = field(default_factory=list)
    params: list[str] = field(default_factory=list)  # "provider.key=value" overrides
    transcript: Path | None = None
    speakers: int | None = None
    subs_only: bool = False
    export: bool = True
    analysis_only: bool = False  # stop after segmentation (dub bench seg)
    confirm_cast: bool = False  # stop after the cast sheet (dub run --confirm-cast)
    fresh: bool = False  # ignore the cache (benchmarks)
    keep_original_audio: bool = False  # the original language as a second audio track
    hardsubs: bool = True  # read subtitles burned into the picture (Chinese sources)
    config_dir: Path | None = None
    # the pod copies the job's audio results to its volume after the job (M19): off when the
    # video is forgotten on the pod once downloaded (dub run without --keep-on-pod)
    keep_audio: bool = True
    # the actors of a series kept from one episode to the next (dub.ops.series); None: off
    series: str | None = None


@dataclass
class RunOutput:
    """Where the results of a run are, local or downloaded from the pod."""

    job_id: str
    job_dir: Path
    src_lang: str
    tgt_lang: str
    dub_audio: Path | None  # AAC track, only when exported
    tgt_srt: Path | None  # None for analysis-only runs
    src_srt: Path | None
    tiles: list[dict]  # mixed 30 s tiles: start_ms, end_ms, audio_key (local or pod CAS)
    remote: bool
    calls: int
    cache_hits: int
    warnings: list[str] = field(default_factory=list)
    redone: dict[str, int] = field(default_factory=dict)
    input_key: str | None = None  # the source audio uploaded to the pod (remote runs)


_FILES_LOCK = threading.RLock()  # several videos at once write the same workspace files


def audio_key_for(ws: Workspace, video: Path, log: Callable[[str], None] = print) -> str:
    """The CAS key of the video's audio track, extracting it only when the file changed."""
    with _FILES_LOCK:  # sources.json is read, changed and written back
        return _audio_key_for(ws, video, log)


def _audio_key_for(ws: Workspace, video: Path, log: Callable[[str], None]) -> str:
    index_path = ws.root / "sources.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        index = {}
    st = video.stat()
    entry = index.get(str(video))
    if entry and entry["size"] == st.st_size and entry["mtime_ns"] == st.st_mtime_ns \
            and entry.get("v") == laptop.EXTRACT_VERSION \
            and ws.cas.exists(entry["audio_key"]):  # fmt: skip
        return entry["audio_key"]
    log(f"[laptop] extracting the audio track of {video.name} (no re-encode)")
    placeholder = ws.cas.tmp_path(".audio")  # extract_audio picks the real extension
    path = laptop.extract_audio(video, placeholder)
    placeholder.unlink(missing_ok=True)
    key = ws.cas.put_file(path, move=True)
    index[str(video)] = {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "audio_key": key,
        "v": laptop.EXTRACT_VERSION,
    }
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return key


def transcript_key_for(ws: Workspace, opts: RunOptions, log: Callable[[str], None]) -> str | None:
    path = opts.transcript or opts.video.with_name(f"{opts.video.stem}.words.json")
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    [Word.model_validate(w) for w in data["words"]]  # fail early on a bad file
    log(f"[laptop] transcript found: {path.name} (the fake ASR replays it)")
    return ws.cas.put_text(json.dumps(data, ensure_ascii=False, sort_keys=True), ".json")


HARDSUB_LANGS = {"auto", "zh", "yue", "cmn"}  # the OCR model reads Chinese (and Latin letters)
# 2: frames cut to the text before recognition; 3: text that stays on screen is no subtitle
HARDSUB_VERSION = 3


def _hardsubs_cache(ws: Workspace, audio_key: str) -> Path:
    return ws.root / "hardsubs" / f"{Path(audio_key).stem}.v{HARDSUB_VERSION}.json"


def hardsubs_known(ws: Workspace, opts: RunOptions, audio_key: str) -> list[HardsubCue] | None:
    """The cues when nothing has to be read now ([] when not wanted or OCR is not installed,
    else the cached ones); None when the video's picture has to be read."""
    if not opts.hardsubs or opts.fake or opts.src.split("-")[0] not in HARDSUB_LANGS:
        return []
    cache = _hardsubs_cache(ws, audio_key)
    if cache.exists():
        return [HardsubCue.model_validate(c) for c in json.loads(cache.read_text("utf-8"))]
    from dub import hardsubs_ocr

    return None if hardsubs_ocr.available() else []


_OCR_LOCK = threading.Lock()
_OCR_RUNS: dict[Path, Future] = {}


def hardsubs_in_background(ws: Workspace, opts: RunOptions, audio_key: str, log) -> Future:
    """The burned-in subtitles being read, once per video however many languages are dubbed
    from it at once; cached in the workspace when read."""
    from dub import hardsubs_ocr

    cache = _hardsubs_cache(ws, audio_key)

    def read() -> list[HardsubCue]:
        cues = hardsubs_ocr.burned_subtitles(opts.video.resolve(), log=log)
        with _FILES_LOCK:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps([c.model_dump() for c in cues], ensure_ascii=False),
                             "utf-8")  # fmt: skip
        return cues

    with _OCR_LOCK:
        if cache not in _OCR_RUNS:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")
            _OCR_RUNS[cache] = pool.submit(read)
            pool.shutdown(wait=False)
        return _OCR_RUNS[cache]


def hardsubs_for(ws: Workspace, opts: RunOptions, audio_key: str, log) -> list[HardsubCue]:
    """Burned-in subtitles of the video, read once and cached in the workspace."""
    known = hardsubs_known(ws, opts, audio_key)
    if known is not None:
        return known
    return hardsubs_in_background(ws, opts, audio_key, log).result()


def run_video(opts: RunOptions, ws: Workspace, log: Callable[[str], None] = print) -> RunOutput:
    video = opts.video.resolve()
    # A pod boots in 1.5-4 min: rent it first, read the audio and the subtitles meanwhile.
    pod = _pod_in_background(opts, ws, log) if opts.remote else None
    audio_key = audio_key_for(ws, video, log)
    hardsubs = hardsubs_known(ws, opts, audio_key)
    ocr: Future | None = None
    if hardsubs is None and opts.remote:
        # M19: the pod needs the subtitles at its third stage only (minutes into the job); the
        # picture is read while the pod works, not before the job is sent (the 38-minute
        # drama's OCR took 198 s on the laptop)
        ocr, hardsubs = hardsubs_in_background(ws, opts, audio_key, log), []
    elif hardsubs is None:
        hardsubs = hardsubs_for(ws, opts, audio_key, log)
    edits = EditStore.for_job(ws.root, audio_key, opts.tgt).all()
    spec = JobSpec(
        audio_key=audio_key, source_name=video.name, tgt_lang=opts.tgt, src_lang=opts.src,
        profile=opts.profile, transcript_key=transcript_key_for(ws, opts, log),
        speakers_hint=opts.speakers, subs_only=opts.subs_only, edits=edits, export=opts.export,
        analysis_only=opts.analysis_only, confirm_cast=opts.confirm_cast, fresh=opts.fresh,
        params=parse_params(opts.params), hardsubs=hardsubs, series=opts.series,
    )  # fmt: skip
    if opts.remote:
        return _run_remote(opts, ws, spec, log, pod, ocr)
    cfg = load_config(opts.config_dir)
    res = asyncio.run(run_job(cfg, ws, spec, overrides=overrides_for(cfg, opts.use, opts.fake),
                              log=log))  # fmt: skip
    return RunOutput(
        job_id=res.job_id, job_dir=res.job_dir, src_lang=res.src_lang, tgt_lang=res.tgt_lang,
        dub_audio=ws.cas.path(res.dub_m4a_key) if res.dub_m4a_key else None,
        tgt_srt=ws.cas.path(res.subs[res.tgt_lang]) if res.subs else None,
        src_srt=ws.cas.path(res.subs[f"{res.src_lang}.src"]) if res.subs else None,
        tiles=[t.model_dump() for t in res.tiles], remote=False,
        calls=res.calls, cache_hits=res.cache_hits, warnings=res.warnings,
        redone=res.redone,
    )  # fmt: skip


_POD_LOCK = threading.Lock()


def _known_audio_key(ws: Workspace, video: Path) -> str | None:
    """The audio key of a video read before (sources.json), without reading it again."""
    try:
        entry = json.loads((ws.root / "sources.json").read_text(encoding="utf-8")).get(
            str(video.resolve())
        )
        st = video.stat()
    except (OSError, json.JSONDecodeError):
        return None
    if entry and entry.get("size") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns:
        return entry.get("audio_key")
    return None


def needs_cache(ws: Workspace, opts: RunOptions) -> str | None:
    """Why this run wants a pod with the network volume, or None (any data center will do).
    A series keeps its actors there; a re-render of corrected lines needs the translation the
    corrections were made on, which is in the volume's cache (a pod elsewhere computes the
    video again, and on another GPU the separation's bits, hence every key after it, differ)."""
    if opts.series:
        return f"the series {opts.series!r} keeps its actors on the volume"
    key = _known_audio_key(ws, opts.video)
    if key and EditStore.for_job(ws.root, key, opts.tgt).all():
        return "a re-render of corrected lines uses the volume's cache"
    return None


def _pod_in_background(opts: RunOptions, ws: Workspace, log) -> Future:
    """The running pod, or a new one being rented, as a future (see `_run_remote`)."""
    from dub import remote

    def get():
        with _POD_LOCK:  # several target languages at once: one pod, not one each
            state = remote.PodState.load(ws.root)
            cfg_dir = opts.config_dir or default_config_dir()
            need = needs_cache(ws, opts)
            health = remote.Dubd(state.url, state.token).health() if state else None
            if state is not None and health and need and not state.volume:
                if health.get("jobs_running"):
                    log(f"[laptop] warning: {need}, but the running pod has no volume and is "
                        "busy: going on without the cache")  # fmt: skip
                    return state
                log(f"[laptop] {need}: the running pod has no volume; renting one with it")
                remote.pod_down(ws.root, log)
                state, health = None, None
            if state is not None and health:
                if state.ref == "dev":  # a dubd started by hand runs the checkout it is in
                    return state
                # a pod on older code ran a whole round of measurements on it (the fix being
                # measured was not there): it gets this checkout's commit first
                try:
                    ref = remote.git_ref(cfg_dir.parent)
                except remote.RemoteError as e:
                    log(f"[laptop] warning: the pod runs code {state.ref[:8]}; {e}")
                    return state
                if ref == state.ref:
                    return state
                log(f"[laptop] the pod runs code {state.ref[:8]}, this checkout is {ref[:8]}: "
                    "updating it (dub up)")  # fmt: skip
            else:
                log("[laptop] no running pod: starting one (dub up) while the video is read")
            if need:
                log(f"[laptop] {need}: a pod with the volume only")
            return remote.pod_up(
                remote.PodConfig.load(cfg_dir), ws.root, cfg_dir.parent, log=log, until="dubd",
                anywhere=need is None,
            )  # fmt: skip

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pod-up")
    fut = pool.submit(get)
    pool.shutdown(wait=False)
    return fut


NETWORK_PATIENCE_S = 15 * 60  # the laptop's network may drop (Wi-Fi, sleep): the pod goes on


def patient(call: Callable, log: Callable[[str], None], limit_s: float = NETWORK_PATIENCE_S,
            sleep: Callable[[float], None] = time.sleep) -> Any:  # fmt: skip
    """`call()`, tried again while the laptop cannot reach the pod (2026-12-04: a 20-minute
    job finished on the pod while the laptop's network was down for a minute, and `dub run`
    died at its next poll). Errors the pod answered with are not network errors."""
    t0 = time.monotonic()
    wait = 5.0
    while True:
        try:
            return call()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if time.monotonic() - t0 > limit_s:
                raise
            log(f"[laptop] the pod cannot be reached ({type(e).__name__}): trying again in "
                f"{wait:.0f} s")  # fmt: skip
            sleep(wait)
            wait = min(60.0, wait * 2)


def _run_remote(
    opts: RunOptions,
    ws: Workspace,
    spec: JobSpec,
    log,
    pod: Future | None = None,
    ocr: Future | None = None,
) -> RunOutput:
    """`ocr`: the burned-in subtitles still being read; the job waits for them where it first
    needs them, and they are sent as soon as they are read."""
    from dub import remote

    state = (pod or _pod_in_background(opts, ws, log)).result()
    dubd = remote.Dubd(state.url, state.token)

    def ensure(key: str) -> str:
        """Upload a CAS file to the pod unless the pod already has it."""
        if dubd.has(key):
            return key
        got = dubd.upload(ws.cas.path(key), Path(key).suffix, log=log)
        if got != key:
            raise remote.RemoteError(f"upload hash mismatch: {got} != {key}")
        return key

    body: dict = {
        "audio_key": ensure(spec.audio_key), "source_name": spec.source_name,
        "tgt_lang": spec.tgt_lang, "src_lang": spec.src_lang, "profile": spec.profile,
        "speakers_hint": spec.speakers_hint, "subs_only": spec.subs_only,
        "use": opts.use, "fake": opts.fake, "export": spec.export,
        "analysis_only": spec.analysis_only, "confirm_cast": spec.confirm_cast,
        "fresh": spec.fresh, "params": spec.params, "keep_audio": opts.keep_audio,
        "series": spec.series,
        "edits": [e.model_dump(mode="json") for e in spec.edits],
        "hardsubs": [c.model_dump() for c in spec.hardsubs],
        "hardsubs_pending": ocr is not None,
    }  # fmt: skip
    if spec.transcript_key:
        body["transcript_key"] = ensure(spec.transcript_key)
    job_id = dubd.submit(body)
    log(f"[laptop] job {job_id} submitted to pod {state.pod_id}")
    if ocr is not None:

        def send_hardsubs() -> None:
            try:
                cues = ocr.result()
            except Exception as e:  # noqa: BLE001 - the job goes on without them
                log(f"[laptop] burned-in subtitles not read ({type(e).__name__}: {e})")
                cues = []
            try:
                dubd.hardsubs(job_id, [c.model_dump() for c in cues])
            except remote.RemoteError as e:
                log(f"[laptop] burned-in subtitles not sent: {e}")

        threading.Thread(target=send_hardsubs, daemon=True).start()
    seen = 0
    while True:
        job = patient(lambda seen=seen: dubd.job(job_id, wait=20, seen=seen, bundle=True), log)
        for line in job["log"][seen:]:
            log(f"[pod] {line}")
        seen = len(job["log"])
        if job["status"] in ("done", "error"):
            break
    if job["status"] == "error":
        raise RuntimeError(f"job failed on the pod: {job['error']}")
    r = job["result"]
    job_dir = ws.job_dir(r["job_dir"])
    files = job.get("files") or patient(lambda: dubd.bundle(job_id), log)
    for name, text in files.items():
        if not name.startswith("subs:"):
            (job_dir / name).write_text(text, encoding="utf-8")
    tgt_srt = src_srt = None
    if r["subs"]:
        tgt_srt = job_dir / "tgt.srt"
        src_srt = job_dir / "src.srt"
        tgt_srt.write_text(files[f"subs:{r['tgt_lang']}"], encoding="utf-8")
        src_srt.write_text(files[f"subs:{r['src_lang']}.src"], encoding="utf-8")
    if "seconds" in r:
        log(f"[pod] job took {r['seconds']} s on the pod")
    dub_audio = None
    if r.get("dub_m4a_key"):
        log("[laptop] downloading the dubbed audio")
        dub_audio = patient(
            lambda: dubd.download(f"/cas/{r['dub_m4a_key']}", job_dir / "dub.m4a"), log
        )
    return RunOutput(
        job_id=r["job_dir"], job_dir=job_dir, src_lang=r["src_lang"], tgt_lang=r["tgt_lang"],
        dub_audio=dub_audio, tgt_srt=tgt_srt, src_srt=src_srt, tiles=r.get("tiles", []),
        remote=True, calls=r["calls"], cache_hits=r["cache_hits"],
        warnings=r.get("warnings", []),
        redone=r.get("redone", {}), input_key=spec.audio_key,
    )  # fmt: skip


def forget_on_pod(outs: list[RunOutput], ws: Workspace,
                  log: Callable[[str], None] = print) -> dict | None:  # fmt: skip
    """Delete these finished videos' audio from the pod (its network volume): the owner
    (2026-12-02) wants each video deleted from the pod once it is done, its final video kept on
    the laptop. Their translations and transcripts stay on the pod (small; a video dubbed again
    redoes its audio only). `dub run --keep-on-pod` keeps everything, for a re-render soon."""
    from dub import remote

    outs = [o for o in outs if o.remote]
    state = remote.PodState.load(ws.root) if outs else None
    if state is None:
        return None
    try:
        rep = remote.Dubd(state.url, state.token).forget(
            sorted({o.job_id for o in outs}), sorted({o.input_key for o in outs if o.input_key})
        )
    except remote.RemoteError as e:
        log(f"[laptop] the video's files stay on the pod (dub gc --remote frees them): {e}")
        return None
    log(f"[pod] deleted the video's audio from the pod: {rep['deleted']} files, "
        f"{rep['freed_mb']} MB (its translation is kept)")  # fmt: skip
    return rep


def finish(opts: RunOptions, out: RunOutput, out_dir: Path | None,
           log: Callable[[str], None] = print) -> Path | None:  # fmt: skip
    """Copy the subtitles next to the video and mux the dub into it (when exported)."""
    import shutil

    video = opts.video.resolve()
    out_dir = (out_dir or video.parent / f"{video.stem}.dub").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tgt_srt = out_dir / f"{video.stem}.{out.tgt_lang}.srt"
    src_srt = out_dir / f"{video.stem}.{out.src_lang}.srt"
    shutil.copyfile(out.tgt_srt, tgt_srt)
    shutil.copyfile(out.src_srt, src_srt)
    out_video = None
    if out.dub_audio:
        log("[laptop] muxing into the original video (video stream copied, not re-encoded)")
        out_video = out_dir / f"{video.stem}.{out.tgt_lang}{laptop.output_container(video)}"
        laptop.mux(video, out.dub_audio, out_video, tgt_lang=out.tgt_lang, src_lang=out.src_lang,
                   subs=[(tgt_srt, out.tgt_lang), (src_srt, out.src_lang)],
                   keep_original=opts.keep_original_audio)  # fmt: skip
        log(f"\nvideo:     {out_video}")
    log(f"subtitles: {tgt_srt}\n           {src_srt}")
    log(f"report:    {out.job_dir / 'report.md'}")
    log(f"trace:     {out.job_dir / 'trace.json'}  (open at https://ui.perfetto.dev)")
    log(f"calls:     {out.calls}, cache hits: {out.cache_hits}")
    if out.redone:
        log("redone:    " + ", ".join(f"{op} {n}" for op, n in sorted(out.redone.items())))
    return out_video
