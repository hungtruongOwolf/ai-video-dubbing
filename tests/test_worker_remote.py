"""M1 plumbing without a GPU: a worker over HTTP, and the laptop <-> dubd protocol end to end
(upload in parts, job, logs, downloads, mux) against a dubd running in this process."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

from dub import remote
from dub.cli import main
from dub.contracts.v1 import SynthReq, SynthRes
from dub.core.config import Config
from dub.core.executor import Executor
from dub.core.provider_api import ProviderError
from dub.ops.media import probe
from dub.pod.envs import EnvManager
from dub.pod.server import DubServer, serve
from dub.store import Workspace
from dub.worker.server import WorkerState
from dub.worker.server import serve as serve_worker
from tests.conftest import requires_ffmpeg


def _http_cfg(cfg: Config) -> Config:
    """Config copy where fake_tts runs behind a worker ('fx' env) instead of in-process."""
    providers = dict(cfg.providers)
    providers["fake_tts"] = providers["fake_tts"].model_copy(
        update={"runtime": "http", "env": "fx"}
    )
    return Config(cfg.root, cfg.dub, cfg.langpacks, providers)


@pytest.fixture
def worker(cfg, ws, monkeypatch):
    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    httpd = serve_worker(state, "127.0.0.1", 0)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setenv("DUB_WORKERS", json.dumps({"fx": url}))
    yield url
    httpd.shutdown()


def test_executor_runs_a_provider_through_a_worker(cfg, ws, worker):
    hcfg = _http_cfg(cfg)
    ex = Executor(hcfg, ws.cas)
    req = SynthReq(unit_id="u1", text="xin chào các bạn", lang="vi", speaker="S1", target_ms=900)
    res = asyncio.run(ex.run(hcfg.providers["fake_tts"], "tts.synthesize", req, {}))
    assert isinstance(res, SynthRes) and res.dur_ms == 900 and ws.cas.exists(res.audio_key)


def test_a_worker_writes_new_files_where_the_job_writes_them(cfg, tmp_path, monkeypatch):
    """M19: the job's local_store setting reaches the worker (the body's "store"), and calls
    that write to different tiers never share a batch."""
    from dub.store.cas import CAS
    from dub.worker.server import _Task

    cas = CAS(tmp_path / "vol", tmp_path / "loc")
    state = WorkerState("fx", ["fake_tts"], cfg, cas)
    httpd = serve_worker(state, "127.0.0.1", 0)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    monkeypatch.setenv(
        "DUB_WORKERS", json.dumps({"fx": f"http://127.0.0.1:{httpd.server_address[1]}"})
    )
    hcfg = _http_cfg(cfg)
    m = hcfg.providers["fake_tts"]
    req = SynthReq(unit_id="u1", text="xin chào", lang="vi", speaker="S1", target_ms=700)
    try:
        local = asyncio.run(Executor(hcfg, cas).run(m, "tts.synthesize", req, {}))
        req2 = req.model_copy(update={"target_ms": 800})
        vol = asyncio.run(
            Executor(hcfg, cas.view(write_local=False)).run(m, "tts.synthesize", req2, {})
        )
    finally:
        httpd.shutdown()
    assert cas.local_path(local.audio_key).is_file()
    assert not cas.volume_path(local.audio_key).exists()
    assert cas.volume_path(vol.audio_key).is_file()
    assert _Task("p", "op", {}, req, "local").pkey != _Task("p", "op", {}, req, "volume").pkey


def test_worker_errors_are_classified(cfg, ws, worker):
    hcfg = _http_cfg(cfg)
    other = hcfg.providers["fake_tts"].model_copy(update={"id": "not_hosted"})
    with pytest.raises(ProviderError) as e:
        asyncio.run(
            Executor(hcfg, ws.cas).run(
                other,
                "tts.synthesize",
                SynthReq(unit_id="u", text="x", lang="vi", speaker="S1"),
                {},
            )
        )
    assert e.value.kind == "unsupported"


def test_router_sees_running_workers(cfg, worker):
    from dub.core.router import Router

    hcfg = _http_cfg(cfg)
    hcfg.langpacks["vi"] = hcfg.langpacks["vi"].model_copy(
        update={"chains": {"tts.synthesize": ["fake_tts"]}}
    )
    assert Router(hcfg).route("tts.synthesize", {"tgt_lang": "vi"}).chain == ["fake_tts"]


def test_unregistered_worker_is_rejected_with_reason(cfg, monkeypatch):
    from dub.core.router import Router, RoutingError

    monkeypatch.delenv("DUB_WORKERS", raising=False)
    hcfg = _http_cfg(cfg)
    hcfg.langpacks["vi"] = hcfg.langpacks["vi"].model_copy(
        update={"chains": {"tts.synthesize": ["fake_tts"]}}
    )
    with pytest.raises(RoutingError, match="not running here"):
        Router(hcfg).route("tts.synthesize", {"tgt_lang": "vi"})


def test_a_job_routes_to_a_booting_worker_and_its_calls_wait_for_it(cfg, ws, monkeypatch):
    # The laptop submits as soon as the pod answers: TTS may still be loading its models.
    from dub.core import executor as executor_mod
    from dub.core.router import Router

    monkeypatch.delenv("DUB_WORKERS", raising=False)
    monkeypatch.setenv("DUB_WORKERS_PENDING", json.dumps(["fx"]))
    monkeypatch.setattr(executor_mod, "PENDING_POLL_S", 0.01)
    hcfg = _http_cfg(cfg)
    hcfg.langpacks["vi"] = hcfg.langpacks["vi"].model_copy(
        update={"chains": {"tts.synthesize": ["fake_tts"]}}
    )
    assert Router(hcfg).route("tts.synthesize", {"tgt_lang": "vi"}).chain == ["fake_tts"]

    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    httpd = serve_worker(state, "127.0.0.1", 0)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def worker_comes_up():  # what EnvManager does once the models are loaded
        import os
        import time

        time.sleep(0.2)
        os.environ["DUB_WORKERS"] = json.dumps({"fx": url})
        os.environ["DUB_WORKERS_PENDING"] = "[]"

    threading.Thread(target=worker_comes_up, daemon=True).start()
    logs: list[str] = []
    ex = Executor(hcfg, ws.cas, log=logs.append)
    req = SynthReq(unit_id="u1", text="xin chào", lang="vi", speaker="S1", target_ms=500)
    res = asyncio.run(ex.run(hcfg.providers["fake_tts"], "tts.synthesize", req, {}))
    assert res.dur_ms == 500 and any("waiting for the fx worker" in m for m in logs)
    httpd.shutdown()

    # a worker that failed to start is no longer pending: the call fails instead of waiting
    monkeypatch.setenv("DUB_WORKERS", "{}")
    monkeypatch.setenv("DUB_WORKERS_PENDING", "[]")
    with pytest.raises(ProviderError) as e:
        asyncio.run(
            Executor(hcfg, ws.cas).run(hcfg.providers["fake_tts"], "tts.synthesize", req, {})
        )
    assert e.value.kind == "unsupported"


def test_env_manager_marks_envs_pending_until_they_settle(cfg, tmp_path, monkeypatch):
    from dub.pod.envs import EnvInfo
    from dub.worker.protocol import pending_workers

    monkeypatch.setenv("DUB_WORKERS_PENDING", "[]")
    envs = EnvManager(cfg, tmp_path, tmp_path, tmp_path)
    envs.envs = {"asr": EnvInfo("asr", ["x"], 7101), "tts": EnvInfo("tts", ["y"], 7102)}
    monkeypatch.setattr(envs, "_run_all", lambda: None)
    envs.start()
    assert pending_workers() == {"asr", "tts"}
    envs._set(envs.envs["asr"], "ready")
    envs._set(envs.envs["tts"], "starting", "loading y")
    assert pending_workers() == {"tts"}
    envs._set(envs.envs["tts"], "failed", "boom")
    assert pending_workers() == set()


def test_run_waits_only_for_the_pod_server(monkeypatch):
    # `dub run --remote` goes on once dubd answers; `dub up` waits for every worker
    replies = iter([None, {"ready": False, "envs": {"asr": {"status": "starting", "detail": ""}}}])
    monkeypatch.setattr(remote.Dubd, "health", lambda self: next(replies))
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    state = remote.PodState(pod_id="p", url="http://x", token="t", gpu="g", ref="r")
    logs: list[str] = []
    remote.wait_ready(state, logs.append, 1, until="dubd")
    assert "workers still loading" in logs[-1]
    failed = {"ready": False, "envs": {"tts": {"status": "failed", "detail": "oom"}}}
    replies = iter([failed, {**failed, "ready": True}])
    with pytest.raises(remote.RemoteError, match="failed to start"):
        remote.wait_ready(state, logs.append, 1, until="dubd")


# -------------------------------------------------------------------- dubd + laptop client


@pytest.fixture
def dubd(cfg, tmp_path):
    ws = Workspace.open(tmp_path / "pod-ws")
    envs = EnvManager(cfg, tmp_path, ws.root, tmp_path)  # no http providers: nothing to start
    srv = DubServer(cfg, ws, envs, token="t" * 24, idle_minutes=60)
    httpd = serve(srv, host="127.0.0.1", port=0)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", srv
    httpd.shutdown()


def test_dubd_auth_upload_and_download(dubd, tmp_path, monkeypatch):
    url, srv = dubd
    assert remote.Dubd(url, "wrong-token-xxxxxxxxxxxx").health()["ok"]  # /health is public
    with pytest.raises(remote.RemoteError, match="401"):
        remote.Dubd(url, "wrong-token-xxxxxxxxxxxx").submit({})
    client = remote.Dubd(url, "t" * 24)
    monkeypatch.setattr(remote, "PART_BYTES", 1000)  # force several parts
    src = tmp_path / "blob.bin"
    src.write_bytes(bytes(range(256)) * 20)
    key = client.upload(src, ".bin", log=lambda m: None)
    assert srv.ws.cas.read_bytes(key) == src.read_bytes()
    back = client.download(f"/cas/{key}", tmp_path / "back.bin")
    assert back.read_bytes() == src.read_bytes()


@requires_ffmpeg
def test_remote_run_end_to_end(dubd, tmp_path, demo_files):
    from tests.conftest import copy_demo

    url, _ = dubd
    video = copy_demo(demo_files, tmp_path / "demo")
    ws_dir = tmp_path / "laptop-ws"
    ws_dir.mkdir()
    remote.PodState(pod_id="local", url=url, token="t" * 24, gpu="none", ref="dev").save(ws_dir)
    rc = main(["run", str(video), "--to", "vi", "--fake", "--remote", "--workspace", str(ws_dir),
               "--keep-original-audio"])  # fmt: skip
    assert rc == 0
    out = video.parent / "interview.dub" / "interview.vi.mp4"
    streams = probe(out)["streams"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    assert [s["codec_name"] for s in audio] == ["aac", "aac"]
    assert sum(s["codec_type"] == "subtitle" for s in streams) == 2
    job_dirs = list((ws_dir / "jobs").iterdir())
    assert (job_dirs[0] / "report.md").exists() and (job_dirs[0] / "dub.m4a").exists()


def test_pod_body_shape():
    cfg = remote.PodConfig(
        image="img",
        gpus=["NVIDIA A40"],
        volume_id="vol1",
        data_center="EU-SE-1",
        claude_secret="claude_code_oauth_token",
    )
    body = remote.pod_body(cfg, "NVIDIA A40", "abc123", "tok", claude_secret=True)
    assert body["gpu"] == {"id": "NVIDIA A40", "count": 1, "minCudaVersion": "12.8"}
    assert body["mounts"] == {"network": [{"volumeId": "vol1", "path": "/workspace"}]}
    assert body["dataCenterIds"] == ["EU-SE-1"] and body["ports"] == ["8000/http"]
    assert body["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "{{ RUNPOD_SECRET_claude_code_oauth_token }}"
    assert (
        "raw.githubusercontent.com/hungtruongOwolf/ai-video-dubbing/abc123/pod/bootstrap.sh"
        in body["cmd"][0]
    )
    no_secret = remote.pod_body(cfg, "NVIDIA A40", "abc123", "tok", claude_secret=False)
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in no_secret["env"]
    assert "HF_TOKEN" not in no_secret["env"] and "DUB_CANDIDATES" not in no_secret["env"]
    cfg.candidates = True
    both = remote.pod_body(cfg, "NVIDIA A40", "abc123", "tok", claude_secret=True, hf_secret=True)
    assert both["env"]["HF_TOKEN"] == "{{ RUNPOD_SECRET_hf_token }}"
    assert both["env"]["DUB_CANDIDATES"] == "1"
    assert "DUB_GPU_COUNT" not in both["env"]
    cfg.gpu_count = 2
    two = remote.pod_body(cfg, "NVIDIA A40", "abc123", "tok", claude_secret=False)
    assert two["gpu"]["count"] == 2 and two["env"]["DUB_GPU_COUNT"] == "2"


def test_without_the_volume_the_pod_can_go_to_any_data_center():
    cfg = remote.PodConfig(image="img", gpus=["A", "L4", "B"], volume_id="vol1",
                           data_center="EU-RO-1", slow_gpus=["L4"])  # fmt: skip
    # the fast GPUs where the volume is, then anywhere; the slow one after both
    assert remote.placements(cfg, cfg.gpus) == [
        ("A", True),
        ("B", True),
        ("A", False),
        ("B", False),
        ("L4", True),
        ("L4", False),
    ]
    body = remote.pod_body(cfg, "A", "abc123", "tok", claude_secret=False, volume=False)
    assert "mounts" not in body and "dataCenterIds" not in body
    assert body["disk"] == 150 and body["env"]["DUB_NO_VOLUME"] == "1"
    cfg.anywhere = False
    assert remote.placements(cfg, cfg.gpus) == [("A", True), ("B", True), ("L4", True)]
    cfg.force_anywhere = True  # dub up --anywhere
    assert remote.placements(cfg, cfg.gpus) == [("A", False), ("B", False), ("L4", False)]
    cfg.force_anywhere, cfg.volume_id = False, None  # no volume at all: anywhere
    assert all(not v for _, v in remote.placements(cfg, cfg.gpus))
    # an old pod.json without the field: a pod with the volume
    assert remote.PodState(pod_id="p", url="u", token="t", gpu="g", ref="r").volume is True


def test_workers_split_over_two_gpus():
    from dub.pod.envs import gpu_for

    assert gpu_for("tts", 1) is None and gpu_for("asr", 1) is None  # one GPU: all see it
    assert gpu_for("tts", 2) == "0"  # the TTS alone on GPU 0
    assert {gpu_for(w, 2) for w in ("asr", "backcheck", "speaker", "emo", "sep")} == {"1"}


def test_pod_config_merges_local_overrides(tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "pod.yaml").write_text(
        "image: img\ngpus: [A]\nvolume_id: null\ndata_center: null\n", encoding="utf-8"
    )
    (tmp_path / "pod.local.yaml").write_text(
        "volume_id: v9\ndata_center: EU-SE-1\n", encoding="utf-8"
    )
    cfg = remote.PodConfig.load(cfg_dir)
    assert (cfg.volume_id, cfg.data_center) == ("v9", "EU-SE-1")


def test_repo_pod_config_is_valid():
    cfg = remote.PodConfig.load(Path(__file__).resolve().parents[1] / "configs")
    assert cfg.gpus and cfg.image


def test_worker_batches_queued_calls_and_keeps_each_result(cfg, ws, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from dub.providers.fake import FakeTTS

    providers = dict(cfg.providers)
    m = providers["fake_tts"]
    providers["fake_tts"] = m.model_copy(
        update={"limits": m.limits.model_copy(update={"max_batch": 4})}
    )
    bcfg = Config(cfg.root, cfg.dub, cfg.langpacks, providers)
    calls = []
    original = FakeTTS.run_batch

    def slow_batch(self, op, reqs, ctx):
        calls.append(len(reqs))
        time.sleep(0.05)
        return original(self, op, reqs, ctx)

    monkeypatch.setattr(FakeTTS, "run_batch", slow_batch)
    single = FakeTTS.op_tts_synthesize

    def slow_single(self, req, ctx):
        time.sleep(0.05)  # the first call keeps the runner busy while the others queue
        return single(self, req, ctx)

    monkeypatch.setattr(FakeTTS, "op_tts_synthesize", slow_single)
    state = WorkerState("fx", ["fake_tts"], bcfg, ws.cas)
    reqs = [SynthReq(unit_id=f"u{i}", text="xin chào", lang="vi", speaker="S1", target_ms=500 + i)
            for i in range(9)]  # fmt: skip
    with ThreadPoolExecutor(9) as pool:
        out = list(pool.map(lambda r: state.submit("fake_tts", "tts.synthesize", {}, r), reqs))
    assert [r.unit_id for r in out] == [f"u{i}" for i in range(9)]
    assert [r.dur_ms for r in out] == [500 + i for i in range(9)]
    assert sum(state.batches) == 9 and max(state.batches) > 1 and max(state.batches) <= 4
    assert calls and all(n > 1 for n in calls)
    # different params never share a batch
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: state.submit("fake_tts", "tts.synthesize", {"x": i % 2}, reqs[i]),
                      range(4)))  # fmt: skip


def test_worker_unloads_models_and_marks_gpu_memory_errors_retryable(cfg, ws):
    from dub.worker.server import _classify

    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    assert state.unload("fake_tts") is False  # not loaded yet
    state.submit("fake_tts", "tts.synthesize", {},
                 SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1"))  # fmt: skip
    assert state.unload("fake_tts") is True and "fake_tts" not in state.instances
    e = _classify(RuntimeError("CUDA failed with error out of memory"))
    assert isinstance(e, ProviderError) and e.kind == "oom" and e.retryable
    other = RuntimeError("boom")
    assert _classify(other) is other


def test_worker_offloads_models_that_can_and_restores_them_on_the_next_call(cfg, ws, monkeypatch):
    from dub.providers.fake import FakeTTS

    moves = []
    monkeypatch.setattr(FakeTTS, "offload", lambda self: moves.append("cpu"), raising=False)
    monkeypatch.setattr(FakeTTS, "restore", lambda self: moves.append("gpu"), raising=False)
    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    req = SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1")
    state.submit("fake_tts", "tts.synthesize", {}, req)
    assert state.unload("fake_tts") is True
    assert "fake_tts" in state.instances and state.offloaded == {"fake_tts"}
    assert state.unload("fake_tts") is False  # already parked
    state.submit("fake_tts", "tts.synthesize", {}, req)
    assert moves == ["cpu", "gpu"] and not state.offloaded


def test_unload_waits_for_a_running_call(cfg, ws, monkeypatch):
    # Two jobs: one frees its phase-A models while the other is still using one of them.
    import time

    from dub.providers.fake import FakeTTS

    events: list[str] = []
    real_run = FakeTTS.run

    def slow_run(self, op, req, ctx):
        events.append("run start")
        time.sleep(0.3)
        events.append("run end")
        return real_run(self, op, req, ctx)

    monkeypatch.setattr(FakeTTS, "run", slow_run)
    monkeypatch.setattr(FakeTTS, "offload", lambda self: events.append("cpu"), raising=False)
    monkeypatch.setattr(FakeTTS, "restore", lambda self: events.append("gpu"), raising=False)
    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    req = SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1")
    state.submit("fake_tts", "tts.synthesize", {}, req)  # loaded
    events.clear()
    t = threading.Thread(target=state.submit, args=("fake_tts", "tts.synthesize", {}, req))
    t.start()
    while "run start" not in events:
        time.sleep(0.01)
    assert state.unload("fake_tts") is True
    t.join()
    assert events == ["run start", "run end", "cpu"]  # never moved in the middle of the call


def test_a_model_serves_while_another_one_loads(cfg, ws, monkeypatch):
    # The tts worker loaded ECAPA in 41 s and OmniVoice in 73 s: diarization must not wait
    # for OmniVoice. A call for the model being loaded waits for that one load.
    import time

    from dub.contracts.v1 import EmbedReq
    from dub.providers.fake import FakeTTS

    gate = threading.Event()
    loads: list[str] = []

    def slow_load(self, ctx):
        loads.append("tts")
        gate.wait(5)

    monkeypatch.setattr(FakeTTS, "load", slow_load, raising=False)
    state = WorkerState("fx", ["fake_tts", "fake_diarize"], cfg, ws.cas)
    assert state.preload_order() == ["fake_diarize", "fake_tts"]  # TTS engines last
    order = WorkerState("tts", ["omnivoice", "sat_12l_sm", "voice_agender", "ecapa_cluster"],
                        cfg, ws.cas).preload_order()  # fmt: skip
    assert order == ["ecapa_cluster", "voice_agender", "sat_12l_sm", "omnivoice"]  # first use
    state.preload("fake_diarize")
    t = threading.Thread(target=state.preload, args=("fake_tts",))
    t.start()
    while "fake_tts" not in state.loading:
        time.sleep(0.01)
    tone = ws.cas.put_bytes(_tone_wav(), ".wav")
    t0 = time.perf_counter()
    state.submit("fake_diarize", "audio.embed", {}, EmbedReq(audio_key=tone))
    assert time.perf_counter() - t0 < 2  # served while fake_tts still loads
    done: list = []
    req = SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1", target_ms=400)
    caller = threading.Thread(
        target=lambda: done.append(state.submit("fake_tts", "tts.synthesize", {}, req))
    )
    caller.start()
    time.sleep(0.2)
    assert not done  # waits for the load in progress
    gate.set()
    t.join()
    caller.join()
    assert done and done[0].dur_ms == 400 and loads == ["tts"]  # loaded once, not twice


def _tone_wav() -> bytes:
    import io
    import wave

    import numpy as np

    x = (0.3 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def test_remote_gc_runs_in_the_background_and_reports(dubd, tmp_path, monkeypatch):
    url, srv = dubd
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    import os
    import time as _time

    orphan = srv.ws.cas.put_bytes(b"nobody points to me", ".bin")
    old = _time.time() - 60  # a fresh file's mtime can be a few ms ahead of time.time()
    os.utime(srv.ws.cas.path(orphan), (old, old))
    rep = remote.Dubd(url, "t" * 24).gc(min_age_s=0)
    assert rep["deleted"] >= 1 and not srv.ws.cas.exists(orphan)
    assert srv.gc_state["status"] == "done"


def test_direct_worker_calls_keep_the_pod_awake(cfg, ws, dubd, monkeypatch):
    """Experiments call workers directly; dubd's idle watchdog must see that activity."""
    url, srv = dubd
    state = WorkerState("fx", ["fake_tts"], cfg, ws.cas)
    httpd = serve_worker(state, "127.0.0.1", 0)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    wurl = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setenv("DUB_WORKERS", json.dumps({"fx": wurl}))
    state.submit("fake_tts", "tts.synthesize", {},
                 SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1"))  # fmt: skip
    assert srv._workers_busy()
    state.last_active -= 3600
    assert not srv._workers_busy()
    httpd.shutdown()


def test_a_heartbeat_file_keeps_the_pod_awake(dubd, tmp_path, monkeypatch):
    """Downloads and other work outside dubd (pod/busy.sh) touch a heartbeat file."""
    import os
    import time

    from dub.pod import server as server_mod

    _url, srv = dubd
    beat = tmp_path / "dub.busy"
    monkeypatch.setattr(server_mod, "BUSY_FILE", beat)
    assert not srv._heartbeat_busy()  # no file
    beat.touch()
    assert srv._heartbeat_busy()
    old = time.time() - server_mod.BUSY_FRESH_S - 5
    os.utime(beat, (old, old))
    assert not srv._heartbeat_busy()  # stale: the work ended without cleaning up


# -------------------------------------------------------------------- worker restarts


def test_a_down_worker_is_reported_as_unavailable(cfg, ws, monkeypatch):
    import socket

    with socket.socket() as s:  # a free port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("DUB_WORKERS", json.dumps({"fx": f"http://127.0.0.1:{port}"}))
    hcfg = _http_cfg(cfg)
    req = SynthReq(unit_id="u", text="x", lang="vi", speaker="S1")
    with pytest.raises(ProviderError) as e:
        asyncio.run(
            Executor(hcfg, ws.cas).run(hcfg.providers["fake_tts"], "tts.synthesize", req, {})
        )
    assert e.value.kind == "unavailable" and e.value.retryable


class _Proc:
    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode


def test_dubd_restarts_a_dead_worker_but_not_forever(cfg, tmp_path, monkeypatch):
    from dub.pod import envs as envs_mod
    from dub.pod.envs import EnvInfo

    mgr = EnvManager(cfg, tmp_path, tmp_path, tmp_path, log=lambda _m: None)
    e = EnvInfo("fx", ["fake_tts"], 7199, status="ready", proc=_Proc(None))
    launched = []

    def launch(env):
        launched.append(env.name)
        env.proc = _Proc(-9)  # dies again at once

    monkeypatch.setattr(mgr, "_launch", launch)
    monkeypatch.setattr(mgr, "_wait_ready", lambda env: setattr(env, "status", "ready"))
    assert mgr.check_worker(e, now=0.0) and launched == []  # alive: nothing to do
    e.proc = _Proc(-11)
    for i in range(envs_mod.MAX_RESTARTS):
        assert mgr.check_worker(e, now=float(i)) and e.status == "ready"
    assert len(launched) == envs_mod.MAX_RESTARTS
    assert not mgr.check_worker(e, now=10.0) and e.status == "failed"  # crash loop: given up
    # restarts older than the window no longer count
    e.status = "ready"
    assert mgr.check_worker(e, now=10.0 + envs_mod.RESTART_WINDOW_S)
    assert len(launched) == envs_mod.MAX_RESTARTS + 1


def test_ctx_waits_for_a_restarting_worker(cfg, ws, monkeypatch):
    from dub.core import ctx as ctx_mod
    from dub.core.ctx import Ctx

    monkeypatch.setattr(ctx_mod, "UNAVAILABLE_WAITS_S", (0.0, 0.0, 0.0))
    calls = {"n": 0}
    real_run = Executor.run

    async def flaky(self, m, op, req, params):
        calls["n"] += 1
        if calls["n"] <= 3:  # down for three attempts (more than the 2 generic retries)
            raise ProviderError("worker unreachable", kind="unavailable", retryable=True)
        return await real_run(self, m, op, req, params)

    monkeypatch.setattr(Executor, "run", flaky)
    from dub.core.router import Router
    from dub.core.trace import Tracer

    cx = Ctx(
        cfg=cfg, ws=ws, router=Router(cfg, overrides=[("tts.synthesize", ["fake_tts"])]),
        executor=Executor(cfg, ws.cas), tracer=Tracer(), job_id="j", facts={"tgt_lang": "vi"},
        log=lambda m: None,
    )  # fmt: skip
    req = SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1", target_ms=500)
    res = asyncio.run(cx.call("tts.synthesize", req, subject="u"))
    assert isinstance(res, SynthRes) and calls["n"] == 4


def test_cheap_calls_are_served_before_queued_batches(cfg, ws):
    # A 10 ms speaker embedding waited p50 1.7 s behind TTS batches on the drama.
    from dub.contracts.v1 import EmbedReq
    from dub.worker.server import _Task

    state = WorkerState("fx", ["fake_tts", "fake_diarize"], cfg, ws.cas)
    req = SynthReq(unit_id="u", text="xin chào", lang="vi", speaker="S1")
    state.queue = [
        _Task("fake_tts", "tts.synthesize", {}, req),
        _Task("fake_tts", "tts.synthesize", {}, req),
        _Task("fake_diarize", "audio.embed", {}, EmbedReq(audio_key="k.wav")),
    ]
    first = state._take()
    assert [t.op for t in first] == ["audio.embed"]
    assert state._take()[0].op == "tts.synthesize"  # then the queue in order


def _tts_limits(cfg: Config, **limits) -> Config:
    providers = dict(cfg.providers)
    m = providers["fake_tts"]
    providers["fake_tts"] = m.model_copy(update={"limits": m.limits.model_copy(update=limits)})
    return Config(cfg.root, cfg.dub, cfg.langpacks, providers)


def _tts_task(uid: str, target_ms: int | None = None, text: str = "xin chào", **params):
    from dub.worker.server import _Task

    req = SynthReq(unit_id=uid, text=text, lang="vi", speaker="S1", target_ms=target_ms)
    return _Task("fake_tts", "tts.synthesize", params, req)


def _ids(tasks) -> list[str]:
    return [t.req.unit_id for t in tasks]


def _mixed_lengths_queue():
    return [
        _tts_task("u0", 3000), _tts_task("u1", 500), _tts_task("px", 3000, x=1),
        _tts_task("u2", 8000), _tts_task("u3", 2800), _tts_task("u4", 3300),
        _tts_task("u5", 600), _tts_task("u6", 2500),
    ]  # fmt: skip


def test_batch_by_length_takes_the_oldest_call_and_the_closest_lengths(cfg, ws):
    # OmniVoice pads every line of a batch to the longest one: a 0.5 s line batched with an
    # 8 s one is mostly padding.
    state = WorkerState("fx", ["fake_tts"], _tts_limits(cfg, max_batch=4, batch_by_length=True),
                        ws.cas)  # fmt: skip
    state.queue = _mixed_lengths_queue()
    # 3000 ms: 2800 (200), 3300 (300), 2500 (500) beat 600 (2400), 500 (2500) and 8000 (5000);
    # px is as long but has other params
    assert _ids(state._take()) == ["u0", "u3", "u4", "u6"]
    assert _ids(state.queue) == ["u1", "px", "u2", "u5"]  # the rest keep their order
    assert _ids(state._take()) == ["u1", "u2", "u5"]  # then the oldest one left
    assert _ids(state._take()) == ["px"]


def test_batch_by_length_off_keeps_arrival_order(cfg, ws):
    state = WorkerState("fx", ["fake_tts"], _tts_limits(cfg, max_batch=4), ws.cas)
    state.queue = _mixed_lengths_queue()
    assert _ids(state._take()) == ["u0", "u1", "u2", "u3"]
    assert _ids(state.queue) == ["px", "u4", "u5", "u6"]


def test_batch_by_length_always_includes_the_oldest_call(cfg, ws):
    # A long line among short ones is not left waiting for a batch of its length.
    state = WorkerState("fx", ["fake_tts"], _tts_limits(cfg, max_batch=3, batch_by_length=True),
                        ws.cas)  # fmt: skip
    state.queue = [_tts_task("long", 9000)] + [_tts_task(f"s{i}", 500 + 50 * i) for i in range(6)]
    state.queue.append(_tts_task("long2", 8500))
    assert _ids(state._take()) == ["long", "s5", "long2"]
    assert _ids(state.queue) == ["s0", "s1", "s2", "s3", "s4"]


def test_batch_by_length_falls_back_to_characters_and_then_to_arrival_order(cfg, ws):
    state = WorkerState("fx", ["fake_tts"], _tts_limits(cfg, max_batch=3, batch_by_length=True),
                        ws.cas)  # fmt: skip
    state.queue = [
        _tts_task("c10", text="a" * 10), _tts_task("c2", text="a" * 2),
        _tts_task("ms", 10, text="a"), _tts_task("c9", text="a" * 9),
        _tts_task("c20", text="a" * 20),
    ]  # fmt: skip
    assert _ids(state._take()) == ["c10", "c2", "c9"]  # 9 and 2 characters are closest to 10
    # Calls without a length comparable to the oldest one's (none, or milliseconds against
    # characters) come after the others, in arrival order.
    state.queue = [
        _tts_task("first", 3000), _tts_task("none_a", text=""), _tts_task("near", 100),
        _tts_task("chars", text="a" * 3000), _tts_task("far", 9000), _tts_task("none_b", text=""),
    ]  # fmt: skip
    state.cfg = _tts_limits(state.cfg, max_batch=4)
    assert _ids(state._take()) == ["first", "none_a", "near", "far"]
    assert _ids(state.queue) == ["chars", "none_b"]


def test_batch_by_length_still_serves_cheap_calls_first(cfg, ws):
    from dub.contracts.v1 import EmbedReq
    from dub.worker.server import _Task

    bcfg = _tts_limits(cfg, max_batch=2, batch_by_length=True)
    state = WorkerState("fx", ["fake_tts", "fake_diarize"], bcfg, ws.cas)
    state.queue = [
        _tts_task("u0", 3000), _tts_task("u1", 500),
        _Task("fake_diarize", "audio.embed", {}, EmbedReq(audio_key="k.wav")),
        _tts_task("u2", 2900),
    ]  # fmt: skip
    assert [t.op for t in state._take()] == ["audio.embed"]
    assert _ids(state._take()) == ["u0", "u2"]
    assert _ids(state.queue) == ["u1"]


def test_candidate_only_envs_wait_for_a_pod_rented_for_them(tmp_path, monkeypatch):
    from dub.core.config import load_config
    from dub.pod.envs import CANDIDATE_ROOT, EnvManager

    cfg = load_config(None)
    assert cfg.providers["f5_vi_vivoice"].status == "candidate"
    monkeypatch.delenv("DUB_CANDIDATES", raising=False)
    envs = EnvManager(cfg, tmp_path, tmp_path, tmp_path).envs
    assert "f5" not in envs  # a normal pod: neither installed nor started
    assert "tts2" not in envs  # VieNeu, a candidate since 2026-12-02 (no route picks it)
    assert "khanhtts_omnivoice" in envs["tts"].providers  # shares an env: loaded on first use
    monkeypatch.setenv("DUB_CANDIDATES", "1")
    m = EnvManager(cfg, tmp_path, tmp_path, tmp_path)
    assert "f5" in m.envs and m.candidate_venvs == {"f5", "tts2"}
    assert CANDIDATE_ROOT.as_posix().startswith("/root")  # off the network volume


def test_providers_with_their_own_worker_keep_the_old_ports(tmp_path):
    from dub.core.config import load_config
    from dub.pod.envs import EnvManager, worker_ports

    cfg = load_config(None)
    ports = worker_ports(cfg)
    assert {w: p for w, (_, p) in ports.items() if w == ports[w][0]} == {
        "asr": 7101, "sep": 7102, "tts": 7103, "tts2": 7104, "emo": 7107, "f5": 7108,
        "ctc": 7109}  # fmt: skip
    assert ports["backcheck"] == ("asr", 7105) and ports["speaker"] == ("tts", 7106)
    assert ports["emo"] == ("emo", 7107)  # M13: a new worker takes the next port
    envs = EnvManager(cfg, tmp_path, tmp_path, tmp_path).envs
    assert envs["speaker"].providers == ["ecapa_cluster"] and envs["speaker"].venv == "tts"
    assert "ecapa_cluster" not in envs["tts"].providers


def test_several_videos_on_one_pod(dubd, tmp_path, demo_files):
    # `dub run A B --remote`: both are dubbed on the same pod, one analysis at a time
    import shutil

    from tests.conftest import copy_demo

    url, srv = dubd
    video = copy_demo(demo_files, tmp_path / "demo")
    other = video.with_name("second.mp4")
    shutil.copyfile(video, other)
    ws_dir = tmp_path / "laptop-ws"
    ws_dir.mkdir()
    remote.PodState(pod_id="local", url=url, token="t" * 24, gpu="none", ref="dev").save(ws_dir)
    rc = main(["run", str(video), str(other), "--to", "vi", "--fake", "--remote",
               "--workspace", str(ws_dir)])  # fmt: skip
    assert rc == 0
    assert (video.parent / "interview.dub" / "interview.vi.mp4").exists()
    assert (video.parent / "second.dub" / "second.vi.mp4").exists()
    assert len(srv.jobs.jobs) == 2 and all(j["status"] == "done" for j in srv.jobs.jobs.values())


def test_one_analysis_at_a_time_and_released_on_failure(cfg, tmp_path, monkeypatch):
    import time

    from dub.pod import server as server_mod

    ws = Workspace.open(tmp_path / "pod-ws")
    jobs = server_mod.Jobs(cfg, ws, EnvManager(cfg, tmp_path, ws.root, tmp_path), lambda: None)
    events: list[str] = []

    async def fake_run_job(cfg, ws, spec, *, overrides=None, log=print, phase_a_done=None, **_):
        events.append(f"start {spec.source_name}")
        time.sleep(0.2)
        events.append(f"analysed {spec.source_name}")
        phase_a_done()
        time.sleep(0.2)  # translating / voicing: the next analysis runs meanwhile
        raise RuntimeError("boom")  # a failed job must not hold the gate

    monkeypatch.setattr(server_mod, "run_job", fake_run_job)
    ids = [jobs.submit({"audio_key": "a" * 32 + ".m4a", "tgt_lang": "vi", "source_name": n})
           for n in ("A", "B", "C")]  # fmt: skip
    deadline = time.time() + 10
    while time.time() < deadline and any(jobs.jobs[i]["status"] != "error" for i in ids):
        time.sleep(0.05)
    assert all(jobs.jobs[i]["status"] == "error" for i in ids)
    # every analysis started only after the previous one ended
    order = [e.split()[0] for e in events]
    assert order == ["start", "analysed"] * 3


def test_a_job_sent_before_its_subtitles_were_read_gets_them_where_it_needs_them(
    cfg, tmp_path, monkeypatch, dubd
):
    """M19: the laptop reads the burned-in subtitles while the pod works; the job waits for
    them at the step that first needs them."""
    import time

    from dub.contracts.v1 import HardsubCue
    from dub.pod import server as server_mod

    ws = Workspace.open(tmp_path / "pod-ws2")
    jobs = server_mod.Jobs(cfg, ws, EnvManager(cfg, tmp_path, ws.root, tmp_path), lambda: None)
    got: dict[str, object] = {}

    async def fake_run_job(cfg, ws, spec, *, hardsubs_wait=None, **_):
        got["before"] = list(spec.hardsubs)
        got["cues"] = hardsubs_wait() if hardsubs_wait else "no wait"
        raise RuntimeError("stop here")

    monkeypatch.setattr(server_mod, "run_job", fake_run_job)
    body = {"audio_key": "a" * 32 + ".m4a", "tgt_lang": "vi", "source_name": "x"}
    job_id = jobs.submit({**body, "hardsubs_pending": True})
    time.sleep(0.2)
    assert "cues" not in got  # waiting
    cue = HardsubCue(start_ms=0, end_ms=900, text="你好", conf=0.9)
    assert jobs.set_hardsubs(job_id, [cue]) and not jobs.set_hardsubs("nobody", [cue])
    deadline = time.time() + 5
    while time.time() < deadline and jobs.jobs[job_id]["status"] != "error":
        time.sleep(0.05)
    assert got == {"before": [], "cues": [cue]}
    jobs.submit(body)  # subtitles known when sent: no wait
    deadline = time.time() + 5
    while time.time() < deadline and got["cues"] != "no wait":
        time.sleep(0.05)
    assert got["cues"] == "no wait"
    # the route: subtitles for a job that waits for none
    url, _srv = dubd
    with pytest.raises(remote.RemoteError, match="404"):
        remote.Dubd(url, "t" * 24).hardsubs("abcdef123456", [cue.model_dump()])


def test_a_job_ended_by_a_cancellation_is_an_error_not_running_for_ever(cfg, tmp_path, monkeypatch):
    import asyncio
    import time

    from dub.pod import server as server_mod

    ws = Workspace.open(tmp_path / "pod-ws3")
    jobs = server_mod.Jobs(cfg, ws, EnvManager(cfg, tmp_path, ws.root, tmp_path), lambda: None)

    async def fake_run_job(cfg, ws, spec, **_):
        raise asyncio.CancelledError()

    monkeypatch.setattr(server_mod, "run_job", fake_run_job)
    job_id = jobs.submit({"audio_key": "a" * 32 + ".m4a", "tgt_lang": "vi", "source_name": "x"})
    deadline = time.time() + 5
    while time.time() < deadline and jobs.jobs[job_id]["status"] in ("queued", "running"):
        time.sleep(0.05)
    assert jobs.jobs[job_id]["status"] == "error" and jobs.running() == 0
    assert "CancelledError" in jobs.jobs[job_id]["error"]


def test_the_laptop_reads_a_videos_subtitles_once_and_caches_them(tmp_path, monkeypatch):
    import threading
    import time

    from dub import hardsubs_ocr, runner
    from dub.contracts.v1 import HardsubCue

    calls = []

    def slow(video, log=print):
        calls.append(video)
        time.sleep(0.2)
        return [HardsubCue(start_ms=0, end_ms=900, text="你好", conf=0.9)]

    monkeypatch.setattr(hardsubs_ocr, "available", lambda: True)
    monkeypatch.setattr(hardsubs_ocr, "burned_subtitles", slow)
    ws = Workspace.open(tmp_path / "ws")
    opts = runner.RunOptions(video=tmp_path / "v.mp4", tgt="vi", src="zh", remote=True)
    key = "b" * 32 + ".m4a"
    assert runner.hardsubs_known(ws, opts, key) is None  # to be read
    futs = []

    def start() -> None:
        futs.append(runner.hardsubs_in_background(ws, opts, key, lambda m: None))

    threads = [threading.Thread(target=start) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(f) for f in futs}) == 1 and futs[0].result()[0].text == "你好"
    assert len(calls) == 1  # three languages at once: one OCR
    assert runner.hardsubs_known(ws, opts, key)[0].text == "你好"  # cached
    assert runner.hardsubs_known(ws, runner.RunOptions(video=opts.video, tgt="vi", src="en"),
                                 key) == []  # fmt: skip


def test_two_threads_never_load_models_at_once(monkeypatch):
    import threading
    import time as _time

    from dub.worker import server as ws

    active, peak = [0], [0]

    class Slow:
        def __init__(self, m):
            pass

        def load(self, ctx):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            _time.sleep(0.05)
            active[0] -= 1

    monkeypatch.setattr(ws.importlib, "import_module", lambda name: type("M", (), {"C": Slow}))
    state = ws.WorkerState.__new__(ws.WorkerState)
    manifest = type("Man", (), {"impl": "x:C", "params": {}})()
    state.cfg = type("Cfg", (), {"providers": {"a": manifest}})()
    monkeypatch.setattr(ws.WorkerState, "ctx", lambda self, pid, params: None)
    threads = [threading.Thread(target=state._create, args=("a",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


def test_no_gpu_in_stock_tries_the_list_again_until_one_is():
    calls = []

    class Api:
        def create_pod(self, body):
            calls.append(body["gpu"])
            if len(calls) < 5:  # two rounds of two GPUs out of stock, then one
                raise remote.RemoteError("HTTP 400: There are no longer any instances available")
            return {"id": "p1"}

    clock = [0.0]
    pod, gpu = remote.create_with_retry(
        Api(), lambda g: {"gpu": g}, ["A", "B"], wait_minutes=15, retry_s=60,
        log=lambda _: None, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
        now=lambda: clock[0],
    )  # fmt: skip
    assert pod == {"id": "p1"} and gpu == "A" and calls == ["A", "B", "A", "B", "A"]
    assert clock[0] == 120  # waited twice, billed nothing

    class Never:
        def create_pod(self, body):
            raise remote.RemoteError("no longer any instances available")

    clock[0] = 0.0
    with pytest.raises(remote.RemoteError, match="tried 3 time"):
        remote.create_with_retry(Never(), lambda g: {"gpu": g}, ["A"], wait_minutes=2,
                                 retry_s=60, log=lambda _: None,
                                 sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                                 now=lambda: clock[0])  # fmt: skip

    class Broken:
        def create_pod(self, body):
            raise remote.RemoteError("HTTP 401: bad key")

    with pytest.raises(remote.RemoteError, match="401"):  # not a stock problem: at once
        remote.create_with_retry(Broken(), lambda g: {"gpu": g}, ["A"], 15, 60,
                                 log=lambda _: None, sleep=lambda s: None)  # fmt: skip


def test_a_run_that_needs_the_cache_rents_with_the_volume_only(tmp_path):
    from dub.runner import RunOptions, needs_cache
    from dub.store import Workspace

    cfg = remote.PodConfig(image="img", gpus=["A", "L4"], volume_id="vol1",
                           data_center="EU-RO-1", slow_gpus=["L4"])  # fmt: skip
    assert remote.placements(cfg, cfg.gpus, anywhere=False) == [("A", True), ("L4", True)]
    cfg.force_anywhere = True  # dub up --anywhere does not override a run's need
    assert remote.placements(cfg, cfg.gpus, anywhere=False) == [("A", True), ("L4", True)]

    ws = Workspace.open(tmp_path / "ws")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    st = video.stat()
    key = "a" * 32 + ".m4a"
    (ws.root / "sources.json").write_text(json.dumps({str(video.resolve()): {
        "size": st.st_size, "mtime_ns": st.st_mtime_ns, "audio_key": key, "v": 2}}))  # fmt: skip
    opts = RunOptions(video=video, tgt="vi")
    assert needs_cache(ws, opts) is None  # a first dub: any data center
    from dub.edits import EditStore

    EditStore.for_job(ws.root, key, "vi").add("u1", "text", "Xin chào.")
    assert "re-render" in needs_cache(ws, opts)
    assert "series" in needs_cache(ws, RunOptions(video=tmp_path / "other.mp4", tgt="vi",
                                                  series="Phim A"))  # fmt: skip


def test_the_laptop_waits_out_a_network_drop_but_not_an_error_of_the_pod():
    import urllib.error

    from dub.runner import patient

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("getaddrinfo failed")
        return "ok"

    slept: list[float] = []
    assert patient(flaky, lambda _: None, sleep=slept.append) == "ok" and slept == [5.0, 10.0]

    def refused():
        raise remote.RemoteError("HTTP 404: no such job")

    with pytest.raises(remote.RemoteError):  # the pod answered: not a network drop
        patient(refused, lambda _: None, sleep=slept.append)


def test_the_boot_download_is_bounded_and_a_pod_that_never_answers_is_given_up(monkeypatch):
    cfg = remote.PodConfig(image="img", gpus=["A"], volume_id=None, data_center=None)
    cmd = remote.pod_body(cfg, "A", "abc123", "tok", claude_secret=False)["cmd"][0]
    assert "--max-time" in cmd and "for i in" in cmd and "bash /tmp/dub-bootstrap.sh" in cmd
    clock = [0.0]
    monkeypatch.setattr(remote.time, "time", lambda: clock[0])
    monkeypatch.setattr(remote.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(remote.Dubd, "health", lambda self: None)
    state = remote.PodState(pod_id="p", url="http://x", token="t", gpu="g", ref="r")
    with pytest.raises(remote.PodStuck, match="did not answer in 15 min"):
        remote.wait_ready(state, lambda _: None, wait_minutes=45)
    assert 15 * 60 < clock[0] < 16 * 60  # given up at 15 minutes, not 45


def test_the_software_can_live_on_the_pods_own_disk_and_the_workspace_on_the_volume():
    from dub import exp

    cfg = remote.PodConfig(image="img", gpus=["A"], volume_id="vol1", data_center="EU-RO-1",
                           software_on_volume=False)  # fmt: skip
    body = remote.pod_body(cfg, "A", "abc123", "tok", claude_secret=False)
    assert body["mounts"]["network"][0]["volumeId"] == "vol1" and body["disk"] == 150
    assert body["env"]["DUB_ROOT"] == "/root/dub"
    assert body["env"]["DUB_VOLUME_WS"] == "/workspace/dub/ws"
    anywhere = remote.pod_body(cfg, "A", "abc123", "tok", claude_secret=False, volume=False)
    assert anywhere["env"]["DUB_ROOT"] == "/root/dub" and "DUB_VOLUME_WS" not in anywhere["env"]
    cfg.software_on_volume = True  # as before: everything under /workspace/dub
    assert "DUB_ROOT" not in remote.pod_body(cfg, "A", "abc123", "tok", claude_secret=False)["env"]
    cmd = exp.start_command("experiments/x.py", [], "/root/dub/logs/x.log", "/root/dub")
    assert cmd.startswith("cd /root/dub/repo && DUB_EXP_DATA=/root/dub/experiments")
    assert "/root/dub/repo" in exp.put_command("results/x.json", "/root/dub")


def test_a_worker_log_write_that_fails_does_not_fail_the_call():
    """M19: a full disk under the worker's log loses the log line, not the call."""
    from dub.worker.server import SafeStream

    class Full:
        encoding = "utf-8"

        def write(self, s):
            raise OSError(122, "Disk quota exceeded")

        def flush(self):
            raise OSError(122, "Disk quota exceeded")

        def fileno(self):
            return 2

    s = SafeStream(Full())
    assert s.write("  0%|          | 0/207") == len("  0%|          | 0/207")
    s.flush()
    print("traceback text", file=s, flush=True)
    assert s.fileno() == 2 and s.encoding == "utf-8" and s.writable()
