"""Ctx: the single doorway every pipeline step goes through.

`await cx.call(op, req)`:
  1. routes the op to a chain of providers (RouteTrace);
  2. computes the call key from (op, provider, version, params, seed, request);
  3. returns the memoized result if the key already exists (cache hit);
  4. otherwise runs the provider, stores the result, and returns it;
  5. on a classified provider error, waits and retries (usage limits) or falls back to the
     next provider in the chain.

`await cx.local(op, fn, req, ResType)` does the same for pure CPU functions in `dub.ops`.

Because everything is memoized, re-running a job only executes what is missing. That gives
resume-after-crash, cheap edits and "what changed?" for free.

Single flight (M5): when two calls with the same key are in flight at once (two jobs on the
pod dubbing the same video into two languages, or a line voiced ahead and then voiced for
real), the second waits for the first and reads its stored result instead of computing it
again.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import importlib
import inspect
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from dub.contracts import v1
from dub.core import cpus
from dub.core.config import Config, ProviderManifest
from dub.core.executor import Executor
from dub.core.keys import call_key, hash_bytes
from dub.core.provider_api import ProviderError
from dub.core.router import Router
from dub.core.trace import Tracer
from dub.store import Workspace
from dub.store.gc import cas_keys

T = TypeVar("T", bound=BaseModel)

OP_RESULT: dict[str, type[BaseModel]] = {op: res for op, (_req, res) in v1.OPS.items()}
LANES = {
    "audio.separate": "gpu · separate",
    "asr.transcribe": "gpu · asr",
    "asr.backcheck": "gpu · asr",
    "asr.confirm": "gpu · asr",
    "text.boundaries": "gpu · tts",
    "audio.diarize": "gpu · diarize",
    "audio.embed": "gpu · tts",
    "mt.context": "llm",
    "mt.translate": "llm",
    "mt.rewrite": "llm",
    "mt.check_short": "llm",
    "text.speakers": "llm",
    "tts.synthesize": "gpu · tts",
}

# Waits for a worker that went down (dubd restarts it; loading the models takes 1-3 min).
UNAVAILABLE_WAITS_S = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 60.0, 60.0)


# Calls in flight in this process, by key: jobs run in their own threads and event loops.
_INFLIGHT: dict[str, concurrent.futures.Future] = {}
_INFLIGHT_LOCK = threading.Lock()


def _release(key: str) -> None:
    with _INFLIGHT_LOCK:
        f = _INFLIGHT.pop(key, None)
    if f is not None and not f.done():
        f.set_result(None)


@dataclass
class CallStat:
    op: str
    provider: str
    subject: str | None
    key: str
    hit: bool
    started_at: float
    dur_ms: float


CRLF, LF = bytes([13, 10]), bytes([10])


@functools.cache
def _module_hash(module: str) -> str:
    mod = sys.modules.get(module) or importlib.import_module(module)
    path = inspect.getsourcefile(mod)
    if not path:
        return "unknown"
    # Normalise line endings so a Windows checkout and a Linux pod agree on the key.
    return hash_bytes(Path(path).read_bytes().replace(CRLF, LF))[:12]


def _impl_version(m: ProviderManifest, envs_dir: Path | None = None) -> str:
    """`impl_version: auto` = hash of the adapter's source file (handy for cheap providers).
    Expensive providers keep a manual version so editing a comment does not redo hours of GPU.

    The pinned versions of the manifest's `libs` (from the worker env's requirements, e.g.
    pod/envs/sep.txt) are part of it too: upgrading audio-separator or faster-whisper redoes
    their results even when nobody remembers to bump impl_version."""
    v = (
        _module_hash(m.impl.split(":")[0])
        if m.impl_version == "auto" and m.impl
        else m.impl_version
    )
    if m.libs and m.env and envs_dir is not None:
        pins = _env_pins(envs_dir / f"{m.env}.txt")
        v += "+" + hash_bytes(";".join(pins.get(_pkg(lib), lib) for lib in m.libs).encode())[:8]
    return v


def _pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@functools.cache
def _env_pins(path: Path) -> dict[str, str]:
    """package -> its requirement line ("omnivoice==0.2.1") in a worker env file."""
    pins: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            # "#nodeps: pkg==1.0": installed without its dependencies (pod/setup_env.sh)
            line = line.removeprefix("#nodeps:")
            spec = line.split("#", 1)[0].strip()
            if spec:
                pins[_pkg(re.split(r"[\[<>=!~ ;]", spec, maxsplit=1)[0])] = spec
    return pins


class Ctx:
    def __init__(
        self,
        *,
        cfg: Config,
        ws: Workspace,
        router: Router,
        executor: Executor,
        tracer: Tracer,
        job_id: str,
        facts: dict[str, Any],
        log: Callable[[str], None] = print,
        fresh: bool = False,
        params: dict[str, dict[str, Any]] | None = None,
    ):
        self.cfg = cfg
        self.ws = ws
        self.router = router
        self.executor = executor
        self.tracer = tracer
        self.job_id = job_id
        self.facts = facts
        self.log = log
        # benchmarks: ignore results stored before this job (results of this job are reused)
        self.fresh = fresh
        self._mine: set[str] = set()
        self.overrides = params or {}  # --param provider.key=value, part of the call keys
        # M19: CPU steps at once, from the container's CPU quota (dub.core.cpus): waiting for a
        # slot holds no thread (the job's threads also wait on the model workers)
        tp = cfg.dub.throughput
        self.cpu_slots = asyncio.Semaphore(
            tp.cpu_steps_in_flight or cpus.cpu_step_slots(cpus.effective_cpus())
        )
        self.routes: list[v1.RouteTrace] = []
        self.stats: list[CallStat] = []
        self._prompt_cache: dict[str, str] = {}

    # ------------------------------------------------------------ helpers
    def prompt_hash(self, name: str) -> str:
        """The hash of a prompt file (what a request carries when it names a prompt)."""
        return self._prompt_hash(name)

    def _prompt_hash(self, name: str) -> str:
        if name not in self._prompt_cache:
            text = (self.cfg.prompts_dir / name).read_text(encoding="utf-8")
            self._prompt_cache[name] = hash_bytes(text.encode("utf-8"))
        return self._prompt_cache[name]

    def _prompt_params(
        self, m: ProviderManifest, op: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """The op's prompt file and hash. A prompt registered as "op+param" is one the op
        reads only with that param on: its hash joins the key only then, so the keys of runs
        with the param off do not change."""
        out: dict[str, Any] = {}
        name = m.prompt_files.get(op)
        if name:
            out = {"prompt_file": name, "prompt_hash": self._prompt_hash(name)}
        for entry, extra in m.prompt_files.items():
            base, _, flag = entry.partition("+")
            if flag and base == op and (params or {}).get(flag):
                out[f"prompt_hash+{flag}"] = self._prompt_hash(extra)
        return out

    def _lookup(self, key: str) -> dict[str, Any] | None:
        if self.fresh and key not in self._mine:
            return None
        cached = self.ws.memo.get(key)
        if cached is None:
            return None
        if not all(self.ws.cas.exists(k) for k in cas_keys(cached.get("result"))):
            return None  # a referenced file was deleted: recompute
        return cached

    async def _lookup_or_claim(self, key: str) -> dict[str, Any] | None:
        """The stored result, or None when this caller now owns computing it (it must call
        `_release(key)` when done, stored or not)."""
        while True:
            # M19: in a thread: on the network volume a lookup is a round trip (3-14 ms), and
            # the event loop that dispatches every call of the job must not wait on it
            cached = await asyncio.to_thread(self._lookup, key)
            if cached is not None:
                return cached
            with _INFLIGHT_LOCK:
                pending = _INFLIGHT.get(key)
                if pending is None:
                    _INFLIGHT[key] = concurrent.futures.Future()
                    return None
            # shield: a waiter that is cancelled (its job stopped) must not cancel the shared
            # future, which the owner and every other waiter still use
            await asyncio.shield(asyncio.wrap_future(pending))
            done = await asyncio.to_thread(self._stored, key)  # by the other caller
            if done is not None:
                return done
            # the other caller failed: claim it and try ourselves

    def _stored(self, key: str) -> dict[str, Any] | None:
        """The result another caller stored (even in a fresh run), with its files."""
        done = self.ws.memo.get(key)
        if done is not None and all(self.ws.cas.exists(k) for k in cas_keys(done["result"])):
            return done
        return None

    async def _store(self, key: str, value: dict[str, Any]) -> None:
        """Store a result off the event loop (a write to the volume took 29 ms, p95 50 ms)."""
        await asyncio.to_thread(self.ws.memo.put, key, value)

    def _record(self, op, provider, subject, key, hit, started_at, dur_ms) -> None:
        self.stats.append(CallStat(op, provider, subject, key, hit, started_at, dur_ms))

    def params_for(self, m: ProviderManifest, op: str) -> dict[str, Any]:
        """Manifest params, the manifest's params for this op, the profile's overrides, the
        run's --param overrides, then prompt hashes."""
        params = {
            **m.params,
            **m.op_params.get(op, {}),
            **self.router.profile.params.get(m.id, {}),
            **self.overrides.get(m.id, {}),
        }
        return {**params, **self._prompt_params(m, op, params)}

    # ------------------------------------------------------------ provider calls
    async def call(
        self,
        op: str,
        req: BaseModel | Callable[[ProviderManifest], BaseModel],
        *,
        facts: dict[str, Any] | None = None,
        subject: str | None = None,
        seed: int = 0,
    ) -> Any:
        """`req` may be a function of the chosen provider's manifest, because some request
        fields depend on its capabilities (e.g. target_ms only for "exact" TTS engines)."""
        res_type = OP_RESULT[op]
        lane = LANES.get(op, op)
        trace = self.router.route(op, {**self.facts, **(facts or {})}, subject)
        self.routes.append(trace)
        errors: list[str] = []
        causes: list[str] = []

        for pid in trace.chain:
            m = self.cfg.providers[pid]
            req_m = req(m) if callable(req) else req
            params = self.params_for(m, op)
            key = call_key(
                op=op,
                provider=pid,
                impl_version=_impl_version(m, self.cfg.root.parent / "pod" / "envs"),
                weights_rev=m.weights_rev,
                params=params,
                seed=seed,
                request=req_m,
            )
            cached = await self._lookup_or_claim(key)
            if cached is not None:
                self.tracer.instant(f"{op} (cache)", lane, {"provider": pid, "subject": subject})
                self._record(op, pid, subject, key, True, time.time(), 0.0)
                return res_type.model_validate(cached["result"])
            try:
                res = await self._compute(
                    m, op, req_m, params, lane, pid, subject, key, errors, causes
                )
            finally:
                _release(key)  # after the result is stored, or after the provider gave up
            if res is not None:
                return res

        raise ProviderError(
            f"All providers failed for {op} ({subject or 'job'}): " + " | ".join(errors),
            kind="crash",
            causes=causes,
        )

    async def _compute(self, m, op, req_m, params, lane, pid, subject, key, errors, causes=None):
        """Run one provider (retries, usage-limit pauses) and store the result; None when it
        failed (the error is appended to `errors`)."""
        res_type = OP_RESULT[op]
        waits = (
            list(m.on_error.retry_wait_s) if m.on_error.usage_limit == "pause_then_retry" else []
        )
        retries = [2.0, 8.0]  # transient failures (GPU memory shared by workers, network)
        # a worker that went down is restarted by dubd and reloads its models (1-3 min)
        down_waits = list(UNAVAILABLE_WAITS_S)
        while True:
            started, t0 = time.time(), time.perf_counter()
            try:
                with self.tracer.span(op, lane, {"provider": pid, "subject": subject}):
                    res = await self.executor.run(m, op, req_m, params)
                break
            except ProviderError as e:
                if e.kind == "usage_limit" and waits:
                    wait = waits.pop(0)
                    self.log(f"[{pid}] usage limit reached, pausing {wait:.0f}s then retrying")
                    await asyncio.sleep(wait)
                    continue
                if e.kind == "unavailable" and down_waits:
                    wait = down_waits.pop(0)
                    self.log(f"[{pid}] worker down, retrying {op} in {wait:.0f}s")
                    await asyncio.sleep(wait)
                    continue
                if e.retryable and e.kind not in ("usage_limit", "unavailable") and retries:
                    wait = retries.pop(0)
                    self.log(f"[{pid}] {op} failed ({e.kind}), retrying in {wait:.0f}s")
                    await asyncio.sleep(wait)
                    continue
                errors.append(f"{pid}: [{e.kind}] {e}")
                if causes is not None:
                    causes.append(e.kind)
                self.log(f"[{pid}] {op} failed ({e.kind}): {e}")
                return None
        dur_ms = (time.perf_counter() - t0) * 1000
        if not isinstance(res, res_type):
            res = res_type.model_validate(res.model_dump())
        self._mine.add(key)
        await self._store(
            key,
            {"op": op, "provider": pid, "subject": subject, "result": res.model_dump(mode="json")},
        )
        self._record(op, pid, subject, key, False, started, dur_ms)
        return res

    async def free_models(self, ops: list[str], keep_ops: list[str]) -> list[str]:
        """Unload the providers that served `ops` in this job, unless one of `keep_ops` would
        route to them (e.g. Whisper is both the source ASR and the back-check of an en dub)."""
        keep: set[str] = set()
        for op in keep_ops:
            try:
                keep.update(self.router.route(op, dict(self.facts)).chain[:1])  # first choice
            except Exception:  # noqa: BLE001 - an op without providers keeps nothing
                pass
        used = {st.provider for st in self.stats if st.op in ops} - keep
        freed = []
        for pid in sorted(used):
            m = self.cfg.providers.get(pid)
            if m is not None and await self.executor.unload(m):
                freed.append(pid)
        return freed

    # ------------------------------------------------------------ local CPU steps
    async def local(
        self,
        op: str,
        fn: Callable[..., T],
        req: BaseModel,
        res_type: type[T],
        *,
        subject: str | None = None,
        with_cas: bool = True,
    ) -> T:
        """Memoized CPU step. The key includes a hash of the function's module source, so
        editing the code of a step re-runs it (and only what depends on its output)."""
        provider = f"local:{fn.__module__}.{fn.__name__}"
        key = call_key(
            op=op,
            provider=provider,
            impl_version=_module_hash(fn.__module__),
            weights_rev=None,
            params={},
            seed=0,
            request=req,
        )
        cached = await self._lookup_or_claim(key)
        if cached is not None:
            self.tracer.instant(f"{op} (cache)", "cpu", {"subject": subject})
            self._record(op, provider, subject, key, True, time.time(), 0.0)
            return res_type.model_validate(cached["result"])
        try:
            args = (req, self.ws.cas) if with_cas else (req,)
            async with self.cpu_slots:
                started, t0 = time.time(), time.perf_counter()
                with self.tracer.span(op, "cpu", {"subject": subject}):
                    res = await asyncio.to_thread(fn, *args)
            dur_ms = (time.perf_counter() - t0) * 1000
            self._mine.add(key)
            await self._store(
                key,
                {
                    "op": op,
                    "provider": provider,
                    "subject": subject,
                    "result": res.model_dump(mode="json"),
                },
            )
        finally:
            _release(key)
        self._record(op, provider, subject, key, False, started, dur_ms)
        return res

    # ------------------------------------------------------------ bookkeeping
    def flush_stats(self) -> None:
        self.ws.db.add_spans(
            [
                (
                    self.job_id,
                    s.op,
                    s.provider,
                    s.subject,
                    s.key,
                    int(s.hit),
                    s.started_at,
                    s.dur_ms,
                )
                for s in self.stats
            ]
        )
        # M19: the job's call keys on the volume as well: the pod's job database lives in /tmp
        # and goes with the pod, so `dub run`'s clean-up of a video dubbed on an earlier pod
        # found nothing of it
        from dub.store.gc import CALLS_FILE

        path = self.ws.root / "jobs" / self.job_id / CALLS_FILE
        try:
            old = set(path.read_text(encoding="utf-8").split()) if path.exists() else set()
            path.parent.mkdir(parents=True, exist_ok=True)
            keys = sorted(old | {s.key for s in self.stats})
            path.write_text("".join(k + "\n" for k in keys), encoding="utf-8")
        except OSError as e:
            self.log(f"[dub] the job's call keys were not saved: {e}")
