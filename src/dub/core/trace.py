"""Timeline trace in Chrome Trace Event format. Open `trace.json` at https://ui.perfetto.dev.

Each lane ("gpu · tts", "llm", "cpu", ...) is shown as a thread. Calls that overlap on the
same lane are put on numbered sub-lanes ("llm #2") so the picture shows real parallelism.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.t0_unix = time.time()  # wall clock of ts=0, to line up GPU samples (gpu.csv)
        self.events: list[dict[str, Any]] = []
        self._lanes: dict[str, int] = {}
        self._busy: dict[int, bool] = {}
        self._named: set[int] = set()  # sub-lanes whose name is in the trace already
        self._lock = threading.Lock()

    def now_us(self) -> float:
        return (time.perf_counter() - self.t0) * 1e6

    def _acquire(self, lane: str) -> int:
        with self._lock:
            base = self._lanes.setdefault(lane, (len(self._lanes) + 1) * 100)
            slot = 0
            while self._busy.get(base + slot):
                slot += 1
            tid = base + slot
            self._busy[tid] = True
            # a set, not a scan of the events: a job records ~20 000 spans, and every span
            # started on the event loop scanned the list for its sub-lane's name (M19)
            if tid not in self._named:
                self._named.add(tid)
                name = lane if slot == 0 else f"{lane} #{slot + 1}"
                self.events.append(
                    {"ph": "M", "pid": 1, "tid": tid, "name": "thread_name", "args": {"name": name}}
                )
            return tid

    def _release(self, tid: int) -> None:
        with self._lock:
            self._busy[tid] = False

    @contextmanager
    def span(self, name: str, lane: str, args: dict[str, Any] | None = None):
        tid = self._acquire(lane)
        start = self.now_us()
        try:
            yield
        finally:
            dur = self.now_us() - start
            self._release(tid)
            with self._lock:
                self.events.append(
                    {
                        "ph": "X",
                        "pid": 1,
                        "tid": tid,
                        "name": name,
                        "ts": start,
                        "dur": dur,
                        "args": args or {},
                    }
                )

    def instant(self, name: str, lane: str, args: dict[str, Any] | None = None) -> None:
        tid = self._acquire(lane)
        self._release(tid)
        with self._lock:
            self.events.append(
                {
                    "ph": "i",
                    "s": "t",
                    "pid": 1,
                    "tid": tid,
                    "name": name,
                    "ts": self.now_us(),
                    "args": args or {},
                }
            )

    def save(self, path: Path) -> None:
        meta = {"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "dub"}}
        Path(path).write_text(
            json.dumps(
                {
                    "traceEvents": [meta, *self.events],
                    "displayTimeUnit": "ms",
                    "otherData": {"t0_unix": self.t0_unix},
                }
            ),
            encoding="utf-8",
        )


class LoopLag:
    """How long a job's event loop was held up: a task wakes every `period` seconds and adds up
    how late it woke beyond `grace`. Every call the job dispatches (worker calls, CPU steps,
    LLM calls) waits while the loop is held, by blocking work on it or by a backlog of
    callbacks. M19: a fresh job stored ~15 000 results on the network volume from the loop,
    29 ms each."""

    def __init__(self, period: float = 0.05, grace: float = 0.005):
        self.period, self.grace = period, grace
        self.held_s = 0.0
        self.max_s = 0.0
        self.stalls = 0
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t = loop.time()
            await asyncio.sleep(self.period)
            late = loop.time() - t - self.period
            if late > self.grace:
                self.held_s += late
                self.max_s = max(self.max_s, late)
                self.stalls += 1

    def start(self) -> LoopLag:
        self._task = asyncio.get_running_loop().create_task(self._run())
        return self

    def stop(self) -> dict[str, float]:
        if self._task is not None:
            self._task.cancel()
        return {"held_s": round(self.held_s, 1), "max_ms": round(self.max_s * 1000, 1),
                "stalls": self.stalls}  # fmt: skip
