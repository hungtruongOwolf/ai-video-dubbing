"""How long the job's store operations take on the network volume and on the container disk.
(M19, 2026-12-03)

A fresh job stores ~15 000 results and writes as many files through `Memo` and `CAS`; this
times those exact operations, 300 times each, one at a time, on the volume (MooseFS) and on
the pod's own disk. docs/m19-speed.md ("The network volume on the event loop") has the result
of pod D: storing a result 29.4 ms on the volume against 0.86 ms locally.

Pod (any env, the repo's src on the path):
    cd /workspace/dub/repo && ../envs/core/bin/python experiments/store_latency.py
"""

from __future__ import annotations

import shutil
import statistics as st
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dub.store.cas import CAS  # noqa: E402
from dub.store.memo import Memo  # noqa: E402

N = 300
RESULT = {"op": "audio.trim", "provider": "local:x", "subject": "u1",
          "result": {"audio_key": "a" * 32 + ".wav", "dur_ms": 1234}}  # fmt: skip


def stats(xs: list[float]) -> str:
    mean, p50 = st.mean(xs) * 1000, st.median(xs) * 1000
    p95 = sorted(xs)[int(len(xs) * 0.95)] * 1000
    return f"mean {mean:6.2f} ms  p50 {p50:6.2f}  p95 {p95:6.2f}"


def main() -> None:
    for name, root in (("volume", Path("/workspace/dub/storebench")),
                       ("local", Path("/tmp/storebench"))):  # fmt: skip
        shutil.rmtree(root, ignore_errors=True)
        memo, cas = Memo(root / "memo"), CAS(root / "cas")
        miss, put, hit, exists = [], [], [], []
        for _ in range(N):
            k = uuid.uuid4().hex
            t = time.perf_counter()
            memo.get(k)
            miss.append(time.perf_counter() - t)
            t = time.perf_counter()
            memo.put(k, RESULT)
            put.append(time.perf_counter() - t)
            t = time.perf_counter()
            memo.get(k)
            hit.append(time.perf_counter() - t)
            t = time.perf_counter()
            cas.exists(k + ".wav")
            exists.append(time.perf_counter() - t)
        for what, xs in (("memo.get miss", miss), ("memo.put", put), ("memo.get hit", hit),
                         ("cas.exists", exists)):  # fmt: skip
            print(f"{name:6s} {what:14s} {stats(xs)}", flush=True)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
