"""Is the network volume what makes the CPU steps slow? (M19, 2026-12-03)

With the CPU quota fixed (no throttling left), a fresh dub of the 38-minute drama still spent
0.61-0.71 s per audio.trim (read a take from the CAS, cut it, write the result back), against
0.27 s on the two fastest pods. Every CPU step reads and writes small WAVs through the CAS on
the network volume (MooseFS). Here the same pattern runs on the volume and on the container
disk, one at a time and 15 at once (the job's CPU slots):

  read      read one take (a real CAS file of the job)
  put       write it under a new key: temp file, mkdir of the shard, rename (CAS.put_bytes)
  trim      read + cut 10% off each end with soundfile + put (what audio.trim does)

Pod (any env with soundfile; the repo's src on the path):
    cd /workspace/dub/repo && ../envs/asr/bin/python experiments/cas_io_bench.py \\
        ../ws/jobs/<job> [--n 200]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dub.store.cas import CAS  # noqa: E402


def takes(job: Path, ws_cas: CAS, n: int) -> list[Path]:
    rows = json.loads((job / "units.json").read_text(encoding="utf-8"))
    out = []
    for r in rows:
        p = r.get("placement")
        if p and p["variant"] != "original" and ws_cas.exists(p["audio_key"]):
            out.append(ws_cas.path(p["audio_key"]))
        if len(out) >= n:
            break
    return out


def run(arm: str, cas: CAS, srcs: list[bytes], workers: int) -> dict:
    import numpy as np
    import soundfile as sf

    def one(data: bytes) -> tuple[float, float, float]:
        salt = uuid.uuid4().bytes  # a new key every time: never a "the key exists" shortcut
        t0 = time.perf_counter()
        key = cas.put_bytes(data + salt, ".bin")
        t1 = time.perf_counter()
        back = cas.read_bytes(key)
        t2 = time.perf_counter()
        x, sr = sf.read(io.BytesIO(back[: -len(salt)]), dtype="float32")
        cut = x[len(x) // 10 : len(x) - len(x) // 10]
        buf = io.BytesIO()
        sf.write(buf, np.ascontiguousarray(cut), sr, format="WAV")
        cas.put_bytes(buf.getvalue() + salt, ".wav")
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, srcs))
    wall = time.perf_counter() - t0

    def ms(i: int) -> float:
        return round(sum(r[i] for r in res) / len(res) * 1000, 1)

    return {"arm": arm, "workers": workers, "files": len(srcs),
            "put_ms": ms(0), "read_ms": ms(1), "trim_ms": ms(2),
            "files_per_s": round(len(srcs) / wall, 1)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    root = Path(os.environ.get("DUB_ROOT", "/workspace/dub"))
    ws_cas = CAS(root / "ws" / "cas")
    srcs = [p.read_bytes() for p in takes(a.job, ws_cas, a.n)]
    kib = round(sum(map(len, srcs)) / len(srcs) / 1024)
    print(len(srcs), "takes,", kib, "KiB each", flush=True)
    dirs = {"volume": root / "iobench", "local": Path("/tmp/iobench")}
    out = []
    for arm, d in dirs.items():
        for workers in (1, 15):
            shutil.rmtree(d, ignore_errors=True)
            r = run(arm, CAS(d), srcs, workers)
            print(json.dumps(r), flush=True)
            out.append(r)
        shutil.rmtree(d, ignore_errors=True)
    data = Path(os.environ.get("DUB_EXP_DATA", "/workspace/dub/experiments"))
    (data / "results").mkdir(parents=True, exist_ok=True)
    (data / "results" / "cas_io_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
