"""After a job on the pod: copy what must outlive the pod from its container disk to the volume.

A job writes its files and results to the container disk (dub.store.cas, M19); that disk goes
with the pod. Copied to the network volume after the job, off its critical path:

- results without files (transcripts, segmentations, translations: small, and the LLM ones
  cost a call), always;
- results with files (stems, takes, tiles) and their files, files first, when the job keeps
  its audio (`keep_audio`): an eval case, a benchmark kept for an experiment, `dub run
  --keep-on-pod`. A video `dub run` forgets when it is done (M18) never writes its audio to
  the volume at all: its forget then deletes local files in microseconds instead of network
  files at 30 ms each.

A result is copied only after its files, so the volume never holds a result whose files are
missing (and a lookup that met one would recompute it anyway).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from dub.store import Workspace
from dub.store.gc import _parallel, cas_keys

# The container disk holds 30 GB on the pods rented so far, and a fresh 60-minute job writes
# ~5 GB: above this, local files the volume has too are dropped after a job.
LOCAL_KEEP_BYTES = 12_000_000_000


@dataclass
class PersistReport:
    results: int = 0  # results copied
    files: int = 0  # files copied
    bytes: int = 0
    skipped: int = 0  # results with files, left on the container disk (keep_audio off)
    errors: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            "results": self.results,
            "files": self.files,
            "mb": round(self.bytes / 1e6, 1),
            "skipped": self.skipped,
            "errors": self.errors,
            "seconds": self.seconds,
        }


def persist(
    ws: Workspace, call_keys: list[str], *, keep_audio: bool, extra_keys: list[str] = ()
) -> PersistReport:
    """Copy these calls' local results (and, with `keep_audio`, their files and `extra_keys`,
    e.g. the uploaded source audio) to the volume."""
    rep = PersistReport()
    if ws.memo.local is None:
        return rep
    t0 = time.perf_counter()

    def one(key: str) -> tuple[str, int, int]:
        lp = ws.memo.local_path(key)
        try:
            if lp is None or not lp.is_file():
                return "none", 0, 0
            refs = cas_keys(json.loads(lp.read_text(encoding="utf-8")).get("result"))
            if refs and not keep_audio:
                return "skipped", 0, 0
            copied = [ws.cas.upload(k) for k in refs]
            ws.memo.upload(key)
            return "copied", sum(1 for b in copied if b), sum(copied)
        except (OSError, json.JSONDecodeError):
            return "error", 0, 0

    for out, n_files, n_bytes in _parallel(one, sorted(set(call_keys))):
        if out == "copied":
            rep.results += 1
        elif out == "skipped":
            rep.skipped += 1
        elif out == "error":
            rep.errors += 1
        rep.files += n_files
        rep.bytes += n_bytes
    if keep_audio:
        for k in extra_keys:
            try:
                b = ws.cas.upload(k)
            except OSError:
                rep.errors += 1
                continue
            rep.files += 1 if b else 0
            rep.bytes += b
    rep.seconds = round(time.perf_counter() - t0, 1)
    return rep


def local_bytes(local: Path) -> int:
    """Bytes on the container disk's tier."""
    total = 0
    for dirpath, _dirs, files in os.walk(local):
        for f in files:
            try:
                total += os.stat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def drop_copied(ws: Workspace, max_bytes: int) -> int:
    """When the container disk's tier holds more than `max_bytes`, delete the local files the
    volume has too, oldest first, down to that size. The bytes freed."""
    if ws.cas.local is None:
        return 0
    used = local_bytes(ws.cas.local)
    if used <= max_bytes:
        return 0
    files = sorted(
        (p for p in ws.cas.local.glob("??/*") if p.is_file()), key=lambda p: p.stat().st_mtime
    )
    freed = 0
    for p in files:
        if used - freed <= max_bytes:
            break
        if ws.cas.volume_path(p.name).exists():
            size = p.stat().st_size
            p.unlink(missing_ok=True)
            freed += size
    tmp = ws.cas.local / "tmp"
    if tmp.is_dir():
        for p in tmp.iterdir():
            if p.is_file() and time.time() - p.stat().st_mtime > 3600:
                p.unlink(missing_ok=True)
            elif p.is_dir() and time.time() - p.stat().st_mtime > 3600:
                shutil.rmtree(p, ignore_errors=True)
    return freed
