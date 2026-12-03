"""Garbage collection of the CAS: delete files that no cached result points to.

A CAS file stays when any memo entry references it (a field named *_key in a stored result,
at any depth) or when `sources.json` names it (the laptop's extracted audio). Everything else
is unreachable: experiment outputs, intermediates of runs whose results were replaced, and
leftovers of crashes. Deleting a file can never give a wrong result: a memo entry whose files
are missing is treated as a cache miss and recomputed.

Files younger than `min_age_s` are kept, so a job that is writing files right now (results are
stored after their files) is not disturbed. On the pod, run it when no job is running:
`dub gc --remote`. The network volume has a hard 50 GB quota.

Eviction (`--older-than-hours N`): first forget the stored results older than N hours that
point to CAS files (audio intermediates: stems, takes, tiles), then sweep. Results without
files (transcripts, segmentations, translations: small, and the LLM ones cost a call) are
kept, so an evicted video recomputes its audio steps but not its translation. A 60-minute
video leaves several GB of WAVs behind.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dub.store import Workspace

IO_THREADS = 32  # network volume: each file read or stat waits on a round trip, not on bytes


def _parallel(fn, items: list) -> list:
    """fn over items with IO_THREADS threads, results in order. A sweep of the pod's 35 000
    memo entries and 40 000 CAS files one at a time took 10-20 minutes on the network volume
    (MooseFS): every read or stat is a round trip, so they overlap instead (M19)."""
    from concurrent.futures import ThreadPoolExecutor

    if len(items) < 64:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(IO_THREADS) as ex:
        return list(ex.map(fn, items, chunksize=64))


CALLS_FILE = "calls.txt"  # a job folder's call keys (every run), written by Ctx.flush_stats


def job_only_keys(ws: Workspace, job_ids: list[str]) -> set[str]:
    """The call keys of these jobs no other job made: from the job database and from the job
    folders' calls.txt (the database of a pod lives in /tmp and goes with the pod)."""
    mine, others = ws.db.job_keys(job_ids)
    for f in (ws.root / "jobs").glob(f"*/{CALLS_FILE}"):
        try:
            keys = set(f.read_text(encoding="utf-8").split())
        except OSError:
            continue
        (mine if f.parent.name in job_ids else others).update(keys)
    return mine - others


def cas_keys(obj: Any) -> list[str]:
    """All CAS keys referenced by a stored result (fields named *_key)."""
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_key") and isinstance(v, str) and v:
                out.append(v)
            else:
                out.extend(cas_keys(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(cas_keys(v))
    return out


@dataclass
class GcReport:
    evicted: int = 0  # stored results forgotten (older than the eviction age, with files)
    kept: int = 0
    deleted: int = 0
    freed_bytes: int = 0
    tmp_deleted: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "evicted": self.evicted,
            "kept": self.kept,
            "deleted": self.deleted,
            "freed_mb": round(self.freed_bytes / 1e6, 1),
            "tmp_deleted": self.tmp_deleted,
            "errors": self.errors[:10],
        }


def referenced_keys(ws: Workspace, skip: frozenset[str] | set[str] = frozenset()) -> set[str]:
    """CAS keys some stored result (or sources.json) points to; `skip`: memo entries left out."""
    keys: set[str] = set()

    def refs(f: Path) -> list[str]:
        try:
            return cas_keys(json.loads(f.read_text(encoding="utf-8")).get("result"))
        except (OSError, json.JSONDecodeError):
            return []  # a broken memo entry is a cache miss anyway

    files = [f for f in ws.memo.files() if f.stem not in skip]  # both tiers on the pod
    for found in _parallel(refs, files):
        keys.update(found)
    for f in (ws.root / "series").glob("*.json"):  # actors kept across episodes (dub run --series)
        try:
            keys.update(cas_keys(json.loads(f.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            pass
    sources = ws.root / "sources.json"
    if sources.exists():
        try:
            keys.update(v["audio_key"] for v in json.loads(sources.read_text("utf-8")).values())
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
    return keys


def evict(ws: Workspace, older_than_s: float, rep: GcReport, dry_run: bool = False) -> None:
    now = time.time()

    def one(f: Path) -> str | None:
        """'evicted', None (kept) or an error."""
        try:
            if now - f.stat().st_mtime < older_than_s:
                return None
            if not cas_keys(json.loads(f.read_text(encoding="utf-8")).get("result")):
                return None  # no files behind it: cheap to keep, maybe costly to redo
            if not dry_run:
                ws.memo.delete(f.stem)  # both tiers
            return "evicted"
        except (OSError, json.JSONDecodeError) as e:
            return f"memo {f.name}: {e}"

    for out in _parallel(one, list(ws.memo.files())):
        if out == "evicted":
            rep.evicted += 1
        elif out:
            rep.errors.append(out)


def forget_jobs(
    ws: Workspace, job_ids: list[str], *, extra_keys: list[str] = (), dry_run: bool = False
) -> GcReport:
    """Everything a video's jobs left in this workspace that no other job uses: their stored
    results that point to files (stems, takes, tiles, mixes) and those files, the `extra_keys`
    (the uploaded source audio) and the job folders. The owner (2026-12-02): "once a video is
    done, delete it from the pod and keep the final video on the laptop, so it takes no
    space". Results without files (transcripts, segmentations, translations: small, and the
    LLM ones cost a call) are kept: the video dubbed again recomputes its audio only. Keys
    another job also used stay (an eval case cut from the same video keeps its cache)."""
    import shutil

    rep = GcReport()
    files: set[str] = {k for k in extra_keys if k}
    dropped: set[str] = set()
    for key in job_only_keys(ws, job_ids):
        entry = ws.memo.get(key)
        if entry is None:
            continue
        refs = cas_keys(entry.get("result"))
        if not refs:
            continue  # no files behind it: cheap to keep, maybe costly to redo
        dropped.add(key)
        files.update(refs)
        if not dry_run:
            ws.memo.delete(key)
        rep.evicted += 1
    keep = referenced_keys(ws, skip=dropped)
    for k in sorted(files - keep):
        try:
            size = ws.cas.remove(k, dry_run=dry_run)  # the volume's copy and the local one
            if size:
                rep.deleted += 1
                rep.freed_bytes += size
        except OSError as e:
            rep.errors.append(f"{k}: {e}")
    for job_id in job_ids:
        d = ws.root / "jobs" / job_id
        if job_id and "/" not in job_id and "\\" not in job_id and job_id not in (".", "..") \
                and d.is_dir():  # fmt: skip
            rep.freed_bytes += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            if not dry_run:
                shutil.rmtree(d, ignore_errors=True)
    rep.kept = len(files & keep)
    return rep


def collect(
    ws: Workspace,
    *,
    min_age_s: float = 3600,
    dry_run: bool = False,
    evict_older_than_s: float | None = None,
) -> GcReport:
    rep = GcReport()
    if evict_older_than_s is not None:
        evict(ws, evict_older_than_s, rep, dry_run)
    keep = referenced_keys(ws)
    now = time.time()

    def one(path: Path) -> tuple[str, int]:
        """('kept' | 'deleted' | 'skip' | an error, bytes freed)."""
        try:
            if path.name in keep:
                return "kept", 0
            st = path.stat()
            if now - st.st_mtime < min_age_s:
                return "kept", 0
            if not path.is_file():
                return "skip", 0
            if not dry_run:
                path.unlink()
            return "deleted", st.st_size
        except OSError as e:
            return f"{path.name}: {e}", 0

    for out, size in _parallel(one, list(ws.cas.root.glob("??/*"))):
        if out == "kept":
            rep.kept += 1
        elif out == "deleted":
            rep.deleted += 1
            rep.freed_bytes += size
        elif out != "skip":
            rep.errors.append(out)
    for path in (ws.cas.root / "tmp").glob("*"):
        try:
            st = path.stat()
            if path.is_file() and now - st.st_mtime >= min_age_s:
                if not dry_run:
                    path.unlink()
                rep.tmp_deleted += 1
                rep.freed_bytes += st.st_size
        except OSError as e:
            rep.errors.append(f"tmp/{path.name}: {e}")
    return rep
