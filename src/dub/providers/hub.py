"""Model weights from the Hugging Face cache, asking the Hub as little as possible.

`snapshot_download` asks the Hub for the file list on every call, even for a pinned commit
whose files are all in the cache. On 2026-12-04 a pod in EU-RO-1 whose link to Hugging Face
crawled had four workers "starting" for 25 minutes on models already on the volume (ECAPA's
80 MB among them), and the job could not start. Now a copy downloaded whole before is used
without the Hub (a mark file in its snapshot folder says so), and an older copy without the
mark waits for the Hub only `wait_s` before it is used as it is.
"""

from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path
from typing import Any

_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _mark(allow_patterns: list[str] | None) -> str:
    h = hashlib.sha1(repr(sorted(allow_patterns or [])).encode()).hexdigest()[:8]
    return f".dub-complete-{h}"


def snapshot(
    repo: str,
    revision: str | None = None,
    *,
    allow_patterns: list[str] | None = None,
    cache_dir: str | None = None,
    wait_s: float = 60.0,
) -> str:
    """The local folder of `repo` at `revision` (the files `allow_patterns` picks, or all)."""
    from huggingface_hub import snapshot_download

    kw: dict[str, Any] = {"revision": revision, "allow_patterns": allow_patterns,
                          "cache_dir": cache_dir}  # fmt: skip
    pinned = bool(revision and _COMMIT.match(revision))
    mark = _mark(allow_patterns)

    def online() -> str:
        path = snapshot_download(repo, **kw)
        if pinned:  # a branch can move: only a commit's files are known complete for good
            try:
                (Path(path) / mark).touch()
            except OSError:
                pass
        return path

    if not pinned:
        return online()
    try:
        local = snapshot_download(repo, local_files_only=True, **kw)
    except Exception:  # noqa: BLE001 - not in the cache (LocalEntryNotFoundError and kin)
        return online()
    if (Path(local) / mark).exists():
        return local
    # downloaded before the marks (or by another tool): the Hub says whether it is whole, but
    # only if it answers soon; otherwise the copy is used as it is
    got: dict[str, str] = {}

    def ask() -> None:
        try:
            got["path"] = online()
        except Exception:  # noqa: BLE001 - offline, refused: the local copy it is
            pass

    t = threading.Thread(target=ask, daemon=True)
    t.start()
    t.join(wait_s)
    return got.get("path", local)
