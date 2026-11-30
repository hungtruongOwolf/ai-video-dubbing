"""The audio of a job's lines, on the laptop: from the local cache, else from the pod.

Jobs run on the pod keep their audio in the pod's CAS; units.json names each line's clip by
its key. A clip already in dub-workspace/cas (or downloaded before to dub-workspace/clips) is
used as it is; otherwise it is downloaded from the running pod (`dub up` first).
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WS = ROOT / "dub-workspace"
CACHE = WS / "clips"


def fetch(keys: list[str], workers: int = 8) -> dict[str, Path]:
    """key -> local file, for every key that could be found or downloaded."""
    from dub.remote import Dubd, PodState
    from dub.store import Workspace

    cas = Workspace.open(WS).cas
    CACHE.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    todo = []
    for k in dict.fromkeys(keys):
        if cas.exists(k):
            out[k] = cas.path(k)
        elif (CACHE / k).exists():
            out[k] = CACHE / k
        else:
            todo.append(k)
    if todo:
        pod = PodState.load(WS)
        if pod is None:  # measured without them, and said so
            print(f"   {len(todo)} clip(s) only on the pod, left out (`dub up` to fetch them)",
                  file=sys.stderr)  # fmt: skip
            return out
        d = Dubd(pod.url, pod.token)

        def get(k: str) -> tuple[str, Path | None]:
            try:
                return k, d.download(f"/cas/{k}", CACHE / k)
            except Exception as e:  # noqa: BLE001 - a clip the cache lost: left out
                print(f"   {k}: {e}", file=sys.stderr)
                return k, None

        with ThreadPoolExecutor(workers) as ex:
            out.update({k: p for k, p in ex.map(get, todo) if p is not None})
    return out
