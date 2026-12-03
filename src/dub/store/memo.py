"""Memo: stores the (small, JSON) result of every call under its call key.

`memo/<first 2 chars>/<call_key>.json` holds {op, provider, result}. Results only contain
small data and CAS keys; the actual audio lives in the CAS.

Two tiers on the pod, as for the CAS (dub.store.cas): with `local` set, results are written
to the container disk and read from it first, then from the volume. On the network volume a
result took 29 ms to store (mkdir, temp file, rename: p95 50 ms) and 3-14 ms to look up, and
the job did it ~15 000 times on its event loop; on the container disk 0.9 ms and 0.1-0.4 ms.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class Memo:
    def __init__(self, root: Path, local: Path | None = None, *, write_local: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.local = Path(local) if local else None
        self.home = self.local if self.local is not None and write_local else self.root
        self.home.mkdir(parents=True, exist_ok=True)

    def view(self, *, write_local: bool) -> Memo:
        return Memo(self.root, self.local, write_local=write_local)

    def _path(self, key: str) -> Path:
        """The entry's place on the volume."""
        return self.root / key[:2] / f"{key}.json"

    def local_path(self, key: str) -> Path | None:
        return self.local / key[:2] / f"{key}.json" if self.local is not None else None

    def get(self, key: str) -> dict[str, Any] | None:
        for p in (self.local_path(key), self._path(key)):
            if p is None or not p.exists():
                continue
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None  # a corrupt file counts as missing and will be recomputed
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        p = self.home / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".json", dir=p.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)

    def upload(self, key: str) -> bool:
        """Copy a local entry to the volume (replacing the volume's); False when there is no
        local entry."""
        lp = self.local_path(key)
        if lp is None or not lp.is_file():
            return False
        vp = self._path(key)
        vp.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".json", dir=vp.parent)
        os.close(fd)
        shutil.copyfile(lp, tmp)
        os.replace(tmp, vp)
        return True

    def delete(self, key: str) -> None:
        for p in (self.local_path(key), self._path(key)):
            if p is not None:
                p.unlink(missing_ok=True)

    def files(self) -> Iterator[Path]:
        """Every entry's file, the local one where a key is in both tiers."""
        seen: set[str] = set()
        if self.local is not None:
            for p in self.local.glob("*/*.json"):
                seen.add(p.name)
                yield p
        for p in self.root.glob("*/*.json"):
            if p.name not in seen:
                yield p

    def count(self) -> int:
        return sum(1 for _ in self.files())
