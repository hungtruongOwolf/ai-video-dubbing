"""Storage: CAS (files by hash), memo (results by call key), SQLite (job index)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

from dub.store.cas import CAS
from dub.store.db import JobDB
from dub.store.memo import Memo


@dataclass
class Workspace:
    """Working directory. On the laptop it defaults to `./dub-workspace`; on the pod it will
    be `/workspace/dub` on the network volume."""

    root: Path
    cas: CAS
    memo: Memo
    db: JobDB

    @classmethod
    def open(
        cls, root: Path, db_path: Path | None = None, local: Path | None | str = "env"
    ) -> Workspace:
        """`local`: the pod's container disk, the store's fast tier (dub.store.cas); by default
        `DUB_LOCAL_STORE` (`local_store`), so that a process on the pod (an experiment) finds
        the files dubd's jobs wrote there (2026-12-03: tts_ab.py read only the volume and every
        take was "No such file"); None: the volume only."""
        if local == "env":
            local = local_store()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            cas=CAS(root / "cas", local / "cas" if local else None),
            memo=Memo(root / "memo", local / "memo" if local else None),
            db=JobDB(db_path or root / "dub.sqlite"),
        )

    def view(self, *, write_local: bool) -> Workspace:
        """The same workspace, its new files and results written locally or to the volume."""
        return dataclasses.replace(
            self,
            cas=self.cas.view(write_local=write_local),
            memo=self.memo.view(write_local=write_local),
        )

    def job_dir(self, job_id: str) -> Path:
        d = self.root / "jobs" / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d


def local_store() -> Path | None:
    """The pod's fast tier (`DUB_LOCAL_STORE`, set by pod/bootstrap.sh on the container disk);
    None on the laptop, where the workspace is a local disk already."""
    value = os.environ.get("DUB_LOCAL_STORE", "")
    return Path(value) if value else None


__all__ = ["CAS", "Memo", "JobDB", "Workspace", "local_store"]
