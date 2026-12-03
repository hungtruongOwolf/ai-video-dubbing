"""CAS (content-addressed store): files named by the hash of their content.

- A key looks like `<hash>.<ext>`, e.g. `9b1c...e2.wav`. Same content => same key.
- Files live at `cas/<first 2 chars>/<key>` so no directory gets too large.
- Writes are atomic: write to a temp file, then rename. If the process dies midway there is
  never a half-written file under a real key.

Two tiers on the pod (M19): `root` on the network volume (kept across pods) and `local` on
the container's own disk. The volume answers every file operation over the network (MooseFS:
a stat 2 ms, a small write with its rename ~30 ms, measured 2026-12-03), and a job makes
~15 000 of them; the container disk answers in well under a millisecond. With `local` set,
new files are written there and reads look there first, then on the volume; what must
outlive the pod is copied to the volume after the job (dub.store.tier.persist).
"""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from pathlib import Path

from dub.core.keys import hash_bytes, hash_file


class CAS:
    def __init__(self, root: Path, local: Path | None = None, *, write_local: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.local = Path(local) if local else None
        # where new files go: the container disk when there is one (and this view writes
        # there), else the volume
        self.home = self.local if self.local is not None and write_local else self.root
        self.home.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = self.home / "tmp"
        self.tmp_dir.mkdir(exist_ok=True)
        (self.root / "tmp").mkdir(exist_ok=True)  # where copies to the volume are staged

    def view(self, *, write_local: bool) -> CAS:
        """The same store, writing new files locally or to the volume (dub.yaml
        throughput.local_store, per job)."""
        return CAS(self.root, self.local, write_local=write_local)

    # ------------------------------------------------------------ paths
    @staticmethod
    def _check(key: str) -> None:
        if not key or "/" in key or "\\" in key or key.startswith("."):
            raise ValueError(f"Invalid CAS key: {key!r}")

    def volume_path(self, key: str) -> Path:
        self._check(key)
        return self.root / key[:2] / key

    def local_path(self, key: str) -> Path | None:
        self._check(key)
        return self.local / key[:2] / key if self.local is not None else None

    def path(self, key: str) -> Path:
        """Where the file is: the local copy, else the volume's; a missing key gets the path a
        new file would take."""
        lp = self.local_path(key)
        if lp is None:
            return self.volume_path(key)
        if lp.exists():
            return lp
        vp = self.volume_path(key)
        if vp.exists() or self.home == self.root:
            return vp
        return lp

    def exists(self, key: str) -> bool:
        lp = self.local_path(key)
        return (lp is not None and lp.exists()) or self.volume_path(key).exists()

    def tmp_path(self, suffix: str) -> Path:
        """A temp path on the same disk as new files. Write output there, then put_file."""
        fd, name = tempfile.mkstemp(suffix=suffix, dir=self.tmp_dir)
        os.close(fd)
        return Path(name)

    def _dest(self, key: str) -> Path:
        self._check(key)
        return self.home / key[:2] / key

    # ------------------------------------------------------------ write
    def put_bytes(self, data: bytes, ext: str) -> str:
        key = f"{hash_bytes(data)}{_dot(ext)}"
        dest = self._dest(key)
        # only the tier written to is checked: a copy that also sits on the volume costs a
        # local write, a check of the volume would cost a network round trip on every write
        if not dest.exists():
            tmp = self.tmp_path(_dot(ext))
            tmp.write_bytes(data)
            self._commit(tmp, dest)
        return key

    def put_text(self, text: str, ext: str = ".txt") -> str:
        return self.put_bytes(text.encode("utf-8"), ext)

    def put_file(self, src: Path, ext: str | None = None, move: bool = False) -> str:
        src = Path(src)
        ext = _dot(ext if ext is not None else src.suffix)
        key = f"{hash_file(src)}{ext}"
        dest = self._dest(key)
        if dest.exists():
            if move:
                src.unlink(missing_ok=True)
            return key
        if move:
            self._commit(src, dest)
        else:
            tmp = self.tmp_path(ext)
            shutil.copyfile(src, tmp)
            self._commit(tmp, dest)
        return key

    def _commit(self, tmp: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(tmp, dest)
        except PermissionError:
            # Windows: the destination may be open for reading by another process. The
            # content is identical (same hash), so keep the existing file and drop ours.
            if dest.exists():
                tmp.unlink(missing_ok=True)
            else:
                raise
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            # another file system (a worker's own temp dir, or the other tier): copy next to
            # the destination, then rename there
            fd, near = tempfile.mkstemp(suffix=dest.suffix, dir=dest.parent)
            os.close(fd)
            shutil.copyfile(tmp, near)
            os.replace(near, dest)
            Path(tmp).unlink(missing_ok=True)

    def upload(self, key: str) -> int:
        """Copy a local file to the volume unless it is there already; the bytes copied."""
        lp = self.local_path(key)
        if lp is None or not lp.is_file():
            return 0
        vp = self.volume_path(key)
        if vp.exists():
            return 0
        vp.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=vp.suffix, dir=self.root / "tmp")
        os.close(fd)
        shutil.copyfile(lp, tmp)
        os.replace(tmp, vp)
        return lp.stat().st_size

    def remove(self, key: str, *, dry_run: bool = False) -> int:
        """Delete the file from both tiers; the bytes freed (0 when it was nowhere)."""
        freed = 0
        for p in (self.local_path(key), self.volume_path(key)):
            if p is not None and p.is_file():
                freed += p.stat().st_size
                if not dry_run:
                    p.unlink(missing_ok=True)
        return freed

    # ------------------------------------------------------------ read
    def read_bytes(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def read_text(self, key: str) -> str:
        return self.path(key).read_text(encoding="utf-8")


def _dot(ext: str) -> str:
    if not ext:
        return ""
    return ext if ext.startswith(".") else f".{ext}"
