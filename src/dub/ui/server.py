"""`dub ui`: the dubbing library at http://127.0.0.1:8767/ (dub.ui.library finds the videos).

The page polls /api/state. Videos the user sends wait in a queue (<ws>/ui/queue.json); a
thread starts them BATCH at a time as one detached `dub run` (dub.runs: it survives this
server), and only when no other dub is alive, so two runs never race to rent a pod. When the
queue is empty and the last dub it started has ended, it stops the pod (`dub down`) and reads
the day's spend. The server answers only 127.0.0.1/localhost requests from its own page, as
`dub get` does: another web site open in the browser cannot start a paid dub through it.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from dub import checks, mcp_server, runs
from dub.ui import library
from dub.ui.library import Probe, Video

PAGE = Path(__file__).with_name("page.html")
PORT = 8767
TICK_S = 3.0
CTYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
          ".mkv": "video/x-matroska", ".mov": "video/quicktime"}  # fmt: skip


def languages(repo: Path) -> list[str]:
    return sorted(p.stem for p in (repo / "configs" / "langpacks").glob("*.yaml")
                  if p.stem != "default")  # fmt: skip


def srt_to_vtt(text: str) -> str:
    body = re.sub(r"(\d\d:\d\d:\d\d),(\d\d\d)", r"\1.\2", text.replace("\r\n", "\n"))
    return "WEBVTT\n\n" + body.lstrip("\ufeff")


def open_file(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 - the default player for a video found in the library
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def pick_folder() -> str | None:
    """A folder chosen in the system's dialog (tkinter), or None."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.askdirectory(title="Video folder", mustexist=True) or None
    finally:
        root.destroy()


def has_tk() -> bool:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    return True


class Library:
    def __init__(self, ws: Path, repo: Path, *,
                 launch: Callable[[list[str], str], runs.Run] | None = None,
                 cli: Callable[..., tuple[int, str]] | None = None):  # fmt: skip
        self.ws, self.repo = ws.resolve(), repo
        self.dir = self.ws / "ui"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.settings: dict = {"roots": [], "to": "vi", "auto_down": True,
                               **self._load("library.json", {})}  # fmt: skip
        self.queue: list[dict] = self._load("queue.json", [])
        self.memo: dict = {"down_pending": False, **self._load("state.json", {})}
        self.probe = Probe(self.dir)
        self.launch = launch or (lambda videos, to: runs.start(self.ws, self.repo, videos, to))
        self.cli = cli or mcp_server.cli
        self.langs = languages(repo)
        self.pod_note = ""
        self.downing = False
        self.picking = threading.Lock()
        self._videos: list[Video] = []
        self._empty: list[tuple[str, str]] = []
        self._scanned = 0.0
        self.checks = checks.Store(self.ws)
        self.check_cfg = checks.load_rules(repo / "configs")
        self.quit: Callable[[], None] | None = None  # set by serve(): stops the server

    # ------------------------------------------------------------------ checks before posting
    def check_report(self, v: Video) -> dict:
        return checks.report(self.check_cfg, self.checks.answers(v.path),
                             self.checks.record(v.path), self.probe.duration(v))  # fmt: skip

    def video_row(self, v: Video) -> dict:
        return {**library.as_dict(v, self.probe), "check": checks.summary(self.check_report(v))}

    def check_detail(self, vid: str) -> dict:
        v = self.video(vid)
        if v is None:
            raise LookupError("no such video")
        cfg = self.check_cfg
        return {
            "video": {"id": v.id, "name": v.name, "path": v.path, "folder": v.folder,
                      "output": v.output, "status": v.status},
            "report": self.check_report(v),
            "options": {k: cfg[k] for k in ("platforms", "results", "questions", "required")},
        }  # fmt: skip

    def check_answer(self, vid: str, answers: dict) -> None:
        v = self.video(vid)
        if v is None:
            raise LookupError("no such video")
        checks.validate_answers(self.check_cfg, answers)
        self.checks.answer(v.path, answers)

    def check_result(self, vid: str, platform: str, field: str, value: str | None,
                     file: str | None = None, note: str | None = None) -> None:  # fmt: skip
        v = self.video(vid)
        if v is None:
            raise LookupError("no such video")
        checks.validate(self.check_cfg, platform, field, value)
        if file not in (None, "orig", "dub"):
            raise ValueError(f"file is orig or dub, not {file!r}")
        self.checks.set_result(v.path, platform, field, value, file=file, note=note,
                               account="page")  # fmt: skip

    # ------------------------------------------------------------------ files in <ws>/ui
    def _load(self, name: str, default: Any) -> Any:
        try:
            return json.loads((self.dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    def _save(self, name: str, obj: Any) -> None:
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / name)

    # ------------------------------------------------------------------ the library
    def videos(self, max_age: float = 2.0) -> list[Video]:
        with self.lock:
            if time.time() - self._scanned > max_age:
                empty: list[tuple[str, str]] = []
                vs = library.scan(self.settings["roots"], empty)
                library.mark(vs, self.ws, self.settings["to"], self.queue)
                self._videos, self._empty, self._scanned = vs, empty, time.time()
            return self._videos

    def folders(self) -> list[dict]:
        """Where videos can be dropped: each root, its folders with videos, the empty ones."""
        roots = self.settings["roots"]
        count: dict[tuple[str, str], int] = {(r, ""): 0 for r in roots if Path(r).is_dir()}
        for v in self.videos():
            count[(v.root, v.folder)] = count.get((v.root, v.folder), 0) + 1
        for key in self._empty:
            count.setdefault(key, 0)
        order = {library.norm(r): i for i, r in enumerate(roots)}
        rows = [{"root": r, "root_index": order.get(library.norm(r), 0), "folder": f, "videos": n}
                for (r, f), n in count.items()]  # fmt: skip
        return sorted(rows, key=lambda x: (x["root_index"], x["folder"].casefold()))

    def video(self, vid: str) -> Video | None:
        return next((v for v in self.videos() if v.id == vid), None)

    def alive_runs(self) -> list[runs.Run]:
        return [r for r in runs.recent(self.ws, 20) if library.read_run(r)[0]["state"] == "running"]

    def state(self) -> dict:
        with self.lock:
            vs = self.videos()
            names = {library.norm(v.path): v for v in vs}
            active = []
            for r in self.alive_runs():
                each = library.read_run(r)[1]
                active.append({
                    "id": r.id, "to": r.to, "minutes": round((time.time() - r.started) / 60),
                    "videos": [{"name": Path(p).name, "folder": Path(p).parent.name,
                                "id": library.video_id(p), "known": library.norm(p) in names,
                                **each[p]} for p in r.all_videos()],
                })  # fmt: skip
            return {
                "roots": [{"path": r, "exists": Path(r).is_dir()} for r in self.settings["roots"]],
                "to": self.settings["to"],
                "auto_down": self.settings["auto_down"],
                "languages": self.langs,
                "videos": [self.video_row(v) for v in vs],
                "folders": self.folders(),
                "queue": [
                    {
                        "id": library.video_id(q["video"]),
                        "name": Path(q["video"]).name,
                        "folder": Path(q["video"]).parent.name,
                        "to": q["to"],
                        "added": q["added"],
                    }
                    for q in self.queue
                ],  # fmt: skip
                "active": active,
                "batch": library.BATCH,
                "pod_note": self.pod_note,
                "downing": self.downing,
                "down_pending": bool(self.memo.get("down_pending")),
                "estimate": {
                    "boot_s": library.BOOT_S,
                    "s_per_s": library.DUB_S_PER_VIDEO_S,
                    "per_h": list(library.PRICE_PER_H),
                },  # fmt: skip
                "picker": has_tk(),
            }

    # ------------------------------------------------------------------ actions
    def add_root(self, path: str) -> str:
        p = Path(path.strip().strip('"').strip("'")).expanduser()
        if not p.is_dir():
            raise ValueError(f"not a folder: {p}")
        p = p.resolve()
        with self.lock:
            if library.norm(p) not in map(library.norm, self.settings["roots"]):
                self.settings["roots"].append(str(p))
                self._save("library.json", self.settings)
            self._scanned = 0
        return str(p)

    def remove_root(self, path: str) -> None:
        with self.lock:
            self.settings["roots"] = [r for r in self.settings["roots"]
                                      if library.norm(r) != library.norm(path)]  # fmt: skip
            self._save("library.json", self.settings)
            self._scanned = 0

    def set(self, to: str | None = None, auto_down: bool | None = None) -> None:
        with self.lock:
            if to is not None:
                if to not in self.langs:
                    raise ValueError(f"no language pack for {to!r}")
                self.settings["to"] = to
            if auto_down is not None:
                self.settings["auto_down"] = bool(auto_down)
            self._save("library.json", self.settings)
            self._scanned = 0

    def submit(self, ids: list[str], to: str) -> int:
        """Queue the videos (by id) to be dubbed into `to`; the ones already dubbed, queued or
        being dubbed are left out. Returns how many were queued."""
        if to not in self.langs:
            raise ValueError(f"no language pack for {to!r}")
        with self.lock:
            if to != self.settings["to"]:
                self.set(to=to)
            by_id = {v.id: v for v in self.videos(0)}
            n = 0
            for i in ids:
                v = by_id.get(i)
                if v and v.status in ("new", "failed", "stopped"):
                    self.queue.append({"video": v.path, "to": to, "added": time.time()})
                    n += 1
            self._save("queue.json", self.queue)
            self._scanned = 0
        self.tick()
        return n

    def reorder(self, ids: list[str]) -> None:
        """The queue in the order of these video ids (the ones not named keep theirs, after)."""
        pos = {vid: k for k, vid in enumerate(ids)}
        with self.lock:
            self.queue.sort(key=lambda q: pos.get(library.video_id(q["video"]), len(pos)))
            self._save("queue.json", self.queue)

    def root(self, index: Any) -> str:
        roots = self.settings["roots"]
        i = int(index)
        if not 0 <= i < len(roots):
            raise ValueError(f"no folder #{index}")
        return roots[i]

    def make_folder(self, root_index: Any, name: str, parent: str = "") -> str:
        d = library.inside(self.root(root_index), parent) / library.clean_name(name)
        if library.skip_dir(d.name):
            raise ValueError(f"not a usable name: {name!r}")
        d.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self._scanned = 0
        return str(d)

    def upload_target(self, root_index: Any, folder: str, name: str) -> Path:
        """Where a dropped video goes: root/folder/name, a free name if that one is taken."""
        d = library.inside(self.root(root_index), folder)
        if not d.is_dir():
            raise ValueError(f"no folder {folder!r}")
        fname = library.clean_name(Path(name.replace("\\", "/")).name)
        if Path(fname).suffix.lower() not in library.VIDEO_EXT:
            raise ValueError(f"not a video file: {fname}")
        return library.free_name(d, fname)

    def unqueue(self, vid: str) -> None:
        with self.lock:
            self.queue = [q for q in self.queue if library.video_id(q["video"]) != vid]
            self._save("queue.json", self.queue)
            self._scanned = 0

    def stop(self, run_id: str) -> None:
        """Stop a dub (its process tree); the pod is stopped after it if the queue is empty."""
        run = runs.load(self.ws, run_id)
        if not runs.alive(run):
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(run.pid), "/T", "/F"], capture_output=True,
                           creationflags=library.NO_WINDOW)  # fmt: skip
        else:
            import signal

            os.killpg(run.pid, signal.SIGTERM)
        with open(run.log, "a", encoding="utf-8") as f:
            f.write("error: stopped from the library page\n[exit] 130\n")
        with self.lock:
            self.memo["down_pending"] = True
            self._save("state.json", self.memo)
            self._scanned = 0

    def tick(self) -> None:
        """Start the next batch when no dub is alive; stop the pod when all is done."""
        with self.lock:
            if self.downing or self.alive_runs():
                return
            batch = library.next_batch(self.queue)
            gone = [q for q in batch if not Path(q["video"]).is_file()]
            if gone:  # moved or deleted while it waited
                self.queue = [q for q in self.queue if q not in gone]
                self._save("queue.json", self.queue)
                return
            if batch:
                self.launch([q["video"] for q in batch], batch[0]["to"])
                self.queue = [q for q in self.queue if q not in batch]
                self._save("queue.json", self.queue)
                self.memo["down_pending"] = True
                self._save("state.json", self.memo)
                self.pod_note, self._scanned = "", 0
                return
            if self.memo.get("down_pending") and self.settings["auto_down"]:
                self.memo["down_pending"] = False
                self._save("state.json", self.memo)
                self.downing = True
                threading.Thread(target=self.pod_down, daemon=True).start()

    def pod_down(self) -> None:
        self.downing = True
        try:
            _, down = self.cli("down", timeout=300)
            _, bill = self.cli("billing", timeout=120)
            self.pod_note = "\n".join([*down.strip().splitlines()[-2:], *bill.strip().splitlines()])
        except Exception as e:  # noqa: BLE001 - shown on the page
            self.pod_note = f"dub down failed: {e}"
        finally:
            self.downing = False

    def pod_status(self) -> str:
        return self.cli("status", timeout=120)[1]

    # ------------------------------------------------------------------ background threads
    def start(self) -> None:
        threading.Thread(target=self._loop, args=(self.tick, TICK_S), daemon=True).start()
        threading.Thread(target=self._probe_loop, daemon=True).start()

    @staticmethod
    def _loop(fn: Callable[[], None], every: float) -> None:
        while True:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - keep the queue going; say why in the console
                print(f"[ui] {type(e).__name__}: {e}", flush=True)
            time.sleep(every)

    def _probe_loop(self) -> None:
        self.videos()  # the first scan; later ones come from the page's own polling
        while True:
            todo = [v for v in self._videos if self.probe.pending(v)]
            for v in todo[:4]:
                try:
                    self.probe.run(v)
                except Exception as e:  # noqa: BLE001
                    print(f"[ui] {v.name}: {type(e).__name__}: {e}", flush=True)
            if not todo:
                time.sleep(2)


# ---------------------------------------------------------------------- HTTP


def make_handler(lib: Library, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, body: Any) -> None:
            self._send(code, json.dumps(body, ensure_ascii=False).encode(), "application/json")

        def _trusted(self) -> bool:
            if self.headers.get("Host", "") not in allowed_hosts:
                return False  # DNS rebinding: a foreign name pointed at 127.0.0.1
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return False  # a request another site's page made
            origin = self.headers.get("Origin")
            return origin is None or origin.split("//", 1)[-1] in allowed_hosts

        def _file(self, path: Path, ctype: str) -> None:
            """The file, or the byte range the player asks for (seeking in a video)."""
            size = path.stat().st_size
            start, end = 0, size - 1
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionError, OSError):
                pass  # the player moved on (a seek closes the old request)

        def _pick(self, v: Video, which: str) -> Path | None:
            p = v.output if which == "dub" else v.path
            return Path(p) if p and Path(p).is_file() else None

        def do_GET(self):
            if not self._trusted():
                return self._json(403, {"error": "forbidden"})
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/ping":
                return self._json(200, {"app": "dub-ui"})
            if url.path == "/api/state":
                return self._json(200, lib.state())
            if m := re.fullmatch(r"/api/check/([0-9a-f]{12})", url.path):
                try:
                    return self._json(200, lib.check_detail(m.group(1)))
                except LookupError as e:
                    return self._json(404, {"error": str(e)})
            if m := re.fullmatch(r"/thumb/([0-9a-f]{12})\.jpg", url.path):
                v = lib.video(m.group(1))
                t = lib.probe.thumb(v) if v else None
                if t is None:
                    return self._json(404, {"error": "no thumbnail yet"})
                return self._send(200, t.read_bytes(), "image/jpeg", cache=True)
            if m := re.fullmatch(r"/media/([0-9a-f]{12})", url.path):
                v = lib.video(m.group(1))
                p = self._pick(v, q.get("v", "orig")) if v else None
                if p is None:
                    return self._json(404, {"error": "no such video"})
                return self._file(p, CTYPES.get(p.suffix.lower(), "application/octet-stream"))
            if m := re.fullmatch(r"/subs/([0-9a-f]{12})\.vtt", url.path):
                v = lib.video(m.group(1))
                lang = q.get("lang", "")
                if not v or not v.output or not re.fullmatch(r"[a-z]{2,3}", lang):
                    return self._json(404, {"error": "no subtitles"})
                srt = Path(v.output).parent / f"{Path(v.path).stem}.{lang}.srt"
                if not srt.is_file():
                    return self._json(404, {"error": "no subtitles"})
                text = srt.read_text(encoding="utf-8", errors="replace")
                return self._send(200, srt_to_vtt(text).encode("utf-8"), "text/vtt; charset=utf-8")
            self._json(404, {"error": "not found"})

        def _upload(self) -> None:
            """A video dropped on the page: its bytes, saved into a library folder (a copy)."""
            n = int(self.headers.get("Content-Length") or 0)
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if not self._trusted():
                    raise PermissionError("forbidden")
                if self.headers.get("Content-Type", "") != "application/octet-stream":
                    raise ValueError("send the file's bytes")
                target = lib.upload_target(q.get("root", ""), q.get("folder", ""),
                                           q.get("name", ""))  # fmt: skip
            except (ValueError, PermissionError) as e:
                while n > 0:  # take the body first: an early answer resets the connection
                    n -= len(self.rfile.read(min(1 << 20, n)) or b"x" * n)
                return self._json(403 if isinstance(e, PermissionError) else 400,
                                  {"error": str(e)})  # fmt: skip
            part = target.with_name(target.name + ".part")
            left = n
            try:
                with open(part, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                if left:
                    raise OSError("the upload was cut short")
                os.replace(part, target)
            except OSError as e:
                part.unlink(missing_ok=True)
                return self._json(500, {"error": str(e)})
            with lib.lock:
                lib._scanned = 0
            self._json(200, {"saved": str(target)})

        def do_POST(self):
            if urlparse(self.path).path == "/api/upload":
                return self._upload()
            # read the body first, whatever the answer: replying before the client has sent it
            # resets the connection on Windows (ConnectionAborted on the client)
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(n, 1_000_000)) if n > 0 else b""
            if not self._trusted():
                return self._json(403, {"error": "forbidden"})
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json(415, {"error": "send JSON"})
            try:
                body = json.loads(raw or b"{}")
                return self._json(200, self._action(urlparse(self.path).path, body))
            except (ValueError, KeyError) as e:
                return self._json(400, {"error": str(e)})
            except LookupError as e:
                return self._json(404, {"error": str(e)})

        def _action(self, path: str, body: dict) -> dict:
            if path == "/api/submit":
                ids = [str(i) for i in body.get("ids") or []]
                return {"queued": lib.submit(ids, str(body.get("to") or lib.settings["to"]))}
            if path == "/api/unqueue":
                lib.unqueue(str(body["id"]))
                return {"ok": True}
            if path == "/api/quit":
                if lib.quit is None:
                    raise LookupError("this server cannot be stopped from the page")
                lib.quit()
                return {"ok": True, "queue": len(lib.queue)}
            if path == "/api/check/answer":
                lib.check_answer(str(body["id"]), dict(body.get("answers") or {}))
                return {"ok": True}
            if path == "/api/check/result":
                value = body.get("value")
                lib.check_result(str(body["id"]), str(body["platform"]), str(body["field"]),
                                 None if value in (None, "") else str(value),
                                 body.get("file"), body.get("note"))  # fmt: skip
                return {"ok": True}
            if path == "/api/queue_order":
                lib.reorder([str(i) for i in body.get("ids") or []])
                return {"ok": True}
            if path == "/api/mkdir":
                made = lib.make_folder(body.get("root", 0), str(body.get("name") or ""),
                                       str(body.get("parent") or ""))  # fmt: skip
                return {"made": made}
            if path == "/api/stop":
                lib.stop(str(body["run"]))
                return {"ok": True}
            if path == "/api/roots":
                if body.get("add"):
                    return {"added": lib.add_root(str(body["add"]))}
                if body.get("remove"):
                    lib.remove_root(str(body["remove"]))
                return {"ok": True}
            if path == "/api/pick":
                if not lib.picking.acquire(blocking=False):
                    raise ValueError("a folder dialog is already open")
                try:
                    chosen = pick_folder()
                finally:
                    lib.picking.release()
                return {"added": lib.add_root(chosen) if chosen else None}
            if path == "/api/settings":
                lib.set(to=body.get("to"), auto_down=body.get("auto_down"))
                return {"ok": True}
            if path in ("/api/show", "/api/open"):
                v = lib.video(str(body.get("id")))
                p = self._pick(v, str(body.get("v", "orig"))) if v else None
                if p is None:
                    raise LookupError("no such video")
                from dub.fetch.server import show_in_folder

                (show_in_folder if path == "/api/show" else open_file)(p)
                return {"ok": True}
            if path == "/api/pod":
                if body.get("action") == "down":
                    threading.Thread(target=lib.pod_down, daemon=True).start()
                    return {"ok": True}
                return {"status": lib.pod_status()}
            raise LookupError("not found")

    return Handler


def _ours(port: int) -> bool:
    """Is this page already being served on the port (a second `dub ui`)?"""
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=2) as r:
            return json.loads(r.read()).get("app") == "dub-ui"
    except (OSError, ValueError):
        return False


def serve(*, port: int = PORT, open_browser: bool = True, roots: list[str] = ()) -> int:
    url = f"http://127.0.0.1:{port}/"
    lib = Library(mcp_server.workspace(), mcp_server.repo_root())
    if sys.stdout is None:  # pythonw (the desktop shortcut): no console, the log goes to a file
        log = open(lib.dir / "server.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stderr = log
        print(f"\n[ui] {time.strftime('%Y-%m-%d %H:%M:%S')} started", flush=True)
    for r in roots:
        print(f"[ui] folder {lib.add_root(r)}", flush=True)
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(lib, port))
    except OSError:
        if _ours(port):
            print(f"[ui] already open at {url}", flush=True)
            if open_browser:
                webbrowser.open(url)
            return 0
        print(f"error: port {port} is taken (try --port)", file=sys.stderr)
        return 1
    httpd.daemon_threads = True
    # the page's "stop" button: shutdown() waits for serve_forever, so from another thread
    lib.quit = lambda: threading.Thread(target=httpd.shutdown, daemon=True).start()
    lib.start()  # after the port is ours: a second `dub ui` must not start dubs too
    print(f"[ui] {url}  (it starts the queued dubs while it runs; stop it from the page or with "
          "Ctrl+C: a dub already started goes on)", flush=True)  # fmt: skip
    if open_browser and not os.environ.get("DUB_NO_BROWSER"):
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    print("[ui] stopped", flush=True)
    return 0


def make_shortcut(name: str = "Dub library") -> Path:
    """A desktop shortcut that opens the page with no window: wscript.exe running launch.vbs,
    which starts `python -m dub.cli ui` hidden (the owner closed the console of `uv run dub
    ui`, and the page with it; the venv's pythonw.exe opened a terminal too)."""
    if sys.platform != "win32":
        raise OSError("the shortcut is made on Windows only")
    repo = mcp_server.repo_root()
    exe = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "wscript.exe"
    script = Path(__file__).with_name("launch.vbs")
    if not (repo / ".venv" / "Scripts" / "python.exe").is_file():
        raise OSError(f"no .venv in {repo}: run `uv sync` there first")
    # WScript.Shell writes a shortcut's paths in the ANSI code page: the owner's "Kiếm tiền"
    # became "Ki?m ti?n" and the shortcut pointed at no folder. It only makes the file here;
    # Shell.Application's link object (Unicode) then sets the paths. The script goes in as
    # -EncodedCommand (UTF-16) so that nothing on the way drops the letters either.
    ps = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
        "$d=[Environment]::GetFolderPath('Desktop');"
        f'$f="$d\\{name}.lnk";'
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($f);"
        '$s.TargetPath="$env:WINDIR\\explorer.exe"; $s.Save();'
        "$sh=New-Object -ComObject Shell.Application;"
        f"$l=$sh.NameSpace($d).ParseName('{name}.lnk').GetLink;"
        f"$l.Path='{exe}';"
        f"$l.Arguments='\"{script}\"';"
        f"$l.WorkingDirectory='{repo}';"
        "$l.ShowCommand=1;"
        "$l.Description='Video dubbing library (dub ui)';"
        "$l.SetIconLocation('imageres.dll', 18);"
        "$l.Save(); Write-Output $f"
    )
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    p = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", enc], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")  # fmt: skip
    if p.returncode != 0:
        raise OSError(p.stderr.strip() or "the shortcut was not made")
    return Path(p.stdout.strip().splitlines()[-1])
