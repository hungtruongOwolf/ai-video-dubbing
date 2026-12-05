"""`dub ui`: the library page finds the videos, marks what became of each, runs the queue two
at a time without racing another dub, stops the pod after, and answers only its own page."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
import types
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from dub import runs
from dub.ui import library, server


def touch(p: Path, data: bytes = b"0123456789") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "videos"
    touch(root / "Series A" / "ep1.mp4")
    touch(root / "Series A" / "ep2.mkv")
    touch(root / "Series A" / "ep1.dub" / "ep1.vi.mp4")  # ep1 is dubbed
    srt = b"1\n00:00:01,000 --> 00:00:02,500\nxin chao\n"
    touch(root / "Series A" / "ep1.dub" / "ep1.vi.srt", srt)
    touch(root / "loose.mov")
    touch(root / "loose.dub-m18" / "loose.vi.mp4")  # an experiment's copy: not a video to dub
    touch(root / "nghe-kit" / "c01.wav")  # a listening kit: no video
    touch(root / ".hidden" / "x.mp4")
    touch(root / "notes.txt")
    (root / "Series B").mkdir()  # empty: somewhere to drop videos
    return root


def test_the_scan_finds_the_videos_and_leaves_the_dubs_out(tree):
    empty: list = []
    vs = library.scan([str(tree)], empty)
    assert sorted((v.folder, v.name) for v in vs) == [
        ("", "loose.mov"), ("Series A", "ep1.mp4"), ("Series A", "ep2.mkv")]  # fmt: skip
    assert (str(tree), "Series B") in empty
    assert len(library.scan([str(tree), str(tree / "Series A")])) == 3  # a root inside a root


def fake_run(ws: Path, videos: list[str], to: str = "vi", log: str = "", pid: int | None = None,
             rid: str = "20261205-100000") -> runs.Run:  # fmt: skip
    d = runs.runs_dir(ws)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rid}.log").write_text(log, encoding="utf-8")
    run = runs.Run(id=rid, video=videos[0], to=to, args=[], log=str(d / f"{rid}.log"),
                   pid=os.getpid() if pid is None else pid,
                   videos=videos if len(videos) > 1 else [])  # fmt: skip
    run.save(d)
    return run


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_each_video_is_marked_done_queued_running_or_failed(tree, tmp_path):
    ws = tmp_path / "ws"
    ep2, loose = str(tree / "Series A" / "ep2.mkv"), str(tree / "loose.mov")
    vs = library.scan([str(tree)])
    library.mark(vs, ws, "vi", [{"video": loose, "to": "vi", "added": 0}])
    st = {v.name: v.status for v in vs}
    assert st == {"ep1.mp4": "done", "ep2.mkv": "new", "loose.mov": "queued"}
    assert [v.output for v in vs if v.name == "ep1.mp4"][0].endswith("ep1.vi.mp4")
    # not done in English
    library.mark(vs := library.scan([str(tree)]), ws, "en", [])
    assert {v.status for v in vs} == {"new"}

    # a dub of ep2 that is alive (this process stands in for it), at step 5
    fake_run(ws, [ep2], log="[pod] 09:40:01 [5/7] translating 503 lines\n")
    library.mark(vs := library.scan([str(tree)]), ws, "vi", [])
    v = next(v for v in vs if v.name == "ep2.mkv")
    assert (v.status, v.step, v.steps, v.stage) == ("running", 5, 7, "translating 503 lines")

    # it ended with an error
    fake_run(ws, [ep2], log="error: the pod did not start\n[exit] 3\n", rid="20261205-100001")
    library.mark(vs := library.scan([str(tree)]), ws, "vi", [])
    v = next(v for v in vs if v.name == "ep2.mkv")
    assert (v.status, v.error) == ("failed", "the pod did not start")

    # its process is gone without an exit line (the window was closed, the laptop shut down)
    fake_run(ws, [ep2], log="[1/7] decoding audio\n", pid=dead_pid(), rid="20261205-100002")
    library.mark(vs := library.scan([str(tree)]), ws, "vi", [])
    assert next(v for v in vs if v.name == "ep2.mkv").status == "stopped"


def test_two_videos_in_one_run_have_their_own_steps(tmp_path):
    a, b = str(tmp_path / "Episode one long name here.mp4"), str(tmp_path / "ep2.mp4")
    run = fake_run(tmp_path, [a, b], log=(
        "[Episode one long name he] [pod] [6/7] voicing and fitting 300 units\n"
        "[ep2] [3/7] finding who speaks when\n"
        "[ep2] error: no speech found\n"))  # fmt: skip
    each = runs.per_video(run)
    assert (each[a]["step"], each[b]["step"]) == (6, 3)
    assert each[b]["error"] == "no speech found" and each[a]["error"] is None


def test_a_batch_is_two_videos_of_one_language_with_names_the_log_tells_apart():
    q = [{"video": f"C:/v/{n}.mp4", "to": to, "added": 0} for n, to in
         [("same name for twenty-four chars A", "vi"), ("same name for twenty-four chars B", "vi"),
          ("x", "en"), ("y", "vi"), ("z", "vi")]]  # fmt: skip
    assert [Path(b["video"]).stem for b in library.next_batch(q)] == [
        "same name for twenty-four chars A", "y"]  # fmt: skip
    assert library.next_batch([]) == []


def test_the_estimate_follows_the_measured_drama():
    e = library.estimate([38 * 60])  # boot 250 s + the 476 s the drama took
    assert e["minutes"] == 12 and e["usd"] == [0.15, 0.18]


class Fake:
    """runs.start and the dub CLI, recorded instead of run."""

    def __init__(self, ws):
        self.ws, self.launched, self.cli_calls, self.n = ws, [], [], 0

    def launch(self, videos, to):
        self.n += 1
        run = fake_run(self.ws, list(videos), to, rid=f"20261205-1100{self.n:02d}")
        self.launched.append(list(videos))
        return run

    def cli(self, *args, timeout=0):
        self.cli_calls.append(args)
        return 0, f"{args[0]} ok"


def test_the_queue_runs_two_at_a_time_then_stops_the_pod(tree, tmp_path):
    ws, fake = tmp_path / "ws", None
    fake = Fake(ws)
    lib = server.Library(ws, Path.cwd(), launch=fake.launch, cli=fake.cli)
    lib.add_root(str(tree))
    by_name = {v.name: v.id for v in lib.videos(0)}
    n = lib.submit([by_name["ep2.mkv"], by_name["loose.mov"], by_name["ep1.mp4"]], "vi")
    assert n == 2  # ep1 is dubbed already
    assert len(fake.launched) == 1 and len(fake.launched[0]) == 2 and lib.queue == []

    lib.tick()  # the run is alive: nothing more, and the pod stays
    assert len(fake.launched) == 1 and fake.cli_calls == []

    with open(runs.runs_dir(ws) / "20261205-110001.log", "a", encoding="utf-8") as f:
        f.write("[exit] 0\n")
    lib.tick()
    deadline = time.time() + 5
    while not fake.cli_calls and time.time() < deadline:
        time.sleep(0.02)
    while lib.downing and time.time() < deadline:
        time.sleep(0.02)
    assert [c[0] for c in fake.cli_calls] == ["down", "billing"]
    assert "billing ok" in lib.pod_note
    lib.tick()
    assert len(fake.cli_calls) == 2  # once


def test_another_dub_alive_holds_the_queue(tree, tmp_path):
    ws = tmp_path / "ws"
    fake = Fake(ws)
    fake_run(ws, ["C:/elsewhere/started-from-claude.mp4"], rid="20261205-090000")
    lib = server.Library(ws, Path.cwd(), launch=fake.launch, cli=fake.cli)
    lib.add_root(str(tree))
    lib.submit([v.id for v in lib.videos(0) if v.name == "loose.mov"], "vi")
    assert fake.launched == [] and len(lib.queue) == 1  # waits: two runs would rent two pods


def test_dropped_files_stay_inside_the_library(tree, tmp_path):
    lib = server.Library(tmp_path / "ws", Path.cwd(), launch=None, cli=None)
    lib.add_root(str(tree))
    t = lib.upload_target(0, "Series A", "ep3.mp4")
    assert t == (tree / "Series A" / "ep3.mp4").resolve()
    assert lib.upload_target(0, "Series A", "ep1.mp4").name == "ep1 (2).mp4"  # taken
    for folder, name in [("..", "x.mp4"), ("Series A/../..", "x.mp4"), ("Series A", "x.exe"),
                         ("Series A/ep1.dub", "x.mp4"), ("Series A", "CON.mp4")]:  # fmt: skip
        with pytest.raises(ValueError):
            lib.upload_target(0, folder, name)
    with pytest.raises(ValueError):
        lib.upload_target(3, "", "x.mp4")
    made = lib.make_folder(0, "Series C: new")
    assert Path(made).name == "Series C_ new" and Path(made).is_dir()
    with pytest.raises(ValueError):
        lib.make_folder(0, "..")


@pytest.fixture
def page(tree, tmp_path):
    fake = Fake(tmp_path / "ws")
    lib = server.Library(tmp_path / "ws", Path.cwd(), launch=fake.launch, cli=fake.cli)
    lib.add_root(str(tree))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.BaseHTTPRequestHandler)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = server.make_handler(lib, port)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                     daemon=True).start()  # fmt: skip
    yield types.SimpleNamespace(port=port, lib=lib, fake=fake, tree=tree)
    httpd.shutdown()


def req(port, method, path, body=None, headers=None, raw=None, ctype="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    h = {"Host": f"127.0.0.1:{port}"}
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
    if data is not None:
        h["Content-Type"] = ctype
    h.update(headers or {})
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    return r.status, r.read(), r


def test_the_page_and_its_state(page):
    code, html, _ = req(page.port, "GET", "/")
    assert code == 200 and b"<title>Dubbing library</title>" in html
    code, body, _ = req(page.port, "GET", "/api/state")
    s = json.loads(body)
    assert code == 200 and {v["name"]: v["status"] for v in s["videos"]}["ep1.mp4"] == "done"
    assert [f["folder"] for f in s["folders"]] == ["", "Series A", "Series B"]
    assert "vi" in s["languages"] and s["batch"] == 2


def test_only_its_own_page_may_ask(page):
    p = page.port
    assert req(p, "GET", "/api/state", headers={"Host": "evil.example:80"})[0] == 403
    ids = [v.id for v in page.lib.videos(0)]
    for h in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
        assert req(p, "POST", "/api/submit", {"ids": ids, "to": "vi"}, headers=h)[0] == 403
    assert req(p, "POST", "/api/submit", raw=b"ids=x", ctype="text/plain")[0] == 415
    assert page.fake.launched == []
    cross = {"Sec-Fetch-Site": "cross-site"}
    up = req(p, "POST", "/api/upload?root=0&folder=&name=a.mp4", raw=b"xx", headers=cross,
             ctype="application/octet-stream")  # fmt: skip
    assert up[0] == 403
    assert not (page.tree / "a.mp4").exists()


def test_a_video_plays_from_any_point_with_its_subtitles(page):
    ep1 = next(v for v in page.lib.videos(0) if v.name == "ep1.mp4")
    code, body, r = req(page.port, "GET", f"/media/{ep1.id}?v=orig", headers={"Range": "bytes=2-5"})
    assert code == 206 and body == b"2345" and r.getheader("Content-Range") == "bytes 2-5/10"
    code, body, _ = req(page.port, "GET", f"/subs/{ep1.id}.vtt?lang=vi")
    assert code == 200 and body.startswith(b"WEBVTT") and b"00:00:01.000 --> 00:00:02.500" in body
    assert req(page.port, "GET", "/media/0123456789ab")[0] == 404


def test_a_dropped_video_is_copied_into_the_folder(page):
    code, body, _ = req(page.port, "POST", "/api/upload?root=0&folder=Series%20B&name=new.mp4",
                        raw=b"video-bytes" * 1000, ctype="application/octet-stream")  # fmt: skip
    assert code == 200, body
    saved = page.tree / "Series B" / "new.mp4"
    assert saved.read_bytes() == b"video-bytes" * 1000
    assert not list((page.tree / "Series B").glob("*.part"))
    code, _, _ = req(page.port, "POST", "/api/upload?root=0&folder=..&name=x.mp4", raw=b"xx",
                     ctype="application/octet-stream")  # fmt: skip
    assert code == 400


def test_the_queue_can_be_reordered(page, tree):
    lib = page.lib
    lib.queue = [{"video": str(tree / n), "to": "vi", "added": 0} for n in ("a.mp4", "b.mp4",
                                                                             "c.mp4")]  # fmt: skip
    ids = [library.video_id(q["video"]) for q in lib.queue]
    code, _, _ = req(page.port, "POST", "/api/queue_order", {"ids": [ids[2], ids[0]]})
    assert code == 200
    assert [Path(q["video"]).name for q in lib.queue] == ["c.mp4", "a.mp4", "b.mp4"]


def test_the_check_panel_records_answers_and_results(page):
    ep1 = next(v for v in page.lib.videos(0) if v.name == "ep1.mp4")
    code, body, _ = req(page.port, "GET", f"/api/check/{ep1.id}")
    detail = json.loads(body)
    assert code == 200 and detail["report"]["verdict"] == "none"
    assert "youtube" in detail["options"]["platforms"] and detail["video"]["output"]
    ok = req(page.port, "POST", "/api/check/answer", {"id": ep1.id, "answers": {"voices": "own"}})
    assert ok[0] == 200
    res = {"id": ep1.id, "platform": "youtube", "field": "copyright", "value": "clean",
           "file": "dub"}  # fmt: skip
    assert req(page.port, "POST", "/api/check/result", res)[0] == 200
    bad = {**res, "value": "great"}
    assert req(page.port, "POST", "/api/check/result", bad)[0] == 400
    s = json.loads(req(page.port, "GET", "/api/state")[1])
    row = next(v for v in s["videos"] if v["id"] == ep1.id)
    assert row["check"]["verdict"] == "partial"
    got = page.lib.checks.record(ep1.path)["results"]["youtube.copyright"]
    assert got["value"] == "clean" and got["file"] == "dub" and got["account"] == "page"
    # the answers belong to the folder: ep2 next to it has them too
    ep2 = next(v for v in page.lib.videos(0) if v.name == "ep2.mkv")
    assert page.lib.checks.answers(ep2.path) == {"voices": "own"}


def test_the_page_can_stop_its_server(page):
    assert req(page.port, "POST", "/api/quit", {})[0] == 404  # not started by serve()
    stopped = []
    page.lib.quit = lambda: stopped.append(True)
    code, body, _ = req(page.port, "POST", "/api/quit", {})
    assert code == 200 and stopped == [True] and json.loads(body)["queue"] == 0
