"""M19: one eval case that fails does not hide the others; a dropped download is retried."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from dub import eval as ev
from dub import remote
from dub.store import Workspace


def test_a_failed_case_is_reported_and_the_others_measured(tmp_path, monkeypatch, cfg):
    ws = Workspace.open(tmp_path / "ws")
    cases = [ev.Case(name="good", to="vi"), ev.Case(name="bad", to="vi")]
    monkeypatch.setattr(ev, "excerpt", lambda c, root, log=print: tmp_path / f"{c.name}.mka")
    monkeypatch.setattr(ev, "measure", lambda d, cfg, lang: {"qa_failed": 1})
    (ws.root / "eval").mkdir(parents=True)
    (ws.root / "eval" / "baseline.json").write_text(
        json.dumps({"at": "x", "cases": {"good": {"qa_failed": 1}, "bad": {"qa_failed": 0}}}),
        encoding="utf-8",
    )

    def run_case(c, file):
        if c.name == "bad":
            raise TimeoutError("The read operation timed out")
        return tmp_path / "job-good"

    said: list[str] = []
    checks = {"qa_failed": ["lower", 0]}
    assert ev.run_eval(cases, checks, ws, cfg, run_case, log=said.append) == 1
    assert any("bad FAILED: TimeoutError" in s for s in said)
    assert any("did not finish: bad" in s for s in said)
    last = json.loads((ws.root / "eval" / "last.json").read_text(encoding="utf-8"))
    assert list(last["cases"]) == ["good"]  # measured, the failed one left out
    assert ev.run_eval(cases, checks, ws, cfg, run_case, save=True, log=said.append) == 1
    assert "baseline NOT saved" in said[-1]


def test_a_download_that_drops_is_fetched_again(tmp_path, monkeypatch):
    calls = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=0):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise TimeoutError("The read operation timed out")
        return Resp(b"m4a bytes")

    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    d = remote.Dubd("http://pod", "t" * 24)
    out = d.download("/cas/x.m4a", tmp_path / "dub.m4a")
    assert out.read_bytes() == b"m4a bytes" and len(calls) == 2

    def down(req, timeout=0):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(remote.urllib.request, "urlopen", down)
    with pytest.raises(remote.RemoteError, match="download of /cas/x.m4a failed"):
        d.download("/cas/x.m4a", tmp_path / "again.m4a")


def test_an_excerpt_cut_before_needs_no_network(tmp_path, monkeypatch):
    from dub import eval as ev

    def offline(_title):
        raise OSError("no network")

    monkeypatch.setattr(ev, "_commons_url", offline)
    case = ev.Case(name="en-address", commons="x.ogv", to="vi", start=0, seconds=120)
    (tmp_path / "en-address.0-120.mka").write_bytes(b"x")
    assert ev.excerpt(case, tmp_path) == tmp_path / "en-address.0-120.mka"
