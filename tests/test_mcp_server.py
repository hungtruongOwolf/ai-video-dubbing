"""The MCP server's helpers (dub.mcp_server) and the plugin's launcher."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dub import mcp_server as ms

ROOT = Path(__file__).resolve().parents[1]


def test_claude_desktop_config_keeps_the_other_servers(tmp_path):
    path = tmp_path / "Claude" / "claude_desktop_config.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}),
                    encoding="utf-8")  # fmt: skip
    ms.install_desktop(path, "C:/uv.exe", Path("E:/repo"))
    cfg = json.loads(path.read_text(encoding="utf-8"))
    assert cfg["theme"] == "dark" and cfg["mcpServers"]["other"] == {"command": "x"}
    assert cfg["mcpServers"]["ai-dubbing"]["args"][-2:] == ["dub", "mcp"]
    assert path.with_suffix(".json.bak").exists()  # the previous file, kept


def test_jobs_are_named_or_given_by_path_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "workspace", lambda: tmp_path)
    job = tmp_path / "jobs" / "a-vi-final-1"
    job.mkdir(parents=True)
    (job / "units.json").write_text(json.dumps([
        {"unit": {"id": "u1", "start_ms": 1500, "speaker": "S1", "text": "都坐下了"},
         "placement": {"text": "Ngồi xuống đi."}, "translation": {"listener": "S2"}},
        {"unit": {"id": "u2", "start_ms": 9000, "speaker": "S2", "text": "谢谢"},
         "placement": {"text": "Cảm ơn."}, "translation": {}},
    ], ensure_ascii=False), encoding="utf-8")  # fmt: skip
    assert ms.job_dir("a-vi-final-1") == job and ms.job_dir(str(job)) == job
    with pytest.raises(ValueError):
        ms.job_dir("../secrets")
    hits = ms.find_in_job("a-vi-final-1", "ngồi XUỐNG")
    assert [h["unit_id"] for h in hits] == ["u1"] and hits[0]["time_s"] == 1.5
    assert hits[0]["source"] == "都坐下了" and hits[0]["listener"] == "S2"
    assert [h["unit_id"] for h in ms.find_in_job("a-vi-final-1", "谢谢")] == ["u2"]


def test_the_server_lists_its_tools():
    pytest.importorskip("mcp")
    import asyncio

    server = ms.build()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"setup_check", "status", "dub_start", "dub_progress", "job_report",
                     "find_lines", "lesson_add", "pod_down", "billing", "check_report",
                     "check_record", "check_answer"}  # fmt: skip


def test_the_plugin_launcher_finds_the_checkout(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("launch", ROOT / "claude-plugin" / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.delenv("DUB_HOME", raising=False)
    monkeypatch.setattr(launch, "REGISTERED", tmp_path / "none")
    assert launch.checkout() == ROOT  # the plugin folder inside the checkout
    monkeypatch.setenv("DUB_HOME", str(tmp_path))  # not a checkout: skipped
    assert launch.checkout() == ROOT
    plugin = json.loads((ROOT / "claude-plugin" / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert market["plugins"][0]["name"] == plugin["name"] == "ai-dubbing"


def test_progress_can_wait_for_the_end_of_a_dub(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio
    import threading
    import time

    from dub import runs

    monkeypatch.setattr(ms, "workspace", lambda: tmp_path)
    monkeypatch.setattr(ms, "WAIT_POLL_S", 0.05)
    log = tmp_path / "runs" / "20261201-000000.log"
    run = runs.Run(id="20261201-000000", video="a.mp4", to="vi", args=[], log=str(log))
    run.save(runs.runs_dir(tmp_path))
    log.write_text("[pod] [2/7] transcribing\n", encoding="utf-8")

    def finish():
        time.sleep(0.4)
        with open(log, "a", encoding="utf-8") as f:
            f.write("error: boom\n[exit] 3\n")

    threading.Thread(target=finish).start()
    t0 = time.monotonic()
    res = asyncio.run(ms.build().call_tool("dub_progress", {"wait_minutes": 1}))
    out = json.loads(res.content[0].text)
    assert out["state"] == "failed" and out["exit"] == 3
    assert time.monotonic() - t0 < 10  # returned when it ended, not after the minute
    quick = asyncio.run(ms.build().call_tool("dub_progress", {"run_id": run.id}))
    assert json.loads(quick.content[0].text)["state"] == "failed"


def test_claude_desktop_from_the_store_keeps_its_config_in_its_package(tmp_path, monkeypatch):
    monkeypatch.setattr(ms.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert ms.desktop_config_path() == tmp_path / "Roaming" / "Claude" / (
        "claude_desktop_config.json")  # fmt: skip
    roaming = tmp_path / "Local" / "Packages" / "Claude_pzs8" / "LocalCache" / "Roaming" / "Claude"
    roaming.mkdir(parents=True)
    assert ms.desktop_config_path() == roaming / "claude_desktop_config.json"
