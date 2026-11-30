"""Background dubs for the MCP server (dub.runs): the log is read back as state and results."""

from __future__ import annotations

import json

from dub import runs


def test_progress_reads_the_stage_then_the_results(tmp_path):
    log = tmp_path / "r.log"
    log.write_text(
        "[pod] 09:40:01 [3/7] translating 503 lines\n"
        "[pod] 09:53:59 [7/7] mixing and writing subtitles\n"
        "[laptop] muxing into the original video\n\n"
        "video:     E:\\out\\a.vi.mp4\n"
        "subtitles: E:\\out\\a.vi.srt\n"
        "           E:\\out\\a.zh.srt\n"
        "report:    E:\\ws\\jobs\\a-vi-final-1\\report.md\n",
        encoding="utf-8",
    )
    run = runs.Run(id="1", video="a.mp4", to="vi", args=[], log=str(log))
    p = runs.progress(run)
    assert p["state"] == "running" and p["stage"] == "7/7 mixing and writing subtitles"
    assert p["video_file"] == "E:\\out\\a.vi.mp4"
    assert p["subtitles"] == ["E:\\out\\a.vi.srt", "E:\\out\\a.zh.srt"]
    assert p["job_dir"].endswith("a-vi-final-1")
    with open(log, "a", encoding="utf-8") as f:
        f.write("[exit] 0\n")
    assert runs.progress(run)["state"] == "done"
    log.write_text("error: commit abc is not pushed\n[exit] 4\n", encoding="utf-8")
    p = runs.progress(run)
    assert p["state"] == "failed" and p["exit"] == 4 and "not pushed" in p["last_lines"][0]


def test_a_finished_job_gives_its_measures_and_review_lines(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps(
        {"qa_passed": 0.98, "cut_off": 2, "unused": 1}), encoding="utf-8")  # fmt: skip
    (tmp_path / "report.md").write_text(
        "# Job report\n\n## Residual risks\n\nResidual risks: 2 of 9 lines worth a listen.\n\n"
        "-  12.0 s `u1` risk 3: Được.\n-  40.5 s `u2` risk 2: Không.\n- ... 3 more in units.json\n"
        "\n- Calls: 594 (cache hits: 593)\n- Sentences: 12, dub units: 13\n\n## Calls per op\n",
        encoding="utf-8",
    )
    s = runs.job_summary(tmp_path)
    assert s["metrics"] == {"qa_passed": 0.98, "cut_off": 2}
    assert s["review"]["summary"].startswith("Residual risks: 2 of 9")
    lines = s["review"]["lines"]
    assert [ln.split("`")[1] for ln in lines[:2]] == ["u1", "u2"]
    assert lines[2:] == ["... 3 more in units.json"]  # not the call counts under them


def test_run_ids_cannot_name_other_files(tmp_path):
    import pytest

    with pytest.raises(KeyError):
        runs.load(tmp_path, "../pod")


def test_the_runner_writes_the_exit_code(tmp_path, monkeypatch):
    import dub.cli

    monkeypatch.setattr(dub.cli, "main", lambda args: 3 if args == ["x"] else 0)
    log = tmp_path / "r.log"
    import sys

    out, err = sys.stdout, sys.stderr
    try:
        assert runs._main([str(log), "x"]) == 3
    finally:
        sys.stdout, sys.stderr = out, err
    assert log.read_text(encoding="utf-8").strip().endswith("[exit] 3")
