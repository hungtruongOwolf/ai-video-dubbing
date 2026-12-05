"""dub.checks: the checklist before posting, judged from the platforms' own checks (recorded
from secondary accounts) and the uploader's answers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dub import checks
from dub.cli import main

CFG = checks.load_rules(Path(__file__).resolve().parents[1] / "configs")

ALL_ANSWERS = {"voices": "others", "footage": "own", "music": "none_or_own", "promotional": "no",
               "tiktok_account": "personal", "youtube_format": "long"}  # fmt: skip
ALL_CLEAN = {k: {"value": "clean", "at": 0} for k in CFG["required"]}


def test_every_rule_has_a_judge_a_source_and_a_date():
    ids = [r["id"] for r in CFG["rules"]]
    assert len(ids) == len(set(ids)) and set(ids) == set(checks.JUDGES)
    for r in CFG["rules"]:
        assert r["source"].startswith("https://"), r["id"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["checked"])), r["id"]
        assert r["platform"] in [*CFG["platforms"], "all"] and r["title_vi"], r["id"]
    for key in CFG["required"]:
        platform, field = key.split(".")
        assert field in CFG["results"][platform]


def verdict(answers, results, duration=600.0):
    return checks.report(CFG, answers, {"results": results}, duration)


def test_the_platforms_checks_decide_without_any_answer():
    assert verdict({}, {})["verdict"] == "none"
    assert verdict({"voices": "own"}, {})["verdict"] == "none"  # answers alone check nothing
    rep = verdict({}, ALL_CLEAN)
    assert rep["verdict"] == "ok"
    status = {i["id"]: i["status"] for i in rep["items"]}
    assert status["FOOTAGE"] == status["MUSIC"] == status["TT-CML"] == "na"  # skipped
    assert status["YT-ALTERED"] == "todo"  # "if the voices are not yours"


def test_the_verdict_goes_from_none_to_partial_to_ok():
    assert verdict({}, {})["verdict"] == "none"
    rep = verdict(ALL_ANSWERS, dict(list(ALL_CLEAN.items())[:2]))
    assert rep["verdict"] == "partial" and rep["missing_tools"] == CFG["required"][2:]
    rep = verdict(ALL_ANSWERS, ALL_CLEAN)
    assert rep["verdict"] == "ok"
    # the AI labels on Meta and TikTok and YouTube's altered-content switch: things to do
    todo = sorted(i["id"] for i in rep["items"] if i["status"] == "todo")
    assert todo == ["FB-AI-LABEL", "IG-AI-LABEL", "TT-AI-LABEL", "YT-ALTERED"]
    own = verdict({**ALL_ANSWERS, "voices": "own"}, ALL_CLEAN)
    assert "YT-ALTERED" not in [i["id"] for i in own["items"] if i["status"] == "todo"]


def test_a_short_over_a_minute_with_a_claim_blocks():
    short = {**ALL_ANSWERS, "youtube_format": "short"}
    claim = {**ALL_CLEAN, "youtube.copyright": {"value": "claim_monetized", "at": 0}}
    rep = verdict(short, claim, duration=61.0)
    item = next(i for i in rep["items"] if i["id"] == "YT-SHORTS-1MIN")
    assert (item["status"], rep["verdict"]) == ("block", "fix")
    assert verdict(short, claim, duration=59.0)["verdict"] == "ok"  # the claim only takes money
    assert verdict(ALL_ANSWERS, claim, duration=61.0)["verdict"] == "ok"  # a long video
    rep = verdict({}, claim, duration=61.0)  # not said which: a warning, not a block
    item = next(i for i in rep["items"] if i["id"] == "YT-SHORTS-1MIN")
    assert (item["status"], rep["verdict"]) == ("todo", "ok")


def test_only_the_chosen_platforms_count():
    answers = {**ALL_ANSWERS, "platforms": ["youtube"]}
    rep = verdict(answers, {"youtube.copyright": {"value": "clean", "at": 0}})
    assert rep["verdict"] == "ok" and rep["missing_tools"] == []
    assert {i["platform"] for i in rep["items"]} == {"youtube", "all"}


def test_a_match_on_any_platform_blocks():
    bad_results = [
        ("facebook.copyright", "match"),
        ("instagram.copyright", "muted"),
        ("tiktok.music", "issue"),
        ("youtube.copyright", "claim_blocked_all"),
    ]
    for key, bad in bad_results:
        rep = verdict(ALL_ANSWERS, {**ALL_CLEAN, key: {"value": bad, "at": 0}})
        assert rep["verdict"] == "fix", key


def test_the_store_keeps_answers_per_folder_and_sees_other_writers(tmp_path):
    ep1, ep2 = tmp_path / "Series" / "ep1.mp4", tmp_path / "Series" / "ep2.mp4"
    a, b = checks.Store(tmp_path / "ws"), checks.Store(tmp_path / "ws")
    a.answer(ep1, {"voices": "own"})
    assert b.answers(ep2) == {"voices": "own"}  # the same folder, another process
    b.set_result(ep1, "tiktok", "music", "clean", account="phu-1", evidence="No issues")
    got = a.record(ep1)["results"]["tiktok.music"]
    assert got["value"] == "clean" and got["account"] == "phu-1" and "file" not in got
    a.set_result(ep1, "tiktok", "music", None)
    assert "tiktok.music" not in b.record(ep1)["results"]
    with pytest.raises(ValueError):
        checks.validate(CFG, "tiktok", "music", "great")
    with pytest.raises(ValueError):
        checks.validate_answers(CFG, {"voices": "maybe"})


def test_the_cli_records_and_reports(tmp_path, capsys):
    video = tmp_path / "ep1.mp4"
    video.write_bytes(b"not really a video")
    ws = ["--workspace", str(tmp_path / "ws")]
    assert main(["check", str(video), *ws, "--answer", "voices=own", "--set",
                 "youtube.copyright=clean", "--file", "orig", "--account", "phu-1",
                 "--evidence", "No issues found", "--json"]) == 0  # fmt: skip
    rep = json.loads(capsys.readouterr().out)
    assert rep["results"]["youtube.copyright"]["evidence"] == "No issues found"
    assert rep["answers"] == {"voices": "own"} and rep["verdict"] == "partial"
    assert main(["check", str(video), *ws, "--set", "youtube.copyright=great"]) == 2
    assert main(["check", str(video), *ws, "--answer", "nonsense"]) == 2
    assert main(["check", str(video), *ws]) == 0
    assert "verdict: partial" in capsys.readouterr().out
