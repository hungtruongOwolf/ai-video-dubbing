"""End to end on the laptop: demo video -> fake dub -> valid video with 2 audio + 2 subtitle
tracks, and a rerun that is served 100% from the cache."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from dub.cli import main
from dub.ops.media import probe
from tests.conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.fixture(scope="module")
def demo(tmp_path_factory, demo_files) -> Path:
    from tests.conftest import copy_demo

    return copy_demo(demo_files, tmp_path_factory.mktemp("demo"))


def run(video: Path, ws: Path, *extra: str) -> int:
    return main(["run", str(video), "--to", "vi", "--fake", "--workspace", str(ws), *extra])


def last_report(ws: Path) -> str:
    reports = sorted((ws / "jobs").glob("*/report.md"), key=lambda p: p.stat().st_mtime)
    return reports[-1].read_text(encoding="utf-8")


def test_fake_dub_produces_a_valid_video_and_reruns_from_cache(demo, tmp_path, capsys):
    ws = tmp_path / "ws"
    assert run(demo, ws) == 0
    first = capsys.readouterr().out
    out = demo.parent / "interview.dub" / "interview.vi.mp4"
    assert out.exists()

    streams = probe(out)["streams"]
    kinds = [s["codec_type"] for s in streams]
    # the dub is the only audio track: players that ignore the default flag cannot pick the
    # original language by mistake
    assert kinds.count("video") == 1 and kinds.count("audio") == 1 and kinds.count("subtitle") == 2
    langs = [s.get("tags", {}).get("language") for s in streams if s["codec_type"] == "audio"]
    assert langs == ["vie"]
    src_dur = float(probe(demo)["format"]["duration"])
    assert abs(float(probe(out)["format"]["duration"]) - src_dur) < 0.5

    report = last_report(ws)
    assert "| tts.synthesize | fake_tts |" in report
    assert "## Cast sheet" in report

    assert run(demo, ws) == 0
    second = capsys.readouterr().out
    calls = [ln for ln in second.splitlines() if ln.startswith("calls:")][0]
    n, hits = [int(x) for x in calls.replace(",", "").split() if x.isdigit()]
    assert n == hits, calls
    assert "calls:" in first


def test_job_folder_has_review_files(demo, tmp_path):
    ws = tmp_path / "ws"
    assert run(demo, ws) == 0
    job = next((ws / "jobs").iterdir())
    for name in ("report.md", "trace.json", "routes.jsonl", "cast.json", "units.json"):
        assert (job / name).exists(), name
    trace = json.loads((job / "trace.json").read_text(encoding="utf-8"))
    names = {e["name"] for e in trace["traceEvents"]}
    assert "tts.synthesize" in names and "text.segment" in names
    assert "audio.voice_profile" in names  # voice hints for the cast sheet
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    assert all(u["placement"]["audio_key"] for u in units)
    assert all(u["unit"]["end_ms"] - u["unit"]["start_ms"] <= 15000 for u in units)
    # M3: every line is heard again (the fake ASR hears exactly the text) and measured.
    assert all(u["backcheck_cer"] == 0.0 for u in units)
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
    assert m["units_over_15s"] == 0 and m["onset_err_ms_p95"] >= 0 and m["drift_ms"] == 0
    assert m["speedup_p95"] >= 1.0 and m["backcheck_cer_p50"] == 0.0
    assert "## Sync and quality" in (job / "report.md").read_text(encoding="utf-8")
    seg = json.loads((job / "segmentation.json").read_text(encoding="utf-8"))
    assert seg["units"] and seg["sentences"]


def test_exact_duration_engine_and_subs_only(demo, tmp_path):
    ws = tmp_path / "ws"
    assert run(demo, ws, "--use", "tts.synthesize=fake_tts_exact") == 0
    assert "| tts.synthesize | fake_tts_exact |" in last_report(ws)
    assert run(demo, ws, "--subs-only", "--out-dir", str(tmp_path / "subs")) == 0
    assert (tmp_path / "subs" / "interview.vi.srt").exists()
    assert not (tmp_path / "subs" / "interview.vi.mp4").exists()


def test_without_fake_the_error_explains_what_is_missing(demo, tmp_path, capsys):
    # --no-hardsubs: the error comes before any model, the OCR of the picture took 13 s here
    assert main(["run", str(demo), "--to", "vi", "--workspace", str(tmp_path / "ws"),
                 "--no-hardsubs"]) == 3  # fmt: skip
    err = capsys.readouterr().err
    assert "No runnable provider" in err and "--fake" in err


def test_bench_seg_analyses_a_video_without_dubbing(demo, tmp_path, capsys):
    import re

    from dub.demo import SCRIPT

    sentences = []
    for _spk, text, _pause in SCRIPT:
        sentences += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]
    golden = tmp_path / "golden.txt"
    golden.write_text("\n".join(sentences), encoding="utf-8")
    scores = tmp_path / "scores.json"
    ws = tmp_path / "ws"
    args = ["bench", "seg", str(demo), "--golden", str(golden), "--from", "en", "--fake"]
    assert main([*args, "--workspace", str(ws), "--json", str(scores)]) == 0
    out = capsys.readouterr().out
    assert "translating" not in out and "voicing" not in out  # phase A only
    s = json.loads(scores.read_text(encoding="utf-8"))
    assert s["tol1"]["n_gold"] > 5 and s["tol1"]["f1"] > 0.8  # rules on a punctuated replay
    assert (Path(s["job"]) / "segmentation.json").exists() and "analysis" in s["job"]


def test_final_profile_runs_the_qa_gate_take_by_take(demo, tmp_path):
    ws = tmp_path / "ws"
    assert run(demo, ws, "--profile", "final", "--speakers", "2") == 0
    job = next(p for p in (ws / "jobs").iterdir() if "final" in p.name)
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    assert all(u["qa"] and u["qa"]["passed"] for u in units)
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
    assert m["qa_passed"] == 1.0 and m["speakers"] >= 1 and "ref_sim" in m
    # M14: every short wording checked for lost meaning (the fake checker keeps them all)
    assert m["short_checked"] >= 1 and m["short_flagged"] == 0 and sum(m["variants"].values())
    if (job / "emotion.json").exists():  # written when the emotion provider ran
        emo = json.loads((job / "emotion.json").read_text(encoding="utf-8"))
        assert emo["labels"] and emo["vocals16_key"] and emo["lines"]
        line = next(iter(emo["lines"].values()))
        assert len(line["source"]) == len(emo["labels"])


def test_confirm_cast_stops_before_translation_then_corrections_apply(demo, tmp_path, capsys):
    ws = tmp_path / "ws"
    assert run(demo, ws, "--confirm-cast") == 0
    out = capsys.readouterr().out
    assert "# Cast sheet" in out and "translating" not in out and "dub edit" in out
    job = next((ws / "jobs").iterdir())
    assert (job / "cast.md").exists() and not (job / "units.json").exists()
    assert main(["edit", str(demo), "--to", "vi", "--workspace", str(ws),
                 "cast", "S1", "name=Ana", "gender=female"]) == 0  # fmt: skip
    capsys.readouterr()
    assert run(demo, ws) == 0
    out = capsys.readouterr().out
    assert "translating" in out
    cast = json.loads((job / "cast.json").read_text(encoding="utf-8"))["cast"]
    s1 = next(s for s in cast["speakers"] if s["id"] == "S1")
    assert s1["name"] == "Ana" and s1["gender"] == "female" and s1["locked"]


def test_bench_speed_reports_stages_lanes_and_ops(demo, tmp_path, capsys):
    out_json = tmp_path / "speed.json"
    args = ["bench", "speed", str(demo), "--fake", "--workspace", str(tmp_path / "ws")]
    assert main([*args, "--json", str(out_json)]) == 0
    text = capsys.readouterr().out
    assert "[6/7] voicing" in text and "tts.synthesize" in text
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert [s["stage"][:5] for s in rep["stages"]] == [f"[{k}/7]" for k in range(1, 8)]
    assert rep["wall_s"] > 0 and rep["media_s"] > 50 and rep["gpu_util_mean"] is None
    assert sum(s["wall_s"] for s in rep["stages"]) <= rep["wall_s"] + 0.5
    # --fresh: a second run recomputes every line once (results of the run itself are reused:
    # the voicing pass finds the lines voiced ahead during translation)
    assert main([*args, "--fresh"]) == 0
    job = next((tmp_path / "ws" / "jobs").iterdir())
    events = json.loads((job / "trace.json").read_text())["traceEvents"]
    synth = [e for e in events if e["name"] == "tts.synthesize" and e["ph"] == "X"]
    lines = [e for e in synth if not e["args"]["subject"].startswith("calibration")]
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    per_unit = Counter(e["args"]["subject"] for e in lines)
    assert set(per_unit) == {x["unit"]["id"] for x in units}
    # once each; twice when an engine without duration control got the short wording on a
    # prediction and the full line was voiced to measure it (never a line voiced again)
    assert max(per_unit.values()) <= 2


def test_one_source_many_targets_shares_the_analysis(demo, tmp_path, capsys):
    ws = tmp_path / "ws"
    out_dir = tmp_path / "multi"
    args = ["run", str(demo), "--to", "vi,es", "--fake", "--workspace", str(ws)]
    assert main([*args, "--out-dir", str(out_dir)]) == 0
    out = capsys.readouterr().out
    assert "[vi] " in out and "[es] " in out
    assert (out_dir / "interview.vi.mp4").exists() and (out_dir / "interview.es.mp4").exists()
    jobs = sorted(p.name for p in (ws / "jobs").iterdir())
    assert any("-vi-" in j for j in jobs) and any("-es-" in j for j in jobs)


def test_param_overrides_reach_the_call_keys():
    from dub.core.pipeline import parse_params

    assert parse_params(["whisper_large_v3.batch_size=16", "omnivoice.model=x/y"]) == {
        "whisper_large_v3": {"batch_size": 16},
        "omnivoice": {"model": "x/y"},
    }
    with pytest.raises(ValueError):
        parse_params(["batch_size=16"])


def test_dub_settings_can_be_overridden_for_one_run(cfg):
    import pytest

    from dub.core.pipeline import parse_params, with_settings

    params = parse_params(["dub.voice.audition=4", "dub.mix.match_level=false"])
    new = with_settings(cfg, params["dub"])
    assert new.dub.voice.audition == 4 and new.dub.mix.match_level is False
    assert cfg.dub.voice.audition != 4  # the loaded config is untouched
    with pytest.raises(ValueError, match="no setting"):
        with_settings(cfg, {"voice.auditon": 1})
    with pytest.raises(ValueError, match="no section"):
        with_settings(cfg, {"vocie.audition": 1})


def test_leftover_source_characters_are_foreign_in_a_latin_target():
    from dub.core.pipeline import _foreign_script

    vi = _foreign_script("vi")
    assert vi.findall("Phủ 钱府 ở thành Đông") == ["钱", "府"]
    assert not vi.findall("Phủ Tiền ở thành Đông, 3 lạng")
    assert _foreign_script("zh") is None and _foreign_script("ja") is None


def test_merged_voices_lead_to_a_finer_diarization_once():
    from types import SimpleNamespace

    from dub.contracts.v1 import CastSheet, CastSpeaker, ContextSheet
    from dub.core.pipeline import JobSpec, _finer_diarization

    def cx(threshold):
        route = SimpleNamespace(chain=["ecapa_cluster"])
        return SimpleNamespace(
            router=SimpleNamespace(route=lambda op, facts: route), facts={},
            cfg=SimpleNamespace(providers={"ecapa_cluster": None}),
            params_for=lambda m, op: {"threshold": threshold},
        )  # fmt: skip

    def sheet(*chars):
        speakers = [CastSpeaker(id=f"S{i}", characters=c) for i, c in enumerate(chars, 1)]
        return ContextSheet(summary="", cast=CastSheet(speakers=speakers))

    spec = JobSpec(audio_key="a", source_name="v.mp4", tgt_lang="vi")
    assert _finer_diarization(cx(0.85), sheet(1, 1), spec) is None  # nothing merged
    assert _finer_diarization(cx(0.85), sheet(3, 1), spec) == 0.75
    assert _finer_diarization(cx(0.75), sheet(2, 1), spec) is None  # floor 0.7: once only
    hinted = JobSpec(audio_key="a", source_name="v.mp4", tgt_lang="vi", speakers_hint=6)
    assert _finer_diarization(cx(0.85), sheet(3), hinted) is None  # the user said how many


def test_a_line_the_translator_keeps_leaving_empty_is_kept_original(demo, tmp_path, monkeypatch):
    """The 38-minute drama failed on one line: Whisper heard "by bwd6" in a gap, and the
    translator left it empty on every try. Its window is asked again in halves; the line
    alone still fails, so it keeps its original audio, without a subtitle."""
    import asyncio

    from dub.core.provider_api import ProviderError
    from dub.providers.fake import FakeMT

    fast_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s, *a, **k: fast_sleep(min(s, 0.01), *a, **k))
    real = FakeMT.op_mt_translate
    asked: list[int] = []

    def translate(self, req, ctx):
        asked.append(len(req.units))
        bad = [u.id for u in req.units if "Thank you, Lan" in u.text]
        if bad:
            msg = f"translation incomplete: 1 of {len(req.units)} lines missing ({bad[0]})"
            raise ProviderError(msg, kind="bad_output", retryable=True)
        return real(self, req, ctx)

    monkeypatch.setattr(FakeMT, "op_mt_translate", translate)
    ws = tmp_path / "ws"
    assert run(demo, ws, "--speakers", "2") == 0
    job = next(p for p in (ws / "jobs").iterdir() if p.is_dir())
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
    assert m["untranslated_original"] == 1
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    lost = [u for u in units if "Thank you, Lan" in u["unit"]["text"]]
    assert len(lost) == 1 and lost[0]["placement"]["variant"] == "original"
    srt = demo.parent / "interview.dub" / "interview.vi.srt"
    assert "Thank you, Lan" not in srt.read_text(encoding="utf-8")
    assert 1 in asked and max(asked) > 1  # the window first, then its halves down to the line


def test_a_line_left_out_of_a_window_is_asked_for_alone(demo, tmp_path, monkeypatch):
    """M19: the translator leaves one line out of a window and translates the rest: the rest
    is kept and the line asked for alone (with its window as context), not the window again
    whole and in halves (~100 s of the drama's critical path)."""
    from dub.providers.fake import FakeMT

    real = FakeMT.op_mt_translate
    asked: list[tuple[list[str], list[str]]] = []  # (units, context before) of each call

    def translate(self, req, ctx):
        asked.append(([u.text for u in req.units], [u.id for u in req.before]))
        out = real(self, req, ctx)
        if len(req.units) > 1:
            bad = [u.id for u in req.units if "Thank you, Lan" in u.text]
            out = out.model_copy(
                update={"items": [t for t in out.items if t.unit_id not in bad], "missing": bad}
            )
        return out

    monkeypatch.setattr(FakeMT, "op_mt_translate", translate)
    ws = tmp_path / "ws"
    assert run(demo, ws, "--speakers", "2") == 0
    job = next(p for p in (ws / "jobs").iterdir() if p.is_dir())
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
    assert not m.get("untranslated_original")
    units = json.loads((job / "units.json").read_text(encoding="utf-8"))
    line = next(u for u in units if "Thank you, Lan" in u["unit"]["text"])
    assert line["placement"]["variant"] != "original" and "[vi]" in line["placement"]["text"]
    with_it = [(u, b) for u, b in asked if any("Thank you, Lan" in t for t in u)]
    assert [len(u) for u, _ in with_it] == [12, 1]  # its window once, then the line alone
    assert with_it[1][1]  # with the lines before it as context


def test_short_wordings_are_checked_while_the_forms_of_address_are_fixed(
    demo, tmp_path, monkeypatch
):
    """M19: the short wordings are checked beside the address rounds: the lines of the windows
    not translated again at once, those of the window translated again (a CJK character left in
    its first translation) once it is final, each on the wording it is voiced from."""
    import threading

    from dub.providers.fake import FakeMT

    translate, check = FakeMT.op_mt_translate, FakeMT.op_mt_check_short
    calls: list[set[str]] = []  # the lines of each check call
    checked: dict[str, list[str]] = {}
    lock = threading.Lock()
    bad: dict = {"first": None, "ids": set(), "again": 0}

    def op_translate(self, req, ctx):
        out = translate(self, req, ctx)
        with lock:
            if bad["first"] is None:
                bad["first"], bad["ids"] = req.units[0].id, {u.id for u in req.units}
            if req.units[0].id == bad["first"] and not req.feedback:
                first = out.items[0]
                out.items[0] = first.model_copy(update={"target": first.target + " 好",
                                                        "short": first.short + " 好"})  # fmt: skip
            bad["again"] += bool(req.feedback)
        return out

    def op_check(self, req, ctx):
        with lock:
            calls.append({it.unit_id for it in req.items})
            for it in req.items:
                checked.setdefault(it.unit_id, []).append(it.short)
        return check(self, req, ctx)

    monkeypatch.setattr(FakeMT, "op_mt_translate", op_translate)
    monkeypatch.setattr(FakeMT, "op_mt_check_short", op_check)
    ws = tmp_path / "ws"
    assert run(demo, ws, "--profile", "final", "--speakers", "2") == 0
    job = next(p for p in (ws / "jobs").iterdir() if "final" in p.name)
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
    assert bad["again"] == 1 and len(calls) == 2
    # the lines of the other windows in one check, those of the window translated again in
    # another (made once it was final)
    assert any(c and not c & bad["ids"] for c in calls)
    assert any(c and c <= bad["ids"] for c in calls)
    # every line checked once, on the wording without the leftover character
    assert all(len(v) == 1 for v in checked.values()), checked
    assert not any("好" in s for v in checked.values() for s in v)
    assert m["short_checked"] == len(checked)
