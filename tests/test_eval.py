"""The regression gate (dub.eval): cases, measures, the comparison with the baseline."""

from __future__ import annotations

import json

from dub import eval as ev


def test_local_cases_add_to_and_replace_the_repos(cfg, tmp_path):
    conf = tmp_path / "configs"
    conf.mkdir()
    (conf / "eval.yaml").write_text(
        "seconds: 90\ncases:\n  - {name: a, commons: 'x.ogv', to: vi}\n"
        "  - {name: b, commons: 'y.ogv', to: en}\nchecks:\n  cut_off: [lower, 0]\n",
        encoding="utf-8",
    )
    (tmp_path / "eval.local.yaml").write_text(
        "cases:\n  - {name: b, source: 'D:/b.mp4', to: vi, start: 30}\n"
        "  - {name: c, source: 'D:/c.mp4', to: vi, seconds: 200}\n",
        encoding="utf-8",
    )
    cases, checks = ev.load_cases(conf, tmp_path)
    by = {c.name: c for c in cases}
    assert set(by) == {"a", "b", "c"} and checks == {"cut_off": ["lower", 0]}
    assert by["a"].seconds == 90 and by["b"].source == "D:/b.mp4" and by["b"].start == 30
    assert by["c"].seconds == 200


def test_the_repos_cases_load(cfg):
    cases, checks = ev.load_cases(cfg.root, cfg.root.parent / "no-local-file-here")
    assert len(cases) >= 4 and all(c.to and (c.commons or c.source) for c in cases)
    assert checks["cut_off"] == ["lower", 0]


def test_a_measure_worse_than_its_tolerance_fails_the_gate():
    checks = {"qa_failed": ["lower", 1], "sim_p50": ["higher", 0.02], "cut_off": ["lower", 0]}
    base = {"x": {"qa_failed": 2, "sim_p50": 0.85, "cut_off": 0}}
    ok = {"x": {"qa_failed": 3, "sim_p50": 0.84, "cut_off": 0}}  # within tolerance
    rows, bad = ev.compare(base, ok, checks)
    assert bad == 0 and {r[4] for r in rows} == {"ok"}
    worse = {"x": {"qa_failed": 1, "sim_p50": 0.80, "cut_off": 1}}
    rows, bad = ev.compare(base, worse, checks)
    assert bad == 2
    assert {r[1]: r[4] for r in rows} == {"qa_failed": "better", "sim_p50": "WORSE",
                                          "cut_off": "WORSE"}  # fmt: skip
    rows, bad = ev.compare({}, ok, checks)  # a new case: nothing to compare with
    assert bad == 0 and {r[4] for r in rows} == {"new"}


def test_measures_of_a_job(cfg, tmp_path):
    def unit(i, text, rate, flags=(), passed=True, variant="target", tempo=1.0):
        return {"unit": {"id": f"u{i}"}, "qa": {"passed": passed},
                "placement": {"text": text, "rate": rate, "flags": list(flags),
                              "variant": variant, "tempo": tempo}}  # fmt: skip

    rows = [
        unit(1, "Hôm nay trời rất đẹp và mát mẻ", 0.7),  # 8 syllables read at 0.7: slow
        unit(2, "Không.", 0.5),  # a short line: planned slow on purpose
        unit(3, "Anh đi đâu đấy hả em ơi", 1.0, passed=False, tempo=1.2),  # over 1.1
        unit(6, "Thôi về đi con", 1.0, tempo=0.897),  # at the 0.9 floor, rounded: not under
        unit(4, "Ha ha", 1.0, flags=["original"], variant="original"),
        unit(5, "...", 1.0, flags=["untranslated"]),
    ]
    (tmp_path / "units.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "metrics.json").write_text(json.dumps(
        {"backcheck_cer_p95": 0.08, "voice_sim_ratio_p50": 0.86, "cut_off": 2,
         "tempo_over_1_1": 1, "onset_err_ms_p95": 60}), encoding="utf-8")  # fmt: skip
    m = ev.measure(tmp_path, cfg, "vi")
    assert m["lines"] == 5 and m["qa_failed"] == 1 and m["slow_lines"] == 1
    assert m["cut_off"] == 2 and m["tempo_over_1_1"] == 1 and m["tempo_under_0_9"] == 0
    assert m["onset_p95_ms"] == 60 and m["untranslated"] == 1 and m["cer_p95"] == 0.08
