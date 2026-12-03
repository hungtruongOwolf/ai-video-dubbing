"""Style guides and the reviewer's lessons in the translator's prompt (dub.ops.style)."""

from __future__ import annotations

import json
import subprocess

from dub.contracts.v1 import ContextSheet, Edit, Lesson, TranslateReq, Unit
from dub.core.provider_api import RunCtx
from dub.ops import style
from dub.providers.claude_cli import ClaudeCLI, translate_prompt


def _root(tmp_path):
    sd = tmp_path / "prompts" / "style"
    sd.mkdir(parents=True)
    (sd / "vi.md").write_text("Say it like a Vietnamese actor.", encoding="utf-8")
    (sd / "zh-vi.md").write_text("了 is not always rồi.", encoding="utf-8")
    return tmp_path


def test_guides_and_lessons_of_the_pair_are_composed(tmp_path):
    root = _root(tmp_path)
    assert style.add_lesson(
        root,
        "zh",
        "vi",
        Lesson(src="都坐下了", bad="Ngồi xuống rồi.", good="Ngồi xuống đi.", why="an invitation"),
    )
    # the same correction of the same line is not recorded twice
    assert not style.add_lesson(
        root, "zh", "vi", Lesson(src="都坐下了", bad="x", good="Ngồi xuống đi.")
    )
    text = style.compose(root, "zh-CN", "vi")
    assert "Say it like a Vietnamese actor." in text and "了 is not always rồi." in text
    assert "rejected: Ngồi xuống rồi." in text and "better: Ngồi xuống đi." in text
    assert "why: an invitation" in text
    # another pair: its target guide only, none of zh-vi's traps or lessons
    other = style.compose(root, "en", "vi")
    assert "Vietnamese actor" in other and "rồi" not in other
    assert style.compose(root, "zh", "ja") == ""


def test_past_the_cap_the_lessons_closest_to_the_window_are_kept():
    lessons = [Lesson(src=s, bad="a", good="b") for s in ["你们聊", "谢谢你", "坐下了", "主意多"]]
    assert style.pick(lessons, "", 10) == lessons
    kept = style.pick(lessons, "都坐下了 就别一道谢了", 2)
    assert [x.src for x in kept] == ["谢谢你", "坐下了"]  # in the file's order


def test_lines_rewritten_on_the_review_page_become_lessons(tmp_path):
    rows = [
        {"unit": {"id": "u1", "text": "都坐下了"},
         "placement": {"variant": "edit", "text": "Ngồi đi."},
         "translation": {"target": "Ngồi xuống rồi.", "short": "Ngồi rồi."}},
        {"unit": {"id": "u2", "text": "好"}, "placement": {"variant": "short", "text": "Ừ."},
         "translation": {"target": "Được.", "short": "Ừ."}},
    ]  # fmt: skip
    (tmp_path / "units.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    edits = [Edit(id="1", unit_id="u1", field="text", value="Ngồi đi.", ts=0),
             Edit(id="2", unit_id="u2", field="text", value="Ừ.", ts=0),  # same as the machine's
             Edit(id="3", unit_id="u1", field="seed", value=2, ts=0)]  # fmt: skip
    got = style.harvest(tmp_path, edits, "v.mp4")
    assert [(x.src, x.bad, x.good) for x in got] == [("都坐下了", "Ngồi xuống rồi.", "Ngồi đi.")]


def test_the_style_text_goes_into_the_system_prompt_not_the_payload(cfg, ws, monkeypatch):
    seen = []

    def runner(cmd, stdin, env, timeout):
        seen.append((cmd, stdin))
        out = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
               "structured_output": {"lines": [{"unit_id": "u1", "target": "Ngồi đi.",
                                                "short": "Ngồi đi.", "long": "Ngồi xuống đi.",
                                                "listener": None, "self_term": None,
                                                "other_term": None, "note": None}]}}  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    m = cfg.providers["claude_cli"]
    ctx = RunCtx(cas=ws.cas, manifest=m, params=m.params, prompts_dir=cfg.prompts_dir,
                 log=lambda _: None)  # fmt: skip
    u = Unit(
        id="u1",
        speaker="S1",
        sentence_ids=["s"],
        start_ms=0,
        end_ms=1000,
        text="都坐下了",
        n_words=4,
    )
    req = TranslateReq(src_lang="zh", tgt_lang="vi", units=[u], context=ContextSheet(),
                       style="# Corrections by the reviewer\nNGOI-DI")  # fmt: skip
    ClaudeCLI(m).run("mt.translate", req, ctx)
    cmd, stdin = seen[0]
    system = cmd[cmd.index("--system-prompt") + 1]
    assert system.endswith("NGOI-DI") and "NGOI-DI" not in stdin
    assert "NGOI-DI" not in translate_prompt(req)
    # a new lesson is a new request: the call key changes, the window is translated again
    assert req.model_dump() != req.model_copy(update={"style": ""}).model_dump()


def test_the_repo_guides_load_for_zh_vi(cfg):
    text = style.compose(cfg.root, "zh", "vi")
    assert "# How this target language is spoken" in text
    assert "# Traps of this source language for this target language" in text
