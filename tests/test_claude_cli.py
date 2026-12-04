"""The Claude CLI provider, tested with a fake `claude` process (no network, no quota)."""

from __future__ import annotations

import json
import re
import subprocess
import threading

import pytest

from dub.contracts.v1 import (
    AddressTerms,
    CastSheet,
    CastSpeaker,
    ContextReq,
    ContextSheet,
    Relation,
    TranslateReq,
    Unit,
)
from dub.core.provider_api import ProviderError, RunCtx
from dub.providers.claude_cli import ClaudeCLI, LLMContext, inline_schema, translate_prompt


def unit(uid, spk, text, start):
    return Unit(
        id=uid,
        speaker=spk,
        sentence_ids=["s"],
        start_ms=start,
        end_ms=start + 2000,
        text=text,
        n_words=len(text.split()),
    )


@pytest.fixture
def ctx(cfg, ws):
    return RunCtx(
        cas=ws.cas,
        manifest=cfg.providers["claude_cli"],
        params=cfg.providers["claude_cli"].params,
        prompts_dir=cfg.prompts_dir,
        log=lambda m: None,
    )


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def install(reply: dict | None = None, *, code=0, stdout=None):
        def runner(cmd, stdin, env, timeout):
            seen.append({"cmd": cmd, "stdin": stdin, "env": env})
            out = stdout if stdout is not None else json.dumps(reply)
            return subprocess.CompletedProcess(cmd, code, out, "")

        monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
        return seen

    return install


def ok(structured):
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 2,
        "result": json.dumps(structured),
        "structured_output": structured,
    }


def test_schema_has_no_refs():
    s = json.dumps(inline_schema(LLMContext))
    assert "$ref" not in s and "$defs" not in s


def test_context_pass_builds_a_cast_sheet(cfg, ctx, calls, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-be-used")
    seen = calls(
        ok(
            {
                "summary": "A cooking show.",
                "glossary": [{"source": "porridge", "target": "cháo"}],
                "speakers": [
                    {
                        "id": "S1",
                        "name": "Lan",
                        "gender": "unknown",
                        "gender_confidence": 0.4,
                        "age_band": "adult",
                        "role": "host",
                        "style": "warm",
                        "evidence": ["voice only"],
                        "characters": 1,
                    },
                    {
                        "id": "S2",
                        "name": "Tu",
                        "gender": "male",
                        "gender_confidence": 0.95,
                        "age_band": "senior",
                        "role": "guest",
                        "style": None,
                        "evidence": ["'Mr. Tu'"],
                        "characters": 1,
                    },
                ],
                "relations": [
                    {
                        "speaker": "S1",
                        "listener": "S2",
                        "relation": "host to older guest",
                        "formality": "polite",
                        "self_term": "cháu",
                        "other_term": "chú",
                        "since_ms": 0,
                        "confidence": 0.8,
                        "evidence": ["sir"],
                    }
                ],
                "audience": {"formality": "polite", "address_term": "các bạn"},
                "mentioned": [{"name": "mother", "gender": "female", "note": None}],
                "needs_confirmation": ["Is S1 female?"],
            }
        )
    )
    req = ContextReq(src_lang="en", tgt_lang="vi", units=[unit("u1", "S1", "Welcome, Mr. Tu.", 0)])
    sheet = ClaudeCLI(cfg.providers["claude_cli"]).run("mt.context", req, ctx)

    assert isinstance(sheet, ContextSheet)
    assert sheet.cast.relations[0].address["vi"] == AddressTerms(self_term="cháu", other_term="chú")
    assert sheet.cast.audience.address == {"vi": "các bạn"}
    assert sheet.flags == ["Is S1 female?"]

    call = seen[0]
    assert "ANTHROPIC_API_KEY" not in call["env"]
    assert "--bare" not in call["cmd"]
    assert call["cmd"][call["cmd"].index("--tools") + 1] == ""
    assert "Welcome, Mr. Tu." in call["stdin"]
    assert "script supervisor" in call["cmd"][call["cmd"].index("--system-prompt") + 1]


def test_translate_drops_unknown_ids_and_passes_cast_rows(cfg, ctx, calls):
    calls(
        ok(
            {
                "lines": [
                    {
                        "unit_id": "u1",
                        "listener": "S2",
                        "self_term": "cháu",
                        "other_term": "chú",
                        "target": "Chào chú Tư.",
                        "short": "Chào chú.",
                        "long": "Cháu chào chú Tư ạ.",
                        "note": None,
                    },
                    {
                        "unit_id": "zzz",
                        "listener": None,
                        "self_term": None,
                        "other_term": None,
                        "target": "x",
                        "short": "x",
                        "long": "x",
                        "note": None,
                    },
                ]
            }
        )
    )
    sheet = ContextSheet(
        cast=CastSheet(
            speakers=[CastSpeaker(id="S1"), CastSpeaker(id="S2", gender="male")],
            relations=[
                Relation(
                    speaker="S1",
                    listener="S2",
                    address={"vi": AddressTerms(self_term="cháu", other_term="chú")},
                )
            ],
        )
    )
    req = TranslateReq(
        src_lang="en",
        tgt_lang="vi",
        units=[unit("u1", "S1", "Hello Mr. Tu.", 0)],
        context=sheet,
        units_per_s=5.22,
    )
    payload = json.loads(translate_prompt(req))
    assert payload["relations"][0]["self_term"] == "cháu"
    assert payload["lines"][0]["target_units"] == round(2.0 * 5.22)

    batch = ClaudeCLI(cfg.providers["claude_cli"]).run("mt.translate", req, ctx)
    assert [t.unit_id for t in batch.items] == ["u1"]
    assert batch.items[0].other_term == "chú"


@pytest.mark.parametrize(
    "stdout,kind",
    [
        (
            json.dumps(
                {"is_error": True, "subtype": "error", "result": "Claude usage limit reached"}
            ),
            "usage_limit",
        ),
        (json.dumps({"is_error": True, "subtype": "error", "result": "Not logged in"}), "auth"),
        (
            json.dumps({"is_error": False, "subtype": "success", "result": "no json here"}),
            "bad_output",
        ),
        ("garbage", "crash"),
    ],
)
def test_errors_are_classified(cfg, ctx, calls, stdout, kind):
    calls(stdout=stdout, code=0 if kind == "bad_output" else 1)
    req = ContextReq(src_lang="en", tgt_lang="vi", units=[unit("u1", "S1", "Hi.", 0)])
    with pytest.raises(ProviderError) as e:
        ClaudeCLI(cfg.providers["claude_cli"]).run("mt.context", req, ctx)
    assert e.value.kind == kind


def test_llm_sentence_boundaries_in_windows(cfg, ctx, calls):
    from dub.contracts.v1 import BoundaryReq
    from dub.providers.claude_cli import boundary_windows

    assert boundary_windows(10, core=4, context=1) == [(0, 0, 4, 5), (3, 4, 8, 9), (7, 8, 10, 10)]
    words = [f"w{i}" for i in range(10)]
    seen = calls(ok({"ends": [1, 3, 5, 9]}))  # every window answers the same: out-of-window
    prm = {**ctx.params, "window_words": 4, "context_words": 1, "parallel_windows": 1}
    run_ctx = RunCtx(cas=ctx.cas, manifest=ctx.manifest, params=prm, prompts_dir=ctx.prompts_dir,
                     log=ctx.log)  # fmt: skip
    req = BoundaryReq(lang="en", words=words, pauses_ms=[0, 900] + [0] * 8)
    res = ClaudeCLI(cfg.providers["claude_cli"]).run("text.boundaries", req, run_ctx)
    ends = [i for i, p in enumerate(res.probs) if p > 0.5]
    assert ends == [1, 3, 5, 9]  # indices outside a window's core are ignored there
    assert len(seen) == 3
    first = seen[0]["stdin"]
    assert "w1{1} <pause 0.9 s>" in first and "[DECIDE]" in first and "Context after:" in first


def test_an_incomplete_translation_keeps_its_lines_and_names_the_missing(cfg, ctx, calls):
    """M19: a line left out while the others came back: the others are kept and the missing
    one named (the core asks for it alone); nothing translated: a retryable error."""
    calls(ok({"lines": [{"unit_id": "u1", "listener": None, "self_term": None,
                         "other_term": None, "target": "Xin chào.", "short": "Chào.",
                         "long": "Xin chào bạn.", "note": None},
                        {"unit_id": "u3", "listener": None, "self_term": None,
                         "other_term": None, "target": "", "short": "", "long": "",
                         "note": None}]}))  # fmt: skip
    req = TranslateReq(
        src_lang="en", tgt_lang="vi",
        units=[unit("u1", "S1", "Hello.", 0), unit("u2", "S1", "Bye.", 3000),
               unit("u3", "S1", "See you.", 6000)],
        context=ContextSheet(),
    )  # fmt: skip
    batch = ClaudeCLI(cfg.providers["claude_cli"]).run("mt.translate", req, ctx)
    assert [t.unit_id for t in batch.items] == ["u1"] and batch.missing == ["u2", "u3"]
    calls(ok({"lines": []}))
    with pytest.raises(ProviderError) as e:
        ClaudeCLI(cfg.providers["claude_cli"]).run(
            "mt.translate", req.model_copy(update={"units": req.units[1:]}), ctx
        )
    assert e.value.kind == "bad_output" and e.value.retryable and "u2" in str(e.value)


def test_speakers_in_windows_keep_character_ids(cfg, ctx, monkeypatch):
    """Windows go in order and each one sees the characters named before; a line the answer
    leaves out takes the previous speaker on its voice."""
    from dub.contracts.v1 import SpeakerLine, SpeakersReq, SpeakerVoice

    texts = ["How many months?", "Three.", "Boy or girl?", "Boy.", "Where's the money from?"]
    lines = [SpeakerLine(start_ms=i * 1000, end_ms=i * 1000 + 800, text=t,
                         voice="S2" if i == 4 else "S1") for i, t in enumerate(texts)]  # fmt: skip
    answers = iter([
        {"characters": [{"id": "P1", "who": "the employer", "gender": "female", "kind": "person"},
                        {"id": "P2", "who": "the wet nurse", "gender": "female", "kind": "person"}],
         "lines": [{"line": 0, "speaker": "P1", "sure": True},
                   {"line": 1, "speaker": "P2", "sure": True},
                   {"line": 2, "speaker": "P1", "sure": True}]},
        {"characters": [{"id": "P3", "who": "her husband", "gender": "male",
                         "kind": "person"}],
         "lines": [{"line": 4, "speaker": "P3", "sure": True}]},  # line 3 left out
    ])  # fmt: skip
    seen = []

    def runner(cmd, stdin, env, timeout):
        seen.append(stdin)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(next(answers))), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    prm = {**ctx.params, "window_lines": 3, "context_lines": 1}
    run_ctx = RunCtx(cas=ctx.cas, manifest=ctx.manifest, params=prm,
                     prompts_dir=ctx.prompts_dir, log=ctx.log)  # fmt: skip
    req = SpeakersReq(
        lang="en",
        lines=lines,
        voices=[SpeakerVoice(speaker="S1", gender="female", gender_conf=0.9)],
    )
    res = ClaudeCLI(cfg.providers["claude_cli"]).run("text.speakers", req, run_ctx)
    assert res.speaker == ["P1", "P2", "P1", "P1", "P3"]
    assert res.sure == [True, True, True, False, True]
    assert [c.id for c in res.characters] == ["P1", "P2", "P3"]
    assert "0 [00:00.0] V1: How many months?" in seen[0]
    assert "- V1: sounds female" in seen[0] and "- none yet" in seen[0]
    assert "- P2: the wet nurse (female, person)" in seen[1] and "Context before:" in seen[1]


def test_a_wordless_line_may_come_back_empty():
    # Prompt v2 never writes laughter out: a line that is only a cry came back empty and the
    # whole translation failed. Such a line is kept in the original audio anyway.
    from dub.contracts.v1 import ContextSheet, TranslateReq, Unit
    from dub.providers.claude_cli import LLMLine, LLMTranslation, to_batch

    def unit(uid, text):
        return Unit(id=uid, speaker="S1", sentence_ids=[], start_ms=0, end_ms=1000, text=text,
                    n_words=1)  # fmt: skip

    req = TranslateReq(src_lang="zh", tgt_lang="vi", units=[unit("a", "你好"), unit("b", "啊啊啊")],
                       context=ContextSheet(), wordless=["b"])  # fmt: skip
    out = LLMTranslation(lines=[LLMLine(unit_id="a", short="Chào", target="Xin chào",
                                        long="Xin chào anh", listener=None, self_term=None,
                                        other_term=None, note=None)])  # fmt: skip
    batch = to_batch(out, req)
    b = next(t for t in batch.items if t.unit_id == "b")
    assert b.target == "啊啊啊" and b.note == "kept in the original audio"
    # a real line must still come back: named missing (the core asks for it alone)
    assert to_batch(out, req.model_copy(update={"wordless": []})).missing == ["b"]


# ---------------------------------------------------------------- text.speakers, parallel windows


def _speakers_req(n):
    from dub.contracts.v1 import SpeakerLine, SpeakersReq, SpeakerVoice

    lines = [SpeakerLine(start_ms=i * 1000, end_ms=i * 1000 + 800, text=f"line {i}",
                         voice="S1" if i % 2 else "S2") for i in range(n)]  # fmt: skip
    voices = [SpeakerVoice(speaker="S1", gender="female", gender_conf=0.9)]
    return SpeakersReq(lang="en", lines=lines, voices=voices)


def _speakers_ctx(ctx, **params):
    prm = {**ctx.params, "window_lines": 3, "context_lines": 1, **params}
    return RunCtx(cas=ctx.cas, manifest=ctx.manifest, params=prm, prompts_dir=ctx.prompts_dir,
                  log=ctx.log)  # fmt: skip


def _char(cid, who, gender="unknown", kind="person"):
    return {"id": cid, "who": who, "gender": gender, "kind": kind}


def _window_of(stdin):
    return int(re.search(r"\[DECIDE\]\n(\d+) ", stdin).group(1))


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_speakers_param_off_makes_the_same_calls(cfg, ctx, monkeypatch):
    """parallel_windows_speakers false (or absent): today's calls, one window after the other,
    with the window prompt only."""
    req = _speakers_req(5)
    answers = {
        0: {"characters": [_char("P1", "the employer", "female")],
            "lines": [{"line": i, "speaker": "P1", "sure": True} for i in range(3)]},
        3: {"characters": [_char("P2", "her husband", "male")],
            "lines": [{"line": i, "speaker": "P2", "sure": True} for i in (3, 4)]},
    }  # fmt: skip
    runs = []
    for params in ({}, {"parallel_windows_speakers": False}):
        seen = []

        def runner(cmd, stdin, env, timeout, seen=seen):
            seen.append((cmd, stdin))
            out = json.dumps(ok(answers[_window_of(stdin)]))
            return subprocess.CompletedProcess(cmd, 0, out, "")

        monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
        res = ClaudeCLI(cfg.providers["claude_cli"]).run(
            "text.speakers", req, _speakers_ctx(ctx, **params)
        )
        assert res.speaker == ["P1", "P1", "P1", "P2", "P2"]
        runs.append(seen)
    assert runs[0] == runs[1] and len(runs[0]) == 2
    system = (cfg.prompts_dir / "text_speakers.v1.md").read_text(encoding="utf-8")
    assert all(_flag(cmd, "--system-prompt") == system for cmd, _ in runs[0])
    assert runs[0][0][1] == (
        "Language: en\n\n"
        "Voices (audio model, weak evidence):\n"
        "- V1: sounds female (confidence 0.90), age band unknown\n\n"
        "Known characters (keep these ids):\n- none yet\n\n"
        "[DECIDE]\n0 [00:00.0] V2: line 0\n1 [00:01.0] V1: line 1\n2 [00:02.0] V2: line 2\n"
        "[/DECIDE]\n\n"
        "Context after:\n3 [00:03.0] V1: line 3"
    )
    assert "- P1: the employer (female, person)" in runs[0][1][1]  # the second saw the first


@pytest.mark.parametrize("by", ["param", "request"])
def test_speakers_parallel_windows_start_from_the_cast(cfg, ctx, monkeypatch, by):
    """With the param on, or the request carrying the cast prompt's hash (dub.yaml
    speakers.parallel_windows): one call for the cast of the whole script, then every window
    at the same time (the barrier times out if they run one after the other), each given the
    cast."""
    req = _speakers_req(9)  # windows 0-2, 3-5, 6-8
    params = {"parallel_windows_speakers": True}
    if by == "request":
        req, params = req.model_copy(update={"cast_first": "hash"}), {}
    cast = {"characters": [_char("P1", "the employer", "female"),
                           _char("P2", "the wet nurse", "female")]}  # fmt: skip
    barrier = threading.Barrier(3, timeout=10)
    seen = []
    lock = threading.Lock()

    def runner(cmd, stdin, env, timeout):
        with lock:
            seen.append((cmd, stdin))
        if "[SCRIPT]" in stdin:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(cast)), "")
        barrier.wait()  # all three windows are in flight before any of them answers
        a = _window_of(stdin)
        out = {"characters": [], "lines": [{"line": i, "speaker": "P1" if i % 2 else "P2",
                                            "sure": True} for i in range(a, a + 3)]}  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(out)), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    res = ClaudeCLI(cfg.providers["claude_cli"]).run(
        "text.speakers", req, _speakers_ctx(ctx, **params)
    )
    assert len(seen) == 4
    cast_cmd, cast_stdin = seen[0]
    assert "[SCRIPT]\n0 [00:00.0] V2: line 0\n" in cast_stdin
    assert "8 [00:08.0] V2: line 8\n[/SCRIPT]" in cast_stdin
    assert "[DECIDE]" not in cast_stdin and "Known characters" not in cast_stdin
    cast_system = (cfg.prompts_dir / "text_speakers_cast.v1.md").read_text(encoding="utf-8")
    assert _flag(cast_cmd, "--system-prompt") == cast_system
    assert '"lines"' not in _flag(cast_cmd, "--json-schema")
    windows = sorted(seen[1:], key=lambda s: _window_of(s[1]))
    assert [_window_of(s) for _, s in windows] == [0, 3, 6]
    for _, stdin in windows:
        assert "- P1: the employer (female, person)" in stdin
        assert "- P2: the wet nurse (female, person)" in stdin
    assert res.speaker == ["P2", "P1", "P2", "P1", "P2", "P1", "P2", "P1", "P2"]
    assert [c.id for c in res.characters] == ["P1", "P2"] and all(res.sure)


def test_cast_window_splits_a_long_script_into_smaller_windows(cfg, ctx, monkeypatch):
    """A request read cast first with cast_window 2 (dub.yaml speakers.cast_window_lines):
    windows of 2 lines all at once, not the engine's 3; without cast_first the field is
    ignored (the windows one after the other, as before)."""
    req = _speakers_req(6).model_copy(update={"cast_first": "hash", "cast_window": 2})
    cast = {"characters": [_char("P1", "the employer", "female")]}
    seen = []
    lock = threading.Lock()

    def runner(cmd, stdin, env, timeout):
        with lock:
            seen.append(stdin)
        if "[SCRIPT]" in stdin:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(cast)), "")
        a = _window_of(stdin)
        n = len(re.search(r"\[DECIDE\]\n(.*?)\[/DECIDE\]", stdin, re.S).group(1).splitlines())
        out = {"characters": [], "lines": [{"line": i, "speaker": "P1", "sure": True}
                                           for i in range(a, a + n)]}  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(out)), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    res = ClaudeCLI(cfg.providers["claude_cli"]).run("text.speakers", req, _speakers_ctx(ctx))
    assert sorted(_window_of(s) for s in seen if "[DECIDE]" in s) == [0, 2, 4]
    assert res.speaker == ["P1"] * 6
    seen.clear()
    plain = req.model_copy(update={"cast_first": None})
    ClaudeCLI(cfg.providers["claude_cli"]).run("text.speakers", plain, _speakers_ctx(ctx))
    assert [_window_of(s) for s in seen] == [0, 3] and not any("[SCRIPT]" in s for s in seen)


def test_parallel_windows_merge_new_characters_by_name(cfg, ctx, monkeypatch):
    """Two windows name the same new person ("the doctor" / "The Doctor.") with ids of their
    own: one id. A different new person under the clashing id P3 keeps an id of its own."""
    req = _speakers_req(9)
    answers = {
        0: {"characters": [_char("P3", "the doctor", "male")],
            "lines": [{"line": 0, "speaker": "P1", "sure": True},
                      {"line": 1, "speaker": "P3", "sure": True},
                      {"line": 2, "speaker": "P1", "sure": True}]},
        3: {"characters": [_char("P1", "the employer", "female"),
                           _char("P7", "The Doctor.", "male")],
            "lines": [{"line": 3, "speaker": "P7", "sure": True},
                      {"line": 4, "speaker": "P1", "sure": False},
                      {"line": 5, "speaker": "P7", "sure": True}]},
        6: {"characters": [_char("P3", "the cook", "female")],
            "lines": [{"line": 6, "speaker": "P3", "sure": True},
                      {"line": 7, "speaker": "P1", "sure": True}]},  # line 8 left out
    }  # fmt: skip
    cast = {"characters": [_char("P1", "the employer", "female")]}

    def runner(cmd, stdin, env, timeout):
        out = cast if "[SCRIPT]" in stdin else answers[_window_of(stdin)]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(out)), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    res = ClaudeCLI(cfg.providers["claude_cli"]).run(
        "text.speakers", req, _speakers_ctx(ctx, parallel_windows_speakers=True)
    )
    assert [(c.id, c.who, c.gender) for c in res.characters] == [
        ("P1", "the employer", "female"),
        ("P2", "the doctor", "male"),
        ("P3", "the cook", "female"),
    ]
    assert res.speaker == ["P1", "P2", "P1", "P2", "P1", "P2", "P3", "P1", "P3"]
    # as one window after the other: a line left out takes the last speaker on its voice
    assert res.sure == [True, True, True, True, False, True, True, True, False]


def test_name_new_characters_keeps_different_people_apart():
    from dub.contracts.v1 import Character
    from dub.providers.claude_cli import LLMSpeakers, name_new_characters

    cast = [Character(id="P1", who="Steward Sun", gender="male"),
            Character(id="P2", who="a maid", gender="unknown")]  # fmt: skip

    def window(chars, speakers):
        return LLMSpeakers.model_validate({
            "characters": chars,
            "lines": [{"line": i, "speaker": s, "sure": True} for i, s in enumerate(speakers)],
        })  # fmt: skip

    outs = name_new_characters(
        [
            window([_char("P5", "steward sun", "male"), _char("P6", "the guard", "male")],
                   ["P5", "P6", "P9"]),  # P9: lines given to an id the window did not name
            window([_char("P5", "The maid", "female"), _char("P6", "the guard", "female")],
                   ["P5", "P6", "P9"]),
            window([_char("P1", "someone else", "male"), _char("P4", "unnamed", "male"),
                    _char("P5", "the guard", "unknown")], ["P1", "P4", "P5"]),
        ],
        cast,
    )  # fmt: skip
    got = [[x.speaker for x in o.lines] for o in outs]
    assert got[0] == ["P1", "P3", "P4"]  # the cast's name; a new guard; P9 gets a free id
    # "The maid" is the cast's "a maid" (article and case aside; its gender was unknown); a
    # female guard is not the male one; this window's P9 is not the first window's P9
    assert got[1] == ["P2", "P5", "P6"]
    # a cast id stays itself whatever the window calls it; "unnamed" never matches by name; a
    # guard of unknown gender joins the first guard
    assert got[2] == ["P1", "P7", "P3"]
    assert [c.id for c in outs[2].characters] == ["P1", "P7", "P3"]


def test_a_script_of_one_window_keeps_its_call_key():
    """cast_first is only set past one window; unset, it is left out of the call key, so the
    readings of short videos stay cached (M19)."""
    from dub.core.keys import call_key

    req = _speakers_req(5)
    kw = dict(op="text.speakers", provider="claude_cli", impl_version="3", weights_rev=None,
              params={}, seed=0)  # fmt: skip
    assert call_key(**kw, request=req) == call_key(
        **kw, request=req.model_copy(update={"cast_first": None})
    )
    assert call_key(**kw, request=req) != call_key(
        **kw, request=req.model_copy(update={"cast_first": "hash"})
    )


def test_speakers_with_given_lines_read_only_the_others(cfg, ctx, monkeypatch):
    """M19 (early readings): lines already attributed are shown with their speaker and kept;
    undecided lines close together share a window (context_lines 1: within 2 lines), every
    window at once, no cast call; a new character the windows name gets an id of its own."""
    from dub.contracts.v1 import Character

    req = _speakers_req(12).model_copy(update={
        "given": ["P1", "P2", "", "P1", "P2", "P1", "P2", "P1", "", "", "P2", "P1"],
        "known": [Character(id="P1", who="the employer"), Character(id="P2", who="the nurse")],
    })  # fmt: skip
    seen = []
    lock = threading.Lock()

    def runner(cmd, stdin, env, timeout):
        with lock:
            seen.append(stdin)
        a = _window_of(stdin)
        rows = re.search(r"\[DECIDE\]\n(.*?)\[/DECIDE\]", stdin, re.S).group(1).splitlines()
        out = {"characters": [_char("P9", "a steward", "male")],
               "lines": [{"line": a + k, "speaker": "P9", "sure": True}
                         for k in range(len(rows))]}  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, json.dumps(ok(out)), "")

    monkeypatch.setattr(ClaudeCLI, "runner", staticmethod(runner))
    res = ClaudeCLI(cfg.providers["claude_cli"]).run("text.speakers", req, _speakers_ctx(ctx))
    assert not any("[SCRIPT]" in s for s in seen)  # the cast is given
    assert sorted(_window_of(s) for s in seen) == [2, 8]  # lines 8 and 9 share a window
    assert all("= P1" in s and "already attributed" in s for s in seen)
    new = next(c.id for c in res.characters if c.who == "a steward")
    assert new not in ("P1", "P2")
    want = list(req.given)
    for i in (2, 8, 9):
        want[i] = new
    assert res.speaker == want
    assert [res.sure[i] for i in (0, 2)] == [True, True]
