from __future__ import annotations

import pytest

from dub.core.config import ProviderManifest, RouteRule
from dub.core.router import Router, RoutingError, parse_overrides


def test_override_wins_and_is_traced(cfg):
    r = Router(cfg, overrides=parse_overrides(["mt.*=fake_mt"]))
    tr = r.route("mt.translate", {"src_lang": "en", "tgt_lang": "vi"})
    assert tr.source == "override" and tr.chain == ["fake_mt"]


def test_missing_real_models_give_a_helpful_error(cfg):
    r = Router(cfg)
    with pytest.raises(RoutingError) as e:
        r.route("asr.transcribe", {"src_lang": "vi", "tgt_lang": "en"})
    msg = str(e.value)
    assert "phowhisper_large_ct2" in msg and "--fake" in msg


def test_override_of_wrong_op_is_rejected(cfg):
    r = Router(cfg, overrides=parse_overrides(["tts.synthesize=fake_mt"]))
    with pytest.raises(RoutingError, match="does not serve op"):
        r.route("tts.synthesize", {"tgt_lang": "vi"})


def _cfg_with_tts(cfg):
    """A copy of the config with two fake TTS engines in the vi chain."""
    c = type(cfg)(cfg.root, cfg.dub.model_copy(deep=True), dict(cfg.langpacks), dict(cfg.providers))
    c.langpacks["vi"] = cfg.langpacks["vi"].model_copy(
        update={"chains": {"tts.synthesize": ["fake_tts", "fake_tts_exact"]}}
    )
    return c


def test_langpack_chain_and_rule_require(cfg):
    c = _cfg_with_tts(cfg)
    r = Router(c, profile="final")
    long_unit = r.route("tts.synthesize", {"tgt_lang": "vi", "unit.slot_ms": 5000})
    assert long_unit.source == "langpack"
    assert long_unit.chain == ["fake_tts", "fake_tts_exact"]

    # Rule "short-line": slots < 1.3 s need an exact-duration engine.
    short = r.route("tts.synthesize", {"tgt_lang": "vi", "unit.slot_ms": 900})
    assert short.rule_id == "short-line"
    assert short.chain == ["fake_tts_exact"]
    assert any(x.provider == "fake_tts" and "duration_control" in x.reason for x in short.rejected)


def test_draft_profile_keeps_only_the_incumbent(cfg):
    c = _cfg_with_tts(cfg)
    tr = Router(c, profile="draft").route("tts.synthesize", {"tgt_lang": "vi"})
    assert tr.chain == ["fake_tts"]


def test_capability_filter_language_and_status(cfg):
    c = _cfg_with_tts(cfg)
    c.providers["fake_tts_exact"] = c.providers["fake_tts_exact"].model_copy(
        update={"caps": c.providers["fake_tts_exact"].caps.model_copy(update={"langs": ["en"]})}
    )
    c.providers["fake_tts"] = c.providers["fake_tts"].model_copy(update={"status": "candidate"})
    with pytest.raises(RoutingError) as e:
        Router(c, profile="final").route("tts.synthesize", {"tgt_lang": "vi"})
    assert "candidate" in str(e.value) and "language vi" in str(e.value)


def test_first_matching_rule_wins(cfg):
    c = _cfg_with_tts(cfg)
    c.dub.routes["tts.synthesize"] = [
        RouteRule(id="a", when={"unit.words": {"lte": 3}}, use=["fake_tts_exact"]),
        RouteRule(id="b", when={"unit.words": {"lte": 10}}, use=["fake_tts"]),
    ]
    r = Router(c, profile="final")
    assert r.route("tts.synthesize", {"tgt_lang": "vi", "unit.words": 2}).rule_id == "a"
    assert r.route("tts.synthesize", {"tgt_lang": "vi", "unit.words": 5}).rule_id == "b"
    assert r.route("tts.synthesize", {"tgt_lang": "vi", "unit.words": 50}).source == "langpack"


def test_unknown_runtime_is_unavailable(cfg):
    c = _cfg_with_tts(cfg)
    c.providers["remote"] = ProviderManifest(
        id="remote", op=["tts.synthesize"], runtime="http", env="gpu"
    )
    c.langpacks["vi"] = c.langpacks["vi"].model_copy(
        update={"chains": {"tts.synthesize": ["remote", "fake_tts"]}}
    )
    tr = Router(c, profile="final").route("tts.synthesize", {"tgt_lang": "vi"})
    assert tr.chain == ["fake_tts"]
    assert tr.rejected[0].provider == "remote" and "not running here" in tr.rejected[0].reason


def test_profile_overrides_provider_params(cfg, tmp_path):
    from dub.core.ctx import Ctx
    from dub.core.executor import Executor
    from dub.core.trace import Tracer
    from dub.store import Workspace

    ws = Workspace.open(tmp_path / "ws")
    m = cfg.providers["omnivoice"]
    # E9: drafts use 16 steps; finals too since 2026-12-02 (kit nghe-toc-do: 16 never below 32)
    for profile, steps in (("draft", 16), ("final", 16)):
        cx = Ctx(
            cfg=cfg,
            ws=ws,
            router=Router(cfg, profile=profile),
            executor=Executor(cfg, ws.cas),
            tracer=Tracer(),
            job_id="t",
            log=lambda _m: None,
            facts={},
        )
        assert cx.params_for(m, "tts.synthesize")["num_step"] == steps


def test_a_candidate_runs_only_when_named_on_the_command_line(cfg):
    c = _cfg_with_tts(cfg)
    c.providers["fake_tts"] = c.providers["fake_tts"].model_copy(update={"status": "candidate"})
    tr = Router(c, profile="final").route("tts.synthesize", {"tgt_lang": "vi"})
    assert "fake_tts" not in tr.chain
    r = Router(c, profile="final", overrides=[("tts.synthesize", ["fake_tts"])])
    assert r.route("tts.synthesize", {"tgt_lang": "vi"}).chain[0] == "fake_tts"


def test_an_accent_retry_no_longer_routes_to_vieneu(cfg):
    """The accent-retry rule is off (2026-12-02: it no longer fired, 0 of 2361 drama takes) and
    VieNeu is a candidate: a take with an accent stays on the langpack chain, whose first
    engine is the one that voiced it, so the pipeline's engine_retry skips it."""
    assert not any(r.id == "accent-retry" for r in cfg.dub.routes["tts.synthesize"])
    assert cfg.providers["vieneu_v3_turbo"].status == "candidate"
    assert not cfg.providers["vieneu_v3_turbo"].preload
    c = _cfg_with_tts(cfg)
    facts = {"tgt_lang": "vi", "take.accent_retry": True}
    tr = Router(c, profile="final").route("tts.synthesize", facts)
    assert tr.rule_id is None and tr.chain == ["fake_tts", "fake_tts_exact"]


def test_short_vietnamese_lines_go_to_omnivoice(cfg):
    # M15: with the self-references OmniVoice says short lines best (heard exactly 82% against
    # VieNeu's 55% from the Chinese clip, experiments/short_accent.py); VieNeu had them since M8
    from dub.core.router import rule_matches

    facts = {"tgt_lang": "vi", "line.units": 3, "unit.slot_ms": 1200}
    first = next(r for r in cfg.dub.routes["tts.synthesize"] if rule_matches(r, facts))
    assert first.id == "short-line" and first.require == {"duration_control": "exact"}
    assert cfg.providers["omnivoice"].caps.duration_control == "exact"


def test_op_params_apply_to_their_op_only(cfg):
    # a stronger LLM for text.speakers only: translation params (and cache keys) unchanged
    from dub.core.ctx import Ctx

    m = cfg.providers["claude_cli"]
    assert m.op_params["text.speakers"]["model"] != m.params["model"]
    params_for = Ctx.params_for

    class _Fake:
        router = type("R", (), {"profile": type("P", (), {"params": {}})()})()
        overrides = {"claude_cli": {}}

        def _prompt_params(self, m, op, params=None):
            return {}

    f = _Fake()
    assert params_for(f, m, "text.speakers")["model"] == m.op_params["text.speakers"]["model"]
    assert params_for(f, m, "mt.translate")["model"] == m.params["model"]
    f.overrides = {"claude_cli": {"model": "opus"}}  # --param claude_cli.model=opus wins
    assert params_for(f, m, "text.speakers")["model"] == "opus"


def test_the_speakers_cast_prompt_is_in_the_key_only_when_on(cfg, tmp_path):
    """The prompt_files entry text.speakers+parallel_windows_speakers: the cast prompt's hash
    joins the params (the call key) of text.speakers only with that param on, so every key with
    it off is as before."""
    from dub.core.ctx import Ctx
    from dub.core.executor import Executor
    from dub.core.trace import Tracer
    from dub.store import Workspace

    m = cfg.providers["claude_cli"]
    assert "parallel_windows_speakers" not in m.params  # a line in params changes every key
    ws = Workspace.open(tmp_path / "ws")

    def params(op, overrides=None):
        cx = Ctx(cfg=cfg, ws=ws, router=Router(cfg, profile="final"),
                 executor=Executor(cfg, ws.cas), tracer=Tracer(), job_id="t",
                 log=lambda _m: None, facts={}, params=overrides)  # fmt: skip
        return cx.params_for(m, op)

    off = params("text.speakers")
    assert set(off) == {*m.params, *m.op_params["text.speakers"], "prompt_file", "prompt_hash"}
    assert off["prompt_file"] == m.prompt_files["text.speakers"]
    on = params("text.speakers", {"claude_cli": {"parallel_windows_speakers": True}})
    assert on["prompt_hash"] == off["prompt_hash"] and on["prompt_hash+parallel_windows_speakers"]
    no = params("text.speakers", {"claude_cli": {"parallel_windows_speakers": False}})
    assert "prompt_hash+parallel_windows_speakers" not in no
    translate = params("mt.translate", {"claude_cli": {"parallel_windows_speakers": True}})
    assert not any(k.startswith("prompt_hash+") for k in translate)
