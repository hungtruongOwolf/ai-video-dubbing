"""Target-language references in the actor's own voice (voice.self_ref, dub.ops.self_ref)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dub.contracts.v1 import JoinReq
from dub.ops.audio_io import read_wav, write_wav
from dub.ops.self_ref import Candidate, check, join, pick, pick_relaxed
from tests.conftest import requires_ffmpeg


def _c(p=0.999, cer=0.0, closest="S2", sim=0.6, gender="male") -> Candidate:
    return Candidate(text="x", audio_key="k", dur_ms=2500, p_lang=p, cer=cer, closest=closest,
                     sim=sim, gender=gender)  # fmt: skip


def test_a_candidate_must_sound_vietnamese_say_its_words_and_stay_its_speaker():
    assert check(_c(), "S2", "male", "vi", 0.98, 0.1) == []
    # ref_accent.py: lines voiced from the 8.4 s Chinese clips had p(vi) 0.627
    assert check(_c(p=0.63), "S2", "male", "vi", 0.98, 0.1) == ["p(vi) 0.63"]
    assert check(_c(cer=0.2), "S2", "male", "vi", 0.98, 0.1) == ["CER 0.20"]
    # the two mothers of the drama: S4 heard closer to S7
    assert check(_c(closest="S7"), "S2", "male", "vi", 0.98, 0.1) == ["closer to S7"]
    assert check(_c(gender="female"), "S2", "male", "vi", 0.98, 0.1) == ["heard female"]


def test_a_candidate_barely_closer_to_its_speaker_than_to_another_is_not_kept():
    # S10 of the drama passed by 0.002-0.017 and its lines drifted to S5 and S4
    c = _c(closest="S10", gender="female")
    c.margin = 0.005
    assert check(c, "S10", "female", "vi", 0.98, 0.1, 0.02) == ["margin 0.005"]
    c.margin = 0.045
    assert check(c, "S10", "female", "vi", 0.98, 0.1, 0.02) == []


def test_what_was_not_measured_does_not_fail_a_candidate():
    # no language ID (an ASR that forces its language), one speaker, no gender either side
    c = _c(p=None, closest=None, gender="unknown")
    assert check(c, "S2", "male", "vi", 0.98, 0.1) == []
    assert check(_c(), "S2", "unknown", "vi", 0.98, 0.1) == []


def test_the_passing_candidates_closest_to_the_actor_are_joined_in_their_order():
    cands = [_c(p=0.99, sim=0.5), _c(p=0.999, sim=0.5), _c(p=0.985, sim=0.7), _c(sim=0.9)]
    cands[3].failed = ["closer to S7"]
    assert pick(cands, 2) == [1, 2]  # the closest voice, then the more Vietnamese of a tie
    assert pick(cands, 1) == [2]
    for c in cands:
        c.failed = ["CER 0.30"]
    assert pick(cands, 2) == []


def test_none_passing_keeps_the_most_vietnamese_that_failed_only_on_the_language():
    # the drama's lead, 2026-12-02: all eight at p(vi) 0.94-0.98, CER 0 -> no reference, and
    # 20 of his lines failed the QA gate cloned from the Chinese clip
    ps = [0.978, 0.9434, 0.9697, 0.9785, 0.0]
    cands = [_c(p=p) for p in ps]
    for c in cands:
        c.failed = check(c, "S2", "male", "vi", 0.98, 0.1)
    cands[1].failed.append("CER 0.11")  # failed on its words too: never kept
    assert pick(cands, 2) == []
    assert pick_relaxed(cands, 2, "vi", 0.9) == [0, 3]  # the two most Vietnamese, in order
    assert pick_relaxed(cands, 2, "vi", 0.99) == []  # none above the floor
    cands[3].failed.append("closer to S7")
    assert pick_relaxed(cands, 2, "vi", 0.9) == [0, 2]


def test_clips_are_joined_with_a_gap_and_their_spans_returned(tmp_path):
    from dub.store.cas import CAS

    cas = CAS(tmp_path / "cas")
    keys = []
    for n in (24000, 12000):  # 1.0 s and 0.5 s at 24 kHz
        p = tmp_path / f"{n}.wav"
        write_wav(p, np.full(n, 0.1, dtype=np.float32), 24000)
        keys.append(cas.put_file(p))
    res = join(JoinReq(audio_keys=keys, gap_ms=250), cas)
    assert res.spans == [(0, 1000), (1250, 1750)] and res.dur_ms == 1750
    x, sr = read_wav(cas.path(res.audio_key))
    assert sr == 24000 and len(x) == 42000
    assert np.all(x[24000:30000] == 0) and abs(float(x[100, 0]) - 0.1) < 1e-3


@requires_ffmpeg
def test_lines_are_voiced_from_their_self_reference(tmp_path, monkeypatch, demo_files):
    """With an engine that copies the reference's language, every line is voiced from a clip
    built by the job (or the fallback it logged), never from the source-language clip."""
    from dub.cli import main
    from dub.ops import self_ref
    from dub.providers.fake import FakeTTS
    from tests.conftest import copy_demo

    asked: list[tuple[str, str | None, str | None]] = []
    real = FakeTTS.op_tts_synthesize

    def synth(self, req, ctx):
        asked.append((req.unit_id, req.voice_key, req.voice_text))
        return real(self, req, ctx)

    monkeypatch.setattr(FakeTTS, "op_tts_synthesize", synth)
    # the fake voice print cannot tell the fake clones' speakers apart
    real_check = self_ref.check
    monkeypatch.setattr(self_ref, "check", lambda *a: [w for w in real_check(*a)
                                                       if not w.startswith("closer")])  # fmt: skip
    video = copy_demo(demo_files, tmp_path / "demo")
    ws = tmp_path / "ws"
    args = ["run", str(video), "--to", "vi", "--fake", "--workspace", str(ws), "--speakers", "2",
            "--use", "tts.synthesize=fake_tts_exact",
            "--param", "dub.voice.self_ref=true"]  # fmt: skip
    assert main(args) == 0
    job = next(p for p in (ws / "jobs").iterdir() if p.is_dir())
    sr = json.loads((job / "self_refs.json").read_text(encoding="utf-8"))
    refs = json.loads((job / "refs.json").read_text(encoding="utf-8"))
    rows = sr["rows"]
    assert {r["speaker"] for r in rows if r["kind"] == "reference"} <= {
        r["speaker"] for r in refs["refs"]
    }
    # the first 6 sentences (voice.self_ref_first), all 8 when fewer than 2 of them pass
    assert all(len(r["candidates"]) == 6 or sum(not c["failed"] for c in r["candidates"][:6]) < 2
               for r in rows)  # fmt: skip
    m = json.loads((job / "metrics.json").read_text(encoding="utf-8"))["self_refs"]
    assert m["reference"]["clips"] == sum(r["kind"] == "reference" for r in rows)

    source_clips = {r["audio_key"] for r in [*refs["refs"], *refs["styles"]]}
    built = {r["ref"] for r in rows if "ref" in r}
    fallback = {r["fallback"] for r in rows if r.get("fallback") not in (None, "reference")}
    kept = {r["clip"] for r in rows if "ref" not in r and "fallback" not in r}
    assert built and m["reference"]["built"] == len([r for r in rows if r["kind"] == "reference"])
    lines = [(u, k, t) for u, k, t in asked if not u.startswith(("self-ref", "calibration"))]
    assert lines and {k for _, k, _ in lines} <= built | fallback | kept
    assert not ({k for _, k, _ in lines} & source_clips - fallback - kept)
    # a built reference is cloned with its Vietnamese sentences as its transcript
    said = {r["ref"]: " ".join(r["candidates"][i]["text"] for i in r["kept"])
            for r in rows if "ref" in r}  # fmt: skip
    assert all(t == said[k] for _, k, t in lines if k in said)


def test_emotion_sentences_win_when_one_passes_and_never_by_the_neutral_rules():
    from dub.ops.self_ref import pick_emotion

    neutral = [_c(p=0.99, sim=0.7), _c(p=0.995, sim=0.6)]
    emo = [_c(p=0.99), _c(p=0.985), _c(p=0.999)]
    for c, pe in zip(emo, (0.2, 0.9, 0.0), strict=True):
        c.emotion, c.p_emotion = "angry", pe
    cands = neutral + emo
    for c in cands:
        c.failed = check(c, "S2", "male", "vi", 0.98, 0.1)
    assert pick_emotion(cands, 2) == [2, 3]  # the two most angry, in their order
    cands[3].failed = ["CER 0.20"]
    assert pick_emotion(cands, 2) == [2, 4]  # no floor on the emotion (the owner's test)
    for c in emo:
        c.failed = ["p(vi) 0.90"]
    assert pick_emotion(cands, 2) == []  # none passed: the neutral ones are picked next
    assert pick(cands, 2) == [0, 1]


def test_a_clip_can_hold_references_in_several_emotions():
    from dub.ops.self_ref import pick_emotion

    cands = [_c(), _c(), _c(), _c()]
    for c, (lab, pe) in zip(cands, (("sad", 0.9), ("sad", 0.4), ("happy", 0.8), ("happy", 0.9)),
                            strict=True):  # fmt: skip
        c.emotion, c.p_emotion = lab, pe
    assert pick_emotion(cands, 2, "sad") == [0, 1]
    assert pick_emotion(cands, 1, "happy") == [3]
    assert pick_emotion(cands, 2, "angry") == []


def _self_refs_run(
    cfg, tmp_path, monkeypatch, rounds: int, fails: set[str], name: str, cascade: bool = True,
    ranked: bool = False, first: int = 0,
):  # fmt: skip
    """dub.core.pipeline._self_refs on the fake engines: S1's reference clip and a delivery
    clip of S1 heard angry; the candidates whose sentence is in `fails` fail their checks.
    Returns the result, the (clip, unit id) pairs the TTS voiced, the calls and the log."""
    import asyncio

    from dub.contracts.v1 import RefBank, VoiceRef
    from dub.core.ctx import Ctx
    from dub.core.executor import Executor
    from dub.core.pipeline import _self_refs, with_settings
    from dub.core.router import Router
    from dub.core.trace import Tracer
    from dub.ops import self_ref
    from dub.pod.server import overrides_for
    from dub.providers.fake import FakeEmotion, FakeTTS
    from dub.store import Workspace

    voiced: list[tuple[str, str]] = []
    real = FakeTTS.op_tts_synthesize

    def synth(self, req, ctx):
        voiced.append((req.voice_key, req.unit_id))
        return real(self, req, ctx)

    monkeypatch.setattr(FakeTTS, "op_tts_synthesize", synth)
    monkeypatch.setattr(self_ref, "check", lambda c, *a: ["CER 0.50"] if c.text in fails else [])
    c = with_settings(cfg, {"voice.self_ref_rounds": rounds, "voice.self_ref_keep": 2,
                            "voice.self_ref_cascade": cascade,
                            "voice.self_ref_ranked": ranked,
                            "voice.self_ref_first": first})  # fmt: skip
    ws = Workspace.open(tmp_path / name)
    clips = []
    for i, uid in enumerate((None, "u7")):
        p = tmp_path / f"{name}-{i}.wav"
        write_wav(p, np.full(24000, 0.05 * (i + 1), dtype=np.float32), 24000)
        clips.append(VoiceRef(speaker="S1", audio_key=ws.cas.put_file(p), text="ni hao",
                              seconds=1.0, unit_id=uid))  # fmt: skip
    log: list[str] = []
    cx = Ctx(
        cfg=c, ws=ws, executor=Executor(c, ws.cas), tracer=Tracer(), job_id=name,
        router=Router(c, overrides=overrides_for(c, ["tts.synthesize=fake_tts_exact"], True)),
        facts={"src_lang": "zh", "tgt_lang": "vi"}, log=log.append,
    )  # fmt: skip
    res = asyncio.run(_self_refs(
        cx, RefBank(refs=[clips[0]]), clips, c.langpack("vi"), "vi", False, {"S1": "male"},
        log.append, {clips[1].audio_key: "angry"}, FakeEmotion.LABELS, {},
    ))  # fmt: skip
    keys = [r.audio_key for r in clips]
    return res, [(keys.index(k), u) for k, u in voiced], [s.op for s in cx.stats], log


def test_self_ref_rounds_0_voices_every_sentence_at_once(cfg, tmp_path, monkeypatch):
    res, voiced, ops, _ = _self_refs_run(cfg, tmp_path, monkeypatch, 0, set(), "all")
    assert sorted(voiced) == sorted([(0, f"self-ref-S1-{k}") for k in range(8)]
                                    + [(1, f"self-ref-S1-{k}") for k in range(16)])  # fmt: skip
    assert [len(r["candidates"]) for r in res.rows] == [8, 16]
    # the emotion and the gender of every take in one call each, as before the rounds
    assert ops.count("audio.emotion") == 1 and ops.count("audio.voice_profile") == 1
    assert res.rows[0]["kept"] == [0, 1] and res.rows[1]["emotion"] == "angry"


def test_self_ref_rounds_stop_a_group_once_enough_of_it_pass(cfg, tmp_path, monkeypatch):
    res, voiced, ops, log = _self_refs_run(cfg, tmp_path, monkeypatch, 4, set(), "r4")
    # the first four of each group: neutral k 0-3, the delivery clip's angry ones k 8-11
    want = [(0, k) for k in range(4)] + [(1, k) for k in (0, 1, 2, 3, 8, 9, 10, 11)]
    assert sorted(voiced) == sorted((j, f"self-ref-S1-{k}") for j, k in want)
    assert ops.count("audio.emotion") == 1 and ops.count("audio.voice_profile") == 1
    assert "12 of 24 sentences voiced (1 round of" in " ".join(log)
    ref, deliv = res.rows
    assert len(ref["candidates"]) == 4 and len(deliv["candidates"]) == 8
    assert ref["kept"] == [0, 1] and deliv["emotion"] == "angry"
    assert all(deliv["candidates"][i]["emotion"] == "angry" for i in deliv["kept"])


def test_self_ref_rounds_go_on_while_too_few_pass_and_kept_points_at_the_voiced(
    cfg, tmp_path, monkeypatch
):
    lp = cfg.langpack("vi")
    angry = lp.self_ref_emotion["angry"]
    # one of the first four angry sentences passes: that group goes on; the neutral ones stop
    res, voiced, ops, log = _self_refs_run(cfg, tmp_path, monkeypatch, 4, set(angry[:3]), "on")
    assert sorted(u for j, u in voiced if j == 1) == sorted(
        f"self-ref-S1-{k}" for k in (0, 1, 2, 3, *range(8, 16))
    )
    assert sorted(u for j, u in voiced if j == 0) == [f"self-ref-S1-{k}" for k in range(4)]
    assert ops.count("audio.emotion") == 2 and ops.count("audio.voice_profile") == 2
    assert "16 of 24 sentences voiced (2 rounds of" in " ".join(log)
    deliv = res.rows[1]
    cs = deliv["candidates"]  # neutral k 0-3, then angry k 8-15: k 8 is index 4
    assert [c["text"] for c in cs] == lp.self_ref[:4] + angry
    assert deliv["emotion"] == "angry" and len(deliv["kept"]) == 2
    texts = [cs[i]["text"] for i in deliv["kept"]]
    assert set(texts) <= set(angry[3:]) and all(not cs[i]["failed"] for i in deliv["kept"])
    assert res.by_key[deliv["clip"]].text == " ".join(texts)


def test_self_ref_rounds_that_voice_every_sentence_give_what_one_round_gives(
    cfg, tmp_path, monkeypatch
):
    lp = cfg.langpack("vi")
    # one sentence of each group passes: every round goes on to the last sentence
    fails = set(lp.self_ref[1:]) | set(lp.self_ref_emotion["angry"][:-1])
    one, _, _, _ = _self_refs_run(cfg, tmp_path, monkeypatch, 0, fails, "one")
    rounds, voiced, _, _ = _self_refs_run(cfg, tmp_path, monkeypatch, 4, fails, "rounds")
    assert len(voiced) == 24
    assert rounds.rows == one.rows and rounds.by_key == one.by_key
    assert rounds.by_emotion == one.by_emotion


def test_the_cascade_skips_the_checks_after_a_failure_and_keeps_the_same_references(
    cfg, tmp_path, monkeypatch
):
    lp = cfg.langpack("vi")
    angry = lp.self_ref_emotion["angry"]
    fails = set(lp.self_ref[2:6]) | set(angry[:5])  # 4 neutral and 5 angry sentences fail
    full, voiced_full, ops_full, _ = _self_refs_run(
        cfg, tmp_path, monkeypatch, 0, fails, "full", cascade=False
    )
    fast, voiced_fast, ops_fast, _ = _self_refs_run(cfg, tmp_path, monkeypatch, 0, fails, "fast")
    # (voice.self_ref_ranked off here: the cascade alone)
    # the same takes voiced, the same references kept and joined
    assert sorted(voiced_fast) == sorted(voiced_full)
    assert [r["kept"] for r in fast.rows] == [r["kept"] for r in full.rows]
    assert fast.by_key == full.by_key and fast.by_emotion == full.by_emotion
    # a failing candidate is not back-checked (the reference clip says the 8 neutral
    # sentences, the delivery clip the 8 neutral and 8 angry ones: 4 + 4 + 5 of them fail)
    assert ops_full.count("asr.backcheck") == 24
    assert ops_fast.count("asr.backcheck") == 24 - 13
    assert ops_fast.count("audio.embed") == ops_full.count("audio.embed")
    # what was not measured stays unmeasured in the report, never a pass
    cands = [c for r in fast.rows for c in r["candidates"]]
    assert sum(c["cer"] is None for c in cands) == 13
    assert all(c["failed"] for c in cands if c["cer"] is None)


@pytest.mark.parametrize("spare", [0, 3])
@pytest.mark.parametrize("angry_fail", [2, 8])
def test_ranked_checks_keep_the_same_references_with_fewer_back_checks(
    cfg, tmp_path, monkeypatch, angry_fail, spare
):
    """M19: candidates checked in the order each pick ranks them, until it is decided (with
    `spare` more at once: the same picks); the delivery clip heard angry says its neutral
    sentences only when none of its angry ones passes (all 8 failing in the second case)."""
    from dub.core import pipeline

    monkeypatch.setattr(pipeline, "WALK_SPARE", spare)
    lp = cfg.langpack("vi")
    angry = lp.self_ref_emotion["angry"]
    fails = set(lp.self_ref[0:3]) | set(angry[:angry_fail])
    full, voiced_full, ops_full, _ = _self_refs_run(
        cfg, tmp_path, monkeypatch, 0, fails, "full", ranked=False
    )
    fast, voiced_fast, ops_fast, _ = _self_refs_run(
        cfg, tmp_path, monkeypatch, 0, fails, "ranked", ranked=True
    )
    neutral_of_angry = {(1, f"self-ref-S1-{k}") for k in range(len(lp.self_ref))}
    if angry_fail < len(angry):  # an angry sentence passed: its neutral ones never voiced
        assert set(voiced_fast) == set(voiced_full) - neutral_of_angry
    else:  # none did: voiced after all, in a second round
        assert sorted(voiced_fast) == sorted(voiced_full)

    def kept(res):
        return [[r["candidates"][i]["text"] for i in r["kept"]] for r in res.rows]

    assert kept(fast) == kept(full)
    assert fast.by_key == full.by_key and fast.by_emotion == full.by_emotion
    # the fake candidates tie (no likeness, one emotion score): a tie is checked in full, so
    # the checks saved here are those of the neutral sentences never voiced
    assert ops_fast.count("asr.backcheck") <= ops_full.count("asr.backcheck")
    if angry_fail < len(angry):
        assert ops_fast.count("asr.backcheck") < ops_full.count("asr.backcheck")
    assert all(not r["candidates"][i]["failed"] for r in fast.rows for i in r["kept"])


def test_a_cancelled_waiter_leaves_the_shared_self_references_running():
    """M19 regression: cancelling a voicing ahead (its line translated again) that waits for the
    self-references must not cancel them for every other line."""
    import asyncio

    from dub.core.pipeline import _await_shared

    async def main() -> tuple[bool, object]:
        shared = asyncio.create_task(asyncio.sleep(0.2, result="refs"))
        stale = asyncio.create_task(_await_shared(shared))
        other = asyncio.create_task(_await_shared(shared))
        await asyncio.sleep(0.05)
        stale.cancel()
        got = await other
        return shared.cancelled(), got

    cancelled, got = asyncio.run(main())
    assert not cancelled and got == "refs"


def test_the_first_sentences_of_each_group_are_voiced_and_enough_of_them_pass(
    cfg, tmp_path, monkeypatch
):
    """M19 (voice.self_ref_first): the langpack lists its sentences best first; the first 6
    of a group are voiced, and nothing more when 2 of them pass."""
    lp = cfg.langpack("vi")
    assert lp.self_ref_ordered and len(lp.self_ref) == 8
    res, voiced, ops, log = _self_refs_run(
        cfg, tmp_path, monkeypatch, 0, set(), "first", ranked=True, first=6
    )
    # the reference clip: neutral k 0-5; the delivery clip heard angry: angry k 8-13 (its
    # neutral sentences only when none of the angry ones passes)
    want = [(0, k) for k in range(6)] + [(1, k) for k in range(8, 14)]
    assert sorted(voiced) == sorted((j, f"self-ref-S1-{k}") for j, k in want)
    assert "12 of 24 sentences voiced (the first 6 of each group" in " ".join(log)
    ref, deliv = res.rows
    assert [c["text"] for c in ref["candidates"]] == lp.self_ref[:6]
    assert len(ref["kept"]) == 2 and deliv["emotion"] == "angry" and len(deliv["kept"]) == 2


def test_a_group_short_of_passing_sentences_gets_the_rest(cfg, tmp_path, monkeypatch):
    lp = cfg.langpack("vi")
    angry = lp.self_ref_emotion["angry"]
    # one of the first six angry sentences passes: the last two are voiced too; the neutral
    # group of the reference clip, 2 of 6 passing, stops at 6
    fails = set(angry[:5]) | set(lp.self_ref[:4])
    res, voiced, ops, log = _self_refs_run(
        cfg, tmp_path, monkeypatch, 0, fails, "rest", ranked=True, first=6
    )
    assert sorted(u for j, u in voiced if j == 1) == sorted(
        f"self-ref-S1-{k}" for k in range(8, 16)
    )
    assert sorted(u for j, u in voiced if j == 0) == [f"self-ref-S1-{k}" for k in range(6)]
    assert "14 of 24 sentences voiced" in " ".join(log) and "2 rounds" in " ".join(log)
    ref, deliv = res.rows
    assert [ref["candidates"][i]["text"] for i in ref["kept"]] == lp.self_ref[4:6]
    texts = [deliv["candidates"][i]["text"] for i in deliv["kept"]]
    assert deliv["emotion"] == "angry" and len(texts) == 2 and set(texts) <= set(angry[5:])
    assert all(not deliv["candidates"][i]["failed"] for i in deliv["kept"])
    assert res.by_key[deliv["clip"]].text == " ".join(texts)


def test_the_first_sentences_wait_for_a_langpack_that_orders_them(cfg, tmp_path, monkeypatch):
    """A langpack whose lists are not ordered by measurement (self_ref_ordered false) voices
    every sentence, whatever voice.self_ref_first says."""
    lp = cfg.langpack("vi")
    cfg.langpacks["vi"] = lp.model_copy(update={"self_ref_ordered": False})
    try:
        res, voiced, _, _ = _self_refs_run(
            cfg, tmp_path, monkeypatch, 0, set(), "unordered", ranked=True, first=6
        )
    finally:
        cfg.langpacks["vi"] = lp
    assert len([1 for j, _ in voiced if j == 0]) == 8
