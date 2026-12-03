"""The actors of a series, kept from one episode to the next (dub run --series)."""

from __future__ import annotations

import json

from dub.contracts.v1 import VoiceRef
from dub.ops import series
from dub.ops.series import Actor, StoredRef


def _ref(spk: str, key: str, centroid=None) -> VoiceRef:
    return VoiceRef(speaker=spk, audio_key=key, text="x", seconds=3.0, centroid=centroid or [])


def test_a_series_name_becomes_a_file_name():
    assert series.slug("Tình yêu Đến Muộn (2024)") == "tinh-yeu-den-muon-2024"
    assert series.slug("../../etc") == "etc"


def test_speakers_match_the_closest_actor_one_to_one_and_near_voices_are_not_guessed():
    a1 = Actor(id="A1", centroid=[1.0, 0.0, 0.0])
    a2 = Actor(id="A2", centroid=[0.0, 1.0, 0.0])
    got = series.match({"S1": [0.0, 0.98, 0.2], "S2": [0.99, 0.1, 0.0], "S3": [0.0, 0.0, 1.0]},
                       [a1, a2], min_sim=0.8, margin=0.05)  # fmt: skip
    assert {s: a for s, (a, _) in got.items()} == {"S1": "A2", "S2": "A1"}  # S3: nobody
    # two actors almost alike: a speaker between them is not given to either
    twins = [Actor(id="A1", centroid=[1.0, 0.0]), Actor(id="A2", centroid=[0.99, 0.14])]
    assert series.match({"S1": [1.0, 0.07]}, twins, min_sim=0.8, margin=0.05) == {}


def test_matched_clips_are_voiced_from_the_actor_in_their_emotion():
    actor = Actor(id="A1", centroid=[1.0], neutral=StoredRef("n.wav", "câu", 3.0),
                  emotions={"happy": StoredRef("h.wav", "vui", 2.5)})  # fmt: skip
    main, angry, happy = _ref("S1", "m.wav"), _ref("S1", "a.wav"), _ref("S1", "h0.wav")
    other = _ref("S2", "o.wav")
    by_key, by_emotion = series.given([main, angry, happy, other], {"S1": ("A1", 0.9)}, [actor],
                                      {"a.wav": "angry", "h0.wav": "happy"})  # fmt: skip
    assert by_key["m.wav"].audio_key == "n.wav" and by_key["m.wav"].speaker == "S1"
    assert by_key["a.wav"].audio_key == "n.wav"  # no angry reference: the neutral one
    assert by_key["h0.wav"].audio_key == "h.wav"  # a happy clip: the happy reference
    assert by_emotion[("a.wav", "happy")].text == "vui"
    assert "o.wav" not in by_key  # not an actor of the series: built as usual


def test_an_episode_adds_its_new_speakers_and_its_emotions_to_the_series():
    rows = [
        {"speaker": "S1", "kind": "reference", "clip": "m1", "ref": "r1",
         "emotions": {"sad": {"ref": "s1"}}},
        {"speaker": "S1", "kind": "delivery", "clip": "d1", "ref": "e1", "emotion": "angry"},
        {"speaker": "S2", "kind": "reference", "clip": "m2"},  # no sentence passed
        {"speaker": "S3", "kind": "reference", "clip": "m3", "ref": "r3"},
    ]  # fmt: skip
    by_key = {"m1": _ref("S1", "r1"), "d1": _ref("S1", "e1"), "m3": _ref("S3", "r3")}
    by_emotion = {("m1", "sad"): _ref("S1", "s1"), ("d1", "angry"): _ref("S1", "e1")}
    built = series.built_refs(rows, by_key, by_emotion)
    assert built["S1"][0].audio_key == "r1"
    assert {k: v.audio_key for k, v in built["S1"][1].items()} == {"sad": "s1", "angry": "e1"}
    assert built["S2"] == (None, {})

    old = Actor(id="A1", centroid=[1.0, 0.0], neutral=StoredRef("old", "t", 1.0),
                emotions={"sad": StoredRef("old-sad", "t", 1.0)}, episodes=["ep1"])  # fmt: skip
    speakers = [_ref("S1", "m1", [0.0, 1.0]), _ref("S2", "m2", [0.5, 0.5]),
                _ref("S3", "m3", [0.6, 0.8])]  # fmt: skip
    built["S3"][1]["happy"] = StoredRef("h3", "t", 1.0)
    actors, new = series.updated([old], {"S3": ("A1", 0.93)}, speakers, built,
                                 {"S1": ("Lu Chen", "male")}, "ep2")  # fmt: skip
    assert new == ["A2"]  # S1 is new; S2 has nothing checked to keep; S3 is A1
    a1, a2 = actors
    assert a1.episodes == ["ep1", "ep2"] and a1.neutral.audio_key == "old"
    assert a1.emotions["sad"].audio_key == "old-sad" and a1.emotions["happy"].audio_key == "h3"
    assert (a2.name, a2.gender, a2.neutral.audio_key, a2.episodes) == ("Lu Chen", "male", "r1",
                                                                       ["ep2"])  # fmt: skip
    assert old.episodes == ["ep1"]  # the series read is not changed in place


def test_the_series_file_survives_a_round_trip_and_its_audio_the_garbage_collector(tmp_path):
    from dub.store import Workspace
    from dub.store.gc import referenced_keys

    ws = Workspace.open(tmp_path / "ws")
    path = series.path_for(ws.root, "Phim A")
    actors = [Actor(id="A1", centroid=[0.6, 0.8], neutral=StoredRef("n" * 32 + ".wav", "t", 2.0),
                    emotions={"sad": StoredRef("s" * 32 + ".wav", "t", 2.0)})]  # fmt: skip
    series.save(path, actors, "Phim A")
    assert series.load(path) == actors
    assert json.loads(path.read_text(encoding="utf-8"))["series"] == "Phim A"
    assert {"n" * 32 + ".wav", "s" * 32 + ".wav"} <= referenced_keys(ws)


def test_the_second_episode_reuses_the_first_ones_actors(tmp_path, monkeypatch, demo_files):
    """Episode 1 builds each speaker's reference and keeps it in the series; episode 2 (the
    same voices) builds none and voices its lines from the kept ones."""
    from dub.cli import main
    from dub.ops import self_ref
    from dub.providers.fake import FakeTTS
    from tests.conftest import copy_demo

    asked: list[tuple[str, str | None]] = []
    real = FakeTTS.op_tts_synthesize

    def synth(self, req, ctx):
        asked.append((req.unit_id, req.voice_key))
        return real(self, req, ctx)

    monkeypatch.setattr(FakeTTS, "op_tts_synthesize", synth)
    real_check = self_ref.check
    monkeypatch.setattr(self_ref, "check", lambda *a: [w for w in real_check(*a)
                                                       if not w.startswith("closer")])  # fmt: skip
    ws = tmp_path / "ws"

    def episode(name: str, *extra: str) -> dict:
        video = copy_demo(demo_files, tmp_path / name)
        asked.clear()
        args = ["run", str(video), "--to", "vi", "--fake", "--workspace", str(ws),
                "--speakers", "2", "--use", "tts.synthesize=fake_tts_exact",
                "--param", "dub.voice.self_ref=true", "--param", "dub.voice.series_margin=0",
                "--series", "Demo Series", *extra]  # fmt: skip
        assert main(args) == 0
        jobs = sorted((ws / "jobs").iterdir(), key=lambda p: p.stat().st_mtime)
        return json.loads((jobs[-1] / "metrics.json").read_text(encoding="utf-8"))

    m1 = episode("ep1")
    assert m1["series"]["matched"] == {} and m1["series"]["new"]
    kept = series.load(ws / "series" / "demo-series.json")
    assert kept and all(a.neutral for a in kept)
    built_1 = [u for u, _ in asked if u.startswith("self-ref-")]
    assert built_1

    m2 = episode("ep2", "--fresh")  # every call made again (the same audio would hit the cache)
    assert len(m2["series"]["matched"]) == len(kept) and m2["series"]["new"] == []
    assert m2["series"]["clips_reused"] > 0
    assert not [u for u, _ in asked if u.startswith("self-ref-")]  # nothing built again
    stored = set(series.keys(kept))
    lines = {k for u, k in asked if not u.startswith(("self-ref", "calibration"))}
    assert lines and lines <= stored


def test_names_tell_apart_the_actors_whose_voices_are_too_alike():
    # The drama cut in two (2026-12-03): episode 2's speakers against episode 1's actors
    from dub.ops.series import by_name, candidates, name_likeness

    assert name_likeness("Lâm Thư Nhiên (?)", "Thư Nhiên") == 1.0
    assert name_likeness("mẹ của Lục Trầm", "mẹ Lục Thần") >= 0.75
    assert name_likeness("Hứa Niệm", "Thư Nhiên") < 0.75
    actors = [Actor(id="A2", centroid=[1.0, 0.0], name="Thư Nhiên"),
              Actor(id="A4", centroid=[0.0, 1.0], name="mẹ Lục Thần"),
              Actor(id="A5", centroid=[0.99, 0.14], name="Hứa Niệm")]  # fmt: skip
    close = candidates({"S4": [0.995, 0.1], "S3": [0.6, 0.8], "S9": [-1.0, 0.0]}, actors, 0.8)
    assert [a for a, _ in close["S4"]] == ["A5", "A2"] and close["S9"] == []
    names = {"S4": "Hứa Niệm", "S3": "mẹ của Lục Trầm", "S9": "người nhà"}
    got = by_name(close, names, actors, taken=set())
    assert {s: a for s, (a, _) in got.items()} == {"S4": "A5", "S3": "A4"}
    # an actor already given to a speaker is not given twice; a name that fits nobody: none
    assert by_name(close, names, actors, taken={"A5", "A4"}) == {}
    assert by_name({"S4": close["S4"]}, {"S4": "người lạ"}, actors, taken=set()) == {}


def test_near_voices_wait_for_the_cast_sheet_names(tmp_path, monkeypatch, demo_files):
    """With no voice clear enough (series_margin 1), episode 2's speakers are matched by the
    names of the cast sheet, which the same video reads the same way."""
    from dub.cli import main
    from dub.ops import self_ref
    from dub.providers import fake
    from tests.conftest import copy_demo

    real_check = self_ref.check
    monkeypatch.setattr(self_ref, "check", lambda *a: [w for w in real_check(*a)
                                                       if not w.startswith("closer")])  # fmt: skip
    real_context = fake.FakeMT.op_mt_context

    def named(self, req, ctx):  # the fake script reading names nobody: give names
        sheet = real_context(self, req, ctx)
        cast = {"S1": "Lục Thần", "S2": "Hứa Niệm"}
        for c in sheet.cast.speakers:
            c.name = cast.get(c.id, f"người {c.id}")
        return sheet

    monkeypatch.setattr(fake.FakeMT, "op_mt_context", named)
    ws = tmp_path / "ws"

    def episode(name: str, *extra: str) -> dict:
        video = copy_demo(demo_files, tmp_path / name)
        args = ["run", str(video), "--to", "vi", "--fake", "--workspace", str(ws),
                "--speakers", "2", "--use", "tts.synthesize=fake_tts_exact",
                "--param", "dub.voice.self_ref=true", "--param", "dub.voice.series_margin=1.0",
                "--series", "Demo Series", *extra]  # fmt: skip
        assert main(args) == 0
        jobs = sorted((ws / "jobs").iterdir(), key=lambda p: p.stat().st_mtime)
        return json.loads((jobs[-1] / "metrics.json").read_text(encoding="utf-8"))

    m1 = episode("ep1")
    kept = series.load(ws / "series" / "demo-series.json")
    assert m1["series"]["new"] and all(a.name for a in kept)
    m2 = episode("ep2", "--fresh")
    assert len(m2["series"]["matched"]) == len(kept) and m2["series"]["new"] == []
