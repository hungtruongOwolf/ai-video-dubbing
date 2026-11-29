"""M14: a line's room (the slot and its share of the pauses around it), the full wording
before the short one, and the meaning check of short wordings."""

from __future__ import annotations

import json

from dub.contracts.v1 import (
    ContextSheet,
    ShortCheckReq,
    ShortItem,
    ShortVerdict,
    TranslateReq,
    Translation,
    Unit,
)
from dub.core.config import TimingCfg
from dub.core.pipeline import _apply_short_verdicts, _rooms
from dub.ops.timing import Neighbor, fit_unit, pick_variant, room_ms
from dub.providers.claude_cli import (
    LLMShortCheck,
    LLMShortVerdict,
    short_check_prompt,
    to_short_check,
    translate_prompt,
)

T = TimingCfg()


def unit(uid: str, start: int, end: int, text: str = "x", spk: str = "S1") -> Unit:
    return Unit(id=uid, speaker=spk, sentence_ids=[], start_ms=start, end_ms=end, text=text,
                n_words=1)  # fmt: skip


def test_room_is_the_slot_and_its_own_half_of_each_pause():
    # 730 ms after the line: its half is (730 - 120) / 2 = 305 ms
    assert room_ms(2020, 60, 730, T) == 2020 + 0 + 305
    # capped by the early-start and late-end limits
    assert room_ms(1000, 2000, 3000, T) == 1000 + T.early_start_ms + T.late_end_ms
    # back-to-back dialogue (60 ms apart, the segmenter's minimum gap): no room
    assert room_ms(1000, 60, 60, T) == 1000
    # the edges of the media lend all their gap, within the limits
    assert room_ms(1000, 150, 300, T, edge_before=True, edge_after=True) == 1000 + 150 + 300
    strict = TimingCfg(strict=True)
    assert room_ms(1000, 2000, 3000, strict) == 1000 + 100 + 250


def test_room_never_promises_more_than_the_placement_gives():
    for gb, ga, same in [(60, 730, False), (300, 300, True), (900, 200, False), (130, 2000, True)]:
        room = room_ms(1000, gb, ga, T)
        nb = Neighbor(natural_ms=1000, slot_ms=1000, gap_ms=gb, same_speaker=same)
        na = Neighbor(natural_ms=1000, slot_ms=1000, gap_ms=ga, same_speaker=same)
        fit = fit_unit(slot_start=5000, slot_end=6000, natural_ms=room, clip_ms=room, prev=nb,
                       next_=na, t=T)  # fmt: skip
        assert fit.stretch == 1.0 and "overflow" not in fit.flags, (gb, ga, same)


def test_rooms_follow_the_neighbours_in_order():
    units = [unit("a", 100, 1000), unit("b", 1060, 2000), unit("c", 2730, 4000)]
    r = _rooms(units, T, media_end_ms=4200)
    assert r["a"] == 900 + 100 + 0  # the media start lends its 100 ms; b follows at 60 ms
    assert r["b"] == 940 + 0 + 305
    assert r["c"] == 1270 + 200 + 200  # its half before (305) capped at 200; the media end


def test_the_full_wording_runs_into_the_room_before_a_short_one_is_used():
    # the drama, 246.03 s: slot 2020 ms, 730 ms of silence after it
    tr = Translation(unit_id="u", short="Anh ta chỉ nói một câu",
                     target="Anh ta bảo chỉ nói một câu thôi", long="")  # fmt: skip
    lengths = {tr.short: 2043, tr.target: 2383}
    assert pick_variant(tr, 2020, lengths.get, 0.08, 1.10)[0] == "short"  # the slot alone
    assert pick_variant(tr, 2020, lengths.get, 0.08, 1.10, room_ms=2325)[0] == "target"
    # back-to-back: no room, the short one as before
    assert pick_variant(tr, 2020, lengths.get, 0.08, 1.10, room_ms=2020)[0] == "short"
    # the long wording still fills the slot, not the room
    tr2 = Translation(unit_id="u", short="s", target="t", long="l")
    assert pick_variant(tr2, 2000, {"s": 1000, "t": 1400, "l": 2400}.get, 0.08, 1.10,
                        room_ms=2500)[0] == "target"  # fmt: skip


def test_the_translator_is_told_the_room_when_it_holds_more():
    units = [unit("a", 0, 1000, "多少钱"), unit("b", 2000, 3000, "好")]
    req = TranslateReq(src_lang="zh", tgt_lang="vi", units=units, context=ContextSheet(),
                       units_per_s=4.7, room_ms={"a": 1600, "b": 1050})  # fmt: skip
    lines = {ln["unit_id"]: ln for ln in json.loads(translate_prompt(req))["lines"]}
    assert lines["a"]["target_units"] == 5 and lines["a"]["max_units"] == 8
    assert "max_units" not in lines["b"]  # 50 ms more holds no more syllables


def test_short_check_prompt_and_answer():
    items = [
        ShortItem(unit_id="a", speaker="S1", start_ms=51520, source_text="一年十二两",
                  target="một năm mười hai lạng", short="năm mười hai lạng", target_units=5,
                  short_units=4),
        ShortItem(unit_id="b", speaker="S2", start_ms=0, source_text="多少钱",
                  target="Được bao nhiêu tiền ạ?", short="Bao nhiêu ạ?", target_units=5,
                  short_units=3),
        ShortItem(unit_id="c", speaker="S2", start_ms=0, source_text="好", target="Được ạ.",
                  short="Ừ.", target_units=2, short_units=1),
    ]  # fmt: skip
    req = ShortCheckReq(src_lang="zh", tgt_lang="vi", summary="a wet nurse", items=items)
    payload = json.loads(short_check_prompt(req))
    assert payload["length_unit"] == "syllables" and payload["items"][0]["time"] == "00:51.5"
    out = LLMShortCheck(items=[
        LLMShortVerdict(unit_id="a", ok=False, problem="heard as 52",
                        short="mỗi năm mười hai lạng"),
        LLMShortVerdict(unit_id="b", ok=True, problem=None, short="ignored"),
        LLMShortVerdict(unit_id="zz", ok=False, problem="not asked", short=None),
    ])  # fmt: skip
    res = {v.unit_id: v for v in to_short_check(out, req).items}
    assert set(res) == {"a", "b", "c"}  # one verdict per item; one left out counts as ok
    assert not res["a"].ok and res["a"].short == "mỗi năm mười hai lạng"
    assert res["b"].ok and res["b"].short is None and res["c"].ok


def test_a_rejected_short_is_corrected_or_gives_way_to_the_target():
    trs = {
        uid: Translation(unit_id=uid, short=s, target=t, long=t)
        for uid, s, t in [
            ("a", "năm mười hai lạng", "một năm mười hai lạng"),
            ("b", "Anh ta chỉ nói một câu", "Anh ta bảo chỉ nói một câu thôi"),
            ("c", "Sữa nhiều.", "Sữa đặc, nhiều."),
            ("d", "Tôi đi.", "Cháu đi đây ạ."),
            ("e", "Bao nhiêu ạ?", "Được bao nhiêu tiền ạ?"),
        ]
    }
    verdicts = [
        ShortVerdict(unit_id="a", ok=False, problem="heard as 52", short="mỗi năm mười hai lạng"),
        ShortVerdict(unit_id="b", ok=False, problem="who said it", short=None),
        ShortVerdict(unit_id="c", ok=False, problem="thick", short="Sữa đặc, nhiều."),
        ShortVerdict(unit_id="d", ok=False, problem="address", short="Tôi đi đây."),
        ShortVerdict(unit_id="e", ok=True),
    ]  # fmt: skip
    found = _apply_short_verdicts(trs, verdicts, lambda s: len(s.split()),
                                  lambda uid, text: "Tôi" in text)  # fmt: skip
    assert set(found) == {"a", "b", "c", "d"}
    # "mỗi năm mười hai lạng" has as many syllables as the target: not a short one
    assert found["a"]["now"] is None and trs["a"].short == "một năm mười hai lạng"
    assert found["b"] == {"was": "Anh ta chỉ nói một câu", "problem": "who said it", "now": None}
    assert trs["b"].short == trs["b"].target
    assert trs["c"].short == trs["c"].target  # the correction was as long as the target
    assert trs["d"].short == trs["d"].target  # the correction broke the forms of address
    assert trs["e"].short == "Bao nhiêu ạ?"


def test_the_full_wording_is_tried_at_the_pace_its_short_one_was_measured():
    from dub.core.pipeline import _fits_at_pace

    # "Hôm nay thiếu gia chưa bú no." (7 syllables) spoke in 1580 ms; room 2010 ms
    assert _fits_at_pace(1580, 7, 8, 2010, 1.10)
    assert not _fits_at_pace(1580, 7, 12, 2010, 1.10)  # 2709 ms at that pace
    assert not _fits_at_pace(1580, 7, 7, 5000, 1.10)  # not fuller: nothing to try


def test_a_full_wording_restores_the_meaning_only_within_the_room():
    from dub.core.pipeline import _restores

    assert _restores("short", "target", [], True)
    # "Làm vú nuôi có vất vả không?" overflowed its 840 ms slot by a second
    assert not _restores("short", "target", ["overflow"], True)
    assert not _restores("target", "long", [], True)  # filling a slot is not restoring
    assert not _restores("short", "target", [], False)
