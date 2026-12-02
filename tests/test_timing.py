from __future__ import annotations

from dub.contracts.v1 import Translation
from dub.core.config import TimingCfg
from dub.ops.timing import (
    Neighbor,
    count_units,
    exact_target_ms,
    fit_unit,
    pick_variant,
)

T = TimingCfg()


def test_count_units():
    assert count_units("Chào buổi sáng, chú.", "syllable") == 4
    assert count_units("beautiful cake", "syllable") == 4  # beau-ti-ful + cake
    assert count_units("你好世界", "char") == 4
    assert count_units("one two three", "word") == 3


def test_pick_variant_prefers_target_when_it_fits():
    tr = Translation(unit_id="u", short="s", target="t", long="l")
    lengths = {"s": 800, "t": 1000, "l": 1300}
    assert pick_variant(tr, 1020, lengths.get, 0.08)[0] == "target"
    assert pick_variant(tr, 1350, lengths.get, 0.08)[0] == "long"
    assert pick_variant(tr, 850, lengths.get, 0.08)[0] == "short"
    # nothing fits: shortest
    assert pick_variant(tr, 500, lengths.get, 0.08)[0] == "short"
    # everything is short: the longest that fits
    assert pick_variant(tr, 5000, lengths.get, 0.08)[0] == "long"
    # M10: a target 1.09x the slot can be spoken a little faster (it lost to a short wording)
    assert pick_variant(tr, 920, lengths.get, 0.08)[0] == "target"
    # a target filling 80% of its slot is kept (the long wording padded it)
    assert pick_variant(tr, 1250, lengths.get, 0.08)[0] == "target"
    # a short wording at 60% of the target drops content: not while the target nearly fits
    clipped = {"s": 600, "t": 1000, "l": 1300}
    assert pick_variant(tr, 880, clipped.get, 0.08)[0] == "target"
    assert pick_variant(tr, 700, clipped.get, 0.08)[0] == "short"  # far too long: short


def test_exact_target_stays_inside_safe_ratio():
    assert exact_target_ms(1000, 1000, (0.92, 1.08)) == 1000
    assert exact_target_ms(500, 1000, (0.92, 1.08)) == round(1000 / 1.08)
    assert exact_target_ms(5000, 1000, (0.92, 1.08)) == round(1000 / 0.92)
    # never slower than min_rate x the average rate: a short line planned 1.6x longer (1600 ms
    # for 1000 at the average rate) asks for 1250 ms, not the 1882 ms its slot would take
    assert exact_target_ms(3000, 1600, (0.85, 1.10), 1000, 0.8) == 1250
    assert exact_target_ms(1100, 1000, (0.85, 1.10), 1000, 0.8) == 1100  # within: unchanged


def far(nat=1000, slot=1000, gap=2000, same=False):
    return Neighbor(natural_ms=nat, slot_ms=slot, gap_ms=gap, same_speaker=same)


def test_short_clip_starts_on_the_slot():
    f = fit_unit(
        slot_start=1000, slot_end=3000, natural_ms=1500, clip_ms=1500, prev=far(), next_=far(), t=T
    )
    assert (f.start_ms, f.end_ms, f.stretch, f.flags) == (1000, 2500, 1.0, [])


def test_borrows_silence_after_before_stretching():
    f = fit_unit(
        slot_start=1000, slot_end=3000, natural_ms=2400, clip_ms=2400, prev=far(), next_=far(), t=T
    )
    assert f.stretch == 1.0 and f.start_ms == 1000 and f.end_ms == 3400


def test_stretch_when_no_room_and_flags():
    tight = far(gap=0)
    f = fit_unit(
        slot_start=1000, slot_end=3000, natural_ms=2300, clip_ms=2300, prev=tight, next_=tight, t=T
    )
    assert f.end_ms - f.start_ms == 2000 and f.stretch > 1.1 and "fast" in f.flags
    g = fit_unit(
        slot_start=1000, slot_end=3000, natural_ms=3000, clip_ms=3000, prev=tight, next_=tight, t=T
    )
    assert "overflow" in g.flags and abs(g.rate - T.rate_cap) < 0.01


def test_a_take_read_slower_than_min_rate_is_sped_up_to_it():
    """An exact engine asked for 1250 ms (1000 ms at the average rate, min_rate 0.8) gave more
    speech than asked: its own silence came out shorter than the calibrated pad. The drama's
    lines planned at the limit came out 24 ms longer at the median, read at 0.69-0.80."""
    kw = dict(slot_start=1000, slot_end=4000, natural_ms=1600, prev=far(), next_=far(), t=T)
    f = fit_unit(clip_ms=1400, rate_ref_ms=1000, min_rate=0.8, **kw)
    assert (f.start_ms, f.end_ms, f.rate) == (1000, 2250, 0.8)
    assert f.stretch == round(1400 / 1250, 4) and f.flags == []
    # at the limit or faster: as it was
    g = fit_unit(clip_ms=1200, rate_ref_ms=1000, min_rate=0.8, **kw)
    assert (g.end_ms, g.stretch) == (2200, 1.0)
    # no average rate to read against (an engine without duration control): as it was
    h = fit_unit(clip_ms=1400, **kw)
    assert (h.end_ms, h.stretch) == (2400, 1.0)
    # sped up to the limit, then squeezed into a slot too short for it
    tight = far(gap=0)
    kw.update(slot_end=2000, natural_ms=1000, prev=tight, next_=tight)
    s = fit_unit(clip_ms=1400, rate_ref_ms=1000, min_rate=0.8, **kw)
    assert s.end_ms - s.start_ms == 1000 and s.stretch == 1.4 and s.rate == 1.0


def test_same_speaker_neighbour_limits_borrowing():
    other = fit_unit(
        slot_start=1000,
        slot_end=3000,
        natural_ms=3000,
        clip_ms=3000,
        prev=far(gap=0),
        next_=far(gap=600, same=False),
        t=T,
    )
    same = fit_unit(
        slot_start=1000,
        slot_end=3000,
        natural_ms=3000,
        clip_ms=3000,
        prev=far(gap=0),
        next_=far(gap=600, same=True),
        t=T,
    )
    assert other.room_after_ms > same.room_after_ms


def test_bounded_ripple_is_local():
    """Placement of a unit depends only on its neighbours' natural length and slot, never on
    how the neighbours were placed: changing unit i-2 cannot move unit i."""
    a = fit_unit(
        slot_start=5000,
        slot_end=7000,
        natural_ms=2600,
        clip_ms=2600,
        prev=far(nat=1500, gap=400),
        next_=far(gap=400),
        t=T,
    )
    b = fit_unit(
        slot_start=5000,
        slot_end=7000,
        natural_ms=2600,
        clip_ms=2600,
        prev=far(nat=1500, gap=400),
        next_=far(gap=400),
        t=T,
    )
    assert a == b
    hungry = fit_unit(
        slot_start=5000,
        slot_end=7000,
        natural_ms=2600,
        clip_ms=2600,
        prev=far(nat=1500, gap=400),
        next_=far(nat=2000, slot=1000, gap=400),
        t=T,
    )
    assert hungry.room_after_ms <= a.room_after_ms  # a needy neighbour keeps its half


def test_strict_mode_halves_limits():
    s = T.model_copy(update={"strict": True})
    f = fit_unit(
        slot_start=1000, slot_end=3000, natural_ms=2400, clip_ms=2400, prev=far(), next_=None, t=s
    )
    assert f.room_after_ms == T.late_end_ms // 2


def test_short_lines_are_planned_longer_long_lines_stay_linear():
    from dub.ops.timing import predict_ms, short_factor

    assert predict_ms("Trai.", "syllable", 4.7) == 213
    assert predict_ms("Trai.", "syllable", 4.7, 1.6, 6) == 340
    assert short_factor(6, 1.6, 6) == 1.6 and abs(short_factor(9, 1.6, 6) - 1.3) < 1e-9
    long = "Hôm nay trời rất đẹp, chúng ta cùng đi dạo nhé và ăn kem."  # 15 syllables
    assert predict_ms(long, "syllable", 4.7, 1.6, 6) == predict_ms(long, "syllable", 4.7)


def test_an_exact_take_is_never_planned_longer_than_its_room():
    from dub.ops.timing import exact_target_ms

    # a short line planned at 1.6x its linear length (natural 544 ms) in a 300 ms slot
    assert exact_target_ms(300, 544, (0.85, 1.10)) == round(544 / 1.10)
    assert exact_target_ms(300, 544, (0.85, 1.10), room_ms=400) == 400  # read faster instead
    # the room never lengthens it, and the min_rate cap still holds under a long slot
    assert exact_target_ms(900, 340, (0.85, 1.10), 213, 0.8, room_ms=1200) == round(213 / 0.8)


def test_a_short_lines_floor_has_its_own_reference_and_its_rate_does_not():
    from dub.ops.timing import Neighbor  # noqa: F401 - the fit as the pipeline calls it

    # "Không.": 213 ms at the average rate, planned at 340 (short_boost); the take is 380 ms
    kw = dict(slot_start=0, slot_end=600, natural_ms=340, clip_ms=380, prev=None, next_=None,
              t=T, rate_ref_ms=213, min_rate=0.8)  # fmt: skip
    assert fit_unit(**kw).stretch > 1.4  # against the average rate: sped up to 266 ms
    f = fit_unit(**kw, floor_ref_ms=340)  # against its planned length: 380 < 425, as it is
    assert f.stretch == 1.0 and f.end_ms == 380
    assert abs(f.rate - 213 / 380) < 0.001  # the rate is still the average rate's


def test_a_line_gets_room_for_a_comfortable_rate():
    from dub.ops.timing import exact_target_ms

    # 20 syllables in a 4.0 s slot with room to 5.5 s: at 4.7/s it would be read in the slot
    # (4255 ms predicted); at the comfortable 4.2/s it needs 4762 ms, and gets it
    natural, comfort = round(20 / 4.7 * 1000), round(20 / 4.2 * 1000)
    assert exact_target_ms(4000, natural, (0.85, 1.10)) == 4000
    assert exact_target_ms(4000, natural, (0.85, 1.10), room_ms=5500,
                           comfort_ms=comfort) == comfort  # fmt: skip
    # never past the room, nor slower than the safe ratio allows
    assert exact_target_ms(4000, natural, (0.85, 1.10), room_ms=4300, comfort_ms=comfort) == 4300
    assert exact_target_ms(4000, natural, (0.95, 1.10), room_ms=9000,
                           comfort_ms=comfort) == round(natural / 0.95)  # fmt: skip
    # a slot longer than the comfortable length: as before (capped by the safe ratio)
    assert exact_target_ms(6000, natural, (0.85, 1.10), room_ms=9000, comfort_ms=comfort) == 5006


def test_a_fast_actors_line_may_still_fill_its_slot():
    from dub.ops.timing import exact_target_ms

    # 29 syllables, slot 7150 ms; the actor's pace 1.126 made the line's natural length 5480
    # (6170 at the average rate): before, the take was held at 5480 / 0.85 = 6447 ms
    assert exact_target_ms(7150, 5480, (0.85, 1.10)) == 6447
    assert exact_target_ms(7150, 5480, (0.85, 1.10), linear_ms=6170) == 7150
    # a short slot keeps the actor's quick pace (the fastest bound is still the paced one)
    assert exact_target_ms(4000, 5480, (0.85, 1.10), linear_ms=6170) == round(5480 / 1.10)
