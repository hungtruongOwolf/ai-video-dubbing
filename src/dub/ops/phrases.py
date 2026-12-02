"""Phrase timing: a dubbed line pauses where its actor pauses (M11).

A line is voiced as one take and fitted to its slot as a whole. The TTS pauses at its own
places (a comma, between two sentences) and speaks on through the actor's pauses. In the drama,
112 windows of 250 ms had the dub paused and the actor speaking, in lines whose level matched
the original's (M10 follow-up). Each mismatch is a mouth moving with no voice, or a voice over
a closed mouth.

This module re-times a take from the signal only, with no new translation and no new take:
1. The actor's phrases are the speech regions of the separated vocals inside the slot, joined
   across pauses shorter than `pause_ms`.
2. The take's cut points are its silences of at least `cut_ms`. A cut there never splits a
   syllable.
3. Each pause of the actor is matched to the take's silence at the same share of speech. The
   matching is monotonic (dynamic programming). A pause stays unmatched when no silence of the
   take is within `max_shift` of it.
4. The take is cut at the matched silences. The whole take plays at ONE rate, within
   `rate_lo`..`rate_hi`: the rate at which its speech fills the actor's. Each piece starts
   where its phrase starts, or right after the piece before; a piece that ends before its
   phrase does leaves a longer pause, it is not slowed down to fill the phrase. Until
   2026-11-30 each stretch between two matched pauses had its own rate (0.87-1.15): on the
   38-minute drama the reviewer heard lines "fast in one place, slow in the next" (172
   re-timed lines; their length changed by 0.74x-1.39x, p5-p95). With `speech_max_ms` (the
   line at timing.min_rate), never slowed so far that the take's speech lasts longer.
5. A silence of the take that matched no pause and is longer than `long_pause_ms` is shortened
   to `keep_pause_ms`: the actor speaks through it.
The line keeps its onset (the timing fit placed it) and never ends later than `end_max_ms`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from dub.contracts.v1 import AudioReq, PauseReq, PauseRes, PhraseReq, PhraseRes, VoicedRes
from dub.ops.audio_io import read_wav, write_wav
from dub.ops.media import run_ffmpeg
from dub.store.cas import CAS

Span = tuple[int, int]


@dataclass(frozen=True)
class Piece:
    """[src0, src1) of the take, played at [out0, out1) of the re-timed clip."""

    src0: int
    src1: int
    out0: int
    out1: int

    @property
    def rate(self) -> float:  # > 1: faster
        return (self.src1 - self.src0) / max(1, self.out1 - self.out0)


@dataclass
class Plan:
    pieces: list[Piece]
    matched: int  # actor pauses the take now pauses at
    shortened: int  # pauses of the take the actor speaks through, shortened


def join(regions: list[Span], gap_ms: int) -> list[Span]:
    """Regions joined across gaps shorter than `gap_ms`."""
    out: list[Span] = []
    for s, e in sorted(regions):
        if out and s - out[-1][1] < gap_ms:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        elif e > s:
            out.append((s, e))
    return out


def _share_before(regions: list[Span], t: int) -> float:
    """Share of the speech in `regions` that comes before time t."""
    total = sum(e - s for s, e in regions) or 1
    return sum(max(0, min(e, t) - s) for s, e in regions) / total


def match(
    pauses: list[float], gaps: list[float], gap_len: list[int], *, max_shift: float
) -> list[tuple[int, int]]:
    """Monotonic matching of the actor's pauses to the take's silences, both given as the
    share of speech before them: (pause index, gap index) pairs. A match costs the difference
    of the shares, less a little for a long silence (a real break, not a stop consonant). An
    unmatched pause costs `max_shift`, so no match is worse than that."""
    k, m = len(pauses), len(gaps)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(k + 1)]
    back: list[list[tuple[int, int, bool] | None]] = [[None] * (m + 1) for _ in range(k + 1)]
    for j in range(m + 1):
        cost[0][j] = 0.0
    for i in range(1, k + 1):
        cost[i][0] = cost[i - 1][0] + max_shift
        back[i][0] = (i - 1, 0, False)
        for j in range(1, m + 1):
            best, how = cost[i][j - 1], (i, j - 1, False)  # silence j unused
            if cost[i - 1][j] + max_shift < best:  # pause i unmatched
                best, how = cost[i - 1][j] + max_shift, (i - 1, j, False)
            d = abs(pauses[i - 1] - gaps[j - 1])
            if d <= max_shift:
                c = cost[i - 1][j - 1] + d - (0.02 if gap_len[j - 1] >= 150 else 0.0)
                if c < best:
                    best, how = c, (i - 1, j - 1, True)
            cost[i][j], back[i][j] = best, how
    pairs: list[tuple[int, int]] = []
    i, j = k, m
    while i > 0 and back[i][j] is not None:
        pi, pj, took = back[i][j]  # type: ignore[misc]
        if took:
            pairs.append((i - 1, j - 1))
        i, j = pi, pj
    return pairs[::-1]


def plan(
    actor: list[Span],
    voiced: list[Span],
    *,
    end_max_ms: int,
    pause_ms: int = 250,
    cut_ms: int = 80,
    long_pause_ms: int = 220,
    keep_pause_ms: int = 100,
    max_shift: float = 0.15,
    rate_lo: float = 0.9,
    rate_hi: float = 1.1,
    min_gap_ms: int = 60,
    speech_max_ms: int | None = None,
    keep_breaks: int = 0,
) -> Plan | None:
    """The take's speech pieces and where they play, or None when nothing should change.

    `actor`: the actor's speech regions inside the slot; `voiced`: the take's speech regions
    (gaps of at least `cut_ms` between them); both in ms from the start of the take as placed."""
    voiced = join(voiced, cut_ms)
    if not voiced or not actor:
        return None
    if speech_max_ms:
        # the speech as experiments/slow_lines.py measures it: its silences shorter than the
        # actor's pauses are part of it. A floor from the line's rate as placed instead (its
        # TTS pauses counted as speech) held back 85 of the drama's re-timed lines, none of
        # them slower than 0.82 on the audio, and sped them up to 1.10 at the median (1.03)
        speech = sum(e - s for s, e in join(voiced, pause_ms))
        rate_lo = max(rate_lo, min(1.0, speech / speech_max_ms))
    blocks = join(actor, pause_ms)
    # the take's silences: (start, end), with the share of its speech before them
    gaps = [(voiced[i][1], voiced[i + 1][0]) for i in range(len(voiced) - 1)]
    a_pauses = [(blocks[i][1], blocks[i + 1][0]) for i in range(len(blocks) - 1)]
    pairs = match(
        [_share_before(actor, (a + b) // 2) for a, b in a_pauses],
        [_share_before(voiced, (a + b) // 2) for a, b in gaps],
        [b - a for a, b in gaps],
        max_shift=max_shift,
    )
    by_gap = {j: i for i, j in pairs}
    shorten = {j for j, (a, b) in enumerate(gaps) if j not in by_gap and b - a > long_pause_ms}
    if keep_breaks and shorten:
        # the text's own breaks (full stops, commas inside the line) keep their pause even where
        # the actor speaks through: the take's longest silences are those (M16: the drama had
        # 208 such pauses cut to 100 ms; the owner heard the full stops too short, the speech
        # rushed)
        longest = sorted(shorten, key=lambda j: gaps[j][1] - gaps[j][0], reverse=True)
        shorten -= set(longest[:keep_breaks])
    if not pairs and not shorten:
        return None
    # cut the take at the matched and the shortened silences: groups of pieces, one group per
    # stretch of the actor between two matched pauses
    groups: list[list[Span]] = [[]]
    start = voiced[0][0]
    for j, (a, b) in enumerate(gaps):
        if j in by_gap or j in shorten:
            groups[-1].append((start, a))
            start = b
        if j in by_gap:
            groups.append([])
    groups[-1].append((start, voiced[-1][1]))
    # where each group plays: the line keeps its onset and its end; inside, the stretches of
    # the actor between the matched pauses
    edges = [voiced[0][0]]
    for i, _j in pairs:
        edges += [a_pauses[i][0], a_pauses[i][1]]
    edges.append(max(voiced[-1][1], min(blocks[-1][1], end_max_ms)))
    targets = [(edges[2 * g], edges[2 * g + 1]) for g in range(len(groups))]

    # one rate for the whole take: its speech over the actor's phrases (their pauses and the
    # take's kept pauses left out)
    speech = sum(e - s for g in groups for s, e in g)
    kept = keep_pause_ms * sum(len(g) - 1 for g in groups)
    room = sum(max(1, w1 - w0) for w0, w1 in targets) - kept
    rate = min(max(speech / max(1, room), rate_lo), rate_hi)

    def lay(rate: float) -> list[Piece]:
        out: list[Piece] = []
        prev_end = None
        for group, (w0, _w1) in zip(groups, targets, strict=True):
            t = w0 if prev_end is None else max(w0, prev_end + min_gap_ms)
            for k, (s, e) in enumerate(group):
                if k:
                    t += keep_pause_ms
                n = round((e - s) / rate)
                out.append(Piece(s, e, t, t + n))
                t += n
            prev_end = t
        return out

    pieces = lay(rate)
    while pieces[-1].out1 > end_max_ms and rate < rate_hi:  # faster, within the limit
        rate = min(rate_hi, rate * 1.01)
        pieces = lay(rate)
    if pieces[-1].out1 > end_max_ms:
        return None
    if all(abs(p.out0 - p.src0) < 20 and abs(p.out1 - p.src1) < 20 for p in pieces):
        return None
    return Plan(pieces, matched=len(pairs), shortened=len(shorten))


_BREAK = re.compile(r"[.!?…,;:]+(?=\s+\S)")


def text_breaks(text: str) -> int:
    """Breaks inside a line: punctuation followed by more words ("Ừ. Chuyện đính hôn, thật
    sự xin lỗi cô." has 2)."""
    return len(_BREAK.findall(text))


_STOP = re.compile(r"[.!?…]")


def split_breaks(text: str) -> tuple[int, int]:
    """The breaks inside a line as (sentence breaks, commas): "Ừ. Chuyện đính hôn, thật sự
    xin lỗi cô." has (1, 1); "Sao?!" ends the line and has none."""
    marks = _BREAK.findall(text)
    stops = sum(1 for m in marks if _STOP.search(m))
    return stops, len(marks) - stops


def pause_adds(
    regions: list[Span], stops: int, commas: int, stop_ms: int, comma_ms: int, budget_ms: int,
    *, min_gap_ms: int = 120, min_add_ms: int = 40,
) -> list[tuple[int, int, int]]:  # fmt: skip
    """Silence to add inside a take: (gap start, gap end, ms to add) per pause. The take's
    `stops` longest silences are its sentence breaks and the next `commas` its commas (as
    experiments/pauses.py reads them); each is lengthened to `stop_ms` / `comma_ms`, all of
    them in proportion when `budget_ms` does not cover it. A silence under `min_gap_ms` is
    left alone (two words, not a pause)."""
    if budget_ms < min_add_ms or stops + commas <= 0 or len(regions) < 2:
        return []
    gaps = [(regions[i][1], regions[i + 1][0]) for i in range(len(regions) - 1)]
    order = sorted(range(len(gaps)), key=lambda j: gaps[j][1] - gaps[j][0], reverse=True)
    need: dict[int, int] = {}
    for rank, j in enumerate(order[: stops + commas]):
        g = gaps[j][1] - gaps[j][0]
        want = stop_ms if rank < stops else comma_ms
        if g >= min_gap_ms and want > g:
            need[j] = want - g
    total = sum(need.values())
    if total <= 0:
        return []
    k = min(1.0, budget_ms / total)
    return [(gaps[j][0], gaps[j][1], round(n * k)) for j, n in sorted(need.items())
            if round(n * k) >= min_add_ms]  # fmt: skip


def shifted(t: float, inserts: list[tuple[int, int]]) -> float:
    """Where time t of a take plays after silences were inserted into it."""
    return t + sum(a for p, a in inserts if p <= t)


def lengthen_pauses(req: PauseReq, cas: CAS) -> PauseRes:
    """M18: the take's pauses at its text's breaks lengthened (pause_adds): silence inserted
    at the quietest 10 ms of each, never past `max_ms` in all. The owner heard the full stops
    too short and the speech rushed; the dub's full-stop pauses were 640 ms at the median
    where the actor's were 800."""
    audio, sr = read_wav(cas.path(req.audio_key))
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    dur = round(len(mono) * 1000 / sr)
    adds = pause_adds(take_regions(mono, sr), req.stops, req.commas, req.stop_ms,
                      req.comma_ms, req.max_ms - dur)  # fmt: skip
    if not adds:
        return PauseRes(audio_key=req.audio_key, dur_ms=dur)
    hop = max(1, sr // 100)
    fade = sr * 5 // 1000
    parts: list[np.ndarray] = []
    inserts: list[tuple[int, int]] = []
    last = 0
    for g0, g1, add in adds:
        a, b = (g0 + 20) * sr // 1000, max((g0 + 20) * sr // 1000 + hop, (g1 - 20) * sr // 1000)
        seg = mono[a:b]
        n = max(1, len(seg) // hop)
        energy = (seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1) if len(seg) >= hop else [0]
        cut = a + int(np.argmin(energy)) * hop + hop // 2
        head = mono[last:cut].copy()
        if len(head) > fade:
            head[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        parts += [head, np.zeros(add * sr // 1000, dtype=np.float32)]
        inserts.append((round(cut * 1000 / sr), add))
        last = cut
    tail = mono[last:].copy()
    if len(tail) > fade:
        tail[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out = np.concatenate(parts + [tail]).astype(np.float32)
    path = cas.tmp_path(".wav")
    write_wav(path, out, sr)
    key = cas.put_file(path, move=True)
    return PauseRes(audio_key=key, dur_ms=round(len(out) * 1000 / sr), inserts=inserts)


def rate_bounds(stretch: float, phrase_rate: tuple[float, float]) -> tuple[float, float]:
    """The rates the re-timing may play a take at, so that with the fit's stretch (> 1: the
    take was sped up to its slot) the voice stays within `phrase_rate` of the TTS's own pace.
    A take already sped up past the range is not sped up more, nor slowed back below 1."""
    lo, hi = phrase_rate
    s = stretch if stretch > 0 else 1.0
    # never slowed to undo a large speed-up (a 3.4x stretch gave 0.26, past atempo's 0.5)
    return max(0.75, min(1.0, lo / s)), max(1.0, hi / s)


def voiced(req: AudioReq, cas: CAS) -> VoicedRes:
    """The voiced time of a take: its speech regions (take_regions), pauses left out."""
    audio, sr = read_wav(cas.path(req.audio_key))
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    regions = take_regions(mono, sr)
    return VoicedRes(voiced_ms=int(sum(b - a for a, b in regions)),
                     dur_ms=round(len(mono) * 1000 / sr))  # fmt: skip


def comfort_slowdown(units: int, voiced_ms: int, target_per_s: float, tempo_now: float,
                     dur_ms: int, max_ms: int, floor: float = 0.9) -> float:  # fmt: skip
    """The atempo factor (< 1 = slower) that brings a take to `target_per_s` units per voiced
    second: never under `floor` in all (the take's tempo so far included), never longer than
    `max_ms`; 1.0 when it is slow enough, or when less than 2% would change."""
    if units <= 0 or voiced_ms <= 0 or dur_ms <= 0:
        return 1.0
    rate = units / (voiced_ms / 1000)
    s = max(floor, floor / max(tempo_now, 1e-6), target_per_s / rate)
    if dur_ms / s > max_ms:
        s = dur_ms / max(1, max_ms)
    return 1.0 if s >= 0.98 else round(s, 3)


def take_regions(audio: np.ndarray, sr: int, *, frame_ms: int = 10, below_db: float = 35.0,
                 min_gap_ms: int = 80) -> list[Span]:  # fmt: skip
    """Speech regions of a clean TTS take: frames within `below_db` of its loud frames (95th
    percentile), with silences shorter than `min_gap_ms` (stop consonants) filled in."""
    hop = max(1, sr * frame_ms // 1000)
    n = len(audio) // hop
    if n == 0:
        return []
    frames = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-9)
    thr = max(np.percentile(db, 95) - below_db, -60.0)
    out: list[Span] = []
    start = None
    for i, on in enumerate(db > thr):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start * frame_ms, i * frame_ms))
            start = None
    if start is not None:
        out.append((start * frame_ms, n * frame_ms))
    return join(out, min_gap_ms)


def warp(pieces: list[tuple[int, int, int, int]], t: float) -> float:
    """Where time t of the take plays in the re-timed clip (the back-check's words):
    `pieces` as (src0, src1, out0, out1)."""
    for k, (s0, s1, o0, o1) in enumerate(pieces):
        if t <= s1:
            if t < s0:  # in a silence before this piece
                return o0 - (s0 - t) if k == 0 else o0
            return o0 + (t - s0) * (o1 - o0) / max(1, s1 - s0)
    s0, s1, o0, o1 = pieces[-1]
    return o1 + (t - s1)


def _stretched(piece: np.ndarray, sr: int, rate: float, engine: str, cas: CAS) -> np.ndarray:
    if abs(rate - 1.0) < 0.02 or len(piece) < sr // 20:
        return piece
    src, out = cas.tmp_path(".wav"), cas.tmp_path(".wav")
    write_wav(src, piece, sr)
    filt = (f"rubberband=tempo={rate:.5f}:pitchq=quality:transients=smooth"
            if engine == "rubberband" else f"atempo={rate:.5f}")  # fmt: skip
    run_ffmpeg(["-i", str(src), "-af", filt, "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le",
                str(out)])  # fmt: skip
    audio, _ = read_wav(out)
    src.unlink(missing_ok=True)
    out.unlink(missing_ok=True)
    return audio.mean(axis=1)


def align(req: PhraseReq, cas: CAS) -> PhraseRes:
    """The take re-timed to its actor's phrases (see the module docstring)."""
    audio, sr = read_wav(cas.path(req.audio_key))
    mono = audio.mean(axis=1)
    dur = round(len(mono) * 1000 / sr)
    p = plan(
        [tuple(r) for r in req.actor], take_regions(mono, sr, min_gap_ms=req.cut_ms),
        end_max_ms=req.end_max_ms, pause_ms=req.pause_ms, cut_ms=req.cut_ms,
        rate_lo=req.rate_lo, rate_hi=req.rate_hi, speech_max_ms=req.speech_max_ms,
        keep_breaks=req.keep_breaks,
    )  # fmt: skip
    if p is None:
        return PhraseRes(audio_key=req.audio_key, dur_ms=dur)
    fade = sr * 5 // 1000
    placed: list[tuple[int, np.ndarray]] = []
    for pc in p.pieces:
        a, b = pc.src0 * sr // 1000, pc.src1 * sr // 1000
        if pc is p.pieces[0]:
            a = 0  # the air before the voice stays too
        if pc is p.pieces[-1]:
            b = len(mono)  # ...and the air after it
        seg = _stretched(mono[a:b].copy(), sr, pc.rate, req.engine, cas)
        if len(seg) > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        o = int((pc.out0 - (pc.src0 - a * 1000 // sr) / pc.rate) * sr / 1000)
        placed.append((max(0, o), seg))
    # as long as the pieces run: a buffer sized for the air after the voice at 1.2x cut a
    # take slowed below 0.83 inside its fade, and the line ended at full voice (M18)
    out = np.zeros(max(o + len(seg) for o, seg in placed), dtype=np.float32)
    for o, seg in placed:
        out[o : o + len(seg)] += seg
    path = cas.tmp_path(".wav")
    write_wav(path, out, sr)
    key = cas.put_file(path, move=True)
    return PhraseRes(
        audio_key=key, dur_ms=round(len(out) * 1000 / sr), matched=p.matched,
        shortened=p.shortened, pieces=[(pc.src0, pc.src1, pc.out0, pc.out1) for pc in p.pieces],
    )  # fmt: skip
