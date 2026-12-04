"""Who says each line: the script read by an LLM, checked against the voices (M8).

The diarizer clusters 1.5 s windows of speaker embeddings. It separates a man from a woman,
but on a zh drama it gave one voice to seven people: ECAPA's mean cosine between two lines of
the same woman (0.32) was hardly above that between two different women (0.23-0.31), and a
hiring interview of one-second questions and answers ("How many months?" "Three." "Boy or
girl?" "Boy.") never reached a cluster of its own. Only 24% of the speaker changes got a
change of voice (experiments/phrase_speakers.py, hand labels of every subtitle cue).

A reader tells them apart from the words: a question and its answer are two people, nobody
calls himself "Steward Sun", the employer states the rules. So:

1. `lines`: the dialogue cut into phrases: the burned-in subtitle cues when the subtitles
   carry the dialogue (one cue is almost always one speaker), plus the speech no cue covers;
   otherwise the transcript cut at pauses, sentence ends and diarizer turn changes.
2. `text.speakers` (an LLM) names the characters and says who speaks each line, seeing the
   diarizer's voice under each line and the gender of each voice (weak evidence).
3. `vote`: the LLM reads the script several times (it is sampled: one run found six people
   in the drama, the next five); each run's characters are matched to the first run's by
   the lines they share, and every line goes to the character most runs give it. A line the
   runs disagree on is marked unsure (a guess, flagged for review).
4. `fuse` checks the answer against the voices and turns it into speaker turns: characters
   become S1, S2... in order of first appearance. When too many lines would give a character
   a voice of the other gender (both sure), the LLM misread the scene and the diarizer's
   turns are kept.
"""

from __future__ import annotations

from collections import Counter

from dub.contracts.v1 import (
    Attribution,
    HardsubCue,
    SpeakerLine,
    SpeakerVoice,
    Turn,
    Word,
)
from dub.ops import hardsubs as hardsub_ops
from dub.ops.segment import TurnIndex

LINE_PAUSE_MS = 300  # a silence this long ends a phrase
LINE_MAX_MS = 8000  # a longer phrase is cut at its longest inner pause
CUE_PAD_MS = 300  # a word this close to a cue belongs to it
UNCAPTIONED_MIN = 0.7  # share of a speech piece outside the cues that makes it a line
GENDER_SURE = 0.8  # voice gender confidence above which a mismatch counts
MAX_GENDER_CONFLICT = 0.15  # share of lines; above it the attribution is not used
UNSURE_INFORMATIVE = 0.5  # above this share of guessed lines, 'guessed' says nothing
_ENDS = set(".?!。？！…")


def voice_under(t0: int, t1: int, turns: list[Turn], index: TurnIndex | None = None) -> str:
    """The diarizer speaker overlapping [t0, t1) the most (the nearest turn if none).
    `index`: the turns' TurnIndex, for many calls on the same turns."""
    turn, _ov = (index or TurnIndex(turns)).best(t0, t1)
    best = turn.speaker if turn is not None else None
    if best is None and turns:
        best = min(turns, key=lambda t: max(t.start_ms - t1, t0 - t.end_ms)).speaker
    return best or "S1"


def _pieces(
    words: list[Word], turns: list[Turn], joiner: str, index: TurnIndex | None = None
) -> list[list[Word]]:
    """The transcript cut at pauses, sentence ends and changes of diarizer voice."""
    out: list[list[Word]] = []
    prev_voice = None
    index = index or TurnIndex(turns)
    for w in words:
        voice = voice_under(w.start_ms, w.end_ms, turns, index)
        if (
            not out
            or w.start_ms - out[-1][-1].end_ms >= LINE_PAUSE_MS
            or out[-1][-1].w.rstrip()[-1:] in _ENDS
            or voice != prev_voice
        ):
            out.append([w])
        else:
            out[-1].append(w)
        prev_voice = voice
    final: list[list[Word]] = []
    for p in out:  # cut over-long pieces at their longest pause
        stack = [p]
        while stack:
            q = stack.pop(0)
            if q[-1].end_ms - q[0].start_ms <= LINE_MAX_MS or len(q) < 2:
                final.append(q)
                continue
            k = max(range(1, len(q)), key=lambda i: q[i].start_ms - q[i - 1].end_ms)
            stack[:0] = [q[:k], q[k:]]
    return final


def _text(ws: list[Word], joiner: str) -> str:
    if joiner:
        return joiner.join(w.w.strip() for w in ws)
    return "".join((" " if w.space_before and i else "") + w.w.strip() for i, w in enumerate(ws))


def _overlap(w: Word, c: HardsubCue) -> int:
    return max(0, min(w.end_ms, c.end_ms + CUE_PAD_MS) - max(w.start_ms, c.start_ms - CUE_PAD_MS))


def lines(
    words: list[Word],
    turns: list[Turn],
    cues: list[HardsubCue] | None = None,
    joiner: str = " ",
    min_cue_conf: float = 0.6,
) -> list[SpeakerLine]:
    """The phrases of the dialogue, in time order (see the module doc).

    With subtitles, a cue's line spans the ASR words aligned to it by their characters
    (`hardsubs.align_words`), so a turn ends where its last word ends, not where the picture
    changed; a cue no word matched keeps its own times."""
    return lines_with_groups(words, turns, cues, joiner, min_cue_conf)[0]


def lines_with_groups(
    words: list[Word],
    turns: list[Turn],
    cues: list[HardsubCue] | None = None,
    joiner: str = " ",
    min_cue_conf: float = 0.6,
) -> tuple[list[SpeakerLine], list[int | None]]:
    """`lines`, and for each line the index of its group of cues (None: a line no cue holds).
    The same cues give the same groups whatever the words: the lines of the cues alone (no
    words yet, M19's early readings) and those with the words match group by group."""
    out: list[tuple[SpeakerLine, int | None]] = []
    index = TurnIndex(turns)
    cues = [c for c in cues or [] if c.conf >= min_cue_conf and c.text.strip()]
    if not cues:
        for p in _pieces(words, turns, joiner, index):
            t0, t1 = p[0].start_ms, p[-1].end_ms
            out.append((SpeakerLine(start_ms=t0, end_ms=t1, text=_text(p, joiner),
                                    voice=voice_under(t0, t1, turns, index)), None))  # fmt: skip
        return [ln for ln, _ in out], [g for _, g in out]
    groups: list[list[int]] = []  # one line per run of identical consecutive cues
    for j, c in enumerate(cues):
        last = cues[groups[-1][-1]] if groups else None
        if last and last.text == c.text and c.start_ms - last.end_ms <= CUE_PAD_MS:
            groups[-1].append(j)
        else:
            groups.append([j])
    owner = hardsub_ops.align_words(words, cues, min_conf=0.0)
    line_of = {j: g for g, js in enumerate(groups) for j in js}
    spans: dict[int, list[int]] = {}
    for i, o in enumerate(owner):
        if o is not None:
            spans.setdefault(line_of[o], []).append(i)
    for g, js in enumerate(groups):
        ws_ = spans.get(g)
        if ws_:
            t0 = min(words[i].start_ms for i in ws_)
            t1 = max(words[i].end_ms for i in ws_)
        else:
            t0, t1 = cues[js[0]].start_ms, cues[js[-1]].end_ms
        out.append((SpeakerLine(start_ms=t0, end_ms=t1, text=cues[js[0]].text,
                                voice=voice_under(t0, t1, turns, index)), g))  # fmt: skip
    # speech no cue holds: runs of unaligned words, kept when they lie outside the cues' time
    run: list[Word] = []
    for w, o in [*zip(words, owner, strict=True), (None, 0)]:
        if w is not None and o is None:
            run.append(w)
            continue
        for p in _pieces(run, turns, joiner, index) if run else []:
            t0, t1 = p[0].start_ms, p[-1].end_ms
            covered = sum(_overlap(x, c) for x in p for c in cues)
            spoken = sum(max(1, x.end_ms - x.start_ms) for x in p)
            if 1 - min(1.0, covered / spoken) >= UNCAPTIONED_MIN:
                voice = voice_under(t0, t1, turns, index)
                out.append((SpeakerLine(start_ms=t0, end_ms=t1, text=_text(p, joiner),
                                        voice=voice, captioned=False), None))  # fmt: skip
        run = []
    out.sort(key=lambda x: (x[0].start_ms, x[0].end_ms))
    return [ln for ln, _ in out], [g for _, g in out]


def carry_over(
    early: Attribution, early_groups: list[int | None], groups: list[int | None],
    lines_: list[SpeakerLine],
) -> Attribution:  # fmt: skip
    """A reading of the cues' lines (`lines_with_groups` without words) given to the final
    lines: a line of a cue group takes that group's speaker; a line no cue holds takes the
    character its voice carries most among the cue lines (unsure). M19: the readings start
    while the turns are still being transcribed."""
    at = {g: i for i, g in enumerate(early_groups) if g is not None}
    speaker: list[str | None] = []
    sure: list[bool] = []
    for g in groups:
        i = at.get(g) if g is not None else None
        speaker.append(early.speaker[i] if i is not None else None)
        sure.append(early.sure[i] if i is not None else False)
    by_voice: dict[str, Counter] = {}
    for ln, who in zip(lines_, speaker, strict=True):
        if who is not None:
            by_voice.setdefault(ln.voice, Counter())[who] += 1
    overall = Counter(w for w in speaker if w is not None)
    first = overall.most_common(1)[0][0] if overall else (
        early.characters[0].id if early.characters else "P1")  # fmt: skip
    filled = []
    for ln, who in zip(lines_, speaker, strict=True):
        if who is None:
            c = by_voice.get(ln.voice)
            who = c.most_common(1)[0][0] if c else first
        filled.append(who)
    return Attribution(characters=early.characters, speaker=filled, sure=sure)


def gender_conflicts(
    lines_: list[SpeakerLine], attr: Attribution, voices: list[SpeakerVoice]
) -> list[int]:
    """Lines given to a character of the other gender than their voice (both sure)."""
    vg = {v.speaker: v.gender for v in voices if v.gender_conf >= GENDER_SURE}
    cg = {c.id: c.gender for c in attr.characters}
    out = []
    for i, (ln, who) in enumerate(zip(lines_, attr.speaker, strict=True)):
        a, b = vg.get(ln.voice, "unknown"), cg.get(who, "unknown")
        if "unknown" not in (a, b) and a != b:
            out.append(i)
    return out


def fuse(
    lines_: list[SpeakerLine], attr: Attribution, voices: list[SpeakerVoice]
) -> tuple[list[Turn] | None, dict]:
    """Speaker turns from the attribution, or None when it contradicts the voices."""
    stats: dict = {"lines": len(lines_), "characters": len({*attr.speaker})}
    if not lines_ or len(attr.speaker) != len(lines_):
        stats["rejected"] = "line count"
        return None, stats
    conflicts = gender_conflicts(lines_, attr, voices)
    stats["gender_conflicts"] = len(conflicts)
    if len(conflicts) > MAX_GENDER_CONFLICT * len(lines_):
        stats["rejected"] = "gender"
        return None, stats
    names: dict[str, str] = {}
    for who in attr.speaker:  # S1, S2... in order of first appearance
        names.setdefault(who, f"S{len(names) + 1}")
    turns: list[Turn] = []
    for ln, who in zip(lines_, attr.speaker, strict=True):
        spk = names[who]
        if turns and turns[-1].speaker == spk and ln.start_ms - turns[-1].end_ms < 1000:
            turns[-1] = turns[-1].model_copy(update={"end_ms": max(turns[-1].end_ms, ln.end_ms)})
        else:
            turns.append(Turn(speaker=spk, start_ms=ln.start_ms, end_ms=ln.end_ms))
    voice_of: dict[str, dict[str, int]] = {}
    for ln, who in zip(lines_, attr.speaker, strict=True):
        d = voice_of.setdefault(names[who], {})
        d[ln.voice] = d.get(ln.voice, 0) + ln.end_ms - ln.start_ms
    # lines whose speaker differs from the diarizer's (after the best voice -> character match)
    main = {spk: max(d, key=d.get) for spk, d in voice_of.items()}
    stats["moved"] = sum(
        1 for ln, who in zip(lines_, attr.speaker, strict=True) if main[names[who]] != ln.voice
    )
    stats["unsure"] = sum(1 for s in attr.sure if not s)
    # flagged for review only when the LLM told guesses apart: one run marked every line
    pairs = zip(lines_, attr.sure, strict=True)
    spans = [(ln.start_ms, ln.end_ms) for ln, ok in pairs if not ok]
    stats["unsure_spans"] = spans if len(spans) <= UNSURE_INFORMATIVE * len(lines_) else []
    stats["names"] = {names[c.id]: c.who for c in attr.characters if c.id in names}
    stats["kinds"] = {names[c.id]: c.kind for c in attr.characters
                      if c.id in names and c.kind != "person"}  # fmt: skip
    return turns, stats


def _match(base: Attribution, other: Attribution) -> dict[str, str]:
    """Each character of `other` -> the character of `base` saying most of the same lines
    (one to one, the largest overlaps first). Characters left over keep their own id,
    prefixed so that they cannot collide with the base's."""
    shared = Counter(zip(other.speaker, base.speaker, strict=True))
    out: dict[str, str] = {}
    used: set[str] = set()
    for (o, b), _n in sorted(shared.items(), key=lambda kv: -kv[1]):
        if o not in out and b not in used:
            out[o] = b
            used.add(b)
    for c in other.characters:
        out.setdefault(c.id, f"{c.id}'")
    for o in other.speaker:
        out.setdefault(o, f"{o}'")
    return out


def vote(attrs: list[Attribution]) -> tuple[Attribution, float]:
    """One attribution from several readings of the same lines, and the share of lines on
    which every reading agreed. Ties go to the first reading."""
    base = attrs[0]
    if len(attrs) == 1:
        return base, 1.0
    maps = [{c: c for c in base.speaker} | {c.id: c.id for c in base.characters}]
    maps += [_match(base, a) for a in attrs[1:]]
    chars = {c.id: c for c in base.characters}
    kinds: dict[str, Counter] = {}
    for a, m in zip(attrs, maps, strict=True):
        for c in a.characters:
            chars.setdefault(m[c.id], c.model_copy(update={"id": m[c.id]}))
            kinds.setdefault(m[c.id], Counter())[c.kind] += 1
    speaker: list[str] = []
    sure: list[bool] = []
    agreed = 0
    for i in range(len(base.speaker)):
        says = [m[a.speaker[i]] for a, m in zip(attrs, maps, strict=True)]
        count = Counter(says)
        top = max(count.values())
        who = next(s for s in says if count[s] == top)  # the first reading among the tied
        speaker.append(who)
        all_agree = top == len(says)
        agreed += all_agree
        sure.append(all_agree and sum(a.sure[i] for a in attrs) * 2 > len(attrs))
    used = set(speaker)
    characters = [
        chars[c].model_copy(update={"kind": kinds[c].most_common(1)[0][0]}) if c in kinds
        else chars[c]
        for c in dict.fromkeys([*(c.id for c in base.characters), *chars])
        if c in used
    ]  # fmt: skip
    return Attribution(characters=characters, speaker=speaker, sure=sure), agreed / max(
        1, len(base.speaker)
    )
