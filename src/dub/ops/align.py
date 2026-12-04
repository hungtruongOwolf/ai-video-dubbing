"""Text <-> timed words: character alignment and character error rate (CER).

Two uses:
- Subtitles that follow the voice. The dubbed clip is transcribed again (the "back-check"),
  and every character of the line we asked the TTS to say is mapped to a time through the
  recognised words. Cue boundaries inside a line then land where the voice really is,
  instead of being spread by character count.
- Quality: the CER between the line and what the back-check heard is a cheap signal that
  the TTS skipped, slurred or invented words.

Matching ignores case, punctuation and (for alignment only) diacritics, so a tone the ASR
got wrong still anchors the time.
"""

from __future__ import annotations

import bisect
import difflib
import re
import unicodedata

from dub.contracts.v1 import Word

Times = tuple[int, int]


def _fold(ch: str, strip_marks: bool) -> str:
    if strip_marks and ch in "đĐ":
        ch = "d"
    ch = ch.casefold()
    if strip_marks:
        ch = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", ch)


def _norm_chars(text: str, strip_marks: bool) -> list[tuple[int, str]]:
    """(index in text, folded char) for every letter or digit of text."""
    out = []
    for i, ch in enumerate(unicodedata.normalize("NFC", text)):
        if ch.isalnum():
            out.extend((i, f) for f in _fold(ch, strip_marks))
    return out


def char_times(text: str, words: list[Word]) -> list[Times | None] | None:
    """For each character of `text`, the (start_ms, end_ms) at which it is spoken.

    `words` are timed ASR words of the audio that says `text`. Characters the ASR did not
    match are interpolated between their matched neighbours. Returns None when nothing
    matches at all (then callers fall back to spreading time by length).
    """
    text = unicodedata.normalize("NFC", text)
    ref = _norm_chars(text, strip_marks=True)
    hyp: list[tuple[str, Times]] = []
    for w in words:
        chars = [c for _, c in _norm_chars(w.w, strip_marks=True)]
        span = max(w.end_ms - w.start_ms, 0)
        for k, c in enumerate(chars):
            s = w.start_ms + span * k / len(chars)
            e = w.start_ms + span * (k + 1) / len(chars)
            hyp.append((c, (round(s), round(e))))
    if not ref or not hyp:
        return None
    sm = difflib.SequenceMatcher(None, [c for _, c in ref], [c for c, _ in hyp], autojunk=False)
    anchor: dict[int, Times] = {}  # index in ref -> time
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            anchor[a + k] = hyp[b + k][1]
    if not anchor:
        return None

    # Interpolate the unmatched letters between matched ones.
    keys = sorted(anchor)
    ref_t: list[Times] = []
    for r in range(len(ref)):
        if r in anchor:
            ref_t.append(anchor[r])
            continue
        pos = bisect.bisect_left(keys, r)
        before = keys[pos - 1] if pos > 0 else None
        after = keys[pos] if pos < len(keys) else None
        if before is None:
            ref_t.append((anchor[after][0], anchor[after][0]))
        elif after is None:
            ref_t.append((anchor[before][1], anchor[before][1]))
        else:
            t0, t1 = anchor[before][1], anchor[after][0]
            f = (r - before) / (after - before)
            t = round(t0 + (t1 - t0) * f)
            ref_t.append((t, t))

    # Spread to every character of the text (punctuation and spaces take the time of the
    # letter before them).
    out: list[Times | None] = [None] * len(text)
    for (i, _), t in zip(ref, ref_t, strict=True):
        out[i] = t
    last: Times | None = None
    for i in range(len(text)):
        if out[i] is None:
            out[i] = (last[1], last[1]) if last else None
        else:
            last = out[i]
    first = next((t for t in out if t is not None), None)
    return [t if t is not None else (first[0], first[0]) for t in out]  # type: ignore[index]


def _levenshtein(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


# Vietnamese writes the tone of a word ending in "oa", "oe" or "uy" on either vowel: "khỏe" and
# "khoẻ", "hòa" and "hoà", "thủy" and "thuỷ" are one word in two spellings (old and new). The
# CER counted two errors for it (M19: "Em cứ nghỉ ngơi cho khỏe." heard as "khoẻ" scored 0.105
# and failed a self-reference at 0.1); both sides now put the tone on the second vowel.
_TONE = "̣̀́̃̉"  # grave, acute, tilde, hook, dot below (NFD)
_TONE_ON_FIRST = re.compile(
    rf"(?<![qQ])(?:([oO])([{_TONE}])([aAeE])|([uU])([{_TONE}])([yY]))(?![\ẁ-ͯ])"
)


def _tone_on_second(text: str) -> str:
    d = unicodedata.normalize("NFD", text)
    d = _TONE_ON_FIRST.sub(
        lambda m: "".join(m.group(1, 3, 2) if m.group(1) else m.group(4, 6, 5)), d
    )
    return unicodedata.normalize("NFC", d)


def _cer(ref: str, hyp: str) -> float:
    r = [c for _, c in _norm_chars(_tone_on_second(ref), strip_marks=False)]
    h = [c for _, c in _norm_chars(_tone_on_second(hyp), strip_marks=False)]
    if not r:
        return 0.0 if not h else 1.0
    return _levenshtein(r, h) / len(r)


# a number as written: thousands groups ("31,789,000", "1.371"), a decimal part, or digits
_NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?![.,]?\d)|\d+(?:[.,]\d+)?")
_POINT = {"vi": "phẩy", "en": "point", "es": "coma", "fr": "virgule", "de": "komma"}
# Whisper sometimes writes a space before a thousands separator ("1 ,371", "496 ,021 ,000")
_GROUP_GAP = re.compile(r"(?<=\d)\s+(?=[.,]\d{3}(?!\d))")
# a conjunction num2words puts in that people often leave out: "three hundred and seventy-one"
# (British) against "three hundred seventy-one" (American)
_OPTIONAL_CONJ = {"en": re.compile(r"\band\b")}


def spell_numbers(text: str, lang: str, *, conj: bool = True) -> str:
    """The digits of `text` as words of `lang` (num2words), so that "2022" and "hai nghìn lẻ
    hai mươi hai" compare as the same thing; `text` unchanged when the language or num2words
    is not there. `conj=False` leaves out the optional conjunction ("and" in English)."""
    if not any(ch.isdigit() for ch in text):
        return text
    try:
        from num2words import num2words as _n2w
    except ImportError:
        return text
    drop = None if conj else _OPTIONAL_CONJ.get(lang)

    def num2words(n: int, lang: str) -> str:
        words = _n2w(n, lang=lang)
        return drop.sub(" ", words) if drop else words

    def say(m: re.Match) -> str:
        s = m.group(0)
        try:
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s):
                return " " + num2words(int(re.sub(r"[.,]", "", s)), lang=lang) + " "
            if "," in s or "." in s:
                a, b = re.split(r"[.,]", s, maxsplit=1)
                point = _POINT.get(lang, "point")
                return f" {num2words(int(a), lang=lang)} {point} {num2words(int(b), lang=lang)} "
            return " " + num2words(int(s), lang=lang) + " "
        except (NotImplementedError, ValueError, OverflowError):
            return s

    return _NUMBER.sub(say, _GROUP_GAP.sub("", text))


def cer(ref: str, hyp: str, lang: str | None = None) -> float:
    """Character error rate, ignoring case, punctuation and spaces (diacritics count). With
    `lang`, numbers written in digits on either side are also compared spelled out, and the
    lower rate counts: the TTS reads "2022" as words while the ASR may write words as digits
    (M19: lines heard right failed QA at CER 0.27-0.53 over numbers alone)."""
    raw = _cer(ref, hyp)
    if not lang or raw == 0.0 or not any(ch.isdigit() for ch in ref + hyp):
        return raw
    forms = (True, False) if lang in _OPTIONAL_CONJ else (True,)
    return min(
        raw,
        *(_cer(spell_numbers(ref, lang, conj=c), spell_numbers(hyp, lang, conj=c)) for c in forms),
    )
