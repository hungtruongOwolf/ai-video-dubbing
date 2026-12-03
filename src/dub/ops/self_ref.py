"""References in the target language, in the actor's own cloned voice ("self-references").

A cross-lingual clone (OmniVoice) continues its prompt: the reference clip and its transcript.
On the 38-minute zh drama, the longer the Chinese reference, the more Chinese its Vietnamese
(docs/accent-references.md): Whisper's p(vi) of the lines was 0.986 from a 2.8 s clip, 0.627
from 8.4 s (the dub's main references), 0.111 from 24 s. A Vietnamese reference does not carry
a Chinese accent: neutral Vietnamese sentences (the langpack's `self_ref`) are voiced from the
actor's clip, the ones that pass every check below are kept, and the two closest to the actor,
joined (~5 s), become the reference with their Vietnamese text. In the experiment, lines
voiced from it: p(vi) 0.997 (a native voice: 0.999), voice similarity to the actor 0.911
(0.936 from the short clip, 1.011 from the long one), gender as cast 80 of 80, the closest of
the 11 speakers 95% (experiments/ref_accent.py, ref_identity.py).

A candidate sentence is kept when:
- it sounds like the target language (Whisper's probability, `lid_min`);
- it says its words (back-check CER, `cer_max`);
- of all the speakers' voice centroids, its voice is closest to its own speaker's, by at
  least `margin_min` (S10 of the drama passed by 0.002-0.017, close to S5 and S4: its lines
  voiced from such a reference were heard closest to S10 17% of the time, 61% before);
- the voice classifier hears the cast sheet's gender (when both are known).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dub.contracts.v1 import JoinReq, JoinRes
from dub.ops.audio_io import read_wav, write_wav
from dub.store.cas import CAS

GENDERS = ("female", "male")


@dataclass
class Candidate:
    """One sentence voiced from a clip, and what the checks heard."""

    text: str
    audio_key: str  # trimmed take
    dur_ms: int
    p_lang: float | None = None  # probability of the target language (None: not measured)
    cer: float | None = 0.0  # None: not measured (an earlier check failed it, M19)
    closest: str | None = None  # speaker whose centroid is closest (None: one speaker)
    margin: float | None = None  # similarity to its own speaker minus the next closest
    sim: float | None = None  # similarity to its own speaker's centroid
    gender: str = "unknown"
    failed: list[str] = field(default_factory=list)
    emotion: str | None = None  # an emotion sentence (Langpack.self_ref_emotion): its class
    p_emotion: float | None = None  # emotion2vec's probability of that class in the take


def check(
    c: Candidate,
    speaker: str,
    gender: str,
    lang: str,
    lid_min: float,
    cer_max: float,
    margin_min: float = 0.0,
) -> list[str]:
    """Why the candidate cannot be a reference (empty: it can)."""
    why = []
    if c.p_lang is not None and c.p_lang < lid_min:
        why.append(f"p({lang}) {c.p_lang:.2f}")
    if c.cer is not None and c.cer > cer_max:
        why.append(f"CER {c.cer:.2f}")
    if c.closest is not None and c.closest != speaker:
        why.append(f"closer to {c.closest}")
    elif c.margin is not None and c.margin < margin_min:
        why.append(f"margin {c.margin:.3f}")
    if gender in GENDERS and c.gender in GENDERS and c.gender != gender:
        why.append(f"heard {c.gender}")
    return why


def pick(cands: list[Candidate], keep: int) -> list[int]:
    """The candidates to join: of those that passed, the closest to the speaker (on the
    drama, every line voiced from a passing candidate sounded Vietnamese: p(vi) 0.994-0.999
    per speaker on lines of 1.5 s or more, whatever the candidate's own 0.98-1.00)."""
    ok = [i for i, c in enumerate(cands) if not c.failed]
    ok.sort(key=lambda i: (-(cands[i].sim or 0.0), -(cands[i].p_lang or 0.0), i))
    return sorted(ok[:keep])


def pick_emotion(cands: list[Candidate], keep: int, label: str | None = None) -> list[int]:
    """Of the emotion sentences that passed, the most in their emotion (emotion2vec). No
    floor on that probability: in the owner's blind test the emotion references won lines
    whose own probability was near 0 ("Thần ơi." 5 vs 3, from a sad reference at 0.0)."""
    ok = [i for i, c in enumerate(cands)
          if c.emotion and (label is None or c.emotion == label) and not c.failed]  # fmt: skip
    ok.sort(key=lambda i: (-(cands[i].p_emotion or 0.0), -(cands[i].p_lang or 0.0), i))
    return sorted(ok[:keep])


def pick_relaxed(cands: list[Candidate], keep: int, lang: str, lid_floor: float) -> list[int]:
    """When none passed: those that failed only on the language, at lid_floor or more, the
    most `lang` first. On the 38-minute drama (2026-12-02) the lead's eight candidates came
    out at p(vi) 0.94-0.98 with CER 0, all under 0.98; with no reference his lines were cloned
    from the Chinese clip and 20 of them failed the QA gate (2 in the run before, whose
    candidates had passed at 0.99)."""
    tag = f"p({lang})"
    ok = [i for i, c in enumerate(cands)
          if c.failed and all(w.startswith(tag) for w in c.failed)
          and c.p_lang is not None and c.p_lang >= lid_floor]  # fmt: skip
    ok.sort(key=lambda i: (-(cands[i].p_lang or 0.0), -(cands[i].sim or 0.0), i))
    return sorted(ok[:keep])


def join(req: JoinReq, cas: CAS) -> JoinRes:
    """Clips joined with `gap_ms` of silence between them (mono, at the first clip's rate);
    the span of each clip in the result."""
    parts, spans, sr0, at = [], [], None, 0
    for k in req.audio_keys:
        x, sr = read_wav(cas.path(k))
        sr0 = sr0 or sr
        if sr != sr0:
            raise ValueError(f"cannot join clips at {sr} and {sr0} Hz")
        if parts:
            parts.append(np.zeros(int(sr0 * req.gap_ms / 1000), dtype=np.float32))
            at += len(parts[-1])
        mono = x.mean(axis=1).astype(np.float32)
        spans.append((round(at * 1000 / sr0), round((at + len(mono)) * 1000 / sr0)))
        parts.append(mono)
        at += len(mono)
    if sr0 is None:
        raise ValueError("nothing to join")
    out = cas.tmp_path(".wav")
    write_wav(out, np.concatenate(parts), sr0)
    return JoinRes(
        audio_key=cas.put_file(out, move=True), dur_ms=round(at * 1000 / sr0), spans=spans
    )
