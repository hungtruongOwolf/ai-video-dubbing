"""The actors of a series, kept from one episode to the next (on/off: `dub run --series NAME`).

The owner (2026-12-03): episodes of one series have the same cast; it would be good to make
each actor's voice once and reuse it, as a feature to turn on. What a dub builds for each
speaker that does not depend on the episode is its target-language reference: sentences of
the langpack voiced in the actor's own cloned voice and checked (dub.ops.self_ref), neutral
and in each emotion. They are the largest TTS work before the lines (~800 candidate takes on
the 38-minute drama, each with a back-check, a language pass and an embedding).

With a series named, a speaker of the new episode whose voice centroid (ECAPA, the mean of
its lines) is close to an actor's (`match`) is voiced from that actor's stored references:
neutral, and in each emotion the actor has one for (`given`). The other speakers' references
are built as usual and kept as new actors afterwards (`updated`). The references are the same
for every episode, so the actor also sounds the same from one episode to the next; what is
lost is the delivery of this episode's own clips (a line voiced from a clip of its own
delivery says the sentences of the actor's stored reference instead): to judge by ear.

The store is one JSON file per series on the volume (`series/<slug>.json`); the audio it
points to is kept by the garbage collector (dub.store.gc.referenced_keys) and is not deleted
when an episode is forgotten.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dub.contracts.v1 import VoiceRef
from dub.ops.qa import cosine

VERSION = 1


@dataclass
class StoredRef:
    audio_key: str
    text: str
    seconds: float


@dataclass
class Actor:
    id: str  # A1, A2... in order of first appearance in the series
    centroid: list[float]
    self_sim: float = 0.0
    name: str = ""  # who the cast sheet said it was, in the episode it was first heard in
    gender: str = "unknown"
    neutral: StoredRef | None = None
    emotions: dict[str, StoredRef] = field(default_factory=dict)
    episodes: list[str] = field(default_factory=list)  # job ids


def slug(name: str) -> str:
    """A file name for a series name: "Tình yêu Đến Muộn" -> "tinh-yeu-den-muon"."""
    s = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s[:80]


def path_for(root: Path, name: str) -> Path:
    s = slug(name)
    if not s:
        raise ValueError(f"no usable series name in {name!r}")
    return root / "series" / f"{s}.json"


def load(path: Path) -> list[Actor]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for a in data.get("actors", []):
        a = dict(a)
        a["neutral"] = StoredRef(**a["neutral"]) if a.get("neutral") else None
        a["emotions"] = {k: StoredRef(**v) for k, v in (a.get("emotions") or {}).items()}
        out.append(Actor(**a))
    return out


def save(path: Path, actors: list[Actor], name: str) -> None:
    """Written whole and replaced at once: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": VERSION, "series": name, "actors": [asdict(a) for a in actors]}
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def match(
    centroids: dict[str, list[float]], actors: list[Actor], min_sim: float, margin: float
) -> dict[str, tuple[str, float]]:
    """Speaker -> (actor id, similarity), one to one, the closest pairs first. A pair needs
    `min_sim`, and the speaker must be closer to that actor than to any other by `margin`
    (two actors with near voices are not guessed between)."""
    sims = {
        (s, a.id): cosine(c, a.centroid)
        for s, c in centroids.items()
        if c
        for a in actors
        if a.centroid
    }
    out: dict[str, tuple[str, float]] = {}
    used: set[str] = set()
    for (s, aid), sim in sorted(sims.items(), key=lambda kv: -kv[1]):
        if s in out or aid in used or sim < min_sim:
            continue
        others = [v for (s2, a2), v in sims.items() if s2 == s and a2 != aid]
        if others and sim - max(others) < margin:
            continue
        out[s] = (aid, round(sim, 3))
        used.add(aid)
    return out


def candidates(
    centroids: dict[str, list[float]], actors: list[Actor], min_sim: float
) -> dict[str, list[tuple[str, float]]]:
    """Speaker -> the actors whose voice is within `min_sim`, closest first."""
    out: dict[str, list[tuple[str, float]]] = {}
    for s, c in centroids.items():
        if not c:
            continue
        sims = [(a.id, round(cosine(c, a.centroid), 3)) for a in actors if a.centroid]
        out[s] = sorted((x for x in sims if x[1] >= min_sim), key=lambda x: -x[1])
    return out


# words of a role that say nothing about who it is ("mẹ của Lục Trầm" = "mẹ Lục Thần")
_FILLER = {"cua", "la", "co", "the", "nguoi"}


def _name_words(name: str) -> list[str]:
    s = re.sub(r"\(.*?\)|\?", " ", name.replace("đ", "d").replace("Đ", "D"))
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _FILLER]


def name_likeness(a: str, b: str) -> float:
    """How alike two names of a character are, 0-1, across the episodes' spellings: the
    same words, one inside the other ("Thư Nhiên" / "Lâm Thư Nhiên"), or close letters
    ("Lục Thần" / "Lục Trầm", the script reading's transliterations)."""
    wa, wb = _name_words(a), _name_words(b)
    if not wa or not wb:
        return 0.0
    if set(wa) <= set(wb) or set(wb) <= set(wa):
        return 1.0
    return difflib.SequenceMatcher(None, " ".join(wa), " ".join(wb)).ratio()


NAME_MIN = 0.75  # "Lục Thần" / "Lục Trầm" 0.75; "mẹ Lục Thần" / "mẹ của Lục Trầm" 0.82
NAME_MARGIN = 0.15  # over the next actor's name: "Hứa Niệm" / "Thư Nhiên" is 0.71


def by_name(
    close: dict[str, list[tuple[str, float]]],
    names: dict[str, str],
    actors: list[Actor],
    taken: set[str],
) -> dict[str, tuple[str, float]]:
    """The speakers whose voice was near several actors, told apart by the cast sheet's name:
    the actor among those whose name is alike (NAME_MIN) and clearly more alike than the
    next one's (NAME_MARGIN); none when the names do not tell."""
    who = {a.id: a.name for a in actors}
    out: dict[str, tuple[str, float]] = {}
    for s, cands in close.items():
        scored = sorted(((name_likeness(names.get(s, ""), who.get(aid, "")), aid, sim)
                         for aid, sim in cands if aid not in taken), reverse=True)  # fmt: skip
        if not scored or scored[0][0] < NAME_MIN:
            continue
        if len(scored) > 1 and scored[0][0] - scored[1][0] < NAME_MARGIN:
            continue
        _, aid, sim = scored[0]
        out[s] = (aid, sim)
        taken.add(aid)
    return out


def _ref(clip: VoiceRef, stored: StoredRef) -> VoiceRef:
    return clip.model_copy(update={"audio_key": stored.audio_key, "text": stored.text,
                                   "seconds": stored.seconds})  # fmt: skip


def given(
    clips: list[VoiceRef],
    matched: dict[str, tuple[str, float]],
    actors: list[Actor],
    clip_emotion: dict[str, str],
) -> tuple[dict[str, VoiceRef], dict[tuple[str, str], VoiceRef]]:
    """The references of the matched speakers' clips, from their actors: (by_key, by_emotion)
    as dub.core.pipeline.SelfRefs holds them. A clip of a clear emotion (a delivery clip) is
    voiced from the actor's reference in that emotion when it has one."""
    by_id = {a.id: a for a in actors}
    by_key: dict[str, VoiceRef] = {}
    by_emotion: dict[tuple[str, str], VoiceRef] = {}
    for clip in clips:
        if clip.speaker not in matched:
            continue
        actor = by_id[matched[clip.speaker][0]]
        own = actor.emotions.get(clip_emotion.get(clip.audio_key, ""))
        base = own or actor.neutral
        if base is not None:
            by_key[clip.audio_key] = _ref(clip, base)
        for lab, stored in actor.emotions.items():
            by_emotion[(clip.audio_key, lab)] = _ref(clip, stored)
    return by_key, by_emotion


def built_refs(
    rows: list[dict[str, Any]],
    by_key: dict[str, VoiceRef],
    by_emotion: dict[tuple[str, str], VoiceRef],
) -> dict[str, tuple[StoredRef | None, dict[str, StoredRef]]]:
    """Per speaker, the references this episode built and checked: the neutral one of its
    reference clip, and one per emotion (its reference clip's first, then its delivery
    clips'). A clip used as it is (no sentence passed) is no reference to keep."""
    out: dict[str, tuple[StoredRef | None, dict[str, StoredRef]]] = {}
    order = sorted(rows, key=lambda r: r["kind"] != "reference")  # reference clips first
    for row in order:
        spk, clip = row["speaker"], row["clip"]
        neutral, emos = out.get(spk, (None, {}))
        if row["kind"] == "reference" and row.get("ref") and not row.get("emotion"):
            r = by_key.get(clip)
            if r is not None and neutral is None:
                neutral = StoredRef(r.audio_key, r.text, r.seconds)
        labs = ([row["emotion"]] if row.get("emotion") and row.get("ref") else []) + sorted(
            row.get("emotions", {})
        )
        for lab in labs:
            r = by_emotion.get((clip, lab))
            if r is not None and lab not in emos:
                emos[lab] = StoredRef(r.audio_key, r.text, r.seconds)
        out[spk] = (neutral, emos)
    return out


def updated(
    actors: list[Actor],
    matched: dict[str, tuple[str, float]],
    speakers: list[VoiceRef],
    built: dict[str, tuple[StoredRef | None, dict[str, StoredRef]]],
    names: dict[str, tuple[str, str]],
    job_id: str,
) -> tuple[list[Actor], list[str]]:
    """The series after this episode: its new speakers (those with a reference built) as new
    actors, and the episode on the matched ones, which also take the emotions they lacked.
    Returns the actors and the ids of the new ones. `names`: speaker -> (who, gender)."""
    out = [Actor(**{**asdict(a), "neutral": a.neutral, "emotions": dict(a.emotions),
                    "episodes": list(a.episodes)}) for a in actors]  # fmt: skip
    by_id = {a.id: a for a in out}
    new: list[str] = []
    for ref in speakers:
        neutral, emos = built.get(ref.speaker, (None, {}))
        if ref.speaker in matched:
            a = by_id[matched[ref.speaker][0]]
            if job_id not in a.episodes:
                a.episodes.append(job_id)
            for lab, r in emos.items():
                a.emotions.setdefault(lab, r)
            continue
        if neutral is None or not ref.centroid:
            continue  # nothing checked to keep: built again next time
        who, gender = names.get(ref.speaker, ("", "unknown"))
        a = Actor(id=f"A{len(out) + 1}", centroid=list(ref.centroid), self_sim=ref.self_sim,
                  name=who, gender=gender, neutral=neutral, emotions=dict(emos),
                  episodes=[job_id])  # fmt: skip
        out.append(a)
        by_id[a.id] = a
        new.append(a.id)
    return out, new


def keys(actors: list[Actor]) -> list[str]:
    """The audio the series points to (to keep on the volume)."""
    out = []
    for a in actors:
        if a.neutral:
            out.append(a.neutral.audio_key)
        out.extend(r.audio_key for r in a.emotions.values())
    return out
