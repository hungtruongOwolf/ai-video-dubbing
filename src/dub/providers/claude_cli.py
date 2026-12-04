"""Claude via the Claude Code CLI (`claude -p`), using your Claude subscription instead of an
API key.

Each call runs:

    claude -p --model sonnet --max-turns 2 --output-format json --tools "" \
           --strict-mcp-config --no-session-persistence \
           --system-prompt <prompt file> --json-schema <schema>      (user prompt on stdin)

and reads the validated JSON from the `structured_output` field of the result.

Notes
- Authentication: on the laptop, your normal `claude` login is used. On a pod, create a
  token once on the laptop with `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN.
- ANTHROPIC_API_KEY is removed from the child environment: if it were set, `claude` would
  bill the API key instead of the subscription.
- `--bare` is NOT used: it skips the subscription login.
- `--tools ""` disables every tool, so the model can only answer.
- Personal use only: the subscription must not power an app used by other people. Switch the
  mt.* route to an API provider if you ever share the app.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from dub.contracts.v1 import (
    AddressTerms,
    Attribution,
    Audience,
    Boundaries,
    BoundaryReq,
    CastSheet,
    CastSpeaker,
    Character,
    ContextReq,
    ContextSheet,
    GlossaryEntry,
    Mentioned,
    Relation,
    RewriteReq,
    RewriteRes,
    ShortCheck,
    ShortCheckReq,
    ShortVerdict,
    SpeakersReq,
    TranslateReq,
    Translation,
    TranslationBatch,
    Unit,
)
from dub.core.config import ProviderManifest
from dub.core.provider_api import ProviderError, RunCtx

Gender = Literal["female", "male", "unknown"]
AgeBand = Literal["child", "young", "adult", "senior", "unknown"]
Formality = Literal["formal", "polite", "casual", "intimate", "unknown"]

# ---------------------------------------------------------------- LLM-facing schemas
# Flat, all-required models: structured output is most reliable without optional fields
# and free-form maps. They are converted to the /v1 contracts after validation.


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMSpeaker(_S):
    id: str
    name: str | None
    gender: Gender
    gender_confidence: float
    age_band: AgeBand
    role: str | None
    style: str | None
    evidence: list[str]
    characters: int  # different people speaking under this id (diarization merged them)


class LLMRelation(_S):
    speaker: str
    listener: str
    relation: str | None
    formality: Formality
    self_term: str | None
    other_term: str | None
    since_ms: int
    confidence: float
    evidence: list[str]


class LLMAudience(_S):
    formality: Formality
    address_term: str | None


class LLMMentioned(_S):
    name: str
    gender: Gender
    note: str | None


class LLMGloss(_S):
    source: str
    target: str


class LLMContext(_S):
    summary: str
    glossary: list[LLMGloss]
    speakers: list[LLMSpeaker]
    relations: list[LLMRelation]
    audience: LLMAudience
    mentioned: list[LLMMentioned]
    needs_confirmation: list[str]


class LLMLine(_S):
    unit_id: str
    listener: str | None
    self_term: str | None
    other_term: str | None
    target: str
    short: str
    long: str
    note: str | None


class LLMTranslation(_S):
    lines: list[LLMLine]


class LLMRewrite(_S):
    text: str


class LLMShortVerdict(_S):
    unit_id: str
    ok: bool
    problem: str | None
    short: str | None


class LLMShortCheck(_S):
    items: list[LLMShortVerdict]


class LLMBoundaries(_S):
    ends: list[int]


class LLMCharacter(_S):
    id: str
    who: str
    gender: Gender
    kind: Literal["person", "singing", "background"]


class LLMWho(_S):
    line: int
    speaker: str
    sure: bool


class LLMSpeakers(_S):
    characters: list[LLMCharacter]
    lines: list[LLMWho]


class LLMCast(_S):
    characters: list[LLMCharacter]


def inline_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema with every $ref inlined (no $defs), for the --json-schema flag."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


# ---------------------------------------------------------------- prompt payloads


def _clock(ms: int) -> str:
    m, s = divmod(ms / 1000, 60)
    return f"{int(m):02d}:{s:04.1f}"


def _line(u: Unit) -> str:
    return f"[{_clock(u.start_ms)}] {u.speaker}: {u.text}"


def context_prompt(req: ContextReq) -> str:
    voices = [
        f"- {v.speaker}: voice sounds {v.gender} (confidence {v.gender_conf:.2f}), "
        f"age band {v.age_band}"
        for v in req.voices
    ]
    return "\n".join(
        [
            f"Source language: {req.src_lang}",
            f"Target language: {req.tgt_lang}",
            "",
            "Voice hints from an audio model (weak evidence):",
            *(voices or ["- none"]),
            "",
            "Transcript:",
            *(_line(u) for u in req.units),
        ]
    )


def _units_in(ms: int, units_per_s: float) -> int:
    return max(1, round(ms / 1000 * units_per_s))


def translate_prompt(req: TranslateReq) -> str:
    unit_name = {"syllable": "syllables", "char": "characters", "word": "words"}[req.speech_unit]

    def room(u: Unit) -> dict[str, int]:
        """max_units when the pauses around the line hold at least one more unit (M14)."""
        n = _units_in(req.room_ms.get(u.id, 0), req.units_per_s)
        return {"max_units": n} if n > _units_in(u.slot_ms, req.units_per_s) else {}

    payload = {
        "source_language": req.src_lang,
        "target_language": req.tgt_lang,
        "length_unit": unit_name,
        "summary": req.context.summary,
        "glossary": [g.model_dump() for g in req.context.glossary],
        "cast": [s.model_dump(exclude={"locked"}) for s in req.context.cast.speakers],
        "relations": [
            {
                "speaker": r.speaker,
                "listener": r.listener,
                "relation": r.relation,
                "formality": r.formality,
                "since": _clock(r.since_ms),
                **(r.address[req.tgt_lang].model_dump() if req.tgt_lang in r.address else {}),
            }
            for r in req.context.cast.relations
        ],
        "audience": {
            "formality": req.context.cast.audience.formality,
            "address_term": req.context.cast.audience.address.get(req.tgt_lang),
        },
        "mentioned": [m.model_dump() for m in req.context.cast.mentioned],
        "before": [_line(u) for u in req.before],
        "lines": [
            {
                "unit_id": u.id,
                "time": _clock(u.start_ms),
                "speaker": u.speaker,
                "seconds": round(u.slot_ms / 1000, 2),
                "target_units": _units_in(u.slot_ms, req.units_per_s * req.pace.get(u.id, 1.0)),
                **room(u),
                "text": u.text,
                **({"fix": req.feedback[u.id]} if u.id in req.feedback else {}),
            }
            for u in req.units
        ],
        "after": [_line(u) for u in req.after],
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


def rewrite_prompt(req: RewriteReq) -> str:
    return json.dumps(req.model_dump(), ensure_ascii=False, indent=1)


def short_check_prompt(req: ShortCheckReq) -> str:
    unit_name = {"syllable": "syllables", "char": "characters", "word": "words"}[req.speech_unit]
    payload = {
        "source_language": req.src_lang,
        "target_language": req.tgt_lang,
        "length_unit": unit_name,
        "summary": req.summary,
        "items": [
            {
                "unit_id": it.unit_id,
                "time": _clock(it.start_ms),
                "speaker": it.speaker,
                "source": it.source_text,
                "target": it.target,
                "target_units": it.target_units,
                "short": it.short,
                "short_units": it.short_units,
            }
            for it in req.items
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


def to_short_check(out: LLMShortCheck, req: ShortCheckReq) -> ShortCheck:
    """The verdicts for the items asked about; an item the answer left out counts as ok."""
    asked = {it.unit_id for it in req.items}
    got = {v.unit_id: v for v in out.items if v.unit_id in asked}
    return ShortCheck(
        items=[
            ShortVerdict(unit_id=v.unit_id, ok=v.ok, problem=v.problem,
                         short=(v.short or None) if not v.ok else None)
            if (v := got.get(it.unit_id)) else ShortVerdict(unit_id=it.unit_id, ok=True)
            for it in req.items
        ]
    )  # fmt: skip


def boundary_windows(n: int, core: int, context: int) -> list[tuple[int, int, int, int]]:
    """(lo, a, b, hi): decide for words a..b-1, show lo..hi-1 (context on both sides)."""
    out = []
    for a in range(0, n, core):
        b = min(n, a + core)
        out.append((max(0, a - context), a, b, min(n, b + context)))
    return out


def boundaries_prompt(req: BoundaryReq, lo: int, a: int, b: int, hi: int) -> str:
    def tok(i: int) -> str:
        p = req.pauses_ms[i] if i < len(req.pauses_ms) else 0
        pause = f" <pause {p / 1000:.1f} s>" if p >= 500 else ""
        return f"{req.words[i].strip()}{{{i}}}{pause}"

    def run(i: int, j: int) -> str:
        return " ".join(tok(k) for k in range(i, j))

    parts = [f"Language: {req.lang}"]
    if lo < a:
        parts.append("Context before:\n" + run(lo, a))
    parts.append("[DECIDE]\n" + run(a, b) + "\n[/DECIDE]")
    if b < hi:
        parts.append("Context after:\n" + run(b, hi))
    return "\n\n".join(parts)


def _voice_label(speaker: str) -> str:
    """Diarizer speakers S1, S2... are shown as voices V1, V2... (the answer's ids are P1...)."""
    return "V" + speaker[1:] if speaker[:1] == "S" else speaker


def _speaker_row(req: SpeakersReq, i: int) -> str:
    ln = req.lines[i]
    mark = "" if ln.captioned else "~ "
    said = f" = {req.given[i]}" if req.given and req.given[i] else ""
    return f"{i} [{_clock(ln.start_ms)}] {_voice_label(ln.voice)}{said}: {mark}{ln.text}"


def _voices_part(req: SpeakersReq) -> str:
    voices = [
        f"- {_voice_label(v.speaker)}: sounds {v.gender} (confidence {v.gender_conf:.2f}), "
        f"age band {v.age_band}"
        for v in req.voices
    ]
    return "Voices (audio model, weak evidence):\n" + "\n".join(voices or ["- no gender hints"])


def speakers_prompt(
    req: SpeakersReq, known: list[Character], lo: int, a: int, b: int, hi: int
) -> str:
    def row(i: int) -> str:
        return _speaker_row(req, i)

    chars = [f"- {c.id}: {c.who} ({c.gender}, {c.kind})" for c in known]
    nl = "\n"
    parts = [
        f"Language: {req.lang}",
        _voices_part(req),
        "Known characters (keep these ids):" + nl + nl.join(chars or ["- none yet"]),
    ]
    if req.given:
        parts.append(
            "A line shown with '= <id>' is already attributed to that character (read from "
            "the subtitles); keep it. What matters are the lines without one."
        )
    if lo < a:
        parts.append("Context before:" + nl + nl.join(row(i) for i in range(lo, a)))
    parts.append("[DECIDE]" + nl + nl.join(row(i) for i in range(a, b)) + nl + "[/DECIDE]")
    if b < hi:
        parts.append("Context after:" + nl + nl.join(row(i) for i in range(b, hi)))
    return (nl + nl).join(parts)


def speakers_cast_prompt(req: SpeakersReq) -> str:
    """The whole script, for the list of the people who speak in it (parallel windows)."""
    nl = "\n"
    rows = nl.join(_speaker_row(req, i) for i in range(len(req.lines)))
    parts = [f"Language: {req.lang}", _voices_part(req), "[SCRIPT]" + nl + rows + nl + "[/SCRIPT]"]
    return (nl + nl).join(parts)


def _name_key(who: str) -> str:
    """A character's name for matching: case, punctuation and a leading article aside."""
    words = re.sub(r"[^\w\s]", " ", who.casefold()).split()
    if words[:1] in (["the"], ["a"], ["an"]):
        words = words[1:]
    return " ".join(words)


def _same_gender(g1: str, g2: str) -> bool:
    return g1 == g2 or "unknown" in (g1, g2)


def name_new_characters(outs: list[LLMSpeakers], cast: list[Character]) -> list[LLMSpeakers]:
    """Windows read at the same time, each from the same cast, give the people the cast missed
    ids of their own, and those clash (two windows' P7 may be two people). Each new character
    takes the id of the cast member or earlier window's new character with the same name
    (`_name_key`) and no conflicting gender, else a free id of its own (P<n>); an id a window
    gives lines to without naming it gets a free id too. Returns the answers with those ids,
    in window order."""
    ids_in_cast = {c.id for c in cast}
    taken = set(ids_in_cast)
    numbers = itertools.count(1)
    named: dict[str, list[str]] = {}  # name key -> ids with that name
    gender = {c.id: c.gender for c in cast}

    def fresh() -> str:
        new = next(f"P{k}" for k in numbers if f"P{k}" not in taken)
        taken.add(new)
        return new

    def file_under(key: str, cid: str) -> None:
        if key not in ("", "unnamed"):  # placeholders name nobody
            named.setdefault(key, []).append(cid)

    for c in cast:
        file_under(_name_key(c.who), c.id)
    renamed = []
    for out in outs:
        ids: dict[str, str] = {}
        for c in out.characters:
            if c.id in ids_in_cast or c.id in ids:
                continue  # the cast keeps its ids; a window naming one id twice: the first
            key = _name_key(c.who)
            fits = [i for i in named.get(key, []) if _same_gender(c.gender, gender[i])]
            if fits:
                ids[c.id] = fits[0]
                if gender[fits[0]] == "unknown":
                    gender[fits[0]] = c.gender
            else:
                ids[c.id] = fresh()
                gender[ids[c.id]] = c.gender
                file_under(key, ids[c.id])
        for x in out.lines:
            if x.speaker not in ids_in_cast and x.speaker not in ids:
                ids[x.speaker] = fresh()
        renamed.append(
            LLMSpeakers(
                characters=[
                    c.model_copy(update={"id": ids.get(c.id, c.id)}) for c in out.characters
                ],
                lines=[
                    x.model_copy(update={"speaker": ids.get(x.speaker, x.speaker)})
                    for x in out.lines
                ],
            )
        )
    return renamed


def merge_speakers(
    out: LLMSpeakers, req: SpeakersReq, known: list[Character], a: int, b: int,
    who: list[str | None], sure: list[bool],
) -> list[Character]:  # fmt: skip
    """Write one window's answer into `who`/`sure` (lines a..b-1); returns the characters.
    A line the answer left out takes the speaker of the line before it on the same voice."""
    chars = {c.id: c for c in known}
    for c in out.characters:
        if c.id not in chars:
            chars[c.id] = Character(id=c.id, who=c.who, gender=c.gender, kind=c.kind)
    got = {x.line: x for x in out.lines if a <= x.line < b}
    missing = [i for i in range(a, b) if i not in got]
    if len(missing) > max(2, 0.1 * (b - a)):
        raise ProviderError(
            f"speakers: {len(missing)} of {b - a} lines left out", kind="bad_output", retryable=True
        )
    for i in range(a, b):
        x = got.get(i)
        if x is not None:
            if x.speaker not in chars:
                chars[x.speaker] = Character(id=x.speaker, who="unnamed")
            who[i], sure[i] = x.speaker, x.sure
            continue
        voice = req.lines[i].voice
        prev = next((who[j] for j in range(i - 1, -1, -1)
                     if who[j] and req.lines[j].voice == voice), None)  # fmt: skip
        who[i], sure[i] = prev, False
    return list(chars.values())


# ---------------------------------------------------------------- conversions


def to_context_sheet(out: LLMContext, tgt: str) -> ContextSheet:
    return ContextSheet(
        summary=out.summary,
        glossary=[GlossaryEntry(source=g.source, target=g.target) for g in out.glossary],
        cast=CastSheet(
            speakers=[
                CastSpeaker(
                    id=s.id,
                    name=s.name,
                    gender=s.gender,
                    conf=s.gender_confidence,
                    age_band=s.age_band,
                    role=s.role,
                    style=s.style,
                    evidence=s.evidence,
                    characters=max(1, s.characters),
                )
                for s in out.speakers
            ],
            relations=[
                Relation(
                    speaker=r.speaker,
                    listener=r.listener,
                    relation=r.relation,
                    formality=r.formality,
                    since_ms=r.since_ms,
                    conf=r.confidence,
                    evidence=r.evidence,
                    address={tgt: AddressTerms(self_term=r.self_term, other_term=r.other_term)},
                )
                for r in out.relations
            ],
            audience=Audience(
                formality=out.audience.formality,
                address={tgt: out.audience.address_term} if out.audience.address_term else {},
            ),
            mentioned=[Mentioned(name=m.name, gender=m.gender, note=m.note) for m in out.mentioned],
        ),
        flags=out.needs_confirmation,
    )


def to_batch(out: LLMTranslation, req: TranslateReq) -> TranslationBatch:
    wanted = {u.id for u in req.units}
    items = [
        Translation(
            unit_id=ln.unit_id,
            short=ln.short,
            target=ln.target,
            long=ln.long,
            listener=ln.listener,
            self_term=ln.self_term,
            other_term=ln.other_term,
            note=ln.note,
        )
        for ln in out.lines
        if ln.unit_id in wanted
    ]
    # A wordless line (a cry kept in the original audio) may come back empty: it keeps its
    # source text, never voiced.
    source = {u.id: u.text for u in req.units}
    returned = {t.unit_id for t in items}
    for uid in req.wordless:
        if uid in wanted and uid not in returned:
            items.append(Translation(unit_id=uid, short="", target="", long=""))
    items = [
        t if t.target.strip() or t.unit_id not in req.wordless
        else t.model_copy(update={"short": source[t.unit_id], "target": source[t.unit_id],
                                  "long": source[t.unit_id], "note": "kept in the original audio"})
        for t in items
    ]  # fmt: skip
    # Every line must come back, translated: a missing or empty line would otherwise be voiced
    # in the source language. Some lines translated: they are kept and the core asks for the
    # missing ones alone (M19: the drama's window with one line the translator kept leaving
    # empty was asked again whole, then in halves, ~100 s of the critical path). None
    # translated: retryable, the core asks again (the answer varies).
    got = {t.unit_id for t in items if t.target.strip()}
    missing = sorted(wanted - got)
    if missing and not got:
        raise ProviderError(
            f"translation incomplete: {len(missing)} of {len(wanted)} lines missing or empty "
            f"({', '.join(missing[:5])})",
            kind="bad_output",
            retryable=True,
        )
    return TranslationBatch(items=[t for t in items if t.unit_id in got], missing=missing)


# ---------------------------------------------------------------- the provider

Runner = Callable[[list[str], str, dict[str, str], float], subprocess.CompletedProcess]

# prompt_files entry of the cast read before parallel windows (in the call key only when on)
SPEAKERS_CAST_PROMPT = "text.speakers+parallel_windows_speakers"

_USAGE = re.compile(r"usage limit|limit reached|rate.?limit|\b429\b|quota|overloaded", re.I)
_AUTH = re.compile(r"not logged in|please run /login|invalid api key|authentication|401", re.I)


def default_runner(cmd: list[str], stdin: str, env: dict[str, str], timeout: float):
    return subprocess.run(
        cmd,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )


INSTALL_WAIT_S = 300


def _installed_claude() -> str | None:
    """On a pod the CLI installs in the background while dubd starts (pod/bootstrap.sh): wait
    while its marker file exists, then look again."""
    marker = os.environ.get("DUB_CLAUDE_INSTALLING")
    if not marker:
        return None
    deadline = time.monotonic() + INSTALL_WAIT_S
    while os.path.exists(marker) and time.monotonic() < deadline:
        time.sleep(1)
    return shutil.which("claude", path=os.pathsep.join(
        [os.path.expanduser("~/.local/bin"), os.environ.get("PATH", "")]))  # fmt: skip


class ClaudeCLI:
    runner: Runner = staticmethod(default_runner)

    def __init__(self, manifest: ProviderManifest):
        self.manifest = manifest
        self._warned = False

    # -- public entry point
    def run(self, op: str, req: BaseModel, ctx: RunCtx) -> BaseModel:
        system = (ctx.prompts_dir / self.manifest.prompt_files[op]).read_text(encoding="utf-8")
        if getattr(req, "style", ""):  # the language pair's style guides and lessons
            system = system.rstrip() + "\n\n" + req.style
        if op == "mt.context":
            out = self.invoke(system, context_prompt(req), LLMContext, ctx)
            return to_context_sheet(out, req.tgt_lang)
        if op == "mt.translate":
            out = self.invoke(system, translate_prompt(req), LLMTranslation, ctx)
            return to_batch(out, req)
        if op == "mt.rewrite":
            out = self.invoke(system, rewrite_prompt(req), LLMRewrite, ctx)
            return RewriteRes(text=out.text)
        if op == "mt.check_short":
            out = self.invoke(system, short_check_prompt(req), LLMShortCheck, ctx)
            return to_short_check(out, req)
        if op == "text.boundaries":
            return self.boundaries(system, req, ctx)
        if op == "text.speakers":
            return self.speakers(system, req, ctx)
        raise ProviderError(f"claude_cli does not implement {op}", kind="unsupported")

    def boundaries(self, system: str, req: BoundaryReq, ctx: RunCtx) -> Boundaries:
        """Sentence ends chosen by the LLM, as boundary probabilities (0.95 / 0.05). Long
        transcripts go in windows (core words decided, context shown), several at a time."""
        from concurrent.futures import ThreadPoolExecutor

        n = len(req.words)
        if n == 0:
            return Boundaries(probs=[])
        p = ctx.params
        wins = boundary_windows(n, int(p.get("window_words", 400)), int(p.get("context_words", 40)))

        def one(w: tuple[int, int, int, int]) -> list[int]:
            lo, a, b, hi = w
            out = self.invoke(system, boundaries_prompt(req, lo, a, b, hi), LLMBoundaries, ctx)
            return [i for i in out.ends if a <= i < b]

        with ThreadPoolExecutor(max_workers=int(p.get("parallel_windows", 4))) as pool:
            ends = {i for found in pool.map(one, wins) for i in found}
        ends.add(n - 1)
        return Boundaries(probs=[0.95 if i in ends else 0.05 for i in range(n)])

    def speakers(self, system: str, req: SpeakersReq, ctx: RunCtx) -> Attribution:
        """Who says each line. Windows go one after the other: each one sees the characters
        the previous ones named, so a person keeps one id over the whole video. With
        `parallel_windows_speakers` the cast of the whole script is read first and the windows
        all start from it at the same time (`speakers_at_once`)."""
        if req.given:
            return self.speakers_fill(system, req, ctx)
        n = len(req.lines)
        p = ctx.params
        who: list[str | None] = [None] * n
        sure = [False] * n
        known: list[Character] = []
        wins = boundary_windows(n, int(p.get("window_lines", 300)), int(p.get("context_lines", 15)))
        if (p.get("parallel_windows_speakers") or req.cast_first) and len(wins) > 1:
            if req.cast_window:  # smaller windows, all at once: each answers sooner (M19)
                wins = boundary_windows(n, req.cast_window, int(p.get("context_lines", 15)))
            known = self.speakers_at_once(system, req, wins, ctx, who, sure)
        else:
            for lo, a, b, hi in wins:
                prompt = speakers_prompt(req, known, lo, a, b, hi)
                out = self.invoke(system, prompt, LLMSpeakers, ctx)
                known = merge_speakers(out, req, known, a, b, who, sure)
        first = next((w for w in who if w), known[0].id if known else "P1")
        if not known:
            known = [Character(id=first, who="unnamed")]
        filled = [w or first for w in who]
        return Attribution(characters=known, speaker=filled, sure=sure)

    def speakers_fill(self, system: str, req: SpeakersReq, ctx: RunCtx) -> Attribution:
        """Only the lines `req.given` leaves undecided (M19: the speech no subtitle holds, the
        rest read from the subtitles before the transcript). Undecided lines close together
        share a window; each window shows `context_lines` around them with their speakers;
        all windows at once, from `req.known`. A line already given keeps its speaker."""
        from concurrent.futures import ThreadPoolExecutor

        n = len(req.lines)
        ctx_n = int(ctx.params.get("context_lines", 15))
        todo = [i for i, g in enumerate(req.given) if not g]
        runs: list[list[int]] = []
        for i in todo:
            if runs and i - runs[-1][-1] <= 2 * ctx_n:
                runs[-1].append(i)
            else:
                runs.append([i])
        wins = [(max(0, r[0] - ctx_n), r[0], r[-1] + 1, min(n, r[-1] + 1 + ctx_n)) for r in runs]
        known = list(req.known)

        def one(w: tuple[int, int, int, int]) -> LLMSpeakers:
            lo, a, b, hi = w
            return self.invoke(system, speakers_prompt(req, known, lo, a, b, hi), LLMSpeakers, ctx)

        who: list[str | None] = [g or None for g in req.given]
        sure = [bool(g) for g in req.given]
        if wins:
            workers = max(1, min(self.manifest.limits.max_concurrency, len(wins)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outs = list(pool.map(one, wins))
            for (_lo, a, b, _hi), out in zip(wins, name_new_characters(outs, known), strict=True):
                w_who: list[str | None] = [None] * n
                w_sure = [False] * n
                known = merge_speakers(out, req, known, a, b, w_who, w_sure)
                for i in range(a, b):
                    if not req.given[i] and w_who[i]:
                        who[i], sure[i] = w_who[i], w_sure[i]
        first = next((x for x in who if x), known[0].id if known else "P1")
        return Attribution(characters=known or [Character(id=first, who="unnamed")],
                           speaker=[x or first for x in who], sure=sure)  # fmt: skip

    def speakers_at_once(
        self, system: str, req: SpeakersReq, wins: list[tuple[int, int, int, int]], ctx: RunCtx,
        who: list[str | None], sure: list[bool],
    ) -> list[Character]:  # fmt: skip
        """One call names the people of the whole script (a short answer); then every window
        decides its lines from that cast, at the same time. The characters a window adds get
        ids by name across the windows (`name_new_characters`), and the answers are written in
        window order as one after the other would. Returns the characters."""
        from concurrent.futures import ThreadPoolExecutor

        prompt_file = self.manifest.prompt_files[SPEAKERS_CAST_PROMPT]
        cast_system = (ctx.prompts_dir / prompt_file).read_text(encoding="utf-8")
        got = self.invoke(cast_system, speakers_cast_prompt(req), LLMCast, ctx)
        cast: dict[str, Character] = {}
        for c in got.characters:
            cast.setdefault(c.id, Character(id=c.id, who=c.who, gender=c.gender, kind=c.kind))
        known = list(cast.values())

        def one(w: tuple[int, int, int, int]) -> LLMSpeakers:
            lo, a, b, hi = w
            return self.invoke(system, speakers_prompt(req, known, lo, a, b, hi), LLMSpeakers, ctx)

        workers = max(1, min(self.manifest.limits.max_concurrency, len(wins)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outs = list(pool.map(one, wins))
        for (_lo, a, b, _hi), out in zip(wins, name_new_characters(outs, known), strict=True):
            known = merge_speakers(out, req, known, a, b, who, sure)
        return known

    # -- one CLI call
    def build_cmd(self, system: str, schema: dict[str, Any], params: dict[str, Any]) -> list[str]:
        exe = shutil.which("claude") or _installed_claude() or "claude"
        return [
            exe,
            "-p",
            "--model",
            str(params.get("model", "sonnet")),
            "--max-turns",
            str(params.get("max_turns", 2)),
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--system-prompt",
            system,
            "--json-schema",
            json.dumps(schema, separators=(",", ":")),
        ]

    def child_env(self, ctx: RunCtx) -> dict[str, str]:
        env = dict(os.environ)
        if env.pop("ANTHROPIC_API_KEY", None) and not self._warned:
            ctx.log("[claude_cli] ignoring ANTHROPIC_API_KEY so the subscription is used")
            self._warned = True
        return env

    def invoke(self, system: str, prompt: str, schema_model: type[BaseModel], ctx: RunCtx):
        cmd = self.build_cmd(system, inline_schema(schema_model), ctx.params)
        timeout = float(ctx.params.get("timeout_s", 600))
        try:
            p = type(self).runner(cmd, prompt, self.child_env(ctx), timeout)
        except subprocess.TimeoutExpired as e:
            raise ProviderError(
                f"claude timed out after {timeout:.0f}s", kind="timeout", retryable=True
            ) from e
        except FileNotFoundError as e:
            raise ProviderError("the 'claude' CLI is not installed", kind="unsupported") from e

        text = (p.stdout or "") + "\n" + (p.stderr or "")
        data: dict[str, Any] = {}
        try:
            data = json.loads(p.stdout) if p.stdout.strip() else {}
        except json.JSONDecodeError:
            data = {}
        if p.returncode != 0 or data.get("is_error") or data.get("subtype", "success") != "success":
            detail = str(data.get("result") or text).strip()[-800:]
            if _USAGE.search(detail):
                raise ProviderError(f"usage limit: {detail}", kind="usage_limit", retryable=True)
            if _AUTH.search(detail):
                raise ProviderError(
                    f"not logged in ({detail}). Run `claude` once to log in, or on a pod set "
                    "CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`.",
                    kind="auth",
                )
            raise ProviderError(f"claude failed (exit {p.returncode}): {detail}", kind="crash")

        raw = data.get("structured_output")
        if raw is None and isinstance(data.get("result"), str):
            try:
                raw = json.loads(data["result"])
            except json.JSONDecodeError:
                raw = None
        if raw is None:
            raise ProviderError(
                "claude returned no structured output", kind="bad_output", retryable=True
            )
        try:
            return schema_model.model_validate(raw)
        except ValidationError as e:
            raise ProviderError(
                f"structured output failed validation: {e}", kind="bad_output", retryable=True
            ) from e
