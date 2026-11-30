"""How the target language is spoken, and what a reviewer corrected (translation lessons).

Three texts are appended to the system prompt of the translator and of the rewriter:
- `configs/prompts/style/<tgt>.md`: how dialogue is spoken in the target language (particles,
  forms of address, repetition, register by genre), whatever the source language;
- `configs/prompts/style/<src>-<tgt>.md`: the traps of this source language for this target
  (zh -> vi: 了 is not always "rồi", an imperative needs a particle);
- `configs/lessons/<src>-<tgt>.jsonl`: lines of earlier videos a native reviewer corrected,
  each with the rejected wording, the correction and, when given, the reason.

The text travels in the request (`TranslateReq.style`, `RewriteReq.style`), so a new lesson or
an edited guide changes the call keys: the next run translates the video again.

A lesson comes from the reviewer in two ways: a correction said in chat and recorded with
`dub lessons add`, or a line fixed on the review page (`dub lessons harvest JOB_DIR`).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from dub.contracts.v1 import Lesson

LESSONS_INTRO = (
    "Lines of earlier videos that a native reviewer corrected: the source line, the wording "
    "the reviewer rejected, the correction and, when given, why. Learn the reason and apply it "
    "to every line where it holds. Never copy a correction into a line that does not say the "
    "same thing."
)


def pair(src: str, tgt: str) -> str:
    return f"{base(src)}-{base(tgt)}"


def base(lang: str) -> str:
    return lang.split("-")[0].lower()


def lessons_path(root: Path, src: str, tgt: str) -> Path:
    return Path(root) / "lessons" / f"{pair(src, tgt)}.jsonl"


def load_lessons(root: Path, src: str, tgt: str) -> list[Lesson]:
    p = lessons_path(root, src, tgt)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            out.append(Lesson.model_validate_json(line))
    return out


def add_lesson(root: Path, src: str, tgt: str, lesson: Lesson) -> bool:
    """Append a lesson; False when the same correction of the same source line is there."""
    have = load_lessons(root, src, tgt)
    if any(x.src == lesson.src and x.good == lesson.good for x in have):
        return False
    if not lesson.added:
        lesson = lesson.model_copy(update={"added": time.strftime("%Y-%m-%d")})
    p = lessons_path(root, src, tgt)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(lesson.model_dump(exclude_none=True), ensure_ascii=False) + "\n")
    return True


def _grams(text: str) -> set[str]:
    t = re.sub(r"\s+", "", text.lower())
    return {t[i : i + 2] for i in range(len(t) - 1)} | set(t)


def pick(lessons: list[Lesson], window_text: str, cap: int) -> list[Lesson]:
    """All lessons when they fit under `cap`; else the ones whose source shares the most
    characters with the window (the most recent first on a tie)."""
    if len(lessons) <= cap:
        return lessons
    g = _grams(window_text)
    ranked = sorted(range(len(lessons)), key=lambda i: (-len(_grams(lessons[i].src) & g), -i))
    keep = sorted(ranked[:cap])
    return [lessons[i] for i in keep]


def render_lesson(x: Lesson) -> str:
    lines = [f"- {x.src}" + (f" ({x.scene})" if x.scene else ""), f"  rejected: {x.bad}",
             f"  better: {x.good}"]  # fmt: skip
    if x.why:
        lines.append(f"  why: {x.why}")
    return "\n".join(lines)


def compose(root: Path, src: str, tgt: str, window_text: str = "", max_lessons: int = 60) -> str:
    """The style guides and the lessons for this language pair, as one text ("" if none)."""
    parts = []
    sd = Path(root) / "prompts" / "style"
    for name, title in (
        (base(tgt), "How this target language is spoken"),
        (pair(src, tgt), "Traps of this source language for this target language"),
    ):
        p = sd / f"{name}.md"
        if p.exists():
            parts.append(f"# {title}\n\n{p.read_text(encoding='utf-8').strip()}")
    lessons = pick(load_lessons(root, src, tgt), window_text, max_lessons)
    if lessons:
        parts.append(
            "# Corrections by the reviewer\n\n"
            + LESSONS_INTRO
            + "\n\n"
            + "\n".join(render_lesson(x) for x in lessons)
        )
    return "\n\n".join(parts)


def harvest(job_dir: Path, edits: list, video: str = "") -> list[Lesson]:
    """Lessons from the lines a reviewer re-wrote on the review page: the unit's source line,
    the wording the dub voiced and the reviewer's text (no reason: add one with `why`)."""
    rows = json.loads((Path(job_dir) / "units.json").read_text(encoding="utf-8"))
    by = {r["unit"]["id"]: r for r in rows}
    out = []
    for e in edits:
        if e.field != "text" or not isinstance(e.value, str) or e.unit_id not in by:
            continue
        r = by[e.unit_id]
        tr = r.get("translation") or {}
        # the machine's wording: the variant the dub voiced before the edit (a job rendered
        # after it voices the edit itself), else the full one
        variant = (r.get("placement") or {}).get("variant")
        machine = tr.get(variant) if variant in ("short", "target", "long") else tr.get("target")
        if not machine or machine.strip() == e.value.strip():
            continue
        out.append(
            Lesson(src=r["unit"]["text"], bad=machine, good=e.value.strip(),
                   video=video or None, unit_id=e.unit_id, by="review page")
        )  # fmt: skip
    return out
