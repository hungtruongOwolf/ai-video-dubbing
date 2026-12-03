"""Read subtitles burned into the picture (laptop side; the video never leaves the laptop).

1. Find the subtitle band: full OCR (detection + recognition) on 12 frames spread over the
   video, bottom 40% of the picture. Text in the same band on at least 40% of them means
   burned-in subtitles; the band is the union of those boxes plus a margin.
2. Crop the band at 4 frames per second (ffmpeg) and cut it into events where the picture
   of the band changes (mean absolute difference of a 200 x 20 grey thumbnail > 6).
3. Recognition only (no detection) on up to 3 frames of each event; the surest reading wins.
   Each frame is first cut to the columns that hold letters (sharp horizontal edges): fed the
   whole band, recognition drops most of a short line ("没兴趣" read as "兴", "谁说的" as
   "的"; 5 of 12 test frames right); cut to the text it reads 16 of 16 right, at the same
   speed (detection reads them right too, but takes ~1 s a frame instead of ~50 ms).
   Consecutive events with the same text become one cue.

Speed on a laptop CPU: ~10 s for a 5-minute video (full OCR of every frame took 964 s).
Needs the `ocr` dependency group (RapidOCR, ONNX Runtime; Apache-2.0, PaddleOCR models). Its
default model reads Chinese and Latin letters, so it is used for Chinese sources.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from dub.contracts.v1 import HardsubCue
from dub.ops.media import probe, run_ffmpeg

FPS = 4.0
SAMPLES = 12
BAND_TOP = 0.6  # look for subtitles in the bottom 40% of the picture
MIN_SHARE = 0.4  # of the sampled frames must show text in the band
# A text read the same in this many sampled frames stays on screen (a channel name, a logo):
# the samples are 1/12 of the video apart, and a subtitle line lasts a few seconds (<= 4.5 s
# on every subtitled video read so far). Such text marks no band and is cut out of the cues
# (2026-12-03: a channel name beside the subtitles was taken for the band, and the 97 real
# lines of the short drama were lost).
STATIC_FRAMES = 3
CHANGE = 6.0  # grey-level difference of the band thumbnail that starts a new event
MIN_SCORE = 0.6
EDGE = 60  # grey-level jump between neighbouring pixels that counts as a letter edge
EDGE_COLS = 2  # edges a column needs to hold text
_KEEP = re.compile(r"[\w　-〿＀-￯，。！？、；：“”‘’（）]")


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _video_size(video: Path) -> tuple[int, int, float] | None:
    info = probe(video)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        return None
    return int(v["width"]), int(v["height"]), float(info.get("format", {}).get("duration", 0))


def find_band(video: Path, ocr=None) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the burned-in subtitle band, or None."""
    return find_band_and_static(video, ocr)[0]


def static_texts(frames: list[list[str]]) -> set[str]:
    """Texts read the same in STATIC_FRAMES sampled frames or more: they stay on screen."""
    seen: dict[str, int] = {}
    for texts in frames:
        for t in set(texts):
            seen[t] = seen.get(t, 0) + 1
    return {t for t, n in seen.items() if n >= STATIC_FRAMES}


def _is_static(text: str, static: set[str]) -> bool:
    return any(text in s for s in static)


def find_band_and_static(
    video: Path, ocr=None
) -> tuple[tuple[int, int, int, int] | None, set[str]]:
    """The subtitle band (x, y, w, h) or None, and the texts that stay on screen."""
    size = _video_size(video)
    if not size or size[2] <= 0:
        return None, set()
    width, height, dur = size
    ocr = ocr or _engine()
    top0 = int(height * BAND_TOP)
    found: list[list[tuple[tuple[float, float, float, float], str]]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(SAMPLES):
            t = dur * (i + 0.5) / SAMPLES
            img = Path(tmp) / f"s{i}.png"
            run_ffmpeg(["-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                        "-vf", f"crop={width}:{height - top0}:0:{top0}", str(img)])  # fmt: skip
            res, _ = ocr(str(img))
            frame = []
            for box, text, score in res or []:
                if float(score) >= 0.8 and len(_clean(text)) >= 2:
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    frame.append(((min(xs), min(ys) + top0, max(xs), max(ys) + top0), _clean(text)))
            found.append(frame)
    static = static_texts([[t for _, t in frame] for frame in found])
    frames = [[b for b, t in frame if not _is_static(t, static)] for frame in found]
    boxes = [b for frame in frames for b in frame]
    hits = sum(1 for frame in frames if frame)
    if hits < MIN_SHARE * SAMPLES or not boxes:
        return None, static
    # Subtitles sit at the same height in every frame; text in the scene (signs, a logo)
    # does not. Keep the boxes around the median line.
    mid = float(np.median([(b[1] + b[3]) / 2 for b in boxes]))
    tall = float(np.median([b[3] - b[1] for b in boxes]))
    line = [b for b in boxes if abs((b[1] + b[3]) / 2 - mid) <= 0.75 * tall]
    if len(line) < MIN_SHARE * SAMPLES:
        return None, static
    y0 = int(max(0, min(b[1] for b in line) - 10))
    y1 = int(min(height, max(b[3] for b in line) + 10))
    # a longer line than the sampled ones must fit: at least the middle 80% of the picture
    x0 = int(max(0, min(min(b[0] for b in line) - 60, width * 0.1)))
    x1 = int(min(width, max(max(b[2] for b in line) + 60, width * 0.9)))
    return (x0, y0, max(16, x1 - x0) // 2 * 2, max(16, y1 - y0) // 2 * 2), static


def without_static(cues: list[HardsubCue], static: set[str]) -> list[HardsubCue]:
    """The cues with the texts that stay on screen cut out (a channel name inside the band)."""
    out = []
    for c in cues:
        text = c.text
        for s in sorted(static, key=len, reverse=True):
            text = text.replace(s, "")
        if any(ch.isalnum() for ch in text) and not (text.isascii() and len(text) < 2):
            out.append(c if text == c.text else c.model_copy(update={"text": text}))
    return out


def _clean(text: str) -> str:
    return "".join(_KEEP.findall(text.replace("#", "")))


def _same(a: str, b: str) -> bool:
    """Same words, whatever the punctuation."""
    return [c for c in a if c.isalnum()] == [c for c in b if c.isalnum()]


def text_crop(img):
    """The part of a band picture that holds its text: the columns with letter edges, plus
    half the band height on each side. The whole picture when no column has any."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    cols = (np.abs(np.diff(g, axis=1)) > EDGE).sum(axis=0)
    on = np.flatnonzero(cols >= EDGE_COLS)
    if on.size == 0:
        return img
    pad = img.height // 2
    return img.crop(
        (max(0, int(on[0]) - pad), 0, min(img.width, int(on[-1]) + 1 + pad), img.height)
    )


def read_cues(video: Path, band: tuple[int, int, int, int], ocr=None) -> list[HardsubCue]:
    from PIL import Image

    ocr = ocr or _engine()
    x, y, w, h = band
    tmp = Path(tempfile.mkdtemp(prefix="dub-hardsubs-"))
    try:
        run_ffmpeg(["-i", str(video), "-vf", f"fps={FPS},crop={w}:{h}:{x}:{y}", "-q:v", "3",
                    str(tmp / "f%06d.jpg")])  # fmt: skip
        files = sorted(tmp.glob("f*.jpg"))
        thumbs = [np.asarray(Image.open(f).convert("L").resize((200, 20)), dtype=np.float32)
                  for f in files]  # fmt: skip
        events, start = [], 0
        for i in range(1, len(files) + 1):
            if i == len(files) or np.abs(thumbs[i] - thumbs[i - 1]).mean() > CHANGE:
                events.append((start, i))
                start = i
        cues: list[HardsubCue] = []
        for a, b in events:
            picks = sorted({a + (b - a) // 4, (a + b - 1) // 2, b - 1 - (b - a) // 4})
            best = ("", 0.0)
            for k in picks:
                with Image.open(files[k]) as img:
                    res, _ = ocr(text_crop(img), use_det=False, use_cls=False, use_rec=True)
                if res and float(res[0][1]) > best[1]:
                    best = (_clean(res[0][0]), float(res[0][1]))
            text, score = best
            # a lone Latin letter is a speck of the picture read as text
            if (
                score < MIN_SCORE
                or not any(ch.isalnum() for ch in text)
                or (text.isascii() and len(text) < 2)
            ):
                continue
            s_ms, e_ms = round(a * 1000 / FPS), round(b * 1000 / FPS)
            if cues and _same(cues[-1].text, text) and s_ms - cues[-1].end_ms <= 300:
                # one cue read twice (a comma seen in one frame only): keep the surer reading
                keep = text if score > cues[-1].conf else cues[-1].text
                cues[-1] = cues[-1].model_copy(
                    update={
                        "end_ms": e_ms,
                        "text": keep,
                        "conf": max(cues[-1].conf, round(score, 3)),
                    }
                )
            else:
                cues.append(HardsubCue(start_ms=s_ms, end_ms=e_ms, text=text, conf=round(score, 3)))
        return cues
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def burned_subtitles(video: Path, log=print) -> list[HardsubCue]:
    """The burned-in subtitles of a video, or [] (no band found, or OCR not installed)."""
    if not available():
        log("[laptop] burned-in subtitles not read: install the `ocr` dependency group")
        return []
    ocr = _engine()
    band, static = find_band_and_static(video, ocr)
    if static:
        log(f"[laptop] text that stays on screen, not subtitles: {sorted(static)}")
    if band is None:
        return []
    cues = without_static(read_cues(video, band, ocr), static)
    log(f"[laptop] burned-in subtitles: {len(cues)} cues read in the band {band}")
    return cues
