# /// script
# requires-python = ">=3.11"
# dependencies = ["mediapipe==1.2.3", "numpy"]
# ///
"""Which dubbed lines have a speaking mouth on screen? (2026-12-02, M18; laptop side)

M14 left open "lines on screen or off it": where nobody sees the speaker's mouth, a line may
run longer (slower, fuller pauses). This measures how many lines that is on a video, from the
picture only:

1. ffmpeg decodes the video at --fps (640 px wide).
2. MediaPipe's face landmarker (Apache-2.0, float16 model, 3.6 MB) finds up to 4 faces per
   frame with their blendshapes; a mouth's opening is `jawOpen`.
3. Per line (the job's placements): faces are tracked across its frames by their centres; a
   track present in at least half of them, at least --min-face of the picture's height, whose
   jawOpen moves (standard deviation) as much as a speaking mouth does, is a speaking mouth.
   The threshold is the 90th percentile of the same measure in stretches with no speech at
   all (the actors' faces at rest, listening, or no one in the picture).

Run on the laptop (its own environment; the video never leaves it), from a directory whose
path is ASCII (MediaPipe stops on "Kiếm tiền"):
    uv run --isolated --no-project --with mediapipe==1.2.3 python REPO/experiments/on_screen.py \
        --video "VIDEO" --job dub-workspace/jobs/<job> --out results/on_screen.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "dub-workspace" / "models" / "face_landmarker.task"


def frames(video: Path, fps: float, width: int):
    """(time in ms, RGB frame) at `fps`, `width` pixels wide."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")  # fmt: skip
    w0, h0 = int(probe[0]), int(probe[1])
    h = round(h0 * width / w0 / 2) * 2
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={fps},scale={width}:{h}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    n = width * h * 3
    i = 0
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield round(i * 1000 / fps), np.frombuffer(buf, np.uint8).reshape(h, width, 3)
        i += 1
    p.wait()


def faces_per_frame(video: Path, fps: float, width: int) -> list[tuple[int, list[dict]]]:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )

    opts = FaceLandmarkerOptions(
        # from memory: MediaPipe stops on a path or a working directory with non-ASCII
        # characters ("Kiếm tiền"), so it also runs from an ASCII directory
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=RunningMode.VIDEO, num_faces=4, output_face_blendshapes=True,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
    )  # fmt: skip
    out = []
    with FaceLandmarker.create_from_options(opts) as lm:
        for t, rgb in frames(video, fps, width):
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t)
            fs = []
            for pts, bs in zip(res.face_landmarks, res.face_blendshapes, strict=True):
                ys = [p.y for p in pts]
                xs = [p.x for p in pts]
                jaw = next((b.score for b in bs if b.category_name == "jawOpen"), 0.0)
                fs.append({"cx": (min(xs) + max(xs)) / 2, "cy": (min(ys) + max(ys)) / 2,
                           "h": max(ys) - min(ys), "jaw": round(jaw, 4)})  # fmt: skip
            out.append((t, fs))
            if len(out) % 1000 == 0:
                print(f"  {len(out)} frames", flush=True)
    return out


def tracks(fr: list[tuple[int, list[dict]]], max_jump: float = 0.12) -> list[list[dict]]:
    """Faces joined across frames by the nearest centre (greedy)."""
    done: list[list[dict]] = []
    live: list[list[dict]] = []
    for _t, fs in fr:
        nxt: list[list[dict]] = []
        free = list(fs)
        for tr in live:
            last = tr[-1]

            def dist(f, last=last):
                return abs(f["cx"] - last["cx"]) + abs(f["cy"] - last["cy"])

            best = min(free, default=None, key=dist)
            if best is not None and dist(best) < max_jump:
                tr.append(best)
                free.remove(best)
                nxt.append(tr)
            else:
                done.append(tr)
        nxt += [[f] for f in free]
        live = nxt
    return done + live


def mouth_motion(fr, a: int, b: int, min_face: float) -> float:
    """The most a mouth moves (std of jawOpen) among the faces seen through [a, b) ms."""
    inside = [(t, fs) for t, fs in fr if a <= t < b]
    if len(inside) < 3:
        return 0.0
    best = 0.0
    for tr in tracks(inside):
        if len(tr) >= max(3, len(inside) // 2) and st.median(f["h"] for f in tr) >= min_face:
            best = max(best, st.pstdev(f["jaw"] for f in tr))
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--min-face", type=float, default=0.12)
    ap.add_argument("--cache", type=Path, default=ROOT / "dub-workspace" / "on_screen_faces.json")
    ap.add_argument("--out", type=Path, default=Path("results/on_screen.json"))
    a = ap.parse_args()
    if a.cache.exists():
        fr = [tuple(x) for x in json.loads(a.cache.read_text())]
    else:
        fr = faces_per_frame(a.video, a.fps, a.width)
        a.cache.write_text(json.dumps(fr))
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    lines = [
        (u["unit"]["id"], u["unit"]["speaker"], u["unit"]["start_ms"], u["unit"]["end_ms"])
        for u in units
        if u.get("placement") and u["placement"]["variant"] != "original"
    ]
    # stretches with no speech: between lines, at least 1.2 s, in 1 s windows
    spans = sorted((u["unit"]["start_ms"], u["unit"]["end_ms"]) for u in units)
    rest = []
    for (_, e0), (s1, _) in zip(spans, spans[1:], strict=False):
        t = e0 + 100
        while t + 1000 <= s1 - 100:
            rest.append(mouth_motion(fr, t, t + 1000, a.min_face))
            t += 1000
    rest_faces = [r for r in rest if r > 0]
    thr = float(np.percentile(rest_faces, 90)) if rest_faces else 0.05
    rows = []
    for uid, spk, s, e in lines:
        m = mouth_motion(fr, s, e, a.min_face)
        rows.append({"unit": uid, "speaker": spk, "start_ms": s, "end_ms": e,
                     "motion": round(m, 4), "on_screen": m >= thr})  # fmt: skip
    on = sum(r["on_screen"] for r in rows)
    with_face = sum(1 for r in rows if r["motion"] > 0)
    summary = {
        "frames": len(fr), "lines": len(rows), "threshold": round(thr, 4),
        "rest_windows": len(rest), "rest_with_face": len(rest_faces),
        "lines_with_a_face": with_face, "on_screen": on, "off_screen": len(rows) - on,
        "frames_with_a_face": sum(1 for _, fs in fr if fs),
    }  # fmt: skip
    print(json.dumps(summary, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
