"""Is the speaker's mouth on screen? An audio-visual active speaker model per line (2026-12-02)

M18 tried a mouth-opening threshold (experiments/on_screen.py): 7 of 8 lines it called off
screen showed the speaker talking. This runs LR-ASD (Liao et al., IJCV 2025, MIT; weights in
its repository: pretrain_AVA and finetuning_TalkSet), which scores each face track against
the audio, frame by frame:

1. ffmpeg decodes the video at 25 fps (--width px wide) and its audio at 16 kHz (or --audio,
   e.g. the separated vocals); MFCCs at 100 per second as LR-ASD's demo computes them.
2. Shot cuts: the mean HSV difference of consecutive frames (PySceneDetect's ContentDetector,
   threshold 27, shots of at least 15 frames; a shot longer than 60 s is split).
3. Faces: S3FD on every --det-every frame (confidence 0.9, --det-scale of the frame), joined
   into tracks inside a shot by box overlap (IoU > 0.5, up to 10 frames missed, more than 10
   frames long), boxes interpolated and median-smoothed, cropped as LR-ASD's demo crops them.
4. Each track is scored by both models, averaged over windows of 1-6 s as the demo does; a
   frame's score is averaged over +-2 frames. Score >= 0: that face is speaking.
5. Per line (the job's placements): over its frames, s(f) = the highest score of the faces
   in the frame; p_speak = frames with s >= 0, p_face = frames with a face, s_p90.

Pod (the owner's laptop is too weak): `dub exp` starts it with the core env; it builds its own
env on the container disk (/root/asd-env: torch 2.8 from the volume's uv cache, LR-ASD at a
pinned commit) and runs again there. The video and S3FD's weights are uploaded to the CAS
first (their keys as --video / --s3fd):
    dub exp experiments/asd_lines.py --fetch results/asd.json -- --video KEY.mp4 \
        --s3fd KEY.pth --job ../ws/jobs/<job> --out results/asd.json [--start S --dur D]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DUB_ROOT", "/workspace/dub"))
ENV = Path("/root/asd-env")
LRASD = Path("/root/LR-ASD")
LRASD_URL = "https://github.com/Junhua-Liao/LR-ASD.git"
LRASD_COMMIT = "1b6dcd2d8fc2895683de6508ec6294ec47d388ca"  # 2025-03-23
PIP = ["torch==2.8.0", "torchvision==0.23.0", "numpy<2.3", "scipy", "opencv-python-headless",
       "python_speech_features", "pandas", "tqdm"]  # fmt: skip
FPS = 25
CUT_THR = 27.0
MIN_SHOT = 15
MAX_SHOT = 60 * FPS
MIN_TRACK = 10
MAX_MISS = 10
CROP_SCALE = 0.40
DURATIONS = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6)  # LR-ASD's demo: seconds per window


def cas_path(key: str) -> Path:
    if not key or "/" in key or "\\" in key or key.startswith("."):
        raise ValueError(f"bad CAS key {key!r}")
    return ROOT / "ws" / "cas" / key[:2] / key


def bootstrap(a) -> None:
    """Build the env and the LR-ASD checkout once, then run this script again inside them."""
    if Path(sys.prefix).resolve() == ENV.resolve():
        return
    import shutil

    uv = str(ROOT / "bin" / "uv") if (ROOT / "bin" / "uv").exists() else "uv"
    env = {**os.environ, "UV_CACHE_DIR": str(ROOT / "uv-cache"),
           "UV_PYTHON_INSTALL_DIR": str(ROOT / "python"), "UV_LINK_MODE": "symlink"}  # fmt: skip
    if not (ENV / "bin" / "python").exists():
        subprocess.run([uv, "venv", "--quiet", "--python", "3.12", str(ENV)], env=env, check=True)
    subprocess.run([uv, "pip", "install", "--quiet", "--python", str(ENV / "bin" / "python"),
                    *PIP], env=env, check=True)  # fmt: skip
    if not (LRASD / "ASD.py").exists():
        subprocess.run(["git", "clone", "--quiet", LRASD_URL, str(LRASD)], check=True)
    subprocess.run(["git", "-C", str(LRASD), "checkout", "--quiet", LRASD_COMMIT], check=True)
    sfd = LRASD / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
    if not sfd.exists():
        shutil.copyfile(cas_path(a.s3fd), sfd)
    os.environ["ASD_CWD"] = os.getcwd()
    os.chdir(LRASD)
    print(f"[asd] env ready; running in {ENV}", flush=True)
    py = str(ENV / "bin" / "python")
    os.execv(py, [py, str(Path(__file__).resolve()), *sys.argv[1:]])


def probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")  # fmt: skip
    return int(out[0]), int(out[1])


def frames(video: Path, width: int, start: float, dur: float):
    w0, h0 = probe_size(video)
    h = round(h0 * width / w0 / 2) * 2
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}"]
    if dur > 0:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(video), "-vf", f"fps={FPS},scale={width}:{h}", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-"]  # fmt: skip
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, width, 3)
    p.wait()


def mfcc(src: Path, start: float, dur: float) -> np.ndarray:
    import python_speech_features

    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}"]
    if dur > 0:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    pcm = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16)
    return python_speech_features.mfcc(pcm, 16000, numcep=13, winlen=0.025, winstep=0.010)


def iou(a, b) -> float:
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_shot(dets: list[tuple[int, list]]) -> list[dict]:
    """LR-ASD's tracker: faces joined greedily by IoU > 0.5 with at most MAX_MISS frames
    missed; tracks longer than MIN_TRACK frames, boxes interpolated over every frame."""
    from scipy.interpolate import interp1d

    pool = [(f, list(boxes)) for f, boxes in dets]
    tracks = []
    while True:
        tr: list[tuple[int, list]] = []
        for f, boxes in pool:
            for b in list(boxes):
                if not tr:
                    tr.append((f, b))
                    boxes.remove(b)
                elif f - tr[-1][0] <= MAX_MISS:
                    if iou(b, tr[-1][1]) > 0.5:
                        tr.append((f, b))
                        boxes.remove(b)
                        break
                else:
                    break
        if not tr:
            break
        if len(tr) > MIN_TRACK // 2 and tr[-1][0] - tr[0][0] > MIN_TRACK:
            fn = np.array([f for f, _ in tr])
            bb = np.array([b for _, b in tr])
            fi = np.arange(fn[0], fn[-1] + 1)
            bi = np.stack([interp1d(fn, bb[:, j])(fi) for j in range(4)], axis=1)
            tracks.append({"frame": fi, "bbox": bi})
    return tracks


def crops(gray: list[np.ndarray], tr: dict) -> np.ndarray:
    """The track's faces as LR-ASD's demo feeds them: 224 px crops, grey, centre 112."""
    import cv2
    from scipy import signal

    s = signal.medfilt(np.maximum(tr["bbox"][:, 3] - tr["bbox"][:, 1],
                                  tr["bbox"][:, 2] - tr["bbox"][:, 0]) / 2, 13)  # fmt: skip
    y = signal.medfilt((tr["bbox"][:, 1] + tr["bbox"][:, 3]) / 2, 13)
    x = signal.medfilt((tr["bbox"][:, 0] + tr["bbox"][:, 2]) / 2, 13)
    out = np.empty((len(tr["frame"]), 112, 112), np.uint8)
    for k, f in enumerate(tr["frame"]):
        bs = s[k]
        bsi = int(bs * (1 + 2 * CROP_SCALE))
        img = np.pad(gray[f], ((bsi, bsi), (bsi, bsi)), "constant", constant_values=110)
        my, mx = y[k] + bsi, x[k] + bsi
        face = img[int(my - bs): int(my + bs * (1 + 2 * CROP_SCALE)),
                   int(mx - bs * (1 + CROP_SCALE)): int(mx + bs * (1 + CROP_SCALE))]  # fmt: skip
        out[k] = cv2.resize(face, (224, 224))[56:168, 56:168]
    return out, float(np.median(s) * 2)


def score(model, audio: np.ndarray, video: np.ndarray) -> np.ndarray:
    """LR-ASD's evaluate_network for one track: per-frame speaking logits."""
    import torch

    length = min((audio.shape[0] - audio.shape[0] % 4) / 100, video.shape[0] / FPS)
    audio = audio[: int(round(length * 100))]
    video = video[: int(round(length * FPS))]
    runs = []
    with torch.no_grad():
        for d in DURATIONS:
            sc: list[float] = []
            for i in range(int(math.ceil(length / d))):
                a = torch.FloatTensor(audio[i * d * 100 : (i + 1) * d * 100]).unsqueeze(0).cuda()
                v = torch.FloatTensor(video[i * d * FPS : (i + 1) * d * FPS]).unsqueeze(0).cuda()
                if a.shape[1] < 4 or v.shape[1] < 1:
                    continue
                out = model.model.forward_audio_visual_backend(
                    model.model.forward_audio_frontend(a), model.model.forward_visual_frontend(v)
                )
                sc.extend(model.lossAV.forward(out, labels=None))
            runs.append(sc[: video.shape[0]])
    n = min(len(r) for r in runs)
    return np.mean([r[:n] for r in runs], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="the video's CAS key (or a path)")
    ap.add_argument("--s3fd", default=None, help="CAS key of S3FD's sfd_face.pth")
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--audio", default=None, help="CAS key or path; default: the video's audio")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--det-scale", type=float, default=0.5)
    ap.add_argument("--det-every", type=int, default=2)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=0.0)
    a = ap.parse_args()
    base = Path(os.environ.get("ASD_CWD", os.getcwd()))  # before bootstrap moved to LR-ASD
    a.job = (base / a.job).resolve()
    if not a.out.is_absolute():
        a.out = Path(os.environ.get("DUB_EXP_DATA", ".")).resolve() / a.out
    bootstrap(a)
    a.video = Path(a.video) if Path(a.video).exists() else cas_path(a.video)
    if a.audio:
        a.audio = Path(a.audio) if Path(a.audio).exists() else cas_path(a.audio)
    import warnings

    import cv2
    import torch

    warnings.filterwarnings("ignore")  # S3FD's index_select warns on every frame (MBs of log)
    if not hasattr(np, "int"):  # LR-ASD's S3FD uses np.int (removed in numpy 1.24)
        np.int = int
    sys.path.insert(0, os.getcwd())
    from ASD import ASD
    from model.faceDetector.s3fd import S3FD

    det = S3FD(device="cuda")
    models = {}
    weights = (("ava", "weight/pretrain_AVA.model"), ("talkset", "weight/finetuning_TalkSet.model"))
    for name, w in weights:
        m = ASD()
        m.loadParameters(w)
        m.eval()
        models[name] = m
    t0 = time.time()
    mf = mfcc(a.audio or a.video, a.start, a.dur)
    tracks_out: list[dict] = []
    gray: list[np.ndarray] = []
    dets: list[tuple[int, list]] = []
    shot0 = 0
    prev = None
    n_cuts = 0

    def flush(end: int) -> None:
        for tr in track_shot([(f - shot0, b) for f, b in dets]):
            v, size = crops(gray, tr)
            f0 = int(tr["frame"][0]) + shot0
            au = mf[f0 * 4 : (f0 + len(v)) * 4]
            row = {"f0": f0, "n": len(v), "size": round(size, 1)}
            for name, m in models.items():
                sc = score(m, au, v)
                sm = np.array([sc[max(i - 2, 0): min(i + 3, len(sc))].mean()
                               for i in range(len(sc))])  # fmt: skip
                row[name] = [round(float(x), 2) for x in sm]
            tracks_out.append(row)

    i = -1
    for i, rgb in enumerate(frames(a.video, a.width, a.start, a.dur)):
        hsv = cv2.cvtColor(cv2.resize(rgb, (160, 90)), cv2.COLOR_RGB2HSV).astype(np.int16)
        cut = prev is not None and float(np.abs(hsv - prev).mean()) > CUT_THR
        prev = hsv
        if (cut and i - shot0 >= MIN_SHOT) or i - shot0 >= MAX_SHOT:
            n_cuts += cut
            flush(i)
            gray, dets, shot0 = [], [], i
        gray.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if (i - shot0) % a.det_every == 0:
            boxes = det.detect_faces(rgb, conf_th=0.9, scales=[a.det_scale])
            dets.append((i, [list(map(float, b[:4])) for b in boxes]))
        if i % 1500 == 0:
            print(f"  {i / FPS / 60:.1f} min of video, {time.time() - t0:.0f} s", flush=True)
    flush(i + 1)
    n_frames = i + 1
    # per line
    units = json.loads((a.job / "units.json").read_text(encoding="utf-8"))
    best = np.full(n_frames, -np.inf)
    best_t = {k: np.full(n_frames, -np.inf) for k in models}
    for tr in tracks_out:
        for k in models:
            sc = np.array(tr[k])
            sl = slice(tr["f0"], tr["f0"] + len(sc))
            best_t[k][sl] = np.maximum(best_t[k][sl], sc)
    best = best_t["talkset"]
    rows = []
    for u in units:
        p = u.get("placement")
        if not p or p["variant"] == "original":
            continue
        s = round((u["unit"]["start_ms"] / 1000 - a.start) * FPS)
        e = round((u["unit"]["end_ms"] / 1000 - a.start) * FPS)
        if s < 0 or e > n_frames or e <= s:
            continue
        row = {"unit": u["unit"]["id"], "start_ms": u["unit"]["start_ms"],
               "end_ms": u["unit"]["end_ms"]}  # fmt: skip
        for k in models:
            b = best_t[k][s:e]
            face = np.isfinite(b)
            row[f"{k}_p_speak"] = round(float((b >= 0).mean()), 3)
            row[f"{k}_p90"] = round(float(np.percentile(b[face], 90)), 2) if face.any() else None
        row["p_face"] = round(float(np.isfinite(best[s:e]).mean()), 3)
        rows.append(row)
    summary = {
        "frames": n_frames, "cuts": n_cuts, "tracks": len(tracks_out), "lines": len(rows),
        "seconds": round(time.time() - t0), "start": a.start, "dur": a.dur,
        "audio": str(a.audio or a.video),
    }  # fmt: skip
    for k in models:
        ps = [r[f"{k}_p_speak"] for r in rows]
        summary[k] = {"visible(p>=0.3)": sum(p >= 0.3 for p in ps),
                      "off(p<=0.1)": sum(p <= 0.1 for p in ps)}  # fmt: skip
    print(json.dumps(summary, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "rows": rows, "tracks": tracks_out}),
                     encoding="utf-8")  # fmt: skip
    print("saved", a.out)
    _ = torch


if __name__ == "__main__":
    main()
