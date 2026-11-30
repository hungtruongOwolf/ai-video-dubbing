"""DNSMOS P.835 scores of speech clips: SIG (speech), BAK (background), OVRL (overall), 1-5.

Microsoft's DNSMOS model (DNS Challenge, CC BY 4.0: github.com/microsoft/DNS-Challenge,
DNSMOS/DNSMOS/sig_bak_ovr.onnx), downloaded on first use to dub-workspace/models/dnsmos/.
Needs onnxruntime (`uv sync --extra ocr` installs it). Used by the voice-quality A/Bs
(docs/m15-review-feedback.md, docs/accent-references.md): rubberband stretch measured -0.4 to
-0.56 OVRL, so a quality change shows here before a listener has to say it.

    uv run python tools/dnsmos.py CLIP.wav [CLIP.wav ...]
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dub.ops.audio_io import read_wav, resample_int  # noqa: E402

URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
MODEL = ROOT / "dub-workspace" / "models" / "dnsmos" / "sig_bak_ovr.onnx"
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_sess = None


def _session():
    global _sess
    if _sess is None:
        import onnxruntime as ort

        if not MODEL.exists():
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(URL, headers={"User-Agent": "ai-video-dubbing-tools/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                MODEL.write_bytes(r.read())
        _sess = ort.InferenceSession(str(MODEL))
    return _sess


def load16(path: Path) -> np.ndarray:
    x, sr = read_wav(path)
    x = x.mean(axis=1) if x.ndim > 1 else x
    if sr % 16000 == 0 and sr != 16000:
        x = resample_int(x, 1, sr // 16000)
    elif sr == 24000:
        x = resample_int(x, 2, 3)
    elif sr != 16000:
        raise ValueError(f"{path}: {sr} Hz (16, 24, 32 or 48 kHz expected)")
    return x.astype(np.float32)


def score(x: np.ndarray) -> tuple[float, float, float]:
    """(SIG, BAK, OVRL) of a 16 kHz clip: the mean over 9 s windows (shorter clips looped)."""
    n = int(9.01 * 16000)
    while len(x) < n:
        x = np.concatenate([x, x])
    rows = []
    for i in range(max(1, int(np.floor(len(x) / 16000) - 9.01) + 1)):
        seg = x[i * 16000 : i * 16000 + n]
        if len(seg) < n:
            continue
        s, b, o = _session().run(None, {"input_1": seg[None, :].astype(np.float32)})[0][0]
        rows.append((P_SIG(s), P_BAK(b), P_OVR(o)))
    return tuple(round(float(np.mean([r[k] for r in rows])), 3) for k in range(3))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f, *score(load16(Path(f))))
