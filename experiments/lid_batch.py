"""On the pod (asr env): GPU time of Whisper large-v3 language identification, one take at a
time (what the QA does now) against batches of 16 (one encoder pass for 16 takes).

Usage: /workspace/dub/envs/asr/bin/python lid_bench.py WAV_DIR [n]
Takes: the 16 kHz-resampled WAVs in WAV_DIR (fi_probe's takes). Checks the batched
probabilities against the one-at-a-time ones (the same answer?).
"""

import sys
import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

sys.path.insert(0, "/workspace/dub/repo/src")
from faster_whisper.audio import pad_or_trim
from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

from dub.ops.audio_io import read_wav  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
model = WhisperModel(
    "Systran/faster-whisper-large-v3", device="cuda", compute_type="float16", download_root=None
)
fe = model.feature_extractor
clips = []
for p in sorted(Path(sys.argv[1]).glob("*.wav"))[:N]:
    x, sr = read_wav(p)
    x = x.mean(axis=1) if x.ndim > 1 else x
    if sr != 16000:
        idx = np.round(np.arange(0, len(x), sr / 16000)).astype(int)
        x = x[idx[idx < len(x)]]
    clips.append(x)
print(len(clips), "clips", flush=True)


def one(x):
    lang, prob, probs = model.detect_language(audio=x, vad_filter=True)
    return dict(probs)


def batched(xs):
    feats = []
    for x in xs:  # the same VAD and 30 s window as detect_language
        ts = get_speech_timestamps(x, VadOptions())
        x = collect_chunks(x, ts)[0] if ts else x
        if isinstance(x, list):
            x = np.concatenate(x) if x else np.zeros(1600, dtype=np.float32)
        f = fe(x[: fe.n_samples])
        feats.append(pad_or_trim(f[..., : fe.nb_max_frames]))
    enc = model.encode(np.stack(feats))
    res = model.model.detect_language(enc)
    return [dict(r) for r in res]


for x in clips[:4]:
    one(x)  # warm-up
t = time.time()
a = [one(x) for x in clips]
t_one = time.time() - t
batched(clips[:16])
t = time.time()
b = []
for i in range(0, len(clips), 16):
    b += batched(clips[i : i + 16])
t_b = time.time() - t
key = "<|vi|>"
d = [abs(x.get(key, 0) - y.get(key, 0)) for x, y in zip(a, b, strict=True)]
print(
    f"one at a time {t_one:.2f} s ({t_one / len(clips) * 1000:.0f} ms a take); "
    f"batches of 16 {t_b:.2f} s ({t_b / len(clips) * 1000:.0f} ms a take); "
    f"p(vi) max diff {max(d):.4f}, mean {np.mean(d):.5f}",
    flush=True,
)
