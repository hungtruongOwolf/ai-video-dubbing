"""Mixing in fixed 30 s tiles, so an edit only remixes the tiles it touches.

    mix_tile  bed slice + every clip overlapping the tile   (cached per tile)
    concat    tiles -> one WAV                             (export only)
    master    loudness normalisation + AAC                 (export only)

Tile boundaries are a fixed grid, independent of where clips land, so moving one line never
shifts the other tiles. A clip that crosses a boundary is rendered in both tiles, each taking
its own part. Everything here is sample-wise (fades, soft clipper), so the tiles join without
seams.
"""

from __future__ import annotations

import wave

import numpy as np

from dub.contracts.v1 import (
    AudioRes,
    ConcatReq,
    ExportReq,
    MasterReq,
    RebalanceReq,
    Stems,
    Tile,
    TileReq,
)
from dub.ops.audio_io import duration_ms, read_wav, read_wav_range, write_wav
from dub.ops.media import probe, run_ffmpeg
from dub.store.cas import CAS

SR = 48000
FADE_MS = 8  # short fade in/out so line starts and ends do not click
ORIGINAL_FADE_MS = 40  # original audio kept in the dub: a longer, equal-power fade
TILE_MS = 30_000
KNEE = 0.8  # soft clipper: untouched below, smoothly limited above


def plan_tiles(duration_ms: int, tile_ms: int = TILE_MS) -> list[tuple[int, int]]:
    return [(t, min(t + tile_ms, duration_ms)) for t in range(0, max(duration_ms, 1), tile_ms)]


def _fade(clip: np.ndarray, ms: int = FADE_MS, smooth: bool = False) -> np.ndarray:
    n = min(len(clip) // 2, int(SR * ms / 1000))
    if n <= 0:
        return clip
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if smooth:  # equal-power (sine) ramp
        ramp = np.sin(ramp * np.float32(np.pi / 2))
    if clip.ndim == 2:
        ramp = ramp[:, None]
    clip = clip.copy()
    clip[:n] *= ramp
    clip[-n:] *= ramp[::-1]
    return clip


def soft_clip(x: np.ndarray) -> np.ndarray:
    """Sample-wise limiter: identity below KNEE, tanh-shaped above, never beyond 1.0."""
    a = np.abs(x)
    over = a > KNEE
    if over.any():
        x = x.copy()
        x[over] = np.sign(x[over]) * (KNEE + (1 - KNEE) * np.tanh((a[over] - KNEE) / (1 - KNEE)))
    return x


def mix_tile(req: TileReq, cas: CAS) -> Tile:
    t0 = int(req.start_ms * SR / 1000)
    t1 = int(req.end_ms * SR / 1000)
    bed, sr = read_wav_range(cas.path(req.bed_key), t0, t1 - t0)
    if sr != SR:
        raise ValueError(f"The bed must be 48 kHz, got {sr}")
    out = np.zeros((t1 - t0, 2), dtype=np.float32)
    n = min(len(bed), t1 - t0)
    out[:n] = bed[:n, :2] if bed.shape[1] >= 2 else np.repeat(bed[:n], 2, axis=1)
    out *= 10 ** (req.bed_gain_db / 20)

    for p in req.placements:
        if not p.audio_key:
            continue
        clip, csr = read_wav(cas.path(p.audio_key))
        if csr != SR:
            raise ValueError(f"Clip {p.unit_id} must be 48 kHz, got {csr}")
        if p.variant == "original" and clip.shape[1] >= 2:
            # original audio (a cry, a song, a laugh) keeps its stereo image and fades in and
            # out longer and smoothly (8 ms linear cut screams mid-sound; M10 review)
            sig = _fade(clip[:, :2], ORIGINAL_FADE_MS, smooth=True)
        else:
            sig = _fade(clip.mean(axis=1))[:, None]
        if p.gain_db:
            sig = sig * np.float32(10 ** (p.gain_db / 20))
        c0 = int(p.start_ms * SR / 1000)  # clip start on the timeline
        a, b = max(c0, t0), min(c0 + len(sig), t1)  # overlap with the tile
        if b > a:
            out[a - t0 : b - t0] += sig[a - c0 : b - c0]

    tmp = cas.tmp_path(".wav")
    write_wav(tmp, soft_clip(out), SR)
    return Tile(start_ms=req.start_ms, end_ms=req.end_ms, audio_key=cas.put_file(tmp, move=True))


def _join_tiles(keys: list[str], cas: CAS, out) -> None:
    """Join WAV tiles (same format) frame by frame, without decoding into one big array."""
    with wave.open(str(out), "wb") as w:
        for i, key in enumerate(keys):
            with wave.open(str(cas.path(key)), "rb") as r:
                if i == 0:
                    w.setparams(r.getparams())
                while frames := r.readframes(SR * 10):
                    w.writeframes(frames)


def concat(req: ConcatReq, cas: CAS) -> AudioRes:
    """Join WAV tiles (same format) into one stored WAV."""
    out = cas.tmp_path(".wav")
    _join_tiles(req.keys, cas, out)
    dur = duration_ms(out)
    return AudioRes(audio_key=cas.put_file(out, move=True), dur_ms=dur)


def integrated_lufs(path) -> float | None:
    """EBU R128 integrated loudness of a file (ffmpeg's ebur128 filter, ~3 s per hour)."""
    import re
    import subprocess

    from dub.ops.media import _bin

    p = subprocess.run(
        [_bin("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(path),
         "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )  # fmt: skip
    m = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", p.stderr)
    if not m or m[-1] == "-inf":
        return None
    return float(m[-1])


def master(req: MasterReq, cas: CAS) -> AudioRes:
    """Loudness-normalise the whole track (EBU R128) and encode AAC in an .m4a.

    One static gain to the target integrated loudness, then a true-peak limiter at -1.5 dBTP:
    the mix keeps its dynamics (ffmpeg's dynamic loudnorm rode the gain and, at 192 kHz
    internally, took ~50 s per hour of audio). The AAC "fast" coder halves the encode time
    (81 -> 44 s per hour on the pod) at a bitrate where the difference is not audible.
    """
    return _master_file(cas.path(req.audio_key), req.loudness_lufs, req.bitrate, cas)


def export(req: ExportReq, cas: CAS) -> AudioRes:
    """The tiles joined into a temporary WAV and mastered (`master`): only the .m4a is stored.
    The full-length WAV is ~100 MB per 38 minutes and nothing reads it but the mastering."""
    tmp = cas.tmp_path(".wav")
    try:
        _join_tiles(req.keys, cas, tmp)
        return _master_file(tmp, req.loudness_lufs, req.bitrate, cas)
    finally:
        tmp.unlink(missing_ok=True)


def _master_file(src, loudness_lufs: float, bitrate: str, cas: CAS) -> AudioRes:
    lufs = integrated_lufs(src)
    gain = 0.0 if lufs is None else max(-30.0, min(30.0, loudness_lufs - lufs))
    limit = 10 ** (-1.5 / 20)
    out = cas.tmp_path(".m4a")
    run_ffmpeg([
        "-i", str(src),
        "-af", f"volume={gain:.2f}dB,alimiter=limit={limit:.4f}:level=disabled:latency=1",
        "-ar", "48000", "-c:a", "aac", "-aac_coder", "fast", "-b:a", bitrate,
        "-movflags", "+faststart", str(out),
    ])  # fmt: skip
    dur = round(float(probe(out).get("format", {}).get("duration", 0)) * 1000)
    return AudioRes(audio_key=cas.put_file(out, move=True), dur_ms=dur)


REBALANCE_BLOCK_S = 60  # stems are read and written a minute at a time


def rebalance(req: RebalanceReq, cas: CAS) -> Stems:
    """The separator normalises each stem to its own peak (audio-separator: 0.9), so the bed
    came out about 2 dB low against the voices: kept original lines (a cry, a song) jumped out
    of the dub (M10 review). Least squares finds a, b with mix ~ a * vocals + b * bed; both
    stems are rewritten at those scales, so they add up to the mix again."""
    paths = [cas.path(k) for k in (req.mix_key, req.vocals_key, req.instrumental_key)]
    with wave.open(str(paths[1]), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
    block = REBALANCE_BLOCK_S * sr
    g = np.zeros((2, 2))
    h = np.zeros(2)
    for a in range(0, n, block):
        m, v, b = (read_wav_range(p, a, block)[0] for p in paths)
        k = min(len(m), len(v), len(b))
        m, v, b = m[:k].ravel(), v[:k].ravel(), b[:k].ravel()
        g += [[v @ v, v @ b], [v @ b, b @ b]]
        h += [v @ m, b @ m]
    try:
        gv, gb = np.linalg.solve(g, h)
    except np.linalg.LinAlgError:
        gv, gb = 1.0, 1.0
    if not (0.1 <= gv <= 10.0 and 0.1 <= gb <= 10.0):  # silence or a failed fit: as they are
        return Stems(vocals_key=req.vocals_key, instrumental_key=req.instrumental_key)
    out = []
    for p, gain in ((paths[1], gv), (paths[2], gb)):
        tmp = cas.tmp_path(".wav")
        with wave.open(str(p), "rb") as src, wave.open(str(tmp), "wb") as dst:
            dst.setnchannels(src.getnchannels())
            dst.setsampwidth(2)
            dst.setframerate(src.getframerate())
            for a in range(0, n, block):
                x = read_wav_range(p, a, block)[0] * gain
                dst.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes())
        out.append(cas.put_file(tmp, move=True))
    return Stems(vocals_key=out[0], instrumental_key=out[1], vocals_gain=round(float(gv), 4),
                 bed_gain=round(float(gb), 4))  # fmt: skip
