"""Does a line's voice rise at its end? (the QA gate's end-of-statement check)

A Vietnamese statement whose last syllable has a level or falling tone (ngang, huyền, nặng)
stays level or falls at its end; a cloned voice sometimes lifts it like a question ("Cố lên,
anh biết rồi." rose 6 semitones on "rồi"). On the 38-minute drama, 13 of the 143 such lines
ending with a full stop rose by more than 2 semitones, while the lines ending in a rising
tone (sắc, ngã) rose by 3.0 semitones at the median: the measure tells the tones apart.

The pitch (YIN, dub.ops.prosody.track) of the last 300 ms of voice, cleaned of the tracker
errors seen on the drama: octave jumps (95 -> 193 Hz) are folded back to the line's octave,
and runs of fewer than 5 frames cut off by a jump of more than 2.5 semitones in 10 ms (spikes
of 400-500 Hz in the last frames) are dropped. Without them, 4 of the 13 read 11-15 semitones.
"""

from __future__ import annotations

import numpy as np

from dub.contracts.v1 import AudioReq, EndRise
from dub.ops.audio_io import read_wav, resample_int
from dub.ops.prosody import SR, track
from dub.store.cas import CAS

WINDOW = 30  # frames of 10 ms: the last 300 ms of voice
EDGE = 8  # frames compared at each end of the window
JUMP_ST = 2.5  # a pitch jump this large within 10 ms cuts a run (tracker error, or a break)
MIN_RUN = 5  # frames: shorter runs are dropped
FOLD_ST = 9.0  # a frame this far from the line's median pitch is an octave error
MIN_FRAMES = 16


def end_rise_f0(f0: np.ndarray) -> float | None:
    """Rise, in semitones, over the last 300 ms of voice of a pitch track (Hz, NaN where
    unvoiced, one value per 10 ms); None when too little of it is voiced."""
    idx = np.where(~np.isnan(f0))[0]
    if len(idx) < MIN_FRAMES:
        return None
    st = 12 * np.log2(f0[idx] / 55.0)
    d = st - float(np.median(st))
    st = st - 12 * np.where(np.abs(d) > FOLD_ST, np.round(d / 12), 0)
    breaks = np.where((np.diff(idx) > 1) | (np.abs(np.diff(st)) > JUMP_ST))[0] + 1
    keep = np.zeros(len(idx), dtype=bool)
    for run in np.split(np.arange(len(idx)), breaks):
        if len(run) >= MIN_RUN:
            keep[run] = True
    idx, st = idx[keep], st[keep]
    if len(idx) < MIN_FRAMES:
        return None
    win = st[idx > idx[-1] - WINDOW]
    if len(win) < MIN_FRAMES:
        return None
    return float(np.median(win[-EDGE:]) - np.median(win[:EDGE]))


def end_rise(req: AudioReq, cas: CAS) -> EndRise:
    """The rise at the end of a take (any WAV; resampled to 16 kHz)."""
    audio, sr = read_wav(cas.path(req.audio_key))
    x = audio.mean(axis=1)
    if sr != SR:
        ratio = {48000: (1, 3), 24000: (2, 3), 32000: (1, 2)}.get(sr)
        if ratio is None:
            return EndRise(rise_st=None)
        x = resample_int(x, *ratio)
    rise = end_rise_f0(track(x, SR)[0])
    return EndRise(rise_st=None if rise is None else round(rise, 2))
