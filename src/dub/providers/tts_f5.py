"""Vietnamese voice-cloning TTS with F5-TTS (flow matching), with exact output duration.

The checkpoint is hynt/F5-TTS-Vietnamese-ViVoice (F5TTS_Base: DiT dim 1024, depth 22; trained
on lower-cased Vietnamese text; CC BY-NC-SA 4.0), run with the f5-tts package of the author's
fork (nguyenthienhy/F5-TTS-Vietnamese, MIT). F5 generates the mel frames of the reference and
the new speech together: the total length is the reference's frames plus the frames asked for,
and the reference's frames are cut off again, so `target_ms` is the length of the new speech
exactly. Without `target_ms` the length follows the reference's bytes per frame, as F5 does.

The reference transcript is required (F5 aligns the prompt's text with its audio; a wrong
transcript gives gibberish, the author says), and Vietnamese only (the vocabulary is the
Vietnamese alphabet): a Vietnamese self-reference (voice.self_ref), not the actor's Chinese clip.

Runs in the `f5` worker env. Output: 24 kHz mono WAV in the CAS.

Manifest params:
    repo / revision / ckpt / vocab: the Hugging Face files (vocab: the repo's `config*.json`
        files are the character vocabularies, one per checkpoint)
    nfe_step, cfg_strength, sway: the sampler (the author's defaults: 32, 2.0, -1.0)
    cache_dir: where the checkpoint is downloaded (a candidate: the pod's container disk)
"""

from __future__ import annotations

import unicodedata
from typing import Any

from dub.contracts.v1 import SynthReq, SynthRes
from dub.core.config import ProviderManifest
from dub.core.provider_api import ProviderError, RunCtx
from dub.ops.audio_io import write_wav

SR = 24000
HOP = 256
TARGET_RMS = 0.1
# F5TTS_Base (v0) as the checkpoint was trained: the fork's DiT defaults to v1 (text_mask_padding
# True, rotary on every head), which spoke fluent Vietnamese of other words (CER 0.99): its own
# configs/F5TTS_Base.yaml sets these two.
DIT = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "conv_layers": 4,
       "text_mask_padding": False, "pe_attn_head": 1}  # fmt: skip


def clean(text: str) -> str:
    """The checkpoint was trained on NFC, lower-cased text."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def ref_text_of(text: str) -> str:
    """F5's own preprocessing: the prompt text ends with a full stop and a space, so the new
    text starts a new sentence."""
    t = clean(text)
    if not t.endswith((".", "!", "?", "…")):
        t += "."
    return t + " "


class F5TTS:
    def __init__(self, manifest: ProviderManifest):
        self.manifest = manifest
        self.model: Any = None
        self.vocoder: Any = None
        self.refs: dict[str, Any] = {}

    def load(self, ctx: RunCtx) -> None:
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download

        p = ctx.params

        def get(name: str) -> str:
            return hf_hub_download(p["repo"], name, revision=p.get("revision"),
                                   cache_dir=p.get("cache_dir"))  # fmt: skip

        self.model = load_model(DiT, DIT, get(p["ckpt"]), vocab_file=get(p["vocab"]),
                                device="cuda")  # fmt: skip
        self.vocoder = load_vocoder("vocos", device="cuda")

    def _ref(self, ctx: RunCtx, key: str) -> tuple[Any, float]:
        """The prompt's audio as F5 takes it (mono, 24 kHz, raised to its RMS floor) and its
        original RMS."""
        if key not in self.refs:
            import soundfile as sf
            import torch
            import torchaudio

            a, sr = sf.read(str(ctx.cas.path(key)), dtype="float32", always_2d=True)
            audio = torch.from_numpy(a.mean(axis=1)).unsqueeze(0)
            if sr != SR:
                audio = torchaudio.functional.resample(audio, sr, SR)
            rms = float(torch.sqrt(torch.mean(torch.square(audio))))
            if rms < TARGET_RMS:
                audio = audio * TARGET_RMS / max(rms, 1e-6)
            self.refs[key] = (audio.to("cuda"), rms)
        return self.refs[key]

    def run(self, op: str, req: SynthReq, ctx: RunCtx) -> SynthRes:
        return self.run_batch(op, [req], ctx)[0]

    def run_batch(self, op: str, reqs: list[SynthReq], ctx: RunCtx) -> list[SynthRes]:
        if op != "tts.synthesize":
            raise ProviderError(f"{self.manifest.id} does not implement {op}", kind="unsupported")
        if self.model is None:
            self.load(ctx)
        import numpy as np
        import torch
        from f5_tts.model.utils import convert_char_to_pinyin

        p = ctx.params
        out = []
        for r in reqs:
            if not (r.voice_key and r.voice_text):
                raise ProviderError(f"{self.manifest.id} needs a reference clip and its text",
                                    kind="bad_request")  # fmt: skip
            audio, rms = self._ref(ctx, r.voice_key)
            prompt, text = ref_text_of(r.voice_text), clean(r.text)
            ref_frames = audio.shape[-1] // HOP
            if r.target_ms:
                frames = max(1, round(r.target_ms / 1000 * SR / HOP))
            else:  # F5's own estimate: the prompt's frames per byte of text
                frames = int(ref_frames / len(prompt.encode()) * len(text.encode()))
            with torch.inference_mode():
                mel, _ = self.model.sample(
                    cond=audio, text=convert_char_to_pinyin([prompt + text]),
                    duration=ref_frames + frames, steps=int(p.get("nfe_step", 32)),
                    cfg_strength=float(p.get("cfg_strength", 2.0)),
                    sway_sampling_coef=float(p.get("sway", -1.0)), seed=int(r.seed),
                )  # fmt: skip
                mel = mel.to(torch.float32)[:, ref_frames:, :].permute(0, 2, 1)
                wave = self.vocoder.decode(mel)
            if rms < TARGET_RMS:
                wave = wave * rms / TARGET_RMS
            wav = np.asarray(wave.squeeze().cpu().numpy(), dtype=np.float32)
            tmp = ctx.cas.tmp_path(".wav")
            write_wav(tmp, wav, SR)
            out.append(SynthRes(
                unit_id=r.unit_id, audio_key=ctx.cas.put_file(tmp, move=True), sample_rate=SR,
                dur_ms=round(len(wav) * 1000 / SR), provider=self.manifest.id,
                exact=r.target_ms is not None,
            ))  # fmt: skip
        return out
