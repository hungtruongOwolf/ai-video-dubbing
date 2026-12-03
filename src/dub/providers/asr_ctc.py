"""The Vietnamese back-check with a CTC model: ChunkFormer-CTC-large-vie (M19).

Every take is transcribed to check that it says its line. With FlashInfer the back-checks
(PhoWhisper-large, 1.55B, beam 5) had become more GPU work than the TTS. ChunkFormer (110M,
CTC, VIVOS WER 4.18 against PhoWhisper's 4.67 on its card) on the eval's 191 takes
(experiments/backcheck_ctc.py): 10 ms a take against 112, CER mean 0.054 against 0.027. Every
take it passed, PhoWhisper passed too; the 10 it failed alone were names and numbers it has no
language model for ("feet", "Miraflores", "hai lăm" heard "hai mươi lăm") and an extra
syllable at a take's edge. The pipeline therefore sends what it fails to PhoWhisper
(`asr.confirm`), whose verdict stands: the QA verdicts stay PhoWhisper's at a ninth of the work.

Words come from the greedy CTC path: the vocabulary's pieces start a word with "▁"; a word is
timed by its pieces' frames (80 ms each: 10 ms features, 8x subsampling) and its conf is the
mean top probability of those frames.

The library is installed without its declared dependencies (pod/envs/ctc.txt); its weights
are a plain state_dict, loaded weights-only by torch >= 2.6; read before use (2026-12-03): no
remote code, no network beyond the four model files at the pinned revision.

Manifest params:
    model, revision: the Hugging Face repo and commit
    chunk_size, left_context, right_context: the encoder's chunks (the library's defaults)
"""

from __future__ import annotations

import unicodedata
from typing import Any

from dub.contracts.v1 import TranscribeReq, Word, WordTimeline
from dub.core.config import ProviderManifest
from dub.core.provider_api import ProviderError, RunCtx
from dub.ops.audio_io import read_wav

FRAME_MS = 80
FILES = ["config.yaml", "global_cmvn", "pytorch_model.bin", "vocab.txt"]


def words_from_path(
    ids: list[int], probs: list[float], pieces: dict[int, str], blank: int = 0
) -> list[Word]:
    """Words from a greedy CTC path (one id and its probability per frame)."""
    words: list[dict[str, Any]] = []
    prev = blank
    for t, (i, p) in enumerate(zip(ids, probs, strict=True)):
        if i == blank:
            prev = blank
            continue
        if i == prev:  # the same piece held over several frames
            words[-1]["end"] = t
            words[-1]["p"].append(p)
            continue
        prev = i
        piece = pieces.get(i, "")
        if piece.startswith("▁") or not words:
            words.append({"w": piece.lstrip("▁"), "start": t, "end": t, "p": [p]})
        else:
            words[-1]["w"] += piece
            words[-1]["end"] = t
            words[-1]["p"].append(p)
    out: list[Word] = []
    for c in words:
        text = unicodedata.normalize("NFC", c["w"]).strip()
        if not text:
            continue
        out.append(Word(w=text, start_ms=c["start"] * FRAME_MS, end_ms=(c["end"] + 1) * FRAME_MS,
                        conf=round(sum(c["p"]) / len(c["p"]), 3),
                        space_before=bool(out)))  # fmt: skip
    return out


class ChunkFormerCTC:
    def __init__(self, manifest: ProviderManifest):
        self.manifest = manifest
        self.model = None
        self.pieces: dict[int, str] = {}

    def load(self, ctx: RunCtx) -> None:
        from chunkformer import ChunkFormerModel
        from huggingface_hub import snapshot_download

        p = ctx.params
        d = snapshot_download(p["model"], revision=p["revision"], allow_patterns=FILES)
        self.model = ChunkFormerModel.from_pretrained(d).to("cuda").eval()
        self.pieces = {int(k): v for k, v in self.model.char_dict.items()}

    def run(self, op: str, req: TranscribeReq, ctx: RunCtx) -> WordTimeline:
        return self.run_batch(op, [req], ctx)[0]

    def run_batch(self, op: str, reqs: list[TranscribeReq], ctx: RunCtx) -> list[WordTimeline]:
        if op != "asr.backcheck":
            raise ProviderError(f"{self.manifest.id} does not implement {op}", kind="unsupported")
        if self.model is None:
            self.load(ctx)
        import torch
        from torchaudio.compliance import kaldi

        p = ctx.params
        dev = next(self.model.parameters()).device
        feats = []
        for r in reqs:
            audio, sr = read_wav(ctx.cas.path(r.audio_key))
            if sr != 16000:
                raise ProviderError(f"{self.manifest.id} reads 16 kHz audio, got {sr}",
                                    kind="bad_input")  # fmt: skip
            wav = torch.from_numpy(audio.mean(axis=1) * 32768.0).float().unsqueeze(0).to(dev)
            feats.append(kaldi.fbank(
                wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                energy_floor=0.0, sample_frequency=16000,
            ))  # fmt: skip
        with torch.inference_mode():
            lens = torch.tensor([x.shape[0] for x in feats], dtype=torch.int, device=dev)
            enc, enc_lens, n_chunks, *_ = self.model.model.encoder.forward_parallel_chunk(
                xs=feats, xs_origin_lens=lens, chunk_size=int(p.get("chunk_size", 64)),
                left_context_size=int(p.get("left_context", 128)),
                right_context_size=int(p.get("right_context", 128)),
                offset=torch.zeros(len(feats), dtype=torch.int, device=dev),
            )  # fmt: skip
            logp = self.model.model.ctc.log_softmax(enc)
            counts = n_chunks.tolist() if hasattr(n_chunks, "tolist") else list(n_chunks)
            out = []
            for lp, n in zip(logp.split(counts, dim=0), enc_lens.tolist(), strict=True):
                lp = lp.reshape(-1, lp.shape[-1])[: int(n)]
                top, ids = lp.max(dim=-1)
                words = words_from_path(ids.tolist(), top.exp().tolist(), self.pieces)
                out.append(WordTimeline(lang="vi", words=words))
        return out
