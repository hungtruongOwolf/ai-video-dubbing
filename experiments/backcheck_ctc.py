"""A CTC model as the Vietnamese back-check? (M19, 2026-12-03)

The back-check transcribes every take (PhoWhisper-large, CTranslate2, beam 5) and its CER
against the line decides whether the take is kept. With the language checks it is the largest
GPU work of a dub after FlashInfer (~200 s of the drama's ~420 GPU-seconds), more than the TTS.
ChunkFormer-CTC-large-vie (110M, CC-BY-NC-4.0) reports a lower WER than PhoWhisper-large on
VIVOS (4.18 / 4.67) and Common Voice (6.66 / 8.14), at a fraction of the compute, and a CTC
model cannot write a sentence that is not in the audio (PhoWhisper's language model "hears"
what should have been said).

The same takes go through each arm, in its own env (one process per arm):

  pho   the production back-check (FasterWhisperASR.run_batch, batches of 16), asr env
  ctc   ChunkFormer, batched, the candidate env pod/envs/ctc.txt

and `compare` reads both: GPU time per take, mean CER against the line, QA verdicts
(CER over qa.cer_max after `plausible` and `fold_particles`, as dub.ops.qa.judge reads them)
that differ, and the lines where they differ, for listening.

Takes: the placed takes of finished jobs (units.json), by default every eval case dubbed
into Vietnamese on the volume.

Pod:
    cd /workspace/dub/repo
    ../envs/asr/bin/python experiments/backcheck_ctc.py pho
    /root/dub-candidates/envs/ctc/bin/python experiments/backcheck_ctc.py ctc
    ../envs/asr/bin/python experiments/backcheck_ctc.py compare
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dub.contracts.v1 import AudioReq, TranscribeReq, Word  # noqa: E402
from dub.core.config import load_config  # noqa: E402
from dub.ops import media  # noqa: E402
from dub.ops.align import cer  # noqa: E402
from dub.ops.qa import fold_particles, plausible  # noqa: E402
from dub.store import Workspace, local_store  # noqa: E402

ROOT = Path(os.environ.get("DUB_ROOT", "/workspace/dub"))
DATA = Path(os.environ.get("DUB_EXP_DATA", "/workspace/dub/experiments")) / "results"
CTC_MODEL = "khanhld/chunkformer-ctc-large-vie"
CTC_REV = "311fc03558a895dc2b32957f2fb4236c7fb1455b"


def takes(jobs: list[Path], cas, limit: int) -> list[dict]:
    out = []
    for job in jobs:
        f = job / "units.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text(encoding="utf-8")):
            p = r.get("placement")
            if not p or p["variant"] == "original" or not cas.exists(p["audio_key"]):
                continue
            k16 = media.to_mono16k(AudioReq(audio_key=p["audio_key"]), cas)
            out.append({"job": job.name, "unit": p["unit_id"], "text": p["text"],
                        "key": k16.audio_key, "dur_ms": k16.dur_ms})  # fmt: skip
            if len(out) >= limit:
                return out
    return out


def score(rows: list[dict], heard: list[list[Word]], particles) -> None:
    for r, words in zip(rows, heard, strict=True):
        kept = plausible(words, r["dur_ms"], r["text"], "syllable", " ")
        text = fold_particles(r["text"], " ".join(w.w for w in kept), particles)
        r["heard"] = text
        r["cer"] = round(min(1.0, cer(r["text"], text, "vi")), 4)
        # the same with both sides' tone marks placed alike (see `canon`)
        r["cer_canon"] = round(min(1.0, cer(canon(r["text"]), canon(text), "vi")), 4)


def arm_pho(rows: list[dict], cas, cfg) -> float:
    from dub.core.provider_api import RunCtx
    from dub.providers.asr_whisper import FasterWhisperASR

    m = cfg.providers["phowhisper_large_ct2"]
    asr = FasterWhisperASR(m)
    ctx = RunCtx(cas=cas, manifest=m, params=dict(m.params), prompts_dir=cfg.prompts_dir,
                 log=lambda _: None)  # fmt: skip
    reqs = [TranscribeReq(audio_key=r["key"], lang="vi", expected_text=r["text"]) for r in rows]
    asr.run_batch("asr.backcheck", reqs[:16], ctx)  # load + warm-up
    t0 = time.time()
    out = []
    for i in range(0, len(reqs), 16):
        out += asr.run_batch("asr.backcheck", reqs[i : i + 16], ctx)
    wall = time.time() - t0
    score(rows, [[Word.model_validate(w.model_dump()) for w in tl.words] for tl in out],
          cfg.langpacks["vi"].final_particles if "vi" in cfg.langpacks else None)  # fmt: skip
    return wall


def arm_ctc(rows: list[dict], cas, cfg) -> float:
    """ChunkFormer through its own batched decoder (`batch_decode`: every clip cut into
    chunks of 64 frames with 128 of context each side, all the chunks of a group in one encoder
    call, greedy CTC). The weights are a plain state_dict (torch 2.8 loads it weights-only);
    only the four files it needs are downloaded, at the pinned revision."""
    import torch
    from chunkformer import ChunkFormerModel
    from huggingface_hub import snapshot_download

    d = snapshot_download(CTC_MODEL, revision=CTC_REV, cache_dir="/root/hf-candidates",
                          allow_patterns=["config.yaml", "global_cmvn", "pytorch_model.bin",
                                          "vocab.txt"])  # fmt: skip
    model = ChunkFormerModel.from_pretrained(d).to("cuda").eval()
    paths = [str(cas.path(r["key"])) for r in rows]

    def decode(ps: list[str]) -> list[str]:
        with torch.inference_mode():
            return model.batch_decode(
                ps, chunk_size=64, left_context_size=128, right_context_size=128,
                total_batch_duration=1800,
            )  # fmt: skip

    decode(paths[:16])  # load + warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    texts: list[str] = []
    for i in range(0, len(paths), 16):  # the dub's batches: 16 takes at most
        texts += decode(paths[i : i + 16])
    torch.cuda.synchronize()
    wall = time.time() - t0
    t1 = time.time()
    decode(paths)  # every take at once: the ceiling when takes are queued together
    torch.cuda.synchronize()
    rows[0]["_all_at_once_s"] = round(time.time() - t1, 2)
    heard = [[Word(w=w, start_ms=0, end_ms=0) for w in canon(t).split()] for t in texts]
    score(rows, heard, cfg.langpacks["vi"].final_particles if "vi" in cfg.langpacks else None)
    return wall


_OLD_TONES = {"oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
              "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
              "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy"}  # fmt: skip


def canon(text: str) -> str:
    """NFC, and the tone mark where the dub's text puts it ("hòa", not "hoà"): ChunkFormer's
    vocabulary holds both spellings, and the CER counts a moved mark as two letters wrong."""
    import re
    import unicodedata

    text = unicodedata.normalize("NFC", text)
    for old, new in _OLD_TONES.items():
        text = re.sub(rf"(?<![qQ]){old}(?!\w)", new, text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["pho", "ctc", "compare"])
    ap.add_argument("--jobs", nargs="*", type=Path, default=None)
    ap.add_argument("--takes", type=int, default=2000)
    a = ap.parse_args()
    if a.arm == "compare":
        compare()
        return
    cfg = load_config()
    cas = Workspace.open(ROOT / "ws", db_path=Path("/tmp/exp.sqlite"), local=local_store()).cas
    jobs = a.jobs or sorted(p for p in (ROOT / "ws" / "jobs").iterdir()
                            if "-vi-final-" in p.name and "-0-120-" in p.name
                            or p.name.startswith("zh-drama-160-180-vi-"))  # fmt: skip
    rows = takes(jobs, cas, a.takes)
    print(len(rows), "takes from", [j.name for j in jobs], flush=True)
    wall = (arm_pho if a.arm == "pho" else arm_ctc)(rows, cas, cfg)
    res = {"arm": a.arm, "takes": len(rows), "wall_s": round(wall, 2),
           "ms_per_take": round(wall / max(1, len(rows)) * 1000, 1), "rows": rows}  # fmt: skip
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"backcheck_ctc_{a.arm}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")  # fmt: skip
    print(a.arm, {k: v for k, v in res.items() if k != "rows"}, flush=True)


def compare() -> None:
    cfg = load_config()
    cer_max = cfg.dub.qa.cer_max
    arms = {a: json.loads((DATA / f"backcheck_ctc_{a}.json").read_text(encoding="utf-8"))
            for a in ("pho", "ctc")}  # fmt: skip
    pho = {(r["job"], r["unit"]): r for r in arms["pho"]["rows"]}
    ctc = {(r["job"], r["unit"]): r for r in arms["ctc"]["rows"]}
    both = [k for k in pho if k in ctc]
    out: dict = {"takes": len(both), "cer_max": cer_max}
    for a, d in (("pho", pho), ("ctc", ctc)):
        cs = [d[k]["cer_canon"] for k in both]
        out[a] = {"ms_per_take": arms[a]["ms_per_take"], "cer_mean": round(sum(cs) / len(cs), 4),
                  "cer_raw_mean": round(sum(d[k]["cer"] for k in both) / len(both), 4),
                  "exact": sum(c == 0 for c in cs), "over_cer_max": sum(c > cer_max for c in cs),
                  "all_at_once_s": arms[a]["rows"][0].get("_all_at_once_s")}  # fmt: skip
    differ = [k for k in both
              if (pho[k]["cer_canon"] > cer_max) != (ctc[k]["cer_canon"] > cer_max)]  # fmt: skip
    out["verdicts_differ"] = len(differ)
    out["differ"] = [{"job": k[0], "unit": k[1], "text": pho[k]["text"], "pho": pho[k]["heard"],
                      "pho_cer": pho[k]["cer_canon"], "ctc": ctc[k]["heard"],
                      "ctc_cer": ctc[k]["cer_canon"]}
                     for k in differ]  # fmt: skip
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (DATA / "backcheck_ctc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")  # fmt: skip


if __name__ == "__main__":
    main()
