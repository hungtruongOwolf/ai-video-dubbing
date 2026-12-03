"""On the pod, in its own env (/root/fi-env, container disk): does OmniVoice's FlashInfer path
run on this GPU, how much faster, and are its takes as good?

Usage: CUDA_HOME=/nonexistent /root/fi-env/bin/python experiments/tts_flashinfer.py
    JOB_DIR OUT_DIR [lines] [batch] [num_step]
The same `lines` lines of a finished dub (its translations, its speakers' Vietnamese
self-references as prompts, the length its clips got) voiced twice in batches of `batch`:
plain OmniVoice, then after apply_flashinfer(model). Each arm timed after a warm-up batch;
the takes written to OUT_DIR/<arm>/<unit>.wav and listed in OUT_DIR/probe.json (measured
afterwards by tts_flashinfer_measure.py in the core env; the env: tts_flashinfer_env.sh).
"""

import inspect
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

JOB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 64
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 16
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 16
CAS = Path("/workspace/dub/ws/cas")
REV = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
LEAD_MS = 250


def cas(key: str) -> Path:
    return CAS / key[:2] / key


units = json.loads((JOB / "units.json").read_text(encoding="utf-8"))
rows = json.loads((JOB / "self_refs.json").read_text(encoding="utf-8"))["rows"]


def self_of(row):
    if not row or not row.get("kept") or not row.get("ref"):
        return None
    return row["ref"], " ".join(row["candidates"][i]["text"] for i in row["kept"])


by_unit = {r["unit_id"]: r for r in rows if r.get("unit_id")}
main_self = {r["speaker"]: self_of(r) for r in rows if r["kind"] == "reference"}
reqs = []
for u in units:
    p = u.get("placement")
    if not p or p["variant"] == "original":
        continue
    pr = self_of(by_unit.get(u.get("voice_ref") or "")) or main_self.get(u["unit"]["speaker"])
    if not pr or not cas(pr[0]).exists():
        continue
    reqs.append(
        {
            "unit": u["unit"]["id"],
            "speaker": u["unit"]["speaker"],
            "text": p["text"],
            "duration": (p["clip_ms"] + LEAD_MS) / 1000,
            "ref": pr[0],
            "ref_text": pr[1],
        }
    )
random.Random(20261203).shuffle(reqs)
reqs = reqs[:N]

from omnivoice import OmniVoice  # noqa: E402

t = time.time()
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice", revision=REV, device_map="cuda:0", dtype=torch.float16
)
print(f"loaded in {time.time() - t:.1f} s on {torch.cuda.get_device_name(0)}", flush=True)
accepts = set(inspect.signature(model.generate).parameters)
prompts = {}


def prompt(r):
    k = (r["ref"], r["ref_text"])
    if k not in prompts:
        prompts[k] = model.create_voice_clone_prompt(
            ref_audio=str(cas(r["ref"])), ref_text=r["ref_text"]
        )
    return prompts[k]


def generate(batch):
    kw = {
        "text": [r["text"] for r in batch],
        "voice_clone_prompt": [prompt(r) for r in batch],
        "duration": [r["duration"] for r in batch],
        "num_step": STEPS,
        "postprocess_output": False,
        "pad_duration": 0.0,
        "fade_duration": 0.01,
    }
    if "language" in accepts:
        kw["language"] = ["vi"] * len(batch)
    return model.generate(**{k: v for k, v in kw.items() if k in accepts or k == "text"})


def arm(name):
    torch.manual_seed(1)
    generate(reqs[:BATCH])  # warm-up (kernels, JIT, graphs)
    torch.cuda.synchronize()
    t0 = time.time()
    outs = []
    for i in range(0, len(reqs), BATCH):
        outs += list(generate(reqs[i : i + BATCH]))
    torch.cuda.synchronize()
    wall = time.time() - t0
    (OUT / name).mkdir(parents=True, exist_ok=True)
    audio_s = 0.0
    for r, a in zip(reqs, outs, strict=True):
        x = np.asarray(a, dtype=np.float32).reshape(-1)
        audio_s += len(x) / 24000
        sf.write(OUT / name / f"{r['unit']}.wav", x, 24000)
    res = {
        "arm": name,
        "wall_s": round(wall, 2),
        "audio_s": round(audio_s, 1),
        "rtf": round(wall / audio_s, 4),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    print(json.dumps(res), flush=True)
    return res


OUT.mkdir(parents=True, exist_ok=True)
results = [arm("plain")]
try:
    from omnivoice.models.omnivoice_flashinfer import apply_flashinfer

    t = time.time()
    apply_flashinfer(model)
    print(f"apply_flashinfer in {time.time() - t:.1f} s", flush=True)
    results.append(arm("flashinfer"))
except Exception as e:  # noqa: BLE001 - the probe's answer
    import traceback

    traceback.print_exc()
    results.append({"arm": "flashinfer", "error": str(e)[:500]})
json.dump(
    {"lines": reqs, "batch": BATCH, "num_step": STEPS, "results": results},
    open(OUT / "probe.json", "w"),
    ensure_ascii=False,
    indent=1,
)
