"""On the pod (core env, workers running): the QA measures of tts_flashinfer.py's takes, per arm.

Usage: cd /workspace/dub/repo &&
    ../envs/core/bin/python experiments/tts_flashinfer_measure.py JOB PROBE_DIR
Per take, as experiments/tts_ab.py measures them: PhoWhisper CER of the trimmed take, Whisper
p(vi), ECAPA likeness over the speaker's self-similarity (sim_ratio), end level (cut off above
qa.cut_end_db). Prints the means per arm and the paired differences.
"""

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/workspace/dub/repo")
sys.path.insert(0, "/workspace/dub/repo/src")

from dub.contracts.v1 import AudioReq, TrimReq, Word  # noqa: E402
from dub.core.config import load_config  # noqa: E402
from dub.ops import media  # noqa: E402
from dub.ops.align import cer  # noqa: E402
from dub.ops.qa import cosine, plausible  # noqa: E402
from dub.store import Workspace  # noqa: E402
from experiments.common import run_worker  # noqa: E402

JOB, PROBE = Path(sys.argv[1]), Path(sys.argv[2])
cas = Workspace.open(Path("/workspace/dub/ws"), db_path=Path("/tmp/exp.sqlite")).cas
cut_db = load_config().dub.qa.cut_end_db
refs = {
    r["speaker"]: r for r in json.loads((JOB / "refs.json").read_text(encoding="utf-8"))["refs"]
}
probe = json.loads((PROBE / "probe.json").read_text(encoding="utf-8"))
arms = [r["arm"] for r in probe["results"] if "error" not in r]


def measure(arm, r):
    key = cas.put_file(PROBE / arm / f"{r['unit']}.wav")
    end = media.end_level(AudioReq(audio_key=key), cas).db
    tr = media.trim(TrimReq(audio_key=key), cas)
    k16 = media.to_mono16k(AudioReq(audio_key=tr.audio_key), cas).audio_key
    heard = run_worker(
        "asr", "phowhisper_large_ct2", "asr.backcheck", {"audio_key": k16, "lang": "vi"}
    )
    words = [Word.model_validate(w) for w in heard["words"]]
    kept = plausible(words, tr.dur_ms, r["text"], "syllable", " ")
    lid = run_worker(
        "asr",
        "whisper_large_v3",
        "asr.transcribe",
        {"audio_key": k16, "lang": "auto", "detect_only": True},
    )
    ref = refs.get(r["speaker"]) or {}
    sim = None
    if tr.dur_ms >= 600 and ref.get("centroid"):
        vec = run_worker("speaker", "ecapa_cluster", "audio.embed", {"audio_key": k16})
        sim = round(cosine(vec["vectors"][0], ref["centroid"]) / ref["self_sim"], 3)
    return {
        "arm": arm,
        "unit": r["unit"],
        "cer": round(min(1.0, cer(r["text"], " ".join(w.w for w in kept), "vi")), 3),
        "p_vi": round((lid.get("lang_probs") or {}).get("vi", 0.0), 4),
        "sim_ratio": sim,
        "cut": end is not None and end > cut_db,
        "speech_ms": tr.dur_ms,
        "key": tr.audio_key,
    }


jobs = [(a, r) for a in arms for r in probe["lines"]]
with ThreadPoolExecutor(16) as ex:
    rows = list(ex.map(lambda j: measure(*j), jobs))
json.dump(rows, open(PROBE / "measures.json", "w"), indent=1)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


for a in arms:
    rs = [x for x in rows if x["arm"] == a]
    print(
        a,
        "lines",
        len(rs),
        "CER mean",
        mean(x["cer"] for x in rs),
        "CER>0.1",
        sum(x["cer"] > 0.1 for x in rs),
        "p_vi mean",
        mean(x["p_vi"] for x in rs),
        "p_vi<0.98",
        sum(x["p_vi"] < 0.98 for x in rs),
        "sim_ratio mean",
        mean(x["sim_ratio"] for x in rs),
        "cut",
        sum(x["cut"] for x in rs),
    )
if len(arms) == 2:
    a, b = ({x["unit"]: x for x in rows if x["arm"] == arm} for arm in arms)
    d = [
        b[u]["sim_ratio"] - a[u]["sim_ratio"] for u in a if a[u]["sim_ratio"] and b[u]["sim_ratio"]
    ]
    print(
        "paired sim_ratio",
        arms[1],
        "-",
        arms[0],
        "mean",
        mean(d),
        "better",
        sum(x > 0 for x in d),
        "worse",
        sum(x < 0 for x in d),
    )
    dc = [b[u]["cer"] - a[u]["cer"] for u in a]
    print(
        "paired CER mean diff",
        mean(dc),
        "better",
        sum(x < 0 for x in dc),
        "worse",
        sum(x > 0 for x in dc),
    )
