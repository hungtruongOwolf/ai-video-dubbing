"""M19: the store's two tiers on the pod (container disk + network volume) and the copy of a
job's results to the volume after it (dub.store.cas, dub.store.memo, dub.store.tier)."""

from __future__ import annotations

import asyncio
import time

from dub.store import Workspace
from dub.store.cas import CAS
from dub.store.memo import Memo


def test_new_files_go_to_the_local_tier_and_reads_find_either(tmp_path):
    vol, loc = tmp_path / "vol", tmp_path / "loc"
    old = CAS(vol).put_bytes(b"from an earlier pod", ".wav")  # on the volume only
    cas = CAS(vol, loc)
    new = cas.put_bytes(b"this job", ".wav")
    assert (loc / new[:2] / new).is_file() and not (vol / new[:2] / new).exists()
    assert cas.path(new) == loc / new[:2] / new and cas.path(old) == vol / old[:2] / old
    assert cas.exists(new) and cas.exists(old) and cas.read_bytes(old) == b"from an earlier pod"
    tmp = cas.tmp_path(".wav")
    assert tmp.parent == loc / "tmp"  # a worker's output is renamed on the same disk
    tmp.write_bytes(b"a take")
    take = cas.put_file(tmp, move=True)
    assert not tmp.exists() and (loc / take[:2] / take).is_file()
    # a job with local_store off: new files on the volume, local ones still found
    vcas = cas.view(write_local=False)
    k = vcas.put_bytes(b"volume job", ".wav")
    assert (vol / k[:2] / k).is_file() and vcas.exists(new) and vcas.path(k) == vol / k[:2] / k
    # copying up, then deleting from both tiers
    assert cas.upload(new) == len(b"this job") and (vol / new[:2] / new).is_file()
    assert cas.upload(new) == 0  # already there
    assert cas.remove(new, dry_run=True) == 2 * len(b"this job") and cas.exists(new)
    assert cas.remove(new) == 2 * len(b"this job") and not cas.exists(new)


def test_without_a_local_tier_the_store_is_the_volume_as_before(tmp_path):
    cas = CAS(tmp_path / "vol")
    k = cas.put_bytes(b"x", ".bin")
    assert cas.path(k) == tmp_path / "vol" / k[:2] / k and cas.tmp_dir == tmp_path / "vol" / "tmp"
    assert cas.local_path(k) is None and cas.upload(k) == 0


def test_memo_reads_local_first_and_lists_each_key_once(tmp_path):
    vol, loc = tmp_path / "vol", tmp_path / "loc"
    Memo(vol).put("a" * 64, {"result": {"v": "volume"}})
    Memo(vol).put("b" * 64, {"result": {"v": "volume only"}})
    m = Memo(vol, loc)
    m.put("a" * 64, {"result": {"v": "local"}})
    assert m.get("a" * 64)["result"]["v"] == "local"
    assert m.get("b" * 64)["result"]["v"] == "volume only" and m.get("c" * 64) is None
    assert sorted(p.stem for p in m.files()) == ["a" * 64, "b" * 64] and m.count() == 2
    assert m.upload("a" * 64) and Memo(vol).get("a" * 64)["result"]["v"] == "local"
    assert not m.upload("b" * 64)  # nothing local to copy
    m.delete("a" * 64)
    assert m.get("a" * 64) is None and Memo(vol).get("a" * 64) is None


def _job(ws: Workspace) -> tuple[list[str], dict[str, str]]:
    src = ws.cas.put_bytes(b"uploaded source", ".m4a")
    take = ws.cas.put_bytes(b"RIFF take", ".wav")
    ws.memo.put("t" * 64, {"op": "tts.synthesize", "result": {"audio_key": take}})
    ws.memo.put("m" * 64, {"op": "mt.translate", "result": {"items": [{"target": "xin chào"}]}})
    return ["t" * 64, "m" * 64, "x" * 64], {"src": src, "take": take}


def test_after_a_forgotten_job_only_the_text_results_reach_the_volume(tmp_path):
    from dub.store.tier import persist

    ws = Workspace.open(tmp_path / "vol", local=tmp_path / "loc")
    keys, f = _job(ws)
    rep = persist(ws, keys, keep_audio=False, extra_keys=[f["src"]])
    vol = Workspace.open(tmp_path / "vol")  # what the next pod sees
    assert vol.memo.get("m" * 64) is not None  # the translation, an LLM call: kept
    assert vol.memo.get("t" * 64) is None and not vol.cas.exists(f["take"])
    assert not vol.cas.exists(f["src"])
    assert (rep.results, rep.skipped, rep.files, rep.errors) == (1, 1, 0, 0)


def test_after_a_kept_job_its_files_reach_the_volume_with_their_results(tmp_path):
    from dub.store.tier import persist

    ws = Workspace.open(tmp_path / "vol", local=tmp_path / "loc")
    keys, f = _job(ws)
    rep = persist(ws, keys, keep_audio=True, extra_keys=[f["src"]])
    vol = Workspace.open(tmp_path / "vol")
    assert vol.memo.get("t" * 64)["result"]["audio_key"] == f["take"]
    assert vol.cas.read_bytes(f["take"]) == b"RIFF take" and vol.cas.exists(f["src"])
    assert (rep.results, rep.files, rep.skipped) == (2, 2, 0)
    assert persist(ws, keys, keep_audio=True).files == 0  # nothing new the second time


def test_forget_deletes_a_videos_local_files_and_results_too(tmp_path):
    from dub.store.gc import forget_jobs

    ws = Workspace.open(tmp_path / "vol", local=tmp_path / "loc")
    keys, f = _job(ws)
    ws.db.add_spans([("vid", "op", "p", None, k, 0, 0.0, 1.0) for k in keys])
    rep = forget_jobs(ws, ["vid"], extra_keys=[f["src"]])
    assert rep.evicted == 1 and rep.deleted == 2
    assert not ws.cas.exists(f["take"]) and not ws.cas.exists(f["src"])
    assert ws.memo.get("t" * 64) is None and ws.memo.get("m" * 64) is not None


def test_drop_copied_frees_only_files_the_volume_has(tmp_path):
    from dub.store.tier import drop_copied

    ws = Workspace.open(tmp_path / "vol", local=tmp_path / "loc")
    a = ws.cas.put_bytes(b"a" * 1000, ".wav")
    b = ws.cas.put_bytes(b"b" * 1000, ".wav")
    ws.cas.upload(a)
    assert drop_copied(ws, max_bytes=10_000) == 0  # under the cap: nothing dropped
    assert drop_copied(ws, max_bytes=0) == 1000
    assert ws.cas.path(a) == ws.cas.volume_path(a)  # read from the volume from now on
    assert ws.cas.local_path(b).is_file()  # the only copy stays


def test_loop_lag_adds_up_the_time_the_event_loop_was_held():
    from dub.core.trace import LoopLag

    async def job() -> dict:
        lag = LoopLag(period=0.01, grace=0.005).start()
        await asyncio.sleep(0.05)
        time.sleep(0.2)  # a blocking call on the loop, as a store on the volume was
        await asyncio.sleep(0.05)
        return lag.stop()

    out = asyncio.run(job())
    assert out["held_s"] >= 0.15 and out["max_ms"] >= 150 and out["stalls"] >= 1
