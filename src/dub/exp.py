"""Run an experiment script on the GPU pod and bring its results back (`dub exp`).

Experiments (experiments/*.py) call the pod's model workers, so they run on the pod, at the
commit the pod runs (the laptop's HEAD, pushed). This starts one in the background (the pod's
idle watchdog is kept away by pod/busy.sh), prints its log as it grows, and downloads the
files it wrote: through the Runpod API's exec (no SSH) and the pod's CAS (dubd).

On the pod: the working directory is the repository checkout (/workspace/dub/repo), jobs are in
../ws/jobs/<job dir>, and experiments write their results under DUB_EXP_DATA
(/workspace/dub/experiments, e.g. results/<name>.json).
"""

from __future__ import annotations

import shlex
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path

POD_ROOT = "/workspace/dub"  # the pod's DUB_ROOT (another one: PodConfig.software_on_volume)
EXP_DATA = f"{POD_ROOT}/experiments"
DONE = "__DUB_EXP_EXIT"
READ_BYTES = 256 * 1024  # of the log per poll
NET_TRIES = 40  # polls in a row without the network (~10 minutes at 15 s) before giving up
NET_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, OSError)


def start_command(script: str, args: list[str], log_path: str, root: str = POD_ROOT) -> str:
    """The shell line that runs the script in the background on the pod."""
    run = " ".join(shlex.quote(x) for x in ["../envs/core/bin/python", script, *args])
    inner = f"{run} > {shlex.quote(log_path)} 2>&1; echo {DONE} $? >> {shlex.quote(log_path)}"
    # DUB_LOCAL_STORE: the container disk's tier dubd writes to (pod/bootstrap.sh), for an
    # experiment that opens the workspace with dub.store.local_store() to read a job's files
    return (f"cd {root}/repo && DUB_EXP_DATA={root}/experiments DUB_LOCAL_STORE=/dub-local "
            f"nohup bash pod/busy.sh sh -c {shlex.quote(inner)} > /dev/null 2>&1 &")  # fmt: skip


def put_command(path: str, root: str = POD_ROOT) -> str:
    """Python run on the pod that copies a result file into the CAS and prints its key."""
    p = path if path.startswith("/") else f"{root}/experiments/{path}"
    code = (
        "import sys; sys.path.insert(0, 'src'); from pathlib import Path; "
        "from dub.store import Workspace; "
        f"ws = Workspace.open(Path('{root}/ws'), db_path=Path('/tmp/exp.sqlite')); "
        f"print(ws.cas.put_file(Path({p!r})))"
    )
    return f"cd {root}/repo && ../envs/core/bin/python -c {shlex.quote(code)}"


def pod_root(api, pod_id: str) -> str:
    """The pod's DUB_ROOT: where its code and envs are (the volume, or its own disk)."""
    try:
        out = api.exec(pod_id, ["sh", "-c", "echo ${DUB_ROOT:-/workspace/dub}"]).get("stdout", "")
    except Exception:  # noqa: BLE001 - an older pod: the volume
        return POD_ROOT
    return out.strip() or POD_ROOT


def run(
    api,
    pod_id: str,
    dubd,
    script: str,
    args: list[str],
    fetch: list[str],
    out_dir: Path,
    log: Callable[[str], None] = print,
    poll_s: float = 15.0,
) -> tuple[int, list[Path]]:
    """Start the script, follow its log until it exits, download `fetch` (paths relative to
    DUB_EXP_DATA, or absolute on the pod). Returns (exit code, downloaded files)."""
    root = pod_root(api, pod_id)
    log_path = f"{root}/logs/exp-{time.strftime('%Y%m%d-%H%M%S')}.log"
    api.exec(pod_id, ["sh", "-c", start_command(script, args, log_path, root)])
    log(f"[exp] started {script} on pod {pod_id} (log {log_path})")
    seen = 0  # bytes of the log read so far: only what is new is read (a library that warns
    # on every frame wrote megabytes, and reading the whole log every 15 s timed out)
    rest = ""
    code = None
    lost = 0  # reads in a row that could not reach the Runpod API
    while code is None:
        time.sleep(poll_s)
        cmd = f"tail -c +{seen + 1} {shlex.quote(log_path)} 2>/dev/null | head -c {READ_BYTES}"
        try:
            r = api.exec(pod_id, ["sh", "-c", cmd])
        except NET_ERRORS as e:  # a read: tried again (the laptop lost DNS during a 30 min run)
            lost += 1
            if lost > NET_TRIES:
                raise
            log(f"[exp] the pod's log could not be read ({e}); trying again")
            continue
        lost = 0
        chunk = r.get("stdout", "")
        seen += len(chunk.encode("utf-8"))
        *lines, rest = (rest + chunk).split("\n")
        for line in lines:
            if line.startswith(DONE):
                code = int(line.split()[-1])
            else:
                log(line)
    got = []
    for f in fetch:
        r = api.exec(pod_id, ["sh", "-c", put_command(f, root)], timeout_s=25)
        key = (r.get("stdout") or "").strip().splitlines()[-1:] or [""]
        if r.get("exitCode") != 0 or not key[0]:
            log(f"[exp] could not fetch {f}: {(r.get('stderr') or '')[-300:]}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / Path(f).name
        dubd.download(f"/cas/{key[0]}", dest)
        got.append(dest)
        log(f"[exp] fetched {f} -> {dest}")
    return code, got
