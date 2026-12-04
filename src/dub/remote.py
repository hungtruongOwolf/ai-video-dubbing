"""Laptop side of the GPU pod: rent it, talk to dubd on it, delete it.

    dub up      create a pod on the network volume's data center (GPU list tried in order),
                wait until dubd and every model worker are ready
    dub run ... --remote
                upload the audio track, run the job on the pod, download the dubbed audio
                (AAC) and subtitles, mux locally
    dub down    terminate the pod (the network volume and its cache stay)
    dub status  pod state, price, worker status

The Runpod API key is read from RUNPOD_API_KEY (on Windows also from the user environment in the
registry, so a freshly set variable works without restarting the terminal).
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

API = "https://api.runpod.io/v2"
PART_BYTES = 32 * 1024 * 1024  # under the proxy's 100 MB request limit
USER_AGENT = "dub-cli/0.1"  # the Runpod proxy (Cloudflare) blocks Python's default agent
CAPACITY_HINTS = (
    "no longer any instances",
    "instances available",
    "no available",
    "not available",
    "insufficient",
    "capacity",
    "no gpu",
    "unavailable",
    "could not find",
    "does not have the resources",  # 2026-11: "This machine does not have the resources to..."
)


class RemoteError(RuntimeError):
    pass


# -------------------------------------------------------------------- credentials, config


def runpod_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key and sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = str(winreg.QueryValueEx(k, "RUNPOD_API_KEY")[0])
        except OSError:
            key = ""
    if not key:
        cfg = Path.home() / ".runpod" / "config.toml"
        if cfg.exists():
            for line in cfg.read_text(encoding="utf-8").splitlines():
                name, _, value = line.partition("=")
                if name.strip().lower() in ("api_key", "apikey"):
                    key = value.strip().strip('"').strip("'")
                    break
    if not key:
        raise RemoteError("RUNPOD_API_KEY is not set (see docs/m1-gpu-pod.md)")
    return key


@dataclass
class PodConfig:
    image: str
    gpus: list[str]
    volume_id: str | None
    data_center: str | None
    min_cuda: str | None = "12.8"
    container_disk_gb: int = 30
    port: int = 8000
    idle_minutes: int = 10
    repo: str = "https://github.com/hungtruongOwolf/ai-video-dubbing.git"
    claude_secret: str | None = None
    # Optional Runpod secret with a Hugging Face read token (gated models, e.g. g-omnivoice):
    # given to the pod as HF_TOKEN when the secret exists (`dub setup --hf-token-stdin`).
    hf_secret: str | None = "hf_token"
    # Candidate engines (status: candidate) whose worker env holds nothing else are installed
    # and started only on a pod rented with this on (`dub up --candidates`, `dub exp
    # --candidates`), off the network volume: a normal dub never pays for them in disk or time.
    candidates: bool = False
    # No GPU of the list in stock (the volume pins the data center): try the list again every
    # capacity_retry_s for up to this long. Nothing is billed while waiting. 2026-11-30: every
    # GPU of the list was out in EU-RO-1 and a dub started from a chat failed at once.
    capacity_wait_minutes: float = 15
    capacity_retry_s: float = 60
    mps: bool = False  # M6 experiment: run the GPU workers under CUDA MPS
    # M19: GPUs per pod. With 2, the TTS worker has GPU 0 to itself and the other workers (the
    # back-check, language and speaker checks of every take, separation, ASR) share GPU 1: on
    # one GPU the voicing waited on both (the drama: ASR lane 65% busy, TTS 53%).
    # DUB_GPU_COUNT overrides it for one command.
    gpu_count: int = 1
    # M19: the network volume pins the pod to its data center, and that data center often
    # has none of the list in stock (2026-12-03: the RTX PRO 4500 only in EU-RO-1, the 5090
    # only in EUR-NO-1, so the job got an L4). With `anywhere`, when no fast GPU of the list
    # is free there, the pod is rented in any data center without the volume: it installs
    # its envs and models on its own disk (anywhere_disk_gb) at boot, and the cache of
    # earlier dubs (a re-render's) is not there.
    anywhere: bool = True
    anywhere_disk_gb: int = 150
    # GPUs tried only after every other placement: slower for the same price (an L4 took
    # the 38-minute drama 985 s, the RTX PRO 4500 623 s, at $0.69 against $0.72 an hour)
    slow_gpus: list[str] = field(default_factory=list)
    force_anywhere: bool = False  # dub up --anywhere: without the volume even when free
    # M19: the software (uv, its cache, the envs, the models, the code) on the volume (True)
    # or on the pod's own disk, installed at boot like a pod in any data center (False), the
    # volume then holding the workspace only. 2026-12-04: the envs' package cache filled the
    # 100 GB volume (uv-cache 47 GB, envs 18, models 17, the workspace 10) and no pod booted;
    # a cold boot on a pod's own disk took 280 s against 344-611 s from the volume. The model
    # weights stay on the volume either way (pod/bootstrap.sh): downloaded at every boot, they
    # once kept the TTS worker loading for 25 minutes.
    software_on_volume: bool = True

    @classmethod
    def load(cls, config_dir: Path) -> PodConfig:
        data = yaml.safe_load((config_dir / "pod.yaml").read_text(encoding="utf-8")) or {}
        local = config_dir.parent / "pod.local.yaml"
        if local.exists():
            data.update(yaml.safe_load(local.read_text(encoding="utf-8")) or {})
        if os.environ.get("DUB_GPU_COUNT", "").isdigit():
            data["gpu_count"] = int(os.environ["DUB_GPU_COUNT"])
        return cls(**data)

    def raw_url(self, ref: str, path: str) -> str:
        slug = self.repo.removesuffix(".git").split("github.com/")[-1]
        return f"https://raw.githubusercontent.com/{slug}/{ref}/{path}"


class PodStuck(RemoteError):
    """The pod never answered: its boot hung (a download that never ends)."""


LOCAL_ROOT = "/root/dub"  # the software on the pod's own disk (PodConfig.software_on_volume)
ANSWER_MINUTES = 15  # a boot answers in 1-8 minutes (a cold one in any data center: ~5)


@dataclass
class PodState:
    pod_id: str
    url: str
    token: str
    gpu: str
    ref: str
    created_at: float = field(default_factory=time.time)
    cost_per_hr: float | None = None
    volume: bool = True  # False: rented without the network volume (PodConfig.anywhere)

    @staticmethod
    def path(ws_root: Path) -> Path:
        return Path(ws_root) / "pod.json"

    def save(self, ws_root: Path) -> None:
        self.path(ws_root).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, ws_root: Path) -> PodState | None:
        p = cls.path(ws_root)
        return cls(**json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


# -------------------------------------------------------------------- HTTP helpers


def _request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 60,
) -> tuple[int, bytes]:
    headers = {"User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Runpod:
    def __init__(self, key: str):
        self.key = key

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        data = json.dumps(body).encode("utf-8") if body is not None else None
        code, raw = _request(method, f"{API}{path}", headers=headers, data=data)
        text = raw.decode("utf-8", errors="replace")
        if code >= 400:
            raise RemoteError(f"Runpod API {method} {path} -> HTTP {code}: {text[:500]}")
        return json.loads(text) if text.strip() else None

    def create_pod(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/pods", body)

    def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        try:
            return self._call("GET", f"/pods/{pod_id}")
        except RemoteError as e:
            if "HTTP 404" in str(e):
                return None
            raise

    def update_pod(self, pod_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._call("PATCH", f"/pods/{pod_id}", body)

    def delete_pod(self, pod_id: str) -> None:
        self._call("DELETE", f"/pods/{pod_id}")

    def exec(self, pod_id: str, command: list[str], timeout_s: int = 20,
             cwd: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Run a command inside the pod (no SSH): stdout, stderr, exitCode, timedOut. A
        command still running at `timeout_s` (25 at most) keeps running in the pod."""
        body: dict[str, Any] = {"command": command, "timeoutSeconds": max(1, min(25, timeout_s))}
        if cwd:
            body["cwd"] = cwd
        return self._call("POST", f"/pods/{pod_id}/exec", body)

    def billing(self, bucket: str = "day", last_n: int = 1) -> dict[str, Any]:
        """Spend per bucket (pods, storage, serverless...) and the totals over them."""
        return self._call("GET", f"/billing?bucketSize={bucket}&lastN={last_n}")

    def network_volumes(self) -> list[dict[str, Any]]:
        data = self._call("GET", "/network-volumes") or {}
        return list(data.get("networkVolumes", []))

    def create_network_volume(self, name: str, size_gb: int, data_center: str) -> dict[str, Any]:
        return self._call("POST", "/network-volumes",
                          {"name": name, "size": size_gb, "dataCenter": data_center})  # fmt: skip

    def create_secret(self, name: str, value: str) -> None:
        """The value is write-only on Runpod: never read back, never logged here."""
        self._call("POST", "/account/secrets", {"name": name, "value": value})

    def secret_names(self) -> set[str]:
        try:
            data = self._call("GET", "/account/secrets")
        except RemoteError:
            return set()
        items = data.get("secrets", data) if isinstance(data, dict) else data
        return {str(s.get("name")) for s in items or [] if isinstance(s, dict)}


PROXY_RETRY_S = (2, 4, 8, 16, 30, None)  # waits between tries; None: the last try
# A read (GET) that cannot reach the pod at all is tried again for about 10 minutes: the job
# runs on the pod whatever the laptop does, and a 38-minute dub lost its laptop side to a
# few seconds without DNS ("getaddrinfo failed") while the pod went on and finished it.
NET_RETRY_S = (2, 5, 10, 20, 30, 60, 60, 60, 60, 60, 60, 60, 60, None)
_NET_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, OSError)


DOWNLOAD_TRIES = 3


class Dubd:
    """Client for dubd on the pod."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}

    def health(self) -> dict[str, Any] | None:
        try:
            code, raw = _request("GET", f"{self.url}/health", timeout=15)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            return None
        if code != 200:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _json(self, method: str, path: str, body: Any = None, timeout: float = 120) -> Any:
        headers = dict(self.headers)
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        # only reads are tried again on a lost connection: a POST may have reached dubd
        net = iter(NET_RETRY_S if method == "GET" else (None,))
        for wait in PROXY_RETRY_S:
            while True:
                try:
                    code, raw = _request(
                        method, f"{self.url}{path}", headers=headers, data=data, timeout=timeout
                    )
                    break
                except urllib.error.HTTPError:
                    raise
                except _NET_ERRORS:
                    pause = next(net, None)
                    if pause is None:
                        raise
                    time.sleep(pause)
            # dubd answers every request with JSON; an empty 404 is the Runpod proxy, which
            # has no route to the container for a few seconds after a restart (a job submitted
            # just after `dub up` updated the code failed so): the request never reached dubd
            if not (code == 404 and not raw.strip()) or wait is None:
                break
            time.sleep(wait)
        if code >= 400:
            raise RemoteError(f"dubd {method} {path} -> HTTP {code}: {raw[:300]!r}")
        return json.loads(raw)

    def upload(self, path: Path, ext: str, log: Callable[[str], None] = print) -> str:
        uid = uuid.uuid4().hex
        size = path.stat().st_size
        n = 0
        with open(path, "rb") as f:
            while chunk := f.read(PART_BYTES):
                for attempt in range(3):
                    code, raw = _request(
                        "PUT",
                        f"{self.url}/uploads/{uid}/{n}",
                        headers=self.headers,
                        data=chunk,
                        timeout=600,
                    )
                    if code == 200:
                        break
                    if attempt == 2:
                        raise RemoteError(f"upload part {n} failed: HTTP {code} {raw[:200]!r}")
                    time.sleep(3)
                n += 1
                log(f"[laptop] uploaded {min(n * PART_BYTES, size) / 1e6:.1f}/{size / 1e6:.1f} MB")
        key = self._json("POST", f"/uploads/{uid}/commit", {"parts": n, "ext": ext})["key"]
        Dubd._known.add((self.url, key))
        return key

    _known: set[tuple[str, str]] = set()  # (pod url, key) confirmed present in this process

    def has(self, key: str) -> bool:
        if (self.url, key) in Dubd._known:
            return True
        code, _ = _request("HEAD", f"{self.url}/cas/{key}", headers=self.headers, timeout=30)
        if code == 200:
            Dubd._known.add((self.url, key))
        return code == 200

    def preview(self, segments: list[tuple[str, int]], from_ms: int, to_ms: int) -> bytes:
        body = {"segments": [[k, st] for k, st in segments], "from_ms": from_ms, "to_ms": to_ms}
        headers = {**self.headers, "Content-Type": "application/json"}
        code, raw = _request(
            "POST",
            f"{self.url}/preview",
            headers=headers,
            data=json.dumps(body).encode("utf-8"),
            timeout=60,
        )
        if code != 200:
            raise RemoteError(f"preview failed: HTTP {code} {raw[:200]!r}")
        return raw

    def submit(self, body: dict[str, Any]) -> str:
        return self._json("POST", "/jobs", body)["job_id"]

    def hardsubs(self, job_id: str, cues: list[dict[str, Any]]) -> None:
        """The burned-in subtitles of a job sent with `hardsubs_pending` (read meanwhile)."""
        self._json("POST", f"/jobs/{job_id}/hardsubs", {"cues": cues})

    def gc(
        self, min_age_s: float = 600, dry_run: bool = False, evict_older_than_s: float | None = None
    ) -> dict[str, Any]:
        """Delete unreferenced files from the pod's CAS (network volume quota). The pod sweeps
        in the background; this polls until it is done."""
        body = {"min_age_s": min_age_s, "dry_run": dry_run}
        body["evict_older_than_s"] = evict_older_than_s
        state = self._json("POST", "/gc", body, 60)
        while state.get("status") == "running":
            time.sleep(5)
            state = self._json("GET", "/gc", timeout=60)
        if state.get("status") != "done":
            raise RemoteError(f"gc failed on the pod: {state.get('error', state)}")
        return state["report"]

    def forget(self, jobs: list[str], keys: list[str], dry_run: bool = False) -> dict[str, Any]:
        """Delete what these jobs (one video) left on the pod and no other job uses: its audio
        results and files, `keys` (its uploaded source audio), its job folders. Translations
        and transcripts stay. Polls like gc."""
        state = self._json("POST", "/forget", {"jobs": jobs, "keys": keys, "dry_run": dry_run}, 60)
        while state.get("status") == "running":
            time.sleep(3)
            state = self._json("GET", "/gc", timeout=60)
        if state.get("status") != "done":
            raise RemoteError(f"clean-up failed on the pod: {state.get('error', state)}")
        return state["report"]

    def job(self, job_id: str, wait: float = 0, seen: int = 0, bundle: bool = False) -> dict:
        q = f"?wait={wait}&seen={seen}&bundle={int(bundle)}" if wait else ""
        return self._json("GET", f"/jobs/{job_id}{q}", timeout=wait + 30)

    def bundle(self, job_id: str) -> dict[str, str]:
        """All small result files of a job in one round trip."""
        return self._json("GET", f"/jobs/{job_id}/bundle")["files"]

    def download(self, path_on_server: str, dest: Path, tries: int = DOWNLOAD_TRIES) -> Path:
        """The file, fetched again from the start when the connection drops or stalls (M19: a
        read through the pod's proxy timed out once and failed a whole eval)."""
        import http.client

        req = urllib.request.Request(f"{self.url}{path_on_server}", headers=self.headers)
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, tries + 1):
            try:
                with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
                    while block := resp.read(1 << 20):
                        out.write(block)
                break
            except (TimeoutError, ConnectionError, urllib.error.URLError,
                    http.client.IncompleteRead) as e:  # fmt: skip
                if attempt == tries:
                    raise RemoteError(f"download of {path_on_server} failed: {e}") from e
                time.sleep(2 * attempt)
        os.replace(tmp, dest)
        return dest


# -------------------------------------------------------------------- up / down / status


def pod_status_of(pod: dict[str, Any]) -> str:
    return str(pod.get("status") or pod.get("desiredStatus") or "UNKNOWN")


def git_ref(repo_root: Path) -> str:
    """The commit the pod should run: local HEAD, which must already be on GitHub."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    if not head:
        raise RemoteError("not a git checkout: cannot tell the pod which code to run")
    if not git("branch", "-r", "--contains", head):
        raise RemoteError(f"commit {head[:8]} is not pushed to GitHub yet: git push first")
    if git("status", "--porcelain", "--untracked-files=no"):
        print("[laptop] warning: uncommitted changes are NOT used by the pod", flush=True)
    return head


def placements(cfg: PodConfig, gpus: list[str], anywhere: bool = True) -> list[tuple[str, bool]]:
    """(GPU, with the network volume) in the order they are tried: the fast GPUs where the
    volume is, then anywhere without it (PodConfig.anywhere), then the slow ones likewise.
    `anywhere` False: with the volume only (a run that needs its cache)."""
    fast = [g for g in gpus if g not in cfg.slow_gpus]
    slow = [g for g in gpus if g in cfg.slow_gpus]
    if not cfg.volume_id or (cfg.force_anywhere and anywhere):
        return [(g, False) for g in fast + slow]
    out: list[tuple[str, bool]] = []
    for group in (fast, slow):
        out += [(g, True) for g in group]
        out += [(g, False) for g in group] if cfg.anywhere and anywhere else []
    return out


def pod_body(
    cfg: PodConfig,
    gpu: str,
    ref: str,
    token: str,
    claude_secret: bool,
    hf_secret: bool = False,
    volume: bool = True,
) -> dict:
    env = {
        "DUB_TOKEN": token,
        "DUB_REF": ref,
        "DUB_REPO": cfg.repo,
        "DUB_IDLE_MINUTES": str(cfg.idle_minutes),
        "DUB_PORT": str(cfg.port),
    }
    if cfg.mps:
        env["DUB_MPS"] = "1"
    if claude_secret and cfg.claude_secret:
        # Runpod substitutes the stored secret when the pod boots.
        env["CLAUDE_CODE_OAUTH_TOKEN"] = "{{ RUNPOD_SECRET_" + cfg.claude_secret + " }}"
    if hf_secret and cfg.hf_secret:
        env["HF_TOKEN"] = "{{ RUNPOD_SECRET_" + cfg.hf_secret + " }}"
    if cfg.candidates:
        env["DUB_CANDIDATES"] = "1"
    if cfg.gpu_count > 1:
        env["DUB_GPU_COUNT"] = str(cfg.gpu_count)
    # 2026-12-04: a plain `curl | bash` hung for 30 minutes on raw.githubusercontent.com and
    # the pod never booted: each try is bounded, and tried again
    url = cfg.raw_url(ref, "pod/bootstrap.sh")
    boot = (
        f"for i in 1 2 3 4 5; do curl -fsSL --connect-timeout 20 --max-time 120 {url} "
        f"-o /tmp/dub-bootstrap.sh && break; sleep 10; done; bash /tmp/dub-bootstrap.sh"
    )
    body: dict[str, Any] = {
        "name": f"dub-{time.strftime('%m%d-%H%M')}",
        "image": cfg.image,
        "cloud": "SECURE",
        "gpu": {"id": gpu, "count": max(1, cfg.gpu_count)},
        "disk": cfg.container_disk_gb,
        "ports": [f"{cfg.port}/http"],
        "env": env,
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [boot],
    }
    if cfg.min_cuda:
        body["gpu"]["minCudaVersion"] = cfg.min_cuda
    if cfg.volume_id and volume:
        body["mounts"] = {"network": [{"volumeId": cfg.volume_id, "path": "/workspace"}]}
        if cfg.data_center:
            body["dataCenterIds"] = [cfg.data_center]
        if not cfg.software_on_volume:  # the workspace on the volume, the rest on the pod
            env["DUB_ROOT"] = LOCAL_ROOT
            env["DUB_VOLUME_WS"] = "/workspace/dub/ws"
            body["disk"] = max(cfg.container_disk_gb, cfg.anywhere_disk_gb)
    else:  # any data center: the envs, models and workspace on the pod's own disk
        body["disk"] = max(cfg.container_disk_gb, cfg.anywhere_disk_gb)
        env["DUB_NO_VOLUME"] = "1"
        if not cfg.software_on_volume:
            env["DUB_ROOT"] = LOCAL_ROOT
    return body


def pod_up(
    cfg: PodConfig,
    ws_root: Path,
    repo_root: Path,
    *,
    gpus: list[str] | None = None,
    log: Callable[[str], None] = print,
    wait_minutes: float = 45,
    until: str = "ready",
    anywhere: bool = True,
    _retry: bool = True,
) -> PodState:
    """Rent (or reuse) the pod and wait for it: `until="ready"` waits for every worker to load
    its models (`dub up`); `until="dubd"` returns as soon as the pod server answers, so that a
    job can start its separation and ASR while TTS still loads (`dub run --remote`)."""
    api = Runpod(runpod_key())
    state = PodState.load(ws_root)
    created = False
    if state and (pod := api.get_pod(state.pod_id)) and pod_status_of(pod) == "RUNNING":
        log(f"[up] reusing pod {state.pod_id} ({state.gpu})")
        ref = git_ref(repo_root)
        pod_env = pod.get("env") or {}
        cands = pod_env.get("DUB_CANDIDATES") == "1"
        if ref != state.ref or (cfg.candidates and not cands):
            # New code: change DUB_REF and the start command (it downloads bootstrap.sh at a
            # ref); Runpod restarts the container in place (same machine, no stock risk) and the
            # bootstrap checks out the new commit. Same for a pod asked for its candidates.
            cfg.candidates = cfg.candidates or cands
            has_secret = "CLAUDE_CODE_OAUTH_TOKEN" in pod_env
            has_hf = "HF_TOKEN" in pod_env or (
                bool(cfg.hf_secret) and cfg.hf_secret in api.secret_names()
            )
            body = pod_body(cfg, state.gpu, ref, state.token, has_secret, has_hf, state.volume)
            api.update_pod(state.pod_id, {"env": body["env"], "cmd": body["cmd"]})
            extra = " with the candidate engines" if cfg.candidates else ""
            log(f"[up] updating the pod's code {state.ref[:8]} -> {ref[:8]}{extra} (restart)")
            state.ref = ref
            state.save(ws_root)
            time.sleep(15)  # let the old dubd go away before polling health
    else:
        ref = git_ref(repo_root)
        token = secrets.token_urlsafe(24)
        names = api.secret_names()
        has_secret = bool(cfg.claude_secret) and cfg.claude_secret in names
        has_hf = bool(cfg.hf_secret) and cfg.hf_secret in names
        if cfg.claude_secret and not has_secret:
            log(
                f"[up] no Runpod secret '{cfg.claude_secret}': translation with claude_cli will "
                "not work on the pod (see docs/m1-gpu-pod.md)"
            )
        pod, (gpu, volume) = create_with_retry(
            api, lambda p: pod_body(cfg, p[0], ref, token, has_secret, has_hf, p[1]),
            placements(cfg, gpus or cfg.gpus, anywhere), cfg.capacity_wait_minutes,
            cfg.capacity_retry_s,
            log, label=_placement,
        )  # fmt: skip
        state = PodState(
            pod_id=pod["id"],
            url=f"https://{pod['id']}-{cfg.port}.proxy.runpod.net",
            token=token,
            gpu=gpu,
            ref=ref,
            cost_per_hr=pod.get("cost"),
            volume=volume,
        )
        state.save(ws_root)
        created = True
        log(f"[up] created pod {state.pod_id} on {gpu} at ${state.cost_per_hr}/h, code {ref[:8]}")
        if not volume:
            where = pod.get("dataCenterId") or "another data center"
            log(f"[up] in {where}, without the network volume: its first boot installs the "
                "envs and models on its own disk (minutes more), and the cache of earlier "
                "dubs is not there")  # fmt: skip
    try:
        wait_ready(state, log, wait_minutes, until=until)
    except PodStuck as e:
        if not (created and _retry):
            raise
        log(f"[up] {e}: its boot hung; terminating it and renting another")
        api.delete_pod(state.pod_id)
        PodState.path(ws_root).unlink(missing_ok=True)
        return pod_up(cfg, ws_root, repo_root, gpus=gpus, log=log, wait_minutes=wait_minutes,
                      until=until, anywhere=anywhere, _retry=False)  # fmt: skip
    return state


def _placement(p: tuple[str, bool]) -> str:
    return f"{p[0]} ({'with the volume' if p[1] else 'any data center'})"


def create_with_retry(
    api: Runpod,
    body_for: Callable[[Any], dict],
    gpus: list,
    wait_minutes: float,
    retry_s: float,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
    label: Callable[[Any], str] = str,
) -> tuple[dict, Any]:
    """Create the pod on the first placement of the list in stock (a GPU, or a GPU and where:
    `placements`); when none is, try the list again every retry_s for up to wait_minutes.
    Errors other than capacity are raised at once."""
    deadline = now() + wait_minutes * 60
    rounds = 0
    while True:
        errors = []
        for gpu in gpus:
            try:
                return api.create_pod(body_for(gpu)), gpu
            except RemoteError as e:
                errors.append(f"{label(gpu)}: {e}")
                if not any(h in str(e).lower() for h in CAPACITY_HINTS):
                    raise
                if rounds == 0:
                    log(f"[up] {label(gpu)}: no capacity, trying the next")
        rounds += 1
        if now() + retry_s > deadline:
            raise RemoteError(
                f"no GPU available (tried {rounds} time(s) over {wait_minutes:g} min):\n  "
                + "\n  ".join(errors)
            )
        if rounds == 1:
            log(f"[up] no GPU of the list in stock: trying again every {retry_s:g} s for up to "
                f"{wait_minutes:g} min (nothing is billed while waiting)")  # fmt: skip
        sleep(retry_s)


def wait_ready(
    state: PodState,
    log: Callable[[str], None],
    wait_minutes: float,
    until: str = "ready",
    answer_minutes: float = ANSWER_MINUTES,
) -> None:
    dubd = Dubd(state.url, state.token)
    deadline = time.time() + wait_minutes * 60
    last = ""
    t0 = time.time()
    answered = False
    while time.time() < deadline:
        h = dubd.health()
        answered = answered or bool(h)
        if not answered and time.time() - t0 > answer_minutes * 60:
            raise PodStuck(f"pod {state.pod_id} did not answer in {answer_minutes:g} min")
        if h:
            envs = h.get("envs", {})
            line = ", ".join(f"{n}: {e['status']}" for n, e in envs.items()) or "no workers"
            if line != last:
                log(f"[up] {time.time() - t0:5.0f}s  dubd up, {line}")
                last = line
            restarting = any(e["status"] == "restarting" for e in envs.values())
            failed_now = {n: e for n, e in envs.items() if e["status"] == "failed"}
            if until == "dubd" and envs and not failed_now:
                log(f"[up] pod answers after {time.time() - t0:.0f}s; workers still loading "
                    "are waited for by the job")  # fmt: skip
                return
            if h.get("ready") and not restarting:
                failed = {n: e for n, e in envs.items() if e["status"] != "ready"}
                if failed:
                    for n, e in failed.items():
                        log(f"[up] worker {n} {e['status']}: {e['detail']}")
                    raise RemoteError("some workers failed to start (see above)")
                log(f"[up] ready after {time.time() - t0:.0f}s: {state.url}")
                return
        elif not last:
            last = "booting"
            log("[up] waiting for the pod to boot (first boot installs envs and models)")
        time.sleep(2)  # a health check is one small request; 10 s cost ~5 s a start (M19)
    raise RemoteError(f"pod not ready after {wait_minutes:.0f} min; check `dub status`")


def pod_down(ws_root: Path, log: Callable[[str], None] = print) -> None:
    state = PodState.load(ws_root)
    if not state:
        log("[down] no pod recorded in this workspace")
        return
    api = Runpod(runpod_key())
    if api.get_pod(state.pod_id):
        api.delete_pod(state.pod_id)
        for _ in range(10):
            if not api.get_pod(state.pod_id):
                break
            time.sleep(2)
    PodState.path(ws_root).unlink(missing_ok=True)
    log(f"[down] pod {state.pod_id} terminated (the network volume and its cache remain)")


def pod_status(ws_root: Path, log: Callable[[str], None] = print) -> None:
    state = PodState.load(ws_root)
    if not state:
        log("no pod recorded in this workspace (dub up creates one)")
        return
    pod = Runpod(runpod_key()).get_pod(state.pod_id)
    if not pod:
        log(f"pod {state.pod_id} no longer exists (idle shutdown?); dub up creates a new one")
        PodState.path(ws_root).unlink(missing_ok=True)
        return
    if state.cost_per_hr is None and pod.get("cost"):
        state.cost_per_hr = float(pod["cost"])
        state.save(ws_root)
    hours = (time.time() - state.created_at) / 3600
    cost = f", ~${hours * state.cost_per_hr:.2f} so far" if state.cost_per_hr else ""
    log(
        f"pod {state.pod_id} {pod_status_of(pod)} on {state.gpu} "
        f"(${state.cost_per_hr}/h, up {hours * 60:.0f} min{cost})"
    )
    h = Dubd(state.url, state.token).health()
    if not h:
        log("dubd: not reachable yet")
        return
    log(
        f"dubd {h.get('version', '')[:8]}: ready={h.get('ready')}, jobs={h.get('jobs_running')}, "
        f"idle {h.get('idle_s')}s"
    )
    for n, e in h.get("envs", {}).items():
        log(f"  {n:<5} {e['status']:<10} {e['detail'][:120]}")
