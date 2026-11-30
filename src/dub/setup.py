"""First-time setup on a new machine and a new Runpod account (`dub setup`).

Checks what a run needs, says exactly what is missing, and creates the two account resources
when asked to (each is a standing charge or a credential, so only on an explicit flag):
- the network volume that holds the pod's environments, model weights and cache
  (`--create-volume`, STANDARD storage, priced before it is created);
- the Runpod secret that lets the pod translate with your Claude plan
  (`--claude-token-stdin`: the token printed by `claude setup-token`, read from stdin, never
  shown or written to disk).
The account-specific values go to pod.local.yaml at the repository root (git-ignored).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

VOLUME_PRICE_GB_MONTH = 0.07  # Runpod STANDARD network storage, USD (docs/m1-gpu-pod.md)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "", fix: str = "") -> None:
        self.checks.append(Check(name, ok, detail, fix))

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def lines(self) -> list[str]:
        out = []
        for c in self.checks:
            out.append(
                f"[{'ok' if c.ok else 'MISSING'}] {c.name}" + (f": {c.detail}" if c.detail else "")
            )
            if not c.ok and c.fix:
                out.append(f"      -> {c.fix}")
        return out


def local_tools(report: Report, which: Callable[[str], str | None] = shutil.which) -> None:
    for tool, fix in (
        ("ffmpeg", "install ffmpeg and put it on PATH (https://ffmpeg.org/download.html)"),
        ("git", "install git"),
        ("claude", "install Claude Code (https://docs.claude.com/en/docs/claude-code) and run "
                   "`claude` once to log in: translation uses your Claude plan"),
    ):  # fmt: skip
        report.add(f"{tool} on PATH", bool(which(tool)), which(tool) or "", fix)


def repo_state(report: Report, repo_root: Path) -> None:
    """The pod runs the pushed commit of the repository pod.yaml names."""
    try:
        git = ["git", "-C", str(repo_root)]
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
        up = subprocess.run([*git, "branch", "-r", "--contains", head], capture_output=True,
                            text=True).stdout.strip()  # fmt: skip
        report.add("code pushed", bool(up), f"HEAD {head[:8]}",
                   "git push: the pod checks out the pushed commit of `repo` in pod.yaml "
                   "(set `repo:` in pod.local.yaml to your fork)")  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        report.add("git checkout", False, "", "clone the repository with git")


def read_local(repo_root: Path) -> dict:
    p = repo_root / "pod.local.yaml"
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def write_local(repo_root: Path, values: dict) -> Path:
    p = repo_root / "pod.local.yaml"
    data = {**read_local(repo_root), **values}
    p.write_text("# Account-specific pod settings (git-ignored), written by `dub setup`.\n"
                 + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")  # fmt: skip
    return p


def account(
    report: Report,
    api,
    repo_root: Path,
    secret_name: str,
    *,
    create_volume: bool = False,
    data_center: str | None = None,
    size_gb: int = 50,
    volume_name: str = "dub-volume",
    claude_token: str | None = None,
    hf_secret: str | None = None,
    hf_token: str | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """The Runpod side: the API key works, a network volume is set, the Claude secret exists."""
    try:
        vols = api.network_volumes()
    except Exception as e:  # noqa: BLE001 - reported, not raised: the rest still runs
        report.add("Runpod API key", False, str(e)[:160],
                   "create an API key in the Runpod console (Settings > API Keys) and set "
                   "RUNPOD_API_KEY in your environment")  # fmt: skip
        return
    report.add("Runpod API key", True, f"{len(vols)} network volume(s) on the account")
    local = read_local(repo_root)
    vol = next((v for v in vols if v.get("id") == local.get("volume_id")), None)
    if vol is None and create_volume:
        if not data_center:
            report.add("network volume", False, "--create-volume needs --data-center",
                       "pick a data center with the GPUs of configs/pod.yaml in stock")  # fmt: skip
            return
        log(f"[setup] creating network volume {volume_name}: {size_gb} GB in {data_center}, "
            f"${size_gb * VOLUME_PRICE_GB_MONTH:.2f}/month until you delete it")  # fmt: skip
        vol = api.create_network_volume(volume_name, size_gb, data_center)
        write_local(repo_root, {"volume_id": vol["id"], "data_center": data_center})
    if vol is None:
        named = [v for v in vols if v.get("name") == volume_name]
        if named:
            v = named[0]
            hint = (f"found {v['id']} named {volume_name}: put volume_id: {v['id']} and "
                    f"data_center: {v.get('dataCenterId')} in pod.local.yaml")  # fmt: skip
        else:
            hint = (f"dub setup --create-volume --data-center <id> (STANDARD, {size_gb} GB: "
                    f"${size_gb * VOLUME_PRICE_GB_MONTH:.2f}/month)")  # fmt: skip
        report.add("network volume", False, "none set in pod.local.yaml", hint)
    else:
        report.add("network volume", True, f"{vol['id']} ({vol.get('size')} GB, "
                   f"{vol.get('dataCenterId') or local.get('data_center')})")  # fmt: skip
    names = api.secret_names()
    if secret_name not in names and claude_token:
        api.create_secret(secret_name, claude_token)
        names = api.secret_names()
    report.add(f"Runpod secret {secret_name}", secret_name in names, "",
               "run `claude setup-token`, then `dub setup --claude-token-stdin` and paste the "
               "token (it is stored as a Runpod secret, never on disk)")  # fmt: skip
    if hf_secret:  # optional: only gated models need it
        if hf_secret not in names and hf_token:
            api.create_secret(hf_secret, hf_token)
            names = api.secret_names()
        report.add(f"Runpod secret {hf_secret} (optional)", True,
                   "set: gated Hugging Face models can be downloaded" if hf_secret in names else
                   "not set: only gated models need it (dub setup --hf-token-stdin)")  # fmt: skip
