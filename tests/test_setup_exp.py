"""`dub setup` (dub.setup) and `dub exp` (dub.exp) against a fake Runpod API."""

from __future__ import annotations

import shlex

import yaml

from dub import exp
from dub import setup as su


class FakeApi:
    def __init__(self, vols=None, secrets=()):
        self.vols = list(vols or [])
        self.secrets = set(secrets)
        self.created = []

    def network_volumes(self):
        return self.vols

    def create_network_volume(self, name, size, dc):
        v = {"id": "vol123", "name": name, "size": size, "dataCenterId": dc}
        self.vols.append(v)
        self.created.append(("volume", name, size, dc))
        return v

    def secret_names(self):
        return set(self.secrets)

    def create_secret(self, name, value):
        self.secrets.add(name)
        self.created.append(("secret", name, len(value)))


def test_setup_only_checks_without_flags(tmp_path):
    api = FakeApi(vols=[{"id": "v1", "name": "dub-volume", "size": 50, "dataCenterId": "EU-RO-1"}])
    r = su.Report()
    su.account(r, api, tmp_path, "claude_code_oauth_token", log=lambda _: None)
    by = {c.name: c for c in r.checks}
    assert by["Runpod API key"].ok
    # the account has a volume named like ours, pod.local.yaml does not point to it yet
    assert not by["network volume"].ok and "volume_id: v1" in by["network volume"].fix
    assert not by["Runpod secret claude_code_oauth_token"].ok
    assert api.created == [] and not (tmp_path / "pod.local.yaml").exists()


def test_setup_creates_the_volume_and_the_secret_when_asked(tmp_path):
    api, said = FakeApi(), []
    r = su.Report()
    su.account(r, api, tmp_path, "claude_code_oauth_token", create_volume=True,
               data_center="EU-RO-1", size_gb=50, claude_token="sk-xyz",
               log=said.append)  # fmt: skip
    assert r.ok
    assert ("volume", "dub-volume", 50, "EU-RO-1") in api.created
    assert ("secret", "claude_code_oauth_token", 6) in api.created
    assert "$3.50/month" in said[0]  # priced before it is created
    local = yaml.safe_load((tmp_path / "pod.local.yaml").read_text(encoding="utf-8"))
    assert local == {"volume_id": "vol123", "data_center": "EU-RO-1"}
    assert "sk-xyz" not in (tmp_path / "pod.local.yaml").read_text(encoding="utf-8")


def test_a_missing_api_key_is_reported_not_raised(tmp_path):
    class Broken(FakeApi):
        def network_volumes(self):
            raise RuntimeError("HTTP 401")

    r = su.Report()
    su.account(r, Broken(), tmp_path, "s", log=lambda _: None)
    assert not r.ok and "RUNPOD_API_KEY" in r.checks[0].fix


def test_exp_starts_in_the_background_follows_the_log_and_fetches():
    class PodApi:
        def __init__(self):
            self.cmds, self.reads = [], 0

        def exec(self, pod_id, command, timeout_s=20, cwd=None):
            line = command[-1]
            self.cmds.append(line)
            if line.startswith("tail -c +"):  # only the bytes not read yet
                self.reads += 1
                log = "measuring 10 lines\nA 0." + ("98\n" + f"{exp.DONE} 0\n" if self.reads > 1
                                                    else "")  # fmt: skip
                start = int(line.split()[2].lstrip("+")) - 1
                return {"stdout": log.encode()[start:].decode(), "exitCode": 0}
            if "put_file" in line:
                return {"stdout": "abc123.json\n", "exitCode": 0}
            return {"stdout": "", "exitCode": 0}

    class Dubd:
        def __init__(self):
            self.got = []

        def download(self, path, dest):
            self.got.append((path, dest.name))

    api, dubd, said = PodApi(), Dubd(), []
    code, files = exp.run(api, "pod1", dubd, "experiments/x.py", ["--job", "../ws/jobs/a b"],
                          ["results/x.json"], __import__("pathlib").Path("out"), log=said.append,
                          poll_s=0)  # fmt: skip
    assert code == 0 and dubd.got == [("/cas/abc123.json", "x.json")]
    assert "DUB_ROOT" in api.cmds[0]  # where the pod's code is asked first
    start = next(c for c in api.cmds if "busy.sh" in c)
    assert (
        start.startswith("cd /workspace/dub/repo")
        and "nohup bash pod/busy.sh" in start
        and shlex.quote("../ws/jobs/a b") in start
    )
    assert said.count("measuring 10 lines") == 1 and "A 0.98" in said  # each line once


def test_a_token_can_be_piped_in(monkeypatch):
    import io

    from dub import cli

    monkeypatch.setattr("sys.stdin", io.StringIO("hf_abc123\n"))
    assert cli._secret_input("token: ") == "hf_abc123"
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert cli._secret_input("token: ") is None
