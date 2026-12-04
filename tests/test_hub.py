"""dub.providers.hub.snapshot: a pinned model the cache holds whole is loaded without the Hub."""

import sys
import threading
import types

import pytest

from dub.providers import hub

COMMIT = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"


class FakeHub:
    """huggingface_hub.snapshot_download over a folder: `cached` repos are on disk."""

    def __init__(self, root, cached=(), online_blocks=False):
        self.root, self.cached, self.online_calls = root, set(cached), 0
        self.release = threading.Event()
        self.online_blocks = online_blocks

    def snapshot_download(self, repo, revision=None, allow_patterns=None, cache_dir=None,
                          local_files_only=False):  # fmt: skip
        folder = self.root / repo.replace("/", "--") / (revision or "main")
        if local_files_only:
            if repo not in self.cached:
                raise FileNotFoundError(repo)  # LocalEntryNotFoundError in the real one
            return str(folder)
        self.online_calls += 1
        if self.online_blocks:  # the Hub that does not answer
            self.release.wait(5)
            raise TimeoutError("read timed out")
        folder.mkdir(parents=True, exist_ok=True)
        self.cached.add(repo)
        return str(folder)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    def make(**kw):
        f = FakeHub(tmp_path, **kw)
        mod = types.SimpleNamespace(snapshot_download=f.snapshot_download)
        monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
        return f

    return make


def test_a_model_downloaded_whole_once_is_loaded_without_the_hub(fake):
    f = fake()
    first = hub.snapshot("k2-fsa/OmniVoice", COMMIT)
    assert f.online_calls == 1
    again = hub.snapshot("k2-fsa/OmniVoice", COMMIT)
    assert again == first and f.online_calls == 1  # the mark: no Hub call the second time


def test_the_mark_belongs_to_the_files_asked_for(fake):
    f = fake()
    hub.snapshot("audeering/agender", COMMIT, allow_patterns=["config.json"])
    hub.snapshot("audeering/agender", COMMIT, allow_patterns=["config.json", "model.safetensors"])
    assert f.online_calls == 2  # more files than the marked download had: ask the Hub


def test_an_unmarked_copy_waits_for_a_silent_hub_only_briefly(fake, tmp_path):
    f = fake(cached={"speechbrain/ecapa"}, online_blocks=True)
    (tmp_path / "speechbrain--ecapa" / COMMIT).mkdir(parents=True)
    path = hub.snapshot("speechbrain/ecapa", COMMIT, wait_s=0.2)
    f.release.set()
    assert path.endswith(COMMIT) and f.online_calls == 1


def test_a_branch_is_always_asked_for(fake):
    f = fake()
    hub.snapshot("facebookAI/xlm-roberta-base", "main")
    hub.snapshot("facebookAI/xlm-roberta-base", "main")
    assert f.online_calls == 2  # a branch can move: no mark
