from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from dub.core.config import Config, load_config
from dub.store import Workspace

REPO = Path(__file__).resolve().parents[1]

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(REPO / "configs")


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace.open(tmp_path / "ws")


@pytest.fixture(scope="session")
def demo_files(tmp_path_factory) -> Path:
    """The demo video and its transcript, built once per test session (3-6 s each time)."""
    from dub.demo import make_demo

    video, _ = make_demo(tmp_path_factory.mktemp("demo-src"))
    return video


def copy_demo(video: Path, folder: Path) -> Path:
    """The demo's files in a folder of the test's own (runs write next to the video)."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in video.parent.iterdir():
        if f.is_file():
            shutil.copy2(f, folder / f.name)
    return folder / video.name
