"""Start the ai-dubbing MCP server from the user's checkout of ai-video-dubbing.

The plugin holds no pipeline code: a plugin installed from GitHub is a copy of this folder
alone, while the server needs the checkout (its configs, its cache, pod.local.yaml). The
checkout is, in order: $DUB_HOME; the folder written by `uv run dub mcp --register` (in
~/.config/ai-dubbing/home); the folder above this one (a plugin installed from the checkout
itself, which Claude Code loads in place). Standard library only: `uv run --no-project`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTERED = Path.home() / ".config" / "ai-dubbing" / "home"


def is_checkout(p: Path) -> bool:
    py = p / "pyproject.toml"
    return py.exists() and 'name = "ai-video-dubbing"' in py.read_text(encoding="utf-8")


def checkout() -> Path | None:
    cands = [os.environ.get("DUB_HOME")]
    if REGISTERED.exists():
        cands.append(REGISTERED.read_text(encoding="utf-8").strip())
    cands.append(str(HERE.parent))
    for c in cands:
        if c and is_checkout(Path(c)):
            return Path(c)
    return None


def main() -> int:
    home = checkout()
    if home is None:
        print("ai-dubbing: no ai-video-dubbing checkout found. Clone the repository, run "
              "`uv run dub setup` and `uv run dub mcp --register` in it (or set DUB_HOME).",
              file=sys.stderr)  # fmt: skip
        return 1
    uv = shutil.which("uv") or "uv"
    return subprocess.run([uv, "run", "--quiet", "--directory", str(home), "dub", "mcp"]).returncode


if __name__ == "__main__":
    sys.exit(main())
