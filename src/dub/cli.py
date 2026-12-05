"""`dub` command line.

dub demo                         build a 1-minute test video in ./demo
dub get URL [URL ...]            download videos from a link (YouTube, TikTok, ...)
dub get                          the same from a page: paste links, click Download
dub run VIDEO --to vi --fake     dub a video with fake models (no GPU, no cost)
dub run URL --to vi --remote     download the video at the link, then dub it
dub run A.mp4 B.mp4 --to vi --remote
                                 several videos at once on one pod (the GPU stays busy)
dub run VIDEO --to vi --fake --use "mt.*=claude_cli"
                                 same, but translate for real with your Claude plan
dub up / dub down / dub status   rent, terminate and inspect the GPU pod
dub run VIDEO --to vi --remote   dub on the GPU pod
dub edit VIDEO --to vi ACTION    record a fix for one line (text, regen, speaker, nudge, ...)
dub review VIDEO --to vi         review page: listen to risky lines, fix them, re-render
dub doctor                       show which providers can run here and the route matrix
dub schema                       export the /v1 data contracts as JSON Schema
dub jobs                         list jobs in the workspace
dub gc [--remote]                delete cache files no result points to (frees disk)
dub bench seg VIDEO --golden FILE --remote
                                 analyse a video (no dubbing) and score its sentence
                                 boundaries against the sentences really spoken
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dub import __version__
from dub.contracts.v1 import ALL_MODELS, SCHEMA_VERSION
from dub.core.config import default_config_dir, load_config
from dub.core.ctx import OP_RESULT
from dub.core.router import Router, RoutingError, unavailable_reason
from dub.edits import EditStore
from dub.runner import RunOptions, audio_key_for, finish, forget_on_pod, run_video
from dub.store import Workspace


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config-dir", type=Path, default=None, help="default: <repo>/configs")
    p.add_argument(
        "--workspace",
        type=Path,
        default=Path("dub-workspace"),
        help="cache + job folder (default: ./dub-workspace)",
    )


def _video_or_url(text: str) -> Path | str:
    """A link stays a string (Path would fold its //); anything else is a file."""
    from dub.fetch import is_url

    return text.strip() if is_url(text) else Path(text)


def _cookie_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER[:PROFILE]",
        help="send your browser's cookies for sites that need them (Douyin, Instagram, "
        "private posts): firefox, chrome, edge, brave, opera, ... (on Windows only Firefox "
        "can be read; else export a cookies.txt)",
    )
    p.add_argument(
        "--cookies", type=Path, default=None, help="a cookies.txt (Netscape format) to send"
    )
    p.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="where downloaded videos go (default: your Downloads folder)",
    )


def _video_args(p: argparse.ArgumentParser, many: bool = False) -> None:
    if many:
        p.add_argument(
            "video", type=_video_or_url, nargs="+",
            help="video files or links; several are dubbed at once on one pod",
        )  # fmt: skip
    else:
        p.add_argument("video", type=_video_or_url, help="a video file, or a link to one")
    p.add_argument(
        "--to", dest="tgt", required=True,
        help="target language, e.g. vi; several for run: vi,es,ja (the analysis runs once)",
    )  # fmt: skip
    p.add_argument("--from", dest="src", default="auto", help="source language (default: auto)")
    p.add_argument("--profile", default=None, help="draft | final (default from dub.yaml)")
    p.add_argument(
        "--fake", action="store_true", help="use fake providers for every op not set with --use"
    )
    p.add_argument(
        "--use",
        action="append",
        default=[],
        metavar="OP=PROVIDER",
        help='force a provider, e.g. --use "mt.*=claude_cli" (repeatable)',
    )
    p.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="PROVIDER.KEY=VALUE",
        help="override a provider parameter for this run, e.g. whisper_large_v3.batch_size=16; "
        "dub.SECTION.KEY=VALUE overrides a dub.yaml setting, e.g. dub.voice.audition=1",
    )
    p.add_argument(
        "--remote",
        action="store_true",
        help="run on the GPU pod (starts one with `dub up` if needed)",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dub", description="AI video dubbing (learning project)")
    ap.add_argument("--version", action="version", version=f"dub {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="dub videos (files or links); several run at once")
    _video_args(r, many=True)
    r.add_argument(
        "--transcript",
        type=Path,
        default=None,
        help="words JSON to replay (default: <video>.words.json if present)",
    )
    r.add_argument("--speakers", type=int, default=None, help="number of speakers, if known")
    r.add_argument("--fresh", action="store_true", help="recompute every step (ignore the cache)")
    r.add_argument("--subs-only", action="store_true", help="subtitles only, no voice")
    r.add_argument(
        "--confirm-cast",
        action="store_true",
        help="stop after the cast sheet (who is who, forms of address) so you can correct it",
    )
    r.add_argument("--out-dir", type=Path, default=None, help="default: <video folder>/<name>.dub")
    r.add_argument(
        "--no-hardsubs",
        action="store_true",
        help="do not read subtitles burned into the picture (Chinese sources)",
    )
    r.add_argument(
        "--keep-original-audio",
        action="store_true",
        help="also keep the original language as a second audio track (default: the dub only; "
        "many players ignore the default track and play the original)",
    )
    r.add_argument(
        "--series",
        metavar="NAME",
        help="episodes of one series: each actor's voice is made once and reused in the next "
        "episodes (and sounds the same in all); off by default",
    )
    r.add_argument(
        "--keep-on-pod",
        action="store_true",
        help="keep the video's audio on the pod for a quick re-render (default: deleted from the "
        "pod once the video is written; its translation is kept)",
    )
    _cookie_args(r)
    _common(r)

    gt = sub.add_parser(
        "get",
        help="download videos from links (YouTube, TikTok, Facebook, X, ...); "
        "no link opens a page to paste them",
    )
    gt.add_argument("urls", nargs="*", help="links to download")
    gt.add_argument("--port", type=int, default=8766, help="port of the page (no link given)")
    gt.add_argument("--no-browser", action="store_true", help="do not open the page")
    _cookie_args(gt)

    e = sub.add_parser(
        "edit",
        help="record a human edit for one line (see `dub edit -h`)",
        epilog=EDIT_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    e.add_argument("video", type=Path)
    e.add_argument("--to", dest="tgt", required=True)
    e.add_argument("action")
    e.add_argument("args", nargs="*")
    _common(e)

    ls = sub.add_parser(
        "lessons",
        help="lines a reviewer corrected, taught to the translator (dub.ops.style)",
        description="list | add | harvest. `add` records a correction said in chat; `harvest` "
        "turns the lines re-written on the review page into lessons. The next run of a video "
        "in this language pair translates again with them.",
    )
    ls.add_argument("action", choices=["list", "add", "harvest"])
    ls.add_argument("video", type=Path, nargs="?", help="harvest: the video whose edits to take")
    ls.add_argument("--from", dest="src", required=True, help="source language, e.g. zh")
    ls.add_argument("--to", dest="tgt", required=True, help="target language, e.g. vi")
    ls.add_argument("--src-text", help="add: the source line")
    ls.add_argument("--bad", help="add: the wording the reviewer rejected")
    ls.add_argument("--good", help="add: the reviewer's correction")
    ls.add_argument("--why", help="add: the reason, as a rule that holds beyond this line")
    ls.add_argument("--scene", help="add: who says it to whom")
    ls.add_argument("--unit", help="add: the unit id")
    _common(ls)

    ev = sub.add_parser(
        "eval",
        help="regression gate: dub short excerpts on the pod and compare with the baseline",
        description="Cases: configs/eval.yaml (+ eval.local.yaml at the repo root). Exit code 1 "
        "when a measure is worse than its tolerance. Commit and push first: the pod runs the "
        "pushed commit.",
    )
    ev.add_argument("--save-baseline", action="store_true",
                    help="store this run as the baseline (on a version you trust)")  # fmt: skip
    ev.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ev.add_argument("--parallel", type=int, default=3, help="cases dubbed at once")
    ev.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="PROVIDER.KEY=VALUE",
        help="a setting for every case, to compare against the baseline, e.g. "
        "omnivoice.num_step=32 (the job folders keep their names: last.json is overwritten)",
    )
    _common(ev)

    xp = sub.add_parser(
        "exp",
        help="run an experiment script on the GPU pod and download its results",
        description="Runs `python SCRIPT ARGS` from the pod's checkout (the pushed HEAD) with "
        "DUB_EXP_DATA=/workspace/dub/experiments; jobs are in ../ws/jobs/<job dir>. "
        "Example: dub exp experiments/self_ref_ab.py --fetch results/self_ref_ab.json "
        "-- --a ../ws/jobs/X --b ../ws/jobs/Y",
    )
    xp.add_argument("script", help="path in the repository, e.g. experiments/slow_lines.py")
    xp.add_argument("args", nargs="*", help="the script's arguments (after --)")
    xp.add_argument("--fetch", action="append", default=[],
                    help="a file it writes, relative to DUB_EXP_DATA (repeatable)")  # fmt: skip
    xp.add_argument("--out", type=Path, default=None, help="default: <workspace>/exp")
    xp.add_argument(
        "--candidates",
        action="store_true",
        help="a pod with the candidate engines' envs (dub up --candidates)",
    )
    _common(xp)

    ui = sub.add_parser(
        "ui",
        help="a page on this computer: your video folders, what is dubbed, send the rest",
        description="Opens http://127.0.0.1:8767/: the videos of the folders you add, each "
        "marked dubbed / queued / being dubbed / failed; tick videos and send them to be dubbed "
        "on the pod (two at a time). It starts the queued dubs while it runs (stop it from the "
        "page); when the queue is empty the pod is stopped. --shortcut puts an icon on the "
        "desktop that opens it with no console window.",
    )
    ui.add_argument("--port", type=int, default=8767)
    ui.add_argument("--no-browser", action="store_true", help="do not open the page")
    ui.add_argument("--folder", action="append", default=[], metavar="DIR",
                    help="add a video folder (repeatable; the page can add them too)")  # fmt: skip
    ui.add_argument("--shortcut", action="store_true", help="make a desktop shortcut and exit")

    ck = sub.add_parser(
        "check",
        help="the checklist before posting a video (configs/publish_checks.yaml)",
        description="Without options: the report. --set records what a platform's own check "
        "said (run on a secondary account), e.g. --set youtube.copyright=clean; --answer "
        "records what only you know, for the whole folder, e.g. --answer voices=own.",
    )
    ck.add_argument("video", type=Path)
    ck.add_argument("--set", action="append", default=[], metavar="PLATFORM.FIELD=VALUE")
    ck.add_argument("--clear", action="append", default=[], metavar="PLATFORM.FIELD")
    ck.add_argument("--answer", action="append", default=[], metavar="QUESTION=VALUE")
    ck.add_argument("--platforms", default=None, help="where it will be posted: youtube,tiktok")
    ck.add_argument("--file", choices=["orig", "dub"], default=None,
                    help="which file the platform checked")  # fmt: skip
    ck.add_argument("--account", default=None, help="the secondary account that ran the check")
    ck.add_argument("--evidence", default=None, help="the platform's words, as read")
    ck.add_argument("--note", default=None)
    ck.add_argument("--json", action="store_true")
    _common(ck)

    bl = sub.add_parser("billing", help="what the Runpod account spent, per day")
    bl.add_argument("--days", type=int, default=1)

    mc = sub.add_parser(
        "mcp",
        help="the MCP server (stdio) for Claude Code / Claude Desktop (dub.mcp_server)",
        description="Without options: serve MCP on stdio (an MCP client starts it: `uv run "
        "--directory <repo> dub mcp`). --install-desktop adds it to Claude Desktop's config "
        "(a .bak copy is kept); restart Claude Desktop after.",
    )
    mc.add_argument("--install-desktop", action="store_true")
    mc.add_argument("--register", action="store_true",
                    help="remember this checkout for the plugin's launcher")  # fmt: skip
    mc.add_argument("--print-config", action="store_true",
                    help="print the mcpServers entry for any MCP client")  # fmt: skip

    su = sub.add_parser(
        "setup",
        help="check this machine and the Runpod account; create what is missing when asked",
        description="Without flags it only checks. --create-volume rents storage (a monthly "
        "charge, priced before it is created); --claude-token-stdin stores the token printed "
        "by `claude setup-token` as a Runpod secret.",
    )
    su.add_argument("--create-volume", action="store_true")
    su.add_argument("--data-center", default=None, help="for --create-volume, e.g. EU-RO-1")
    su.add_argument("--size-gb", type=int, default=50)
    su.add_argument("--claude-token-stdin", action="store_true")
    su.add_argument(
        "--hf-token-stdin",
        action="store_true",
        help="a Hugging Face read token (gated models) as a Runpod secret",
    )
    _common(su)

    rv = sub.add_parser("review", help="open the review page: listen, fix lines, re-render")
    _video_args(rv)
    _cookie_args(rv)
    rv.add_argument("--port", type=int, default=8765)
    rv.add_argument("--no-browser", action="store_true")
    rv.add_argument("--out-dir", type=Path, default=None)
    _common(rv)

    up = sub.add_parser("up", help="rent the GPU pod and wait until the models are loaded")
    up.add_argument("--gpu", default=None, help='GPU type id, e.g. "NVIDIA A40"')
    up.add_argument("--candidates", action="store_true",
                    help="also install and start the candidate engines' own envs")  # fmt: skip
    up.add_argument("--anywhere", action="store_true",
                    help="rent in any data center without the network volume (the envs and "
                    "models installed on the pod's own disk at boot)")  # fmt: skip
    _common(up)
    dn = sub.add_parser("down", help="terminate the GPU pod (the volume and cache stay)")
    _common(dn)
    st = sub.add_parser("status", help="show the GPU pod and its workers")
    _common(st)

    d = sub.add_parser("demo", help="build a test video + transcript")
    d.add_argument("--out", type=Path, default=Path("demo"))

    doc = sub.add_parser("doctor", help="check providers and print the route matrix")
    doc.add_argument("--profile", default=None)
    _common(doc)

    s = sub.add_parser("schema", help="export JSON Schemas of the data contracts")
    s.add_argument("--out", type=Path, default=Path("schemas"))

    j = sub.add_parser("jobs", help="list jobs in the workspace")
    _common(j)

    g = sub.add_parser("gc", help="delete cache files that no stored result points to")
    g.add_argument("--remote", action="store_true", help="on the GPU pod's network volume")
    g.add_argument("--min-age-min", type=float, default=60, help="keep newer files (default 60)")
    g.add_argument("--dry-run", action="store_true", help="only count")
    g.add_argument(
        "--older-than-hours", type=float, default=None,
        help="also forget audio results stored more than N hours ago (transcripts and "
        "translations stay), freeing their files",
    )  # fmt: skip
    _common(g)

    b = sub.add_parser("bench", help="measure a job: segmentation F1, or where the time goes")
    b.add_argument(
        "what", choices=["seg", "speed"],
        help="seg: sentence segmentation F1; speed: stages, ops, lanes and GPU use",
    )  # fmt: skip
    b.add_argument("target", type=Path, help="a video/audio file, or a job folder to re-score")
    b.add_argument("--golden", type=Path, help="seg: reference, one sentence per line")
    b.add_argument("--to", dest="tgt", default="vi", help="speed: target language (default vi)")
    b.add_argument("--profile", default=None, help="speed: draft | final")
    b.add_argument(
        "--fresh", action="store_true", help="speed: recompute every step (ignore the cache)"
    )
    b.add_argument("--tol", type=int, default=1, help="tolerance in words (default 1)")
    b.add_argument("--from", dest="src", default="auto", help="spoken language")
    b.add_argument("--remote", action="store_true", help="analyse on the GPU pod")
    b.add_argument("--fake", action="store_true", help="fake models (tests only)")
    b.add_argument("--json", type=Path, help="also write the scores to this file")
    b.add_argument(
        "--use",
        action="append",
        default=[],
        help="override routing, e.g. asr.transcribe=whisper_large_v3",
    )
    b.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="PROVIDER.KEY=VALUE",
        help="override a provider parameter for this run, e.g. whisper_large_v3.batch_size=16; "
        "dub.SECTION.KEY=VALUE overrides a dub.yaml setting, e.g. dub.voice.audition=1",
    )
    _common(b)
    return ap


# -------------------------------------------------------------------- commands


def cmd_demo(a) -> int:
    from dub.demo import make_demo

    video, words = make_demo(a.out)
    print(f"video:      {video}")
    print(f"transcript: {words}")
    print(f'next:       dub run "{video}" --to vi --fake')
    return 0


def _opts(a, **over) -> RunOptions:
    return RunOptions(
        video=a.video, tgt=a.tgt, src=a.src, profile=a.profile, remote=a.remote, fake=a.fake,
        use=a.use, params=getattr(a, "param", []), transcript=getattr(a, "transcript", None),
        speakers=getattr(a, "speakers", None), subs_only=getattr(a, "subs_only", False),
        confirm_cast=getattr(a, "confirm_cast", False), config_dir=a.config_dir,
        keep_original_audio=getattr(a, "keep_original_audio", False),
        hardsubs=not getattr(a, "no_hardsubs", False), fresh=getattr(a, "fresh", False),
        keep_audio=getattr(a, "keep_on_pod", True), series=getattr(a, "series", None),
        **over,
    )  # fmt: skip


def cmd_run_many(a, targets: list[str]) -> int:
    """One source, several target languages: the jobs run at the same time and share the
    analysis (phase A runs once: the pod computes each identical call once, single flight)."""
    import copy
    import threading

    ws = Workspace.open(a.workspace.resolve())
    audio_key_for(ws, a.video.resolve())  # extract once, before the jobs start
    results: dict[str, int] = {}
    outs: list = []
    lock = threading.Lock()

    def one(lang: str) -> None:
        b = copy.copy(a)
        b.tgt = lang

        def log(msg: str) -> None:
            with lock:
                print(f"[{lang}] {msg}", flush=True)

        try:
            opts = _opts(b)
            out = run_video(opts, Workspace.open(a.workspace.resolve()), log=log)
            finish(opts, out, a.out_dir, log=log)
            outs.append(out)
            results[lang] = 0
        except Exception as e:  # noqa: BLE001 - report per language, keep the others
            log(f"error: {e}")
            results[lang] = 3

    threads = [threading.Thread(target=one, args=(lang,)) for lang in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not a.keep_on_pod:  # after every language: they share the video's analysis
        forget_on_pod(outs, ws)
    return max(results.values(), default=0)


def _download(url: str, a) -> Path | None:
    """Fetch the video at `url` for a command that needs a file; None if it failed."""
    from dub.fetch import FetchError, fetch

    print(f"[get] downloading {url}", flush=True)
    try:
        got = fetch(url, a.download_dir, cookies=a.cookies,
                    cookies_from_browser=a.cookies_from_browser, quiet=False)  # fmt: skip
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        if e.hint:
            print(f"  what to do: {e.hint}", file=sys.stderr)
        return None
    print(f"[get] saved {got.path}", flush=True)
    return got.path


def _resolve_video(a) -> bool:
    """Download a linked video in place of `a.video`; False if there is no file to work on."""
    if isinstance(a.video, str):
        path = _download(a.video, a)
        if path is None:
            return False
        a.video = path
    if not a.video.exists():
        print(f"error: {a.video} does not exist", file=sys.stderr)
        return False
    return True


def cmd_get(a) -> int:
    from dub.fetch import default_out_dir

    out_dir = (a.download_dir or default_out_dir()).expanduser().resolve()
    if not a.urls:
        from dub.fetch.server import serve_fetch

        return serve_fetch(
            out_dir,
            port=a.port,
            open_browser=not a.no_browser,
            cookies=a.cookies,
            cookies_from_browser=a.cookies_from_browser,
        )
    a.download_dir = out_dir
    failed = sum(_download(u, a) is None for u in a.urls)
    return 1 if failed else 0


def cmd_run_videos(a) -> int:
    """Several videos at once on one pod: while one is analysed (separation, ASR: one at a
    time, dubd gates it), the others are translated (the GPU would wait for the LLM) or voiced."""
    import copy
    import threading

    results: dict[str, int] = {}
    outs: list = []
    lock = threading.Lock()

    def one(i: int, video) -> None:
        b = copy.copy(a)
        b.video = video
        name = Path(str(video)).stem[:24] if not isinstance(video, str) else f"link {i + 1}"

        def log(msg: str) -> None:
            with lock:
                print(f"[{name}] {msg}", flush=True)

        try:
            if not _resolve_video(b):
                results[name] = 2
                return
            opts = _opts(b)
            out = run_video(opts, Workspace.open(a.workspace.resolve()), log=log)
            finish(opts, out, a.out_dir, log=log)
            outs.append(out)
            results[name] = 0
        except Exception as e:  # noqa: BLE001 - report per video, keep the others
            log(f"error: {e}")
            results[name] = 3

    threads = [threading.Thread(target=one, args=(i, v)) for i, v in enumerate(a.video)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not a.keep_on_pod:  # the pod refuses a clean-up while another video is being dubbed
        forget_on_pod(outs, Workspace.open(a.workspace.resolve()))
    failed = [n for n, c in results.items() if c]
    print(f"\n{len(results) - len(failed)} of {len(results)} videos dubbed"
          + (f"; failed: {', '.join(failed)}" if failed else ""))  # fmt: skip
    return max(results.values(), default=0)


def cmd_run(a) -> int:
    if isinstance(a.video, list):
        if len(a.video) > 1:
            if a.confirm_cast or "," in a.tgt or a.out_dir:
                print("error: several videos take one target language, without --confirm-cast "
                      "or --out-dir", file=sys.stderr)  # fmt: skip
                return 2
            return cmd_run_videos(a)
        a.video = a.video[0]
    if not _resolve_video(a):
        return 2
    targets = [t.strip() for t in a.tgt.split(",") if t.strip()]
    if len(targets) > 1:
        if a.confirm_cast:
            print("error: --confirm-cast takes one target language", file=sys.stderr)
            return 2
        return cmd_run_many(a, targets)
    ws = Workspace.open(a.workspace.resolve())
    opts = _opts(a)
    try:
        out = run_video(opts, ws)
    except RoutingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    if a.confirm_cast:
        print("\n" + (out.job_dir / "cast.md").read_text(encoding="utf-8"))
        v, to = a.video, a.tgt
        print(
            "Correct it, then run again without --confirm-cast (the analysis is cached):\n"
            f"  dub edit {v} --to {to} cast S2 gender=female name=Linda\n"
            f"  dub edit {v} --to {to} cast S1>S2 self_term=mẹ other_term=con\n"
            f"  dub run {v} --to {to}"
        )
        return 0
    finish(opts, out, a.out_dir)
    if not a.keep_on_pod:
        forget_on_pod([out], ws)
    return 0


EDIT_HELP = """actions:
  list                      show the edits in effect
  text UNIT "new line"      replace the dubbed line (and lock it)
  regen UNIT                a new take of the same line (next seed)
  speaker UNIT S2           who says the line (picks the cloned voice)
  nudge UNIT START END      move the slot: ms offsets, e.g. -150 200
  split UNIT [AT_MS]        split at the word boundary nearest AT_MS (default: middle)
  merge UNIT                merge with the next unit (same speaker)
  lock UNIT / unlock UNIT   protect the line from automatic rewrites
  original UNIT / dub UNIT  keep the original audio of the line (a song, a laugh) / dub it again
  undo [EDIT_ID]            cancel the latest edit (or the given one)
Then run `dub run ...` (or the review page) again: only what changed is redone.
  cast S2 gender=female name=Linda          correct a speaker in the cast sheet
  cast S1>S2 self_term=mẹ other_term=con    set how S1 and S2 address each other
"""


def cmd_edit(a) -> int:
    ws = Workspace.open(a.workspace.resolve())
    store = EditStore.for_job(ws.root, audio_key_for(ws, a.video.resolve()), a.tgt)
    act, args = a.action, a.args

    def need(n: int) -> None:
        if len(args) < n:
            raise SystemExit(f"error: '{act}' needs {n} argument(s)\n\n{EDIT_HELP}")

    if act == "list":
        for e in store.effective():
            print(
                f"{e.id}  {e.unit_id:<28} {e.field:<10} {json.dumps(e.value, ensure_ascii=False)}"
            )
        return 0
    if act == "undo":
        e = store.undo(args[0] if args else None)
        print("nothing to undo" if e is None else f"undone: {e.value}")
        return 0
    need(1)
    unit = args[0]
    if act == "text":
        need(2)
        e = store.add(unit, "text", " ".join(args[1:]))
    elif act == "regen":
        seeds = [int(x.value) for x in store.effective() if x.unit_id == unit and x.field == "seed"]
        e = store.add(unit, "seed", (seeds[-1] if seeds else 0) + 1)
    elif act == "speaker":
        need(2)
        e = store.add(unit, "speaker", args[1])
    elif act == "nudge":
        need(3)
        e = store.add(unit, "nudge", {"start_ms": int(args[1]), "end_ms": int(args[2])})
    elif act == "split":
        e = store.add(unit, "split", {"at_ms": int(args[1])} if len(args) > 1 else None)
    elif act == "merge":
        e = store.add(unit, "merge_next")
    elif act in ("lock", "unlock"):
        e = store.add(unit, "lock", act == "lock")
    elif act in ("original", "dub"):
        e = store.add(unit, "original", act == "original")
    elif act == "cast":
        # cast S2 gender=female name=Linda      |   cast S1>S2 self_term=mẹ other_term=con
        value: dict = {}
        if ">" in unit:
            value["speaker"], value["listener"] = unit.split(">", 1)
            value["lang"] = a.tgt
        else:
            value["speaker"] = unit
        for kv in args[1:]:
            k, _, v = kv.partition("=")
            value[k.strip()] = int(v) if k.strip() == "since_ms" else v.strip()
        e = store.add("cast", "cast", value)
    else:
        raise SystemExit(f"error: unknown action {act!r}\n\n{EDIT_HELP}")
    print(f"saved {e.field} for {e.unit_id} ({e.id}). Run `dub run` or `dub review` to render.")
    return 0


def cmd_lessons(a) -> int:
    from dub.contracts.v1 import Lesson
    from dub.ops import style

    root = load_config(a.config_dir).root
    if a.action == "list":
        for x in style.load_lessons(root, a.src, a.tgt):
            print(style.render_lesson(x))
        print(f"({style.lessons_path(root, a.src, a.tgt)})")
        return 0
    if a.action == "add":
        if not (a.src_text and a.bad and a.good):
            raise SystemExit("error: add needs --src-text, --bad and --good")
        x = Lesson(
            src=a.src_text,
            bad=a.bad,
            good=a.good,
            why=a.why,
            scene=a.scene,
            video=a.video.name if a.video else None,
            unit_id=a.unit,
            by="reviewer (chat)",
        )
        ok = style.add_lesson(root, a.src, a.tgt, x)
        print("added" if ok else "already there", "->", style.lessons_path(root, a.src, a.tgt))
        return 0
    # harvest: the review page's text edits of this video, against the newest job that has them
    if not a.video:
        raise SystemExit("error: harvest needs the video")
    ws = Workspace.open(a.workspace.resolve())
    edits = [e for e in EditStore.for_job(ws.root, audio_key_for(ws, a.video.resolve()), a.tgt)
             .effective() if e.field == "text"]  # fmt: skip
    if not edits:
        print("no re-written lines for this video")
        return 0
    ids = {e.unit_id for e in edits}
    jobs = sorted((ws.root / "jobs").glob("*/units.json"), key=lambda p: p.stat().st_mtime)
    job = next((p.parent for p in reversed(jobs) if ids <= set(_unit_ids(p))), None)
    if job is None:
        raise SystemExit("error: no job of this video in the workspace")
    n = sum(style.add_lesson(root, a.src, a.tgt, x)
            for x in style.harvest(job, edits, a.video.name))  # fmt: skip
    print(f"{n} new lesson(s) from {len(edits)} edit(s) ({job.name}) ->",
          style.lessons_path(root, a.src, a.tgt))  # fmt: skip
    return 0


def cmd_eval(a) -> int:
    from dub import eval as ev

    cfg = load_config(a.config_dir)
    cases, checks = ev.load_cases(cfg.root, cfg.root.parent)
    if a.cases:
        want = {x.strip() for x in a.cases.split(",") if x.strip()}
        cases = [c for c in cases if c.name in want]
    if not cases:
        raise SystemExit("error: no eval case selected")
    ws = Workspace.open(a.workspace.resolve())

    def run_case(case, file: Path) -> Path:
        def log(msg: str) -> None:
            if msg.startswith(("[pod]", "[laptop]", "[up]")) and "[7/7]" not in msg:
                return  # one line per case, not the whole job log
            print(f"[{case.name}] {msg}", flush=True)

        opts = RunOptions(video=file, tgt=case.to, src=case.src, profile="final", remote=True,
                          config_dir=a.config_dir, params=list(a.param))  # fmt: skip
        out = run_video(opts, ws, log=log)
        print(f"[{case.name}] done: {out.job_dir.name}", flush=True)
        return out.job_dir

    return ev.run_eval(cases, checks, ws, cfg, run_case, save=a.save_baseline,
                       parallel=a.parallel)  # fmt: skip


def cmd_exp(a) -> int:
    from dub import exp, remote

    cfg_dir = a.config_dir or default_config_dir()
    ws_root = a.workspace.resolve()
    try:
        pod_cfg = remote.PodConfig.load(cfg_dir)
        pod_cfg.candidates = pod_cfg.candidates or a.candidates
        state = remote.pod_up(pod_cfg, ws_root, cfg_dir.parent, until="ready")
        api = remote.Runpod(remote.runpod_key())
        code, _ = exp.run(api, state.pod_id, remote.Dubd(state.url, state.token), a.script,
                          a.args, a.fetch, (a.out or ws_root / "exp").resolve())  # fmt: skip
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    print(f"[exp] exit code {code}; the pod stops itself after its idle minutes (or dub down)")
    return code


def cmd_mcp(a) -> int:
    from dub import mcp_server as ms

    if a.register:
        home = Path.home() / ".config" / "ai-dubbing" / "home"
        home.parent.mkdir(parents=True, exist_ok=True)
        home.write_text(str(ms.repo_root()), encoding="utf-8")
        print(f"the ai-dubbing plugin will run {ms.repo_root()} (written to {home})")
    if a.install_desktop or a.print_config:
        import shutil

        uv = shutil.which("uv") or "uv"  # absolute: Claude Desktop may not have the shell's PATH
        entry = {ms.DESKTOP_KEY: ms.desktop_entry(uv, ms.repo_root())}
        if a.print_config:
            print(json.dumps({"mcpServers": entry}, indent=2, ensure_ascii=False))
        if a.install_desktop:
            path = ms.install_desktop(ms.desktop_config_path(), uv, ms.repo_root())
            print(f"added '{ms.DESKTOP_KEY}' to {path}; quit and reopen Claude Desktop")
    if a.register or a.install_desktop or a.print_config:
        return 0
    ms.serve()
    return 0


def cmd_check(a) -> int:
    from dub import checks
    from dub.core.config import default_config_dir
    from dub.ops.media import probe

    cfg = checks.load_rules(a.config_dir or default_config_dir())
    video = a.video.expanduser().resolve()
    if not video.is_file():
        print(f"error: {video} does not exist", file=sys.stderr)
        return 2
    store = checks.Store(a.workspace.resolve())

    def pair(text: str) -> tuple[str, str]:
        key, sep, value = text.partition("=")
        if not sep:
            raise ValueError(f"expected KEY=VALUE, got {text!r}")
        return key.strip(), value.strip()

    try:
        answers = dict(pair(x) for x in a.answer)
        if a.platforms is not None:
            answers["platforms"] = [p.strip() for p in a.platforms.split(",") if p.strip()]
        checks.validate_answers(cfg, answers)
        sets = [(*k.split(".", 1), v) for k, v in map(pair, a.set)]
        clears = [(*k.split(".", 1), None) for k in a.clear]
        for platform, field, value in [*sets, *clears]:
            checks.validate(cfg, platform, field, value)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if answers:
        store.answer(video, answers)
    for platform, field, value in [*sets, *clears]:
        store.set_result(video, platform, field, value, file=a.file, account=a.account,
                         evidence=a.evidence, note=a.note)  # fmt: skip
    try:
        duration = float(probe(video)["format"]["duration"])
    except Exception:  # noqa: BLE001 - the Shorts rule then says so
        duration = None
    rep = checks.report(cfg, store.answers(video), store.record(video), duration)
    if a.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        print(checks.text(rep, cfg))
    return 0


def cmd_ui(a) -> int:
    from dub.ui import server

    if a.shortcut:
        print(f"made {server.make_shortcut()}")
        return 0
    return server.serve(port=a.port, open_browser=not a.no_browser, roots=a.folder)


def cmd_billing(a) -> int:
    from dub import remote

    data = remote.Runpod(remote.runpod_key()).billing("day", max(1, a.days))
    tot = data.get("metadata", {}).get("totals", {})
    parts = {k.removesuffix("Amount"): v for k, v in tot.items() if k.endswith("Amount") and v}
    for rec in data.get("records", []):
        print(f"{rec.get('startTime', '')[:10]}  ${rec.get('totalAmount', 0):.2f}")
    print(f"total ${tot.get('totalAmount', 0):.2f} over {a.days} day(s): "
          + ", ".join(f"{k} ${v:.2f}" for k, v in parts.items() if k != "total"))  # fmt: skip
    return 0


def _secret_input(prompt: str) -> str | None:
    """A token typed at the terminal (not echoed), or piped in, e.g. from the clipboard:
    `powershell -c Get-Clipboard | uv run dub setup --hf-token-stdin` (getpass on Windows reads
    the console, never a pipe). Never printed."""
    if sys.stdin.isatty():
        import getpass

        return getpass.getpass(prompt).strip() or None
    return sys.stdin.readline().strip() or None


def cmd_setup(a) -> int:
    from dub import remote
    from dub import setup as su

    cfg_dir = a.config_dir or default_config_dir()
    repo_root = cfg_dir.parent
    report = su.Report()
    su.local_tools(report)
    su.repo_state(report, repo_root)
    token = None
    if a.claude_token_stdin:
        token = _secret_input("token from `claude setup-token` (not shown): ")
    hf_token = None
    if a.hf_token_stdin:
        hf_token = _secret_input("Hugging Face read token (not shown): ")
    pod_cfg = remote.PodConfig.load(cfg_dir)
    try:
        api = remote.Runpod(remote.runpod_key())
    except remote.RemoteError as e:
        report.add("RUNPOD_API_KEY", False, str(e), "set RUNPOD_API_KEY (Runpod console > "
                   "Settings > API Keys) in your environment")  # fmt: skip
        api = None
    if api is not None:
        su.account(report, api, repo_root, pod_cfg.claude_secret or "claude_code_oauth_token",
                   create_volume=a.create_volume, data_center=a.data_center,
                   size_gb=a.size_gb, claude_token=token, hf_secret=pod_cfg.hf_secret,
                   hf_token=hf_token)  # fmt: skip
    print("\n".join(report.lines()))
    if report.ok:
        print(
            "\nready: `dub up`, then `dub run VIDEO --to vi --remote --profile final`; "
            "`dub eval --save-baseline` once, `dub eval` before changes go to a full video"
        )
    return 0 if report.ok else 1


def _unit_ids(units_json: Path) -> list[str]:
    try:
        return [r["unit"]["id"] for r in json.loads(units_json.read_text(encoding="utf-8"))]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def cmd_review(a) -> int:
    from dub.review.server import serve_review

    if not _resolve_video(a):
        return 2
    ws = Workspace.open(a.workspace.resolve())
    return serve_review(_opts(a, export=False), ws, port=a.port, open_browser=not a.no_browser,
                        out_dir=a.out_dir)  # fmt: skip


def cmd_up(a) -> int:
    from dub import remote

    cfg_dir = a.config_dir or default_config_dir()
    pod_cfg = remote.PodConfig.load(cfg_dir)
    pod_cfg.candidates = pod_cfg.candidates or a.candidates
    pod_cfg.force_anywhere = getattr(a, "anywhere", False)
    try:
        remote.pod_up(
            pod_cfg,
            a.workspace.resolve(),
            cfg_dir.parent,
            gpus=[a.gpu] if a.gpu else None,
        )
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 4
    return 0


def cmd_down(a) -> int:
    from dub import remote

    remote.pod_down(a.workspace.resolve())
    return 0


def cmd_status(a) -> int:
    from dub import remote

    remote.pod_status(a.workspace.resolve())
    return 0


def cmd_doctor(a) -> int:
    cfg = load_config(a.config_dir)
    print(f"config: {cfg.root}\n\nProviders:")
    for pid, m in sorted(cfg.providers.items()):
        why = unavailable_reason(m)
        state = "ok" if why is None else f"unavailable: {why}"
        tag = " (fake)" if m.fake else ""
        print(f"  {pid:<20} {','.join(m.op):<45} {state}{tag}")
    router = Router(cfg, profile=a.profile)
    langs = sorted(lp for lp in cfg.langpacks if lp != "default")
    print(f"\nRoute matrix (profile {router.profile_name}; first provider of the chain):")
    print("  " + "op".ljust(18) + "".join(lang.ljust(16) for lang in langs))
    for op in OP_RESULT:
        cells = []
        for lang in langs:
            try:
                tr = router.route(op, {"src_lang": lang, "tgt_lang": lang})
                cells.append(f"{tr.chain[0]}")
            except RoutingError:
                cells.append("-")
        print("  " + op.ljust(18) + "".join(c[:15].ljust(16) for c in cells))
    print("\n'-' = nothing installed yet for that op (real models arrive in M1). Use --fake.")
    return 0


def cmd_schema(a) -> int:
    out = a.out / SCHEMA_VERSION
    out.mkdir(parents=True, exist_ok=True)
    for model in ALL_MODELS:
        (out / f"{model.__name__}.json").write_text(
            json.dumps(model.model_json_schema(), indent=2), encoding="utf-8"
        )
    print(f"wrote {len(ALL_MODELS)} schemas to {out}")
    return 0


def cmd_gc(a) -> int:
    if a.remote:
        from dub import remote

        state = remote.PodState.load(a.workspace)
        if state is None:
            print("no pod is running (dub up first)", file=sys.stderr)
            return 2
        evict = a.older_than_hours * 3600 if a.older_than_hours is not None else None
        rep = remote.Dubd(state.url, state.token).gc(a.min_age_min * 60, a.dry_run, evict)
    else:
        from dub.store.gc import collect

        evict = a.older_than_hours * 3600 if a.older_than_hours is not None else None
        rep = collect(Workspace.open(a.workspace), min_age_s=a.min_age_min * 60,
                      dry_run=a.dry_run, evict_older_than_s=evict).as_dict()  # fmt: skip
    verb = "would free" if a.dry_run else "freed"
    if rep.get("evicted"):
        print(f"forgot {rep['evicted']} stored audio results")
    print(f"{verb} {rep['freed_mb']} MB: {rep['deleted']} files deleted, {rep['kept']} kept, "
          f"{rep['tmp_deleted']} temp files")  # fmt: skip
    for e in rep["errors"]:
        print("  error:", e)
    return 0


def cmd_bench_speed(a) -> int:
    from dub.bench.speed import analyse, render

    if a.target.is_dir():
        job = a.target
    else:  # a media file: dub it first (cached stages are reused, so bench a fresh run)
        opts = RunOptions(
            video=a.target, tgt=a.tgt, src=a.src, profile=a.profile, remote=a.remote,
            fake=a.fake, config_dir=a.config_dir, use=a.use, fresh=a.fresh, params=a.param,
            keep_audio=not a.fresh,  # a timing run: its audio stays on the pod's own disk
        )  # fmt: skip
        job = run_video(opts, Workspace.open(a.workspace), log=print).job_dir
    media_s = None
    if (job / "tiles.json").exists():
        tiles = json.loads((job / "tiles.json").read_text(encoding="utf-8"))
        items = tiles.get("tiles", tiles) if isinstance(tiles, dict) else tiles
        media_s = max((t["end_ms"] for t in items), default=0) / 1000 or None
    rep = analyse(job, media_s)
    print(render(rep))
    if a.json:
        out = rep.as_dict()
        if (job / "metrics.json").exists():  # quality next to speed, for A/B runs
            out["metrics"] = json.loads((job / "metrics.json").read_text(encoding="utf-8"))
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def cmd_bench(a) -> int:
    from dub.bench.seg import boundary_f1

    if a.what == "speed":
        return cmd_bench_speed(a)
    if a.golden is None:
        print("error: bench seg needs --golden", file=sys.stderr)
        return 2
    if a.target.is_dir() or a.target.suffix == ".json":
        job = a.target if a.target.is_dir() else a.target.parent
    else:  # a media file: run the analysis (phase A) first
        opts = RunOptions(
            video=a.target, tgt="und", src=a.src, remote=a.remote, fake=a.fake,
            analysis_only=True, config_dir=a.config_dir, use=a.use, params=a.param,
        )  # fmt: skip
        job = run_video(opts, Workspace.open(a.workspace), log=print).job_dir
    seg = json.loads((job / "segmentation.json").read_text(encoding="utf-8"))
    scores: dict = {"job": str(job), "lang": seg["lang"]}
    gold = [ln.strip() for ln in a.golden.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pred = [s["text"] for s in seg["sentences"]]
    lang = seg["lang"]
    for tol in sorted({0, a.tol}):
        f = boundary_f1(pred, gold, lang, tol=tol)
        scores[f"tol{tol}"] = f.as_dict()
        print(
            f"sentences (tolerance {tol} word): P {f.precision:.3f}  R {f.recall:.3f}  "
            f"F1 {f.f1:.3f}   ours {f.n_pred}, reference {f.n_gold}"
        )
    lens = [(u["end_ms"] - u["start_ms"]) / 1000 for u in seg["units"]]
    print(
        f"units: {len(lens)}, longest {max(lens, default=0):.1f} s, "
        f"over 15 s: {sum(1 for x in lens if x > 15)}, under 1 s: {sum(1 for x in lens if x < 1)}"
    )
    scores["units"] = len(lens)
    scores["unit_s_max"] = round(max(lens, default=0), 2)
    if a.json:
        a.json.write_text(json.dumps(scores, indent=1), encoding="utf-8")
    return 0


def cmd_jobs(a) -> int:
    ws = Workspace.open(a.workspace)
    for job_id, tgt, profile, status, _ in ws.db.jobs():
        print(f"{job_id:<60} {tgt:<4} {profile:<6} {status}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    a = build_parser().parse_args(argv)
    handler = {
        "up": cmd_up,
        "down": cmd_down,
        "status": cmd_status,
        "run": cmd_run,
        "get": cmd_get,
        "edit": cmd_edit,
        "review": cmd_review,
        "lessons": cmd_lessons,
        "eval": cmd_eval,
        "exp": cmd_exp,
        "billing": cmd_billing,
        "mcp": cmd_mcp,
        "ui": cmd_ui,
        "check": cmd_check,
        "setup": cmd_setup,
        "demo": cmd_demo,
        "doctor": cmd_doctor,
        "schema": cmd_schema,
        "jobs": cmd_jobs,
        "bench": cmd_bench,
        "gc": cmd_gc,
    }[a.cmd]
    return handler(a)


if __name__ == "__main__":
    raise SystemExit(main())
