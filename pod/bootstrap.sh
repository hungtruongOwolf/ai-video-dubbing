#!/usr/bin/env bash
# Start command of the dubbing pod. Idempotent: everything heavy (uv, Python, ffmpeg, worker
# envs, model weights) is cached on the network volume, so only the first boot is slow.
set -uo pipefail
ROOT=${DUB_ROOT:-/workspace/dub}
mkdir -p "$ROOT"/bin "$ROOT"/logs "$ROOT"/envs
# M19 (PodConfig.software_on_volume false): the software on the pod's own disk (ROOT), the
# workspace on the network volume: ws is a link to it, so every path under ROOT stays the same
if [ -n "${DUB_VOLUME_WS:-}" ] && [ ! -e "$ROOT/ws" ]; then
  mkdir -p "$DUB_VOLUME_WS" && ln -s "$DUB_VOLUME_WS" "$ROOT/ws"
fi
# The model weights (~11 GB, big files: the volume reads them fast) stay on the volume too, so
# only the first boot downloads them. On the pod's own disk every boot downloaded them again,
# six workers at once; on an RTX 4090 in EU-RO-1 (2026-12-04) Hugging Face's transfers crawled
# ("connection struggling", a file still for minutes) and the TTS worker never finished loading.
if [ -n "${DUB_VOLUME_WS:-}" ]; then
  for d in hf models; do
    V="$(dirname "$DUB_VOLUME_WS")/$d"
    [ -e "$ROOT/$d" ] || { mkdir -p "$V" && ln -s "$V" "$ROOT/$d"; }
  done
fi
# (the re-executed copy below is already logged by the first one)
[ -n "${DUB_BOOTSTRAP_FROM_REPO:-}" ] || exec > >(tee -a "$ROOT/logs/bootstrap.log") 2>&1
echo "== bootstrap $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-local} ref=${DUB_REF:-main}"

# The uv cache lives on the volume and venvs hold symlinks into it (see pod/setup_env.sh):
# one copy of torch for all worker envs. Never clean or prune this cache.
export UV_CACHE_DIR=${DUB_UV_CACHE:-$ROOT/uv-cache} UV_PYTHON_INSTALL_DIR=$ROOT/python UV_LINK_MODE=symlink
export HF_HOME=$ROOT/hf DUB_HF_CACHE=$ROOT/hf/hub DUB_MODELS=$ROOT/models
export PATH=$ROOT/bin:$HOME/.local/bin:$PATH
fail() { echo "!! bootstrap failed: $*"; sleep infinity; }  # keep the pod up so logs can be read

# 1. uv (Python package manager)
if [ ! -x "$ROOT/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh \
    || fail "uv install"
fi

# 2. ffmpeg: static build (includes librubberband for high-quality time stretch)
if [ ! -x "$ROOT/bin/ffmpeg" ]; then
  tmp=$(mktemp -d)
  if curl -L --fail -s -o "$tmp/ff.tar.xz" \
      https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
     && tar -xJf "$tmp/ff.tar.xz" -C "$tmp"; then
    cp "$tmp"/ffmpeg-*-static/ffmpeg "$tmp"/ffmpeg-*-static/ffprobe "$ROOT/bin/"
  else
    echo "static ffmpeg download failed, falling back to apt"
    apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null || fail "ffmpeg"
  fi
  rm -rf "$tmp"
fi

# 3. code at the exact commit the laptop asked for
REPO_URL=${DUB_REPO:-https://github.com/hungtruongOwolf/ai-video-dubbing.git}
# M19: only the commit asked for (a full clone is ~330 MB of history; a pod with its software on
# its own disk clones at every boot)
if [ ! -d "$ROOT/repo/.git" ]; then
  git init --quiet "$ROOT/repo" && git -C "$ROOT/repo" remote add origin "$REPO_URL"     || fail "git init"
fi
git -C "$ROOT/repo" fetch --quiet --depth 1 origin "${DUB_REF:-main}" || fail "git fetch"
git -C "$ROOT/repo" checkout --quiet --force FETCH_HEAD || fail "git checkout ${DUB_REF:-}"
# The pod's start command fetched this script at the ref the pod was created with; go on with
# the copy of the commit just checked out, so bootstrap changes reach running pods too.
if [ -z "${DUB_BOOTSTRAP_FROM_REPO:-}" ]; then
  export DUB_BOOTSTRAP_FROM_REPO=1
  exec bash "$ROOT/repo/pod/bootstrap.sh"
fi

# 4. the core env runs dubd; worker envs are installed by dubd in the background
bash "$ROOT/repo/pod/setup_env.sh" core || fail "core env"

# 5. Claude Code CLI for the LLM steps, only when a subscription token is provided. Installed
# in the background (M19): a new container downloads it every time, and the first LLM call of
# a job comes minutes after dubd answers; claude_cli waits while the marker file exists.
if [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && ! command -v claude >/dev/null; then
  export DUB_CLAUDE_INSTALLING=/tmp/claude-installing
  touch "$DUB_CLAUDE_INSTALLING"
  ( curl -fsSL https://claude.ai/install.sh | bash > /tmp/claude-install.log 2>&1       || echo "claude CLI install failed (translation will fail)" >> /tmp/claude-install.log
    rm -f "$DUB_CLAUDE_INSTALLING" ) &
fi
unset ANTHROPIC_API_KEY  # never bill an API key instead of the subscription

export DUB_ROOT=$ROOT DUB_REPO_DIR=$ROOT/repo
# Hugging Face download locks live on the network volume. A download cut by a container
# restart leaves its lock held for good (the volume keeps the dead holder's lock), and the
# next worker waits on it forever. Nothing is running yet, so every lock is stale here.
rm -rf "$ROOT/hf/hub/.locks"
# M6 experiment (pod.local.yaml: mps: true): CUDA MPS lets the worker processes share the GPU
# concurrently instead of time-slicing it. Every CUDA process started below inherits it.
if [ "${DUB_MPS:-0}" = "1" ] && command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && echo "== CUDA MPS daemon started" || echo "== CUDA MPS failed to start"
fi
# M19: dubd runs a job's CPU steps (ffmpeg, numpy) side by side, as many as the CPU quota
# allows (dub.core.cpus): one BLAS/OpenMP thread each, not one per host core in sight. The
# model workers get their own counts (dub.pod.envs).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# M19: the store's fast tier on the container disk (dub.store.cas): a job's files and results
# are written here and copied to the volume after the job; a write on the volume took ~30 ms.
# dubd and the workers it starts share it.
export DUB_LOCAL_STORE=${DUB_LOCAL_STORE:-/dub-local}
mkdir -p "$DUB_LOCAL_STORE"
echo "== starting dubd"
exec "$ROOT/envs/core/bin/python" -m dub.pod
