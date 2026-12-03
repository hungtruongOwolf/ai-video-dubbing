#!/bin/bash
# M19 (2026-12-03): an env for OmniVoice's FlashInfer path, on the pod's container disk (the
# network volume's quota had no room: this env is ~11.7 GB), then the probe and its measures.
#
# What it took on the RTX PRO 4500 Blackwell (sm_120):
# - OmniVoice at the FlashInfer commit (2026-07-30, master; PyPI 0.2.1 has no FlashInfer);
# - torch 2.8.0 built for CUDA 12.9 and FlashInfer's prebuilt kernels for 12.9: with CUDA
#   12.8 FlashInfer refuses sm_120 ("SM 12.x requires CUDA >= 12.9");
# - CUDA_HOME pointing nowhere: FlashInfer reads the CUDA version from $CUDA_HOME/bin/nvcc
#   (12.8 in the pod image) before torch.version.cuda, and the prebuilt kernels need no nvcc.
#
# Pod (workers running for the measures):
#   bash experiments/tts_flashinfer_env.sh ../ws/jobs/<drama job>
set -e
JOB=${1:?job dir}
export UV_CACHE_DIR=/root/uv-cache HF_HOME=/workspace/dub/hf
UV=/workspace/dub/bin/uv
OUT=/workspace/dub/experiments/fi/out
if [ ! -x /root/fi-env/bin/python ]; then
  $UV venv /root/fi-env --python 3.12
  $UV pip install --python /root/fi-env/bin/python \
    "omnivoice @ git+https://github.com/k2-fsa/OmniVoice@28bc0889d92110491d726a9c79f26a895db5a074" \
    soundfile numpy flashinfer-python==0.6.15.post1
  $UV pip install --python /root/fi-env/bin/python torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu129 --reinstall-package torch --reinstall-package torchaudio
  $UV pip install --python /root/fi-env/bin/python "flashinfer-jit-cache==0.6.15.post1+cu129" \
    --extra-index-url https://flashinfer.ai/whl/cu129/
fi
CUDA_HOME=/nonexistent /root/fi-env/bin/python experiments/tts_flashinfer.py "$JOB" $OUT 64 16 16
DUB_ROOT=/workspace/dub ../envs/core/bin/python experiments/tts_flashinfer_measure.py "$JOB" $OUT
