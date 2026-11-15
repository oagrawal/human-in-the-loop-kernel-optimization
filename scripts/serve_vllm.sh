#!/bin/bash
# Serve Qwen3.6-35B-A3B (BF16) with vLLM 0.33.0 on two GPUs at http://127.0.0.1:8000/v1 (model name "default").
# usage: [MAX_MODEL_LEN=65536] scripts/serve_vllm.sh [gpus=0,1]     stop: docker stop qwen36-vllm
# MAX_MODEL_LEN = context window (prompt + output). Experiment 01 used 65536; the model supports 262144.
# First run downloads the weights (~67 GB) into .hf_cache/. Loading takes ~5-15 min; ready when
#   curl -sf http://127.0.0.1:8000/v1/models  succeeds.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
HF=${HF_CACHE:-$REPO/.hf_cache}
GPUS=${1:-0,1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
mkdir -p "$HF/home" "$HF/tmp" "$HF/logs"
docker rm -f qwen36-vllm >/dev/null 2>&1 || true
docker run -d --name qwen36-vllm --gpus "\"device=$GPUS\"" --ipc=host --network host -u "$(id -u):$(id -g)" \
  -v "$HF:/hf" -e HF_HOME=/hf -e HOME=/hf/home -e TMPDIR=/hf/tmp \
  -e XDG_CACHE_HOME=/hf/home/.cache -e VLLM_CACHE_ROOT=/hf/home/.cache/vllm \
  --entrypoint bash vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e \
  -c "vllm serve Qwen/Qwen3.6-35B-A3B --served-model-name default Qwen/Qwen3.6-35B-A3B --reasoning-parser qwen3 \
      --tensor-parallel-size 2 --max-model-len $MAX_MODEL_LEN --host 0.0.0.0 --port 8000 >> /hf/logs/qwen36_vllm.log 2>&1"
echo "started qwen36-vllm on GPUs $GPUS (context $MAX_MODEL_LEN); log: $HF/logs/qwen36_vllm.log"
