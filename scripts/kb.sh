#!/bin/bash
# Run a command from KernelBench/ inside the CUDA container, using the envs/kb Python env.
# usage: scripts/kb.sh <gpus> <cmd...>      e.g. scripts/kb.sh 2,3 python scripts/eval_from_generations.py ...
# Forwards KERNELBENCH_*, AUTOCOMP_*, KB_*, WANDB_MODE, OPENAI_API_KEY env vars (by name: values never appear in the command line). Set KB_NAME to name the container (so it can be killed).
# On TACC (no Docker) this hands off to tacc/kb.sh, which does the same with Apptainer.
if [ -n "${TACC_SYSTEM:-}" ] || ! command -v docker >/dev/null 2>&1; then exec "$(dirname "$0")/../tacc/kb.sh" "$@"; fi
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
ENVS=${KB_ENVS:-$REPO/envs}
IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87
GPUS=$1; shift
# One temp dir per container: nvcc names its temp files by process id, and fresh containers reuse the same ids, so
# containers sharing one TMPDIR overwrite each other's files mid-compile (experiment 13's coding test).
TMP="$ENVS/tmp/${KB_NAME:-pid$$}"
mkdir -p "$ENVS/home" "$TMP"
PASS=()
for v in $(compgen -e | grep -E '^(KERNELBENCH_|AUTOCOMP_|KB_|WANDB_MODE$|OPENAI_API_KEY$)'); do PASS+=(-e "$v"); done
exec docker run --rm ${KB_NAME:+--name "$KB_NAME"} --gpus "\"device=$GPUS\"" --ipc=host --network host --log-driver none \
  -u "$(id -u):$(id -g)" -v "$REPO:$REPO" -w "$REPO/KernelBench" \
  -e HOME="$ENVS/home" -e TMPDIR="$TMP" -e PATH="$ENVS/kb/bin:/usr/local/cuda/bin:/usr/bin:/bin" -e CUDA_HOME=/usr/local/cuda \
  -e TORCH_EXTENSIONS_DIR="$ENVS/tmp/torch_ext" -e TORCHINDUCTOR_CACHE_DIR="$ENVS/tmp/inductor_cache" \
  -e HOSTED_VLLM_API_BASE=http://127.0.0.1:8000/v1 -e HOSTED_VLLM_API_KEY=EMPTY \
  "${PASS[@]}" \
  "$IMAGE" "$@"
