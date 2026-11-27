#!/bin/bash
# TACC version of scripts/kb.sh: same interface, Apptainer instead of Docker.
# Runs a command from KernelBench/ inside the CUDA image with envs/kb on PATH, seeing only <gpus>.
# usage: tacc/kb.sh <gpus> <cmd...>       e.g. tacc/kb.sh 2 python scripts/eval_from_generations.py ...
# scripts/kb.sh forwards here automatically on TACC, so experiments/*/run.sh work unchanged.
set -e
source "$(dirname "$0")/env.sh"
GPUS=$1; shift
mkdir -p "$ENVS/home" "$ENVS/tmp"
# Forward the same variables as scripts/kb.sh. Passed with `env` (not --env) so values may contain commas.
VARS=()
for v in $(compgen -e | grep -E '^(KERNELBENCH_|AUTOCOMP_|KB_|WANDB_MODE$)'); do
  VARS+=("$v=${!v}")
done
# API keys go through Apptainer's environment, never the command line (visible to other users in `ps`)
[ -n "${OPENAI_API_KEY:-}" ] && export APPTAINERENV_OPENAI_API_KEY="$OPENAI_API_KEY"
[ -n "${ANTHROPIC_API_KEY:-}" ] && export APPTAINERENV_ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY"
[ -n "${GOOGLE_API_KEY:-}" ] && export APPTAINERENV_GOOGLE_API_KEY="$GOOGLE_API_KEY"
[ -n "${GEMINI_API_KEY:-}" ] && export APPTAINERENV_GEMINI_API_KEY="$GEMINI_API_KEY"
exec apptainer exec --nv --cleanenv --home "$ENVS/home" "${BINDS[@]}" --pwd "$REPO/KernelBench" "$CUDA_SIF" \
  env CUDA_VISIBLE_DEVICES="$GPUS" TMPDIR="$ENVS/tmp" PATH="$ENVS/kb/bin:/usr/local/cuda/bin:/usr/bin:/bin" \
  CUDA_HOME=/usr/local/cuda TORCH_EXTENSIONS_DIR="$ENVS/tmp/torch_ext" TORCHINDUCTOR_CACHE_DIR="$ENVS/tmp/inductor_cache" \
  HOSTED_VLLM_API_BASE="$VLLM_URL" HOSTED_VLLM_API_KEY=EMPTY VLLM_API_BASE="$VLLM_URL" \
  "${VARS[@]}" "${COMPAT[@]}" "$@"
