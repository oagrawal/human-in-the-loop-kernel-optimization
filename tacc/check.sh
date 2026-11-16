#!/bin/bash
# Smoke test after tacc/setup.sh, on a GPU node (idev, or: NO_VLLM=1 tacc/submit.sh tacc/check.sh).
# Checks: driver, Apptainer, envs/kb (torch + a load_inline kernel), envs/autocomp.
#   CHECK_VLLM=1 also starts vLLM (5-15 min), sends one short chat request, and stops it
#   (if vLLM is already up, e.g. inside a tacc/submit.sh job, it is only queried).
set -e
source "$(dirname "$0")/env.sh"
GPU=${CHECK_GPU:-2}

echo "--- driver"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$DRV" -ge 580 ] || echo "note: driver $DRV < 580 (CUDA 13 needs 580); relying on CUDA forward compat (CUDA_COMPAT=$CUDA_COMPAT)"
echo "--- forward-compat libs in images"
for s in "$CUDA_SIF" "$VLLM_SIF"; do echo "$(basename "$s"): $(apptainer exec "$s" ls /usr/local/cuda/compat 2>&1 | tr '\n' ' ')"; done

echo "--- apptainer: $(apptainer --version)"
ls -lh "$CUDA_SIF" "$VLLM_SIF"

echo "--- envs/kb on GPU $GPU"
"$REPO/tacc/kb.sh" "$GPU" python "$REPO/tacc/check_cuda.py"

echo "--- envs/autocomp"
"$REPO/tacc/kb.sh" "$GPU" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -c 'import autocomp; print(\"autocomp import ok\")'"

if [ -n "${CHECK_VLLM:-}" ]; then
  echo "--- vLLM"
  started=
  if ! "$REPO/tacc/serve_vllm.sh" status >/dev/null 2>&1; then
    "$REPO/tacc/serve_vllm.sh" start; started=1
  fi
  curl -sf "$VLLM_URL/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"default","messages":[{"role":"user","content":"Reply with the single word: ok"}],"max_tokens":2000,"temperature":0.6}' \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print("vLLM answer:", r["choices"][0]["message"]["content"].strip()[:200]); print("usage:", r["usage"])'
  [ -n "$started" ] && "$REPO/tacc/serve_vllm.sh" stop
fi
echo "--- all checks passed"
