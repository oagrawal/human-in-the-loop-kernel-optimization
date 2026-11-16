#!/bin/bash
# One-time TACC setup: Apptainer images, Python envs (envs/kb, envs/autocomp), and the model weights.
# Run inside an idev session (TACC discourages heavy work on login nodes):
#   idev -p gpu-a100-dev -N 1 -t 2:00:00
#   tacc/setup.sh                 # all steps; each one skips work already done
#   tacc/setup.sh images envs     # or pick steps: images envs model
# Needs ~110 GB in $WORK (weights 67 GB, envs ~20 GB, images ~20 GB).
set -e
source "$(dirname "$0")/env.sh"
STEPS=${*:-images envs model}
step() { [[ " $STEPS " == *" $1 "* ]]; }
UV_VERSION=0.11.26
mkdir -p "$SIF_DIR" "$ENVS/bin" "$ENVS/home" "$HF/home" "$HF/tmp" "$HF/logs" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# Apptainer rejects "name:tag@digest"; the digest alone pins the same image, so drop the tag.
by_digest() { local name=${1%@*}; echo "${name%:*}@${1#*@}"; }
# Pull to a .part file and rename when done, so a job killed mid-pull never leaves a broken .sif behind.
pull() { [ -f "$1" ] || { rm -f "$1.part"; apptainer pull "$1.part" "docker://$(by_digest "$2")" && mv "$1.part" "$1"; }; }
if step images; then
  pull "$CUDA_SIF" "$CUDA_IMAGE"
  pull "$VLLM_SIF" "$VLLM_IMAGE"
  echo "images ok: $(ls "$SIF_DIR")"
fi

# Run uv inside the CUDA image, like scripts/setup_kb_env.sh does with Docker.
in_cuda() {
  apptainer exec --cleanenv --home "$ENVS/home" "${BINDS[@]}" --pwd "$REPO" "$CUDA_SIF" \
    env UV_CACHE_DIR="$ENVS/uv_cache" UV_PYTHON_INSTALL_DIR="$ENVS/uv_python" "$@"
}
if step envs; then
  if [ ! -x "$ENVS/bin/uv" ]; then
    curl -LsSf "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
      | tar -xz -C "$ENVS/bin" --strip-components=1
  fi
  # envs/kb: KernelBench from its lockfile (Python 3.10, torch 2.14.1+cu130)
  in_cuda UV_PROJECT_ENVIRONMENT="$ENVS/kb" bash -c "cd KernelBench && '$ENVS/bin/uv' sync --frozen --extra gpu"
  # envs/autocomp: AutoComp, editable (as in experiments/02 README)
  [ -x "$ENVS/autocomp/bin/python" ] || in_cuda "$ENVS/bin/uv" venv --python 3.10 "$ENVS/autocomp"
  in_cuda VIRTUAL_ENV="$ENVS/autocomp" "$ENVS/bin/uv" pip install -e autocomp
  echo "envs ok"
fi

if step model; then
  apptainer exec --cleanenv --home "$HF/home" "${BINDS[@]}" "$VLLM_SIF" env HF_HOME="$HF" \
    python3 -c "from huggingface_hub import snapshot_download as d; print(d('$MODEL'))"
  echo "model ok: $MODEL in $HF"
fi
