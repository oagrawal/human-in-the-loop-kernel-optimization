# Shared settings for the TACC (Lonestar6) scripts. Sourced by every tacc/*.sh; override any value from the
# environment, e.g.  ALLOC=CCR25xxx PARTITION=gpu-a100-dev tacc/submit.sh ...
# Lonestar6 gpu-a100 node: 3x A100 40GB, 128 CPU cores. Default layout: vLLM on GPUs 0,1 (TP=2), eval on GPU 2.

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ENVS=${KB_ENVS:-$REPO/envs}                 # Python envs, uv, Apptainer images (gitignored)
HF=${HF_CACHE:-$REPO/.hf_cache}             # model weights (~67 GB) + vLLM caches/logs (gitignored)
SIF_DIR=$ENVS/sif

# Slurm
ALLOC=${ALLOC:-CCR26069}                    # TACC project/allocation charged for jobs
PARTITION=${PARTITION:-gpu-a100}            # gpu-a100 (48 h max), gpu-a100-dev (2 h), gpu-a100-small (1 GPU)
TIME=${TIME:-12:00:00}

# Same pinned images as scripts/kb.sh and scripts/serve_vllm.sh (x86_64)
CUDA_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87
VLLM_IMAGE=vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
CUDA_SIF=$SIF_DIR/cuda-13.3.1-devel.sif
VLLM_SIF=$SIF_DIR/vllm-openai-0.33.0.sif

# vLLM
MODEL=${MODEL:-Qwen/Qwen3.6-35B-A3B}
VLLM_GPUS=${VLLM_GPUS:-0,1}
VLLM_TP=${VLLM_TP:-2}
VLLM_PORT=${VLLM_PORT:-8000}
VLLM_URL=${VLLM_URL:-http://127.0.0.1:$VLLM_PORT/v1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}       # exp 01: 65536; AutoComp search needs 131072
# At vLLM's default (512 concurrent sequences, CUDA graphs captured up to batch 512) graph capture runs out of
# memory on 2x 40GB: the model takes 32.8 GiB per GPU. We never send more than 32 requests at once (exp 01: 32).
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:---max-num-seqs 32}

# Lonestar6's driver (570, CUDA 12.8) is older than our CUDA 13 images need (>= 580). A100s support NVIDIA's
# forward compatibility: load the newer libcuda from the image's /usr/local/cuda/compat. CUDA_COMPAT=0 turns it off.
CUDA_COMPAT=${CUDA_COMPAT:-1}
if [ "$CUDA_COMPAT" = 1 ]; then
  # Run inside the container before the real command: prepend the compat libs to the container's LD_LIBRARY_PATH.
  COMPAT=(bash -c 'if [ -d /usr/local/cuda/compat ]; then export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; else echo "CUDA_COMPAT: no /usr/local/cuda/compat in image" >&2; fi; exec "$@"' _)
else
  COMPAT=()
fi

# Apptainer's download cache goes to $SCRATCH (kept across jobs, not counted against the $WORK quota).
# Image builds (unpack + squash, millions of small files) go to the node's local disk: much faster than $SCRATCH.
TMP_ROOT=${SCRATCH:-$REPO/envs}/hitl_tmp
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$TMP_ROOT/apptainer_cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/$USER/apptainer_tmp}

# Bind the repo plus $WORK and $SCRATCH, so paths look the same inside and outside the containers.
BINDS=(-B "$REPO")
for d in "${WORK:-}" "${SCRATCH:-}"; do [ -n "$d" ] && [ -d "$d" ] && BINDS+=(-B "$d"); done

if ! command -v apptainer >/dev/null 2>&1; then
  module load tacc-apptainer >/dev/null 2>&1 || module load apptainer >/dev/null 2>&1 || true
fi
