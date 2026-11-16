#!/bin/bash
#SBATCH -J hitl
#SBATCH -N 1
#SBATCH -n 1
# Generic job: start vLLM on this node, run the given command, stop vLLM. Submit it with tacc/submit.sh,
# which sets partition, time, allocation and the log path. The environment of the submitting shell is
# passed through (sbatch default), so e.g. MAX_MODEL_LEN=131072 EVAL_GPUS=2 reach the job.
#   NO_VLLM=1   skip vLLM (eval-only jobs: all 3 GPUs free)
set -u
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO"
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname -s): $*"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
if [ -z "${NO_VLLM:-}" ]; then
  trap 'tacc/serve_vllm.sh stop' EXIT
  tacc/serve_vllm.sh start || exit 1
fi
"$@"
status=$?
echo "$(date '+%F %T') command exit=$status"
exit $status
