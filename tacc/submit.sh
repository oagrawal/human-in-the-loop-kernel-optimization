#!/bin/bash
# Submit any command as a batch job on one Lonestar6 GPU node (vLLM started for it; see tacc/job.slurm).
# Run from anywhere; the job runs from the repo root. Log: tacc/logs/<name>-<jobid>.out
# usage: [ALLOC=..] [PARTITION=gpu-a100] [TIME=12:00:00] [NAME=hitl] tacc/submit.sh <cmd...>
#   e.g. MAX_MODEL_LEN=131072 TIME=6:00:00 NAME=exp02 tacc/submit.sh experiments/02_autocomp_qwen36_pilot/run.sh 2 1 23
#        NO_VLLM=1 tacc/submit.sh tacc/check.sh
set -e
source "$(dirname "$0")/env.sh"
[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 2; }
mkdir -p "$REPO/tacc/logs"
cd "$REPO"
exec sbatch -p "$PARTITION" -t "$TIME" ${ALLOC:+-A "$ALLOC"} -J "${NAME:-hitl}" \
  -o "$REPO/tacc/logs/%x-%j.out" "$REPO/tacc/job.slurm" "$@"
