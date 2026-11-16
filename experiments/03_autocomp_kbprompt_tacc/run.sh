#!/bin/bash
# Experiment 03: AutoComp beam search with KernelBench's prompt (AUTOCOMP_KB_PROMPT=1) and the GPU-arch fix,
# on TACC Lonestar6 (A100 40GB). Same search size, sampling and limits as experiment 02.
# Needs vLLM up with a 131K context. On TACC, run it as a job (starts vLLM for you):
#   MAX_MODEL_LEN=131072 TIME=02:00:00 NAME=exp03 tacc/submit.sh experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23
# usage: run.sh <gpu> <level> <id> [<gpu> <level> <id> ...]     (one search per eval GPU at a time)
# Each problem gets its own folder runs/L<level>_<id>/ (search.log, generations.jsonl, autocomp_output/,
# eval_outputs/, trace/). Copy it to results/ without build/ (see README).
# RESUME=1 continues a cut-off run in its folder: AutoComp reloads every finished round (candidates-iter-N/) and
# redoes the unfinished one from scratch (new LLM samples). The log is appended to.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}; mkdir -p "$OUT"
# Same sampling / output cap / timeout as experiments 01 and 02 (applied by LOCAL PATCH in autocomp llm_utils.py)
export AUTOCOMP_TEMPERATURE=0.6 AUTOCOMP_TOP_P=1.0 AUTOCOMP_TOP_K=50 AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
# Same search as experiment 02: 2 translate-to-CUDA rounds + 2 optimize rounds, beam 2, 4 plans
export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-4} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-2} AUTOCOMP_TRANSLATE_SCORE=0
export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-2} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-4}
# New vs experiment 02: KernelBench's one-shot instructions + worked example in the code prompt, no Triton menu
# item; kernels compiled for the A100 (experiment 02 compiled for KernelBench's default, Ada).
export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled
RUNS=()
while [ $# -ge 3 ]; do
  G=$1 L=$2 P=$3; shift 3
  R=$OUT/L${L}_$P
  if [ "${RESUME:-0}" != 1 ] && [ -e "$R/autocomp_output" ]; then echo "$R already has a run; move it away or set RESUME=1"; exit 1; fi
  mkdir -p "$R"
  if [ "${RESUME:-0}" = 1 ]; then echo "=== $(date '+%F %T') RESUME" >> "$R/search.log"; fi
  KB_BUILD_DIR=$R/build AUTOCOMP_OUTPUT_DIR=$R/autocomp_output AUTOCOMP_EVAL_DIR=$R/eval_outputs \
  AUTOCOMP_RUN_TAG=L${L}_$P AUTOCOMP_GEN_LOG=$R/generations.jsonl KB_NAME=autocomp03_L${L}_$P \
    "$REPO/scripts/kb.sh" "$G" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $L $P" \
    >> "$R/search.log" 2>&1 &
  RUNS+=("$R")
done
wait
for R in "${RUNS[@]}"; do python3 "$REPO/scripts/autocomp_trace.py" "$R" || true; done
