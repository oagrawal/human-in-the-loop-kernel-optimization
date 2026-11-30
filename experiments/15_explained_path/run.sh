#!/bin/bash
# Experiment 15: do model-written, checked explanations of what each step did help the agent, on top of the raw numbers?
# L2 #25, GPT-6 Luna, seed 14 (the same seed as experiment 14's current_raw), one GPU per arm (mew2, 4x A100 80GB):
#   current_raw      experiment 14's raw arm: the current kernel's Nsight numbers + experiment 11's control record
#   path_unchecked   + the explainer's explanation of each step on the path to the current kernel, as written
#   path_checked     + the same, keeping only claims the checker verified (with evidence)
#   tree_checked     + checked explanations on every correct step shown (branches off the path too)
# Runs experiment 11's run.sh (same settings), experiment 10's speed-of-light file, experiment 14's tensor sizes.
# usage: run.sh            smoke test: ITERS=3 BEAM=1 PLANS=2 BUDGET_USD=0.3 OUT=<dir> run.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
ARMS=(${ARMS:-current_raw path_unchecked path_checked tree_checked})
RUNS=(); for a in "${ARMS[@]}"; do RUNS+=("2:25:$a:${SEED:-14}"); done
OUT=${OUT:-$HERE/runs} PREFIX=autocomp15 SOL_FILE=$REPO/experiments/10_verified_notes/results/sol_mew2.json \
AUTOCOMP_TENSORS=$REPO/experiments/14_current_kernel_explanation/results/tensors.json \
  exec "$REPO/experiments/11_explainable_record/run.sh" "${RUNS[@]}"
