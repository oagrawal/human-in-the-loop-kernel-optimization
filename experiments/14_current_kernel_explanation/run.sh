#!/bin/bash
# Experiment 14: does explaining why the *current* kernel is slow make the agent find faster kernels?
# L2 #25 (Conv2d + min + tanh + tanh), GPT-6 Luna, four arms, one GPU per run (mew2, 4x A100 80GB):
#   control                     record of tried steps (what was tried + latency); no current-kernel block
#   current_raw                 + the current kernel's Nsight Compute numbers (AUTOCOMP_CURRENT=raw)
#   current_explained           + the same numbers as reasons (AUTOCOMP_CURRENT=explained)
#   current_explained_solcode   current_explained, but GPT-6.2 Sol (low effort) writes the code (AUTOCOMP_CODE_MODELS)
#   current_explained_history   + the record's entries explained by time too (experiment 12's attributed record; not in
#                               the default run: experiments 11-12 found no gain from explaining history)
# Runs experiment 11's run.sh (same settings as experiments 11-12) with experiment 10's speed-of-light file for L2 #25.
# usage: run.sh                                     ARMS x SEEDS (default: the 4 arms below, seed 14: one wave)
#        SEEDS=14 ITERS=4 BEAM=2 PLANS=2 BUDGET_USD=0.75 OUT=<dir> run.sh      smoke test (4 runs, ~45 min)
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$HERE/results"
TENSORS=$HERE/results/tensors.json   # the problem's tensor sizes, from its reference code (no GPU)
[ -s "$TENSORS" ] || "$REPO/envs/kb/bin/python" "$REPO/scripts/tensor_sizes.py" --out "$TENSORS" --problem 2:25 > /dev/null
ARMS=(${ARMS:-control current_raw current_explained current_explained_solcode})
RUNS=(); k=0
for s in ${SEEDS:-14}; do   # rotate the arm order each seed, so no arm always gets the same GPU (run i -> GPU i % 4)
  for j in "${!ARMS[@]}"; do RUNS+=("2:25:${ARMS[$(((j + k) % ${#ARMS[@]}))]}:$s"); done; k=$((k + 1))
done
OUT=${OUT:-$HERE/runs} PREFIX=autocomp14 SOL_FILE=$REPO/experiments/10_verified_notes/results/sol_mew2.json \
AUTOCOMP_TENSORS=$TENSORS exec "$REPO/experiments/11_explainable_record/run.sh" "${RUNS[@]}"
