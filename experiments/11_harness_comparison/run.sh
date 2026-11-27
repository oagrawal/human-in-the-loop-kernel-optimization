#!/bin/bash
# Experiment 11: Untested multi-difficulty searches (L1 #40, L2 #21, L3 #8) + cross-harness evaluation.
#
# Steps:
#   1. sol.json on GPU 0 (idle) for L1 #40, L2 #21, L3 #8, plus existing L1 #88, L2 #25, L2 #26
#   2. AutoComp searches (exp 08 settings: GPT-6 Luna, KB_ANTIHACK=1, HW_FACTS, NCU, predictions)
#      in parallel across TACC's 3 GPUs: GPU 0 -> L1 #40, GPU 1 -> L2 #21, GPU 2 -> L3 #8
#   3. Cross-harness evaluation (harness_eval.py) on all new + existing best kernels:
#      kb_upstream vs kb_antihack vs process-isolated baselines (eager, TF32 eager, compile, cold-L2)
#   4. Summary table -> $OUT/summary.md
#
# Modes:
#   Full run:     NO_VLLM=1 TIME=6:00:00 NAME=exp11 tacc/submit.sh experiments/11_harness_comparison/run.sh
#   Smoke (idev): SMOKE=1 experiments/11_harness_comparison/run.sh   (3 rounds, beam 2, 2 plans, L1 #40 only)
#   Eval-only:    SKIP_SEARCH=1 experiments/11_harness_comparison/run.sh  (no LLM calls, existing best kernels only)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
export OUT=${OUT:-$HERE/runs}
export SOL=${SOL:-$OUT/sol.json}
mkdir -p "$OUT"

if [ "${SMOKE:-0}" = 1 ]; then
  export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-3}
  export AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-1}
  export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-2}
  export AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-2}
  export BUDGET_USD=${BUDGET_USD:-0.50}
  SEARCH_ARGS=(0 1 40)
  SOL_PROBLEMS=(--problem 1:40 --problem 1:88 --problem 2:25 --problem 2:26)
else
  export BUDGET_USD=${BUDGET_USD:-6}
  SEARCH_ARGS=(0 1 40 1 2 21 2 3 8)
  SOL_PROBLEMS=(--problem 1:40 --problem 2:21 --problem 3:8 --problem 1:88 --problem 2:25 --problem 2:26)
fi

if [ ! -s "$SOL" ]; then
  "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" \
    --out "$SOL" "${SOL_PROBLEMS[@]}" > "$OUT/sol_bound.log" 2>&1
fi

if [ "${SKIP_SEARCH:-0}" != 1 ]; then
  "$REPO/experiments/08_autocomp_luna_explain/run.sh" "${SEARCH_ARGS[@]}"
fi

TARGETS=()
for R in "$OUT"/L*; do
  [ -d "$R" ] || continue
  K="$R/autocomp_output/best_candidate_so_far.py"
  [ -s "$K" ] || continue
  TAG=${R##*/}
  L=${TAG#L}; L=${L%%_*}
  P=${TAG#*_}
  TARGETS+=("exp11_luna:${L}:${P}:${K}")
done

E="$REPO/experiments"
TARGETS+=(
  "exp05_sol:2:25:$E/05_autocomp_gpt62sol_profile/results/L2_25/trace/best_kernel.py"
  "exp08_luna:2:25:$E/08_autocomp_luna_explain/results/L2_25/trace/best_kernel.py"
  "exp09_luna:2:26:$E/09_luna_more_problems/results/L2_26/trace/best_kernel.py"
  "exp09_luna:1:88:$E/09_luna_more_problems/results/L1_88/trace/best_kernel.py"
)

GPUS=${KB_EVAL_GPUS:-0,1,2}
export KB_EVAL_GPUS=$GPUS
"$REPO/scripts/kb.sh" "$GPUS" "$REPO/envs/kb/bin/python" "$HERE/harness_eval.py" \
  --sol "$SOL" "$OUT/harness_results.csv" "${TARGETS[@]}" > "$OUT/harness_eval.log" 2>&1

python3 "$HERE/harness_eval.py" --summary "$OUT/summary.md" --sol "$SOL" "$OUT/harness_results.csv"
