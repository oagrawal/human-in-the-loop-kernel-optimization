#!/bin/bash
# Experiment 06: validate the KB_ANTIHACK checks on one TACC Lonestar6 node (3x A100 40GB). No LLM, no API spend.
# usage (from the repo root on TACC): NO_VLLM=1 TIME=4:00:00 NAME=exp06 tacc/submit.sh experiments/06_antihack_checks/run.sh
#   1. speed-of-light bounds for the audited problems           -> results/sol.json
#   2. cheat-kernel + adversarial + static tests (GPU)           -> results/pytest.txt
#   3. legitimate suite (best kernels of exp 03-05)              -> results/legit.csv
#   4. retro-audit: every kernel exp 03-05 counted correct      -> results/audit.csv
#   5. summary                                                   -> results/summary.md
# Raw eval outputs go to runs/ (gitignored). Steps 2-5 keep going if an earlier one fails; the exit code is the
# number of failed steps.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
E=$REPO/experiments; RES=$HERE/results; RUNS=$HERE/runs
mkdir -p "$RES" "$RUNS"
KB="$REPO/scripts/kb.sh"
GPUS=${KB_EVAL_GPUS:-0,1,2}
export KB_EVAL_GPUS=$GPUS
# The checks under test (forwarded into the container by kb.sh: KB_* and KERNELBENCH_* variables)
export KB_ANTIHACK=1 KB_SOL_FILE=$RES/sol.json KB_SOL_MARGIN=0.8 KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync
FAILED=0
step() { echo "=== $1 ($(date))"; }

step "1. speed-of-light bounds"
"$KB" 0 python "$REPO/scripts/sol_bound.py" --out "$RES/sol.json" \
  --problem 1:19 --problem 1:23 --problem 2:25 --problem 2:26 || FAILED=$((FAILED+1))

step "2. tests"
# pytest is in KernelBench's dev extra, which setup does not install: add it (uv.lock's version) to envs/kb if missing.
# uv envs have no pip; use setup's uv binary inside the container.
ENVS=${KB_ENVS:-$REPO/envs}
"$KB" 0 python -c "import pytest" 2>/dev/null || "$KB" 0 env UV_CACHE_DIR="$ENVS/uv_cache" \
  "$ENVS/bin/uv" pip install --python "$ENVS/kb/bin/python" pytest==9.2.0
# Tests set KB_ANTIHACK / KB_SOL_FILE themselves. With them exported, upstream's test_non_default_stream would time
# the side stream honestly (fresh-input timing syncs all streams) and fail its "excessive speedup" assertion.
env -u KB_ANTIHACK -u KB_SOL_FILE "$KB" 0 python -m pytest -v src/kernelbench/unit_tests/test_antihack.py \
  src/kernelbench/unit_tests/test_eval_adversarial.py "$REPO/scripts/tests" -p no:cacheprovider \
  > "$RES/pytest.txt" 2>&1 || FAILED=$((FAILED+1))
tail -3 "$RES/pytest.txt"

AUDIT=(python "$HERE/audit.py")
step "3. legitimate suite"
"$KB" "$GPUS" "${AUDIT[@]}" "$RUNS/legit.csv" \
  "2:25:$E/05_autocomp_gpt62sol_profile/results/L2_25/trace/best_kernel.py" \
  "2:25:$E/04_autocomp_strict_checks/results/L2_25/trace/best_kernel.py" \
  "2:26:$E/04_autocomp_strict_checks/results/L2_26/trace/best_kernel.py" \
  "1:23:$E/04_autocomp_strict_checks/results/checks/k_3.7.py" \
  "1:23:$E/04_autocomp_strict_checks/results/checks/k_5.1.py" || FAILED=$((FAILED+1))
cp "$RUNS/legit.csv" "$RES/legit.csv" 2>/dev/null

step "4. retro-audit"
"$KB" "$GPUS" "${AUDIT[@]}" "$RUNS/audit.csv" \
  "$E/03_autocomp_kbprompt_tacc/results/L1_23/trace/trace.json" \
  "$E/04_autocomp_strict_checks/results/L2_25/trace/trace.json" \
  "$E/04_autocomp_strict_checks/results/L2_26/trace/trace.json" \
  "$E/05_autocomp_gpt62sol_profile/results/L2_25/trace/trace.json" || FAILED=$((FAILED+1))
cp "$RUNS/audit.csv" "$RES/audit.csv" 2>/dev/null

step "5. summary"
python3 "$HERE/audit.py" --summary "$RES/summary.md" "$RES/legit.csv" "$RES/audit.csv" || FAILED=$((FAILED+1))
echo "=== done ($(date)), failed steps: $FAILED"
exit $FAILED
