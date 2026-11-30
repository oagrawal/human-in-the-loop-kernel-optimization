#!/bin/bash
# Experiment 11: does a checked explanation of earlier steps help the agent find faster kernels?
# The same search on two problems, three arms each, differing only in AUTOCOMP_RECORD (control | raw | explainable):
# what each entry of the shared record of tried steps says. Everything else is fixed (see README).
# Experiment 12 reuses this script for a fourth arm (attributed) and a second seed; experiment 14 for its arms
# current_raw | current_explained | current_explained_history (AUTOCOMP_CURRENT, plus AUTOCOMP_RECORD; see run_one);
# experiment 15 for path_unchecked | path_checked | tree_checked (+ AUTOCOMP_EXPLAINER=grounded).
# Runs on mew2 (Docker, 4x A100 80GB), one run per GPU (6 runs: 4 at once, then 2). No vLLM.
# Needs ~/.openai_env (export OPENAI_API_KEY=..., chmod 600; never in the repo).
# usage: run.sh [<level>:<problem>:<arm>[:<seed>] ...]     default: all six runs (seed 11)
#   a run with its own seed goes to runs/<arm>/L<level>_<problem>_seed<seed>/ (experiment 12)
#   ITERS / BEAM / PLANS override the search size (only for a smoke test; the experiment uses 8 / 4 / 4)
#   BUDGET_USD (default 3) per run: a watcher sums the logged cost of every LLM call and stops that run's search
#   (BUDGET_SOL_USD, default 6, for the arm whose coder is GPT-6.2 Sol).
#   PREFIX (container names, default autocomp11), OUT, SOL_FILE, AUTOCOMP_TENSORS: set by experiments 12 and 14
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}; mkdir -p "$OUT"
set +x; source ~/.openai_env; export OPENAI_API_KEY   # never echoed
[ -n "$OPENAI_API_KEY" ] || { echo "no OPENAI_API_KEY in ~/.openai_env"; exit 1; }

# ---- fixed settings: experiment 10's (GPT-6 Luna, strict checks, anti-hack, profiles, claims + checker) ...
export AUTOCOMP_MODELS=openai::gpt-6-luna AUTOCOMP_REASONING_EFFORT=high AUTOCOMP_REASONING_SUMMARY=1
export AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
export AUTOCOMP_PRICE_IN=0.10 AUTOCOMP_PRICE_CACHED=0.01 AUTOCOMP_PRICE_OUT=0.50   # gpt-6-luna, USD per 1M tokens
export AUTOCOMP_ITERS=${ITERS:-8} AUTOCOMP_TRANSLATE_ITERS=2 AUTOCOMP_TRANSLATE_SCORE=0
export AUTOCOMP_BEAM=${BEAM:-4} AUTOCOMP_PLANS=${PLANS:-4} AUTOCOMP_SEED=11
export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
export KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync KB_MEASURE_REFERENCE=0
export AUTOCOMP_MENU_V2=1 AUTOCOMP_MENU_V3=1 AUTOCOMP_SKIP_EMPTY_PLANS=1
export AUTOCOMP_KB_PROFILE=1 AUTOCOMP_HW_FEEDBACK=1 AUTOCOMP_KB_NCU=1
export AUTOCOMP_CLAIMS=1 AUTOCOMP_PLAN_PREDICTION=0 AUTOCOMP_EXPLAINER=none
# ... except: Nsight Compute counters are measured (for the checker) but kept out of the plan prompt, so the planner
# sees hardware counters only where the record puts them (raw / explainable arms)
export AUTOCOMP_PROMPT_NCU=0
# Speed-of-light file for this machine's GPU type and these problems, measured once on an idle GPU (AGENTS.md)
SOL=${SOL_FILE:-$HERE/results/sol_mew2.json}
if [ ! -s "$SOL" ]; then
  mkdir -p "$HERE/results"
  "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" --out "$SOL" \
    --problem 2:26 --problem 3:43 > "$OUT/sol_bound.log" 2>&1
fi
export KB_ANTIHACK=1 KB_SOL_FILE=$SOL KB_SOL_MARGIN=0.8 AUTOCOMP_HW_FACTS=$SOL
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled KB_EVAL_GPUS=0

run_one() {  # <level> <problem> <arm> <gpu> [<seed>]: search, final check, timing check, trace
  local LEVEL=$1 PROBLEM=$2 ARM=$3 GPU=$4 SEED=$5
  local R=$OUT/$ARM/L${LEVEL}_$PROBLEM${SEED:+_seed$SEED} NAME=${PREFIX:-autocomp11}_L${LEVEL}_${PROBLEM}_$ARM${SEED:+_$SEED}
  [ -e "$R/autocomp_output" ] && { echo "$R already has a run; move it away"; return 1; }
  mkdir -p "$R"; echo "$GPU" > "$R/gpu"
  # ---- the independent variable: what the record's entries say (AUTOCOMP_RECORD) and the current-kernel block
  local REC=$ARM CUR= CODE_MODELS= BUDGET=${BUDGET_USD:-3} EXPL=none
  case $ARM in
    current_raw) REC=control CUR=raw ;;
    current_explained) REC=control CUR=explained ;;
    current_explained_history) REC=attributed CUR=explained ;;
    current_explained_solcode) REC=control CUR=explained CODE_MODELS=openai::gpt-6.2-sol BUDGET=${BUDGET_SOL_USD:-6} ;;
    path_unchecked|path_checked|tree_checked) CUR=raw EXPL=grounded ;;   # experiment 15: raw numbers + explained steps
  esac
  # a separate coding model (GPT-6.2 Sol, low effort; its prices for the cost log and the budget guard)
  local CODE_ENV=(AUTOCOMP_CODE_MODELS=$CODE_MODELS)
  [ -n "$CODE_MODELS" ] && CODE_ENV+=(AUTOCOMP_CODE_REASONING_EFFORT=low AUTOCOMP_CODE_PRICE_IN=2.00
                                      AUTOCOMP_CODE_PRICE_CACHED=0.10 AUTOCOMP_CODE_PRICE_OUT=10.00)
  env "${CODE_ENV[@]}" AUTOCOMP_SEED=${SEED:-11} AUTOCOMP_RECORD=$REC AUTOCOMP_CURRENT=$CUR AUTOCOMP_EXPLAINER=$EXPL AUTOCOMP_CLAIMS_LOG=$R/claims.jsonl AUTOCOMP_EVAL_LOG=$R/eval_log.jsonl \
  KB_BUILD_DIR=$R/build AUTOCOMP_OUTPUT_DIR=$R/autocomp_output AUTOCOMP_EVAL_DIR=$R/eval_outputs \
  AUTOCOMP_RUN_TAG=$ARM AUTOCOMP_GEN_LOG=$R/generations.jsonl KB_NAME=$NAME \
    "$REPO/scripts/kb.sh" "$GPU" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $LEVEL $PROBLEM" \
    >> "$R/search.log" 2>&1 &
  local PID=$!
  ( while sleep 60; do   # budget guard for this run
      C=$(python3 -c "import sys,json; print(round(sum(json.loads(l).get('cost_usd') or 0 for l in open(sys.argv[1]) if l.strip()),3))" "$R/generations.jsonl" 2>/dev/null || echo 0)
      echo "$(date '+%F %T') spent \$$C" > "$R/spend.txt"
      if python3 -c "import sys; sys.exit(0 if $C > $BUDGET else 1)"; then
        echo "$(date '+%F %T') BUDGET STOP at \$$C" | tee -a "$R/spend.txt"; docker stop "$NAME" >/dev/null; break
      fi
    done ) &
  local GUARD=$!
  wait $PID || true
  kill $GUARD 2>/dev/null || true
  if grep -q "GPU access lost" "$R/search.log"; then   # kb_eval stops the search if the container lost its GPU
    echo "$ARM L$LEVEL #$PROBLEM: GPU access lost; run moved to ${R}_gpu_lost, rerun it"; mv "$R" "${R}_gpu_lost"; return 0
  fi
  # Final check (same checks, PyTorch timed in the same call) and per-process timing check (experiment 08)
  local REF=$(ls "$REPO"/KernelBench/KernelBench/level$LEVEL/${PROBLEM}_*.py) K=$R/autocomp_output/best_candidate_so_far.py
  KB_MEASURE_REFERENCE=1 KB_NAME=${NAME}_check "$REPO/scripts/kb.sh" "$GPU" "$KB_PYTHON" scripts/run_and_check.py ref_origin=local \
    ref_arch_src_path="$REF" kernel_src_path="$K" level=$LEVEL problem_id=$PROBLEM timeout=10 \
    build_dir_prefix="$R/build_final" "gpu_arch=['$KB_GPU_ARCH']" timing_method=$KB_TIMING_METHOD > "$R/final_check.txt" 2>&1 || true
  : > "$R/timing_check.txt"
  for t in ref ref_compile kernel; do
    KB_NAME=${NAME}_timing "$REPO/scripts/kb.sh" "$GPU" "$KB_PYTHON" "$REPO/experiments/08_autocomp_luna_explain/timing_check.py" \
      "$REF" "$K" "$t" >> "$R/timing_check.log" 2>&1 || echo "$t FAILED" >> "$R/timing_check.log"
    tail -1 "$R/timing_check.log" | tee -a "$R/timing_check.txt"
  done
  python3 "$REPO/scripts/autocomp_trace.py" "$R" || true
}

# One queue per GPU, so every run has a GPU to itself; the hard problem's three arms start together.
RUNS=("$@"); [ ${#RUNS[@]} -eq 0 ] && RUNS=(3:43:control 3:43:raw 3:43:explainable 2:26:control 2:26:raw 2:26:explainable)
for g in 0 1 2 3; do
  ( for i in "${!RUNS[@]}"; do
      [ $((i % 4)) -eq $g ] || continue
      IFS=: read -r L P A S <<< "${RUNS[$i]}"
      case $A in control|raw|explainable|attributed|current_raw|current_explained|current_explained_history|current_explained_solcode|path_unchecked|path_checked|tree_checked) ;;
        *) echo "unknown arm $A"; exit 1 ;; esac
      run_one "$L" "$P" "$A" "$g" "$S"
    done ) &
done
wait
python3 "$HERE/analyze.py" "$OUT" | tee "$OUT/summary.md"
