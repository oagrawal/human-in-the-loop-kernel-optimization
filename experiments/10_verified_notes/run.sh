#!/bin/bash
# Experiment 10: the same search three times on L2 #25, differing only in AUTOCOMP_EXPLAINER (none | diff | grounded).
# Everything else is fixed (see README): experiment 08's search and checks (GPT-6 Luna, KB_ANTIHACK, profiles +
# Nsight Compute), plus the claim template, the checker and checked notes in the plan prompt (AUTOCOMP_CLAIMS=1).
# Runs on mew2 (Docker, A100 80GB), one mode after another, each on all 4 GPUs. No vLLM.
# Needs ~/.openai_env (export OPENAI_API_KEY=..., chmod 600; never in the repo).
# usage: run.sh [mode ...]          default: none diff grounded
#   ITERS / BEAM / PLANS override the search size (only for a smoke test; the experiment uses 8 / 4 / 4)
#   BUDGET_USD (default 3) per mode: a watcher sums the logged cost of every LLM call and stops that mode's search.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}; mkdir -p "$OUT"
MODES=("$@"); [ ${#MODES[@]} -eq 0 ] && MODES=(none diff grounded)
GPUS=0,1,2,3 LEVEL=2 PROBLEM=25
set +x; source ~/.openai_env; export OPENAI_API_KEY   # never echoed
[ -n "$OPENAI_API_KEY" ] || { echo "no OPENAI_API_KEY in ~/.openai_env"; exit 1; }

# ---- fixed settings (experiment 08's, see its run.sh for why each is there)
export AUTOCOMP_MODELS=openai::gpt-6-luna AUTOCOMP_REASONING_EFFORT=high AUTOCOMP_REASONING_SUMMARY=1
export AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
export AUTOCOMP_PRICE_IN=0.10 AUTOCOMP_PRICE_CACHED=0.01 AUTOCOMP_PRICE_OUT=0.50   # gpt-6-luna, USD per 1M tokens
export AUTOCOMP_ITERS=${ITERS:-8} AUTOCOMP_TRANSLATE_ITERS=2 AUTOCOMP_TRANSLATE_SCORE=0
export AUTOCOMP_BEAM=${BEAM:-4} AUTOCOMP_PLANS=${PLANS:-4} AUTOCOMP_SEED=10
export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
export KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync KB_MEASURE_REFERENCE=0
export AUTOCOMP_MENU_V2=1 AUTOCOMP_MENU_V3=1 AUTOCOMP_SKIP_EMPTY_PLANS=1
export AUTOCOMP_KB_PROFILE=1 AUTOCOMP_HW_FEEDBACK=1 AUTOCOMP_KB_NCU=1
# Speed-of-light file for this machine's GPU type, measured once on an idle GPU (AGENTS.md)
SOL=$HERE/results/sol_mew2.json
if [ ! -s "$SOL" ]; then
  mkdir -p "$HERE/results"
  "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" --out "$SOL" --problem $LEVEL:$PROBLEM \
    > "$OUT/sol_bound.log" 2>&1
fi
export KB_ANTIHACK=1 KB_SOL_FILE=$SOL KB_SOL_MARGIN=0.8 AUTOCOMP_HW_FACTS=$SOL
# ---- new in experiment 10: claims + checker + checked notes in every mode (the prediction template replaces the
#      Prediction line, so AUTOCOMP_PLAN_PREDICTION is off)
export AUTOCOMP_CLAIMS=1 AUTOCOMP_PLAN_PREDICTION=0
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l); export KB_EVAL_GPUS=$(seq -s, 0 $((NG - 1)))   # container-local indices

for MODE in "${MODES[@]}"; do
  case $MODE in none|diff|grounded) ;; *) echo "unknown mode $MODE"; exit 1 ;; esac
  R=$OUT/$MODE/L${LEVEL}_$PROBLEM; NAME=autocomp10_${MODE}
  [ -e "$R/autocomp_output" ] && { echo "$R already has a run; move it away"; exit 1; }
  mkdir -p "$R"; echo "$GPUS" > "$R/gpu"
  # ---- the independent variable
  AUTOCOMP_EXPLAINER=$MODE AUTOCOMP_CLAIMS_LOG=$R/claims.jsonl AUTOCOMP_EVAL_LOG=$R/eval_log.jsonl \
  KB_BUILD_DIR=$R/build AUTOCOMP_OUTPUT_DIR=$R/autocomp_output AUTOCOMP_EVAL_DIR=$R/eval_outputs \
  AUTOCOMP_RUN_TAG=$MODE AUTOCOMP_GEN_LOG=$R/generations.jsonl KB_NAME=$NAME \
    "$REPO/scripts/kb.sh" "$GPUS" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $LEVEL $PROBLEM" \
    >> "$R/search.log" 2>&1 &
  PID=$!
  ( while sleep 60; do   # budget guard for this mode
      C=$(python3 -c "import sys,json; print(round(sum(json.loads(l).get('cost_usd') or 0 for l in open(sys.argv[1]) if l.strip()),3))" "$R/generations.jsonl" 2>/dev/null || echo 0)
      echo "$(date '+%F %T') spent \$$C" > "$R/spend.txt"
      if python3 -c "import sys; sys.exit(0 if $C > ${BUDGET_USD:-3} else 1)"; then
        echo "$(date '+%F %T') BUDGET STOP at \$$C" | tee -a "$R/spend.txt"; docker stop "$NAME" >/dev/null; break
      fi
    done ) &
  GUARD=$!
  wait $PID || true
  kill $GUARD 2>/dev/null || true
  if grep -q "GPU access lost" "$R/search.log"; then   # kb_eval stops the search if the container lost its GPUs
    echo "$MODE: GPU access lost; run moved to ${R%/*}_gpu_lost, rerun this mode"; mv "${R%/*}" "${R%/*}_gpu_lost"; continue
  fi
  # Final check (same checks, PyTorch timed in the same call) and per-process timing check (experiment 08)
  REF=$(ls "$REPO"/KernelBench/KernelBench/level$LEVEL/${PROBLEM}_*.py); K=$R/autocomp_output/best_candidate_so_far.py
  KB_MEASURE_REFERENCE=1 "$REPO/scripts/kb.sh" "${GPUS%%,*}" "$KB_PYTHON" scripts/run_and_check.py ref_origin=local \
    ref_arch_src_path="$REF" kernel_src_path="$K" level=$LEVEL problem_id=$PROBLEM timeout=10 \
    build_dir_prefix="$R/build_final" "gpu_arch=['$KB_GPU_ARCH']" timing_method=$KB_TIMING_METHOD > "$R/final_check.txt" 2>&1 || true
  : > "$R/timing_check.txt"
  for t in ref ref_compile kernel; do
    "$REPO/scripts/kb.sh" "${GPUS%%,*}" "$KB_PYTHON" "$REPO/experiments/08_autocomp_luna_explain/timing_check.py" \
      "$REF" "$K" "$t" >> "$R/timing_check.log" 2>&1 || echo "$t FAILED" >> "$R/timing_check.log"
    tail -1 "$R/timing_check.log" | tee -a "$R/timing_check.txt"
  done
  python3 "$REPO/scripts/autocomp_trace.py" "$R" || true
done
# Analysis A: explain the `none` run's steps both ways (diff / grounded) with the same prompts and checker
N=$OUT/none/L${LEVEL}_$PROBLEM
if [ -s "$N/claims.jsonl" ] && [ ! -s "$N/offline_explanations.jsonl" ]; then
  KB_NAME=autocomp10_offline "$REPO/scripts/kb.sh" "${GPUS%%,*}" bash -c \
    "cd ../autocomp && ../envs/autocomp/bin/python $HERE/explain_offline.py $N" > "$N/offline.log" 2>&1 || true
fi
python3 "$HERE/analyze.py" "$OUT" | tee "$OUT/summary.md"
