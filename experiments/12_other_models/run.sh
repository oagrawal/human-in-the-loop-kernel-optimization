#!/bin/bash
# Experiment 12: Cross-provider comparison at GPT-6 Luna's price tier (~$0.10 in / $0.40-$0.50 out per 1M tokens).
# Runs experiment 08/09's exact search, anti-hack checks, and explainability pipeline on TACC A100 40GB
# for L2 #25 (GPU 0), L2 #26 (GPU 1), and L1 #88 (GPU 2) so results compare directly with GPT-6 Luna.
#
# Models (pass one or more as arguments; default: whichever of ~/.anthropic_env / ~/.gemini_env exist):
#   haiku     anthropic::claude-haiku-5-5       ($0.10 in / $0.01 cached / $0.50 out)   needs ~/.anthropic_env
#   gemini    gcp::gemini-3.1-flash-lite        ($0.25 in / $0.025 cached / $1.50 out)  needs ~/.gemini_env
#   gemini35  gcp::gemini-3.5-flash-lite        ($0.30 in / $0.03 cached / $2.50 out)   needs ~/.gemini_env
#
# Usage (TACC, repo root):
#   NO_VLLM=1 TIME=6:00:00 NAME=exp12 tacc/submit.sh experiments/12_other_models/run.sh haiku
#   NO_VLLM=1 TIME=6:00:00 NAME=exp12 tacc/submit.sh experiments/12_other_models/run.sh haiku gemini
#   SMOKE=1 experiments/12_other_models/run.sh haiku
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}
mkdir -p "$OUT"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
  [ -f ~/.anthropic_env ] && MODELS+=(haiku)
  [ -f ~/.gemini_env ] && MODELS+=(gemini)
fi
[ ${#MODELS[@]} -gt 0 ] || { echo "Pass haiku and/or gemini (or create ~/.anthropic_env / ~/.gemini_env)"; exit 1; }

SOL=${SOL:-$REPO/experiments/09_luna_more_problems/results/sol.json}
if [ ! -s "$SOL" ]; then
  SOL=$OUT/sol.json
  "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" \
    --out "$SOL" --problem 2:25 --problem 2:26 --problem 1:88 > "$OUT/sol_bound.log" 2>&1
fi

if [ "${SMOKE:-0}" = 1 ]; then
  export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-3} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-1}
  export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-2} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-2}
  export BUDGET_USD=${BUDGET_USD:-0.50}
  PROBLEMS=("0:2:25")
else
  export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-8} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-2}
  export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-4} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-4}
  export BUDGET_USD=${BUDGET_USD:-3}
  PROBLEMS=("0:2:25" "1:2:26" "2:1:88")
fi

# Fixed experiment 08/09 search, eval, anti-hack, and explainability settings
export AUTOCOMP_TRANSLATE_SCORE=0 AUTOCOMP_SEED=${AUTOCOMP_SEED:-10}
export AUTOCOMP_MAX_TOKENS=${AUTOCOMP_MAX_TOKENS:-32000} AUTOCOMP_LLM_TIMEOUT=${AUTOCOMP_LLM_TIMEOUT:-1800}
export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
export KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync AUTOCOMP_MENU_V2=1 AUTOCOMP_SKIP_EMPTY_PLANS=1
export KB_MEASURE_REFERENCE=0 AUTOCOMP_MENU_V3=1 AUTOCOMP_KB_PROFILE=1 AUTOCOMP_HW_FEEDBACK=1
export KB_ANTIHACK=1 KB_SOL_FILE=$SOL KB_SOL_MARGIN=0.8
export AUTOCOMP_HW_FACTS=$SOL AUTOCOMP_PLAN_PREDICTION=1 AUTOCOMP_KB_NCU=1
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled

run_one_model() {
  local MKEY=$1
  local MOUT="$OUT/$MKEY"
  mkdir -p "$MOUT"
  unset AUTOCOMP_ANTHROPIC_EFFORT AUTOCOMP_GEMINI_THINKING_LEVEL AUTOCOMP_GEMINI_THINKING_BUDGET AUTOCOMP_TEMPERATURE

  case "$MKEY" in
    haiku)
      set +x; [ -f ~/.anthropic_env ] && source ~/.anthropic_env; export ANTHROPIC_API_KEY
      [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "no ANTHROPIC_API_KEY (put it in ~/.anthropic_env)"; exit 1; }
      code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -K - \
        -H "anthropic-version: 2023-06-01" \
        "https://api.anthropic.com/v1/models/claude-haiku-5-5" \
        <<< "header = \"x-api-key: $ANTHROPIC_API_KEY\"") || code=unreachable
      [ "$code" = 200 ] || { echo "preflight: Anthropic claude-haiku-5-5 returned $code; stopping"; exit 1; }
      export AUTOCOMP_MODELS="anthropic::claude-haiku-5-5"
      export AUTOCOMP_ANTHROPIC_EFFORT=${AUTOCOMP_ANTHROPIC_EFFORT:-high}
      export AUTOCOMP_PRICE_IN=0.10 AUTOCOMP_PRICE_CACHED=0.01 AUTOCOMP_PRICE_OUT=0.50
      ;;
    gemini)
      set +x; [ -f ~/.gemini_env ] && source ~/.gemini_env
      export GOOGLE_API_KEY="${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}"
      [ -n "${GOOGLE_API_KEY:-}" ] || { echo "no GOOGLE_API_KEY or GEMINI_API_KEY (put it in ~/.gemini_env)"; exit 1; }
      code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -K - \
        -H "Content-Type: application/json" \
        -d '{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":8}}' \
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent" \
        <<< "header = \"x-goog-api-key: $GOOGLE_API_KEY\"") || code=unreachable
      [ "$code" = 200 ] || { echo "preflight: Gemini gemini-3.1-flash-lite returned $code; stopping"; exit 1; }
      export AUTOCOMP_MODELS="gcp::gemini-3.1-flash-lite"
      export AUTOCOMP_GEMINI_THINKING_LEVEL=${AUTOCOMP_GEMINI_THINKING_LEVEL:-high}
      export AUTOCOMP_PRICE_IN=0.25 AUTOCOMP_PRICE_CACHED=0.025 AUTOCOMP_PRICE_OUT=1.50
      ;;
    gemini35)
      set +x; [ -f ~/.gemini_env ] && source ~/.gemini_env
      export GOOGLE_API_KEY="${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}"
      [ -n "${GOOGLE_API_KEY:-}" ] || { echo "no GOOGLE_API_KEY or GEMINI_API_KEY (put it in ~/.gemini_env)"; exit 1; }
      code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -K - \
        -H "Content-Type: application/json" \
        -d '{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":8}}' \
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent" \
        <<< "header = \"x-goog-api-key: $GOOGLE_API_KEY\"") || code=unreachable
      [ "$code" = 200 ] || { echo "preflight: Gemini gemini-3.5-flash-lite returned $code; stopping"; exit 1; }
      export AUTOCOMP_MODELS="gcp::gemini-3.5-flash-lite"
      export AUTOCOMP_GEMINI_THINKING_LEVEL=${AUTOCOMP_GEMINI_THINKING_LEVEL:-high}
      export AUTOCOMP_PRICE_IN=0.30 AUTOCOMP_PRICE_CACHED=0.03 AUTOCOMP_PRICE_OUT=2.50
      ;;
    *)
      echo "unknown model key '$MKEY' (expected haiku | gemini | gemini35)"; exit 1 ;;
  esac

  local RUNS=() PIDS=()
  for spec in "${PROBLEMS[@]}"; do
    IFS=: read -r G L P <<< "$spec"
    local R="$MOUT/L${L}_$P"
    if [ "${RESUME:-0}" != 1 ] && [ -e "$R/autocomp_output" ]; then
      echo "$R already has a run; move it away or set RESUME=1"; exit 1
    fi
    mkdir -p "$R"; echo "$G" > "$R/gpu"
    [ "${RESUME:-0}" = 1 ] && echo "=== $(date '+%F %T') RESUME" >> "$R/search.log"
    KB_EVAL_GPUS=0 AUTOCOMP_EVAL_LOG="$R/eval_log.jsonl" \
    KB_BUILD_DIR="$R/build" AUTOCOMP_OUTPUT_DIR="$R/autocomp_output" AUTOCOMP_EVAL_DIR="$R/eval_outputs" \
    AUTOCOMP_RUN_TAG="${MKEY}_L${L}_$P" AUTOCOMP_GEN_LOG="$R/generations.jsonl" KB_NAME="exp12_${MKEY}_L${L}_$P" \
      "$REPO/scripts/kb.sh" "$G" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $L $P" \
      >> "$R/search.log" 2>&1 &
    PIDS+=($!)
    RUNS+=("$R")
  done

  ( while sleep 60; do
      C=$(cat "${RUNS[@]/%//generations.jsonl}" 2>/dev/null | python3 -c "import sys,json; print(round(sum(json.loads(l).get('cost_usd') or 0 for l in sys.stdin if l.strip()),3))")
      echo "$(date '+%F %T') spent \$$C" > "$MOUT/spend.txt"
      if python3 -c "import sys; sys.exit(0 if $C > ${BUDGET_USD:-3} else 1)"; then
        echo "$(date '+%F %T') BUDGET STOP at \$$C" | tee -a "$MOUT/spend.txt"
        kill "${PIDS[@]}" 2>/dev/null; pkill -f "autocomp.search.run_search" 2>/dev/null; break
      fi
    done ) &
  local GUARD=$!
  wait "${PIDS[@]}" 2>/dev/null || true
  kill $GUARD 2>/dev/null || true

  for R in "${RUNS[@]}"; do
    local tag=${R##*/} L=${R##*/L} P=${R##*_} G
    L=${L%%_*}; G=$(cat "$R/gpu")
    local REF K="$R/autocomp_output/best_candidate_so_far.py"
    REF=$(ls "$REPO"/KernelBench/KernelBench/level$L/${P}_*.py)
    if [ -s "$K" ]; then
      KB_MEASURE_REFERENCE=1 "$REPO/scripts/kb.sh" "$G" "$KB_PYTHON" scripts/run_and_check.py ref_origin=local \
        ref_arch_src_path="$REF" kernel_src_path="$K" level=$L problem_id=$P \
        timeout=10 build_dir_prefix="$R/build_final" "gpu_arch=['$KB_GPU_ARCH']" timing_method=$KB_TIMING_METHOD \
        > "$R/final_check.txt" 2>&1 || true
      : > "$R/timing_check.txt"
      for mode in ref ref_bench ref_compile ref_compile_bench kernel kernel_nobench; do
        "$REPO/scripts/kb.sh" "$G" "$KB_PYTHON" "$REPO/experiments/08_autocomp_luna_explain/timing_check.py" \
          "$REF" "$K" "$mode" >> "$R/timing_check.log" 2>&1 || echo "$mode FAILED" >> "$R/timing_check.log"
        tail -1 "$R/timing_check.log" | tee -a "$R/timing_check.txt"
      done
    fi
    python3 "$REPO/scripts/autocomp_trace.py" "$R" || true
    python3 "$REPO/scripts/explain_run.py" "$R" --sol "$SOL" --out "$R/explain.md" || true
  done
}

for MKEY in "${MODELS[@]}"; do
  run_one_model "$MKEY"
done

python3 "$HERE/analyze.py" "$OUT" --sol "$SOL" | tee "$OUT/summary.md"
