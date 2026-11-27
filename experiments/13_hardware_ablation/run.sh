#!/bin/bash
# Experiment 13: Hardware-feedback ablation ladder (Part A) + causal step-undo ablation (Part B) on L2 #25.
#
# Part A runs the 3 missing hardware-feedback rungs in parallel across TACC's 3 GPUs (gpt-6-luna, seed 10):
#   GPU 0 -> latency_only      (KB_PROFILE=0, HW_FACTS unset, KB_NCU=0)
#   GPU 1 -> profile_only      (KB_PROFILE=1, HW_FACTS unset, KB_NCU=0)
#   GPU 2 -> profile_plus_sol  (KB_PROFILE=1, HW_FACTS=$SOL,  KB_NCU=0)
#   (Reference: exp 08 = all_hw with KB_PROFILE=1 + HW_FACTS + KB_NCU=1 on the same TACC A100 40GB)
#
# Part B runs causal_ablate.py ($0 LLM cost) on GPU 0 to measure each of the 5 optimizations in exp 08's
# best L2 #25 kernel individually by undoing one optimization at a time.
#
# Usage (TACC, repo root):
#   NO_VLLM=1 TIME=4:00:00 NAME=exp13 tacc/submit.sh experiments/13_hardware_ablation/run.sh
#   CAUSAL_ONLY=1 experiments/13_hardware_ablation/run.sh   # $0 API cost, ~3 min
#   SMOKE=1 experiments/13_hardware_ablation/run.sh         # 3 rounds, beam 2, 2 plans
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}
mkdir -p "$OUT"

SOL=${SOL:-$REPO/experiments/09_luna_more_problems/results/sol.json}
if [ ! -s "$SOL" ]; then
  SOL=$OUT/sol.json
  "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" \
    --out "$SOL" --problem 2:25 > "$OUT/sol_bound.log" 2>&1
fi

if [ "${CAUSAL_ONLY:-0}" != 1 ]; then
  set +x; source ~/.openai_env; export OPENAI_API_KEY
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "no OPENAI_API_KEY in ~/.openai_env"; exit 1; }
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -K - \
    https://api.openai.com/v1/models/gpt-6-luna <<< "header = \"Authorization: Bearer $OPENAI_API_KEY\"") || code=unreachable
  [ "$code" = 200 ] || { echo "preflight: api.openai.com/v1/models/gpt-6-luna returned $code; stopping"; exit 1; }

  export AUTOCOMP_MODELS=openai::gpt-6-luna AUTOCOMP_REASONING_EFFORT=high AUTOCOMP_REASONING_SUMMARY=1
  export AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
  export AUTOCOMP_PRICE_IN=0.10 AUTOCOMP_PRICE_CACHED=0.01 AUTOCOMP_PRICE_OUT=0.50
  export AUTOCOMP_TRANSLATE_SCORE=0 AUTOCOMP_SEED=${AUTOCOMP_SEED:-10}
  export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
  export KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync AUTOCOMP_MENU_V2=1 AUTOCOMP_SKIP_EMPTY_PLANS=1
  export KB_MEASURE_REFERENCE=0 AUTOCOMP_MENU_V3=1
  export KB_ANTIHACK=1 KB_SOL_FILE=$SOL KB_SOL_MARGIN=0.8
  export AUTOCOMP_PLAN_PREDICTION=1
  export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled

  if [ "${SMOKE:-0}" = 1 ]; then
    export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-3} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-1}
    export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-2} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-2}
    export BUDGET_USD=${BUDGET_USD:-0.50}
  else
    export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-8} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-2}
    export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-4} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-4}
    export BUDGET_USD=${BUDGET_USD:-3}
  fi

  launch_arm() {
    local ARM=$1 GPU=$2 PROF=$3 FACTS=$4 NCU=$5
    local R="$OUT/$ARM/L2_25"
    if [ "${RESUME:-0}" != 1 ] && [ -e "$R/autocomp_output" ]; then
      echo "$R already has a run; move it away or set RESUME=1"; exit 1
    fi
    mkdir -p "$R"; echo "$GPU" > "$R/gpu"
    [ "${RESUME:-0}" = 1 ] && echo "=== $(date '+%F %T') RESUME" >> "$R/search.log"
    if [ -n "$FACTS" ]; then
      export AUTOCOMP_HW_FACTS="$FACTS"
    else
      unset AUTOCOMP_HW_FACTS
    fi
    KB_EVAL_GPUS=0 AUTOCOMP_KB_PROFILE="$PROF" AUTOCOMP_HW_FEEDBACK="$PROF" AUTOCOMP_KB_NCU="$NCU" \
    AUTOCOMP_EVAL_LOG="$R/eval_log.jsonl" KB_BUILD_DIR="$R/build" \
    AUTOCOMP_OUTPUT_DIR="$R/autocomp_output" AUTOCOMP_EVAL_DIR="$R/eval_outputs" \
    AUTOCOMP_RUN_TAG="$ARM" AUTOCOMP_GEN_LOG="$R/generations.jsonl" KB_NAME="exp13_${ARM}" \
      "$REPO/scripts/kb.sh" "$GPU" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search 2 25" \
      >> "$R/search.log" 2>&1 &
    PIDS+=($!)
    RUNS+=("$R")
  }

  RUNS=(); PIDS=()
  launch_arm latency_only     0 0 ""     0
  launch_arm profile_only     1 1 ""     0
  launch_arm profile_plus_sol 2 1 "$SOL" 0

  ( while sleep 60; do
      C=$(cat "${RUNS[@]/%//generations.jsonl}" 2>/dev/null | python3 -c "import sys,json; print(round(sum(json.loads(l).get('cost_usd') or 0 for l in sys.stdin if l.strip()),3))")
      echo "$(date '+%F %T') spent \$$C" > "$OUT/spend.txt"
      if python3 -c "import sys; sys.exit(0 if $C > ${BUDGET_USD:-3} else 1)"; then
        echo "$(date '+%F %T') BUDGET STOP at \$$C" | tee -a "$OUT/spend.txt"
        kill "${PIDS[@]}" 2>/dev/null; pkill -f "autocomp.search.run_search" 2>/dev/null; break
      fi
    done ) &
  GUARD=$!
  wait "${PIDS[@]}" 2>/dev/null || true
  kill $GUARD 2>/dev/null || true

  REF="$REPO/KernelBench/KernelBench/level2/25_Conv2d_Min_Tanh_Tanh.py"
  for R in "${RUNS[@]}"; do
    G=$(cat "$R/gpu"); K="$R/autocomp_output/best_candidate_so_far.py"
    if [ -s "$K" ]; then
      KB_MEASURE_REFERENCE=1 "$REPO/scripts/kb.sh" "$G" "$KB_PYTHON" scripts/run_and_check.py ref_origin=local \
        ref_arch_src_path="$REF" kernel_src_path="$K" level=2 problem_id=25 timeout=10 \
        build_dir_prefix="$R/build_final" "gpu_arch=['$KB_GPU_ARCH']" timing_method=$KB_TIMING_METHOD \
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
fi

# Part B: causal step-undo ablation ($0 API cost)
"$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$HERE/causal_ablate.py" \
  --sol "$SOL" --out-dir "$OUT/causal" > "$OUT/causal_ablate.log" 2>&1

python3 "$HERE/analyze.py" "$OUT" --sol "$SOL" | tee "$OUT/summary.md"
