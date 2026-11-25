#!/bin/bash
# Experiment 08: experiment 05's search (same menu, beam, rounds, profiles) with GPT-6 Luna instead of GPT-6.2 Sol,
# on TACC (3x A100 40GB), with experiment 06's anti-hack checks and the explainability features on:
#   KB_ANTIHACK=1 + KB_SOL_FILE: the eval rejects reward hacks (experiment 06)
#   AUTOCOMP_HW_FACTS: measured peaks and T_SOL in the plan prompt; AUTOCOMP_PLAN_PREDICTION=1: every plan ends with a
#     checkable `Prediction:` line; AUTOCOMP_KB_NCU=1: Nsight Compute counters in the profile feedback
# Afterwards: autocomp_trace.py and explain_run.py (one card per change, predictions checked against profiles).
# Needs ~/.openai_env (export OPENAI_API_KEY=..., chmod 600; never in the repo). No vLLM.
# usage: run.sh <gpus> <level> <id> [...]   e.g. NO_VLLM=1 TIME=6:00:00 NAME=exp08 tacc/submit.sh #          experiments/08_autocomp_luna_explain/run.sh 0,1,2 2 25
# BUDGET_USD (default 3): a watcher sums the logged cost of every LLM call and stops all searches above it.
# RESUME=1 continues a cut-off run (see experiment 05).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/runs}; mkdir -p "$OUT"
set +x; source ~/.openai_env; export OPENAI_API_KEY   # never echoed
[ -n "$OPENAI_API_KEY" ] || { echo "no OPENAI_API_KEY in ~/.openai_env"; exit 1; }
# Preflight (TACC compute nodes): the API must be reachable and accept the key before any GPU work
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -K - https://api.openai.com/v1/models/gpt-6-luna   <<< "header = \"Authorization: Bearer $OPENAI_API_KEY\"") || code=unreachable   # key via stdin, not in ps
[ "$code" = 200 ] || { echo "preflight: api.openai.com/v1/models/gpt-6-luna returned $code; stopping"; exit 1; }
# Same sampling / output cap / timeout as experiments 01 and 02 (applied by LOCAL PATCH in autocomp llm_utils.py)
# Model: GPT-6 Luna (OpenAI's cheapest GPT-6), high reasoning effort as in experiment 05. OpenAI reasoning models
# take no temperature / top_p / top_k. Same 60,000-token output cap (includes reasoning) and 30 min timeout as before.
export AUTOCOMP_MODELS=openai::gpt-6-luna AUTOCOMP_REASONING_EFFORT=high AUTOCOMP_REASONING_SUMMARY=1
export AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
# USD per 1M tokens (gpt-6-luna, standard tier, 2026-11-22): input, cached input, output. Used by the budget guard.
export AUTOCOMP_PRICE_IN=0.10 AUTOCOMP_PRICE_CACHED=0.01 AUTOCOMP_PRICE_OUT=0.50
# Wider than experiment 03 (beam 2): 2 translate-to-CUDA rounds + 6 optimize rounds, beam 4, 4 plans = 16 kernels/round
# (AutoComp's guide: beam 4, 8 plans; its KernelBench blog post: beam 6, 6 plans, 2 codes, 10 rounds)
export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-8} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-2} AUTOCOMP_TRANSLATE_SCORE=0
export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-4} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-4}
# New vs experiment 02: KernelBench's one-shot instructions + worked example in the code prompt, no Triton menu
# item; kernels compiled for the A100 (experiment 02 compiled for KernelBench's default, Ada).
export AUTOCOMP_KB_PROMPT=1 KB_GPU_ARCH=Ampere
# New vs experiment 03 (all LOCAL PATCH, see README):
#   KERNELBENCH_REL_ERR: a kernel is correct only if also ||new - ref|| / ||ref|| <= 1e-3 (KernelBench's 1e-2
#     allclose passed an all-zero softmax)
#   KB_TIMING_METHOD=cuda_event_sync: timing waits for all streams (cuda_event timed a side-stream kernel as ~0 ms)
#   AUTOCOMP_MENU_V2: + "reduce passes over global memory" item, - the two lower-precision items
#   AUTOCOMP_SKIP_EMPTY_PLANS: plans that hit the output cap with no text are not sent to the code step
#   KB_MEASURE_REFERENCE=0: don't re-time PyTorch in every eval (the search never reads it); timed once at the end
export KERNELBENCH_REL_ERR=1e-3 KB_TIMING_METHOD=cuda_event_sync AUTOCOMP_MENU_V2=1 AUTOCOMP_SKIP_EMPTY_PLANS=1
export KB_MEASURE_REFERENCE=0
# New vs experiment 04 (all LOCAL PATCH, see README):
#   AUTOCOMP_MENU_V3: V2 + a memory-layout item, and a rule that code must keep a custom CUDA kernel
#   AUTOCOMP_KB_PROFILE + AUTOCOMP_HW_FEEDBACK=1: each kept kernel is profiled (kb_profile.py); the plan prompt shows
#     its per-op GPU time under its latency (and says "ms"; upstream said "seconds")
export AUTOCOMP_MENU_V3=1 AUTOCOMP_KB_PROFILE=1 AUTOCOMP_HW_FEEDBACK=1
# New vs experiment 05: anti-hack checks (experiment 06) and explainability (experiment 07; spec
# docs/superpowers/specs/2026-11-22-explainability-design.md). sol.json was measured on TACC's A100 40GB (job 3604226).
SOL=${SOL:-$REPO/experiments/06_antihack_checks/results/sol.json}   # experiment 09 passes its own
export KB_ANTIHACK=1 KB_SOL_FILE=$SOL KB_SOL_MARGIN=0.8
export AUTOCOMP_HW_FACTS=$SOL AUTOCOMP_PLAN_PREDICTION=1 AUTOCOMP_KB_NCU=1
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled
RUNS=(); RUNS_PIDS=()
while [ $# -ge 3 ]; do
  G=$1 L=$2 P=$3; shift 3
  R=$OUT/L${L}_$P
  if [ "${RESUME:-0}" != 1 ] && [ -e "$R/autocomp_output" ]; then echo "$R already has a run; move it away or set RESUME=1"; exit 1; fi
  mkdir -p "$R"; echo "$G" > "$R/gpu"
  if [ "${RESUME:-0}" = 1 ]; then echo "=== $(date '+%F %T') RESUME" >> "$R/search.log"; fi
  NG=$(echo "$G" | tr ',' '\n' | wc -l); KB_EVAL_GPUS=$(seq -s, 0 $((NG - 1)))   # container-local GPU indices
  KB_EVAL_GPUS=$KB_EVAL_GPUS AUTOCOMP_EVAL_LOG=$R/eval_log.jsonl \
  KB_BUILD_DIR=$R/build AUTOCOMP_OUTPUT_DIR=$R/autocomp_output AUTOCOMP_EVAL_DIR=$R/eval_outputs \
  AUTOCOMP_RUN_TAG=L${L}_$P AUTOCOMP_GEN_LOG=$R/generations.jsonl KB_NAME=autocomp08_L${L}_$P \
    "$REPO/scripts/kb.sh" "$G" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $L $P" \
    >> "$R/search.log" 2>&1 &
  RUNS_PIDS+=($!)
  RUNS+=("$R")
done
# Budget guard: every 60 s, sum cost_usd over all runs' generation logs; above BUDGET_USD stop every search.
( while sleep 60; do
    C=$(cat "${RUNS[@]/%//generations.jsonl}" 2>/dev/null | python3 -c "import sys,json; print(round(sum(json.loads(l).get('cost_usd') or 0 for l in sys.stdin if l.strip()),2))")
    echo "$(date '+%F %T') spent \$$C" > "$OUT/spend.txt"
    if python3 -c "import sys; sys.exit(0 if $C > ${BUDGET_USD:-3} else 1)"; then
      echo "$(date '+%F %T') BUDGET STOP at \$$C" | tee -a "$OUT/spend.txt"
      kill "${RUNS_PIDS[@]}" 2>/dev/null; pkill -f "autocomp.search.run_search" 2>/dev/null; break   # TACC: no docker
    fi
  done ) &
GUARD=$!
wait "${RUNS_PIDS[@]}" 2>/dev/null
# Final check of each run's best kernel, with the same checks plus PyTorch eager / torch.compile timed in the same
# call (the numbers we report): final_check.txt
for R in "${RUNS[@]}"; do
  L=${R##*/L}; L=${L%%_*}; P=${R##*_}; G=$(cat "$R/gpu")
  REF=$(ls "$REPO"/KernelBench/KernelBench/level$L/${P}_*.py)
  KB_MEASURE_REFERENCE=1 "$REPO/scripts/kb.sh" "$G" "$KB_PYTHON" scripts/run_and_check.py ref_origin=local \
    ref_arch_src_path="$REF" kernel_src_path="$R/autocomp_output/best_candidate_so_far.py" level=$L problem_id=$P \
    timeout=10 build_dir_prefix="$R/build_final" "gpu_arch=['$KB_GPU_ARCH']" timing_method=$KB_TIMING_METHOD \
    > "$R/final_check.txt" 2>&1 &
done
wait $(jobs -p | grep -vx "$GUARD") 2>/dev/null
kill $GUARD 2>/dev/null || true   # may already be gone (e.g. replaced mid-run)
for R in "${RUNS[@]}"; do
  python3 "$REPO/scripts/autocomp_trace.py" "$R" || true
  python3 "$REPO/scripts/explain_run.py" "$R" --sol "$SOL" --out "$R/explain.md" || true
done
