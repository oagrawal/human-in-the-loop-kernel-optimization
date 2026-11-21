#!/bin/bash
# Experiment 04: experiment 03's search plus checks that close the holes it found (strict correctness, timing that
# waits for all streams) and three small AutoComp changes, on our server (A100 80GB).
# Needs vLLM up with a 131K context: MAX_MODEL_LEN=131072 scripts/serve_vllm.sh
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
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 WANDB_MODE=disabled
RUNS=()
while [ $# -ge 3 ]; do
  G=$1 L=$2 P=$3; shift 3
  R=$OUT/L${L}_$P
  if [ "${RESUME:-0}" != 1 ] && [ -e "$R/autocomp_output" ]; then echo "$R already has a run; move it away or set RESUME=1"; exit 1; fi
  mkdir -p "$R"; echo "$G" > "$R/gpu"
  if [ "${RESUME:-0}" = 1 ]; then echo "=== $(date '+%F %T') RESUME" >> "$R/search.log"; fi
  KB_BUILD_DIR=$R/build AUTOCOMP_OUTPUT_DIR=$R/autocomp_output AUTOCOMP_EVAL_DIR=$R/eval_outputs \
  AUTOCOMP_RUN_TAG=L${L}_$P AUTOCOMP_GEN_LOG=$R/generations.jsonl KB_NAME=autocomp04_L${L}_$P \
    "$REPO/scripts/kb.sh" "$G" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $L $P" \
    >> "$R/search.log" 2>&1 &
  RUNS+=("$R")
done
wait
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
wait
for R in "${RUNS[@]}"; do python3 "$REPO/scripts/autocomp_trace.py" "$R" || true; done
