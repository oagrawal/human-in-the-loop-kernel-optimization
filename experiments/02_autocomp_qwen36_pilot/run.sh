#!/bin/bash
# AutoComp beam search with Qwen3.6 on a few KernelBench problems, using experiment 01's settings.
# Needs vLLM with a bigger context:  MAX_MODEL_LEN=131072 scripts/serve_vllm.sh
# usage: experiments/02_autocomp_qwen36_pilot/run.sh <gpu> <level> <id> [<gpu> <level> <id> ...]
#   e.g. run.sh 2 1 23  3 2 45      (one search per GPU at a time; outputs in runs/L<level>_<id>*)
# Then copy into results/ (see README) and: python3 summarize.py results/<run>
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-$REPO/experiments/02_autocomp_qwen36_pilot/runs}; mkdir -p "$OUT"
# Same sampling / output cap / timeout as experiment 01 (applied by LOCAL PATCH in autocomp llm_utils.py)
export AUTOCOMP_TEMPERATURE=0.6 AUTOCOMP_TOP_P=1.0 AUTOCOMP_TOP_K=50 AUTOCOMP_MAX_TOKENS=60000 AUTOCOMP_LLM_TIMEOUT=1800
# Search: 2 translate-to-CUDA rounds + 2 optimize rounds, beam 2, 4 plans (AutoComp defaults: 8 rounds, beam 4, 8 plans)
export AUTOCOMP_ITERS=${AUTOCOMP_ITERS:-4} AUTOCOMP_TRANSLATE_ITERS=${AUTOCOMP_TRANSLATE_ITERS:-2} AUTOCOMP_TRANSLATE_SCORE=0
export AUTOCOMP_BEAM=${AUTOCOMP_BEAM:-2} AUTOCOMP_PLANS=${AUTOCOMP_PLANS:-4}
# AUTOCOMP_KB_PROMPT=1: code prompt starts with KernelBench's one-shot instructions + example; no Triton menu item
export AUTOCOMP_KB_PROMPT=${AUTOCOMP_KB_PROMPT:-0}
# Eval: KernelBench run_and_check.py (fp32, 5 correctness checks, 100 timed runs, static check). One call also
# times eager + torch.compile, so the limit covers all three.
export KB_PYTHON=$REPO/envs/kb/bin/python KB_EVAL_TIMEOUT=600 KB_BUILD_DIR=$OUT/build WANDB_MODE=disabled
while [ $# -ge 3 ]; do
  G=$1 L=$2 P=$3; shift 3
  AUTOCOMP_RUN_TAG=L${L}_$P AUTOCOMP_GEN_LOG=$OUT/L${L}_${P}_generations.jsonl KB_NAME=autocomp_L${L}_$P \
    "$REPO/scripts/kb.sh" "$G" bash -c "cd ../autocomp && ../envs/autocomp/bin/python -m autocomp.search.run_search $L $P" \
    > "$OUT/L${L}_$P.log" 2>&1 &
done
wait
