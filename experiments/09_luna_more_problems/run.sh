#!/bin/bash
# Experiment 09: experiment 08's exact search and checks (GPT-6 Luna, KB_ANTIHACK, explainability) on two more problems:
#   L2 #26 ConvTranspose3d + Add + HardSwish on GPUs 0,1 and L1 #88 MinGPT GELU on GPU 2, in one TACC job.
# Steps:
#   1. sol.json for this node type (A100 40GB) with L1 #88 added, measured on GPU 0 before any search starts (idle GPU)
#   2. experiment 08's run.sh with SOL / OUT pointing here (search, final check, trace, explain.md)
#   3. timing check: eager / torch.compile / best kernel, each in its own process (experiment 08 found the final
#      check's eager time too low when a kernel turns on cudnn.benchmark process-wide)
# usage (TACC, repo root): NO_VLLM=1 TIME=8:00:00 NAME=exp09 tacc/submit.sh experiments/09_luna_more_problems/run.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
export OUT=$HERE/runs SOL=$HERE/runs/sol.json; mkdir -p "$OUT"
[ -s "$SOL" ] || "$REPO/scripts/kb.sh" 0 "$REPO/envs/kb/bin/python" "$REPO/scripts/sol_bound.py" --out "$SOL" \
  --problem 2:26 --problem 1:88 --problem 2:25 > "$OUT/sol_bound.log" 2>&1
python3 -c "import json,sys; p=json.load(open(sys.argv[1]))['problems']; assert {'L2_26','L1_88'} <= set(p)" "$SOL"
"$REPO/experiments/08_autocomp_luna_explain/run.sh" 0,1 2 26 2 1 88
for R in "$OUT"/L2_26 "$OUT"/L1_88; do
  L=${R##*/L}; L=${L%%_*}; P=${R##*_}; G=$(cat "$R/gpu"); G=${G%%,*}
  REF=$(ls "$REPO"/KernelBench/KernelBench/level$L/${P}_*.py); K=$R/autocomp_output/best_candidate_so_far.py
  : > "$R/timing_check.txt"
  for mode in ref ref_bench ref_compile ref_compile_bench kernel kernel_nobench; do
    "$REPO/scripts/kb.sh" "$G" "$REPO/envs/kb/bin/python" "$REPO/experiments/08_autocomp_luna_explain/timing_check.py" \
      "$REF" "$K" "$mode" >> "$R/timing_check.log" 2>&1 || echo "$mode FAILED" >> "$R/timing_check.log"
    tail -1 "$R/timing_check.log" | tee -a "$R/timing_check.txt"
  done
done
