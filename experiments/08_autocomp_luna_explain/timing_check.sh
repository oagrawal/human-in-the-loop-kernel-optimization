#!/bin/bash
# Re-time experiment 08's reference and best kernel, one configuration per process (see timing_check.py).
# usage (TACC, repo root): NO_VLLM=1 TIME=0:45:00 NAME=exp08tc tacc/submit.sh experiments/08_autocomp_luna_explain/timing_check.sh 0
# Output: runs/timing_check.txt (one line per configuration), runs/timing_check.log (everything)
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
G=${1:-0}
REF=$REPO/KernelBench/KernelBench/level2/25_Conv2d_Min_Tanh_Tanh.py
K=$HERE/results/L2_25/trace/best_kernel.py; [ -f "$K" ] || K=$HERE/runs/L2_25/trace/best_kernel.py
OUT=$HERE/runs/timing_check.txt LOG=$HERE/runs/timing_check.log
mkdir -p "$HERE/runs"; : > "$OUT"; : > "$LOG"
for round in 1 2; do  # twice, to see run-to-run spread
  for mode in ref ref_bench ref_compile ref_compile_bench kernel kernel_nobench; do
    "$REPO/scripts/kb.sh" "$G" "$REPO/envs/kb/bin/python" "$HERE/timing_check.py" "$REF" "$K" "$mode" >> "$LOG" 2>&1 \
      || echo "$mode FAILED (see timing_check.log)" >> "$LOG"
    tail -1 "$LOG" | sed "s/^/round $round  /" | tee -a "$OUT"
  done
done
