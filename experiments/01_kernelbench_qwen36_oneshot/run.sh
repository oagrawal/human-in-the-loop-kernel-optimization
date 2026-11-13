#!/bin/bash
# Experiment 01: Qwen3.6-35B-A3B, one-shot (1 sample/problem), KernelBench levels 1-3, fp32, A100.
# Prereqs: scripts/setup_kb_env.sh (once) and scripts/serve_vllm.sh (vLLM up on GPUs 0,1).
# Writes everything to $OUT (default ./runs, gitignored). Each step skips work already done.
#   LEVELS="1 2 3"   SUBSET="23 23" (first last problem id; default all)   EVAL_GPUS=2,3   BASELINE_GPU=3
#   STEPS="baselines gen eval analysis"   To resume after generation use STEPS="eval analysis": rerunning gen
#   would resample problems the model failed (no kernel), which is not a fair rerun.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); KB="$REPO/scripts/kb.sh"
OUT=${OUT:-$HERE/runs}; LEVELS=${LEVELS:-"1 2 3"}; SUBSET=${SUBSET:-}
EVAL_GPUS=${EVAL_GPUS:-2,3}; BASELINE_GPU=${BASELINE_GPU:-3}; STEPS=${STEPS:-"baselines gen eval analysis"}
step() { [[ " $STEPS " == *" $1 "* ]]; }
N_EVAL=$(echo "$EVAL_GPUS" | tr ',' '\n' | wc -l)
SUBSET_ARG=${SUBSET:+"subset=($(echo $SUBSET | tr ' ' ','))"}
mkdir -p "$OUT/logs" "$OUT/baselines" "$OUT/kernelbench_analysis"
export KERNELBENCH_GEN_LOG="$OUT/generations.jsonl" KERNELBENCH_LLM_TIMEOUT=1800
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status.txt"; }

# 1) Baselines (eager + torch.compile, fp32) on one GPU, in parallel with generation.
step baselines && ( for L in $LEVELS; do
    "$KB" "$BASELINE_GPU" python "$HERE/baseline_times.py" "$OUT/baselines" "$L" $SUBSET > "$OUT/logs/baseline_L$L.log" 2>&1
    log "baselines L$L exit=$?"
  done ) &

# 2) Generation: 32 concurrent requests to vLLM. Limits: 60K output tokens (thinking + answer), 30 min per request.
step gen && for L in $LEVELS; do
  "$KB" "$BASELINE_GPU" python scripts/generate_samples.py run_name=q36_L$L dataset_src=local level=$L $SUBSET_ARG \
    server_type=openai model_name=hosted_vllm/default temperature=0.6 max_tokens=60000 num_workers=32 \
    runs_dir="$OUT" log_prompt=True > "$OUT/logs/gen_L$L.log" 2>&1
  log "generation L$L exit=$? kernels=$(ls "$OUT"/q36_L$L/*_kernel.py 2>/dev/null | wc -l)"
done
wait

# 3) Eval: one kernel per GPU at a time, 300 s limit. Two passes: pass 2 retries kernels whose
#    compile error KernelBench misread as a file-lock race (see LOCAL PATCH in eval_from_generations.py).
step eval && for pass in 1 2; do for L in $LEVELS; do
  "$KB" "$EVAL_GPUS" python scripts/eval_from_generations.py run_name=q36_L$L dataset_src=local level=$L $SUBSET_ARG \
    runs_dir="$OUT" "gpu_arch=['Ampere']" num_gpu_devices=$N_EVAL timeout=300 build_cache=True num_cpu_workers=16 \
    kernel_eval_build_dir="$OUT/build" >> "$OUT/logs/eval_L$L.log" 2>&1
  log "eval pass$pass L$L exit=$?"
done; done

# 4) KernelBench's own analysis (fast_p etc.) against both baselines, then our summary tables.
step analysis && for L in $LEVELS; do for B in baseline_time_torch baseline_time_torch_compile_inductor_default; do
  "$KB" "$BASELINE_GPU" python scripts/benchmark_eval_analysis.py run_name=q36_L$L level=$L hardware=A100 baseline=$B \
    baseline_file="$OUT/baselines/$B.json" eval_results_dir="$OUT" 2>&1 \
    | sed -n '/Eval Summary/,$p' > "$OUT/kernelbench_analysis/L${L}_$B.txt"
done; done
step analysis && python3 "$HERE/summarize.py" "$OUT" && log "done: $OUT/summary.md"
