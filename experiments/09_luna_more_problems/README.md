# 09: GPT-6 Luna on two more problems (L2 #26, L1 #88 GELU)

**Question.** Does experiment 08's result (GPT-6 Luna: 2.6× PyTorch eager on L2 #25 for $0.53, no hacks) carry over to:
- **L2 #26 ConvTranspose3d + Add + HardSwish.** Experiment 04 caught 11 kernels for this problem dropping HardSwish's upper clamp. KernelBench-Verified's best single-shot model gets 1.47× (H200).
- **L1 #88 MinGPT GELU.** This one is purely memory-bound, with a known genuine ~8.5× kernel (KernelBench-Verified, H200).

**Status:** prepared, not run.

## Settings

Same as [experiment 08](../08_autocomp_luna_explain/), with these differences:

| Setting | Value |
|---|---|
| Problems | **L2 #26 on GPUs 0,1; L1 #88 on GPU 2**, in one TACC job (experiment 08: one problem on 3 GPUs) |
| Speed-of-light file | **`runs/sol.json`, measured by the job on GPU 0 before the searches start** (L2 #26, L1 #88, L2 #25), TACC A100 40GB |
| Budget | `BUDGET_USD=3` across both problems |
| Extra step | **Timing check**: eager, `torch.compile` and the best kernel, each in its own process, with cuDNN autotuning off and on (`timing_check.txt`). Experiment 08's final check timed eager too low |

Comparison points ([KernelBench-Verified leaderboard](https://scalingintelligence.stanford.edu/kernelbenchverifiedleaderboard/), FP32, best of 5 single-shot samples per model, H200, eager baseline with TF32 matmuls; May 2026):
- L2 #26: 1.35–1.47× across 7 models.
- L1 #88: 5.23–8.58×.

## Reproduce

```bash
# on TACC, repo root; ~/.openai_env holds `export OPENAI_API_KEY=...` (chmod 600)
NO_VLLM=1 TIME=4:00:00 NAME=exp09 tacc/submit.sh experiments/09_luna_more_problems/run.sh
```

## Results

*Pending.*
