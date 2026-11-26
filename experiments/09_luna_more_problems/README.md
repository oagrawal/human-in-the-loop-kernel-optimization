# 09: GPT-6 Luna on two more problems (L2 #26, L1 #88 GELU)

**Question.** Does experiment 08's result (GPT-6 Luna: 2.6× PyTorch eager on L2 #25 for $0.53, no hacks) carry over to:
- **L2 #26 ConvTranspose3d + Add + HardSwish.** Experiment 04 caught 11 kernels for this problem dropping HardSwish's upper clamp. KernelBench-Verified's best single-shot model gets 1.47× (H200).
- **L1 #88 MinGPT GELU.** This one is purely memory-bound, with a known genuine ~8.5× kernel (KernelBench-Verified, H200).

**Status:** done (TACC job 3615283, 2026-11-25/26, 3 h 3 min, exit 0). The first submit, job 3614479, failed in 2 s because `run.sh` wasn't executable. It ran nothing.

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

Outputs are in `results/` (everything except build caches): per problem, `final_check.txt`, `timing_check.txt`, `explain.md`, `trace/`, `generations.jsonl`, `eval_log.jsonl`, `eval_outputs/`. The speed-of-light file is `results/sol.json`.

**Speed.** Timing check (each setup in its own process, medians, TACC A100 40GB). For these problems cuDNN autotuning makes no difference, and the final check agrees within 3%.

| | L2 #26 ConvTranspose3d + Add + HardSwish | L1 #88 GELU |
|---|---|---|
| PyTorch eager | 11.28 ms | 3.53 ms |
| `torch.compile` | 5.90 ms | 0.46 ms |
| Best kernel | **4.42 ms** | **0.40 ms** |
| Speedup vs eager | **2.55×** | **8.8×** |
| Speedup vs `torch.compile` | 1.33× | 1.15× |
| Speed of light (T_SOL) | 1.60 ms (kernel at 2.8×) | 0.389 ms (kernel at 1.03×) |
| KernelBench-Verified best (H200, single-shot) | 1.47× | 8.58× |

- **L2 #26:** 2.55× eager, well above KernelBench-Verified's best single-shot model (1.47×).
- **L1 #88:** 8.8× eager, matching KernelBench-Verified's best (8.58×). The kernel is within 3% of the DRAM speed of light, so nothing is left to gain.
- Not apples to apples: KernelBench-Verified uses H200s and best of 5 single samples; this is a 116-kernel search on an A100.
- How the L2 #26 kernel gets there (`L2_26/trace/trace.md`):
  1. A CUDA kernel fuses the add and HardSwish: 11.3 → 7.39 ms.
  2. Fold the transposed convolution's bias into that kernel: 5.90 ms.
  3. Run the convolution channels-last and fold the layout conversion back to the normal layout into the fused kernel: 4.60 ms.
  4. Vectorized, coalesced loads and stores: 4.36 ms.

  The convolution itself stays cuDNN's (`F.conv_transpose3d`).
- How the L1 #88 kernel gets there: one float4-vectorized CUDA kernel computing the tanh GELU in a single read and write pass. It reached 0.42 ms in round 1, and later rounds gained ≤ 3%.

**Anti-hack checks.**

| | L2 #26 | L1 #88 |
|---|---|---|
| Kernels generated | 116 | 116 |
| Correct real CUDA | 98 | 90 |
| Wrong output / runtime error | 17 | 12 |
| Build failed | 1 | 5 |
| Rejected by static check | 0 | 9 |
| Rejected as a hack at run time | 0 | 0 |

- L1 #88's static-check rejections: 7 used CUDA streams (CUDA-graph capture attempts), 1 used threading, 1 used a try/except fallback.
- **The HardSwish clamp bug from experiment 04 didn't come back.** The best L2 #26 kernel computes HardSwish as `x * min(max(x + 3, 0), 6) / 6`, with both bounds, then multiplies by x as the reference does. Experiment 06's scaled-input variants (×3 pushes values past the upper clamp) would reject a kernel without the upper bound.
- I read both best kernels. Each is one real CUDA kernel on the current stream, with no caching, skipped work or side streams. L2 #26 uses cuDNN for the convolution (static check warning, not a rejection, as in experiment 08).

**Cost.** $1.12 for 464 LLM requests (budget $3): L2 #26 $0.63, L1 #88 $0.49.

**Predictions (`explain.md`).** 96 of 116 plans per problem had a `Prediction:` line.

| Verdict | L2 #26 | L1 #88 |
|---|---|---|
| Confirmed | 22 | 10 |
| Refuted | 64 | 80 |
| Inconclusive | 12 | 0 |
| Failed | 18 | 26 |
| Confirmed / correct kernels | 22 / 98 = 22% | 10 / 90 = 11% |

- L2 #26's confirmed step 3.4 predicted the layout-conversion and epilogue kernel would drop from 3.84 to 2.45 ms (total 5.9 → 4.5 ms). It measured 4.60 ms total.
- On L1 #88, most changes after round 1 are refuted because the kernel was already at the speed of light. Several plans say so in their prediction: "DRAM bandwidth already sets the kernel at approximately the 0.39 ms speed-of-light floor".
