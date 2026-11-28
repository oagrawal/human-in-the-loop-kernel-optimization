# Experiment 13: Hardware-Feedback Ablation + Causal Step-Undo (L2 #25)

## Part A: Hardware-Feedback Ladder (`gpt-6-luna`, TACC A100 40GB)

| Arm | Hardware Feedback | Best Kernel | vs Eager | vs `torch.compile` | % of `T_SOL` | Correct Kernels | Predictions Confirmed | LLM Calls | Cost |
|---|---|---|---|---|---|---|---|---|---|
| `latency_only` | Latency only (no profile, no HW facts, no NCU) | 12.67 ms | 1.64x | 0.77x | 5% | 66/116 | 4/66 (6%) | 232 | $0.44 |
| `profile_only` | + torch.profiler (`KB_PROFILE`) | 7.79 ms | 2.68x | 1.26x | 8% | 79/112 | 14/79 (18%) | 224 | $0.48 |
| `profile_plus_sol` | + `HW_FACTS` (`T_SOL` & GPU peaks) | 8.10 ms | 2.54x | 1.19x | 7% | 62/112 | 7/62 (11%) | 224 | $0.50 |
| `all_hw (exp08)` | + `KB_NCU` (all 3 on, TACC exp08) | 7.83 ms | 2.64x | 1.24x | 8% | 70/112 | 11/70 (16%) | 224 | $0.53 |

*(Note: without `KB_PROFILE`, `explain_run.py` cannot match named target kernels in profiles, so faster steps are marked `inconclusive`.)*

# Part B: Causal Step-Undo Ablation on exp 08 Best L2 #25 Kernel

Baselines (process-isolated, median of 100): PyTorch eager = `20.66 ms`, `torch.compile` = `9.63 ms`.

| Variant | Change Undone | Correct | Median (ms) | Delta vs Full | Slowdown vs Full | Speedup vs Eager |
|---|---|---|---|---|---|---|
| `full` | All 5 optimizations active (exp 08 best kernel) | True | 8.26 | +0.00 | 1.00x | 2.50x |
| `minus_early_exit` | Undo step 5: disable min <= -8 warp early exit | True | 8.22 | -0.04 | 1.00x | 2.51x |
| `minus_float4` | Undo step 4: scalar loads instead of float4 | True | 8.92 | +0.66 | 1.08x | 2.32x |
| `minus_channels_last` | Undo step 3: NCHW conv2d + explicit channels_last conversion before fused_post | True | 13.35 | +5.09 | 1.62x | 1.55x |
| `minus_cudnn_bench` | Undo step 2: turn off cudnn.benchmark autotuning | False | - | - | - | - |
| `minus_fused_cuda` | Undo step 1: keep channels_last + cudnn.benchmark, run bias+min+tanh+tanh in PyTorch | True | 15.57 | +7.31 | 1.88x | 1.33x |
