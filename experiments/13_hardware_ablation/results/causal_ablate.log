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
