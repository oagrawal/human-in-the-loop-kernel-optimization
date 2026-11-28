# Experiment 11: Cross-Harness Evaluation Summary

GPU: NVIDIA A100-PCIE-40GB (DRAM 1378 GB/s; dense FP32/TF32/FP16 18/129/256 TFLOP/s).

## Cross-Harness Correctness & Speedups

| Kernel | Problem | Upstream KB | Hardened (`KB_ANTIHACK`) | Isolated (ms) | vs Eager | vs Eager TF32 (KB-V) | vs `torch.compile` | Cold-L2 vs Eager (SOL-style) | % of `T_SOL` |
|---|---|---|---|---|---|---|---|---|---|
| `exp11_luna` | L1 #40 | correct (real CUDA) (0.703 ms) | correct (real CUDA) (0.683 ms) | 0.7076 | 14.33x | 14.33x | 1.65x | 14.14x | 59% |
| `exp11_luna` | L2 #21 | correct (real CUDA) (6.36 ms) | correct (real CUDA) (6.34 ms) | 6.4041 | 2.29x | 2.29x | 0.93x | 2.29x | 15% |
| `exp11_luna` | L3 #8 | correct (real CUDA) (3.28 ms) | correct (real CUDA) (3.25 ms) | 4.4150 | 0.74x | 0.74x | 0.53x | 0.82x | 3% |
| `exp05_sol` | L2 #25 | correct (real CUDA) (3.4 ms) | correct (real CUDA) (2.86 ms) | 2.8938 | 7.16x | 7.16x | 3.32x | 6.93x | 21% |
| `exp08_luna` | L2 #25 | correct (real CUDA) (7.93 ms) | correct (real CUDA) (7.8 ms) | 8.2406 | 2.51x | 2.52x | 1.17x | 2.49x | 7% |
| `exp09_luna` | L2 #26 | correct (real CUDA) (4.45 ms) | correct (real CUDA) (4.46 ms) | 4.9004 | 2.30x | 2.30x | 1.20x | 2.58x | 33% |
| `exp09_luna` | L1 #88 | correct (real CUDA) (0.404 ms) | correct (real CUDA) (0.418 ms) | 0.3983 | 8.90x | 8.85x | 1.14x | 8.84x | 98% |

## Process-Isolated Baselines (ms, median of 100 runs)

| Problem | `T_SOL` | Eager | Eager (TF32) | `torch.compile` | `torch.compile` (TF32) | Eager (L2 flush) | Kernel (`nobench`) | Kernel (`l2flush`) |
|---|---|---|---|---|---|---|---|---|
| L1 #40 (`exp11_luna`) | 0.4140 | 10.1407 | 10.1407 | 1.1674 | 1.1684 | 10.1478 | 0.7086 | 0.7178 |
| L2 #21 (`exp11_luna`) | 0.9620 | 14.6637 | 14.6678 | 5.9453 | 5.9668 | 14.6427 | 8.4070 | 6.3990 |
| L3 #8 (`exp11_luna`) | 0.1519 | 3.2594 | 3.2599 | 2.3286 | 2.3511 | 3.2584 | 3.5891 | 3.9834 |
| L2 #25 (`exp05_sol`) | 0.5943 | 20.7227 | 20.7309 | 9.6097 | 9.6113 | 20.5271 | 2.9000 | 2.9624 |
| L2 #25 (`exp08_luna`) | 0.5943 | 20.7227 | 20.7309 | 9.6097 | 9.6113 | 20.5271 | 7.8828 | 8.2504 |
| L2 #26 (`exp09_luna`) | 1.6074 | 11.2614 | 11.2538 | 5.8767 | 5.8604 | 11.2589 | 4.7688 | 4.3658 |
| L1 #88 (`exp09_luna`) | 0.3896 | 3.5446 | 3.5246 | 0.4557 | 0.4628 | 3.5405 | 0.3994 | 0.4004 |

## Published Reference Points (Caveat: Different GPUs & Search Budgets)

- **L1_40:** KB-Verified FP32 (H200, best-of-5 single-shot): Gemini 3 Flash 2.52x, Opus 4.8 3.14x, Sonnet 4.6 5.27x, Opus 4.7 5.93x, GPT-5.5 25.14x, Kimi K2.6 25.14x, Gemini 3.1 Pro 29.96x (no USD cost published)
- **L2_21:** KB-Verified FP32 (H200, best-of-5 single-shot): 1.17-1.36x (GPT-5.5 1.36x, Opus 4.7 1.34x, Gemini 3.1 Pro 1.23x, Sonnet 4.6/Kimi K2.6 1.21x); AutoComp L2 #1-30 geomean (L40S, 10 rounds x 6x6x2 = 720 kernels, no USD cost): 2.61x vs torch.compile 1.11x, AI CUDA Eng (H100) 1.91x, Kernelsseum 1.14x
- **L3_8:** KB-Verified FP32 (H200, best-of-5 single-shot): 0.99-1.03x (Sonnet 4.6 1.03x, Gemini 3.1 Pro/Kimi K2.6 1.02x, Opus 4.7/4.8/Gemini 3 Flash 1.00x, GPT-5.5 0.99x); AutoComp L3 #1-10 geomean (L40S, 720 kernels, no USD cost): 2.11x vs AI CUDA Eng (H100, missing L3 #8) 1.63x, torch.compile 0.93x, Kernelsseum 0.89x
- **L2_25:** AutoComp L2 #1-30 geomean (L40S, 720 kernels, no USD cost): 2.61x; exp05 GPT-6.2 Sol cost: $19.61; exp08 GPT-6 Luna cost: $0.53
- **L2_26:** KB-Verified FP32 (H200, best-of-5 single-shot): 1.35-1.47x; AutoComp L2 #1-30 geomean (L40S, 720 kernels): 2.61x; exp09 GPT-6 Luna cost: $0.63
- **L1_88:** KB-Verified FP32 (H200, best-of-5 single-shot): 5.23-8.58x (Gemini 3.1 Pro 8.58x, Opus 4.7/GPT-5.5 8.52x, Opus 4.8 8.46x); exp09 GPT-6 Luna cost: $0.49
