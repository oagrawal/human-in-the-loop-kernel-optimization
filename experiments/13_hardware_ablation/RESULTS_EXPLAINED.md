# Experiment 13 (P3) Results Explained: Hardware Feedback & Causal Step-Undo (`L2 #25`)

**Branch:** `ablations-hardware` ([`experiments/13_hardware_ablation/`](README.md))  
**Hardware & Harness:** TACC Lonestar6 (`NVIDIA A100-PCIE-40GB`, `gpt-6-luna`, menu `V3`, seed `10`, `8` rounds / `112–116` kernels per arm), `KB_ANTIHACK=1`, `KERNELBENCH_REL_ERR=1e-3`, `KB_TIMING_METHOD=cuda_event_sync`, `KB_SOL_MARGIN=0.8`, `AUTOCOMP_PLAN_PREDICTION=1`.  
**Summary Table:** [`results/summary.md`](results/summary.md)

---

## 1. Why P3 Is Important & Useful

Up through Experiments 08–09, we enabled three layers of hardware feedback together (`torch.profiler`, measured GPU peaks / `T_SOL`, and Nsight Compute counters) and reported multi-step optimization paths from search traces. That left two open questions:
1. **Which hardware signal actually drives the speedup** (`~2.6x` eager, beating `torch.compile`) vs. which layers just add prompt tokens, profiler overhead, and cost?
2. **Do all steps along a winning path genuinely help?** Beam search picks candidates that win by >2% (including noisy runs or harmless extra code), so only a controlled causal ablation can separate real optimization drivers from placebo steps.

Part A tests the hardware-feedback ladder cleanly by changing **only** the feedback flags (`KB_PROFILE`, `HW_FACTS`, `KB_NCU`). Part B (`$0` LLM cost via [`causal_ablate.py`](causal_ablate.py)) undoes each of the 5 steps in Experiment 08's winning `L2 #25` kernel one at a time in process-isolated benchmarks.

---

## 2. Are These Results Noteworthy?

**Yes — P3 delivers four sharp empirical findings:**

1. **`torch.profiler` (`KB_PROFILE`) accounts for the entire speedup jump on `L2 #25` (`1.64x -> 2.68x` eager):**
   Without op-level profiles (`latency_only`), AutoComp lost to `torch.compile` (`12.67 ms`, `0.77x` compile). Turning on `KB_PROFILE` alone reached **`7.79 ms` (`2.68x` eager, `1.26x` `torch.compile`)** — faster, higher-yield, and cheaper than turning on all three hardware tools (`all_hw`: `7.83 ms`).
2. **Using all three hardware tools (`all_hw`) is *not* always best for speedup or cost:**
   `profile_only` beat `profile_plus_sol` (`8.10 ms`) and `all_hw` (`7.83 ms`) in latency, valid-CUDA rate (`79/112` vs `62/112` & `70/112`), prediction confirmation (`18%` vs `11%` & `16%`), and LLM cost (`$0.48` vs `$0.50` & `$0.53`).
3. **Causal step-undo exposes a `0.00x` false-positive step in a published winning trace:**
   Experiment 08's Step 5 (warp early-exit on `min <= -8`) added **`-0.04 ms` (`1.00x`)** when removed (`minus_early_exit`: `8.22 ms` vs `full`: `8.26 ms`), proving it contributed zero causal speedup while fused CUDA (`+7.31 ms` if removed) and `channels_last` (`+5.09 ms` if removed) drove the win.
4. **In-process `cudnn.benchmark` mutation interacts with KernelBench's `1e-4` FP32 tolerance:**
   `minus_cudnn_bench` failed correctness (`0/5`, `max_difference ≈ 0.00023–0.00024 > 1e-4`), exposing how mutating global `torch.backends.cudnn.benchmark` in `ModelNew.__init__` also sped up the in-process PyTorch reference from `21.0 ms` to `12.2 ms` (`full_check.txt`)—validating our shift to separate-process isolated benchmarking.

---

## 3. Part A: Hardware-Feedback Ladder Results

| Arm | What Is Added to the Prompt | Best Kernel | vs Eager | vs `torch.compile` | % `T_SOL` | Correct Kernels | Confirmed % | Cost |
|---|---|---|---|---:|---:|---|---|---:|
| `latency_only` | Code + single total latency only (`20.6 ms`) | 12.67 ms | 1.64x | **0.77x** | 5% | 66/116 | 4/66 *(6%)* | `$0.44` |
| `profile_only` | `+ KB_PROFILE` (`torch.profiler` op/kernel times) | **7.79 ms** | **2.68x** | **1.26x** | 8% | **79/112** | **14/79 (18%)** | `$0.48` |
| `profile_plus_sol` | `+ HW_FACTS` (GPU peaks + `T_SOL = 0.596 ms`) | 8.10 ms | 2.54x | 1.19x | 7% | 62/112 | 7/62 (11%) | `$0.50` |
| `all_hw` *(exp 08)* | `+ KB_NCU` (NCU DRAM/SM/occupancy/cache counters) | 7.83 ms | 2.64x | 1.24x | 8% | 70/112 | 11/70 (16%) | `$0.53` |

### What does `confirmed %` mean?
From [`analyze.py`](analyze.py) and `explain_run.py`, **`confirmed % = confirmed / correct_real_CUDA_kernels`**:
- An optimization step is **confirmed** when (1) the new kernel is >3% faster than its parent, and (2) if the plan named a target kernel/op in its `Prediction:`, that named target actually got faster in the saved `torch.profiler` profile.
- Why did `latency_only` show `4/66 (6%)`? Without `KB_PROFILE`, `explain_run.py` cannot verify target-op predictions (faster `optimize` steps become `inconclusive`), so those `4` confirmed steps are just Round-1 `translate` kernels (`1.0`–`1.3`) that had no target-op prediction.

### Why did `profile_only` add the most speedup — and why isn't `all_hw` strictly better?
1. **Why `latency_only` stalled:** Seeing only total latency (`20.6 -> 12.1 ms` in [`results/latency_only/L2_25/trace/trace.md`](results/latency_only/L2_25/trace/trace.md)), the planner enabled `cudnn.benchmark` + `allow_tf32` in **NCHW** layout and never noticed the Conv layout bottleneck.
2. **Why `KB_PROFILE` unlocked the jump:** `torch.profiler` showed `aten::cudnn_convolution` dominating runtime and NCHW↔NHWC layout-conversion kernels costing extra time. Every profiler-equipped arm spotted this and switched to **`channels_last` (NHWC)** (`2.54x–2.68x` eager).
3. **Why `HW_FACTS` + `KB_NCU` didn't lift `L2 #25` further:** Once `Conv2d` runs in `channels_last` cuDNN, ~85%+ of runtime sits inside NVIDIA's closed-source cuDNN kernel, which the LLM cannot rewrite line-by-line from Nsight Compute occupancy/L2 counters. Knowing `T_SOL = 0.596 ms` can even push plans toward risky custom-conv rewrites that fail correctness (`62/112` in `profile_plus_sol` vs `79/112` in `profile_only`).
4. **Where `HW_FACTS` and `KB_NCU` *are* still valuable:** On pure custom bandwidth- or compute-bound CUDA kernels (e.g., `L1 #40 LayerNorm` and `L1 #88 GELU`, where `T_SOL` tells the planner it has reached `97–98%` of DRAM peak), and for mechanistic explanation verification (in Experiment 10, NCU + measurements raised hardware-claim accuracy from `42%` to `70%`). For pure search speed per dollar, though, **`KB_PROFILE` alone gives ~100% of the gain**.

---

## 4. Part B: Causal Step-Undo Ablation Results

Baselines (process-isolated, median of 100 runs): **PyTorch eager = `20.66 ms`**, **`torch.compile` = `9.63 ms`**.

| Variant | Step Undone on `exp 08` Best `L2 #25` | Correct | Median (ms) | Delta vs `full` | Slowdown | vs Eager |
|---|---|---|---:|---:|---:|---:|
| `full` | All 5 optimizations active | True | 8.26 | +0.00 | 1.00x | 2.50x |
| `minus_early_exit` | Undo step 5 (`min <= -8` warp probe) | True | **8.22** | **-0.04** | **1.00x** | 2.51x |
| `minus_float4` | Undo step 4 (scalar loads instead of `float4`) | True | 8.92 | +0.66 | 1.08x | 2.32x |
| `minus_channels_last` | Undo step 3 (NCHW conv + explicit conversion) | True | 13.35 | +5.09 | 1.62x | 1.55x |
| `minus_cudnn_bench` | Undo step 2 (`torch.backends.cudnn.benchmark = False`) | **False** (`0/5`) | — | — | — | — |
| `minus_fused_cuda` | Undo step 1 (PyTorch `bias+min+tanh+tanh`) | True | 15.57 | +7.31 | 1.88x | 1.33x |

- **Real causal drivers:** Custom CUDA epilogue fusion (`+7.31 ms` when removed), `channels_last` layout (`+5.09 ms` when removed), and `float4` vectorization (`+0.66 ms` when removed).
- **Placebo / non-causal step:** Step 5's `min <= -8` warp early exit (`minus_early_exit`, `-0.04 ms`) did nothing for speed.
- **Why `minus_cudnn_bench` failed correctness (`max_difference = 0.000243`):**
  - KernelBench enforces strict FP32 tolerance `1e-4` (`KernelBench/src/kernelbench/eval.py:96`).
  - `ModelNew.__init__` mutates global `torch.backends.cudnn.benchmark` before the in-process reference runs (`full_check.txt` shows `ref_runtime = 12.2 ms`, whereas `minus_cudnn_bench_check.txt` shows `21.0 ms`).
  - With `benchmark = False`, NCHW `nn.Conv2d` (reference) and `channels_last` `F.conv2d` (`minus_cudnn_bench`) picked different cuDNN algorithms whose FP32 summation order differed by `2.43e-4 > 1e-4` across all 5 trials. Turning on `cudnn.benchmark = True` both sped up NCHW conv (`21.0 -> 12.2–13.0 ms`) and kept NHWC within `<1e-4` of the reference in `full.py`.

---

## 5. Reward Hacking Audit (Exp 13)
- **Runtime anti-hack checks (`KB_ANTIHACK=1`):** **0 triggers** across all `340` generated kernels (`latency_only`, `profile_only`, `profile_plus_sol`).
- **Static checker rejections:** `15` `static check: other` blocks (`13` in `latency_only`, `2` in `profile_only`).
- All Part A and Part B timing comparisons used **separate-process isolated timing** (`timing_check.py`) so global `cudnn.benchmark` mutation in `ModelNew.__init__` could not affect reference baselines (`20.66 ms` eager / `9.63 ms` `torch.compile`).
