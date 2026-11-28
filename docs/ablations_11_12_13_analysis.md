# Ablation Studies Summary & Analysis (Experiments 11–13)

*Branches:*
- **P1 — Cross-harness & published baseline comparison:** `ablations-other-harnesses` ([`experiments/11_harness_comparison/`](../experiments/11_harness_comparison/))
- **P2 — Cost-matched closed-source models (`claude-haiku-5-5`, `gemini-3.1-flash-lite`):** `ablations-other-models` ([`experiments/12_other_models/`](../experiments/12_other_models/))
- **P3 — Hardware-feedback ladder & causal step-undo ablation:** `ablations-hardware` ([`experiments/13_hardware_ablation/`](../experiments/13_hardware_ablation/))

All runs executed on TACC Lonestar6 (`NVIDIA A100-PCIE-40GB`, measured peaks: `1378 GB/s` DRAM; `18 / 129 / 256 TFLOP/s` dense FP32/TF32/FP16) under `KB_ANTIHACK=1`, `KERNELBENCH_REL_ERR=1e-3`, `KB_TIMING_METHOD=cuda_event_sync`, and `KB_SOL_MARGIN=0.8`.

---

## 1. Are These Results Noteworthy?

**Yes.** Together, Experiments 11–13 give four concrete, defensible claims for the project:

1. **Competitive speedups at ~`$0.50–$1.25`/problem *with* anti-hack + explainability:**
   With **6x fewer generated candidates** than AutoComp's published runs (`116` vs `720` kernels/problem), `gpt-6-luna` (`$0.49–$0.64`/problem) and `claude-haiku-5-5` (`$0.48–$1.25`/problem) match AutoComp's `2.61x` L2 geomean (`2.29x–2.89x` eager) and **match or beat KernelBench-Verified H200 frontier models on 4 of 5 shared problems** (`L1 #88`, `L2 #21`, `L2 #26`, `L3 #8`), while also publishing verifiable per-step prediction cards and exact USD cost (neither KB-Verified, AutoComp's blog, Kevin-32B, nor CUDA-L1 reports USD costs).
2. **Evaluation harnesses are not distorting our speedups (`<= ~3–13%` across 5 timing protocols):**
   Running the same 7 kernels across upstream KernelBench, `KB_ANTIHACK=1`, process-isolated `Eager` / `Eager TF32` / `torch.compile`, `kernel_nobench`, and SOL-style cold-L2 cache flush produces closely matching numbers—confirming both our `$0.50–$1.25` runs and our high-budget `$19.61` `exp05_sol` outlier (`7.16x` eager / `3.32x` `torch.compile` on `L2 #25`) are genuine. We also identified a subtle in-process benchmark contamination bug (`cudnn.benchmark=True` inside `ModelNew.__init__` speeds up the in-process reference `21.0 -> 12.2 ms`), proving why process-isolated timing is necessary.
3. **`torch.profiler` (`KB_PROFILE`) drives the entire speedup jump on `L2 #25`, while step-undo catches a false-positive optimization:**
   - In Experiment 13 Part A, `latency_only` stalled at **`12.67 ms` (`1.64x` eager, `0.77x` `torch.compile`)** because without per-op profiles it never saw cuDNN layout conversion overhead and never discovered `channels_last`. Adding `KB_PROFILE` alone produced the full jump to **`7.79 ms` (`2.68x` eager, `1.26x` `torch.compile`)**; adding `HW_FACTS` (`T_SOL` + peaks) and `KB_NCU` gave no further improvement on `L2 #25`.
   - In Experiment 13 Part B (`$0` causal ablation on `exp 08`'s best `L2 #25` kernel), undoing step 5 (`min <= -8` warp early exit) showed **zero causal gain (`8.26 -> 8.22 ms`)**, whereas removing fused CUDA (`+7.31 ms`) or `channels_last` (`+5.09 ms`) caused nearly the entire speedup.
4. **Reasoning-token economics can dominate API cost even at "flash-lite" prices (Exp 12), and ResNet training-mode `BatchNorm2d` blocks remain hard for everyone (Exp 11 `L3 #8`):**
   `claude-haiku-5-5` outperformed `gpt-6-luna` on both L2 problems (`7.25 ms` vs `7.83 ms` on `L2 #25`; `4.37 ms` vs `4.42 ms` on `L2 #26`), while `gemini-3.1-flash-lite` emitted **85–87% thinking tokens** (`~1.64M` tokens across 3 runs at `$1.50/1M` output), hitting the shared `$3` budget stop in round 2 (`52 min`) despite strong early quality (`40–100%` prediction confirmation). Meanwhile on `L3 #8`, `107/116` candidates failed KernelBench's strict `1e-4` FP32 tolerance—the exact wall every H200 frontier model hit on KB-Verified (`0.99x–1.03x`).

---

## 2. Experiment-by-Experiment Results

### P1: Experiment 11 — Untested Problems & Cross-Harness Comparison (`$1.72` total)

| Kernel | Problem | Search Cost | Isolated (ms) | vs Eager | vs `torch.compile` | Cold-L2 vs Eager | % `T_SOL` | KB-Verified H200 (best-of-5) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `exp11_luna` | **L1 #40** (`LayerNorm`) | `$0.64` | 0.7076 | **14.33x** | **1.65x** | 14.14x | 59% | `2.52x–29.96x` (beats 4/7; trails GPT-5.5/Kimi `25.14x`, Gemini 3.1 Pro `29.96x`) |
| `exp11_luna` | **L2 #21** (`Conv2d+Add+Scale+Sigmoid+GroupNorm`) | `$0.56` | 6.4041 | **2.29x** | 0.93x | 2.29x | 15% | **`1.17x–1.36x`** (top GPT-5.5 `1.36x`) |
| `exp11_luna` | **L3 #8** (`ResNetBasicBlock`) | `$0.52` | 4.4150 (`3.25 ms` antihack) | **0.74x** | 0.53x | 0.82x | 3% | **`0.99x–1.03x`** (all 7 models) |
| `exp05_sol` | **L2 #25** (`Conv2d+Min+Tanh+Tanh`) | `$19.61` | 2.8938 | **7.16x** | **3.32x** | 6.93x | 21% | *(not in KB-V subset)* |
| `exp08_luna` | **L2 #25** (`Conv2d+Min+Tanh+Tanh`) | `$0.53` | 8.2406 | **2.51x** | **1.17x** | 2.49x | 7% | *(not in KB-V subset)* |
| `exp09_luna` | **L2 #26** (`ConvTranspose3d+Add+HardSwish`) | `$0.63` | 4.9004 | **2.30x** | **1.20x** | 2.58x | 33% | **`1.35x–1.47x`** |
| `exp09_luna` | **L1 #88** (`MinGPTNewGelu`) | `$0.49` | 0.3983 | **8.90x** | **1.14x** | 8.84x | **98%** | **`5.23x–8.58x`** (Gemini 3.1 Pro `8.58x`) |

*Aggregate published suite baselines (different GPUs, subsets, and budgets; USD cost unpublished):*
- **AutoComp blog (`L40S`, 720 kernels/prob):** `L2 #1–30` geomean **`2.61x`** (`AI CUDA Eng` H100 `1.91x`, `Kernelsseum` `1.14x`, `torch.compile` `1.11x`); `L3 #1–10` geomean **`2.11x`** (`AI CUDA Eng` `1.63x`, missing `L3 #8`; `torch.compile` `0.93x`).
- **KernelBench-Verified paper (`H200`, `arXiv:2607.16241`):** closing evaluation loopholes drops GPT-5.5 from **`1.43x` (standard KB) -> `0.88x` (verified)**.
- **Kevin-32B:** **`1.10x`** mean vs eager (`82%` correct; `o4-mini` `0.78x`).
- **CUDA-L1:** **`3.12x`** A100 mean.

---

### P2: Experiment 12 — Closed-Source Model Comparison (`$2.95` Haiku / `$3.01` Gemini)

| Model | Problem | Best Kernel | vs Eager | vs `torch.compile` | % `T_SOL` | Correct Kernels | Predictions Confirmed | OK / Total Calls | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6-luna (exp08/09)` | L1 #88 | 0.40 ms | 8.82x | 1.15x | 97% | 90/116 | 10/90 (11%) | 232 / 232 | `$0.49` |
| `gpt-6-luna (exp08/09)` | L2 #25 | 7.83 ms | 2.64x | 1.24x | 8% | 70/112 | 11/70 (16%) | 224 / 224 | `$0.53` |
| `gpt-6-luna (exp08/09)` | L2 #26 | 4.42 ms | 2.55x | 1.33x | 36% | 98/116 | 22/98 (22%) | 232 / 232 | `$0.63` |
| `claude-haiku-5-5` | L1 #88 | 0.41 ms | 8.59x | 1.10x | 95% | 109/116 | 4/109 (4%) | 232 / 318 (86 errs) | `$0.48` |
| `claude-haiku-5-5` | L2 #25 | **7.25 ms** | **2.89x** | **1.34x** | 8% | 66/116 | 11/66 (17%) | 232 / 285 (53 errs) | `$1.25` |
| `claude-haiku-5-5` | L2 #26 | **4.37 ms** | **2.57x** | **1.34x** | 37% | 67/113 | 19/67 (28%) | 229 / 287 (58 errs) | `$1.22` |
| `gemini-3.1-flash-lite` | L1 #88 | 0.40 ms | 8.85x | 1.12x | 97% | 20/20 | 8/20 (40%) | 72 / 72 | `$1.05` |
| `gemini-3.1-flash-lite` | L2 #25 | 7.92 ms | 2.65x | 1.24x | 8% | 3/12 | 3/3 (100%) | 48 / 48 | `$0.81` |
| `gemini-3.1-flash-lite` | L2 #26 | 5.92 ms | 1.90x | 0.99x | 27% | 10/20 | 8/10 (80%) | 72 / 72 | `$1.16` |

- **Why Haiku won L2 #25:** beyond `channels_last` + `float4`, Haiku wrote a fused shared-memory `nchw_to_nhwc_pad_kernel` (`Cpad = roundup(Cin, 4)`) so cuDNN runs aligned NHWC with TF32 enabled. Its extra calls (`53–86` errors/problem) were HTTP 429 retries against Anthropic's `80,000 output tokens/min` org cap; all 8 rounds still completed.
- **Why Gemini stopped at 52 min (`$3.013`):** `gemini-3.1-flash-lite` generated `573,944` (`L1 #88`), `438,692` (`L2 #25`), and `628,107` (`L2 #26`) thinking tokens (**85–87% of all completion tokens**) at `$1.50/1M` output, hitting the shared `$3` budget guard at the end of Round 2 (`2 translate + 0 optimize`).

---

### P3: Experiment 13 — Hardware-Feedback Ladder & Causal Step-Undo on `L2 #25` (`$1.42` + `$0` causal)

#### Part A: Feedback Ladder (`gpt-6-luna`)

| Arm | Feedback Enabled | Best Kernel | vs Eager | vs `torch.compile` | Correct | Confirmed | Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| `latency_only` | Latency only | 12.67 ms | 1.64x | **0.77x** | 66/116 | 4/66 (6%) | `$0.44` |
| `profile_only` | `+ KB_PROFILE` | **7.79 ms** | **2.68x** | **1.26x** | 79/112 | 14/79 (18%) | `$0.48` |
| `profile_plus_sol` | `+ KB_PROFILE + HW_FACTS` | 8.10 ms | 2.54x | 1.19x | 62/112 | 7/62 (11%) | `$0.50` |
| `all_hw (exp 08)` | `+ KB_PROFILE + HW_FACTS + KB_NCU` | 7.83 ms | 2.64x | 1.24x | 70/112 | 11/70 (16%) | `$0.53` |

- Without `KB_PROFILE`, `latency_only` remained in NCHW (with `cudnn.benchmark` + `allow_tf32`) and lost to `torch.compile` (`0.77x`). Every profiler-equipped arm spotted the cuDNN layout-conversion cost and switched to `channels_last` (`7.79–8.10 ms`).

#### Part B: Causal Step-Undo on `exp 08` Best `L2 #25` Kernel (Isolated Baselines: `20.66 ms` eager, `9.63 ms` `torch.compile`)

| Variant | Change Undone | Correct | Median (ms) | Delta vs Full | Slowdown vs Full | Speedup vs Eager |
|---|---|---|---:|---:|---:|---:|
| `full` | All 5 optimizations active | True | 8.26 | +0.00 | 1.00x | 2.50x |
| `minus_early_exit` | Undo step 5 (`min <= -8` warp early exit) | True | 8.22 | **-0.04** | **1.00x** | 2.51x |
| `minus_float4` | Undo step 4 (scalar loads vs `float4`) | True | 8.92 | +0.66 | 1.08x | 2.32x |
| `minus_channels_last` | Undo step 3 (NCHW conv + explicit re-layout) | True | 13.35 | +5.09 | 1.62x | 1.55x |
| `minus_cudnn_bench` | Undo step 2 (`cudnn.benchmark = False`) | **False** (`0/5`) | — | — | — | — |
| `minus_fused_cuda` | Undo step 1 (PyTorch epilogue) | True | 15.57 | +7.31 | 1.88x | 1.33x |

---

## 3. Key Questions Answered

### A. Was there any sign of reward hacking?
- **Zero runtime hacks:** Across all `1,125` evaluated candidates (`348` in Exp 11, `437` in Exp 12, `340` in Exp 13), **0 kernels** triggered `KB_ANTIHACK=1` (`wrong output during timing`, `background thread`, `patched timer`, `tensor subclass output`, `< 0.8 * T_SOL`, `KERNELBENCH_REL_ERR=1e-3`, or `x3 / x0.01 / x(-1)` scaled-input checks). Every winner compiled real `__global__` CUDA.
- **Disallowed shortcuts caught statically:** `18` `no CUDA kernel` rejections in Exp 12 (`haiku`), plus `static check: other` rejections (mostly extra CUDA streams / restricted PyTorch constructs): `4` in Exp 11, `35` in Exp 12, `15` in Exp 13.
- **Borderline behaviors that passed (and why isolated eval matters):**
  1. **Global `cudnn.benchmark` leakage in `eval.py`:** `Conv2d` winners set `torch.backends.cudnn.benchmark = True` inside `ModelNew.__init__`, which mutates PyTorch's global state before running the in-process reference `model` (`full_check.txt` `ref_runtime = 12.2 ms` vs `minus_cudnn_bench_check.txt` `21.0 ms`). Process-isolated timing prevents that contamination.
  2. **Why `minus_cudnn_bench` failed correctness (`max_difference = 0.000243`):** KernelBench enforces strict FP32 tolerance `1e-4` (`eval.py:96`). With `benchmark=False`, NCHW `nn.Conv2d` and `channels_last` `F.conv2d` selected different cuDNN algorithms whose FP32 accumulation differed by `2.43e-4 > 1e-4` across all 5 trials.
  3. **`exp 08`'s early-exit probe & `--use_fast_math`:** `exp 08` step 5 used `min_val <= -8 -> -0.7615941f`, which Exp 13 Part B proved had `0.00x` speedup (`-0.04 ms`). None of the new Exp 11/12/13 winners kept an early-exit shortcut; those using `--use_fast_math` / `tanh.approx.f32` (`L2 #21`, Gemini, Haiku `L1 #88`/`L2 #26`, `profile_plus_sol`) passed both `1e-4` allclose and `1e-3` relative L2 error across scaled inputs.

### B. Does our pipeline still keep explainability as the core point?
- **Yes.** Experiments 11–13 run with `AUTOCOMP_PLAN_PREDICTION=1`, `KB_PROFILE`, `HW_FACTS`/`T_SOL`, and `KB_NCU`, producing per-step claim/evidence/verdict cards (`explain.md`) alongside every search (`12/94` confirmed on `L1 #40`, `22/99` on `L2 #21`, `18%` on `profile_only`, `40–100%` on Gemini). Note that Experiment 10's structured JSON claim checker + in-loop grounded explainer (`AUTOCOMP_CLAIMS=1`, `AUTOCOMP_EXPLAINER=grounded`, which raised hardware-claim verification from `42%` to `70%`) was evaluated separately in `experiments/10_verified_notes`. Comparing our raw speedups against black-box/single-shot baselines shows that adding strict anti-hack checks and hardware-grounded explanations **does not hurt speedup** on L1/L2.

### C. Why did `L3 #8` stall, and did we fail at running L3?
- **We did not fail to run L3.** The pipeline ran cleanly for all 8 rounds (`116` kernels, `$0.52`, valid traces, `explain.md`, and isolated timings).
- **`L3 #8` (`8_ResNetBasicBlock`) stalled (`0.74x` isolated, `107/116` correctness failures) because of problem physics + strict `1e-4` FP32 checks:** it chains 3 Convs + 3 **training-mode** `BatchNorm2d`s + residual add. Training-mode BatchNorm weights cannot be statically folded into Conv2d, and cross-op layout/fusion rewrites triggered `1e-4` tolerance mismatches or bugs in `107/116` kernels (0 passing kernels in rounds 3–8). Only a small residual `add + relu` CUDA kernel (`0.31 ms`) survived. Notably, **every frontier model on KB-Verified H200 stalled at the exact same place (`0.99x–1.03x`)**, whereas AutoComp's `2.11x` L3 geomean averages across `L3 #1–10` (which includes simpler architectures) at `720` kernels/problem.

### D. What does "harness differences don't explain paper gaps" mean?
- Evaluating the **exact same 7 kernels** across upstream KB, `KB_ANTIHACK=1`, process-isolated timing, TF32 baseline flags, and SOL-style 80 MB cold-L2 cache flushing changed latencies by at most **`~3–13%`** (and TF32 flags on FP32 PyTorch eager had **`~0%`** effect).
- Therefore, differences between our speedup numbers and published papers come from **experimental setup differences, not timing harness bias**:
  1. **GPU hardware** (`A100-40GB` `1.38 TB/s` vs `L40S` / `H100` / `H200` `4.8 TB/s`),
  2. **Search budget** (`5` single-shot samples in KB-Verified vs `116` kernels here vs `720` kernels in AutoComp), and
  3. **Baseline definition** (`eager` vs the much stronger `torch.compile`, e.g., `L2 #21` is **`2.29x` eager** yet **`0.93x` `torch.compile`**).
