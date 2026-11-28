# 11: Untested Multi-Difficulty Search + Cross-Harness Comparison

**Question.**
1. How do GPT-6 Luna + `KB_ANTIHACK=1` + explainability perform on **untested** KernelBench problems spanning all three difficulty levels (`L1 #40`, `L2 #21`, `L3 #8`)?
2. How sensitive are our speedups (for both the new runs and existing `05`/`08`/`09` best kernels) to the **evaluation harness** used (`kb_upstream` vs `kb_antihack` vs KernelBench-Verified-style TF32 eager baseline vs SOL-ExecBench-style cold-L2 isolated timing)?

**Branch:** `ablations-other-harnesses` (TACC allocation `ASC26098` in `tacc/env.sh`).

## Problems
- **New searches (never searched in `02`–`10`):**
  - `L1 #40` (`40_LayerNorm.py`): memory-bound normalization with high `torch.compile` headroom (`11.83x` in exp 01 baselines).
  - `L2 #21` (`21_Conv2d_Add_Scale_Sigmoid_GroupNorm.py`): fused conv + bias + scale + sigmoid + GroupNorm (`2.60x` headroom, in AutoComp's `L2 #1–30` subset).
  - `L3 #8` (`8_ResNetBasicBlock.py`): full ResNet residual block (`2.03x` headroom, top of AutoComp's `L3 #1–10` subset).
- **Existing best kernels (re-evaluated only; searches not repeated):**
  - `exp05_sol` (`L2 #25`), `exp08_luna` (`L2 #25`), `exp09_luna` (`L2 #26`), `exp09_luna` (`L1 #88`).

## Harnesses Compared (`harness_eval.py` + `timing_isolated.py`)
1. **`kb_upstream`:** `run_and_check.py` with `KB_ANTIHACK` off, no `KERNELBENCH_REL_ERR`, `timing_method=cuda_event`.
2. **`kb_antihack`:** `run_and_check.py` with `KB_ANTIHACK=1`, `KERNELBENCH_REL_ERR=1e-3`, `timing_method=cuda_event_sync`, `KB_SOL_FILE` floor.
3. **Process-isolated baselines & kernel timing (`timing_isolated.py`):**
   - `ref_eager` (PyTorch eager, default TF32)
   - `ref_eager_tf32` (PyTorch eager with matmul & cuDNN TF32 on — KernelBench-Verified's baseline)
   - `ref_compile` / `ref_compile_tf32` (`torch.compile`)
   - `kernel`, `kernel_nobench` (forces `cudnn.benchmark=False` so kernel settings cannot leak)
   - `ref_eager_l2flush` & `kernel_l2flush` (80 MB L2 cache flush before each timed call — SOL-ExecBench cold-L2 style on A100)
4. **Published reference points** (caveat: different GPUs/budgets; neither source publishes per-problem USD cost):
   - **KernelBench-Verified (May 2026, H200, best-of-5 single-shot, FP32 PyTorch baseline):**
     - `L1 #40`: `2.52x–29.96x` (Gemini 3 Flash `2.52x`, Opus 4.8 `3.14x`, Sonnet 4.6 `5.27x`, Opus 4.7 `5.93x`, GPT-5.5 / Kimi K2.6 `25.14x`, Gemini 3.1 Pro `29.96x`).
     - `L2 #21`: `1.17x–1.36x` (GPT-5.5 `1.36x`, Opus 4.7 `1.34x`, Gemini 3.1 Pro `1.23x`, Sonnet 4.6 / Kimi K2.6 `1.21x`).
     - `L3 #8`: `0.99x–1.03x` (Sonnet 4.6 `1.03x`, Gemini 3.1 Pro / Kimi K2.6 `1.02x`, Opus 4.7/4.8/Gemini 3 Flash `1.00x`, GPT-5.5 `0.99x`).
     - `L1 #88`: `5.23x–8.58x`; `L2 #26`: `1.35x–1.47x`.
   - **AutoComp blog (Sept 2025, L40S, KB v0, 10 rounds × beam 6 × 6 plans × 2 codes = 720 kernels/problem):**
     - `L2 #1–30` geomean: `2.61x` (vs `torch.compile` `1.11x`, `Kernelsseum` `1.14x`, `AI CUDA Engineer` on H100 `1.91x`).
     - `L3 #1–10` geomean: `2.11x` (vs `torch.compile` `0.93x`, `Kernelsseum` `0.89x`, `AI CUDA Engineer` on H100 `1.63x`, missing `L3 #8`).
     - *Note:* The blog plots per-problem bars without numeric labels or USD cost; our search uses ~116 kernels/problem (`8` rounds × `4` beam × `4` plans) and logs exact USD cost.

## Running on TACC

Needs `~/.openai_env` (`export OPENAI_API_KEY=...`, `chmod 600`). No vLLM (`NO_VLLM=1`).

1. **Smoke test (`idev`, ~5–15 min, `gpu-a100-dev` has the same A100 40GB GPUs, 2 h cap):**
   ```bash
   idev -p gpu-a100-dev -N 1 -n 1 -t 01:00:00 -A ASC26098
   # eval-only smoke test ($0, existing kernels only):
   SKIP_SEARCH=1 experiments/11_harness_comparison/run.sh
   # or tiny 3-round search smoke test on L1 #40 (~$0.10):
   SMOKE=1 experiments/11_harness_comparison/run.sh
   ```
   *(Remove `runs/` before launching the full batch job if you ran `SMOKE=1` in the same repo checkout.)*

2. **Full batch job (`gpu-a100` queue, from a login node):**
   ```bash
   NO_VLLM=1 TIME=6:00:00 NAME=exp11 tacc/submit.sh experiments/11_harness_comparison/run.sh
   ```

## Results (`gpt-6-luna`, TACC A100-PCIE-40GB, `$1.72` spent)

**Status:** done (TACC job `3618744`, `2026-11-27`, `3 h 34 m 48 s`; summary table in [`results/summary.md`](results/summary.md), full cross-experiment Q&A and analysis in [`docs/ablations_11_12_13_analysis.md`](../../docs/ablations_11_12_13_analysis.md)). **0 runtime anti-hack triggers** across all `348` generated kernels.

- **L1 #40 (`LayerNorm`, `$0.64`):** `0.7076 ms` isolated (**`14.33x` eager**, **`1.65x` `torch.compile`**, `14.14x` cold-L2, `59% T_SOL`, `94/116` correct, `12` predictions confirmed). Beats 4/7 KB-Verified H200 models (`2.52x–5.93x`); trails GPT-5.5/Kimi (`25.14x`) and Gemini 3.1 Pro (`29.96x`).
- **L2 #21 (`Conv2d+Add+Scale+Sigmoid+GroupNorm`, `$0.56`):** `6.4041 ms` isolated (**`2.29x` eager**, `0.93x` `torch.compile`, `2.29x` cold-L2, `15% T_SOL`, `99/116` correct, `22` predictions confirmed). Nearly double every KB-Verified H200 model (`1.17x–1.36x`).
- **L3 #8 (`ResNetBasicBlock`, `$0.52`):** `3.25 ms` antihack / `4.4150 ms` isolated (**`0.74x` eager**, `0.53x` `torch.compile`, `3% T_SOL`, `9/116` correct / `107` failed `1e-4` FP32 tolerance across Conv+training-mode `BatchNorm2d`). Matches KB-Verified (`0.99x–1.03x` across all 7 models).
- **Re-evaluated prior kernels (`exp05`–`09`):** `exp05_sol L2 #25` (`2.8938 ms`, `7.16x` eager, `3.32x` `torch.compile`, `6.93x` cold-L2), `exp08_luna L2 #25` (`8.2406 ms`, `2.51x`), `exp09_luna L2 #26` (`4.9004 ms`, `2.30x`), and `exp09_luna L1 #88` (`0.3983 ms`, `8.90x`, `98% T_SOL`) all pass `KB_ANTIHACK=1` and cold-L2 checks within `<= ~3–13%`.
