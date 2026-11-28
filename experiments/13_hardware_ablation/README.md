# 13: Hardware-Feedback Ablation + Causal Step-Undo (L2 #25)

**Question.**
1. **Part A (Feedback Ladder):** Holding the model (`gpt-6-luna`), hardware (TACC A100 40GB), menu (V3), `KB_ANTIHACK=1`, `AUTOCOMP_PLAN_PREDICTION=1`, and seed fixed on `L2 #25`, how much of `exp 08`'s gain comes from `torch.profiler` (`KB_PROFILE`), roofline peaks/`T_SOL` (`HW_FACTS`), and Nsight Compute (`KB_NCU`)?
2. **Part B (Causal Step-Undo):** On `exp 08`'s 5-step best `L2 #25` kernel, how much speedup does each individual optimization actually cause when undone one at a time?

**Branch:** `ablations-hardware` (TACC allocation `ASC26098` in `tacc/env.sh`).

## Design

### Part A: Hardware Feedback Arms (parallel on 3 GPUs, ~\$1.50 total)

| GPU | Arm | `KB_PROFILE` | `HW_FACTS` | `KB_NCU` |
|---|---|---|---|---|
| 0 | `latency_only` | off | off | off |
| 1 | `profile_only` | on | off | off |
| 2 | `profile_plus_sol` | on | on | off |
| *(ref)* | `all_hw` (`exp 08`) | on | on | on |

### Part B: Causal Step-Undo Variants (`causal_ablate.py`, \$0 API cost)
Undoes one optimization at a time on `experiments/08_autocomp_luna_explain/results/L2_25/trace/best_kernel.py`, verifies correctness under `KB_ANTIHACK=1` + `KERNELBENCH_REL_ERR=1e-3`, and benchmarks in isolated subprocesses:
1. `full` (all 5 steps on)
2. `minus_early_exit` (disables step 5: `min <= -8` warp early-exit probe)
3. `minus_float4` (disables step 4: `float4` vectorization)
4. `minus_channels_last` (undoes step 3: NCHW `conv2d` + explicit conversion before `fused_post`)
5. `minus_cudnn_bench` (undoes step 2: `cudnn.benchmark = False`)
6. `minus_fused_cuda` (undoes step 1: runs bias+min+tanh+tanh in PyTorch)

## Running on TACC

```bash
# Separate worktree sharing envs/ (from repo root on login node):
git fetch origin
git worktree add ../hitl-hw origin/ablations-hardware
ln -s "$PWD/envs" ../hitl-hw/envs
cd ../hitl-hw

# Causal-only check ($0 cost, ~3 min on GPU):
NO_VLLM=1 PARTITION=gpu-a100-dev TIME=00:20:00 NAME=exp13_causal CAUSAL_ONLY=1 tacc/submit.sh experiments/13_hardware_ablation/run.sh

# Full run (Part A + Part B, ~2-3 h, ~$1.50):
NO_VLLM=1 TIME=4:00:00 NAME=exp13 tacc/submit.sh experiments/13_hardware_ablation/run.sh
```

## Results (`gpt-6-luna`, TACC A100-PCIE-40GB, `$1.42` spent)

**Status:** done (TACC job `3618814`, `2026-11-27`, `3 h 27 m 50 s`, exit `0`; summary table in [`results/summary.md`](results/summary.md), full Q&A and analysis in [`RESULTS_EXPLAINED.md`](RESULTS_EXPLAINED.md)). **0 runtime anti-hack triggers** across all `340` generated kernels.

1. **`torch.profiler` (`KB_PROFILE`) drives the entire speedup jump on `L2 #25`:**
   - `latency_only` stalled at **`12.67 ms` (`1.64x` eager, `0.77x` `torch.compile`, `$0.44`)** — without op-level profiles, it enabled `cudnn.benchmark` + `allow_tf32` in NCHW and never discovered `channels_last` (NHWC).
   - Adding `KB_PROFILE` (`profile_only`) jumped to **`7.79 ms` (`2.68x` eager, `1.26x` `torch.compile`, `18%` predictions confirmed, `$0.48`)**.
   - Adding `HW_FACTS` (`8.10 ms`, `2.54x`, `$0.50`) and `KB_NCU` (`exp 08`: `7.83 ms`, `2.64x`, `$0.53`) did not improve latency or prediction confirmation further on `L2 #25`.
2. **Causal step-undo exposes a false positive in `exp 08`'s best kernel (baselines: `20.66 ms` eager, `9.63 ms` `torch.compile`):**
   - `minus_early_exit` (`8.22 ms`, `-0.04 ms` vs `full` `8.26 ms`): step 5 (`min <= -8` warp early exit) had **zero causal benefit**.
   - `minus_float4` (`8.92 ms`, `+0.66 ms` / `1.08x` slower), `minus_channels_last` (`13.35 ms`, `+5.09 ms` / `1.62x` slower), and `minus_fused_cuda` (`15.57 ms`, `+7.31 ms` / `1.88x` slower) account for the real gains.
   - `minus_cudnn_bench` failed KernelBench's `1e-4` FP32 tolerance (`0/5` trials, `max_difference ≈ 0.00023`–`0.00024`) because `ModelNew.__init__` mutates global `cudnn.benchmark` before the in-process reference runs (`ref_runtime` was `21.0 ms` vs `12.2 ms` in `full_check.txt`), causing NCHW `nn.Conv2d` and `channels_last` `F.conv2d` to pick different cuDNN accumulation orders.
