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
