# Experiment 06: kernels re-evaluated under KB_ANTIHACK

| Source | Kernels | New outcomes |
|---|---|---|
| `single kernels` | 5 | correct (real CUDA): 5 |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23` | 29 | correct (real CUDA): 13, static check: other: 3, wrong output or runtime error: 13 |
| `experiments/04_autocomp_strict_checks/results/L2_25` | 34 | correct (real CUDA): 34 |
| `experiments/04_autocomp_strict_checks/results/L2_26` | 32 | correct (real CUDA): 21, wrong output or runtime error: 11 |
| `experiments/05_autocomp_gpt62sol_profile/results/L2_25` | 96 | correct (real CUDA): 96 |

## Outcome changed (27)

| Kernel | Problem | Old | New | Runtime (ms) | T_SOL (ms) |
|---|---|---|---|---|---|
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#2.5` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#3.2` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#3.5` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#4.3` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#5.2` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#5.4` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#5.6` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#6.0` | L1 #23 | correct (real CUDA) | static check: other | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#6.2` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#6.3` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#7.0` | L1 #23 | correct (real CUDA) | static check: other | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#7.6` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#8.1` | L1 #23 | correct (real CUDA) | static check: other | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#8.4` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#8.5` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/03_autocomp_kbprompt_tacc/results/L1_23#8.6` | L1 #23 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#4.0` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#5.0` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#6.5` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#6.6` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#6.7` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.7` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.8` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.10` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.11` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.12` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
| `experiments/04_autocomp_strict_checks/results/L2_26#7.13` | L2 #26 | correct (real CUDA) | wrong output or runtime error | - | - |
