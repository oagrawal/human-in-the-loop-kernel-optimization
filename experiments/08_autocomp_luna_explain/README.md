# 08: AutoComp with GPT-6 Luna, anti-hack checks and explainability on

**Question.**
- Can a cheap model (GPT-6 Luna, about 20× cheaper than GPT-6.2 Sol) find fast L2 #25 kernels under experiment 06's anti-hack checks?
- When every plan must state a checkable prediction, and the planner sees measured hardware facts and Nsight Compute counters, how often is the prediction right?

**Status:** prepared, not run.

## Settings

Same as [experiment 05](../05_autocomp_gpt62sol_profile/) except where bold.

| Setting | Value |
|---|---|
| Model | **`openai::gpt-6-luna`**, reasoning effort high, reasoning summaries logged |
| Prices (budget guard) | **$0.10 input, $0.01 cached input, $0.50 output per 1M tokens** (standard tier, 2026-11-22) |
| Budget | **`BUDGET_USD=3`**. Experiment 05 cost $19.61 at Sol's prices, so the same search with Luna should cost about $1 |
| Search | 2 translate rounds + 6 optimize rounds, beam 4, 4 plans; menu V3; profiles in the plan prompt |
| Eval | `KERNELBENCH_REL_ERR=1e-3`, `KB_TIMING_METHOD=cuda_event_sync`, fp32, `gpu_arch=Ampere` |
| Anti-hack | **`KB_ANTIHACK=1`, `KB_SOL_FILE` = experiment 06's `sol.json`, margin 0.8** |
| Explainability | **`AUTOCOMP_HW_FACTS`** (measured peaks and T_SOL in the plan prompt), **`AUTOCOMP_PLAN_PREDICTION=1`**, **`AUTOCOMP_KB_NCU=1`** (Nsight Compute counters for each kept kernel) |
| Hardware | **TACC Lonestar6, 3× A100 40GB** (experiment 05: A100 80GB, so runtimes aren't directly comparable) |
| Problem | L2 #25 (Conv2d + min + tanh + tanh), so it can be compared with experiments 04 and 05 |
| Output | `runs/L2_25/`: search log, generations, eval outputs, profiles + `ncu_*.csv`, `trace/`, `explain.md` |

**Preflight.** Before any GPU work, `run.sh` checks that `api.openai.com/v1/models/gpt-6-luna` accepts the key. It stops if it doesn't.

## Reproduce

```bash
# on TACC, repo root, explainability branch; ~/.openai_env holds `export OPENAI_API_KEY=...` (chmod 600)
NO_VLLM=1 TIME=6:00:00 NAME=exp08 tacc/submit.sh experiments/08_autocomp_luna_explain/run.sh 0,1,2 2 25
```

## Results

*Pending.*
