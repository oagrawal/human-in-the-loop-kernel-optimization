# Experiment 11: Does a checked explanation of earlier steps help the agent find faster kernels?

**Question.** Experiment 10 showed that explanations are faithful at the hardware level only when they are checked
against measurements. Here: when the agent is told *why* earlier steps worked or failed (its own reasoning, checked
against Nsight Compute counters), does it search better than when it is told only *what* happened, or given the same
counters raw?

**Why it matters.** If yes, explainability helps humans *and* agents: a special case of KernelPro's finding
([arXiv 2606.26453](https://arxiv.org/abs/2606.26453): interpreted profiler feedback beats raw counters), here with
the information matched between arms and the explanation checked against the agent's own claims.

**Status (2026-11-27):** built; tests pass; smoke test and full run pending.

## Design

The same search, three arms per problem. Every arm keeps one shared record of every step tried in the search (all
branches, failures included); later plan prompts show up to 20 entries (the steps that led to the current kernel,
the steps tried from it, then the most recent). **One thing differs: what a correct step's entry says.**

| Arm | Each record entry says |
|---|---|
| `control` | step (parent step) · what the plan said it would change · what it predicted · latency before → after |
| `raw` | + the whole program's Nsight Compute counters before → after (the checker's 9 counters + kernels per call), uninterpreted |
| `explainable` | + the same counters as a checked explanation: each predicted claim ✓ / ✗ / ? with its evidence, and the counters that moved past the checker's thresholds |

Example (the same step in each arm):

```
control:     5.3 (from 4.1) | tried: fused ['elementwise_kernel', 'fused_min_tanh'] | predicted: dram_bytes_down | 19.1 -> 2.76 ms
raw:         ... | 19.1 -> 2.76 ms | counters: tensor_pct 0.764 -> 18.9, dram_bytes 8.300e+09 -> 6.001e+08, ..., kernels per call 3 -> 2
explainable: ... | 19.1 -> 2.76 ms | checked: ✓ fused [...] (2/2 named kernels gone; kernels 3 -> 2); ✓ dram_bytes_down (dram_bytes
             (whole program) 8.300e+09 -> 6.001e+08) | moved: tensor_pct up 0.764 -> 18.9, dram_bytes down ..., kernels per call 3 -> 2
```

A failed step's entry is the same in every arm ("failed (build error, wrong output or rejected)").

**Fixed in every arm:** problems; model (GPT-6 Luna plans and codes, high reasoning effort); search (2 translate + 6
optimize rounds, beam 4, 4 plans; seed 11); menu V3; planner prompt except the record's entries (the parent's code,
latency and per-kernel GPU times; hardware facts; the claim template); the checker and its thresholds; anti-hack
checks; final timing check; profiling + Nsight Compute on every correct kernel; one A100 80GB per run (mew2).

**Kept out of every arm's prompt** (it would let the planner work out the *why* itself, giving every arm the same
advantage): the parent's Nsight Compute counters (`AUTOCOMP_PROMPT_NCU=0`; experiment 10 showed them), experiment
10's notes (they carried measured values in every mode), and earlier plans' text (it quotes earlier counters; entries
show only the claimed change words). So the planner sees hardware counters only in the `raw` and `explainable`
records.

**Independent variable:** `AUTOCOMP_RECORD` = `control` | `raw` | `explainable`.

**Dependent variables** (`analyze.py`; each an exact count over the logs, no LLM grading):

| Metric | Definition | If explanations help, `explainable` has... |
|---|---|---|
| Best kernel | eager / `torch.compile` / best kernel, each timed in its own process | the fastest |
| Best after each round | fastest correct kernel so far | it sooner |
| Wasted steps | failed, or slower than the parent | fewer |
| Retries of refuted ideas | predicts a mechanism the checker refuted earlier for the same kind of change | fewer |
| Prediction accuracy | verified / all claims, per round pair | higher, rising faster |
| Plans citing the record | plan names an earlier step id | more |
| Plan prompt size, wall-clock, cost | from the logs | (reported) |

**Problems** (fp32, mew2 baselines):

| | Problem | Eager / `torch.compile` | Why |
|---|---|---|---|
| Medium | L2 #26 ConvTranspose3d + Add + HardSwish | 9.6 / 5.0 ms | experiment 09's Luna stopped ~2.8x above the speed-of-light time; fusion, layout, vectorization |
| Hard | L3 #43 MinGPT causal attention | 30.5 / 26.1 ms | `torch.compile` barely helps; big gains need Tensor Cores, not writing the ~1 GB attention matrix, skipping masked work |

## Limits (stated up front)

- One problem pair, one run per arm: a speed gap under ~10% is noise. The per-step metrics (~100 steps per run) are
  less noisy than best speed.
- `raw` and `explainable` get nearly the same numbers: `raw` has every counter for the whole program; `explainable`
  has the counters that moved, plus per-kernel counters where a claim names a kernel, and the source-level evidence
  (code-pattern counts, kernels gone). Not exactly matched.
- `raw` prompts are longer than `explainable` ones (reported); shorter is part of what an explanation is.
- "Verified" means the measurements agree with the claim, not that the change caused it (experiment 10).

## Reproduce

```bash
experiments/11_explainable_record/run.sh          # on mew2: 6 runs, one GPU each (~3-5 h, ~$4)
python experiments/11_explainable_record/analyze.py experiments/11_explainable_record/runs
```

## Results

(pending)
