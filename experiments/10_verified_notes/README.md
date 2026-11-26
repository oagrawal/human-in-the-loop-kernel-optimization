# Experiment 10: Do measurement-grounded explanations help the search, and humans?

**Question.**
1. When the agent explains each step it took, are its explanations faithful to what actually happened on the
   hardware? Does writing them from measurements, not just the code diff, make them more faithful?
2. When those explanations are fed back into the search, does the search learn: do its predictions get more
   accurate over rounds, and do kernels get faster?

**Status (2026-11-26):** built and smoke-tested on mew2 (3 rounds, beam 1, mode `grounded`, $0.03). The smoke test
found and fixed two checker problems: the explainer wrote free text where a vocabulary word was required (template now
lists the allowed words, free text goes in `detail`), and a fused kernel whose name shared a word with a removed one
counted as the old kernel still running (claims now resolve names to the parent's exact kernels; test added).
Full run: in progress.

## Design

Three runs of the same search on one problem. **One thing differs: what the explainer may look at.**

| Mode | After each step, an explainer LLM writes a note from... | Next round's planner sees |
|---|---|---|
| `none` (AutoComp) | (no explanation) | its own prediction, checked (✓/✗) |
| `diff` (naive) | **the code diff only** | its prediction, checked, + the note, checked |
| `grounded` (ours) | **the code diff + the measured before/after profile and Nsight Compute counters** | its prediction, checked, + the note, checked |

**Fixed in every mode:** problem (L2 #25), models (GPT-6 Luna plans, codes and explains, high reasoning effort),
search (2 translate + 6 optimize rounds, beam 4, 4 plans), menu (V3) and its random seed, planner prompt except the
notes block, claim template, checker and its thresholds, explainer prompt except the evidence block, machine (mew2,
A100 80GB, 4 GPUs per run, runs one after another), speed-of-light file, anti-hack checks, final timing check, and
profiling + Nsight Compute on every correct kernel (also in `none`, so every mode pays the same time and every mode
can be scored).

**Independent variable:** `AUTOCOMP_EXPLAINER` = `none` | `diff` | `grounded`.

**Dependent variables** (all computed by the same scripts from each run's logs):

| Metric | Definition |
|---|---|
| Explanation fidelity | verified claims / all claims, over every note (mode `none`: its predictions stand in as its notes); also per level (source / hardware / amount), since a grounded explainer can copy amounts from the measurements |
| Coverage | share of the measured speedup accounted for by the kernels named in verified claims |
| Prediction accuracy | verified claims / all claims, over every plan's prediction; overall and **per round** |
| Best kernel | speedup vs eager and `torch.compile`, each timed in its own process |
| KernelBench outcome | correct real-CUDA rate; fast_1 (faster than eager) |
| Search | wall-clock, round of the best kernel, wasted kernels (failed or slower than parent) |
| Cost | $ for all LLM calls, explanations included |

### Claims and the checker

Predictions (end of each plan) and notes (explainer) are written in one JSON template of claims, three levels:

```json
{"source":   [{"change": "fused", "kernels": ["elementwise_kernel", "reduce_kernel"]}],
 "hardware": [{"mechanism": "dram_bytes_down", "kernel": "fused_post"}],
 "amount":   {"kernel": "fused_post", "kernel_ms": [4.4, 1.6], "total_ms": [20.8, 17.1]}}
```

Each `change` / `mechanism` comes from a fixed vocabulary with one deterministic test against the parent's and
child's measurements (`autocomp/autocomp/backend/kernelbench/kb_claims.py`): source claims against the profile's kernel list and the
diff; hardware claims against Nsight Compute counters; amounts against measured times. A claim is **verified**,
**refuted**, or **unverifiable** (malformed, or the data to test it is missing; counts as not verified).

### Two analyses

- **A. Explainer fidelity on the same steps** (clean: identical steps). Every step of the `none` run is explained
  offline both ways (`diff`, `grounded`) and scored. ~100 steps per explainer.
- **B. Search with notes** (the three runs). The notes change the search, so each run explains different steps:
  this is for prediction accuracy over rounds, speed, cost.

### Checker validation (no hand labels)

- **Noise:** the same kernel measured twice: no "changed" claim may be verified.
- **Shuffle:** each note scored against a different step's measurements: fidelity must collapse.

## Limits (stated up front)

- One problem, one run per mode: the per-step metrics rest on ~100 steps each; best speed on one sample.
- With checked notes fed back, `diff` notes get corrected by their ✗ marks too, which narrows the gap to `grounded`.
- "Verified" means the measurements agree with the claim, not that the claim is proven to be the cause.
- The vocabulary is hand-made (what Nsight Compute and the profile can test).

## Results

### A. Explainer fidelity, same steps

| Explainer | Claims | Verified | Refuted | Unverifiable | Fidelity | Coverage |
|---|---|---|---|---|---|---|
| plan prediction (AutoComp) | | | | | | |
| `diff` | | | | | | |
| `grounded` | | | | | | |

### B. Search with notes

| Mode | Prediction accuracy (rounds 3-4 → 7-8) | Fidelity | Best kernel (vs eager / compile) | Correct rate | Wall-clock | Cost |
|---|---|---|---|---|---|---|
| `none` | | | | | | |
| `diff` | | | | | | |
| `grounded` | | | | | | |
