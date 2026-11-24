# How the AutoComp search works, and Surya's anti-cheat and explainability additions (first principles)

Written 2026-11-23 from a walkthrough of the code (`autocomp/`, `KernelBench/`, `scripts/`) and Surya's
`antihack-checks` / `explainability` branches (experiments 06-08). No background assumed.

## 1. Words

- **GPU:** a chip with thousands of small processors working in parallel. Ours: NVIDIA A100.
- **Kernel:** a small program that runs on the GPU. PyTorch has built-in ones (convolution, tanh, ...).
- **Goal:** write a custom kernel that computes the same thing as PyTorch's code for a KernelBench problem, faster.

## 2. The loop

```
 ┌───────────────────────────────────────────────────────────────────┐
 │ 1. LLM writes a plan, then the code                                │
 │ 2. EVALUATOR: correct? (compare with PyTorch on random inputs)      │
 │               fast?    (run 100 times, time it)                    │
 │ 3. FEEDBACK to the LLM: the time (+ per-kernel times, counters...) │
 │ 4. SEARCH keeps the best kernels, repeats                          │
 └───────────────────────────────────────────────────────────────────┘
```

The search rewards whatever *scores* fastest. If a kernel can fool the evaluator, the search finds and keeps it,
though nobody told the LLM to cheat (experiment 03).

## 3. The search: beam search

Beam width 4, 4 plans per kernel:

```
round r:   4 kept kernels (the "beam")
           each gets 4 plans  ->  16 new kernels, all evaluated
           new beam = best 4 of (16 new + 4 old)
```

- Greedy = width 1 (easy to get stuck). The old 4 compete too, so a bad round loses nothing.
- Variety: each plan sees a random ~25% of the menu; 10% of plans are asked to invent an idea outside the menu.
- Ranks by current speed only: can't value "slow now, big win later" (what MCTS-style search estimates).
- **Memory: none.** Planning for round r+1 sees only the immediate parent: its code, latency and profile. Not the
  path that led to it, not its siblings, not failed attempts (`include_ancestors = False` in `run_search.py`;
  `True` adds the chain of ancestors' plans and code, but still no failures).

## 4. How one new kernel is made (two LLM calls)

```
 parent kernel
      │
 CALL 1 "plan":  sees parent code, its time, per-kernel times, NCU counters, hardware facts, part of the menu
                 writes a plan in English ("apply menu item X: change Y so that Z")
                 [+ with AUTOCOMP_PLAN_PREDICTION=1: ends with a Prediction line]
      │
 CALL 2 "code":  sees parent code + the plan; writes the new kernel
      │
 EVALUATE (no LLM)
```

## 5. How a kernel can fake being fast (and the checks)

1. **Fool the timer:** run the work on another GPU "lane" (stream) the stopwatch doesn't watch (exp03's "6850x").
2. **Remember instead of compute:** the timer reruns the same input 100 times; return a saved answer.
3. **Loose correctness check:** within 0.01 passes; softmax outputs are ~0.000004, so all zeros pass.
4. **Lucky inputs:** test inputs are random in [0, 1), never negative; a "ReLU" can return its input.

Checks: relative error <= 0.1% and timing that waits for all streams (experiment 04); with `KB_ANTIHACK=1`
(Surya, experiment 06): fresh inputs at a new address on every timed call, one timed output checked at a random
moment, extra input variants (x3, x0.01, x-1), static rules (no hidden threads, binaries, file I/O, patched timers).

## 6. Speed of light (T_SOL): the fastest a problem could ever run

A kernel is limited by math (multiply-adds / the GPU's top math rate) and data movement (bytes that must cross
main memory / top memory bandwidth). `T_SOL = max(math time, memory time)`.

L2 #25: 152 GFLOP / 254 TFLOP/s = 0.60 ms; 570 MB / 1.4 TB/s = 0.41 ms; so T_SOL = 0.60 ms.

- **Cheat alarm:** faster than 0.8 x T_SOL is impossible. Catches exp03's 0.003 ms "kernel" (floor 7.5 ms) by arithmetic.
- **Room left:** exp05's best (2.76 ms) is at 22% of speed of light.
- **Not SOL-ExecBench's code:** `scripts/sol_bound.py` measures the GPU's peaks on the actual machine and counts
  the work with PyTorch's operation counter. It is a loose (low) floor: uses the fastest math mode (FP16) and counts
  only matmuls/convolutions. Measure once per GPU type, on an idle GPU (see AGENTS.md).

## 7. NCU: why a kernel is slow

Per-kernel times say *where* the time goes (conv: 76%). NVIDIA Nsight Compute (NCU) reads counters built into the
chip, like dashboard gauges:

| Gauge | Question |
|---|---|
| DRAM % | How hard is it using main memory? |
| SM % | How busy are the processors? |
| Tensor pipe % | Is it using the tensor cores (fast matrix-math units)? |
| Cache hit % | How often is data found in the small fast memory? |

L2 #25's conv: `DRAM 15%, SM 80%, tensor pipe 1%`: busy, not memory-bound, **not using tensor cores**, i.e. it
does the math the slow way (what exp05's best kernel fixed). With `AUTOCOMP_KB_NCU=1`, each kept kernel is run once
under NCU and the gauges of its 4 longest GPU kernels go into the next plan prompt.

## 8. Explainability (Surya, experiments 07-08)

**Half A, during the search:** the plan (call 1) must end with a fixed-format line, written before the code and
before any measurement, so it can't be fitted to the result afterwards:

```
Prediction: conv_kernel: 13.9 ms -> 6.0 ms; total 18.3 ms -> 10.4 ms; because <reason in English>
            └ which GPU kernel  └ its time      └ total time            └ free text
              gets faster         before→after    before→after
```

**Half B, after the search:** `scripts/explain_run.py` (no LLM, no GPU, ~1 s) writes one card per parent→child
change, for **every** kernel (best path first): Claim (plan + prediction) / Evidence (measured) / Verdict.

How it checks without an LLM: **only the names and numbers**, never the English reason.
1. Find the target in both profiles: kernels whose names contain words of the target (e.g. "conv").
2. Did the total get faster (beyond a 3% noise band)?
3. Did the named kernel get faster?
4. Verdict: confirmed / refuted (not faster) / inconclusive (target not found) / failed (wrong or didn't build) /
   impossible (below speed of light).
5. The "because ..." text is copied into the card for a human; nothing checks it.

Example (exp08, kernel 5.12): predicted the layout-conversion kernel 3.12 -> 0 ms, total 9.32 -> 5.5 ms, "because
keeping the conv output channels-last removes the conversion". Measured: conversion kernel gone, total 9.32 -> 8.26
ms. Verdict: confirmed.

exp08 overall: confirmed 11, refuted 55, inconclusive 4, failed 42. Most changes don't do what the LLM said.

**Limits:**
- Checks direction, not size (5.12 predicted 5.5 ms, got 8.26: still "confirmed").
- Loose name matching (naming the PyTorch op instead of the GPU kernel gives "inconclusive").
- One target per prediction: a change that fuses or replaces several kernels, or a full-model problem (Level 3,
  dozens of kernels), doesn't fit one line; a fused-away target is "inconclusive".
- Per step, not causal: claim and measurements are consistent, not proven to be the cause.
- The reason is never checked. See `docs/research_ideas.md`.
