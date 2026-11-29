# Experiment 12: Does an explanation built around time keep the agent from chasing counters that don't matter?

**Why.** In experiment 11, the `explainable` record misled the agent on L2 #26. At step 4.0 its "moved" list headlined
`bank_conflicts up 1.150e+06 -> 1.007e+07` (the biggest relative change). The next plan said "the measured bank
conflicts increased substantially", and 21 later plans targeted bank conflicts (control: 3). 15 of them did cut bank
conflicts (✓), but only 2 made the kernel faster: the kernel was memory-bound (DRAM 64-88% of peak), and 10M conflicts
cost about 0.07 ms of its 2.7 ms. The explanation said what changed most, not what cost time.

**Question.** If each checked explanation says where the time went and what limits the kernel, does the agent stop
chasing counters that don't matter, and search at least as well as `control`?

**Status (2026-11-28):** built; tests pass; new entries checked offline against experiment 11's logged steps; run pending.

## Design

L2 #26 (ConvTranspose3d + Add + HardSwish, fp32; eager 9.6 ms, `torch.compile` 5.1 ms). Four arms, one run each,
started together on mew2's 4 GPUs (one GPU per run), seed 12. `run.sh` calls experiment 11's `run.sh` unchanged.

**Independent variable:** `AUTOCOMP_RECORD`, what each entry of the shared record of tried steps says.

| Arm | A correct step's entry adds (after: what was tried · what it predicted · latency before → after) |
|---|---|
| `control` | nothing |
| `raw` | the whole program's 9 Nsight Compute counters + kernels per call, before → after |
| `explainable` | each predicted claim ✓/✗/? with its evidence + the counters that moved past the checker's thresholds (experiment 11) |
| `attributed` (new) | **time:** the 3 kernels whose GPU time changed most · **limit now:** the slowest kernel's DRAM / SM throughput as % of peak (memory-bound / compute-bound / neither) · **checked:** each claim ✓/✗/? with its evidence, plus for hardware claims the named kernel's time and "faster / no faster / slower". No "moved" list. |

The same step (experiment 11, step 4.0) in the two explained arms:

```
explainable: ... | 4.64 -> 4.57 ms | checked: ✓ shared_memory [...]; ✗ dram_bytes_down in fused_add_hswish_kernel (dram_bytes ...
             3.230e+09 -> 3.231e+09); ... | moved: occupancy_pct up 50.5 -> 61.6, ..., bank_conflicts up 1.150e+06 -> 1.007e+07, ...
attributed:  ... | 4.64 -> 4.57 ms | time: fused_add_hswish_kernel 2.63 -> 2.69 ms | limit now: fused_add_hswish_kernel 2.59 ms,
             DRAM 64% / SM 42% of peak: memory-bound | checked: ✓ shared_memory [...]; ✗ dram_bytes_down in fused_add_hswish_kernel
             (dram_bytes ... 3.230e+09 -> 3.231e+09; kernel 2.63 -> 2.69 ms: slower); ...
```

and a later bank-conflict step: `✓ bank_conflicts_down in fused_nhwc_to_nchw_add_hswish_kernel (bank_conflicts ...
2.759e+07 -> 2.650e+05; kernel 2.03 -> 2.21 ms: slower)`.

**Held constant (every arm):** the problem; the model (GPT-6 Luna, high reasoning effort); the search (2 translate +
6 optimize rounds, beam 4, 4 plans; seed 12); menu V3; the plan prompt apart from the record's entries (the parent's
code, latency and per-kernel GPU times; hardware facts; the claim template); Nsight Compute counters kept out of the
plan prompt (`AUTOCOMP_PROMPT_NCU=0`); which record entries are shown (up to 20: lineage, the current kernel's children,
then the most recent); failed steps' entries (identical in every arm); the checker and its thresholds; anti-hack
checks; final timing check; profiling and Nsight Compute on every correct kernel; one A100 80GB per run, all four
started at the same time; the code (one commit). These are experiment 11's settings, except the seed.

**Not matched (stated up front):** `attributed` shows two things no other arm's record has: per-kernel times of
earlier steps (every arm sees per-kernel times only for the current parent), and the slowest kernel's DRAM / SM
throughput as % of peak (not among `raw`'s counters). So "attributed beats raw" could come from that information, not
the interpretation. The question tonight is narrower: does it stop the misdirection seen in experiment 11.

**Dependent variables** (`../11_explainable_record/analyze.py`, exact counts over the logs, no LLM grading):

| Metric | Definition | If `attributed` fixes the misdirection |
|---|---|---|
| Right but useless | correct steps with a verified hardware prediction that were no faster than the parent / correct steps with a verified hardware prediction | at or below `control` (exp 11: control 26%, raw 43%, explainable 55%) |
| Plans per mechanism | steps predicting each mechanism, and how many were faster | `bank_conflicts_down` near `control` (exp 11: 3 / 8 / 21) |
| Wasted steps | failed, or slower than the parent | at or below `control` (exp 11: 38% / 51% / 58%) |
| Best kernel | eager / `torch.compile` / best kernel, each timed in its own process | (reported; exp 11's arms were within 1.3%) |
| Best after each round, retries of refuted ideas, prediction accuracy, plans citing the record, prompt size, wall-clock, cost | as in experiment 11 | (reported) |

## Limits

- One run per arm tonight; with experiment 11's seed-11 runs, two per arm for `control` / `raw` / `explainable`.
  The seed fixes the menu draws only (the LLM's sampling is not seeded). A best-speed gap under ~10% is noise.
- One problem. Experiment 11's misdirection was found on this problem, so a fix here may not carry to others.
- "Memory-bound" uses a fixed rule (DRAM or SM throughput ≥ 60% of peak, whichever is higher), not a roofline model.

## Reproduce

```bash
experiments/12_time_attributed_record/run.sh      # on mew2: 4 runs at once, one GPU each (~7 h, ~$3)
python experiments/11_explainable_record/analyze.py experiments/12_time_attributed_record/runs
```

## Results

(pending)
