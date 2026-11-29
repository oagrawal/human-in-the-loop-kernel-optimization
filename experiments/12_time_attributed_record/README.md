# Experiment 12: Does an explanation built around time keep the agent from chasing counters that don't matter?

**Why.** In experiment 11, the `explainable` record misled the agent on L2 #26. At step 4.0 its "moved" list headlined
`bank_conflicts up 1.150e+06 -> 1.007e+07` (the biggest relative change). The next plan said "the measured bank
conflicts increased substantially", and 21 later plans targeted bank conflicts (control: 3). 15 of them did cut bank
conflicts (✓), but only 2 made the kernel faster: the kernel was memory-bound (DRAM 64-88% of peak), and 10M conflicts
cost about 0.07 ms of its 2.7 ms. The explanation said what changed most, not what cost time.

**Question.** If each checked explanation says where the time went and what limits the kernel, does the agent stop
chasing counters that don't matter, and search at least as well as `control`?

**Status (2026-11-28):** built; tests pass; done. **Speed: no harm, no gain (all arms 3.88-3.97 ms). Misdirection: smaller, fixed on one seed only. Wasted steps: slightly above `control`, so it fails the rule we set** (see Results).

## Design

L2 #26 (ConvTranspose3d + Add + HardSwish, fp32; eager 9.6 ms, `torch.compile` 5.1 ms). `run.sh` calls experiment
11's `run.sh` (same settings), four runs started together on mew2's 4 GPUs, one GPU each:

| Run | Pairs with |
|---|---|
| `attributed`, seed 11 | experiment 11's seed-11 `control` / `raw` / `explainable` |
| `attributed`, seed 12 | `control` and `raw`, seed 12 (tonight) |
| `control`, seed 12 | experiment 11's `control` (seed 11): the run-to-run spread |
| `raw`, seed 12 | experiment 11's `raw` (seed 11) |

`explainable` is not rerun: experiment 11 already showed its misdirection. Result: two runs each of `control`, `raw`
and `attributed`, one of `explainable`.

**Doesn't hurt (decided before the run):** `attributed`'s best kernel, on each seed, is no slower than `control`'s
on that seed by more than the gap between `control`'s two seeds (or 3%, whichever is larger), and its wasted steps
are no higher than `control`'s on both seeds.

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
6 optimize rounds, beam 4, 4 plans; the seed within each pair); menu V3; the plan prompt apart from the record's entries (the parent's
code, latency and per-kernel GPU times; hardware facts; the claim template); Nsight Compute counters kept out of the
plan prompt (`AUTOCOMP_PROMPT_NCU=0`); which record entries are shown (up to 20: lineage, the current kernel's children,
then the most recent); failed steps' entries (identical in every arm); the checker and its thresholds; anti-hack
checks; final timing check; profiling and Nsight Compute on every correct kernel; one A100 80GB per run; the code
(experiment 11's search code plus the new arm's branch, which the other arms never run).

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

- Two runs per arm (one for `explainable`). The seed fixes the menu draws only (the LLM's sampling is not seeded).
- The seed-11 pair spans two days: experiment 11's runs (2026-11-27/28) and tonight's `attributed` run. Same code
  path and settings; the API model could in principle change between days. The seed-12 trio ran together.
- One problem. Experiment 11's misdirection was found on this problem, so a fix here may not carry to others.
- "Memory-bound" uses a fixed rule (DRAM or SM throughput ≥ 60% of peak, whichever is higher), not a roofline model.

## Reproduce

```bash
experiments/12_time_attributed_record/run.sh      # on mew2: 4 runs at once, one GPU each (~7 h, ~$3)
python experiments/11_explainable_record/analyze.py experiments/12_time_attributed_record/runs   # a table per seed
python experiments/11_explainable_record/analyze.py experiments/11_explainable_record/runs       # seed 11, other arms
```

## Results

All four runs finished 2026-11-29 (~6 h, $2.60; no GPU loss; every best kernel passed the final check). In every
`attributed` prompt with a record, the entries had "time:" and "limit now:" and no "moved:" or raw counters; `control`
had neither and `raw` only "counters:". Full tables: `results/summary.md` (seed 11 rows of `control` / `raw` /
`explainable`: `../11_explainable_record/results/summary.md`). Raw logs are not committed (`runs/`, on mew2 and locally).

| L2 #26 | `control` | `raw` | `explainable` | `attributed` |
|---|---|---|---|---|
| Best kernel, seed 11 / 12 (ms) | 3.95 / 3.97 | 3.90 / 3.94 | 3.91 / - | **3.88 / 3.89** |
| Wasted steps, seed 11 / 12 | **38% / 38%** | 51% / 61% | 58% / - | 50% / 41% |
| Right but useless, seed 11 / 12 | 26% / 18% | 43% / 60% | 55% / - | 46% / **17%** |
| Bank-conflict plans (faster), seed 11 / 12 | 3 (2) / 2 (2) | 8 (2) / 9 (0) | 21 (2) / - | 17 (6) / 6 (3) |
| Prediction accuracy, seed 11 / 12 | 76% / 73% | 74% / 57% | 73% / - | 67% / 59% |
| Plan prompt / cost per run | 4.0-4.4K / $0.55 | 6.6K / $0.62 | 7.2K / $0.66 | 6.9-7.4K / $0.70 |

Seed 11 for `control` / `raw` / `explainable` is experiment 11's run; everything else ran together on 2026-11-29.

**Against the rule set before the run:**
- **Speed: passes.** `attributed` is faster than `control` on both seeds, by ~2% (3.88 vs 3.95, 3.89 vs 3.97). That
  is below the 3% threshold (control's own two seeds differ by 0.5%), so it is no gain either.
- **Wasted steps: fails.** 50% vs 38% (seed 11), 41% vs 38% (seed 12, 3 steps).

**What we learned:**
- Hardware numbers in the record (raw or explained) make the agent chase them. `raw` is the worst on "right but
  useless" (43%, 60%), versus 18-26% for `control`.
- Tying each claim to time cut the misdirection: to `control`'s level on seed 12 (17%), part way on seed 11 (46%,
  vs 55% for `explainable`).
- No record content changed where the search ended (3.88-3.97 ms, ~2.45x eager, ~1.3x `torch.compile`) on this problem.
