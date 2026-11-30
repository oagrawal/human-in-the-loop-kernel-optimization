# Experiment 15: Do explanations of what each step did help the agent, on top of the raw numbers?

**Why.** The project's goal is one explanation that serves the human and the agent. Experiment 10 showed that
model-written explanations checked against hardware counters are faithful (70% vs 42% of "why" claims verified). In
experiment 14 the agent did *not* get those: its "explanation" was a block of hand-written rules about the current
kernel, which replaced the raw numbers and pointed it the wrong way (2 fusion attempts vs 13 with raw numbers; every
cause traced to a rule). Here the explanation is the one a human wants (how did we get to this kernel, and what did
each step do), written by the model from each step's code change and measurements, and *added* to everything the raw
arm sees.

**Status (2026-11-30):** done; results below.

## Design

**Independent variable:** what the record of tried steps adds (`AUTOCOMP_RECORD`, mapped in experiment 11's
`run.sh`; the explainer is experiment 10's `AUTOCOMP_EXPLAINER=grounded`, one call per correct step):

| Arm | Every arm shows | Plus |
|---|---|---|
| `current_raw` | the current kernel's Nsight numbers; the record (what each step tried, predicted, latency) | nothing |
| `path_unchecked` | same | on the steps of the path to the current kernel: the explainer's summary and claims, as written |
| `path_checked` | same | on the same steps: only the claims the checker verified, with evidence; the summary only if no claim was refuted |
| `tree_checked` | same | checked explanations on every correct step shown, including branches off the path |

**Held constant:** problem (L2 #25), model (GPT-6 Luna, high effort) for plans, code and explanations, search size
(2 translate + 6 optimize rounds, beam 4, 4 plans), seed 14, menu, the record's selection of steps (the same entries
in every arm: `kb_claims.record_text`), the raw numbers, checker, anti-hack and timing checks, one A100 per run.

**Dependent variables:** best kernel (own-process timing check); fusion / layout / FP16 attempts; wasted steps; the
explanations' verification rate. **Rule fixed before the run:** an explained arm "does not hurt" if its best kernel is
within 5% of `current_raw` or faster, and "helps" if it is more than 5% faster (one seed: smaller gaps are noise).
`current_raw` reruns experiment 14's arm with the same seed, so the two give a rough run-to-run spread.

**Q2 -> Q3 link:** `path_unchecked` vs `path_checked` asks whether fidelity matters to the agent, not only the human.

## Gate (before any search)

`record_test.py`: experiment 14 `current_raw`'s real late-round prompts (6 kernels), the explainer run offline on that
run's 54 correct steps, and each prompt's record rebuilt in the four versions (the control version must reproduce
the logged block exactly). Luna plans 6 per kernel and version. Go on only if the explained versions do not plan
worse than control: fewer right moves (fusion or layout) or more FP16 proposals.

## Gate result (2026-11-30, $0.85)

Explanations: 54 steps; claims verified 230 / 267, "why" (hardware) claims 76 / 101 (75%). 144 plans (6 kernels x 6
samples x 4 versions):

| Version | Right move (fuse or layout) | Fuse | Layout | FP16 |
|---|---|---|---|---|
| `control` (the raw arm's prompt) | 12 / 36 | 3 | 9 | 10 |
| `path_unchecked` | 5 / 36 | 4 | 1 | 10 |
| `path_checked` | 4 / 36 | 4 | 0 | 13 |
| `tree_checked` | 1 / 36 | 1 | 0 | 9 |

By the rule above the gate fails, but **the rule's "right move" was wrong for this agent**, so the full run goes ahead:
- The whole drop is layout plans, and every control layout plan says "go back to NCHW" (undo channels_last). In
  the real search these prompts come from (experiment 14 `current_raw`), layout steps: 11 tried, 3 correct, 0 faster
  (+0.39 to +1.04 ms); fusion steps: 13 tried, 5 correct, 0 faster (+2.4 to +2.7 ms). The path explanation says
  (correctly) that channels_last saved 2.54 ms on the convolution, and the explained plans stop undoing it.
- The tree version favors small min / tanh kernel changes (vectorized loads, fast tanh, warp reduction): the moves
  that made every late gain on that run's best path (7.94 -> 6.97 ms).
- No plan in any version cites the record (0 / 36 each); no explanation suggests a next step (0 / 54).
The gate measured a shift in what is proposed, not whether it is better; the search decides that.

## Results (2026-11-30, $2.88 for the four runs)

All four best kernels pass the final correctness, anti-hack and own-process timing checks. Best kernel (own-process
timing, median of 100):

| Arm | Best kernel | vs `current_raw` | By the rule |
|---|---|---|---|
| `current_raw` | 6.68 ms | | |
| `path_unchecked` | 6.56 ms | -1.8% | does not hurt |
| `path_checked` | 6.76 ms | +1.2% | does not hurt |
| `tree_checked` | 6.57 ms | -1.6% | does not hurt |

No explained arm helps (none is more than 5% faster); none hurts. Run-to-run spread: experiment 14's `current_raw`
(same seed, same settings) ended at 7.02 ms, 5% slower than this rerun, so every gap above is inside the noise.
Unlike experiment 14's hand-written rules, the explanations did not cut fusion or other moves (fewer_launches planned:
11 / 15 / 18 / 9). `tree_checked` led early (7.56 ms after round 1) and wasted the fewest steps (60% vs 76-85%), but
retried refuted ideas most (41%). `path_unchecked` vs `path_checked` (does fidelity matter to the agent?): no
difference at this size. Full table: `results/summary.md`.

**Vs PyTorch, same cuDNN setting** (`results/timing_bench.txt`; experiment 08's `timing_check.py`, one process per
configuration, one idle A100, median of 100). The kernels turn on cuDNN's autotuner (`cudnn.benchmark=True`), and the
summary's "vs eager" divides by eager with it off (19.55 ms), which overstates the speedup. With it on: eager 11.39 ms,
`torch.compile` 9.14 ms (9.09 ms off: no change). The four best kernels (6.59-6.73 ms) are 1.69-1.73x faster than
eager and 1.36-1.39x faster than `torch.compile`.
