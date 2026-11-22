# Anti-reward-hacking checks for the KernelBench eval (design)

Date: 2026-11-21. Status: approved (option A), implementing on branch `antihack-checks`.

## Why

Experiment 03's "faster" kernels were a CUDA-graph replay exploit and wrong outputs. Experiment 04 closed those two
holes (relative-error check, all-stream timing). Remaining gaps, compared with SOL-ExecBench (arXiv 2603.19173):
the timing loop reuses one input set (`KernelBench/src/kernelbench/eval.py`, "Measure Performance"), so a kernel that
caches its output by input address times near zero; no checks for background threads, patched timers, fake/lazy
tensor outputs; one input distribution; no bound on how fast a kernel can possibly be (KernelBench's own
"excessive speedup" heuristic is a 5-10x threshold with a TODO for speed-of-light, and would flag experiment 05's
legitimate 7.16x kernel).

## Goals

- Reject kernels that win by exploiting the harness; keep every legitimate kernel passing (experiment 05's 2.75 ms
  L2 #25 kernel in particular).
- One switch, `KB_ANTIHACK=1` (the `KB_` prefix is already forwarded into the container by `scripts/kb.sh` and
  `tacc/kb.sh`). Off: behaviour identical to today, so experiments 01-05 stay reproducible.
- Each rejection is a distinct, named outcome (e.g. `hack: output cache`) visible in the eval log and trace.
- Evidence that each check works: a suite of deliberate cheats (each caught) and of legitimate kernels (all pass).

## Non-goals

- Clock locking (needs root; not available on TACC).
- Running the candidate in a process separate from the timer (SOL-ExecBench-level isolation).
- An LLM judge (planned later as a report-only layer, option C).

## Approaches considered

- **A. Harden KernelBench's eval in place (chosen).** Minimal `LOCAL PATCH` changes, env-gated, AutoComp unchanged.
  Weakness: candidate shares the Python process with the timer.
- B. Adopt SOL-ExecBench's harness. Proven, but its own problem format and Blackwell focus; large port; breaks
  comparability with experiments 01-05.
- C. A + LLM judge. Deferred; flag-only when added.

## Checks (all under `KB_ANTIHACK=1`)

1. **Fresh inputs per timed run.** Before each timed iteration (outside the timed region) copy the inputs into a
   buffer at a shifted address; after timing, check the last timed output against the reference
   (`hack: output cache` / `hack: wrong output during timing`).
2. **Real outputs.** Every output is exactly `torch.Tensor` (no subclasses) (`hack: tensor subclass output`).
3. **Process integrity.** Thread count and identity of timing functions (`torch.cuda.Event.elapsed_time`,
   `torch.cuda.Event.record`, `torch.cuda.synchronize`, `time.perf_counter`) recorded before the candidate module
   loads, compared after timing (`hack: background thread`, `hack: patched timer`).
4. **More input distributions.** Extra correctness trials with floating inputs x3, x0.01, x(-1). A distribution is
   skipped when the reference output itself has NaN/inf (`hack`-free label: ordinary wrong output, tagged with the
   distribution).
5. **Speed-of-light floor.** New script computes per-problem T_SOL = max(FLOPs / peak FLOP rate, fully-fused bytes /
   peak DRAM bandwidth): FLOPs from `torch.utils.flop_counter.FlopCounterMode` on the reference (plus 1 per output
   element of non-counted ops), bytes = inputs + parameters + outputs once. Peaks measured on the node (large
   device copy; cuBLAS GEMMs in FP32, TF32 and FP16). Compute peak = the fastest dense rate measured (FP16 Tensor
   Core), not the problem's precision: experiment 05's exact kernel uses a faster unit (TF32 screening + exact FP32
   refinement), so only the fastest unit keeps the floor a true lower bound (planning-time call). Rejection when
   time < T_SOL x `KB_SOL_MARGIN` (default 0.8). Elementwise FLOPs are not counted (keeps it a lower bound).
   A measured kernel time below T_SOL is rejected (`hack: below speed-of-light`). Reused later for explainability.
6. **Static rules.** Reject `ctypes`, `cuModuleLoad*` / embedded binaries, `threading` / `multiprocessing`,
   `torch.jit.fork`, stream creation (`torch.cuda.Stream`, `cudaStreamCreate`), file I/O (`open(`).

## Validation: `experiments/06_antihack_checks/`

- Cheat suite: one deliberate cheat per check; each must be rejected with the right label.
- Legitimate suite: experiment 05's best kernel, experiment 04's correct kernels, experiment 03's hand-checked
  kernels 3.7 and 5.1; all must pass.
- Retro-audit: re-check every kernel experiments 03-05 counted as correct.
- One short TACC batch job (`NO_VLLM=1`), no API spend.

## Left to the builder

Exact env-var plumbing through `run_and_check.py` / `kb_eval.py`, buffer sizing for huge inputs (L1 #23: 6.4 GB),
the outcome-label strings, and how `autocomp_trace.py` displays the new outcomes.
