# Experiment 14: Does explaining why the current kernel is slow make the agent find faster kernels?

**Why.** Experiments 11-12 explained *past steps* (a record of what was tried and why it worked); the agent mostly
ignored it, and best kernels were the same in every arm. The prompt tests of experiment 13 explained the *current*
kernel instead (what limits each of its kernels, which tensor their DRAM traffic matches, how much traffic is above
the minimum). For GPT-6 Luna that doubled how often plans picked the move that attacks the measured bottleneck,
compared with the same numbers given raw (L2 #26: 28% -> 78%; L2 #25: 25% -> 53%). This experiment asks whether
better plans become faster kernels.

**Status (2026-11-29):** built; smoke test passed; wave 1 (one seed, four arms) next, after a planner / coder check
(experiment 13).

## Design

L2 #25 (Conv2d + min + tanh + tanh, fp32; experiment 10's Luna reached 6.5 ms, ~3x eager; GPT-6.2 Sol 2.75 ms in
experiment 05, by fusing min / tanh into a custom convolution). Luna's late kernels spend ~1.6 ms in two
layout-conversion passes and write the full 2.1 GB convolution output only to reduce it.

**Independent variable:** what the plan prompt says about the current kernel and the record (`run.sh` -> experiment
11's `run.sh`, which maps each arm to `AUTOCOMP_RECORD` and `AUTOCOMP_CURRENT`):

| Arm | Record of tried steps | Current-kernel block |
|---|---|---|
| `control` | what was tried, prediction, latency (experiment 11's control) | none |
| `current_raw` | same | its Nsight Compute numbers: per-kernel time, DRAM / SM / Tensor Core % of peak, DRAM bytes; total bytes; tensor sizes |
| `current_explained` | same | the same numbers as reasons, e.g. "a cuDNN layout conversion (convertTensor) takes 0.74 ms: memory-bound (DRAM at 74% of peak), so it can only get faster by moving fewer bytes; it moves 1.06 GB, 2x the size of the input x" |
| `current_explained_solcode` | same as `current_explained`, but GPT-6.2 Sol (low effort) writes the code (`AUTOCOMP_CODE_MODELS`; plans stay Luna) | same as `current_explained` |
| `current_explained_history` (smoke test only) | each entry also explained by time (experiment 12's `attributed`) | same as `current_explained` |

**Held constant:** the problem; the model (GPT-6 Luna, high effort); the search (2 translate + 6 optimize rounds,
beam 4, 4 plans; menu V3); the rest of the plan prompt (code, latency, per-kernel GPU times, hardware facts incl.
T_SOL and minimum traffic, claim template); Nsight Compute counters kept out of the prompt otherwise
(`AUTOCOMP_PROMPT_NCU=0`); the checker, anti-hack checks, final and timing checks; one A100 80GB per run; seed 14
(wave 1: every arm once, started together; `SEEDS` adds seeds, rotating the arm order across GPUs); the code (one commit).

**Matched information:** `current_raw` and `current_explained` show the same kernels (the 4 slowest) and the same
numbers; the explanation adds only interpretation (threshold rules: >= 60% of peak = bound; within 15% of a whole
multiple of a tensor's size). Tensor sizes come from the reference code (`scripts/tensor_sizes.py`, meta device), in
both arms. The block needs the kernel's own measurement, so the first round's plans (from the PyTorch code) have
none in any arm.

**Dependent variables** (`../11_explainable_record/analyze.py`): best kernel (eager / `torch.compile`, own-process
timing check), best after each round, wasted steps, prediction accuracy, plans per mechanism, plan prompt size,
wall-clock, cost; plus plans that fuse into the convolution or remove a layout conversion (experiment 13's rule).

## Smoke test (done 2026-11-29)

`SEEDS=14 ITERS=4 BEAM=2 PLANS=2 BUDGET_USD=0.75 OUT=runs_smoke ./run.sh` (4 runs, ~45 min, ~$0.5). Checks, before
the full run: each arm's prompts carry only its block (none / numbers / reasons); the numbers are the measured
kernel's own; tensor sizes come from `results/tensors.json`; `current_explained` plans pick the right move about as
often as in experiment 13; cost and time per round extrapolate to the full run.

Result (4 rounds, beam 2 x 2; `control`, `current_raw`, `current_explained`, `current_explained_history`): all four
ran end to end, every best kernel passed the final check, $0.16 total, ~30 min. Each arm's prompts carried only its
block (raw 8, explained 5 and 4, attributed record 4 prompts; none elsewhere; no old Nsight lines); the numbers were
the measured kernel's own; plans responded ("Tensor Cores are idle" -> a Tensor Core plan). Best kernels 8.1-8.2 ms
in three arms (all made the same first win, the convolution onto Tensor Cores); `current_explained_history` 16.3 ms
with half the steps (both its first-round kernels failed, so it had one kernel to improve). Too small to compare arms.
A live check of `current_explained_solcode` (one round) confirmed plans from Luna (high), code from Sol (low), and
each call's logged cost at that model's price.

## Limits

- One problem; one seed per arm in wave 1 (a best-kernel gap under ~10% is noise); the LLM's sampling is not seeded.
- A right plan still has to compile, pass the 1e-3 correctness bound and win in the beam.

## Results

(pending)
