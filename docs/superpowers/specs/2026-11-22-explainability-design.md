# Explainability: hardware facts in the plan prompt, and a card per kernel change

Status: written by Claude overnight on 2026-11-22 under the user's instruction "continue onto explainability". This
follows the design agreed in conversation on 2026-11-21 (a card per change: Claim / Evidence / Verdict, plus a
post-run report; hardware facts also fed to the planner). Nothing here was reviewed by the user yet.

## Why

Professor's feedback: bring run-specific hardware information into generation, and give a human-interpretable
explanation of why each kernel change was made and whether it worked. Today:
- the planner sees latency and, with experiment 05's `AUTOCOMP_KB_PROFILE`, a per-op GPU profile;
- the trace (`scripts/autocomp_trace.py`) shows each step's claimed technique and latency, but nothing checks the
  plan's reasoning against what was measured.

## What

1. **Hardware facts in the plan prompt** (`AUTOCOMP_HW_FACTS=<sol.json>`, written by `scripts/sol_bound.py` on the
   run's node):
   - the GPU, with measured DRAM bandwidth and FP32 / TF32 / FP16 dense rates;
   - the problem's FLOPs and bytes, its speed-of-light time T_SOL, and whether it is compute- or memory-bound;
   - for each kernel shown with a latency, "N x T_SOL".

   This gives the planner the roofline facts a human engineer would start from.
2. **A checkable prediction in every plan** (`AUTOCOMP_PLAN_PREDICTION=1`): the plan ends with one line,
   `Prediction: <kernel or op that gets faster>: <X> ms -> <Y> ms; total <A> ms -> <B> ms; because <bottleneck>`.
3. **`scripts/explain_run.py <run_dir> [--sol sol.json]`** writes `explain.md` (stdlib only, offline, reads what a
   run already saves). It has a header (GPU, peaks, T_SOL, the best kernel's % of SOL), then one card per kernel
   change, the best kernel's path first:
   - **Claim:** the technique (as in the trace), the plan's title, and its Prediction line if there is one.
   - **Evidence:**
     - latency against the parent (ms, speedup);
     - % of SOL for both kernels;
     - the per-kernel GPU-time changes between the parent's and the child's profiles (top 3 by absolute change), when
       both were profiled (AutoComp profiles kept kernels only).
   - **Verdict:**
     - `failed: <outcome>` if the child isn't correct;
     - `refuted` if it isn't faster than the parent by more than the 3% noise band;
     - `confirmed` if it is faster and either there is no named target, or the named target's profiled time
       dropped;
     - `inconclusive` if it is faster but the named target didn't get faster, or there is no profile to check the
       target in.

## Non-goals / limits

- Nsight Compute counters (added after job 3603818 showed TACC allows them; `ERR_NVGPUCTRPERM` did not occur):
  with `AUTOCOMP_KB_NCU=1`, each profiled kernel also gets one `ncu` pass over exactly one forward call
  (`--profile-from-start off`, bracketed by `torch.cuda.profiler.start/stop`), with a fixed small metric set:
  achieved DRAM and SM throughput (% of peak), achieved occupancy, L1 / L2 hit rates, tensor-pipe use, registers per
  thread. The top GPU kernels' counters go into the plan prompt's profile feedback and into the cards' Evidence.
  Opt-in because replay costs time (about a minute per kernel on the big L1 #23 inputs). If `ncu` fails, the
  torch.profiler feedback is used alone.
- The verdict checks the *prediction*, not the plan's full reasoning; an LLM judge could do the latter later.
- Earlier runs (03-05) have no Prediction lines, so their cards rest on latency and profiles alone.

## Approaches considered

- Ask the LLM to explain afterwards (post-hoc rationalisation; it can't be checked) — rejected.
- Make the planner state a prediction up front and check it against measurements (chosen: falsifiable).
- Nsight Compute per kernel (best evidence, but it needs counter permission and replay time): opt-in
  (`AUTOCOMP_KB_NCU=1`) once TACC's permission was confirmed.
