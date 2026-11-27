# Research ideas

Open ideas, with where they came from. Not a plan: pick, discuss, then make an experiment folder.

## Search

- **Search strategy is untouched.** We use AutoComp's beam search (width 4; new beam = best 4 of the 16 children + the old 4). Its only other built-in strategy is exhaustive. Beam ranks by current speed only, so it can't value "slow now, sets up a big win later", and it fills with exploits when the checks are weak (exp03). Try MCTS-style search, or diversity-preserving selection. (2026-11-23)
- **The planner has no memory.** Planning round r+1 sees only the immediate parent's code, latency and profile: not the path to it, not siblings, not failed attempts (`include_ancestors = False`; `True` adds ancestors' plans and code, but still no failures). It can retry ideas that already failed. Try a compact history: what was tried on this lineage and what it measured. (2026-11-23)
- **Variety comes from two random knobs:** each plan sees ~25% of the menu, and 10% of plans are asked to invent an optimization outside the menu. exp05's two biggest late gains came from invented ideas. Measure how the invent rate and menu dropout change results. (exp05)

## Model vs feedback

- **Separate model from feedback.** exp05 changed the model (GPT-6.2 Sol) and the feedback (per-op profile) together: 1.02x -> 7.16x on L2 #25. Control: Qwen3.6 with exp05's profile feedback and menu (free, local). exp08 (GPT-6 Luna, same feedback + more) reached 1.64x: model strength matters, but hardware and settings differ. (exp05, exp08)
- **Per-op profile feedback** drove exp05's key step (custom convolution, 2.43x): 88/108 plans quoted it. Test on more problems. (exp05)

## Explainability

- **Grading is per step, not causal.** explain_run.py checks whether a step's stated reason held (total and the named kernel got faster). It doesn't isolate which part of a step caused a gain. Add ablations: undo one change at a time and re-measure. (2026-11-23)
- **Check the reason, not just the numbers.** explain_run.py checks a prediction's target kernel and times, never its "because ..." text. A reason predicts which hardware gauges should move: "more parallelism" -> occupancy / SM % up; "fewer memory trips" -> DRAM bytes down; "uses tensor cores" -> tensor pipe % up. Map each stated mechanism to the NCU counters it implies and check them parent vs child: a verified explanation of *why*, not just *that*. (2026-11-23)
- **One-target predictions don't fit multi-kernel changes.** The Prediction format names one kernel. Fusions remove or replace several kernels (the target vanishes: "inconclusive"), and Level 3 problems are whole models with dozens of kernels. Needs a richer format (several targets, removed / added kernels). (2026-11-23)
- **LLM claims are mostly wrong:** only 14-16% of changes are confirmed (exp07, exp08); predicted speedups are usually optimistic. Explanations must be checked against measurements, not taken from the LLM. This is the project's argument in one number. (exp07, exp08)
- **Two levels of explanation** (Dr. Pingali's question): source level (the diff, the plan) and hardware level (per-op profile, Nsight Compute counters, % of speed of light). exp05's best kernel is a good worked example: screen 64 channels in TF32, bound the error, refine only possible minima in FP32. (exp05)

## Menu

- **Human-added menu items can go unused.** exp05's memory-layout item was never chosen (the model found a bigger win); exp08's Luna did use channels_last. Measure when injected expertise helps. (exp05, exp08)
- **Measurements make explanations faithful at the hardware level, but the search didn't use them** (exp10). Same steps: hardware claims 42% verified from the diff alone vs 70% from diff + measurements; diff-only hardware claims are at chance. Feeding checked notes back changed neither speed nor prediction accuracy. Ideas: notes of failed siblings, choose the next step by verified mechanism, explanation fidelity as a way to compare LLMs. (2026-11-27)
- **Tighter amount check.** The ±25% time window passes the wrong step half the time once kernels plateau (exp10 shuffle: 47%). Check the claimed *change* (parent -> child ratio) instead. (2026-11-27)
