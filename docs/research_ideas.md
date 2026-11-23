# Research ideas

Open ideas, with where they came from. Not a plan: pick, discuss, then make an experiment folder.

## Search

- **Search strategy is untouched.** We use AutoComp's beam search (width 4; new beam = best 4 of the 16 children + the old 4). Its only other built-in strategy is exhaustive. Beam ranks by current speed only, so it can't value "slow now, sets up a big win later", and it fills with exploits when the checks are weak (exp03). Try MCTS-style search, or diversity-preserving selection. (2026-11-23)
- **Variety comes from two random knobs:** each plan sees ~25% of the menu, and 10% of plans are asked to invent an optimization outside the menu. exp05's two biggest late gains came from invented ideas. Measure how the invent rate and menu dropout change results. (exp05)

## Model vs feedback

- **Separate model from feedback.** exp05 changed the model (GPT-6.2 Sol) and the feedback (per-op profile) together: 1.02x -> 7.16x on L2 #25. Control: Qwen3.6 with exp05's profile feedback and menu (free, local). exp08 (GPT-6 Luna, same feedback + more) reached 1.64x: model strength matters, but hardware and settings differ. (exp05, exp08)
- **Per-op profile feedback** drove exp05's key step (custom convolution, 2.43x): 88/108 plans quoted it. Test on more problems. (exp05)

## Explainability

- **Grading is per step, not causal.** explain_run.py checks whether a step's stated reason held (total and the named kernel got faster). It doesn't isolate which part of a step caused a gain. Add ablations: undo one change at a time and re-measure. (2026-11-23)
- **LLM claims are mostly wrong:** only 14-16% of changes are confirmed (exp07, exp08); predicted speedups are usually optimistic. Explanations must be checked against measurements, not taken from the LLM. This is the project's argument in one number. (exp07, exp08)
- **Two levels of explanation** (Dr. Pingali's question): source level (the diff, the plan) and hardware level (per-op profile, Nsight Compute counters, % of speed of light). exp05's best kernel is a good worked example: screen 64 channels in TF32, bound the error, refine only possible minima in FP32. (exp05)

## Menu

- **Human-added menu items can go unused.** exp05's memory-layout item was never chosen (the model found a bigger win); exp08's Luna did use channels_last. Measure when injected expertise helps. (exp05, exp08)
