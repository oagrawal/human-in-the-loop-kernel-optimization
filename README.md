# Human-in-the-Loop Kernel Optimization

CS395T (Foundations of ML for Systems Researchers, UT Austin, Fall 2026) term project by Om Agrawal, Surya Sunkari, and Ayuj Verma.
Working paper title: *"Humans and Machines Learn Together to Make Fast Kernels."* Original proposal: [`initial_project_proposal.txt`](docs/initial_project_proposal.txt).

## The idea

LLM agents can now write fast GPU kernels, but we are building faster at the expense of understanding what was built. A faster kernel that nobody understands teaches the compiler and architecture community nothing. Industry tools push the other way: NVIDIA's CompileIQ ships its tuned compiler settings as opaque, encrypted files.

We want the opposite:

1. **Humans inject expertise.** Compiler and accelerator knowledge (tiling, vectorization, fusion, warp-level reductions, ...) goes into an *optimization menu* that guides the agent.
2. **The agent explores.** Tree search over kernel transformations; every candidate is compiled, checked for correctness, and benchmarked.
3. **Results flow back to the human.** The system reports which transformations caused the speedup (verified by ablation), including useful techniques that were not on the menu.
4. **The human steers again.** Insights become new menu entries.

The core is technical (automating kernel optimization); the design is built for human-in-the-loop use. Injecting expertise is the foundation, not the novelty (AutoComp, KernelSkill, KLineage, KernelPro do this). Keeping traces is also done (KOPE, CAKE, Conjugate Compilation), but for the *agent's* benefit. Our focus is the trace as something a *human* learns from and acts on.

## Where we are (2026-11-29, later)

**Short version.** Search + a strong model + profile feedback gives real speedups under strict anti-cheat checks (L2 #25: up to 7.16x eager with GPT-6.2 Sol; about 3x with the 20x cheaper GPT-6 Luna). LLM explanations of *why* a kernel got faster are often wrong, and we now check them automatically: explanations written from measurements are right much more often at the hardware level (70% vs 42%, experiment 10). Feeding checked explanations back into the search did not make it find faster kernels (experiments 10-12); hardware numbers in the agent's record made it chase counters that did not cost time, and tying each explanation to time reduced that only partly.

**1. Done: a one-shot baseline** ([experiments/01](experiments/01_kernelbench_qwen36_oneshot/)). Qwen3.6-35B-A3B writes one CUDA kernel per KernelBench problem (250 problems, A100, fp32), no search, no menu:

| vs PyTorch eager | Correct | Correct *and* faster (fast_1) | Correct speedup (geomean) |
|---|---|---|---|
| Level 1 (single ops) | 36% | 7% | 0.62x |
| Level 2 (fused ops) | 28% | 15% | 0.38x |
| Level 3 (full models) | 8% | 0% | 0.11x |

Against `torch.compile` almost nothing is faster (2% / 1% / 0%). One-shot kernels are mostly correct-but-naive. That is the headroom search and the menu should close.

**2. Done, superseded by 03-05: AutoComp search pilot** ([experiments/02](experiments/02_autocomp_qwen36_pilot/)). Same model and settings, AutoComp's beam search on 3 problems (small budget: 4 rounds, 64 kernels total), to find failure modes before scaling up.

> **These pilot numbers are invalid (bug found 2026-11-16).** AutoComp's eval compiled kernels for the wrong GPU (KernelBench's default `Ada`, not our A100's `Ampere`), so a CUDA kernel only ran if the model itself added `-arch=sm_80`. Fixed (`KB_GPU_ARCH`, default `Ampere`); rerun pending.


| Problem | One-shot | AutoComp search |
|---|---|---|
| L1 #23 Softmax | wrong | 14 of 28 kernels correct; best 1.22x eager (0.93x `torch.compile`) |
| L2 #45 Gemm+Sigmoid+LogSumExp | correct, 0.01x | 0 of 16 correct |
| L3 #30 SwinTransformerV2 | build failed | 0 of 20 correct |

Main failure: AutoComp's menu leads the model to plain-PyTorch rewrites, which today's KernelBench rejects (AutoComp's published KernelBench runs predate that check). Also found: KernelBench's static check can be fooled by an unused CUDA string, and search is slow (~30-80 min per problem even at this size).

**3. Done (one problem): AutoComp with KernelBench's prompt, on TACC** ([experiments/03](experiments/03_autocomp_kbprompt_tacc/)). Experiment 02's fixes (right GPU target, KernelBench's prompt and worked example), on TACC Lonestar6 (A100 40GB). L1 #23 Softmax, 8 rounds, 60 kernels:
- **No real speedup.** The best kernel that does real work is 18.8 ms: 1.00x eager, 0.76x `torch.compile`. The one real gain (1.24x, round 3) claimed "vectorize with wider data types", and its diff does exactly that (`float4`).
- **Every kernel that "beat" PyTorch exploited the benchmark.** 6.0 ("CUDA graph capture", reported 6850x) replays its kernel on a side stream that KernelBench's timer doesn't wait for. 6.3 ("-O3 / fast math", 1.32x: the flags were already there) and 7.6 / 8.5 (reported 20-28x) skip most of the work and output garbage. They pass because KernelBench's fp32 tolerance (1e-2) is far above this softmax's outputs (~4e-6): an all-zero output passes.
- The beam then kept optimizing those kernels. A trace of *claimed technique + measured speedup* would credit "CUDA graphs: 6886x". This is our motivation in one run: explanations need checking against the code and with ablations, and the eval needs stricter checks.
- [Trace of the run](experiments/03_autocomp_kbprompt_tacc/results/L1_23/trace/trace.md) (its "best kernel" is the exploit; read it with the [README](experiments/03_autocomp_kbprompt_tacc/)).

**4. Done (two problems): strict checks, wider search** ([experiments/04](experiments/04_autocomp_strict_checks/)). Experiment 03 plus a relative-error correctness check and timing that waits on all streams (both verified on experiment 03's kernels), beam 4 x 4 plans, 8 rounds, on L2 #25 and #26 (from the L2 #1-30 subset AutoComp's own KernelBench results used):

| Problem | One-shot (exp 01) | AutoComp (exp 04) | `torch.compile` |
|---|---|---|---|
| L2 #25 Conv2d+Min+Tanh+Tanh | 1.02x eager | 1.02x | 2.17x |
| L2 #26 ConvTranspose3d+Add+HardSwish | 1.46x | 1.48x | 1.91x |

- **No gain over one-shot.** Both best kernels keep PyTorch's convolution and fuse the elementwise ops. On #25 the convolution is 91% of the time; in `channels_last` layout cuDNN runs it 2.5x faster, which is how `torch.compile` wins. No menu item mentions layout, and the agent sees only total latency.

**5. Done (one problem): GPT-6.2 Sol + per-op profiles** ([experiments/05](experiments/05_autocomp_gpt62sol_profile/)). Experiment 04's search on L2 #25 with GPT-6.2 Sol (OpenAI API, high effort) and a per-op GPU profile of each kept kernel in the plan prompt: **2.75 ms = 7.16x eager, 3.28x `torch.compile`** (Qwen in experiment 04: 1.02x). Read by hand: an exact algorithm that screens all 64 channels with TF32 Tensor Cores, bounds the error, and recomputes only possible minima in FP32, so the convolution output is never written. The profile drove the key step (custom convolution, 2.43x); the last two gains were the model's own ideas, not menu items. $19.61, 102 min. Model and feedback changed together; next: separate them.

**6. Done: anti-reward-hacking checks** ([experiments/06](experiments/06_antihack_checks/), `KB_ANTIHACK=1`). Fresh inputs on every timed call, scaled-input variants, timer / thread integrity, stricter static rules, and a speed-of-light floor. Rejects the whole cheat suite (78/78 tests), keeps 5/5 legitimate kernels, and finds 27 kernels that experiments 03-05 had counted correct but were hacks. Experiment 05's 7.16x holds under these checks.

**7. Done: explainability cards** ([experiments/07](experiments/07_explain_reports/), `scripts/explain_run.py`). One card per kernel change: the plan's claim, the measured evidence (latency, per-kernel profile, multiple of speed of light), and a verdict. Only 14-16% of the agent's claims held.

**8-9. Done: GPT-6 Luna, everything on** ([08](experiments/08_autocomp_luna_explain/), [09](experiments/09_luna_more_problems/), TACC). Anti-hack checks, hardware facts, Nsight Compute counters, and a prediction per plan. L2 #25: 2.6x eager, 1.2x `torch.compile` for $0.53. L2 #26: 2.55x / 1.33x (KernelBench-Verified's best single-shot model: 1.47x). L1 #88 GELU: 8.8x, at the speed-of-light bound. No hacks. 11/70 predictions confirmed.

**10. Done (one problem): checked explanations** ([experiments/10](experiments/10_verified_notes/), mew2). Plans and explanations are written as claims at three levels (source: what changed; hardware: why, each mechanism tied to a Nsight Compute counter; amount: times), and a deterministic checker (`kb_claims.py`) marks each one verified / refuted / unverifiable against the measurements. Same L2 #25 search three times, differing only in what the explainer sees (nothing / the code diff / the diff + measurements); checked notes go back into the planner in every mode.
- **Explanations from measurements are more faithful at the hardware level:** 70% vs 42% verified on the same 69 steps. Diff-only hardware claims are no better than chance (shuffle control).
- **The search didn't benefit:** same recipe and speed in all modes (2.8-3.0x eager); prediction accuracy rises over rounds in all modes, including without explanations.
- Limits: one problem, one run per mode; the amount check is too loose; "verified" is not causal.

**11. Done: do checked explanations help the agent?** ([experiments/11](experiments/11_explainable_record/), mew2). A shared record of every step tried, three arms differing only in what each entry says: `control` (what was tried, prediction, latency), `raw` (+ Nsight Compute counters before -> after), `explainable` (+ the same counters as checked claims ✓/✗ and what moved). Counters kept out of the plan prompt otherwise. L2 #26 and L3 #43, one run each.
- **No help:** L2 #26 best kernels within 1.3% (3.90-3.95 ms, ~2.45x eager). `explainable` wasted the most steps (58% vs control 38%). L3 #43: ~90% of kernels failed correctness in every arm (TF32 vs the 1e-3 bound), so its ranking is luck.
- **It misled the agent:** the "moved" list headlined bank conflicts (a 9x jump, ~2% of the kernel's time); 21 plans chased them (control: 3), only 2 got faster.

**12. Done: explanations tied to time** ([experiments/12](experiments/12_time_attributed_record/), mew2). New arm `attributed`: where the GPU time changed, what limits the slowest kernel (DRAM / SM % of peak), each checked claim with its kernel's time; no "moved" list. L2 #26, two seeds.
- **No harm, no gain in speed:** every arm and seed 3.88-3.97 ms.
- **Less misdirection, not reliably:** "right but useless" (prediction came true, no faster) 17% on seed 12 (control 18%, raw 60%), but 46% on seed 11 (control 26%, explainable 55%). Wasted steps slightly above control on both seeds.
- Raw counters misled the most on both seeds.

**13. Done (prompt-level, no search): explaining the current kernel** ([experiments/13](experiments/13_gap_explanation_prompt_test/)). Real late-round prompts in three versions (nothing / the current kernel's Nsight numbers / the same numbers as reasons). Plans that attack the measured bottleneck, Luna: L2 #26 1 / 11 / **31** of 40, L2 #25 16 / 24 / **51** of 96; Sol and Terra read raw numbers about as well on L2 #26; on L3 #43 Luna is at the ceiling and the explanation brings Sol back to fusion (1 -> 10 of 24). Coding test (L2 #25): neither Luna nor Sol wrote a fused convolution faster than the existing kernel in one attempt (4 / 6 of 16 correct). Found and fixed: parallel containers shared one TMPDIR and corrupted each other's compiles (`scripts/kb.sh`).

**14. Built, smoke-tested: the current-kernel explanation in the search** ([experiments/14](experiments/14_current_kernel_explanation/)). L2 #25, Luna: control / raw numbers / explanation / explanation + Sol as coder. Wave 1 pending.

**Separate TACC ablation branches (Ayuj; kept off `main`, readable after `git fetch origin` via `git show origin/<branch>:<path>`):**
- **`origin/ablations-other-harnesses`** *(cross-harness + published paper comparison on `L1 #40`, `L2 #21`, `L3 #8`, plus `exp05`–`09` re-evals)*: `experiments/11_harness_comparison/{README.md,results/summary.md}` and `docs/ablations_11_12_13_analysis.md`.
- **`origin/ablations-other-models`** *(`claude-haiku-5-5` & `gemini-3.1-flash-lite` vs `gpt-6-luna`)*: `experiments/12_other_models/{README.md,RESULTS_EXPLAINED.md,results/summary.md}`.
- **`origin/ablations-hardware`** *(hardware-feedback ladder + `$0` causal step-undo ablation on `L2 #25`)*: `experiments/13_hardware_ablation/{README.md,RESULTS_EXPLAINED.md,results/summary.md}`.

**Decisions so far** (from pilots, not kept in the repo; the model choice was later replaced by GPT-6 Luna / GPT-6.2 Sol via the OpenAI API, experiments 05 and 08-10):
- **Model: Qwen3.6-35B-A3B with thinking on**, served locally with vLLM. Qwen3-Coder-30B wrote correct but naive kernels (all ~0.02x on softmax); Qwen3.6 with thinking reached 0.85x. Thinking off was much worse.
- **Harness: KernelBench**, not SOL-ExecBench. Both judged the same cuDNN softmax kernel the same way, but KernelBench is what nearly every kernel paper reports, has eager and `torch.compile` baselines, and has anti-cheating checks. SOL-ExecBench adds per-shape results, but its headline score needs a hardware profile we never set up, and its environment was hard to build on our server.
- **Sampling: temperature 0.6.** At temperature 0, Qwen's thinking never ends.
- **Context window 131K for search.** AutoComp prompts reach ~28K tokens; the output cap stays 60K. (One-shot prompts were at most 7K.)
- **Correctness checks matter.** In a pilot, the fastest kernel was wrong, and KernelBench-style tolerance passed a softmax kernel with all-zero rows. Never trust speed without correctness.

**What is left** (open; details in each experiment's README and `docs/research_ideas.md`):
- **Explainability (main thread):** why `attributed` still chased bank conflicts on seed 11 (transcripts in experiment 12's `runs/`); whether any record helps on a problem where the agent is far from speed of light; repeat experiment 10's paired comparison (Analysis A) on L2 #26 and L1 #88; tighten the amount check and re-score (no rerun); hand-read ~20 checked hardware claims to confirm the checker agrees with a human; ablations to test cause, not just agreement.
- **Search:** make the planner use the checked notes (failed siblings' notes, picking steps by verified mechanism); planner memory; MCTS or diversity-preserving selection instead of beam search.
- **Model vs feedback:** separate the model from the profile feedback (experiment 05 changed both).
- **Communicating it:** a visual view of the search tree with checked claims per step (AutoComp's trace visualizer); write-up.

## Repo layout

```
README.md          this file (for humans)
AGENTS.md          context for coding agents: layout, how to run, conventions, gotchas
autocomp/          AutoComp (ucb-bar/autocomp @ a56ce81): LLM optimizer with a menu + beam search. Next step builds on it.
KernelBench/       KernelBench (ScalingIntelligence @ 423217d) + our fixes, marked LOCAL PATCH (see git log)
scripts/           shared infrastructure: build the env, serve the model, run KernelBench in the CUDA container
experiments/NN_*/  one folder per experiment: README (setup + results), run.sh, results/
```

## Reproducing

Needs: Linux, 4 NVIDIA GPUs (we use A100 80GB), Docker with the NVIDIA container toolkit, ~120 GB disk.

```bash
scripts/setup_kb_env.sh                              # once: Python env for KernelBench (envs/kb)
scripts/serve_vllm.sh                                # Qwen3.6 on GPUs 0,1; first run downloads ~67 GB
experiments/01_kernelbench_qwen36_oneshot/run.sh     # a few hours; outputs in its runs/ folder
```

See each experiment's README for details. Never commit API keys, model weights, or Python envs.
