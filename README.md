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

## Where we are (2026-11-17)

**1. Done: a one-shot baseline** ([experiments/01](experiments/01_kernelbench_qwen36_oneshot/)). Qwen3.6-35B-A3B writes one CUDA kernel per KernelBench problem (250 problems, A100, fp32), no search, no menu:

| vs PyTorch eager | Correct | Correct *and* faster (fast_1) | Correct speedup (geomean) |
|---|---|---|---|
| Level 1 (single ops) | 36% | 7% | 0.62x |
| Level 2 (fused ops) | 28% | 15% | 0.38x |
| Level 3 (full models) | 8% | 0% | 0.11x |

Against `torch.compile` almost nothing is faster (2% / 1% / 0%). One-shot kernels are mostly correct-but-naive. That is the headroom search and the menu should close.

**2. In progress: AutoComp search pilot** ([experiments/02](experiments/02_autocomp_qwen36_pilot/)). Same model and settings, AutoComp's beam search on 3 problems (small budget: 4 rounds, 64 kernels total), to find failure modes before scaling up.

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

**Decisions so far** (from pilots, not kept in the repo):
- **Model: Qwen3.6-35B-A3B with thinking on**, served locally with vLLM. Qwen3-Coder-30B wrote correct but naive kernels (all ~0.02x on softmax); Qwen3.6 with thinking reached 0.85x. Thinking off was much worse.
- **Harness: KernelBench**, not SOL-ExecBench. Both judged the same cuDNN softmax kernel the same way, but KernelBench is what nearly every kernel paper reports, has eager and `torch.compile` baselines, and has anti-cheating checks. SOL-ExecBench adds per-shape results, but its headline score needs a hardware profile we never set up, and its environment was hard to build on our server.
- **Sampling: temperature 0.6.** At temperature 0, Qwen's thinking never ends.
- **Context window 131K for search.** AutoComp prompts reach ~28K tokens; the output cap stays 60K. (One-shot prompts were at most 7K.)
- **Correctness checks matter.** In a pilot, the fastest kernel was wrong, and KernelBench-style tolerance passed a softmax kernel with all-zero rows. Never trust speed without correctness.

**Next** (open, pick what interests you):
- Give the search what experiment 04 lacked: a menu item on memory layout (`channels_last`), and per-op timing (profiler) as feedback so the agent sees the bottleneck. Rerun #25 / #26: a direct test of "humans inject expertise".
- Cut wasted evals: most failures are build errors, and every eval recompiles.
- Then a bigger search on a small fixed subset (as AutoComp's own paper did), with and without the menu; a cloud model on the same subset.
- Record why each transformation helped (ablations on the search tree) and surface it in AutoComp's trace visualizer.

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
