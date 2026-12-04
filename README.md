# Human-in-the-Loop CUDA Kernel Generation

LLM agents can search their way to GPU kernels that beat PyTorch, but the person who receives the kernel can't tell
*why* it is faster. This project makes every step of an agentic kernel search explain itself, and checks each
explanation against the hardware.

**Paper:** [Explainable Agentic GPU Kernel Generation](paper/main.pdf) ·
**Talk, slide by slide:** [blog post](https://omagrawal.tech/blog/HumanInTheLoopKernels.html)

<p align="center"><code>PLAN (LLM) → CODE (LLM) → EVALUATE → <b>EXPLAIN (LLM)</b> → <b>CHECK (deterministic)</b></code></p>

We build on [AutoComp](https://github.com/ucb-bar/autocomp)'s beam search over kernels, evaluated on
[KernelBench](https://github.com/ScalingIntelligence/KernelBench), and add two steps:

- **Explain.** After a kernel is evaluated, a model writes one sentence for people plus structured claims at three
  levels: what changed in the source, which hardware mechanism made it faster, and by how much.
- **Check.** Each of the 20 claim types maps to one fixed rule over the code, the profiler's kernel list, or one
  Nsight Compute counter, so every claim is verified, refuted or unverifiable without an LLM judge
  ([`kb_claims.py`](autocomp/autocomp/backend/kernelbench/kb_claims.py)).

## Results

On KernelBench L2 #25 with GPT-6 Luna (A100 80GB), under strict anti-reward-hacking checks:

| Question | Finding |
|---|---|
| Can each step be explained? | Yes: every correct step gets a readable sentence and checkable claims. |
| Can the explanations be trusted? | 70% of "why" claims verified when the explainer sees measurements, vs 42% from the code diff alone and 35% for the agent's own prediction. |
| Do explanations help the agent? | At most marginally (~2%, within run-to-run noise). Badly worded ones steer the search toward optimizations that barely matter. |

The best kernels run 1.36–1.39x faster than `torch.compile`; GPT-6.2 Sol reaches 3.3x on the same problem.
Details: [the paper](paper/main.pdf) and the [experiment log](docs/experiment_log.md).

## Repository layout

```
autocomp/       AutoComp (ucb-bar/autocomp @ a56ce81, BSD-3) + our changes, marked LOCAL PATCH
KernelBench/    KernelBench (ScalingIntelligence @ 423217d, MIT) + our changes, marked LOCAL PATCH
scripts/        environment setup, model serving, speed-of-light bounds, trace and explanation tools, tests
tacc/           the same infrastructure for TACC Lonestar6 (Apptainer + Slurm)
experiments/    one folder per experiment: README (question, settings, results), run.sh, results/
docs/           experiment log, design docs, explainers
paper/          the paper (LaTeX source + PDF)
```

## Getting started

Needs Linux, NVIDIA GPUs (we used A100s), and Docker with the NVIDIA container toolkit.

```bash
scripts/setup_kb_env.sh                     # Python env for KernelBench (envs/kb)
python -m pytest scripts/tests              # unit tests for the checker, tracer and anti-hack rules
experiments/15_explained_path/run.sh        # the agent-benefit experiment (needs an OpenAI API key)
```

Every experiment's `run.sh` reproduces it end to end; its README lists the exact settings. See
[`AGENTS.md`](AGENTS.md) for configuration flags and conventions.

## Authors

Om Agrawal, Surya Sunkari, and Ayuj Verma. CS 395T (Foundations of ML for Systems Researchers), UT Austin, Fall 2026.

## License

Our code is released under the [MIT License](LICENSE). The vendored `autocomp/` and `KernelBench/` keep their own
licenses.
