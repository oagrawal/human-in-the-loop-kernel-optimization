# AGENTS.md

Guidance for coding agents (and humans) working in this repository. Start with [`README.md`](README.md) for the goal
and results; [`docs/experiment_log.md`](docs/experiment_log.md) has the full research history.

## Layout

- `autocomp/`: vendored [ucb-bar/autocomp](https://github.com/ucb-bar/autocomp) @ `a56ce81` (BSD-3). LLM kernel
  optimizer: optimization menu (`autocomp/autocomp/agents/*/`), beam search (`autocomp/autocomp/search/`), eval
  backends including KernelBench (`autocomp/autocomp/backend/kernelbench/`), trace visualizer (`autocomp/visualizer/`).
  Its own docs: `autocomp/README.md`, `autocomp/PARAMETER_GUIDE.md`. Our changes are marked `LOCAL PATCH` and listed in
  `experiments/02_autocomp_qwen36_pilot/README.md`; its Python env is `envs/autocomp`.
- `KernelBench/`: vendored [KernelBench](https://github.com/ScalingIntelligence/KernelBench) @ `423217d` (MIT). Commit
  `e94bb0d` is pristine upstream; every later edit is marked `LOCAL PATCH`.
- `scripts/`: shared infrastructure.
  - `setup_kb_env.sh`: builds `envs/kb` from `KernelBench/uv.lock` (Python 3.10, torch 2.14.1+cu130).
  - `serve_vllm.sh`: serves Qwen3.6-35B-A3B on GPUs 0,1 at `http://127.0.0.1:8000/v1` (pinned vLLM image).
    `MAX_MODEL_LEN` sets the context window (AutoComp needs 131072).
  - `kb.sh <gpus> <cmd>`: runs a command from `KernelBench/` inside the pinned CUDA container with `envs/kb`.
  - `sol_bound.py --out sol.json --problem L:ID ...`: speed-of-light time per problem (FLOPs and bytes counted on the
    meta device; peak bandwidth and FP32/TF32/FP16 rates measured on the GPU).
  - `autocomp_trace.py <run_dir>`: readable trace of one AutoComp run (best kernel's path, every kernel, techniques
    tried, Mermaid search tree). Stdlib only.
  - `explain_run.py <run_dir> [--sol sol.json]`: one card per kernel change (claim, measured evidence, verdict). Run
    `autocomp_trace.py` first. Design: `docs/design/specs/2026-11-22-explainability-design.md`.
  - `tests/`: unit tests (`python -m pytest scripts/tests`).
- `tacc/`: the same infrastructure for TACC Lonestar6 (Apptainer + Slurm, 3x A100 40GB per node). `scripts/kb.sh`
  hands off to `tacc/kb.sh` when `$TACC_SYSTEM` is set. See `tacc/README.md`.
- `experiments/NN_name/`: one folder per experiment: `README.md` (question, exact settings, results), `run.sh`
  (reproduces it end to end), `results/` (committed outputs). Raw outputs of a rerun go to `runs/` (gitignored).
- `docs/`: experiment log, design specs and plans (`docs/design/`), a first-principles explainer of the search and the
  explainability pieces (`docs/explainers/autocomp_search_and_explainability.md`), and open ideas
  (`docs/research_ideas.md`).
- `paper/`: the paper (`main.tex`, ICLR 2025 style, and the compiled PDF).

## Explanations and the checker

The core of the project (`autocomp/autocomp/backend/kernelbench/kb_claims.py`, stdlib only, tests in
`scripts/tests/test_kb_claims.py`):

- A plan's prediction and an explainer's note are JSON claims at three levels: **source** (what changed), **hardware**
  (why, from a fixed vocabulary of mechanisms, each tied to one Nsight Compute counter) and **amount** (times). Each
  claim is checked deterministically against the parent's and child's measurements: verified, refuted or unverifiable.
- `AUTOCOMP_CLAIMS=1` puts the claim template in the plan prompt and checked notes of the lineage in later prompts.
- `AUTOCOMP_EXPLAINER=none|diff|grounded` adds an explainer call per correct step (from the diff, or the diff plus
  measurements). `AUTOCOMP_CLAIMS_LOG` logs every step.
- `AUTOCOMP_RECORD=control|raw|explainable|attributed` replaces the lineage notes with a shared record of every step
  tried (experiments 11–12). `AUTOCOMP_PROMPT_NCU=0` keeps Nsight Compute counters out of the plan prompt while still
  measuring them.
- Plan-prompt feedback: `AUTOCOMP_HW_FACTS=<sol.json>` (measured peaks, speed-of-light time),
  `AUTOCOMP_PLAN_PREDICTION=1`, and `AUTOCOMP_KB_NCU=1` (Nsight Compute counters in the profile feedback;
  `kb_ncu.py`). `KBEvalBackend.measure()` returns the structured profile and counters (cached by code).
- To add a mechanism: one entry in `HARDWARE` (and its counter in `kb_ncu.FIELDS`) or in `SOURCE` / `CODE_PATTERNS`,
  plus a test.
- Known limits: the amount check (`AMOUNT_TOL`, ±25%) is loose, and "verified" means the counters agree with a claim,
  not that the change caused the speedup.

## Our KernelBench changes (all `LOCAL PATCH`)

1. `generate_samples.py`: fixes an upstream crash on an undefined `problem_number`.
2. `eval_from_generations.py`: compile errors that `eval.py` misreads as file-lock races are retried once, then
   recorded as compile failures, instead of crashing the whole eval.
3. `benchmark_eval_analysis.py`: skips problems without a baseline instead of crashing.
4. `utils.py`: LiteLLM request timeout from `KERNELBENCH_LLM_TIMEOUT` (default 1800 s; LiteLLM's default is 600 s).
5. `utils.py`, `generate_samples.py`: `KERNELBENCH_GEN_LOG=<file.jsonl>` logs one record per LLM request (thinking,
   answer, token counts, finish reason, timing, sampling settings).
6. `src/kernelbench/eval.py`: the correctness check compares outputs in slices (same result as `torch.allclose`) and
   frees the previous trial's tensors first, so large problems fit on a 40GB A100.
7. `KB_ANTIHACK=1` (`src/kernelbench/antihack.py`, `eval.py`, `timing.py`, `kernel_static_checker.py`,
   `scripts/run_and_check.py`): stricter static rules, fresh inputs on every timed call, timer and thread integrity,
   no tensor-subclass outputs, scaled-input variants, and a speed-of-light floor (`KB_SOL_FILE`, `KB_SOL_MARGIN`).
   Rejections are reported as `hack: <label>`. See `experiments/06_antihack_checks/README.md`.

## Conventions

- **Reproducible experiments.** Each experiment's README states its limits (tokens, timeouts, sampling, hardware), and
  its `run.sh` reproduces it. Changing a setting means a new experiment folder.
- **Fair reruns only.** Rerun a failure only if the harness caused it and the rerun is equivalent to having used the
  new setting everywhere (raising a timeout: fine; resampling a model failure for some problems: not fine).
- **Never commit** model weights (`.hf_cache/`), Python envs (`envs/`), build caches, raw run outputs (`runs/`), or API
  keys. **Do commit** the results that support a claim: generated kernels, prompts, `eval_results.json`, baselines,
  generation logs, summaries.
- Keep vendored changes minimal and marked `LOCAL PATCH`; keep `autocomp/LICENSE` and `KernelBench/LICENSE`.
- **One speed-of-light file per GPU type**, measured with `scripts/sol_bound.py` on an idle GPU (a busy GPU gives low
  peaks, a too-high floor, and real kernels wrongly flagged as impossible). Remeasure when adding problems.

## Running experiments safely

- Dry run first, then one real item end to end, then fan out.
- Take sizes, times and constants from code or files (`scripts/tensor_sizes.py`, the SOL file), never from a hand-typed
  value.
- Use absolute paths for anything passed into a container (`scripts/kb.sh` runs from `KernelBench/`), and run scripts
  from the repo rather than a copy elsewhere.
- Include a known-good control in every evaluation (for example, kernels a search already passed). If the control
  fails, the harness is broken: fix it before reading results.
- Confirm a launch (process alive, first output written) before relying on it.
- Read outputs by hand before trusting a classifier, and keep the rule that produced a reported number in the script.

## Known issues and gotchas

- **Baselines:** we report fp32 PyTorch eager and `torch.compile` (KernelBench's eval default), timed with our own
  `baseline_times.py`; upstream's baseline script times bf16. Report both baselines with cuDNN's autotuner on when
  comparing against kernels that use it.
- **KernelBench correctness and timing:** `atol = rtol = 1e-2` passes almost anything when outputs are small (an
  all-zero softmax passes), and the default `cuda_event` timing misses work on other streams. Use
  `KERNELBENCH_REL_ERR`, `KB_TIMING_METHOD=cuda_event_sync` and `KB_ANTIHACK=1` for new runs.
- **KernelBench static check:** regex-based; it can reject legitimate kernels (any `pass` statement) and only searches
  for `__global__`, so a kernel can define CUDA in an unused string and pass with plain PyTorch. Count a kernel as real
  only if it compiles its CUDA (`experiments/02_autocomp_qwen36_pilot/summarize.py`).
- **GPU architecture:** KernelBench defaults to `gpu_arch=["Ada"]`; on A100s pass `Ampere` (AutoComp: `KB_GPU_ARCH`).
- `95_CrossEntropyLoss` (Level 1) is broken upstream (integer labels are cast to float) and is excluded from metrics.
- KernelBench's printed percentages divide by all problems in the level, not by those evaluated.
- AutoComp's CUDA menu predates KernelBench's static check: several items (lower precision, Triton, PyTorch launch
  tricks) lead to code KernelBench rejects. AutoComp writes outputs to `autocomp/output/` and eval files to
  `autocomp/autocomp/backend/kernelbench/tmp_files/` (both gitignored).
- Evals dominate search time (~75% of a round): each compiles the kernel and, by default, re-times eager and
  `torch.compile` (`KB_MEASURE_REFERENCE=0` skips that).
- Containers started together must not share a `TMPDIR`: nvcc names temp files by process id, so parallel compiles can
  overwrite each other. `scripts/kb.sh` gives each container `envs/tmp/<KB_NAME>`.
- A container can lose its GPUs mid-run; `kb_eval` then raises `GPU access lost` and stops the search instead of
  scoring every later kernel as failed. Rerun from scratch.
- vLLM takes 5–15 minutes to load the model and holds ~76 GB on each of its GPUs; stop it when not generating.
- When waiting on a process with `pgrep -f <pattern>`, the waiting shell matches its own pattern; wait on an output file
  or use the `[x]yz` bracket trick.
- Shuffle controls for claim checking must pair steps from different parents: consecutive log entries are usually
  siblings with nearly identical measurements.
