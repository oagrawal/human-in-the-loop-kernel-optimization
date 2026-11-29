# AGENTS.md

Context for coding agents working in this repo. Read `README.md` first (goal, status, results).

This is a team project and the direction is open-ended. Teammates may be exploring different angles, so ask the person you're working with what they're focused on before assuming an approach.

## Layout

- `autocomp/`: vendored [ucb-bar/autocomp](https://github.com/ucb-bar/autocomp) @ `a56ce81` (BSD-3). LLM kernel optimizer: optimization menu (`autocomp/autocomp/agents/*/`), beam search (`autocomp/autocomp/search/`), eval backends incl. KernelBench (`autocomp/autocomp/backend/kernelbench/`), trace visualizer (`autocomp/visualizer/`). Its docs: `autocomp/README.md`, `autocomp/PARAMETER_GUIDE.md`. Our changes are marked `LOCAL PATCH` and listed in `experiments/02_autocomp_qwen36_pilot/README.md`; its Python env is `envs/autocomp`.
- `KernelBench/`: vendored [KernelBench](https://github.com/ScalingIntelligence/KernelBench) @ `423217d` (MIT). Commit `e94bb0d` is pristine upstream; the next commit holds all our changes. Every edit is marked `LOCAL PATCH`; keep marking new ones that way.
- `scripts/`: shared infrastructure.
  - `setup_kb_env.sh`: builds `envs/kb` from `KernelBench/uv.lock` (Python 3.10, torch 2.14.1+cu130).
  - `serve_vllm.sh`: serves Qwen3.6-35B-A3B on GPUs 0,1 at `http://127.0.0.1:8000/v1` (pinned vLLM 0.33.0 image). `MAX_MODEL_LEN` sets the context window (exp 01: 65536; AutoComp needs 131072).
  - `kb.sh <gpus> <cmd>`: runs a command from `KernelBench/` inside the pinned CUDA 13.3 container with `envs/kb`.
- `scripts/sol_bound.py --out sol.json --problem L:ID ...`: speed-of-light time per problem (FLOPs and bytes counted on the meta device; the node's peak bandwidth and FP32/TF32/FP16 rates measured on its GPU). Used by `KB_SOL_FILE` and the explainability report.
- `scripts/autocomp_trace.py <run_dir>`: readable trace of one AutoComp run (best kernel's path with each step's claimed technique, latency and diff; every kernel; techniques tried; Mermaid search tree). Stdlib only.
- `scripts/explain_run.py <run_dir> [--sol sol.json]`: one card per kernel change (Claim: the plan's technique and `Prediction:` line; Evidence: latency, multiples of T_SOL, per-kernel GPU-time changes from the saved profiles; Verdict: confirmed / refuted / inconclusive / failed, or impossible when below 0.8 x T_SOL). Run `autocomp_trace.py` first. Plan-prompt side: `AUTOCOMP_HW_FACTS=<sol.json>` (measured peaks, T_SOL) and `AUTOCOMP_PLAN_PREDICTION=1` (`autocomp/autocomp/agents/cuda/hw_facts.py`); `AUTOCOMP_KB_NCU=1` adds Nsight Compute counters (achieved DRAM / SM %, occupancy, tensor-pipe use, cache hits) to the profile feedback and the cards (`kb_ncu.py`). Design: `docs/superpowers/specs/2026-11-22-explainability-design.md`.
- Claims and the checker (experiment 10; `autocomp/autocomp/backend/kernelbench/kb_claims.py`, stdlib only, tests in `scripts/tests/test_kb_claims.py`): a plan's prediction and an explainer's note are JSON claims at three levels (source: what changed; hardware: why, a fixed vocabulary of mechanisms each tied to a Nsight Compute counter; amount: times), each checked deterministically against the parent's and child's measurements (verified / refuted / unverifiable). `AUTOCOMP_CLAIMS=1` puts the template in the plan prompt and checked notes of the lineage in later prompts; `AUTOCOMP_EXPLAINER=none|diff|grounded` adds an explainer call per correct step (from the diff, or the diff + measurements); `AUTOCOMP_CLAIMS_LOG` logs every step. `KBEvalBackend.measure()` returns the structured profile + counters (cached by code). To add a mechanism: one entry in `HARDWARE` (and its counter in `kb_ncu.FIELDS`) or `SOURCE` / `CODE_PATTERNS`, plus a test. `AUTOCOMP_RECORD=control|raw|explainable` (experiment 11) replaces the lineage notes with a shared record of every step tried (`kb_claims.record_entry` / `record_text`); `AUTOCOMP_PROMPT_NCU=0` keeps Nsight Compute counters out of the plan prompt while still measuring them. `AUTOCOMP_RECORD=attributed` (experiment 12) explains each step by time instead: per-kernel time changes, what limits the slowest kernel (DRAM / SM % of peak), and each checked hardware claim with its kernel's time (experiment 11's "moved" list steered the agent to bank conflicts, ~2% of the time). Experiment 10's tables come from `experiments/10_verified_notes/analyze.py`; its amount check (`AMOUNT_TOL`, ±25%) is known to be too loose (see that README).
- **The point of experiment 11 (2026-11-27):** test whether explainability helps the *agent*, not just the human. Three arms, same shared record of every step tried (all branches, failures included); only the record's content differs: control (what was tried, time, correct/failed), raw (+ before/after values of the checker's NCU counters, uninterpreted), explainable (+ the same counters as checked explanations: prediction ✓/✗, what moved). NCU counters are kept out of the planner's prompt otherwise, so the "why" reaches it only through the record. If explainable beats raw and control, explanations help humans *and* agents, as a special case of KernelPro's finding (arXiv 2606.26453: interpreted profiler feedback beats raw counters), with information matched between arms and the explanation checked against the agent's own claims.
- First-principles walkthrough of the search, cheat checks, speed of light, Nsight Compute and the explainability pieces: `docs/explainers/autocomp_search_and_explainability.md`.
- `tacc/`: the same infrastructure for TACC Lonestar6 (Apptainer + Slurm, 3x A100 40GB per node): `setup.sh`, `check.sh`, `serve_vllm.sh`, `submit.sh`. `scripts/kb.sh` hands off to `tacc/kb.sh` when `$TACC_SYSTEM` is set. See `tacc/README.md`.
- `experiments/NN_name/`: one folder per experiment: `README.md` (question, exact settings, results), `run.sh` (reproduces it end to end), `results/` (committed outputs). Raw outputs of a rerun go to `runs/` (gitignored).
- **Separate TACC ablation branches (not merged to `main`; read without switching branches via `git fetch origin && git show origin/<branch>:<path>`):** note that `origin/ablations-other-harnesses` uses `experiments/11_harness_comparison/` independently of `main`'s `experiments/11_explainable_record/`:
  - `origin/ablations-other-harnesses` (cross-harness & published paper comparisons): `experiments/11_harness_comparison/{README.md,results/summary.md}` and `docs/ablations_11_12_13_analysis.md` (full P1–P3 write-up + Q&A)
  - `origin/ablations-other-models` (`claude-haiku-5-5` vs `gemini-3.1-flash-lite` vs `gpt-6-luna`): `experiments/12_other_models/{README.md,RESULTS_EXPLAINED.md,results/summary.md}`
  - `origin/ablations-hardware` (hardware-feedback ladder + `$0` causal step-undo on `L2 #25`): `experiments/13_hardware_ablation/{README.md,RESULTS_EXPLAINED.md,results/summary.md}`

## Our KernelBench changes (all `LOCAL PATCH`)

1. `generate_samples.py`: upstream crash on an undefined `problem_number`.
2. `eval_from_generations.py`: `eval.py` returns `None` for compile errors it misreads as file-lock races, which crashed the whole eval. Now skipped once (retried on the next run), then recorded as a compile failure. Run eval twice.
3. `benchmark_eval_analysis.py`: skips problems without a baseline instead of crashing.
4. `utils.py`: LiteLLM request timeout from `KERNELBENCH_LLM_TIMEOUT` (default 1800 s). LiteLLM silently defaults to 600 s.
5. `utils.py`, `generate_samples.py`: if `KERNELBENCH_GEN_LOG=<file.jsonl>`, one record per LLM request: problem/sample, thinking chain, answer, token counts, finish_reason, seconds, sampling settings. Always set it for new runs.
6. `src/kernelbench/eval.py`: the correctness check compares outputs in slices (same result as `torch.allclose`) and frees the previous trial's tensors first. Unpatched, L1 #23 Softmax (6.4 GB tensors) ran out of memory on a 40GB A100 for the PyTorch reference itself.
7. `KB_ANTIHACK=1` (experiment 06; `src/kernelbench/antihack.py`, `eval.py`, `timing.py`, `kernel_static_checker.py`, `scripts/run_and_check.py`): stricter static rules, fresh inputs on every timed call with one randomly placed checked call, timer / thread integrity, no tensor-subclass outputs, scaled-input variants, and a speed-of-light floor (`KB_SOL_FILE`, `KB_SOL_MARGIN`). Rejections show up as `metadata['hack']` and are reported as `hack: <label>`. See `experiments/06_antihack_checks/README.md`.

## Conventions

- **Reproducible experiments.** Every experiment's README states its limits (tokens, timeouts, sampling, hardware) and `run.sh` reproduces it. Change a setting, start a new experiment folder.
- **Fair reruns only.** Rerun a failure only if our harness caused it and the rerun equals having used the new setting everywhere (raising a timeout or token cap: fine; resampling a model failure or changing sampling for some problems: not fine).
- **Never commit** model weights (`.hf_cache/`), Python envs (`envs/`), build caches, raw run outputs (`runs/`), or API keys.
- **Commit results** that support a claim: generated kernels, prompts, `eval_results.json`, baselines, generation log, summary.
- Keep vendored code changes minimal and marked `LOCAL PATCH`; keep `autocomp/LICENSE` and `KernelBench/LICENSE`.
- **Speed-of-light file per GPU type.** Runs using the speed-of-light floor (`KB_SOL_FILE`, `AUTOCOMP_HW_FACTS`; `scripts/sol_bound.py`) need a `sol.json` measured on that machine's GPU type: once per GPU type (all of mew2's A100 80GB share one; TACC's A100 40GB has its own), and again when adding problems. It measures the GPU's peak bandwidth and math rates, so **run it on an idle GPU**: a busy GPU gives low peaks, a too-high floor, and real kernels wrongly flagged "impossible".
- **Research ideas** go in `docs/research_ideas.md` (idea + where it came from).

## Before launching a run (each item is a mistake we made, 2026-11-28/29)

- **Dry run, then one real item, then fan out.** Read what the dry run prints (the blocks, the prompts, the sizes);
  run one job end to end before starting all of them.
- **Never type a measured value.** Sizes, times and constants come from code or files (`scripts/tensor_sizes.py`,
  the SOL file), not from a command line (a hand-typed input size was 16x too small).
- **Paths into a container are absolute** (`scripts/kb.sh` runs from `KernelBench/`; a relative `--out` made every
  kernel look empty). Run scripts from the repo, not a copy in `/tmp` (their repo-relative paths break).
- **A known-good control in every evaluation**, e.g. the base kernels a search already passed. If the control fails,
  the harness is broken: stop and fix it, do not read the results (`code_test.py summary` refuses to). This caught a
  shared-TMPDIR compile collision and the relative path.
- **Confirm a launch before reporting it:** the `git pull` on mew2 succeeded (an untracked file once blocked it, so
  nothing ran), the process is alive, and its first output exists.
- **Stop and relaunch in separate commands** (a `pkill -f` pattern also matches the shell running the relaunch).
- **Read outputs by hand before trusting a classifier**, and keep the rule that produced a reported number in the
  script, saying if it was changed after reading outputs.

## Gotchas (our server: 4x A100 80GB, shared)

- KernelBench numbers depend on the baseline: we report **fp32** PyTorch eager and `torch.compile` (KernelBench's eval default). Its upstream baseline script times bf16, so we use our own `baseline_times.py`.
- `95_CrossEntropyLoss` (level 1) is broken upstream: KernelBench casts every input, including integer labels, to float. It is excluded from metrics.
- KernelBench's static "anti-cheating" check is regex-based (e.g. rejects any `pass` statement) and can reject legitimate kernels.
- KernelBench's printed percentages divide by all problems in the level, not by those evaluated.
- vLLM takes 5-15 min to load the model. Stop it (`docker stop qwen36-vllm`) when not generating: it holds ~76 GB on each of GPUs 0,1.
- Eval is the slow step (compile + 100 timed runs per kernel). It runs one kernel per GPU; give it every free GPU.
- Keep everything (envs, caches, weights) under the repo on `/nfs`, which is shared by mew0-3. Docker images live on each machine's root disk (mew3's is full) and others may prune them; the scripts pin image digests, so a re-pull gives the same image. Host `nvcc` is too old; compile inside the container (`scripts/kb.sh`).
- KernelBench's static check only searches for `__global__`: a kernel can define CUDA in a string, never compile it, and pass with plain PyTorch. Count a kernel as real only if it compiles its CUDA (`experiments/02_autocomp_qwen36_pilot/summarize.py` does this).
- KernelBench scripts default to `gpu_arch=["Ada"]` (L40S). On A100s that gives "no kernel image is available for execution on the device". Always pass the right arch (experiment 01: `Ampere`; AutoComp: `KB_GPU_ARCH`, default `Ampere`).
- KernelBench's correctness check (`atol = rtol = 1e-2`) passes almost anything when outputs are small (an all-zero L1 #23 softmax passes), and its default `cuda_event` timing misses work on other streams. Experiment 04 adds opt-in fixes: `KERNELBENCH_REL_ERR` (relative L2 error bound) and `KB_TIMING_METHOD=cuda_event_sync`. Use them for new runs, together with `KB_ANTIHACK=1` (experiment 06).
- AutoComp evals are the slow step (~75% of a round): every eval compiles the kernel and, by default, re-times PyTorch eager and `torch.compile` (`KB_MEASURE_REFERENCE=0` skips that). L1 #23's 6.4 GB input is generated on the CPU ~8 times per eval (~3 min per kernel).
- AutoComp's CUDA menu predates that static check: many items (lower precision, Triton, PyTorch launch tricks) lead to code KernelBench rejects. AutoComp writes outputs to `autocomp/output/` and eval files to `autocomp/autocomp/backend/kernelbench/tmp_files/` (both gitignored); copy what you keep into the experiment's `results/`.
- A Docker container on mew2 can lose its GPUs mid-run (experiment 10's first `none` run: "No CUDA GPUs are available" from round 3 on; likely a host-side daemon reload). `kb_eval` now raises `GPU access lost` and stops the search instead of scoring every later kernel as failed; experiment 10's `run.sh` moves such a run to `*_gpu_lost/`. Rerun the mode from scratch.
- When waiting on a run with `pgrep -f <pattern>`, the waiting shell's own command line matches the pattern and the wait never ends. Wait on an output file, or use the `[x]yz` bracket trick.
- Containers started together must not share a TMPDIR: nvcc names temp files by process id and fresh containers reuse the same ids, so parallel compiles overwrite each other (garbage compile errors that point at another kernel's source; experiment 13's coding test). `scripts/kb.sh` now gives each container `envs/tmp/<KB_NAME>`; `tacc/kb.sh` still shares one.
- Shuffle controls for claim checking must pair steps from different parents: consecutive log entries are usually siblings of one parent with nearly identical measurements (experiment 10).
