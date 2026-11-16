# Experiment 02: AutoComp + Qwen3.6 pilot on 3 KernelBench problems

**Question:** Does AutoComp's search work with our local model under experiment 01's settings, how big do its prompts and outputs get, and how do its kernels fail?

**Status:** pilot done (2026-11-15), **but its results are invalid**: AutoComp called KernelBench's eval without a GPU architecture, so kernels were compiled for KernelBench's default (`Ada`, L40S) and couldn't run on our A100s ("no kernel image is available for execution on the device"). Only kernels whose own flags said `-arch=sm_80` ran: all 14 "correct" L1 kernels. Experiment 01 passed `Ampere` and is unaffected. Fixed in `kb_eval.py` (`KB_GPU_ARCH`, default `Ampere`); re-evaluating 4 affected kernels with it made all 4 correct. Rerun pending, with KernelBench's prompt (`AUTOCOMP_KB_PROMPT=1`, the version closest to experiment 01).

## Setup

AutoComp (`autocomp/`) runs its own beam search (`python -m autocomp.search.run_search <level> <id>`). Each round, for each kept kernel, the model writes plans ("apply menu item X") and then code for each plan; KernelBench's `run_and_check.py` checks and times every candidate; the fastest correct ones are kept.

| Setting | Value |
|---|---|
| Problems | L1 #23 Softmax, L2 #45 Gemm+Sigmoid+LogSumExp, L3 #30 SwinTransformerV2 |
| Search | 4 rounds (2 translate-to-CUDA + 2 optimize), keep 2 kernels, 4 plans each, 1 code per plan (AutoComp defaults: 8 rounds, keep 4, 8 plans) |
| Menu | AutoComp's default CUDA menu (`autocomp/autocomp/agents/cuda/cuda_agent.py`), 25% of items shown per plan (AutoComp default) |
| Sampling, output cap, timeout | as experiment 01: temperature 0.6, top_p 1.0, top_k 50, 60,000 output tokens, 30 min |
| Context window | **131,072** (experiment 01: 65,536). AutoComp's code prompts reach ~28K tokens; at 65,536 vLLM would silently cut their output budget below 60K |
| Eval | as experiment 01: fp32, 5 correctness checks, 100 timed runs, KernelBench static check. Limit 600 s per call (it also times eager and `torch.compile`) |
| Starting code | the PyTorch reference (AutoComp's design); the static check is skipped for it only |
| Hardware | A100 80GB PCIe; vLLM on GPUs 0,1; one search per eval GPU |

## Results

Every generated kernel, by outcome ([`results/translate/summary.md`](results/translate/summary.md), from `summarize.py`):

| Problem | Kernels | No CUDA kernel (static check) | Other static check (`pass`) | Build failed | Wrong / runtime error | Correct, but CUDA never compiled | **Correct, real CUDA** | Best real kernel | One-shot (exp 01) | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 #23 | 28 | 3 | 0 | 5 | 6 | 0 | **14** | 13.1 ms: **1.22x** eager, 0.93x `torch.compile` | wrong output | 84 min |
| L2 #45 | 16 | 5 | 6 | 3 | 2 | 0 | 0 | none | correct, 0.01x | 18 min |
| L3 #30 | 20 | 10 | 0 | 8 | 1 | 1 | 0 | none | build failed | 28 min |

**Tokens:** 128 LLM calls. Largest prompt 27.8K (an L3 code prompt); 2 calls (L1) hit the 60K output cap; largest prompt+output 63.4K. 131K context is plenty.

## Failure modes (what to fix next)

1. **The menu leads to PyTorch-only code.** KernelBench's prompt says "write custom CUDA operators" and shows a worked `load_inline` example. AutoComp's prompt says "apply one menu item", and many items can be done in plain PyTorch (lower precision, reduce launch overhead, Triton). The model follows the plan, and the static check rejects the result (18 of 64 kernels). AutoComp's published KernelBench runs used KernelBench v0, before it had this check.
2. **KernelBench's static check has a loophole.** It only searches for `__global__`. One L3 kernel defined a CUDA kernel in a string, never compiled it, and ran pure PyTorch ("1.10x"). `summarize.py` counts such kernels separately. Experiment 01's 68 correct kernels all compile their CUDA.
3. **KernelBench rejects any `pass` statement** (6 L2 kernels). It's a regex rule; one-shot faced the same rule, so we leave it.
4. **Translating whole models is hard.** L3 translate attempts were real CUDA but mostly failed to build.
5. **It's slow.** Rounds are sequential; evals run one at a time, and each eval re-times eager and `torch.compile`. L1 Softmax (a 6 GB tensor) spent 62 of 84 min in eval. All 250 problems at this tiny search size would take ~100 GPU-hours.

## How this pilot actually ran

Three tries; only the last is in `results/translate/`:
1. **No translate phase** (AutoComp's `run_search.py` default). Token logs only are kept in `results/no_translate/`: a temp-folder name collision between parallel runs mixed up some eval files, so its eval results are not kept. Nearly every kernel failed the static check.
2. **Translate phase on.** L3 #30 finished (kept). L1 and L2 crashed: AutoComp's optional translation scoring is not implemented for the CUDA agent.
3. **Translation scoring off** (`AUTOCOMP_TRANSLATE_SCORE=0`), L1 and L2 rerun (kept). L3 never reached the scoring step, so its run is equivalent.

## AutoComp changes (all `LOCAL PATCH`)

- `common/llm_utils.py`: vLLM requests use `AUTOCOMP_TEMPERATURE/TOP_P/TOP_K/MAX_TOKENS/LLM_TIMEOUT` (AutoComp hardcodes temperature 1.0 and sends no output cap); `AUTOCOMP_GEN_LOG` writes one JSONL record per call (prompt, thinking, answer, tokens, finish reason).
- `backend/kernelbench/kb_eval.py`: uses our `KernelBench/`, `KB_PYTHON`, `KB_EVAL_TIMEOUT`, `KB_BUILD_DIR`; compiles for `KB_GPU_ARCH` (default `Ampere`); keeps stderr; skips the static check for the starting code; unique temp folders.
- `agents/cuda/cuda_agent.py` (`AUTOCOMP_KB_PROMPT=1`): the code prompt starts with KernelBench's one-shot instructions and worked example (`prompts/kernelbench_preamble.txt`); the Triton menu item is dropped (KernelBench's static check rejects Triton for the CUDA backend).
- `search/run_search.py`: our target, model and hardware; problem from the command line; search size, translate rounds and translation scoring from env; `AUTOCOMP_OUTPUT_DIR` sets the output folder (added for experiment 03: the default name depends only on the settings, so two runs of the same search would share one folder).
- `backend/kernelbench/kb_eval.py`: `AUTOCOMP_EVAL_DIR` sets where eval files go (default `tmp_files/`; added for experiment 03).

## Files

```
run.sh            launches searches:  run.sh <gpu> <level> <id> [...]   (outputs in runs/, gitignored)
summarize.py      outcome table from a results dir
results/translate/L<level>_<id>/
  search.log          AutoComp's log
  generations.jsonl   every LLM call: prompt, thinking, answer, token counts
  autocomp_output/    AutoComp's own output: plans, code and results per round, metrics
  eval_outputs/       every evaluated file and KernelBench's output (with the error, if any)
results/no_translate/ try 1: search.log + generations.jsonl only
```

## Reproduce

```bash
export UV_PYTHON_INSTALL_DIR=$PWD/envs/uv_python UV_CACHE_DIR=$PWD/envs/uv_cache   # once: AutoComp env (after scripts/setup_kb_env.sh)
envs/bin/uv venv --python 3.10 envs/autocomp && VIRTUAL_ENV=$PWD/envs/autocomp envs/bin/uv pip install -e autocomp
MAX_MODEL_LEN=131072 scripts/serve_vllm.sh     # wait until: curl -sf http://127.0.0.1:8000/v1/models
experiments/02_autocomp_qwen36_pilot/run.sh 2 1 23  3 2 45
```
