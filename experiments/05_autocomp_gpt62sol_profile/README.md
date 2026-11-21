# Experiment 05: AutoComp with GPT-6.2 Sol and per-op profiles (L2 #25)

**Question:** Experiment 04's search stalled at the one-shot kernels' speed. Its traces point to two causes: the agent sees only total latency (not that the convolution is 76-91% of the time), and no menu item covers memory layout (the fix `torch.compile` finds). Do per-op GPU profiles and a layout item fix that, and does a stronger model (GPT-6.2 Sol vs Qwen3.6-35B) add on top?

**Status (2026-11-21):** running (L2 #25).

## Setup

Same as [experiment 04](../04_autocomp_strict_checks/) (problems, search size, checks) except where bold.

| Setting | Value |
|---|---|
| Problems | **L2 #25 Conv2d+Min+Tanh+Tanh only** (budget; the clearer test: the convolution is 91% of eager time). #26 later if budget allows |
| Search | 2 translate + 6 optimize rounds, beam 4, 4 plans per kernel, 1 code per plan |
| Model | **GPT-6.2 Sol (OpenAI API), reasoning effort high** (Artificial Analysis Intelligence Index 55 at high, 57 at max; high to fit the budget; Qwen3.6-35B-A3B is unscored, Qwen3.8 27B scores 20). No temperature / top_p / top_k (not accepted by OpenAI reasoning models). 60,000 output tokens (incl. reasoning), 30 min per request |
| Menu | **`AUTOCOMP_MENU_V3=1`**: experiment 04's (no Triton, no lower-precision items, + "reduce passes over global memory") **+ "Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions ...), keeping the custom CUDA kernels ..."**, and **a rule: the code must define and call a custom CUDA kernel** (experiment 04's one `channels_last` plan was PyTorch-only and was rejected by KernelBench's static check) |
| Feedback | **`AUTOCOMP_KB_PROFILE=1`, `AUTOCOMP_HW_FEEDBACK=1`: every kernel kept in the beam is profiled (`kb_profile.py`: torch.profiler, 3 calls); the plan prompt shows, under its latency, the top GPU kernels and PyTorch operators by GPU time.** Also: the prompt now says "ms" (upstream said "seconds") |
| Checks | relative L2 error ≤ 1e-3, `cuda_event_sync` timing, KernelBench static check; PyTorch timed once at the end (`final_check.txt`) |
| Eval | **4 GPUs, a round's kernels evaluated in parallel, one per GPU (`KB_EVAL_GPUS`)** (no vLLM) |
| Budget | **`BUDGET_USD=20`: `run.sh` sums the logged cost of every call each minute and stops all searches above it** (`runs/spend.txt`). Prices: $2.00 input, $0.10 cached input, $10.00 output per 1M tokens (OpenAI standard tier, 2026-11-21) |

Example of the feedback the agent sees (experiment 04's best #25 kernel):

```
The latency of this code was 19.1 ms.
Profile of this code (torch.profiler, GPU time per forward call, total 18.22 ms):
GPU kernels: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, false, false, true>(...) 13.93 ms (76%); void at::native::elementwise_kernel<...CUDAFunctor_add<... 2.85 ms (16%); fused_min_tanh_kernel(...) 1.44 ms (8%)
PyTorch operators (self GPU time): aten::cudnn_convolution 13.93 ms (76%); aten::add_ 2.85 ms (16%)
```

(It also shows what experiment 04's agent missed: cuDNN picked a non-Tensor-Core algorithm, and the convolution's bias add runs as a separate 2.85 ms kernel. For #26 it shows cuDNN's internal `nhwcToNchw` layout conversion, 1.28 ms.)

Two settings change at once (model; feedback + menu), so this run alone can't say which helped. Planned follow-up: the same feedback + menu with local Qwen (free), to separate them.

## Logs (for answering questions later)

Per problem in `results/L2_<id>/`:

| File | One record per | Contents |
|---|---|---|
| `generations.jsonl` | LLM call | prompt, OpenAI's **reasoning summary** (`reasoning`; the raw chain is not returned), answer, input / cached / output / reasoning tokens, `cost_usd`, `finish_reason` (`stop` or `incomplete:<reason>`), seconds, `response_id`, settings |
| `eval_log.jsonl` | eval or profile | round's eval folder, file, GPU, seconds, outcome (correct / wrong / relative error / build failed / static check / crashed), latency, relative error, error excerpt; profiles: the exact feedback text |
| `eval_outputs/kb_eval_*/` | eval | each evaluated file and KernelBench's full output |
| `eval_outputs/profile_*/` | profile | profiled file, full profile (`profile_N.json`: every kernel and operator), log |
| `autocomp_output/` | round | plans and code, beam and scores, per-round metrics |
| `trace/` | run | readable trace (`scripts/autocomp_trace.py`) |
| `search.log`, `final_check.txt` | run | AutoComp's log; best kernel re-checked with PyTorch timed |

## Our changes (all `LOCAL PATCH`, off unless the env var is set)

- AutoComp `common/llm_utils.py`: `gpt-6*` treated as a reasoning model; OpenAI Responses calls get `max_output_tokens` / timeout from env (`AUTOCOMP_MAX_TOKENS`, `AUTOCOMP_LLM_TIMEOUT`), `AUTOCOMP_REASONING_EFFORT`, `AUTOCOMP_REASONING_SUMMARY`; every call logged to `AUTOCOMP_GEN_LOG` with cost (`AUTOCOMP_PRICE_*`). Upstream sent `max_tokens`, which the Responses API calls `max_output_tokens`.
- AutoComp `search/run_search.py`: `AUTOCOMP_MODELS`, `AUTOCOMP_HW_FEEDBACK` from env.
- AutoComp `search/search.py`: `AUTOCOMP_SKIP_EMPTY_PLANS` also drops plans that are AutoComp's failed-call placeholder ("Error: max retries reached"), which upstream sends to the code step as a plan.
- AutoComp `backend/kernelbench/kb_eval.py`: `KB_EVAL_GPUS` (parallel eval), `AUTOCOMP_EVAL_LOG`, `get_hw_feedback()` via new `kb_profile.py` (`AUTOCOMP_KB_PROFILE`), custom-CUDA rule (`AUTOCOMP_MENU_V3`).
- AutoComp `agents/cuda/cuda_agent.py`: `AUTOCOMP_MENU_V3`; profile + "ms" in the plan prompt (`AUTOCOMP_KB_PROFILE`).
- `scripts/kb.sh`: forwards `OPENAI_API_KEY` by name (`docker -e NAME`: the value never appears in a command line). `tacc/kb.sh`: passes it as `APPTAINERENV_OPENAI_API_KEY` (its other variables go on the command line, visible in `ps`).

## Reproduce

```bash
# once: ~/.openai_env with `export OPENAI_API_KEY=...`, chmod 600 (never in the repo)
experiments/05_autocomp_gpt62sol_profile/run.sh 0,1,2,3 2 25
rsync -a --exclude 'build*' experiments/05_autocomp_gpt62sol_profile/runs/L2_25 experiments/05_autocomp_gpt62sol_profile/results/
```
