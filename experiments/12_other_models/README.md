# 12: Closed-Source Model Comparison at GPT-6 Luna's Cost Tier

**Question.** How do cost-matched closed-source models from Anthropic and Google compare to OpenAI's `gpt-6-luna` on the exact same TACC A100 40GB search, anti-hack, and explainability pipeline (`experiments/08` & `09`)?

**Branch:** `ablations-other-models` (TACC allocation `ASC26098` in `tacc/env.sh`).

## Models (Matched to `gpt-6-luna` Pricing)

| Key | Provider & Model | Input / Cached / Output per 1M tokens | Thinking / Effort Setting | Key Env File |
|---|---|---|---|---|
| baseline (`08`/`09`) | `openai::gpt-6-luna` | `$0.10 / $0.01 / $0.50` | `AUTOCOMP_REASONING_EFFORT=high` | `~/.openai_env` |
| `haiku` | `anthropic::claude-haiku-5-5` | **`$0.10 / $0.01 / $0.50`** | `AUTOCOMP_ANTHROPIC_EFFORT=high` | `~/.anthropic_env` |
| `gemini` | `gcp::gemini-3.1-flash-lite` | **`$0.25 / $0.025 / $1.50`** | `AUTOCOMP_GEMINI_THINKING_LEVEL=high` | `~/.gemini_env` |
| `gemini35` *(opt-in)* | `gcp::gemini-3.5-flash-lite` | `$0.30 / $0.03 / $2.50` | `AUTOCOMP_GEMINI_THINKING_LEVEL=high` | `~/.gemini_env` |

## Infrastructure Changes (`LOCAL PATCH`)
- `scripts/kb.sh` and `tacc/kb.sh`: forward `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, and `GEMINI_API_KEY` into the containers (by name / `APPTAINERENV_*`, never on the command line).
- `autocomp/autocomp/common/llm_utils.py`:
  - `GEMINI_API_KEY` fallback for `GOOGLE_API_KEY`; `AUTOCOMP_LLM_TIMEOUT` honored by Anthropic & Gemini clients.
  - `_apply_anthropic_env_overrides` / `_log_anthropic_call` and `_apply_gemini_env_overrides` / `_log_gemini_call`: write the same `generations.jsonl` schema (with `cost_usd` and reasoning/thought traces) so the `BUDGET_USD` guard works identically across providers.
  - `_normalize_gemini_response` skips `part.thought == True` blocks so Gemini thought summaries never mix into generated plans or code.

## Problems (Apples-to-Apples vs. Experiments 08 & 09)
- GPU 0: `L2 #25` (`Conv2d + Min + Tanh + Tanh`) — Luna baseline: `2.6x` eager, `$0.53` (`exp 08`).
- GPU 1: `L2 #26` (`ConvTranspose3d + Add + HardSwish`) — Luna baseline: `2.55x` eager, `$0.63` (`exp 09`).
- GPU 2: `L1 #88` (`MinGPTNewGelu`) — Luna baseline: `8.8x` eager (`1.03x T_SOL`), `$0.49` (`exp 09`).
- Speed-of-light file: reuses `experiments/09_luna_more_problems/results/sol.json` (already measured on TACC A100 40GB).

## API Key Setup & Running on TACC

Create `~/.anthropic_env` and/or `~/.gemini_env` on a TACC login node (`chmod 600`, never in the repo):
```bash
# ~/.anthropic_env
export ANTHROPIC_API_KEY="sk-ant-..."

# ~/.gemini_env
export GOOGLE_API_KEY="AIza..."
```

Run a fast smoke test (`idev`) or full batch job (`gpu-a100`, `NO_VLLM=1`):
```bash
# Smoke test (L2 #25 only, 3 rounds, beam 2, ~$0.10):
idev -p gpu-a100-dev -N 1 -n 1 -t 01:00:00 -A ASC26098
OUT=$PWD/experiments/12_other_models/runs_smoke SMOKE=1 experiments/12_other_models/run.sh haiku
exit

# Full batch job (login node):
NO_VLLM=1 TIME=6:00:00 NAME=exp12_haiku tacc/submit.sh experiments/12_other_models/run.sh haiku
NO_VLLM=1 TIME=6:00:00 NAME=exp12_gemini tacc/submit.sh experiments/12_other_models/run.sh gemini
NO_VLLM=1 TIME=6:00:00 NAME=exp12_gem35 tacc/submit.sh experiments/12_other_models/run.sh gemini35
# or run both sequentially in one job:
NO_VLLM=1 TIME=10:00:00 NAME=exp12_both tacc/submit.sh experiments/12_other_models/run.sh haiku gemini
```

## Results (TACC A100-PCIE-40GB, `KB_ANTIHACK=1`)

**Status:** done (`exp12_haiku` job `3618785`, `3 h 36 m 56 s`, `$2.95`; `exp12_gemini` job `3618786`, `52 m 40 s`, budget-stopped at `$3.013`; summary table in [`results/summary.md`](results/summary.md), full Q&A and analysis in [`RESULTS_EXPLAINED.md`](RESULTS_EXPLAINED.md)). **0 runtime anti-hack triggers** across all `437` generated kernels.

- **`claude-haiku-5-5` beat `gpt-6-luna` on both Level 2 problems** for `$2.95` total (`L1 #88`: `$0.48`, `L2 #25`: `$1.25`, `L2 #26`: `$1.22`):
  - `L2 #25`: **`7.25 ms` (`2.89x` eager, `1.34x` `torch.compile`)** vs Luna's `7.83 ms` (`2.64x` / `1.24x`) — via a custom fused `nchw_to_nhwc_pad_kernel` (`Cpad = roundup(Cin, 4)`) + `channels_last` TF32 cuDNN + `float4` post-conv reduction.
  - `L2 #26`: **`4.37 ms` (`2.57x` eager, `1.34x` `torch.compile`)** vs Luna's `4.42 ms` (`2.55x` / `1.33x`).
  - `L1 #88`: **`0.41 ms` (`8.59x` eager, `95% T_SOL`)** vs Luna's `0.40 ms` (`8.82x`, `97% T_SOL`).
  - Extra total calls (`285–318` vs Luna's `224–232`) came from `53–86` retried HTTP 429 rate-limit responses (`80,000` output tokens/min org cap); `229–232` calls succeeded per problem.
- **`gemini-3.1-flash-lite` matched `gpt-6-luna` speedups by Round 2 despite early `$3` budget stop (`$3.013`, `52 m`):**
  - `85–87%` of completion tokens were internal thinking tokens (`573,944` on `L1 #88`, `438,692` on `L2 #25`, `628,107` on `L2 #26`) billed at `$1.50/1M` output (3x Luna/Haiku), hitting the `$3` cap after Round 2 (`2 translate + 0 optimize`).
  - Even with only 12–20 kernels per problem, it reached **`8.85x` eager** on `L1 #88`, **`2.65x` eager** (`7.92 ms`) on `L2 #25`, and **`40%–100%` prediction confirmation**.
