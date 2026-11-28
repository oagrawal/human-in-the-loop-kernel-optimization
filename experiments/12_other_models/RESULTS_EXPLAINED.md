# Experiment 12 (P2) Results Explained: Closed-Source Model Comparison

**Branch:** `ablations-other-models` ([`experiments/12_other_models/`](README.md))  
**Hardware & Harness:** TACC Lonestar6 (`NVIDIA A100-PCIE-40GB`), 8-round AutoComp search (`2 translate + 6 optimize`, beam `4` × `4` plans = up to `116` kernels/problem), `KB_ANTIHACK=1`, `KERNELBENCH_REL_ERR=1e-3`, `KB_TIMING_METHOD=cuda_event_sync`, `KB_SOL_MARGIN=0.8`, `AUTOCOMP_PLAN_PREDICTION=1`, `KB_PROFILE=1`, `HW_FACTS`, `KB_NCU=1`.  
**Summary Table:** [`results/summary.md`](results/summary.md)

---

## 1. Side-by-Side Results (`gpt-6-luna` vs. `claude-haiku-5-5` vs. `gemini-3.1-flash-lite`)

| Model | Pricing (`In / Cached / Out` per 1M) | Problem | Best Kernel | vs Eager | vs `torch.compile` | % `T_SOL` | Correct Kernels | Predictions Confirmed | OK / Total Calls | Cost |
|---|---|---|---|---:|---:|---:|---|---|---|---:|
| `gpt-6-luna` *(exp 08/09)* | `$0.10 / $0.01 / $0.50` | L1 #88 | 0.40 ms | 8.82x | 1.15x | 97% | 90/116 | 10/90 (11%) | 232 / 232 | `$0.49` |
| `gpt-6-luna` *(exp 08/09)* | `$0.10 / $0.01 / $0.50` | L2 #25 | 7.83 ms | 2.64x | 1.24x | 8% | 70/112 | 11/70 (16%) | 224 / 224 | `$0.53` |
| `gpt-6-luna` *(exp 08/09)* | `$0.10 / $0.01 / $0.50` | L2 #26 | 4.42 ms | 2.55x | 1.33x | 36% | 98/116 | 22/98 (22%) | 232 / 232 | `$0.63` |
| `claude-haiku-5-5` | `$0.10 / $0.01 / $0.50` | L1 #88 | 0.41 ms | 8.59x | 1.10x | 95% | 109/116 | 4/109 (4%) | 232 / 318 *(86 errs)* | `$0.48` |
| `claude-haiku-5-5` | `$0.10 / $0.01 / $0.50` | L2 #25 | **7.25 ms** | **2.89x** | **1.34x** | 8% | 66/116 | 11/66 (17%) | 232 / 285 *(53 errs)* | `$1.25` |
| `claude-haiku-5-5` | `$0.10 / $0.01 / $0.50` | L2 #26 | **4.37 ms** | **2.57x** | **1.34x** | 37% | 67/113 | 19/67 (28%) | 229 / 287 *(58 errs)* | `$1.22` |
| `gemini-3.1-flash-lite` *(Round 2 stop)* | `$0.25 / $0.025 / $1.50` | L1 #88 | 0.40 ms | 8.85x | 1.12x | 97% | 20/20 | 8/20 (40%) | 72 / 72 | `$1.05` |
| `gemini-3.1-flash-lite` *(Round 2 stop)* | `$0.25 / $0.025 / $1.50` | L2 #25 | 7.92 ms | 2.65x | 1.24x | 8% | 3/12 | 3/3 (100%) | 48 / 48 | `$0.81` |
| `gemini-3.1-flash-lite` *(Round 2 stop)* | `$0.25 / $0.025 / $1.50` | L2 #26 | 5.92 ms | 1.90x | 0.99x | 27% | 10/20 | 8/10 (80%) | 72 / 72 | `$1.16` |

*(Flagship comparison from Experiment 05: `gpt-6.2-sol` reached `2.89 ms` / `7.16x` eager / `3.32x` `torch.compile` on `L2 #25` for **`$19.61`**.)*

---

## 2. Are These Results Noteworthy?

**Yes — for three concrete reasons:**

1. **Strong CUDA kernel optimization at the ~`$1` tier generalizes beyond OpenAI:**
   Anthropic's `claude-haiku-5-5` matched `gpt-6-luna` on `L1 #88` (`95%` vs `97%` of `T_SOL`) and **beat `gpt-6-luna` on both Level 2 problems** (`7.25 ms` vs `7.83 ms` on `L2 #25`, `4.37 ms` vs `4.42 ms` on `L2 #26`, hitting `1.34x` over `torch.compile` on both).
2. **Reasoning/thinking tokens can quietly break "budget" pricing:**
   Despite "flash-lite" branding (`$0.25/$1.50` per 1M tokens), `gemini-3.1-flash-lite` at `thinking_level=high` emitted **`85–87%` internal thinking tokens** (`573,944` on `L1 #88`, `438,692` on `L2 #25`, `628,107` on `L2 #26`), spending `$3.01` inside 2 rounds. Token verbosity and thinking-token ratios dominate real search cost more than headline rate cards—even Haiku cost ~2.3x Luna on L2 (`$1.25` vs `$0.53`) despite identical per-token rates because it emitted `~2.17M` completion tokens per L2 run.
3. **Explainability (prediction accuracy) diverges sharply from raw throughput:**
   `gemini-3.1-flash-lite` achieved **40% / 100% / 80%** prediction confirmation during its 2 translate rounds, much higher than Haiku (`4%–28%`) or Luna (`11%–22%`), showing that extra thinking tokens improved per-step hardware hypothesis accuracy even when it blew past the dollar budget.

---

## 3. Detailed Breakdown of Key Findings

### How `claude-haiku-5-5` beat `gpt-6-luna` on `L2 #25`
Rather than relying only on `x.contiguous(memory_format=torch.channels_last)` like Luna, Haiku wrote a shared-memory `nchw_to_nhwc_pad_kernel` in [`results/haiku/L2_25/trace/best_kernel.py`](results/haiku/L2_25/trace/best_kernel.py) that transposes NCHW->NHWC while zero-padding `Cin` up to a multiple of 4 (`Cpad = roundup(Cin, 4)`), letting TF32 cuDNN run with aligned channels alongside a `float4`-vectorized bias+min+tanh+tanh reduction (`7.25 ms`, `2.89x` eager, `1.34x` `torch.compile`).

Why Haiku took longer (`175–203 min`) and made `285–318` calls:
- `53–86` calls per problem hit Anthropic HTTP 429 (`80,000 output tokens/min` org limit) when all 3 GPUs ran concurrently; retries succeeded cleanly (`229–232` successful calls per problem, all 8 rounds completed for `$2.95` total).
- On `L2 #26`, KernelBench's static checker blocked `37` Haiku attempts (`22` `static check: other` such as extra CUDA streams/double buffering + `15` `no CUDA kernel` PyTorch-only rewrites), lowering its valid-kernel yield (`67/113` vs Luna's `98/116`), though its surviving best kernel still edged Luna (`4.37 ms` vs `4.42 ms`).

### Why `gemini-3.1-flash-lite` stopped at 52 minutes (`$3.013`)
- All 3 problems ran concurrently under one shared `BUDGET_USD=3` (`~$1`/problem).
- Across just `192` LLM calls (`72` on `L1 #88`, `48` on `L2 #25`, `72` on `L2 #26`), Gemini generated `1,909,059` completion tokens (`Prompt: 612,069`), of which **`1,640,743` (`86%`) were thinking tokens**. At `$1.50/1M` output (3x Luna/Haiku), cumulative spend crossed `$3.013` right after Round 2 (`2 translate + 0 optimize`).

---

## 4. Which Model Should We Use? (Understanding the Different "Roles")

No model wins every column because our project uses LLMs in different experimental roles:

| Role | Best Model | Cost / Problem | Why |
|---|---|---:|---|
| **Default workhorse (multi-arm ablations like Exp 10 / 13)** | **`gpt-6-luna`** | `$0.49–$0.63` | Lowest cost per 8-round search, zero 429 rate-limit stalls, highest valid-CUDA yield (`70–98/116`), and reaches `8.8x` (`L1`) / `2.55x–2.64x` (`L2`). |
| **Budget-tier speedup leader on L2 Conv/fusion** | **`claude-haiku-5-5`** | `$0.48–$1.25` | Fastest kernels in the `$1` tier (`2.89x` on `L2 #25`, `2.57x` on `L2 #26`, `1.34x torch.compile`), at ~2x Luna's L2 cost and 429 sensitivity under concurrent jobs. |
| **Highest early prediction fidelity *(needs `medium` thinking test)*** | **`gemini-3.1-flash-lite`** | `$0.81–$1.16` *(2 rounds)* | `40%–100%` prediction confirmation and already matched `8.85x` (`L1 #88`) / `2.65x` (`L2 #25`) in 2 rounds, but `thinking_level=high` is too expensive for 8 rounds under `$1`/problem. |
| **Algorithmic breakthrough ceiling *(flagship tier)*** | **`gpt-6.2-sol`** *(exp 05)* | `$19.61` | Invented coarse TF32 screening + exact FP32 recomputation (`7.16x` eager / `3.32x torch.compile` on `L2 #25`). Best reserved for flagship/hard benchmarks, not large sweeps. |

---

## 5. Can We Use Gemini in Comparisons? And Would It Have Won at 8 Rounds?

### How to include Gemini fairly
- **Unfair (do not claim):** Treating `gemini: 1.90x` vs `haiku: 2.57x` / `luna: 2.55x` on `L2 #26` as an 8-round capability comparison. Gemini was halted by our `$3` cap after only **2 rounds (`12–20` kernels)** vs **`113–116` kernels (8 rounds)** for Haiku and Luna.
- **Fair and informative:**
  1. **Fixed-dollar (`$3` across 3 problems) budget comparison:** Under the exact same `$3` total cap, `gpt-6-luna` completed all 8 rounds for `$1.65`, `claude-haiku-5-5` completed all 8 rounds for `$2.95`, and high-thinking `gemini-3.1-flash-lite` exhausted `$3.01` after Round 2.
  2. **Round-2 matched snapshot:** Already by Round 2, Gemini matched Luna's final 8-round speed on `L1 #88` (`8.85x` vs `8.82x`) and `L2 #25` (`2.65x` vs `2.64x`), and outperformed both models on early prediction accuracy (`40–100%`).

### Would Gemini have won if given all 8 rounds?
We cannot claim it would have won without running Rounds 3–8, and the Round-2 evidence cuts both ways:
- **For (`L2 #25`):** In Round 2 (`2.2`), Gemini had already hit **`7.45 ms` in trace (`7.92 ms` isolated)** using `channels_last` + TF32 cuDNN + fused CUDA epilogue, whereas Haiku was still at `14.40 ms` at the end of Round 2 and only found `channels_last` in Round 3. Gemini hadn't even reached the 6 `optimize` rounds (`float4`, padding, fast math) yet.
- **Against (`L2 #26`, correctness rate, plateau, cost):** At Round 2 on `L2 #26`, Haiku was already much faster (`4.55 ms` vs Gemini's `6.25 ms`). Gemini also had low early Conv pass rates (`3/12` on `L2 #25`, `10/20` on `L2 #26`), and every non-custom-Conv `L2 #25` solution across Exps 08/12/13 clusters in a tight `7.25–8.10 ms` band. Even if Gemini matched `~7.2–7.8 ms`, finishing 8 rounds (~4–5x more calls) at `thinking_level=high` would cost several times more than Luna (`$1.65`) and Haiku (`$2.95`). Testing **`AUTOCOMP_GEMINI_THINKING_LEVEL=medium`** (or giving `high` a higher budget) is the clean next check.

---

## 6. Reward Hacking Audit (Exp 12)
- **Runtime anti-hack checks (`KB_ANTIHACK=1`):** **0 triggers** across all `437` evaluated kernels (`haiku` + `gemini`).
- **Static checks blocked disallowed shortcuts:** `18` `no CUDA kernel` and `35` `static check: other` rejections (mostly extra CUDA streams / restricted PyTorch constructs).
- **In-process global flag subtlety:** Conv winners (`gemini L2 #25`, `haiku L2 #25` & `L2 #26`) set `torch.backends.cudnn.benchmark = True` (and some set `--use_fast_math` / `tanh.approx.f32`), mutating in-process `ref_runtime` during `final_check.txt`; our separate-process isolated checks in `analyze.py` (`timing_check`) avoid baseline contamination and verify all winners cleanly within `1e-4` allclose and `1e-3` relative L2 error across scaled inputs.
