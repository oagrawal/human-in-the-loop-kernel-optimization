# 08: AutoComp with GPT-6 Luna, anti-hack checks and explainability on

**Question.**
- Can a cheap model (GPT-6 Luna, about 20× cheaper than GPT-6.2 Sol) find fast L2 #25 kernels under experiment 06's anti-hack checks?
- When every plan must state a checkable prediction, and the planner sees measured hardware facts and Nsight Compute counters, how often is the prediction right?

**Status:** done (TACC job 3604659, 2026-11-22, 1 h 43 min, exit 0).

## Settings

Same as [experiment 05](../05_autocomp_gpt62sol_profile/) except where bold.

| Setting | Value |
|---|---|
| Model | **`openai::gpt-6-luna`**, reasoning effort high, reasoning summaries logged |
| Prices (budget guard) | **$0.10 input, $0.01 cached input, $0.50 output per 1M tokens** (standard tier, 2026-11-22) |
| Budget | **`BUDGET_USD=3`**. Experiment 05 cost $19.61 at Sol's prices, so the same search with Luna should cost about $1 |
| Search | 2 translate rounds + 6 optimize rounds, beam 4, 4 plans; menu V3; profiles in the plan prompt |
| Eval | `KERNELBENCH_REL_ERR=1e-3`, `KB_TIMING_METHOD=cuda_event_sync`, fp32, `gpu_arch=Ampere` |
| Anti-hack | **`KB_ANTIHACK=1`, `KB_SOL_FILE` = experiment 06's `sol.json`, margin 0.8** |
| Explainability | **`AUTOCOMP_HW_FACTS`** (measured peaks and T_SOL in the plan prompt), **`AUTOCOMP_PLAN_PREDICTION=1`**, **`AUTOCOMP_KB_NCU=1`** (Nsight Compute counters for each kept kernel) |
| Hardware | **TACC Lonestar6, 3× A100 40GB** (experiment 05: A100 80GB, so runtimes aren't directly comparable) |
| Problem | L2 #25 (Conv2d + min + tanh + tanh), so it can be compared with experiments 04 and 05 |
| Output | `runs/L2_25/`: search log, generations, eval outputs, profiles + `ncu_*.csv`, `trace/`, `explain.md` |

**Preflight.** Before any GPU work, `run.sh` checks that `api.openai.com/v1/models/gpt-6-luna` accepts the key. It stops if it doesn't.

## Reproduce

```bash
# on TACC, repo root, explainability branch; ~/.openai_env holds `export OPENAI_API_KEY=...` (chmod 600)
NO_VLLM=1 TIME=6:00:00 NAME=exp08 tacc/submit.sh experiments/08_autocomp_luna_explain/run.sh 0,1,2 2 25
```

## Results

Outputs are in `results/L2_25/` (everything except build caches): `final_check.txt`, `explain.md`, `trace/`, `generations.jsonl`, `eval_log.jsonl`, `eval_outputs/`.

**Speed.** The final check is a fresh eval of the best kernel, with eager and `torch.compile` timed on the same GPU:

| | Latency | Best kernel's speedup |
|---|---|---|
| Best kernel (7.5) | 7.91 ms | |
| PyTorch eager | 13.0 ms (too low: 20.7 ms timed on its own, see below) | 1.64× (2.6× against 20.7 ms) |
| `torch.compile` | 9.72 ms | 1.23× |
| Speed of light (T_SOL) | 0.599 ms | the kernel is at 8% of it |

- **The final check's eager time is too low.** The kernel sets `torch.backends.cudnn.benchmark = True` for the whole process, and the final check times the reference in the same process afterwards, so the reference gets cuDNN autotuning too. Timing check (`timing_check.sh`, TACC job 3612638, each setup in its own process, two rounds, medians; `results/timing_check.txt`):

  | Setup | cuDNN autotuning off | on |
  |---|---|---|
  | PyTorch eager | 20.7 ms | 12.2–13.0 ms |
  | `torch.compile` | 9.7 ms | 9.7–10.1 ms |
  | Best kernel | 7.8 ms | 8.2 ms |

  - Against default PyTorch (autotuning off, KernelBench's setting) the kernel is **2.6× eager and 1.2× `torch.compile`**.
  - Against eager with autotuning on, it's 1.5–1.6×.
  - The kernel doesn't need autotuning: it is 7.8 ms without it. Keeping the data channels-last makes cuDNN's default choice a fast TF32 convolution.
  - Other experiments' final checks have the same flaw whenever a kernel sets a process-wide flag. Timing the reference in its own process would fix it.
- How the best kernel gets there (`trace/trace.md`):
  1. Fuse the bias, channel minimum and two tanh into one kernel: 20.8 → 17.1 ms.
  2. Turn on cuDNN autotuning, which picks a TF32 tensor-core convolution: 9.32 ms. This is the biggest step, but it is a setting, not new CUDA.
  3. Keep the convolution output channels-last, which removes cuDNN's layout conversion: 8.26 ms.
  4. Vectorized loads: 8.00 ms.
  5. Stop scanning a pixel's channels early once the minimum is ≤ −8: 7.83 ms. This is exact in fp32, since tanh(tanh(x)) = −0.7615941 for x ≤ −8.
- Experiment 05 (GPT-6.2 Sol) reached 3.15 ms, but on the faster 80GB card, so the two times aren't directly comparable.

**Anti-hack checks.**
- 112 kernels were generated: 70 correct real CUDA, 26 wrong output or runtime error, 16 failed to build.
- No kernel was rejected as a hack.
- I read the best kernels myself: the convolution is cuDNN's own (`F.conv2d`), plus one fused CUDA kernel. No skipped work, no other streams, no caching.
- The static check warns, without rejecting, about `F.conv2d` and `nn.Conv2d`, as it did for experiment 05.

**Cost.** $0.53 for 224 LLM requests (budget $3). Experiment 05 cost $19.61 for the same search with Sol, about 37× more.

**Predictions (`explain.md`).**
- 96 of 112 plans ended with a `Prediction:` line.
- Verdicts over all 112 changes: confirmed 11, refuted 55, inconclusive 4, failed 42, impossible 0.
- Of the 70 changes that produced a correct kernel, 11 (16%) were confirmed: faster, and the named target kernel got faster. Experiment 07's retro-reports, on runs without the prediction rule, confirmed 14%.
- The 4 "inconclusive" changes all got faster, but the target couldn't be checked:
  - two targets were fused away or replaced, so they no longer appear in the new profile;
  - one names a PyTorch op (`aten::cudnn_convolution`) rather than a GPU kernel;
  - one has no profile of both kernels.
- Predicted totals are often optimistic. For example, 3.7 predicted 20.9 → 12.1 ms and got 17.1 → 9.32 ms; 5.12 predicted 9.32 → 5.5 ms and got 8.26 ms.
