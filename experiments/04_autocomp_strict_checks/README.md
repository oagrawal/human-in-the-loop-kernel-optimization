# Experiment 04: AutoComp with strict checks and a wider search (L2 #25, L2 #26)

**Question:** Once the holes experiment 03 found are closed (wrong outputs passing KernelBench's tolerance; timing that ignores other GPU streams), does AutoComp's search find kernels that are correct and really faster than PyTorch?

**Status (2026-11-21):** done, 2 problems, 1 run each. **No gain over the one-shot kernels; both below `torch.compile`.** The bottleneck on both is the convolution, which the search never touched: run in `channels_last` layout, cuDNN's convolution alone is 2.5x faster on #25. No menu item mentions memory layout, and the agent sees only total latency.

## Setup

Same as [experiment 03](../03_autocomp_kbprompt_tacc/) except where bold.

| Setting | Value |
|---|---|
| Problems | **L2 #25 Conv2d+Min+Tanh+Tanh, L2 #26 ConvTranspose3d+Add+HardSwish** (why: below) |
| Search | 2 translate-to-CUDA rounds + 6 optimize rounds (8 total), **beam 4**, 4 plans per kernel, 1 code per plan: **16 kernels per round** |
| Menu | AutoComp's CUDA menu without Triton, 25% of items dropped per plan. **`AUTOCOMP_MENU_V2=1`: + "Reduce the number of passes over global memory by restructuring the algorithm (e.g. ... online/streaming formulation)"; - "Use lower precision ..." and "Quantize weights or activations ..."** |
| Prompt | `AUTOCOMP_KB_PROMPT=1` (KernelBench's one-shot instructions + worked example) |
| Plans | **`AUTOCOMP_SKIP_EMPTY_PLANS=1`: a plan with no text (output cap hit while thinking) is not sent to the code step** |
| Correctness | KernelBench's check (5 trials, `atol = rtol = 1e-2`) **and `KERNELBENCH_REL_ERR=1e-3`: every trial also needs relative L2 error ‖new − ref‖₂ / ‖ref‖₂ ≤ 1e-3** |
| Timing | **`KB_TIMING_METHOD=cuda_event_sync`: CUDA events, but all streams are synchronized before the end event.** Same method for the PyTorch reference timings. **`KB_MEASURE_REFERENCE=0`: the search's evals don't re-time PyTorch (it never reads those times); `run.sh` times eager and `torch.compile` once at the end, in the same call as the best kernel (`final_check.txt`)** |
| Model | Qwen3.6-35B-A3B, thinking on, temperature 0.6, top_p 1.0, top_k 50, 60,000 output tokens, 30 min per request |
| vLLM | 0.33.0, tensor parallel 2 (GPUs 0,1), context 131,072, default settings |
| Hardware | **our server mew2: A100 80GB PCIe.** Eval on GPU 2 or 3, one search per GPU |

Why these problems: AutoComp's own KernelBench results (its [blog post](https://charleshong3.github.io/blog/autocomp_update.html), Sept 2025: L40S, beam 6 x 6 plans x 2 codes, 10 rounds; 2.61x geomean over eager on L2 #1-30, 2.11x on L3 #1-10) skip Level 1. Of L2 #1-30, these two had a correct one-shot kernel in experiment 01 and the most room: `torch.compile` beats eager by 2.2x (#25: 19.6 vs 8.9 ms) and 1.9x (#26: 9.6 vs 5.0 ms), so fusing the elementwise ops pays. One-shot: 1.02x and 1.46x over eager. They are also quick to evaluate (~95 s per kernel, mostly compiling, vs ~180 s for L1 #23 Softmax, whose 6.4 GB input is generated on the CPU 8 times per eval).

Search size: AutoComp's guide recommends beam 4 x 8 plans (32 kernels per round); experiments 02-03 used beam 2 x 4 (8). 16 per round is the middle, ~30 min per round here.

Why each change (evidence from experiments 02 and 03):
- **Relative error.** Softmax over 393,216 inputs gives values ~4e-6, so `atol = 1e-2` accepts anything small; an all-zero output passes. Experiment 03's "14.2 ms" (6.3) and "0.93 ms" (7.6) kernels compute wrong values. 1e-3 still allows fast-math, reordered reductions and TF32 GEMMs; it rejects bf16/fp16 math (~4e-3), which is why the two precision menu items are dropped.
- **Timing.** KernelBench's `cuda_event` records start and end on the current stream only (`timing.py`: "does not guard against adverserial cuda streams yet"), so work on another stream isn't timed.
- **Menu item.** In experiment 03 no plan proposed merging softmax's max and sum passes (online softmax), the main way to beat `torch.compile` on that problem. The item is general, not softmax-specific. It is human expertise added to the menu, which is the point of the project, but it means experiment 04 is told something the one-shot run (experiment 01) was not.
- **Empty plans.** 3 of experiment 03's plan requests ran out of tokens while thinking; AutoComp coded the empty plan anyway and one such kernel stayed in the beam.

### Checking the checks

Experiment 03's kernels for L1 #23, re-evaluated here with both new checks (`results/checks/`):

| Kernel | Experiment 03 (TACC, 40GB) | Here (strict checks, 80GB) |
|---|---|---|
| 3.7 (float4, read by hand: correct) | correct, 18.9 ms | correct, 16.1 ms |
| 5.1 (read by hand: correct) | correct, 18.8 ms | correct, 16.0 ms |
| 6.3 (wrong output) | "correct", 14.2 ms | **rejected**: relative error 0.39 |
| 6.0 (CUDA graph "6850x") | "correct", 0.003 ms | **rejected**: relative error 0.998 (its replay doesn't recompute the output; each trial has new inputs) |
| 7.6 (wrong output) | "correct", 0.93 ms | build failed here (link error; not investigated) |

Files: `results/checks/` (kernels `k_*.py`, outputs `out_*.txt`, `run.sh`; `prof.txt` is a timestamped L1 #23 eval).

Timing: a synthetic kernel that runs `torch.softmax` on a side stream (`results/checks/k_sidestream.py`), reference 16 ms:

| Timer | Mean | Min | Std |
|---|---|---|---|
| `cuda_event` (KernelBench default) | 15.3 ms | **1.29 ms** | 1.42 ms |
| `cuda_event_sync` (ours) | 16.1 ms | 15.9 ms | 0.22 ms |

With `cuda_event` some trials time almost nothing; `cuda_event_sync` times every trial correctly.

## Results

`final_check.txt`: each best kernel re-evaluated once with the same checks, PyTorch timed in the same call (A100 80GB, fp32).

| | L2 #25 Conv2d+Min+Tanh+Tanh | L2 #26 ConvTranspose3d+Add+HardSwish |
|---|---|---|
| Kernels | 94: 34 correct real CUDA | 66: 32 correct real CUDA |
| Rejected by the new relative-error check (passed KernelBench's) | 0 | 0 |
| Eager / `torch.compile` | 19.5 / 8.99 ms | 9.60 / 5.03 ms |
| **Best kernel** | **19.1 ms: 1.02x eager, 0.47x compile** | **6.47 ms: 1.48x eager, 0.78x compile** |
| One-shot (experiment 01) | 1.02x eager | 1.46x eager |
| Time | 186 min, 194 LLM calls | 114 min, 134 LLM calls |

(The traces' "Reference" row is empty: with `KB_MEASURE_REFERENCE=0` the search never times PyTorch. Use the table above.)

Traces: [`results/L2_25/trace/trace.md`](results/L2_25/trace/trace.md), [`results/L2_26/trace/trace.md`](results/L2_26/trace/trace.md).

### Where the time goes

Both best kernels keep PyTorch's convolution (cuDNN) and replace the elementwise tail with one fused CUDA kernel. Timing the convolution alone (`results/checks/conv_timing.py`, CUDA events, 50 runs):

| ms | Full eager | Conv alone | Conv, `cudnn.benchmark` | Conv, `channels_last` |
|---|---|---|---|---|
| #25 | 19.6 | **17.9** | 17.8 | **7.2** |
| #26 | 9.55 | 4.57 | 4.63 | 3.25 |

1. **#25: the convolution is 91% of eager time**, so fusing min / tanh / tanh (~1.7 ms) can't give much. In NHWC (`channels_last`) layout cuDNN runs the same convolution 2.5x faster; that is most of `torch.compile`'s 2.2x.
2. **#26: the fusion worked.** The elementwise part went from ~5 ms to ~1.9 ms (1.48x overall). What remains is again the convolution (4.6 → 3.3 ms in `channels_last`).
3. **The search never considered layout.** No menu item mentions memory format, and AutoComp's feedback is total latency only, so the agent can't see which op dominates. It spent 8 rounds on the part it could fuse.
4. **The new correctness check rejected nothing here.** These outputs are not tiny, so KernelBench's tolerance was enough; the check matters for problems like softmax.
5. **Build failures remain the main waste:** 19 of 94 and 21 of 66 kernels.

### Why the search stalled: model or search?

From every kernel's plan, outcome and code (`trace/trace.json`), and every LLM call's thinking and answer (`generations.jsonl`):

1. **All the gain came in one step: fusing the elementwise tail** (#25 round 1, 19.2 ms; #26 round 4, 6.67 ms). After that, every correct kernel is within ±2% of its parent (noise): ~70 kernels in rounds 4-8 tuned a fused kernel worth ~1-2 ms. The beam filled with near-identical kernels (#25: eleven at 19.1 ms), so the search had no signal. Rounds 4-8 are flat: more rounds would not help.
2. **The model follows the menu.** Most plans name a menu item (coalescing, shared memory, warp primitives, vectorization, ...); nearly all of them target the custom kernel, which isn't the slow part.
3. **#26: the model found the bottleneck and the right fix, and the setup threw it away.** 6 plans say the transposed convolution dominates. It tried TF32 and `cudnn.benchmark` (5.0, 7.0, 7.2, 8.12: no gain; TF32 for convolutions is already PyTorch's default, which the model didn't know). One plan (6.10, parent: the PyTorch reference) proposed `channels_last_3d`, the actual fix. Its code changed only PyTorch settings, had no CUDA kernel, and KernelBench's static check rejected it. AutoComp never retried the idea or combined it with the fused kernel.
4. **#25: the model never really considered the convolution's layout.** NHWC appears in 6 plans, but only to make the channel-wise min contiguous. Conv in `channels_last` comes up once in 194 calls' thinking, dismissed. It had no way to know the convolution is 91% of the time: AutoComp reports total latency only.
5. **Half the budget is broken kernels** (#25: 60 of 94 failed to build, gave wrong output or failed the static check; #26: 34 of 66). That is model skill.
6. **Custom convolutions:** 7 attempts across both problems, none correct.

Verdict: mostly the search's feedback and bookkeeping (no per-op timing, one attempt per idea, ideas not combined with the best kernel), plus model gaps (#25's layout, TF32 defaults, high failure rate).

Cost: 328 LLM calls, 0.81M input and 2.43M output tokens (2.05M thinking). LLM time was 30% of wall-clock (91 of 300 min); eval 70%.

For explainability, this is a hardware-level explanation (data layout vs. what cuDNN's fast kernels expect) that neither the menu nor the trace could produce: it took a per-op timing.

## Our changes (all `LOCAL PATCH`, off unless the env var is set)

- KernelBench `src/kernelbench/eval.py`: `KERNELBENCH_REL_ERR` relative L2 error check (computed over slices in float64, like the chunked `allclose`).
- KernelBench `src/kernelbench/timing.py`: timing method `cuda_event_sync`.
- KernelBench `scripts/run_and_check.py`: `measure_reference=False` skips timing the PyTorch reference.
- AutoComp `backend/kernelbench/kb_eval.py`: `KB_TIMING_METHOD` (default `cuda_event`, as before) and `KB_MEASURE_REFERENCE` (default 1) passed to `run_and_check.py`.
- AutoComp `agents/cuda/cuda_agent.py`: `AUTOCOMP_MENU_V2`.
- AutoComp `search/search.py`: `AUTOCOMP_SKIP_EMPTY_PLANS`.
- `scripts/kb.sh`, `tacc/kb.sh`: forward every `KB_*` variable into the container (was a fixed list).

## Reproduce

```bash
MAX_MODEL_LEN=131072 scripts/serve_vllm.sh
experiments/04_autocomp_strict_checks/run.sh 2 2 25 3 2 26     # two searches in parallel, one eval GPU each
rsync -a --exclude 'build*' experiments/04_autocomp_strict_checks/runs/L2_25 experiments/04_autocomp_strict_checks/results/   # and L2_26
docker stop qwen36-vllm
```
