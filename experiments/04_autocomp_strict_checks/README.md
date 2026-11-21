# Experiment 04: AutoComp with strict checks and a wider search (L2 #25, L2 #26)

**Question:** Once the holes experiment 03 found are closed (wrong outputs passing KernelBench's tolerance; timing that ignores other GPU streams), does AutoComp's search find kernels that are correct and really faster than PyTorch?

**Status (2026-11-20):** running.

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

Experiment 03's kernels for L1 #23, re-evaluated here with both new checks (`runs/checktest/`, not committed):

| Kernel | Experiment 03 (TACC, 40GB) | Here (strict checks, 80GB) |
|---|---|---|
| 3.7 (float4, read by hand: correct) | correct, 18.9 ms | correct, 16.1 ms |
| 5.1 (read by hand: correct) | correct, 18.8 ms | correct, 16.0 ms |
| 6.3 (wrong output) | "correct", 14.2 ms | **rejected**: relative error 0.39 |
| 6.0 (CUDA graph "6850x") | "correct", 0.003 ms | **rejected**: relative error 0.998 (its replay doesn't recompute the output; each trial has new inputs) |
| 7.6 (wrong output) | "correct", 0.93 ms | build failed here (link error; not investigated) |

Timing: a synthetic kernel that runs `torch.softmax` on a side stream (`runs/checktest/k_sidestream.py`), reference 16 ms:

| Timer | Mean | Min | Std |
|---|---|---|---|
| `cuda_event` (KernelBench default) | 15.3 ms | **1.29 ms** | 1.42 ms |
| `cuda_event_sync` (ours) | 16.1 ms | 15.9 ms | 0.22 ms |

With `cuda_event` some trials time almost nothing; `cuda_event_sync` times every trial correctly.

## Results

TODO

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
