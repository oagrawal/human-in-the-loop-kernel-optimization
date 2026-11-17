# Experiment 03: AutoComp with KernelBench's prompt, on TACC (pilot: L1 #23 Softmax)

**Question:** Once AutoComp's two KernelBench problems are fixed (kernels compiled for the wrong GPU; a prompt that led to PyTorch-only code), does its search find correct, real-CUDA kernels faster than PyTorch? And can we read off *how* it got there: which technique each step claimed, and what each step measured?

**Status (2026-11-16):** one problem, one run. Rounds 1-3 done (in `results/L1_23/`); rounds 4-8 queued as a continuation of the same run. This is a trace of a single run: not yet a comparison, and not evidence that any one technique causes a speedup.

## Setup

Same as [experiment 02](../02_autocomp_qwen36_pilot/) except where bold.

| Setting | Value |
|---|---|
| Problem | L1 #23 Softmax (4096 x 393216, fp32). The one-shot kernel (experiment 01) gave wrong output |
| Search | 2 translate-to-CUDA rounds + optimize rounds, beam 2, 4 plans per kernel, 1 code per plan. Planned 4 rounds; **extended to 8** (see "How this run actually ran") |
| Menu | AutoComp's CUDA menu, 25% of items dropped per plan, **without the Triton item** |
| Prompt | **`AUTOCOMP_KB_PROMPT=1`**: the code prompt starts with KernelBench's one-shot instructions and worked `load_inline` example (`autocomp/.../prompts/kernelbench_preamble.txt`) |
| Compile target | **`KB_GPU_ARCH=Ampere`** (experiment 02 compiled for KernelBench's default `Ada`, so most kernels couldn't run) |
| Model | Qwen3.6-35B-A3B, thinking on, temperature 0.6, top_p 1.0, top_k 50, 60,000 output tokens, 30 min per request |
| vLLM | 0.33.0, tensor parallel 2, context 131,072, **`--max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.97`** (vLLM's defaults run out of memory on 40GB GPUs; doesn't change outputs). KV cache: 1.73 GiB per GPU, 172,094 tokens |
| Eval | KernelBench `run_and_check.py`: fp32, 5 correctness checks, 100 timed runs, static check; 600 s per call. **Correctness compared in slices** (see caveats) |
| Hardware | **TACC Lonestar6: 3x A100 40GB PCIe, driver 570 + CUDA 13 forward compatibility.** vLLM on GPUs 0,1; eval on GPU 2 |

Caveats:
- KernelBench's correctness check ran out of GPU memory on the 40GB A100 for the PyTorch reference itself (6.4 GB input, plus two outputs and `torch.allclose`'s full-size temporaries). Fixed in KernelBench `eval.py` (`LOCAL PATCH`: compare in slices, same result; see `AGENTS.md`). Generated kernels still have less memory than on our 80GB server: one that needs a lot of scratch memory can fail here and pass there.
- The prompt still tells the model it runs on an "A100 80GB PCIe" (hardcoded in AutoComp's `run_search.py`). The hardware is the 40GB A100: same chip, less memory.
- Speedups are against the PyTorch reference **timed by the same eval, on the same GPU, in the same run** (KernelBench re-times eager and `torch.compile` in every eval call; we report the median). They are not comparable with experiments 01 and 02 (A100 80GB, other server).
- *Technique* per step is what the agent's plan **says** it applies, parsed from the plan text. For the best kernel we checked the diff by hand (below); for the rest, whether the code matches the claim, and whether it caused the speedup, is not checked yet.

## Results (rounds 1-3)

Full trace: [`results/L1_23/trace/trace.md`](results/L1_23/trace/trace.md) (every kernel, techniques tried, search tree, each step's plan and diff).

| | |
|---|---|
| Kernels | 20: **9 correct real CUDA**, 9 build failed, 2 wrong output / runtime error, 0 PyTorch-only |
| Reference (this GPU) | eager 18.7 ms, `torch.compile` 14.3 ms |
| Best kernel | **3.7: 18.9 ms = 0.99x eager, 0.76x `torch.compile`** (no kernel faster than PyTorch yet) |
| Time | 52 min (LLM 18, eval 34); 43 LLM calls, 480K tokens |

Best kernel's path:

| Step | Kernel | Round | Plan claims | Latency | vs parent |
|---|---|---|---|---|---|
| 0 | 0 | start | PyTorch reference | 18.8 ms | |
| 1 | 1.2 | translate | Convert to inline CUDA (one thread block per row) | 23.5 ms | 0.80x |
| 2 | 2.4 | translate | Rewrite the reductions with warp shuffles | 23.5 ms | 1.00x |
| 3 | 3.7 | optimize | Menu item 13: "Vectorize operations by using wider data types" | 18.9 ms | **1.24x** |

### Observations

1. **The fixes worked.** The prompt change and the arch fix gave 9 correct, real-CUDA kernels out of 20 and no PyTorch-only rewrites. In experiment 02, 3 of this problem's 28 kernels were PyTorch-only, and a CUDA kernel ran only if it set `-arch=sm_80` itself.
2. **The one step that helped did what it claimed.** The 3.7 diff (`trace/step_3.diff`) replaces scalar loads and stores with `float4` in all three passes. Its only other change, a template made concrete, doesn't affect speed. This is one hand-checked example, not a verified explanation: we haven't ablated it.
3. **The vectorized kernel has a latent bug.** The `float4` loop runs to the end of the row, so its "handle remainder" loop never executes. With a row length not divisible by 4 it would read past the row (and misalign later rows). It is correct here only because 393216 is divisible by 4; KernelBench tests only this shape. A good example of an explanation needing more than "it passed".
4. **Everything else in round 3 changed nothing.** 5 of 8 round-3 kernels were correct, and 4 of those sit at 23.4-25.4 ms, no faster than their parents. The best kernel is now as fast as eager PyTorch. It makes 3 passes over each row (max, sum of exponentials, write), so it reads the input 3 times and writes once. At the A100 40GB's 1.55 TB/s, that is 25.8 GB of memory traffic, so ~16.6 ms at best; 18.9 ms is ~88% of that. Going further needs a different algorithm, not tuning. Merging the max and sum passes ("online softmax": 2 reads + 1 write) is at best ~12.4 ms, under `torch.compile`'s 14.3 ms. That is what to look for in rounds 4-8.
5. **Most build failures are one mistake.** 5 of 9: the kernel launch (`kernel<<<...>>>`) placed in `cpp_sources`, which `load_inline` compiles with the host C++ compiler, not `nvcc`. KernelBench's worked example puts it in `cuda_sources`; the model often doesn't follow it. Others: an ambiguous `__shfl_down_sync` overload, a second `PYBIND11_MODULE` next to `functions=`, a missing `cub` include, a syntax error.
6. **Two plans were empty.** Two round-3 plan requests hit the 60,000-token output cap while still thinking (9 min each) and returned no answer. AutoComp sent the empty plan to the code step anyway, and one of those kernels (3.1, 23.4 ms) was kept in the beam. The trace labels them "(unlabeled)". Experiment 02 also had 2 calls at the cap. This is worth fixing before scaling up: skip or retry empty plans (a harness change, so it needs a new setting, not a silent rerun).

## How this run actually ran

1. **Batch check job (2026-11-16):** setup checks passed; vLLM failed with no memory left for KV cache. Fixed via the vLLM settings above.
2. **Interactive session (`idev`, `gpu-a100-dev`, 2 h):** first attempt: the PyTorch reference failed KernelBench's correctness check (out of GPU memory, see caveats). Patched KernelBench `eval.py`, reran with `RESUME=1` (nothing to resume: the starting code is re-evaluated). Rounds 1-3 finished in 52 min; the session ended early in round 4 (stopped with Ctrl-C after round 3 was saved).
3. **Continuation (batch job, `gpu-a100`):** `AUTOCOMP_ITERS=8 RESUME=1`. AutoComp reloads rounds 1-3 from `autocomp_output/candidates-iter-*` and runs rounds 4-8.

What the continuation changes:
- Each plan prompt says "this is phase *i* out of *N* optimization phases". Rounds 1-3 were told N=4; rounds 4-8 are told N=8. Nothing else in the search depends on N. A clean 8-round run would have said N=8 throughout.
- `generations.jsonl` has 3 round-4 plan calls from the stopped session (its last 3 records, before the continuation's records). They were never used: the continuation redoes round 4 from scratch.
- `search.log` holds both attempts and the continuation, separated by `=== ... RESUME` lines.

## Files

```
run.sh                 run.sh <gpu> <level> <id> [...]; RESUME=1 continues a cut-off run; outputs in runs/ (gitignored)
results/L1_23/
  trace/               trace.md (read this first), trace.json, best_kernel.py, step_N.diff (each step of the best path)
  autocomp_output/     AutoComp's own output: plans + prompts, code, beam and scores per round, metrics
  eval_outputs/        every evaluated file and KernelBench's output (with the error, if any)
  generations.jsonl    every LLM call: prompt, thinking, answer, token counts, finish reason
  search.log           AutoComp's log
  vllm.log             vLLM server log (settings, memory, KV cache)
```

## Reproduce

```bash
# interactive (gpu-a100-dev caps sessions at 2 h; RESUME=1 continues in a later session)
idev -p gpu-a100-dev -N 1 -n 1 -t 02:00:00 -A CCR26069
MAX_MODEL_LEN=131072 tacc/serve_vllm.sh start
experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23
# or as a batch job (starts vLLM; submit from a login node)
MAX_MODEL_LEN=131072 PARTITION=gpu-a100 TIME=03:30:00 NAME=exp03 tacc/submit.sh experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23
# then copy the run to results/ without the build cache:
rsync -a --exclude build experiments/03_autocomp_kbprompt_tacc/runs/L1_23 experiments/03_autocomp_kbprompt_tacc/results/
```

`run.sh` gives each problem its own folder (`AUTOCOMP_OUTPUT_DIR`, `AUTOCOMP_EVAL_DIR`). Without them, two runs of the same search write into the same `autocomp/output/` folder.
