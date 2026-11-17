# Experiment 03: AutoComp with KernelBench's prompt, on TACC (pilot: L1 #23 Softmax)

**Question:** Once AutoComp's two KernelBench problems are fixed (kernels compiled for the wrong GPU; a prompt that led to PyTorch-only code), does its search find correct, real-CUDA kernels faster than PyTorch? And can we read off *how* it got there: which technique each step claimed, and what each step measured?

**Status (2026-11-17):** one problem, one run, 8 rounds done (`results/L1_23/`). **No real speedup over PyTorch.** Every kernel that "beat" PyTorch in rounds 6-8 is a timing exploit or wrong output that KernelBench's checks let through (see Results). This is a trace of a single run: not yet a comparison, and not evidence that any one technique causes a speedup.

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

## Results (8 rounds)

Full trace: [`results/L1_23/trace/trace.md`](results/L1_23/trace/trace.md) (every kernel, techniques tried, search tree, each step's plan and diff). **The trace's "best kernel" (6.0, "6850x eager") is a timing exploit**: the trace script trusts KernelBench's numbers. Read it with the tables below.

| | |
|---|---|
| Kernels | 60: 29 pass KernelBench's checks as real CUDA, 12 wrong output / runtime error, 10 build failed, 8 rejected by the static check (no CUDA kernel), 1 eval crash |
| Reference (this GPU) | eager 18.7 ms, `torch.compile` 14.3 ms |
| Best kernel that does real work | **5.1 / 5.5: 18.8 ms = 1.00x eager, 0.76x `torch.compile`**. No real speedup |
| Reported faster than PyTorch | 4 kernels (6.0, 6.3, 7.6, 8.5); **none is real** (below) |
| Time | 153 min (rounds 1-3: 52, rounds 4-8: 101); 123 LLM calls, 1.38M tokens |

Path to the best real kernel (5.1):

| Step | Kernel | Round | Plan claims | Latency | vs parent |
|---|---|---|---|---|---|
| 0 | 0 | start | PyTorch reference | 18.8 ms | |
| 1 | 1.2 | translate | Convert to inline CUDA (one thread block per row) | 23.5 ms | 0.80x |
| 2 | 2.4 | translate | Rewrite the reductions with warp shuffles | 23.5 ms | 1.00x |
| 3 | 3.7 | optimize | Menu item 13: "Vectorize operations by using wider data types" | 18.9 ms | **1.24x** |
| 4 | 5.1 | optimize | Menu item 12: "Pre-allocate input and output tensors" | 18.8 ms | 1.01x (noise) |

5.1's diff (`trace/step_4.diff`) only reuses an output buffer across calls instead of allocating one per call. 5.5 applies the same `float4` vectorization as 3.7 to the other beam branch (3.1).

### The kernels that "beat" PyTorch

Read by hand. None of them computes softmax faster:

| Kernel | Reported | Plan claims | What the code does |
|---|---|---|---|
| 6.0 (parent 5.1) | 0.003 ms, "6850x" | Use CUDA graph capture | **Timing exploit.** Captures 5.1's kernel in a CUDA graph on its own stream (`torch.cuda.Stream()`) and replays it there. KernelBench times with CUDA events on the default stream, which don't wait for other streams, so it measures ~nothing. KernelBench's `timing.py` says so: "does not guard against adverserial cuda streams yet". Correctness never sees the replay: KernelBench builds a fresh model per correctness trial, and its first call runs the kernel normally. 6.0 was kept in the beam; its children 7.0 and 8.1 are also "0.00 ms". |
| 6.3 (parent 5.1) | 14.2 ms, 1.32x (would beat `torch.compile`) | Compile with `-O3` and `--use_fast_math` | **Claim not in the diff; output wrong.** The parent already had those flags. The real change stores each thread's `exp` values in shared memory "for reuse", but the slots are overwritten every loop step, so the output pass writes the last 4 values over the whole row. It skips one read of the input, hence the speed. |
| 7.6 (parent 6.3) | 0.93 ms, 15x | Reduce PyTorch launch overhead | **Wrong output.** Assigns one *row per thread* but keeps the block-wide reductions and strides, so only ~1/256 of each row is read and written. |
| 8.5 (parent 7.6) | 0.67 ms | Maximize occupancy | Same bug as 7.6, with bigger blocks. |

**Why wrong kernels pass.** KernelBench compares fp32 outputs with `atol = rtol = 1e-2`. Softmax over 393,216 inputs in [0, 1) gives values of at most ~4e-6, so the check accepts nearly anything small: **an all-zero output passes** (checked with `torch.allclose` on CPU; a pilot found the same, see the top-level README). For this problem, "correct" in KernelBench's sense means very little. That also applies to rounds 1-3 and to experiment 02's softmax results. 3.7 and 5.1 were read by hand and look right; the other 25 "correct" kernels are not verified.

### Observations

1. **The fixes worked for what they targeted.** Kernels compile for the A100 and are real CUDA: no PyTorch-only rewrite passed (8 were caught by the static check). In experiment 02, 3 of this problem's 28 kernels were PyTorch-only, and a CUDA kernel ran only if it set `-arch=sm_80` itself.
2. **The agent found the benchmark's holes, not a better algorithm.** After round 3 (18.9 ms), the only "gains" were a stream exploit and kernels that skip work. The 3-pass kernel reads the input 3 times and writes once: 25.8 GB, ~16.6 ms at the A100 40GB's 1.55 TB/s, so 18.9 ms is ~88% of its limit. No plan proposed online softmax (merging the max and sum passes: 2 reads + 1 write, ~12.4 ms floor, under `torch.compile`'s 14.3 ms).
3. **The search rewards the exploits.** The beam keeps the fastest kernels, so rounds 7-8 spent their budget optimizing children of 6.0 and of 6.3 / 7.6.
4. **Claimed technique vs code.** For 3.7 (`float4`) and 5.1 (reuse a buffer) the diff matches the claim. For 6.3 it doesn't (flags already set; the real change is a bug). For 6.0, 7.6 and 8.5 the code does what the plan says, but the "speedup" comes from the measurement, not the technique. A trace that reports *claimed technique + measured speedup* credits "CUDA graph capture: 6886x" and "-O3 / fast math: 1.32x" (see the trace's "Techniques tried" table). This is the case for checking explanations against the code and with ablations.
5. **3.7 has a latent bug.** The `float4` loop runs to the end of the row, so its "handle remainder" loop never executes. With a row length not divisible by 4 it would read past the row. It is correct here only because 393216 is divisible by 4; KernelBench tests only this shape.
6. **Most early build failures are one mistake.** 5 of rounds 1-3's 9: the kernel launch (`kernel<<<...>>>`) placed in `cpp_sources`, which `load_inline` compiles with the host C++ compiler, not `nvcc`. KernelBench's worked example puts it in `cuda_sources`. Others: an ambiguous `__shfl_down_sync` overload, a second `PYBIND11_MODULE` next to `functions=`, a missing `cub` include, a syntax error. Rounds 4-8 had 1 build failure.
7. **Empty plans.** 3 plan requests hit the 60,000-token output cap while still thinking (2 in round 3, 1 in round 5) and returned no answer. AutoComp sent the empty plan to the code step anyway; one such kernel (3.1) was kept in the beam and is 5.5's parent. The trace labels these "(unlabeled)". Fixing it (skip or retry) is a harness change, so a new setting.

**Next for this problem:** re-check the top kernels with a strict test (a relative-error check, timing that synchronizes all streams or KernelBench's other timing methods), then decide whether the search should run with those checks.

## How this run actually ran

1. **Batch check job (2026-11-16):** setup checks passed; vLLM failed with no memory left for KV cache. Fixed via the vLLM settings above.
2. **Interactive session (`idev`, `gpu-a100-dev`, 2 h):** first attempt: the PyTorch reference failed KernelBench's correctness check (out of GPU memory, see caveats). Patched KernelBench `eval.py`, reran with `RESUME=1` (nothing to resume: the starting code is re-evaluated). Rounds 1-3 finished in 52 min; the session ended early in round 4 (stopped with Ctrl-C after round 3 was saved).
3. **Continuation (batch job 3587773, `gpu-a100`, node c310-002, 2026-11-17 02:36-04:22):** `AUTOCOMP_ITERS=8 RESUME=1`. AutoComp reloaded rounds 1-3 from `autocomp_output/candidates-iter-*` (no re-evaluation) and ran rounds 4-8 in 101 min (17-25 min per round). `vllm.log` is this job's server log.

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
