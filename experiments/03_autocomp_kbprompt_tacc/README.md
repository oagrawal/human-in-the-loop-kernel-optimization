# Experiment 03: AutoComp with KernelBench's prompt, on TACC (pilot: L1 #23 Softmax)

**Question:** Once AutoComp's two KernelBench problems are fixed (kernels compiled for the wrong GPU; a prompt that led to PyTorch-only code), does its search find correct, real-CUDA kernels faster than PyTorch? And can we read off *how* it got there: which technique each step claimed, and what each step measured?

**Status:** pilot running (2026-11-16): one problem, one run. A trace of a single run: not yet a comparison, and not evidence that any one technique causes a speedup.

## Setup

Same as [experiment 02](../02_autocomp_qwen36_pilot/) except where bold.

| Setting | Value |
|---|---|
| Problem | L1 #23 Softmax (4096 x 393216, fp32). The one-shot kernel (experiment 01) gave wrong output |
| Search | 4 rounds (2 translate-to-CUDA + 2 optimize), beam 2, 4 plans per kernel, 1 code per plan |
| Menu | AutoComp's CUDA menu, 25% of items dropped per plan, **without the Triton item** |
| Prompt | **`AUTOCOMP_KB_PROMPT=1`**: the code prompt starts with KernelBench's one-shot instructions and worked `load_inline` example (`autocomp/.../prompts/kernelbench_preamble.txt`) |
| Compile target | **`KB_GPU_ARCH=Ampere`** (experiment 02 compiled for KernelBench's default `Ada`, so most kernels couldn't run) |
| Model | Qwen3.6-35B-A3B, thinking on, temperature 0.6, top_p 1.0, top_k 50, 60,000 output tokens, 30 min per request |
| vLLM | 0.33.0, tensor parallel 2, context 131,072, **`--max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.97`** (vLLM's defaults run out of memory on 40GB GPUs; doesn't change outputs) |
| Eval | KernelBench `run_and_check.py`: fp32, 5 correctness checks, 100 timed runs, static check; 600 s per call |
| Hardware | **TACC Lonestar6: 3x A100 40GB PCIe, driver 570 + CUDA 13 forward compatibility.** vLLM on GPUs 0,1; eval on GPU 2 |

Caveats:
- KernelBench's correctness check ran out of GPU memory on the 40GB A100 for the PyTorch reference itself (6.4 GB input, plus two outputs and `torch.allclose`'s full-size temporaries). Fixed in KernelBench `eval.py` (`LOCAL PATCH`: compare in slices, same result; see `AGENTS.md`). Generated kernels still have less memory than on our 80GB server: one that needs a lot of scratch memory can fail here and pass there.
- The prompt still tells the model it runs on an "A100 80GB PCIe" (hardcoded in AutoComp's `run_search.py`). The hardware is the 40GB A100: same chip, less memory.
- Speedups are against the PyTorch reference **timed by the same eval, on the same GPU, in the same run** (KernelBench re-times eager and `torch.compile` in every eval call; we report the median). They are not comparable with experiment 01's numbers (A100 80GB, other server).
- *Technique* per step is what the agent's plan **says** it applies, parsed from the plan text. Whether the code change matches the claim, and whether that change caused the speedup, is not checked yet (that is the explanation-reliability question).

## Results

*Pending.* After the run: `python3 scripts/autocomp_trace.py results/L1_23` writes `results/L1_23/trace/trace.md` (best kernel's path, every kernel, techniques tried, search tree, per-step plans and diffs).

## How this run actually ran

The job was queued (2026-11-16) before this folder existed, with experiment 02's `run.sh` and `AUTOCOMP_KB_PROMPT=1`; `KB_GPU_ARCH=Ampere` was already the default. The settings are identical to this folder's `run.sh`. Only the output locations differ, so the outputs were collected by hand into `results/L1_23/` (commands below).

```bash
# from the repo root, after the job finished
R=experiments/03_autocomp_kbprompt_tacc/results/L1_23; mkdir -p $R/eval_outputs
cp -r autocomp/output/cuda_kb-level1_23_*/ $R/autocomp_output     # AutoComp's own outputs
cp -r autocomp/autocomp/backend/kernelbench/tmp_files/kb_eval_* $R/eval_outputs/   # every evaluated kernel + KernelBench output
cp experiments/02_autocomp_qwen36_pilot/runs/L1_23.log $R/search.log
cp experiments/02_autocomp_qwen36_pilot/runs/L1_23_generations.jsonl $R/generations.jsonl
python3 scripts/autocomp_trace.py $R
```

## Reproduce

```bash
MAX_MODEL_LEN=131072 TIME=02:00:00 NAME=exp03 tacc/submit.sh experiments/03_autocomp_kbprompt_tacc/run.sh 2 1 23
# then copy runs/L1_23 to results/ without build/:
rsync -a --exclude build experiments/03_autocomp_kbprompt_tacc/runs/L1_23 experiments/03_autocomp_kbprompt_tacc/results/
```

`run.sh` gives each problem its own folder (`AUTOCOMP_OUTPUT_DIR`, `AUTOCOMP_EVAL_DIR`). Without them, two runs of the same search write into the same `autocomp/output/` folder.
