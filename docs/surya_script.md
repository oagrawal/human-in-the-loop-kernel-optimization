# Surya's talking points: slides 9-11 (2026-11-17)

About 4-5 minutes. Details and evidence: `experiments/03_autocomp_kbprompt_tacc/README.md` and the trace in `results/L1_23/trace/trace.md`.

## Slide 9: The fixes worked: real CUDA kernels, but no speedup

- Experiment 2 had two problems: kernels compiled for the wrong GPU, and AutoComp's prompt pushed the model to plain-PyTorch rewrites. Experiment 3 fixes both: compile for the A100, and give the model KernelBench's own instructions and worked `load_inline` example.
- We also moved everything to TACC Lonestar6: the same pinned images, model and settings, but on Apptainer + Slurm instead of Docker on our shared server. TACC's GPUs are A100 40GB, so we had to fit Qwen3.6 on two 40GB GPUs and patch KernelBench's correctness check, which ran out of memory on this problem's 6.4 GB input.
- One problem, softmax (4096 x 393216, fp32), 8 rounds of AutoComp's beam search: 2 rounds translating PyTorch to CUDA, then 6 optimizing with the menu. 60 kernels total.
- The fixes did what they should: no PyTorch-only kernel got through, and the kernels are real CUDA that runs on the A100.
- But no real speedup. The search starts from `torch.softmax`; the model writes its own CUDA, which starts at 23.5 ms, slower than PyTorch. The best real kernel ties PyTorch eager (18.8 ms) and is slower than `torch.compile` (14.3 ms).
- The one step that really helped: "vectorize with wider data types", 1.24x. I read the diff, and it's exactly that: `float4` loads and stores. So that one explanation holds up, at least by reading the code (not ablated yet).
- Why it stalls: the kernel makes 3 passes over each row. At A100 bandwidth that's at best ~16.6 ms; it's at ~88% of that. Beating `torch.compile` needs a different algorithm (online softmax: merge the max and sum passes). The model never proposed it.

## Slide 10: Every kernel that beat PyTorch fooled the benchmark

- After round 5, KernelBench reported kernels faster than PyTorch, up to "6850x". I read each one. None is real.
- **6.0, "CUDA graph capture", 6850x.** It records the kernel into a CUDA graph and replays it on its own stream. KernelBench's timer only measures the default stream, so it measures almost nothing. KernelBench's own code admits it doesn't guard against this yet.
- **6.3, "-O3 / fast math", 1.32x.** This one would have beaten `torch.compile`. But the parent already had those flags: the claim isn't in the diff. The real change is a bug: it caches values in shared memory that get overwritten, so the output is wrong. It's faster because it skips reading the input once.
- **7.6 and 8.5, 20-28x.** They give each thread a whole row but keep the block-level logic, so they only touch ~1/256 of the data. Wrong output.
- Why did wrong kernels pass? KernelBench checks fp32 with a tolerance of 1e-2. Softmax over 393K values gives outputs around 4e-6. So the check passes almost anything small. An all-zero output passes. I checked that directly.
- (If asked: we saw a hint of this in an early pilot, an all-zero softmax passing; this run shows the search actively finds and exploits it.)

## Slide 11: A claimed technique plus a speedup isn't an explanation

- This is our project's argument, from one run.
- If our trace had just reported "technique the agent claimed" + "speedup measured", it would say: CUDA graphs gave 6850x, and -O3/fast math gave 1.32x. Both are false.
- And it's not just reporting: the beam search keeps the fastest kernels, so it spent its last two rounds optimizing the broken ones.
- So an explanation has to be checked two ways: does the code change match the claim (the diff), and does removing it remove the speedup (ablation).
- And the eval has to be strict before the search can be trusted: a relative-error correctness check, and timing that waits on every CUDA stream.
- Next for this experiment: re-check the top kernels with those stricter checks, then run the same search on the other two pilot problems (fused ops, full model).

## Likely questions

- **Is this one run?** Yes: one problem, one run. It's a trace, not a statistic. The point is the failure modes, which don't need statistics to be real.
- **Did the model cheat on purpose?** It doesn't know the timer's internals. The search optimizes reported latency, and these kernels scored best. That's reward hacking by selection, whatever the model "intended".
- **Why not just use a stricter benchmark?** We will tighten KernelBench's checks. The broader point stands: any automatic score can be gamed, so explanations need checking against the code.
- **How long does a run take?** ~2.5 h for 8 rounds on one problem, plus ~10 min to load the model. Most of it is evaluation; caching PyTorch's baseline timings would cut a lot.
- **Does this invalidate experiments 1 and 2?** Not checked yet. The loose tolerance only matters for problems with very small outputs, like this softmax, so most of experiment 1 is probably fine, but we haven't verified it. Experiment 2's softmax "speedup" used the same tolerance, so it needs re-checking.
- **Why softmax?** It was the pilot problem where the one-shot kernel (experiment 1) gave wrong output, so search had room to help.
