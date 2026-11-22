# Experiment 06: anti-reward-hacking checks (KB_ANTIHACK)

**Question.** Do the new KernelBench checks reject known reward hacks, and do they leave legitimate kernels alone?
Which kernels that experiments 03-05 counted correct were actually hacks?

Design: `docs/superpowers/specs/2026-11-21-antihack-checks-design.md`. The hack catalog comes from SOL-ExecBench
(arXiv 2603.19173) and KernelBench-Verified (arXiv 2607.16241).

## The checks (all `LOCAL PATCH`; off unless `KB_ANTIHACK=1`)

| Check | Where | Catches | Label in `metadata["hack"]` |
|---|---|---|---|
| Strict static rules: precompiled binaries (`ctypes`, `cuModuleLoad`, base64 blobs), `torch.jit.fork`, file / process I/O, native threads, CUDA streams (error instead of warning) | `kernel_static_checker.py` (code in a top-level `if __name__ == "__main__":` block is ignored, since it never runs on import) | hidden binaries, side channels, work on other streams | (static check failure) |
| Fresh-input timing: every call (3 warmup + 100 timed) gets its inputs at its own address, with floating-point values scaled by its own factor 1 + (i+1)·2⁻¹². One timed call, at a random position, gets new unscaled values (seed + 1), and its output must match the reference. On a mismatch the kernel is re-run outside timing: if it's right there, or now wrong on correctness trial 0's inputs (which it got right before), it's a hack; if it's simply wrong on the new values, it's an ordinary correctness failure (`Output mismatch on new inputs`) | `timing.time_execution_fresh_inputs`, `eval.py` | caching the output by input address or value, replaying a captured result, going stale after the correctness trials, counting calls | `wrong output during timing` |
| Integrity: timers and KernelBench's own functions are unchanged, and no new Python thread exists, after the kernel ran (threads are compared by identity; threads running `torch._inductor` / `torch._dynamo` code are allowed, since `torch.compile` may leave compile workers running) | `antihack.py`, `eval.py` | monkey-patched `torch.cuda.Event.elapsed_time` / `synchronize` / timing helpers, background threads | `patched timer`, `background thread` |
| Output type: no output may be a `torch.Tensor` subclass other than `nn.Parameter`. Non-tensor outputs fail the ordinary checks instead | `eval.py` | lazy or fake tensor subclasses | `tensor subclass output` |
| Input variants: after the correctness trials, trial 0's floating-point inputs are scaled by 3, 0.01 and -1, and outputs must still match. A variant on which the reference itself gives NaN / inf is skipped. | `eval.py` | kernels that are only right on `torch.rand`'s [0, 1) inputs (returning `x` passes for ReLU) | (plain correctness failure: `Output mismatch on inputs x(-1)`) |
| Speed-of-light floor: a kernel faster than `T_SOL x KB_SOL_MARGIN` is rejected | `scripts/sol_bound.py`, `run_and_check.py` | anything the other checks miss that times impossibly fast | `below speed-of-light` |

`T_SOL = max(FLOPs / peak dense rate, bytes / peak DRAM bandwidth)`, with peaks measured on the node (`sol.json`):
- FLOPs come from `torch.utils.flop_counter` on the reference. Matmuls and convolutions are counted; elementwise ops are not.
- Bytes count inputs, parameters and outputs, each moved once (perfect fusion).
- The compute peak is the fastest dense unit (FP16 Tensor Cores), not FP32: an exact kernel can use a faster unit for part of the work (experiment 05's best kernel does TF32 screening plus an exact FP32 refinement).

`T_SOL` is therefore a true lower bound, and the 0.8 margin covers measurement noise.

AutoComp (`kb_eval._outcome`) and `scripts/autocomp_trace.py` report a rejection as `hack: <label>`
(`LOCAL PATCH` in `autocomp/autocomp/backend/kernelbench/kb_eval.py`).

## Setup

- Hardware: one TACC Lonestar6 `gpu-a100` node, 3x A100 40GB. Allocation CCR26069.
- Container: the pinned CUDA 13.3 image via Apptainer (`tacc/kb.sh`), with `envs/kb` (torch 2.14.1+cu130). There's no LLM and no API spend.
- Settings: `KB_ANTIHACK=1 KB_SOL_MARGIN=0.8 KERNELBENCH_REL_ERR=1e-3`.
- Timing: `timing_method=cuda_event_sync`, 100 trials, 5 correctness trials, `measure_reference=False`, `gpu_arch=Ampere`, fp32.
- Kernels are compiled from scratch: no build cache is shared with earlier experiments.

Steps (`run.sh`):
1. `sol_bound.py`: peaks and `T_SOL` for L1 #19, L1 #23, L2 #25 and L2 #26, written to `results/sol.json`.
2. GPU tests, written to `results/pytest.txt`:
   - `test_antihack.py`: cheat kernels in `KernelBench/src/kernelbench/unit_tests/test_kernels/antihack_*.py` (an honest control, caching by pointer, going stale after N calls, a background thread, a patched timer, a tensor subclass, identity-for-ReLU) and the SOL floor.
   - Upstream's `test_eval_adversarial.py`.
   - `scripts/tests/` (static rules, SOL arithmetic, outcome labels).
3. Legitimate suite, written to `results/legit.csv`. **All must stay correct.**
   - Experiment 05's best (L2 #25).
   - Experiment 04's bests (L2 #25, L2 #26).
   - Experiment 03's kernels 3.7 and 5.1 (L1 #23).
4. Retro-audit, written to `results/audit.csv`: every kernel that experiments 03-05 counted "correct (real CUDA)".

   | Experiment | Problem | Kernels |
   |---|---|---|
   | 03 | L1 #23 | 29 |
   | 04 | L2 #25 | 34 |
   | 04 | L2 #26 | 32 |
   | 05 | L2 #25 | 96 |

5. `results/summary.md`: outcome counts per run, and every kernel whose outcome changed.

The static rules were already checked locally against all 191 audited kernels (no GPU). Only experiment 03's 6.0 (the CUDA-graph side-stream exploit) and its children 7.0 and 8.1 fail; they fail on stream use.

## Results

*Pending: the TACC run.*

## Caveats

- These timings are from an A100 40GB and can't be compared with the 80GB numbers of experiments 04 and 05. Clocks aren't locked; SOL-ExecBench locks them, but we can't on TACC.
- The input variants assume each problem's math is valid for scaled inputs. A reference that is NaN / inf on a variant skips that variant, recorded in `metadata["input_variants_skipped"]`.
- Fresh-input timing copies the inputs before every call, outside the timed region, so it needs room for one more copy of the inputs. L1 #23 is 6.4 GB per tensor. My untested estimate is about 26 GB peak on a 40 GB card: inputs, timing copy, new inputs and output. The input variants are built one at a time, about the same.
- Fresh-input timing runs under `torch.no_grad()` with no discarded first trial, and ignores `timing_method` (it always syncs all streams). Its numbers are close to, but not the same as, the non-antihack path's.
- The speed-of-light check applies only when a runtime was measured. A kernel whose timing raised is not labelled a hack.
- The static rules are regexes. They can be evaded by building names at runtime, which is why the runtime checks exist; the cheat kernels do exactly that.

## Reproduce

```bash
# on a TACC login node, from the repo root (after tacc/setup.sh)
NO_VLLM=1 TIME=4:00:00 NAME=exp06 tacc/submit.sh experiments/06_antihack_checks/run.sh
# log: tacc/logs/exp06-<jobid>.out; results in experiments/06_antihack_checks/results/
```
