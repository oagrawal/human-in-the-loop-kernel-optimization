# 07: Explainability reports for the existing AutoComp runs

**Question.** For each kernel change AutoComp made, can we say in plain terms what it claimed, what the measurements show, and whether the claim held? And how far is each run from the hardware limit?

**Method.** `scripts/explain_run.py` writes one card per kernel change:
- **Claim:** the plan's technique, plus its `Prediction:` line if there is one.
- **Evidence:** latency against the parent; latency as a multiple of T_SOL; the largest per-kernel GPU-time changes from the saved `torch.profiler` profiles.
- **Verdict:** confirmed, refuted, inconclusive, failed or impossible. The rules are in the script's docstring.

Cards on the best kernel's path come first. The design is in `docs/superpowers/specs/2026-11-22-explainability-design.md`.

No GPU or LLM is used. `run.sh` reads the committed traces and profiles, and takes about 1 s.

## Settings

| Setting | Value |
|---|---|
| Runs | every AutoComp run with a `trace/`: experiment 03 (L1 #23), 04 (L2 #25, L2 #26), 05 (L2 #25) |
| Speed of light | `results/sol.json` from experiment 06 |
| How T_SOL is measured | on TACC, A100-PCIE-40GB: DRAM 1378 GB/s; dense FP32 / TF32 / FP16 18.3 / 129 / 254 TFLOP/s (job 3604226) |
| T_SOL formula | max(FLOPs / dense FP16 peak, bytes / DRAM bandwidth) |
| Verdict noise band | 3% |
| Impossible verdict | below 0.8 × T_SOL (same as `KB_SOL_MARGIN`) |

**Limit: hardware mismatch.** Experiments 04 and 05 ran on our A100 80GB PCIe server, which has about 1.4× the DRAM bandwidth of TACC's 40GB card. So for memory-bound L2 #26, T_SOL here is too high by about that factor, and "% of speed of light" is too generous. L2 #25 is compute-bound, and both cards have the same peak compute rates, so its numbers carry over.

**Limit: no predictions to check.** None of these runs had `AUTOCOMP_PLAN_PREDICTION=1`. That means no plan names a target, and "confirmed" here only means "faster than its parent". The prediction check needs a new run, such as the GPT-6 Luna run.

## Results

| Run | Best kernel | % of speed of light | Confirmed | Refuted | Failed | Impossible |
|---|---|---|---|---|---|---|
| exp03 L1 #23 | 6.0, 0.00273 ms | **impossible** (floor 7.48 ms) | 3 | 20 | 31 | 6 |
| exp04 L2 #25 | 4.2, 19.1 ms | 3% | 3 | 31 | 60 | 0 |
| exp04 L2 #26 | 8.8, 6.46 ms | 25% (too generous; see limits) | 2 | 30 | 34 | 0 |
| exp05 L2 #25 | 8.15, 2.76 ms | 22% | 36 | 60 | 12 | 0 |

- **exp03 L1 #23 (softmax).** The reported best kernel is 3,400× faster than physically possible. Six kernels are impossible:
  - **6.0, 7.0, 8.1** launch work on their own CUDA streams, and the default `cuda_event` timer doesn't wait for those streams. Experiment 06's static check rejects all three.
  - **7.6, 8.5, 8.6** use no extra streams. They are wrong: with the 1e-3 relative-error bound, experiment 06's audit measured relative error 0.998-1.000 for all three: output barely related to the right answer. They are fast because they skip most of the work. Experiment 03's loose tolerance passed them.

  The speed-of-light verdict catches all six from the numbers alone, without reading the code.
- **Most changes don't help.** Excluding the impossible ones, only 44 of 322 changes were real speedups, about 14%. The rest are refuted (141) or failed (137): either no faster, or wrong. The search makes progress through selection, not through reliably correct reasoning.
- **exp05 vs exp04 on L2 #25.** Profile feedback (exp05) raised the confirmed count from 3 to 36 and cut failures from 60 to 12. Its cards show where the time went. For example, on 8.15 the tensor-split GEMM (2.93 ms) is replaced by a screen-and-refine kernel (2.61 ms).

## Files

- `results/exp*_L*.md`: one report per run.
- `results/sol.json`: experiment 06's measured peaks and T_SOL.
- `run.sh [sol.json]`: regenerates the reports.
