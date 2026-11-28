# Why each kernel change worked (or didn't): Prob(kb-level1, 40)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1378 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.414 ms (0.0 GFLOP, 570 MB, memory-bound).

Best kernel 8.6: 0.687 ms = 60% of speed of light.

Verdicts: confirmed 12, failed 22, inconclusive 1, refuted 81.

## Changes

### 1.1: Replace native LayerNorm with inline CUDA kernels (best path)

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 10.8 -> 0.865 ms (12.49x vs parent 0); 26.1x T_SOL -> 2.1x T_SOL; largest GPU-time changes: `void at::native::(anonymous namespace)::vectorized_layer_nor` 15.80 -> 0.00 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.00 -> 0.54 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.00 -> 0.29 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.55 ms, DRAM 78% of peak, SM 12%, occupancy 87%, tensor pipe 1%, L1 hit 0%, L2 hit 64%, 26 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.29 ms, DRAM 61% of peak, SM 30%, occupancy 86%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 23 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.2: Plan — use the permitted inline-CUDA implementation for LayerNorm, replacing the per-element Welford updates with til... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.865 -> 0.907 ms (0.95x vs parent 1.1); 2.1x T_SOL -> 2.2x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.54 -> 0.62 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.29 -> 0.36 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.56 ms, DRAM 78% of peak, SM 12%, occupancy 87%, tensor pipe 1%, L1 hit 0%, L2 hit 63%, 21 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.28 ms, DRAM 62% of peak, SM 14%, occupancy 78%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 16 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.13: 3 — improve coalesced global-memory access by vectorizing it. (best path)

**Claim.** Coalesce global memory accesses. Prediction: partial_stats_kernel + normalize_kernel: 0.98 -> 0.82 ms; total 0.907 -> 0.75 ms; because wider global-memory accesses reduce instruction overhead and help the kernels make better use of available DRAM bandwidth..

**Evidence.** latency 0.907 -> 0.822 ms (1.10x vs parent 2.2); 2.2x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `partial_stats_kernel(float const*, float*, float*, int, int)` 0.36 -> 0.21 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.62 -> 0.59 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.54 ms, DRAM 86% of peak, SM 6%, occupancy 99%, tensor pipe 0%, L1 hit 0%, L2 hit 60%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 11%, occupancy 86%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 23 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (0.98 -> 0.80 ms).

### 4.6: CUDA warp-level primitives (optimization 3). (best path)

**Claim.** Use CUDA warp-level primitives for synchronization. Prediction: normalize_kernel and partial_stats_kernel: 0.8 -> 0.78 ms; total 0.822 -> 0.802 ms; because this removes repeated block-wide shared-memory reduction barriers..

**Evidence.** latency 0.822 -> 0.801 ms (1.03x vs parent 3.13); 2.0x T_SOL -> 1.9x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.59 -> 0.57 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.58 ms, DRAM 86% of peak, SM 5%, occupancy 98%, tensor pipe 0%, L1 hit 0%, L2 hit 58%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 93% of peak, SM 10%, occupancy 86%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: Apply optimization 4: reuse intermediate results by having each normalizekernel CTA normalize a small group of adjace... (best path)

**Claim.** Reuse intermediate results where possible (e.g. shared activations). Prediction: normalize_kernel: 0.57 -> 0.54 ms; total 0.78 -> 0.75 ms; because it removes duplicated partial-stat reductions across tiles of the same row..

**Evidence.** latency 0.801 -> 0.756 ms (1.06x vs parent 4.6); 1.9x T_SOL -> 1.8x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.57 -> 0.00 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.00 -> 0.56 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.50 ms, DRAM 85% of peak, SM 6%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 65%, 29 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 10%, occupancy 94%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target did not get faster (0.57 -> 0.56 ms).

### 6.2: Reuse each row’s statistics across more output tiles (best path)

**Claim.** Reuse intermediate results where possible (e.g. shared activations). Prediction: normalize_kernel: 0.56 -> 0.54 ms; total 0.756 -> 0.736 ms; because it reduces repeated per-group row-stat reductions and normalization CTA overhead.

**Evidence.** latency 0.756 -> 0.702 ms (1.08x vs parent 5.3); 1.8x T_SOL -> 1.7x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.56 -> 0.45 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.43 ms, DRAM 85% of peak, SM 7%, occupancy 59%, tensor pipe 0%, L1 hit 1%, L2 hit 71%, 29 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 91% of peak, SM 10%, occupancy 87%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (0.56 -> 0.45 ms).

### 8.6: The main opportunity is in normalizekernel: its output is a write-only stream, while the input is read again after th... (best path)

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.45 -> 0.4 ms; total 0.702 -> 0.65 ms; because evict-first output stores reduce displacement of input lines that can be reused from L2 during normalization.

**Evidence.** latency 0.702 -> 0.687 ms (1.02x vs parent 6.2); 1.7x T_SOL -> 1.7x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.45 -> 0.47 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.44 ms, DRAM 81% of peak, SM 9%, occupancy 58%, tensor pipe 0%, L1 hit 1%, L2 hit 71%, 32 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 9%, occupancy 90%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.0: The normalized region contains 4,194,304 values, leaving the native implementation with very few large reduction bloc...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 10.8 -> 1.32 ms (8.18x vs parent 0); 26.1x T_SOL -> 3.2x T_SOL; largest GPU-time changes: `void at::native::(anonymous namespace)::vectorized_layer_nor` 15.80 -> 0.00 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.00 -> 0.75 ms; `partial_stats_kernel(float const*, float*, long, int)` 0.00 -> 0.20 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, float *, l...: 0.74 ms, DRAM 86% of peak, SM 9%, occupancy 93%, tensor pipe 0%, L1 hit 1%, L2 hit 47%, 32 registers/thread; partial_stats_kernel(const float *, float *, long, int): 0.19 ms, DRAM 93% of peak, SM 14%, occupancy 94%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 30 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: replace nn.LayerNorm with an inline CUDA implementation

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 10.8 -> 1.12 ms (9.64x vs parent 0); 26.1x T_SOL -> 2.7x T_SOL; largest GPU-time changes: `void at::native::(anonymous namespace)::vectorized_layer_nor` 15.80 -> 0.00 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.00 -> 0.74 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.00 -> 0.27 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, float *, i...: 0.75 ms, DRAM 86% of peak, SM 8%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 47%, 20 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.27 ms, DRAM 67% of peak, SM 36%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 24 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: replace nn.LayerNorm with an inline CUDA implementation

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 10.8 -> 0.969 ms (11.15x vs parent 0); 26.1x T_SOL -> 2.3x T_SOL; largest GPU-time changes: `void at::native::(anonymous namespace)::vectorized_layer_nor` 15.80 -> 0.00 ms; `normalize_affine_kernel(float const*, float const*, float co` 0.00 -> 0.73 ms; `partial_stats_kernel(float const*, float*, long, int)` 0.00 -> 0.20 ms; counters: normalize_affine_kernel(const float *, const float *, const float *, const float *, flo...: 0.74 ms, DRAM 86% of peak, SM 10%, occupancy 94%, tensor pipe 0%, L1 hit 1%, L2 hit 48%, 32 registers/thread; partial_stats_kernel(const float *, float *, long, int): 0.20 ms, DRAM 91% of peak, SM 17%, occupancy 95%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 30 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: Use the selected optimization—implement the operation in inline CUDA—and replace the two-kernel partial-statistics/no...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.865 -> 10.9 ms (0.08x vs parent 1.1); 2.1x T_SOL -> 26.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.1: Keep the two-kernel layout so tiles of a long row remain parallel. In the inline CUDA partial-statistics kernel, repl...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.865 -> 1.44 ms (0.60x vs parent 1.1); 2.1x T_SOL -> 3.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.3: Replace the LayerNorm implementation with an inline CUDA implementation that keeps the two-stage reduction but reduce...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.865 -> 0.811 ms (1.07x vs parent 1.1); 2.1x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `partial_stats_kernel(float const*, float*, float*, int, int)` 0.29 -> 0.21 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.54 -> 0.58 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.58 ms, DRAM 86% of peak, SM 5%, occupancy 102%, tensor pipe 0%, L1 hit 0%, L2 hit 59%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 91% of peak, SM 14%, occupancy 84%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 26 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.4: Plan — fuse the two CUDA stages into one inline CUDA kernel. The current implementation launches a partial-statistics...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.969 -> 6.35 ms (0.15x vs parent 1.3); 2.3x T_SOL -> 15.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.5: The main opportunity is to keep the existing two-pass CUDA design but make its memory-bound work more efficient. Both...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.969 -> 0.893 ms (1.09x vs parent 1.3); 2.3x T_SOL -> 2.2x T_SOL; largest GPU-time changes: `normalize_affine_kernel(float const*, float const*, float co` 0.73 -> 0.66 ms; `partial_stats_kernel(float const*, float*, long, int)` 0.20 -> 0.20 ms; counters: normalize_affine_kernel(const float *, const float *, const float *, const float *, flo...: 0.67 ms, DRAM 88% of peak, SM 5%, occupancy 96%, tensor pipe 0%, L1 hit 1%, L2 hit 50%, 32 registers/thread; partial_stats_kernel(const float *, float *, long, int): 0.19 ms, DRAM 92% of peak, SM 13%, occupancy 63%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 34 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.6: vectorize the existing inline CUDA kernels

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.969 -> 1.09 ms (0.89x vs parent 1.3); 2.3x T_SOL -> 2.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.7: Plan — replace the two-kernel partial-statistics pipeline with one inline CUDA kernel, one CTA per row. Each CTA redu...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.969 -> 7 ms (0.14x vs parent 1.3); 2.3x T_SOL -> 16.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.8: The main opportunity is the partial-statistics kernel: each thread currently performs a serial Welford update for eve...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.12 -> 1.12 ms (1.00x vs parent 1.2); 2.7x T_SOL -> 2.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.9: Plan — fuse statistics and normalization into one inline CUDA kernel. The current implementation reads each row once ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.12 -> 17.7 ms (0.06x vs parent 1.2); 2.7x T_SOL -> 42.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.10: Replace the three-kernel pipeline with one fused CUDA kernel. Each block handles one row: it computes that row’s stat...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.12 -> 18 ms (0.06x vs parent 1.2); 2.7x T_SOL -> 43.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.11: Keep the existing three-stage CUDA structure, but replace the per-element Welford updates in partialstatskernel. Thos...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.12 -> 1.06 ms (1.06x vs parent 1.2); 2.7x T_SOL -> 2.6x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.12: Replace the two-kernel split reduction with one custom CUDA kernel that assigns one CTA to each row. The CTA loads th...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.13: replace the two-kernel split-reduction path with one fused CUDA kernel, using one block per row. For rows up to 16,38...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.32 -> 5.21 ms (0.25x vs parent 1.0); 3.2x T_SOL -> 12.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.14: Use one fused inline CUDA kernel in place of the separate partial-statistics and normalization launches. Assign one b...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.32 -> 5.69 ms (0.23x vs parent 1.0); 3.2x T_SOL -> 13.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.15: fuse LayerNorm into one row-oriented CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 1.32 -> 5.02 ms (0.26x vs parent 1.0); 3.2x T_SOL -> 12.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.0: minimize redundant global accesses (2).

**Claim.** Minimize global memory accesses. Prediction: normalize_kernel: 0.58 -> 0.54 ms; total 0.8 -> 0.77 ms; because repeated per-output-tile loads and merges of the same partial statistics are eliminated.

**Evidence.** latency 0.811 -> 0.811 ms (1.00x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.1: Plan — use warp-level primitives for the block reductions

**Claim.** (unlabeled). Prediction: block reductions in partial_stats_kernel and normalize_kernel: 0.8 -> 0.75 ms; total 0.811 -> 0.76 ms; because this reduces block-wide synchronization overhead while leaving the dominant DRAM traffic unchanged..

**Evidence.** latency 0.811 -> 0.811 ms (1.00x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: minimize global memory accesses by keeping each normalized row resident in shared memory.

**Claim.** Minimize global memory accesses. Prediction: partial_stats_kernel + normalize_kernel: 0.79 -> 0.46 ms; total 0.81 -> 0.48 ms; because the fused kernel removes the second DRAM read of `x`, the main avoidable bandwidth cost..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.3: loop unrolling (7). Both kernels have a hot, strided float4 loop: each thread loads one vector, then advances by an e...

**Claim.** Loop unrolling (#pragma unroll). Prediction: normalize_kernel` and `partial_stats_kernel: 0.79 -> 0.77 ms; total 0.811 -> 0.79 ms; because unrolling reduces loop overhead and exposes more independent memory operations, though DRAM bandwidth remains the dominant limit..

**Evidence.** latency 0.811 -> 0.835 ms (0.97x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.4: Plan — use warp-level primitives for Welford reductions

**Claim.** Use CUDA warp-level primitives for synchronization. Prediction: CTA Welford reductions in `partial_stats_kernel` and `normalize_kernel: 0.83 -> 0.75 ms; total 0.865 -> 0.785 ms; because this removes most CTA-wide shared-memory reduction barriers while preserving the existing memory traffic..

**Evidence.** latency 0.865 -> 1.05 ms (0.82x vs parent 1.1); 2.1x T_SOL -> 2.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.5: 9. Vectorize memory operations with wider data types.

**Claim.** Vectorize operations by using wider data types. Prediction: normalize_kernel: 0.54 -> 0.47 ms; total 0.83 -> 0.72 ms; because vectorized loads and stores reduce memory-instruction overhead in the bandwidth-bound kernels.

**Evidence.** latency 0.865 -> 0.843 ms (1.03x vs parent 1.1); 2.1x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.6: 10 — replace Welford accumulation with centered first and second moments.

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: partial_stats_kernel: 0.29 -> 0.19 ms; total 0.865 -> 0.765 ms; because the per-element Welford divisions in the statistics pass are removed..

**Evidence.** latency 0.865 -> 0.906 ms (0.95x vs parent 1.1); 2.1x T_SOL -> 2.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.7: vectorize global-memory accesses in normalizekernel

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.54 -> 0.48 ms; total 0.865 -> 0.805 ms; because vectorized accesses reduce scalar load/store instruction and loop overhead in the bandwidth-dominant normalization pass.

**Evidence.** latency 0.865 -> 0.972 ms (0.89x vs parent 1.1); 2.1x T_SOL -> 2.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.8: fuse the statistics and affine-normalization passes into a single row-wise CUDA kernel.

**Claim.** (unlabeled). Prediction: layer normalization forward: 0.87 -> 0.6 ms; total 0.893 -> 0.62 ms; because the fused kernel removes a full input reread and the partial-statistics buffer and launch..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.9: 15. Minimize data movement.

**Claim.** Minimize data movement. Prediction: fused_layer_norm_kernel (replacing partial_stats_kernel + normalize_affine_kernel): 0.87 -> 0.55 ms; total 0.893 -> 0.55 ms; because it avoids rereading the input for normalization and eliminates the partial-statistics scratch traffic..

**Evidence.** latency 0.893 -> 3.45 ms (0.26x vs parent 2.5); 2.2x T_SOL -> 8.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.10: Plan — apply optimization 20: fuse the two kernels with a cooperative grid

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: partial_stats_kernel + normalize_affine_kernel: 0.87 -> 0.86 ms; total 0.893 -> 0.883 ms; because it removes the second launch and the inter-kernel partial-statistics handoff while leaving the dominant input/output traffic intact..

**Evidence.** latency 0.893 -> 0.883 ms (1.01x vs parent 2.5); 2.2x T_SOL -> 2.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.11: Plan — fuse statistics and affine normalization

**Claim.** (unlabeled). Prediction: fused layer-normalization kernel: 0.87 -> 0.67 ms; total 0.893 -> 0.69 ms; because it removes the duplicate global-memory read of `x` between the statistics and normalization passes..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.12: The main opportunity is to keep a complete normalized row resident in shared memory between the statistics reduction ...

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel: 0.98 -> 0.55 ms; total 0.907 -> 0.52 ms; because row residency removes the redundant DRAM reread of x and brings traffic closer to the 570 MB compulsory bound.

**Evidence.** latency 0.907 -> 17 ms (0.05x vs parent 2.2); 2.2x T_SOL -> 41.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: Vectorize memory operations with float4

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.62 -> 0.53 ms; total 0.98 -> 0.84 ms; because wider loads and stores reduce scalar memory-instruction overhead in the bandwidth-bound passes..

**Evidence.** latency 0.907 -> 0.842 ms (1.08x vs parent 2.2); 2.2x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `partial_stats_kernel(float const*, float*, float*, int, int)` 0.36 -> 0.21 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.62 -> 0.58 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.56 ms, DRAM 87% of peak, SM 5%, occupancy 97%, tensor pipe 0%, L1 hit 0%, L2 hit 59%, 32 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.21 ms, DRAM 89% of peak, SM 8%, occupancy 92%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 30 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (0.62 -> 0.58 ms).

### 3.15: vectorize global-memory accesses (optimization 12). Both kernels currently issue scalar loads and stores while each t...

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: partial_stats_kernel + normalize_kernel: 0.84 -> 0.65 ms; total 0.907 -> 0.74 ms; because 128-bit vector accesses reduce scalar memory-instruction pressure and allow the memory-bound kernels to use more of the available DRAM bandwidth.

**Evidence.** latency 0.907 -> 0.824 ms (1.10x vs parent 2.2); 2.2x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `partial_stats_kernel(float const*, float*, float*, int, int)` 0.36 -> 0.21 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.62 -> 0.60 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.57 ms, DRAM 87% of peak, SM 5%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 58%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 9%, occupancy 92%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 24 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (0.98 -> 0.81 ms).

### 4.0: Plan — reduce launch overhead with CUDA Graph replay

**Claim.** (unlabeled). Prediction: layer_norm_cuda` host submission: 0.011 -> 0.003 ms; total 0.811 -> 0.803 ms; because CUDA Graph replay reduces per-call launch dispatch overhead while leaving the memory-bound GPU kernels unchanged..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 4.1: 12 — hoist redundant operations out of the normalization loop.

**Claim.** Hoist redundant operations out of loops. Prediction: normalize_kernel: 0.58 -> 0.54 ms; total 0.8 -> 0.76 ms; because the repeated per-tile reduction over each row’s partial statistics is computed only once per row..

**Evidence.** latency 0.811 -> 0.842 ms (0.96x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: Apply optimization 3: fuse the two kernels into one row-wise kernel.

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: layer_norm_cuda` (the two-kernel layer norm): 0.8 -> 0.78 ms; total 0.811 -> 0.79 ms; because this removes the partial-statistics launch, scratch traffic, and repeated per-tile statistics reductions..

**Evidence.** latency 0.811 -> 5.28 ms (0.15x vs parent 2.3); 2.0x T_SOL -> 12.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.3: Use CUDA warp-level primitives for synchronization (optimization 5)

**Claim.** Use CUDA warp-level primitives for synchronization. Prediction: block-wide reductions in `normalize_kernel` and `partial_stats_kernel: 0.8 -> 0.76 ms; total 0.8 -> 0.76 ms; because this removes most shared-memory reduction barriers and associated synchronization overhead..

**Evidence.** latency 0.811 -> 0.845 ms (0.96x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.4: 4 — CUDA warp-level primitives for synchronization.

**Claim.** Use CUDA warp-level primitives for synchronization. Prediction: normalize_kernel: 0.59 -> 0.58 ms; total 0.8 -> 0.78 ms; because warp shuffles replace most shared-memory reduction barriers..

**Evidence.** latency 0.822 -> 0.808 ms (1.02x vs parent 3.13); 2.0x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.59 -> 0.60 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.22 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.57 ms, DRAM 86% of peak, SM 6%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 59%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 91% of peak, SM 9%, occupancy 93%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: Plan — reuse each row’s finalized statistics

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.59 -> 0.55 ms; total 0.8 -> 0.77 ms; because each output tile no longer rereads and reduces the same row’s partial statistics.

**Evidence.** latency 0.822 -> 0.811 ms (1.01x vs parent 3.13); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.7: use CUDA warp-shuffle reductions (optimization 14).

**Claim.** Use built-in CUDA primitive functions. Prediction: partial_stats_kernel and normalize_kernel: 0.8 -> 0.78 ms; total 0.822 -> 0.802 ms; because this removes most block-wide shared-memory reduction barriers while preserving the same DRAM traffic.

**Evidence.** latency 0.822 -> 0.809 ms (1.02x vs parent 3.13); 2.0x T_SOL -> 2.0x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.59 -> 0.58 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.55 ms, DRAM 87% of peak, SM 6%, occupancy 93%, tensor pipe 0%, L1 hit 0%, L2 hit 60%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 10%, occupancy 85%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.8: Replace the shared-memory reduction trees with warp-shuffle reductions

**Claim.** (unlabeled). Prediction: partial_stats_kernel and normalize_kernel: 0.81 -> 0.78 ms; total 0.81 -> 0.78 ms; because this removes most shared-memory reduction barriers while leaving the bandwidth-bound data movement unchanged..

**Evidence.** latency 0.824 -> 0.815 ms (1.01x vs parent 3.15); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.9: minimize global-memory accesses

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel` (fused row LayerNorm): 0.81 -> 0.48 ms; total 0.81 -> 0.48 ms; because it removes the second global-memory read of `x`, bringing traffic closer to the 570 MB bandwidth lower bound..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.10: stage each normalized row in shared memory

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel: 0.81 -> 0.46 ms; total 0.81 -> 0.46 ms; because staging each row in shared memory removes the second global read of `x` and the partial-statistics traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.11: Apply optimization 9: fuse the statistics and normalization kernels.

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: partial_stats_kernel + normalize_kernel (replaced by fused row layer norm): 0.81 -> 0.49 ms; total 0.824 -> 0.5 ms; because this removes the extra global-memory read of `x` and the partial-statistics traffic while retaining one read and one output write per element.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.12: 9 — reduce global-memory passes by restructuring the algorithm.

**Claim.** (unlabeled). Prediction: fused_layer_norm_kernel: 0.79 -> 0.46 ms; total 0.842 -> 0.5 ms; because it removes the second global-memory read of each row and the intermediate partial-statistics traffic.**.

**Evidence.** latency 0.842 -> 17.1 ms (0.05x vs parent 3.14); 2.0x T_SOL -> 41.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.13: 3 — use an L2 persisting-cache window for the LayerNorm weight.

**Claim.** Use L2 persisting cache window to keep frequently reused tensors resident in L2. Prediction: normalize_kernel: 0.58 -> 0.55 ms; total 0.842 -> 0.812 ms; because persisting the repeatedly reused weight reduces its eviction and reload traffic from DRAM during normalization..

**Evidence.** latency 0.842 -> 0.841 ms (1.00x vs parent 3.14); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: merge low-level operations (12).

**Claim.** Merge low-level operations. Prediction: layer-norm CUDA path: 0.79 -> 0.76 ms; total 0.842 -> 0.812 ms; because it removes the separate launch, partial-statistics scratch traffic, and repeated partial-statistics reductions..

**Evidence.** latency 0.842 -> 17.2 ms (0.05x vs parent 3.14); 2.0x T_SOL -> 41.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: reduce global-memory passes by caching each row in shared memory. The current implementation reads x once for partial...

**Claim.** (unlabeled). Prediction: fused_row_layer_norm_kernel` replacing the two-kernel path: 0.79 -> 0.6 ms; total 0.842 -> 0.64 ms; because caching the row removes the partial-statistics DRAM read..

**Evidence.** latency 0.842 -> 6.96 ms (0.12x vs parent 3.14); 2.0x T_SOL -> 16.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: 18 — reorder statistics reduction so each row’s final statistics are computed once.

**Claim.** Reorder operations or blocks of operations. Prediction: normalize_kernel: 0.57 -> 0.55 ms; total 0.801 -> 0.781 ms; because it removes repeated partial-statistic reductions and synchronization from every tile CTA..

**Evidence.** latency 0.801 -> 0.801 ms (1.00x vs parent 4.6); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.1: 10 — use an L2 persisting-cache window.

**Claim.** Use L2 persisting cache window to keep frequently reused tensors resident in L2. Prediction: normalize_kernel: 0.57 -> 0.54 ms; total 0.78 -> 0.75 ms; because persisting an input window in L2 reduces DRAM traffic on the normalization reread.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.2: Plan — apply optimization 7: substitute one row-level statistics reduction for the repeated per-tile reduction.

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: normalize_kernel: 0.57 -> 0.54 ms; total 0.8 -> 0.78 ms; because it removes repeated per-tile reductions of the same row statistics.

**Evidence.** latency 0.801 -> 0.8 ms (1.00x vs parent 4.6); 1.9x T_SOL -> 1.9x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.00 -> 0.58 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.57 -> 0.00 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.55 ms, DRAM 86% of peak, SM 5%, occupancy 104%, tensor pipe 0%, L1 hit 0%, L2 hit 59%, 32 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 9%, occupancy 93%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.4: 11 — minimize data movement.

**Claim.** Minimize data movement. Prediction: partial_stats_kernel + normalize_kernel: 0.82 -> 0.55 ms; total 0.82 -> 0.55 ms; because the fused kernel removes the second full input read and partial-statistics traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.5: fuse the statistics and normalization kernels. The current implementation reads x once for partial statistics and aga...

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel: 0.82 -> 0.5 ms; total 0.82 -> 0.5 ms; because the fused kernel removes the duplicate full input read that currently drives the two-pass memory traffic..

**Evidence.** latency 0.808 -> 22 ms (0.04x vs parent 4.4); 2.0x T_SOL -> 53.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: 19 — reduce global-memory passes

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: partial_stats_kernel` + `normalize_kernel: 0.82 -> 0.49 ms; total 0.808 -> 0.49 ms; because the fused kernel removes the second DRAM read of `x` and the partial-statistics traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.7: fuse the statistics and normalization kernels

**Claim.** (unlabeled). Prediction: fused_layer_norm_kernel: 0.82 -> 0.81 ms; total 0.808 -> 0.798 ms; because it removes the separate statistics-kernel launch and partial-statistics scratch traffic while leaving the dominant input/output DRAM traffic intact..

**Evidence.** latency 0.808 -> 6.6 ms (0.12x vs parent 4.4); 2.0x T_SOL -> 15.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.8: fuse the statistics and normalization kernels

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: partial_stats_kernel + normalize_kernel (fused row-wise kernel): 0.79 -> 0.76 ms; total 0.809 -> 0.779 ms; because this removes the partial-statistics buffer, cross-tile reduction, and one kernel launch while retaining the necessary input reads and output write**.

**Evidence.** latency 0.809 -> 4.77 ms (0.17x vs parent 4.7); 2.0x T_SOL -> 11.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: 7 — loop unrolling.

**Claim.** Loop unrolling (#pragma unroll). Prediction: normalize_kernel: 0.58 -> 0.55 ms; total 0.8 -> 0.76 ms; because this reduces loop-control overhead and memory-issue bubbles in the dominant tiled vector loops..

**Evidence.** latency 0.809 -> 0.799 ms (1.01x vs parent 4.7); 2.0x T_SOL -> 1.9x T_SOL; largest GPU-time changes: `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.25 ms; `normalize_kernel(float const*, float const*, float const*, f` 0.58 -> 0.57 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.57 ms, DRAM 87% of peak, SM 6%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 58%, 32 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 93% of peak, SM 10%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 21%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: The main avoidable traffic is the second read of x: partialstatskernel reads it to compute statistics, then normalize...

**Claim.** (unlabeled). Prediction: row_fused_kernel: 0.8 -> 0.62 ms; total 0.809 -> 0.62 ms; because staging fitting rows in shared memory removes their second DRAM read and the global partial-statistics pass.

**Evidence.** latency 0.809 -> 5.2 ms (0.16x vs parent 4.7); 2.0x T_SOL -> 12.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: L2 persisting cache window

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.58 -> 0.56 ms; total 0.8 -> 0.78 ms; because it reduces DRAM refetches of the row-reused affine weight that the streaming input otherwise evicts from L2..

**Evidence.** latency 0.809 -> 1.03 ms (0.79x vs parent 4.7); 2.0x T_SOL -> 2.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.12: use shared memory to avoid rereading each row

**Claim.** (unlabeled). Prediction: fused layer-norm forward: 0.8 -> 0.52 ms; total 0.81 -> 0.53 ms; because it removes the second global read of each input row and the partial-statistics buffers..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.13: minimize synchronization points in normalizekernel (optimization 5).

**Claim.** Minimize number of synchronization points. Prediction: normalize_kernel: 0.58 -> 0.57 ms; total 0.81 -> 0.8 ms; because it removes most CTA-wide shared-memory reduction barriers in the normalization kernel..

**Evidence.** latency 0.811 -> 0.834 ms (0.97x vs parent 2.3); 2.0x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.14: Plan — apply optimization 4: fuse the statistics and normalization kernels.

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: partial_stats_kernel + normalize_kernel: 0.79 -> 0.5 ms; total 0.81 -> 0.52 ms; because the fusion removes a full reread of x and the intermediate statistics traffic while reducing the launch count..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.15: Fuse the statistics and normalization kernels

**Claim.** (unlabeled). Prediction: layer_norm forward: 0.8 -> 0.79 ms; total 0.8 -> 0.79 ms; because fusion removes one launch and intermediate-statistics traffic while the main input/output traffic remains bandwidth-bound..

**Evidence.** latency 0.811 -> 7.94 ms (0.10x vs parent 2.3); 2.0x T_SOL -> 19.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.0: 13 — Hoist redundant row-statistic work

**Claim.** Hoist redundant operations out of loops. Prediction: normalize_kernel: 0.56 -> 0.54 ms; total 0.756 -> 0.741 ms; because redundant per-group row-stat reductions and their synchronization are removed..

**Evidence.** latency 0.756 -> 0.782 ms (0.97x vs parent 5.3); 1.8x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.1: reuse intermediate row statistics (optimization 13).

**Claim.** Reuse intermediate results where possible (e.g. shared activations). Prediction: normalize_kernel: 0.56 -> 0.54 ms; total 0.756 -> 0.736 ms; because this reduces repeated partial-stat reductions and loads across normalization CTAs..

**Evidence.** latency 0.756 -> 0.693 ms (1.09x vs parent 5.3); 1.8x T_SOL -> 1.7x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.56 -> 0.48 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.44 ms, DRAM 82% of peak, SM 7%, occupancy 29%, tensor pipe 0%, L1 hit 0%, L2 hit 71%, 29 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 91% of peak, SM 9%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (0.56 -> 0.48 ms).

### 6.3: Apply optimization 15: eliminate the second full read of each row.

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: layer_norm_cuda` (partial_stats_kernel + normalize_kernel): 0.77 -> 0.46 ms; total 0.77 -> 0.46 ms; because the fused kernel removes the separate statistics pass and avoids rereading the input from DRAM..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.4: Apply optimization 12: reorder memory access to improve cache locality.

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.57 -> 0.54 ms; total 0.799 -> 0.77 ms; because reverse tile traversal can reuse recently read input tiles from L2 and reduce DRAM rereads..

**Evidence.** latency 0.799 -> 0.801 ms (1.00x vs parent 5.9); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: reduce launch overhead by combining the two stages into one cooperative CUDA kernel.

**Claim.** (unlabeled). Prediction: layer_norm_cuda: 0.799 -> 0.79 ms; total 0.799 -> 0.79 ms; because the separate launch and inter-kernel scheduling gap are removed..

**Evidence.** latency 0.799 -> 0.847 ms (0.94x vs parent 5.9); 1.9x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: fuse the statistics and normalization passes into one row-owned CUDA kernel (optimization 14). Each block handles one...

**Claim.** Any other optimizations that you think are relevant. Prediction: partial_stats_kernel + normalize_kernel: 0.76 -> 0.73 ms; total 0.799 -> 0.77 ms; because this removes the intermediate partial-statistics round trip and one kernel launch while retaining the row’s two required input passes..

**Evidence.** latency 0.799 -> 17.1 ms (0.05x vs parent 5.9); 1.9x T_SOL -> 41.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.7: 8 — merge the statistics and normalization kernels.

**Claim.** Merge low-level operations. Prediction: partial_stats_kernel + normalize_kernel` replaced by `fused_row_layer_norm: 0.82 -> 0.65 ms; total 0.82 -> 0.65 ms; because this removes the separate launch and partial-statistics traffic while improving reuse between the row’s statistics and output scans.

**Evidence.** latency 0.799 -> 17.3 ms (0.05x vs parent 5.9); 1.9x T_SOL -> 41.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: fuse final row-stat reduction into normalizekernel

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: finalize_stats_kernel + normalize_kernel: 0.59 -> 0.58 ms; total 0.8 -> 0.79 ms; because it removes a separate finalization launch and row-stat round-trip..

**Evidence.** latency 0.8 -> 0.82 ms (0.98x vs parent 5.2); 1.9x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.9: The main avoidable cost is reading each input value once for statistics and again for normalization. The proposed ker...

**Claim.** (unlabeled). Prediction: fused_layer_norm_kernel: 0.8 -> 0.5 ms; total 0.8 -> 0.5 ms; because it avoids rereading staged input rows from DRAM and removes the separate statistics and finalization launches..

**Evidence.** latency 0.8 -> 17.2 ms (0.05x vs parent 5.2); 1.9x T_SOL -> 41.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.10: merge low-level operations (optimization 17).

**Claim.** Merge low-level operations. Prediction: layer_norm forward (partial_stats + finalize + normalize): 0.8 -> 0.59 ms; total 0.8 -> 0.59 ms; because the fused kernel avoids a separate full read of the input for statistics and removes intermediate buffers and kernel launches..

**Evidence.** latency 0.8 -> 17 ms (0.05x vs parent 5.2); 1.9x T_SOL -> 41.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: Apply kernel fusion: merge finalizestatskernel into normalizekernel.

**Claim.** (unlabeled). Prediction: finalize_stats_kernel` + `normalize_kernel: 0.59 -> 0.58 ms; total 0.8 -> 0.79 ms; because this removes the standalone finalization launch and its intermediate row-statistic traffic..

**Evidence.** latency 0.8 -> 0.801 ms (1.00x vs parent 5.2); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.12: use an L2 persisting-cache window for the LayerNorm affine parameters. The normalization kernel reuses weight and bia...

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.57 -> 0.55 ms; total 0.801 -> 0.781 ms; because persisting the repeatedly reused affine parameters reduces their DRAM traffic during the memory-bound normalization pass.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 6.13: 2 — use shared memory to avoid rereading the input.

**Claim.** Use shared memory to reduce global memory bandwidth usage. Prediction: fused_shared_row_layer_norm: 0.78 -> 0.45 ms; total 0.8 -> 0.47 ms; because caching each row in shared memory removes the second DRAM read of `x`..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: Use an L2 persisting-cache window for the LayerNorm weight

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.58 -> 0.55 ms; total 0.78 -> 0.75 ms; because repeated weight reads across rows are more likely to hit in L2 rather than consume DRAM bandwidth..

**Evidence.** latency 0.801 -> 0.791 ms (1.01x vs parent 4.6); 1.9x T_SOL -> 1.9x T_SOL; largest GPU-time changes: `normalize_kernel(float const*, float const*, float const*, f` 0.57 -> 0.56 ms; `partial_stats_kernel(float const*, float*, float*, int, int)` 0.21 -> 0.21 ms; counters: normalize_kernel(const float *, const float *, const float *, const float *, const floa...: 0.56 ms, DRAM 84% of peak, SM 6%, occupancy 89%, tensor pipe 0%, L1 hit 0%, L2 hit 60%, 31 registers/thread; partial_stats_kernel(const float *, float *, float *, int, int): 0.19 ms, DRAM 92% of peak, SM 10%, occupancy 93%, tensor pipe 0%, L1 hit 0%, L2 hit 23%, 22 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.15: compilation with --usefastmath.

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.58 -> 0.57 ms; total 0.78 -> 0.77 ms; because it reduces scalar division overhead in the normalization kernel, while leaving its DRAM traffic unchanged..

**Evidence.** latency 0.801 -> 0.795 ms (1.01x vs parent 4.6); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: increase normalization-kernel parallelism

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.48 -> 0.4 ms; total 0.69 -> 0.61 ms; because the normalization grid is underfilled and each CTA currently serially handles up to eight tiles.

**Evidence.** latency 0.693 -> 0.804 ms (0.86x vs parent 6.1); 1.7x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: Plan — increase normalize-kernel parallelism by assigning one output tile to each CTA.

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.48 -> 0.4 ms; total 0.69 -> 0.61 ms; because one-tile CTAs expose more memory-level parallelism and improve the normalize kernel’s low occupancy..

**Evidence.** latency 0.693 -> 0.808 ms (0.86x vs parent 6.1); 1.7x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: Fuse the statistics and normalization kernels

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: fused layer-norm kernel: 0.69 -> 0.67 ms; total 0.69 -> 0.67 ms; because it removes the intermediate statistics traffic and one kernel launch while retaining the necessary input passes..

**Evidence.** latency 0.693 -> 4.71 ms (0.15x vs parent 6.1); 1.7x T_SOL -> 11.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: Plan — maximize occupancy in normalizekernel (optimization 4).

**Claim.** Maximize occupancy without excessive register usage. Prediction: normalize_kernel: 0.48 -> 0.43 ms; total 0.69 -> 0.64 ms; because the larger number of independent output CTAs addresses low occupancy in the normalization pass..

**Evidence.** latency 0.693 -> 0.901 ms (0.77x vs parent 6.1); 1.7x T_SOL -> 2.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.4: Increase CTA-level parallelism in normalizekernel

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.45 -> 0.41 ms; total 0.702 -> 0.66 ms; because the change reduces the long per-CTA workload that limits occupancy and bandwidth utilization..

**Evidence.** latency 0.702 -> 0.8 ms (0.88x vs parent 6.2); 1.7x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.5: The targeted change is a resident cooperative-grid layer-normalization kernel. It computes tile statistics, uses a gr...

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel: 0.67 -> 0.62 ms; total 0.702 -> 0.65 ms; because it removes the separate launch and partial-statistics staging while retaining the necessary input reads and output write..

**Evidence.** latency 0.702 -> 0.94 ms (0.75x vs parent 6.2); 1.7x T_SOL -> 2.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Plan — adjust the normalize kernel’s work granularity (optimization 8). Each CTA currently normalizes four 32,768-ele...

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: normalize_kernel: 0.45 -> 0.42 ms; total 0.702 -> 0.672 ms; because smaller per-CTA output loops expose more independent memory work to the GPU..

**Evidence.** latency 0.702 -> 3.89 ms (0.18x vs parent 6.2); 1.7x T_SOL -> 9.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: increase normalize-kernel occupancy

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.43 -> 0.39 ms; total 0.702 -> 0.66 ms; because the additional CTAs improve occupancy and hide memory latency in the dominant bandwidth-bound kernel..

**Evidence.** latency 0.702 -> 1.83 ms (0.38x vs parent 6.2); 1.7x T_SOL -> 4.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: minimize synchronization points

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.56 -> 0.53 ms; total 0.77 -> 0.73 ms; because this removes the redundant CTA-wide broadcast barriers in the reductions..

**Evidence.** latency 0.756 -> 2.37 ms (0.32x vs parent 5.3); 1.8x T_SOL -> 5.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: Plan — use fast-math compilation (1)

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: normalize_kernel: 0.56 -> 0.55 ms; total 0.756 -> 0.746 ms; because faster approximate arithmetic trims some instruction cost, though DRAM bandwidth remains the dominant bottleneck.

**Evidence.** latency 0.756 -> 3.21 ms (0.24x vs parent 5.3); 1.8x T_SOL -> 7.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: cache and reuse the row statistics across more output tiles.

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.56 -> 0.52 ms; total 0.756 -> 0.716 ms; because fewer CTAs redundantly reduce and reload each row’s partial statistics.

**Evidence.** latency 0.756 -> 2.18 ms (0.35x vs parent 5.3); 1.8x T_SOL -> 5.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: minimize global memory accesses by computing each row’s final statistics once.

**Claim.** Minimize global memory accesses. Prediction: normalize_kernel: 0.56 -> 0.55 ms; total 0.77 -> 0.76 ms; because repeated per-group reads and reductions of each row’s partial statistics are removed..

**Evidence.** latency 0.756 -> 1.15 ms (0.66x vs parent 5.3); 1.8x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: The main opportunity is to keep each row’s values on chip between the statistics and normalization passes. The kernel...

**Claim.** (unlabeled). Prediction: row_layer_norm_kernel (replacing partial_stats_kernel + normalize_kernel): 0.76 -> 0.52 ms; total 0.76 -> 0.52 ms; because shared-memory row retention reduces repeat DRAM reads while removing partial-statistics scratch traffic and a kernel launch.

**Evidence.** latency 0.791 -> 29.1 ms (0.03x vs parent 6.14); 1.9x T_SOL -> 70.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: Apply optimization 2: fuse the statistics and normalization kernels. Replace partialstatskernel and normalizekernel w...

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: partial_stats_kernel + normalize_kernel: 0.76 -> 0.45 ms; total 0.791 -> 0.49 ms; because the fused kernel removes the second global read of x and the separate partial-statistics launch..

**Evidence.** latency 0.791 -> 22.8 ms (0.03x vs parent 6.14); 1.9x T_SOL -> 55.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.14: The selected optimization is explicit cache-pollution control: mark the bulk input reads and output writes as streami...

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.56 -> 0.52 ms; total 0.76 -> 0.72 ms; because streaming cache hints reduce cache pollution from bulk input/output traffic and help preserve reusable parameter data in L2.

**Evidence.** latency 0.791 -> 0.803 ms (0.99x vs parent 6.14); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: Minimize global memory accesses.

**Claim.** Minimize global memory accesses. Prediction:  fused layer-norm operation: 0.76 -> 0.5 ms; total 0.76 -> 0.5 ms; because it removes the extra global read of `x` used for partial statistics..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.0: 3 — tile operations for better GPU utilization.

**Claim.** Tile operations for optimal cache utilization. Prediction: normalize_kernel: 0.48 -> 0.43 ms; total 0.69 -> 0.64 ms; because smaller output tiles expose more CTAs and improve memory-system utilization at the current low occupancy.

**Evidence.** latency 0.693 -> 3.83 ms (0.18x vs parent 6.1); 1.7x T_SOL -> 9.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: Apply optimization 6: tile the normalization work more finely. normalizekernel currently assigns eight 32,768-element...

**Claim.** Tile operations for optimal cache utilization. Prediction: normalize_kernel: 0.48 -> 0.39 ms; total 0.69 -> 0.6 ms; because finer-grained tiles expose more parallel CTAs and improve utilization in the currently low-occupancy normalization kernel..

**Evidence.** latency 0.693 -> 3.79 ms (0.18x vs parent 6.1); 1.7x T_SOL -> 9.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: 2 — minimize global memory accesses.

**Claim.** Minimize global memory accesses. Prediction: fused row-normalization kernel: 0.69 -> 0.43 ms; total 0.69 -> 0.43 ms; because it removes the second DRAM read of `x` and intermediate partial-stat traffic, bringing execution close to the 0.41 ms bandwidth floor.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.3: Plan — optimize the normalization kernel’s block-level work assignment

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.48 -> 0.42 ms; total 0.69 -> 0.63 ms; because assigning one tile per CTA increases available parallelism and addresses the normalization kernel’s low occupancy..

**Evidence.** latency 0.693 -> 0.846 ms (0.82x vs parent 6.1); 1.7x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.4: Plan — tune tile granularity while keeping normalization work per CTA constant. Increase kTileSize from 32,768 to 65,...

**Claim.** (unlabeled). Prediction: partial_stats_kernel + normalize_kernel: 0.62 -> 0.6 ms; total 0.702 -> 0.68 ms; because it reduces partial-statistics reduction and CTA scheduling overhead without changing the required data movement..

**Evidence.** latency 0.702 -> 0.726 ms (0.97x vs parent 6.2); 1.7x T_SOL -> 1.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: maximize occupancy (optimization 9) by reducing the normalization work per CTA.

**Claim.** Maximize occupancy without excessive register usage. Prediction: normalize_kernel: 0.45 -> 0.4 ms; total 0.7 -> 0.65 ms; because the change reduces long per-CTA tile residency and exposes more parallel memory work..

**Evidence.** latency 0.702 -> 0.831 ms (0.84x vs parent 6.2); 1.7x T_SOL -> 2.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: Capture the forward pass in a CUDA Graph

**Claim.** (unlabeled). Prediction: layer_norm_cuda` forward launch sequence: 0.702 -> 0.67 ms; total 0.702 -> 0.67 ms; because CUDA Graph replay removes most per-call host dispatch overhead while leaving the bandwidth-bound kernels unchanged..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.8: 1 — minimize global-memory accesses by fusing statistics and normalization for each row.

**Claim.** Minimize global memory accesses. Prediction: partial_stats_kernel` + `normalize_kernel` -> fused row LayerNorm kernel: 0.77 -> 0.45 ms; total 0.756 -> 0.45 ms; because it removes the separate statistics pass and the redundant global read of `x`..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: Plan — optimization 9: merge the statistics and normalization kernels

**Claim.** Merge high-level operations. Prediction: partial_stats_kernel + normalize_kernel: 0.77 -> 0.45 ms; total 0.77 -> 0.45 ms; because the fused kernel avoids rereading the input tensor and removes the partial-statistics pass..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.10: fuse kernels (5).

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: partial_stats_kernel + normalize_kernel: 0.77 -> 0.46 ms; total 0.756 -> 0.46 ms; because fusion removes a full global-memory read of `x` and one kernel launch..

**Evidence.** latency 0.756 -> 17 ms (0.04x vs parent 5.3); 1.8x T_SOL -> 41.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.11: Apply optimization 15: reduce global-memory passes by fusing the row statistics and normalization work.

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: partial_stats_kernel + normalize_kernel: 0.77 -> 0.6 ms; total 0.77 -> 0.6 ms; because staging each row in shared memory removes the second global read of the input and the partial-statistics traffic.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.12: compilation flags (--usefastmath). The two kernels already use -O3, so make only this compiler change: add "--usefast...

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.56 -> 0.55 ms; total 0.791 -> 0.78 ms; because it reduces strict-precision arithmetic overhead while leaving the dominant DRAM traffic unchanged.

**Evidence.** latency 0.791 -> 0.863 ms (0.92x vs parent 6.14); 1.9x T_SOL -> 2.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: apply optimization 2 — use the L2 persisting window for the input reused by both kernels

**Claim.** Use L2 persisting cache window to keep frequently reused tensors resident in L2. Prediction: normalize_kernel: 0.56 -> 0.54 ms; total 0.791 -> 0.771 ms; because part of the repeated input read can be served from L2 rather than DRAM.

**Evidence.** latency 0.791 -> 1.08 ms (0.73x vs parent 6.14); 1.9x T_SOL -> 2.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: The main opportunity left is L2 eviction policy. The input is read once for statistics and again for normalization, w...

**Claim.** (unlabeled). Prediction: normalize_kernel: 0.56 -> 0.54 ms; total 0.76 -> 0.74 ms; because streaming activation and output accesses are less likely to evict the repeatedly reused affine parameters from L2.

**Evidence.** latency 0.791 -> 0.796 ms (0.99x vs parent 6.14); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: The two kernels are already close to the DRAM limit, so eliminating the input reread is not possible without changing...

**Claim.** (unlabeled). Prediction: fused_layer_norm_kernel: 0.76 -> 0.75 ms; total 0.791 -> 0.78 ms; because it removes the separate kernel launch and launch-boundary synchronization while retaining the unavoidable memory traffic.

**Evidence.** latency 0.791 -> 0.796 ms (0.99x vs parent 6.14); 1.9x T_SOL -> 1.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
