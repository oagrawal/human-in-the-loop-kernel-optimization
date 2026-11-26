# Why each kernel change worked (or didn't): Prob(kb-level1, 88)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.389 ms (0.0 GFLOP, 537 MB, memory-bound).

Best kernel 6.0: 0.412 ms = 94% of speed of light.

Verdicts: confirmed 10, failed 26, refuted 80.

## Changes

### 1.2: fuse GELU into one inline CUDA kernel (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.594 ms (5.98x vs parent 0); 9.1x T_SOL -> 1.5x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `gelu_kernel(float const*, float*, long)` 0.00 -> 0.60 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; counters: gelu_kernel(const float *, float *, long): 0.40 ms, DRAM 84% of peak, SM 39%, occupancy 85%, tensor pipe 2%, L1 hit 0%, L2 hit 62%, 16 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.9: The GELU operation is already implemented as an inline CUDA kernel, so there is no remaining PyTorch GELU operation t... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.594 -> 0.413 ms (1.44x vs parent 1.2); 1.5x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel(float const*, float*, long)` 0.60 -> 0.00 ms; `gelu_vectorized_kernel(float const*, float*, long)` 0.00 -> 0.39 ms; counters: gelu_vectorized_kernel(const float *, float *, long): 0.37 ms, DRAM 90% of peak, SM 30%, occupancy 87%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 27 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 6.0: The kernel already uses float4 accesses and runs at essentially the stated DRAM speed-of-light limit. The one low-ris... (best path)

**Claim.** (unlabeled). Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because DRAM bandwidth already sets the kernel at approximately the 0.39 ms speed-of-light floor, leaving no substantial bottleneck for faster `tanhf` to remove..

**Evidence.** latency 0.413 -> 0.412 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_vectorized_kernel(float const*, float*, long)` 0.39 -> 0.39 ms; counters: gelu_vectorized_kernel(const float *, float *, long): 0.37 ms, DRAM 89% of peak, SM 14%, occupancy 92%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 18 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.0: The PyTorch expression launches several elementwise kernels and writes intermediate tensors. The implementation below...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.42 ms (8.45x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; counters: gelu_vec4_kernel(const float4 *, float4 *, long): 0.38 ms, DRAM 88% of peak, SM 35%, occupancy 71%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 33 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.1: Fuse GELU into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.441 ms (8.05x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; counters: gelu_kernel(const float *, float *, long): 0.39 ms, DRAM 87% of peak, SM 34%, occupancy 94%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: fuse the GELU expression into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.0: The only listed optimization is to implement the GELU operation as an inline CUDA kernel. The supplied code already d...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.42 -> 0.423 ms (0.99x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.1: Use the listed inline-CUDA optimization for GELU: keep the operation fused in the custom CUDA kernel, but replace the...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.42 -> 0.416 ms (1.01x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_vec4_kernel(float4 const*, float4*, long)` 0.41 -> 0.40 ms; counters: gelu_vec4_kernel(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 14%, occupancy 87%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.2: The dominant cost is the required input read and output write: the kernel is already near the stated DRAM-bandwidth l...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.42 -> 0.415 ms (1.01x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_vec4_kernel(float4 const*, float4*, long)` 0.41 -> 0.39 ms; counters: gelu_vec4_kernel(const float4 *, float4 *, long): 0.37 ms, DRAM 89% of peak, SM 14%, occupancy 87%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.3: The workload is already a custom inline CUDA kernel, so there is no remaining PyTorch GELU operation to convert. I wo...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.42 -> 0.425 ms (0.99x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.4: Plan — use the inline CUDA implementation for the fused GELU. Keep the operation in one custom kernel, but process al...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.441 -> 0.425 ms (1.04x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.5: The workload is already fused into an inline CUDA kernel, so the listed optimization is already present in the origin...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.441 -> 0.428 ms (1.03x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.6: The selected optimization is to keep GELU as a fused inline CUDA operation, while using float4 loads and stores for a...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.441 -> 0.429 ms (1.03x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.7: Plan — apply optimization 1 by keeping GELU in inline CUDA C++ and improving its memory access. The existing kernel a...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.441 -> 0.428 ms (1.03x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.8: Keep GELU as one fused inline CUDA operation, but process four adjacent float32 values per thread using aligned float...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.594 -> 0.423 ms (1.40x vs parent 1.2); 1.5x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.10: Use the selected optimization—implementing the operation in inline CUDA C++—as a fused, four-element-per-thread GELU ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.594 -> 0.6 ms (0.99x vs parent 1.2); 1.5x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.11: Plan — apply the inline-CUDA optimization: Keep GELU fused into one custom kernel, but process the aligned bulk of th...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.12: Replace the sequence of separate PyTorch elementwise operations with one inline CUDA kernel. Each thread loads four c...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.422 ms (8.41x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.13: Fuse the pow, multiply, add, tanh, and final multiply operations into one custom CUDA kernel. Each element is read on...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.414 ms (8.57x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.58 -> 0.00 ms; counters: gelu_kernel(const float *, float *, long): 0.37 ms, DRAM 90% of peak, SM 14%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 16 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.14: Replace the separate PyTorch elementwise operations—power, multiply, add, tanh, and the final multiply—with one fused...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.416 ms (8.53x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.15: Fuse the GELU expression into one inline CUDA kernel. The original forward launches separate kernels for pow, multipl...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.43 ms (8.26x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: Plan — apply optimization 1, use a faster CUDA math intrinsic. In geluone, replace tanhf(...) with tanhf(...); leave ...

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: gelu_vectorized_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because this trims the slower tanhf instruction path, though DRAM traffic remains the limiting cost.

**Evidence.** latency 0.413 -> 0.416 ms (0.99x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.1: Apply optimization 1: enable CUDA fast math. Keep the existing kernel and its float4 loads/stores unchanged; add "--u...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_vectorized_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because fast math trims per-element tanhf cost while DRAM traffic remains the limiting bottleneck..

**Evidence.** latency 0.413 -> 0.415 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: Apply optimization 2: compile with fast math. The existing kernel already uses float4 loads and stores, so changing i...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_vectorized_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because the faster tanh approximation reduces per-element math overhead slightly while DRAM traffic remains the bottleneck.

**Evidence.** latency 0.413 -> 0.414 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.3: CUDA graph replay (optimization 17).

**Claim.** Use CUDA graph capture. Prediction: gelu_cuda` invocation: 0.413 -> 0.398 ms; total 0.413 -> 0.398 ms; because CUDA graph replay reduces repeated host launch-dispatch overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.4: The kernel already uses -O3, --usefastmath, and coalesced float4 loads and stores. The only selected change is grid-s...

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.414 ms; because grid-stride looping can trim excess CTA scheduling, but the compulsory DRAM traffic already sets the 0.39 ms floor..

**Evidence.** latency 0.414 -> 0.421 ms (0.98x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.5: Apply optimization 9: increase per-thread vectorization. The kernel already uses float4, so retain its aligned 16-byt...

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.414 ms; because the kernel is already at the memory-bandwidth limit and vectorization does not reduce DRAM traffic**.

**Evidence.** latency 0.414 -> 0.545 ms (0.76x vs parent 2.13); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.6: increase per-thread vectorization to reduce CTA and indexing overhead

**Claim.** Classical compiler optimizations. Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.414 -> 0.413 ms; because processing eight values per thread modestly reduces CTA scheduling and indexing overhead, while DRAM traffic remains the bottleneck.

**Evidence.** latency 0.414 -> 0.547 ms (0.76x vs parent 2.13); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.7: 1. Reduce PyTorch/CUDA launch overhead.

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_cuda` launch overhead: 0.024 -> 0.01 ms; total 0.414 -> 0.4 ms; because graph replay reduces repeated host-side kernel launch setup while the kernel itself is already near the DRAM bandwidth limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.8: CUDA graph replay

**Claim.** (unlabeled). Prediction: CUDA launch/dispatch (graph replay): 0.025 -> 0.01 ms; total 0.415 -> 0.4 ms; because it removes repeated host/runtime kernel-launch submission overhead while preserving the already bandwidth-bound 0.39 ms kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.9: The kernel is already at the stated DRAM-bandwidth floor: its 0.39 ms profile time matches the 0.39 ms speed-of-light...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.39 -> 0.39 ms; total 0.415 -> 0.415 ms; because four-way unrolling trims loop-control overhead, but compulsory DRAM traffic already sets the runtime floor.

**Evidence.** latency 0.415 -> 0.423 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.10: CUDA Graph capture/replay (18). The kernel already moves data at close to the stated DRAM limit, so changing its math...

**Claim.** Use CUDA graph capture. Prediction: gelu_vec4_kernel invocation launch overhead: 0.025 -> 0.003 ms; total 0.415 -> 0.393 ms; because CUDA graph replay reduces per-call launch setup while the kernel remains near the DRAM bandwidth limit..

**Evidence.** latency 0.415 -> 5.42 ms (0.08x vs parent 2.2); 1.1x T_SOL -> 13.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.11: CUDA graph capture (13).

**Claim.** Use CUDA graph capture. Prediction: gelu_forward host launch path: 0.025 -> 0.005 ms; total 0.415 -> 0.395 ms; because CUDA-graph replay removes most host submission overhead while the DRAM-bound 0.39 ms kernel remains essentially unchanged.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 3.12: The kernel already coalesces vectorized accesses, and the profile shows that DRAM bandwidth—not launch overhead or ar...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.4 -> 0.392 ms; total 0.416 -> 0.408 ms; because streaming cache hints reduce cache allocation and eviction overhead for data with no reuse while DRAM traffic remains the bottleneck.

**Evidence.** latency 0.416 -> 0.426 ms (0.98x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.13: improve cache utilization for the write-only output. The kernel already uses coalesced float4 accesses, and DRAM band...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because evict-first output stores may reduce L2 pollution and preserve useful input lines, while the kernel is already close to the DRAM bandwidth limit..

**Evidence.** latency 0.416 -> 2.56 ms (0.16x vs parent 2.1); 1.1x T_SOL -> 6.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: Plan — use a CUDA primitive with the GELU sigmoid identity

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_vec4_kernel: 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because it removes redundant per-element tanh postprocessing while the kernel remains primarily DRAM-bound.

**Evidence.** latency 0.416 -> 0.416 ms (1.00x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.15: increase per-thread work while keeping the existing vectorized access pattern

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel(float4 const*, float4*, long): 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because processing two vectors per thread amortizes grid-stride loop control while DRAM bandwidth remains the dominant bottleneck.

**Evidence.** latency 0.416 -> 0.423 ms (0.98x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.0: 1. Reduce launch overhead.

**Claim.** Reduce PyTorch launch overhead. Prediction: GELU host dispatch/launch overhead: 0.023 -> 0.015 ms; total 0.413 -> 0.405 ms; because CUDA Graph replay reduces host launch overhead while the DRAM-bound kernel remains unchanged..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.1: enable fast CUDA math

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.41 ms; because the approximate tanh path reduces residual math cost while the DRAM-bound kernel limits the possible gain.

**Evidence.** latency 0.413 -> 0.415 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_vectorized_kernel(float const*, float*, long)` 0.39 -> 0.39 ms; counters: gelu_vectorized_kernel(const float *, float *, long): 0.37 ms, DRAM 89% of peak, SM 14%, occupancy 92%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 18 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: Plan — minimize divergent/control-flow overhead

**Claim.** Minimize divergent branches within warps. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because the kernel is already DRAM-bandwidth-bound near the stated roofline, leaving little control-flow overhead to remove.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.3: grid-stride loops

**Claim.** (unlabeled). Prediction: gelu_grid_stride_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because it reduces excess CTA scheduling while mandatory DRAM traffic already places the kernel at the stated bandwidth floor..

**Evidence.** latency 0.413 -> 0.441 ms (0.94x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.4: 13 — streaming-store cache policy

**Claim.** Classical compiler optimizations. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.41 ms; because the streaming hint can reduce L2 cache pollution from write-only output, while compulsory DRAM traffic remains the bottleneck.

**Evidence.** latency 0.414 -> 0.417 ms (0.99x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: 7 — further vectorize the existing kernel.

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.414 ms; because the required DRAM traffic already sets the measured speed-of-light limit..

**Evidence.** latency 0.414 -> 0.545 ms (0.76x vs parent 2.13); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.6: 1. Reduce PyTorch launch overhead.

**Claim.** Reduce PyTorch launch overhead. Prediction: ModelNew.forward: 0.414 -> 0.408 ms; total 0.414 -> 0.408 ms; because CUDA Graph replay reduces per-call host-side launch and dispatch overhead while the kernel is already near the DRAM-bandwidth limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.7: Optimization 4: increase the per-thread work with compile-time unrolling. The current kernel handles one float4 per t...

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.41 ms; because unrolling trims per-thread control overhead, while DRAM bandwidth remains the dominant bottleneck..

**Evidence.** latency 0.414 -> 0.564 ms (0.73x vs parent 2.13); 1.1x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.8: increase per-thread vector work

**Claim.** (unlabeled). Prediction: gelu_vec8_kernel: 0.39 -> 0.39 ms; total 0.415 -> 0.415 ms; because the remaining bottleneck is DRAM traffic already at the stated speed-of-light limit, leaving no credible bandwidth-bound speedup to predict..

**Evidence.** latency 0.415 -> 0.568 ms (0.73x vs parent 2.2); 1.1x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.9: CUDA fast-math compilation. Keep the existing float4 kernel and launch configuration unchanged, and add --usefastmath...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.37 -> 0.366 ms; total 0.415 -> 0.411 ms; because faster floating-point lowering slightly reduces arithmetic overhead, while the DRAM-bound data movement remains the dominant cost..

**Evidence.** latency 0.415 -> 0.422 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.10: 15 — increase per-thread vectorization

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_vec4_kernel: 0.39 -> 0.385 ms; total 0.415 -> 0.41 ms; because paired vector processing reduces loop overhead and exposes more memory-level parallelism while retaining coalesced accesses.

**Evidence.** latency 0.415 -> 0.422 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.11: 24 — capture the launch in a CUDA graph.

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_forward: 0.415 -> 0.4 ms; total 0.415 -> 0.4 ms; because graph replay reduces repeated CPU/driver launch overhead while the kernel is already near the DRAM bandwidth limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.12: Plan — optimization 7: increase per-thread vector work

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_vec4_kernel: 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because paired per-thread work reduces loop/index overhead while the required DRAM traffic remains the bottleneck.

**Evidence.** latency 0.416 -> 0.631 ms (0.66x vs parent 2.1); 1.1x T_SOL -> 1.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.13: use CUDA Graph capture to reduce launch-submission overhead

**Claim.** Use CUDA graph capture. Prediction: gelu_vec4_kernel launch/dispatch overhead: 0.016 -> 0.002 ms; total 0.416 -> 0.402 ms; because CUDA Graph replay reduces repeated host-side launch submission overhead while leaving the DRAM-bound kernel unchanged.

**Evidence.** latency 0.416 -> 2.88 ms (0.14x vs parent 2.1); 1.1x T_SOL -> 7.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: Apply optimization 5: loop unrolling. Keep the existing float4 loads/stores, GELU calculation, launch dimensions, and...

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_vec4_kernel: 0.4 -> 0.39 ms; total 0.416 -> 0.406 ms; because four-way unrolling reduces loop overhead and exposes more independent global-memory requests in an already bandwidth-bound kernel..

**Evidence.** latency 0.416 -> 0.425 ms (0.98x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: 6 — loop unrolling. Each thread processes multiple float4 elements through a grid-stride loop. Unrolling that loop by...

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_vec4_kernel: 0.4 -> 0.397 ms; total 0.416 -> 0.413 ms; because unrolling trims loop-control overhead while the dominant DRAM traffic remains unchanged..

**Evidence.** latency 0.416 -> 0.42 ms (0.99x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: Plan — apply optimization 17: reuse the output tensor

**Claim.** Pre-allocate input and output tensors during graph initialization and reuse them. Prediction: gelu_cuda` output allocation: 0.023 -> 0.018 ms; total 0.413 -> 0.408 ms; because reusing the output removes some per-call allocator overhead while the kernel is already near the DRAM bandwidth limit..

**Evidence.** latency 0.413 -> 0.42 ms (0.98x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.1: Plan — use CUDA’s fast tanh intrinsic (optimization 19)

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms.

**Evidence.** latency 0.413 -> 0.415 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.2: 3 — tune the CUDA block size

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because DRAM traffic is already at the 0.39 ms roofline, so occupancy-only tuning cannot remove the dominant bottleneck.

**Evidence.** latency 0.413 -> 0.413 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: grid-stride loops

**Claim.** (unlabeled). Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.41 ms; because capping excess CTAs reduces scheduling overhead while the kernel remains DRAM-bandwidth-bound.

**Evidence.** latency 0.413 -> 0.438 ms (0.94x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.4: vectorize more work per thread.

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.414 -> 0.413 ms; because it reduces per-element indexing overhead while retaining the same coalesced, minimum-traffic memory accesses..

**Evidence.** latency 0.414 -> 0.534 ms (0.78x vs parent 2.13); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.5: use streaming/evict-first stores for the output

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.385 ms; total 0.414 -> 0.409 ms; because evict-first output stores reduce L2 pollution from output lines that are not reused while preserving more useful input lines..

**Evidence.** latency 0.414 -> 0.414 ms (1.00x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: tune the block size (optimization 7)

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_kernel: 0.39 -> 0.385 ms; total 0.414 -> 0.409 ms; because it reduces CTA scheduling overhead while preserving the same coalesced DRAM traffic..

**Evidence.** latency 0.414 -> 0.413 ms (1.00x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel(float const*, float*, long)` 0.39 -> 0.39 ms; counters: gelu_kernel(const float *, float *, long): 0.37 ms, DRAM 90% of peak, SM 14%, occupancy 89%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 16 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.7: reduce per-call CUDA launch overhead with a CUDA Graph.

**Claim.** (unlabeled). Prediction: GELU launch/dispatch overhead: 0.024 -> 0.018 ms; total 0.414 -> 0.408 ms; because CUDA Graph replay reduces repeated launch submission overhead outside the bandwidth-bound kernel..

**Evidence.** latency 0.414 -> 0.415 ms (1.00x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.8: 7 — tune the CUDA block size.

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_vec4_kernel: 0.39 -> 0.39 ms; total 0.415 -> 0.415 ms; because DRAM traffic already puts the kernel at the stated bandwidth-bound speed-of-light limit..

**Evidence.** latency 0.415 -> 0.417 ms (1.00x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: loop unrolling (7)

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_vec4_kernel: 0.39 -> 0.39 ms; total 0.415 -> 0.415 ms; because the kernel is already DRAM-bandwidth-bound at the stated lower limit, so unrolling cannot reduce its mandatory global-memory traffic..

**Evidence.** latency 0.415 -> 0.422 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: The kernel already has coalesced float4 accesses, and its DRAM utilization is close to peak, so there is little headr...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.39 -> 0.385 ms; total 0.415 -> 0.41 ms; because streaming output stores may reduce L2 cache pollution from one-use output lines..

**Evidence.** latency 0.415 -> 0.426 ms (0.97x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: 5 — choose a larger block size.

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_vec4_kernel: 0.39 -> 0.39 ms; total 0.415 -> 0.415 ms; because the kernel is already DRAM-bound at the stated 0.39 ms floor, leaving only negligible CTA and loop overhead to remove..

**Evidence.** latency 0.415 -> 0.424 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.12: Plan — apply optimization 1: enable fast CUDA math. Keep the vectorized kernel, launch configuration, and memory acce...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_vec4_kernel: 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because fast-math instruction selection trims some per-element arithmetic overhead, while the near-saturated DRAM traffic remains the limiting bottleneck..

**Evidence.** latency 0.416 -> 0.421 ms (0.99x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.13: 4 — use registers more efficiently

**Claim.** Use registers efficiently; avoid register spilling. Prediction: gelu_vec4_kernel: 0.4 -> 0.395 ms; total 0.416 -> 0.411 ms; because shorter live ranges may reduce register pressure and help hide residual DRAM latency.

**Evidence.** latency 0.416 -> 0.421 ms (0.99x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.14: 15 — CUDA Graph replay to reduce per-call launch overhead.

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_forward` launch/setup path: 0.016 -> 0.01 ms; total 0.416 -> 0.41 ms; because CUDA Graph replay reduces per-call host launch overhead while the DRAM-bound kernel time remains essentially unchanged.

**Evidence.** latency 0.416 -> 0.422 ms (0.99x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.15: tune the output store cache policy. The kernel already uses float4 loads and stores, and its 89% DRAM utilization lea...

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.4 -> 0.39 ms; total 0.416 -> 0.406 ms; because evict-first output stores reduce L2 pollution while preserving useful cached input data..

**Evidence.** latency 0.416 -> 0.426 ms (0.98x vs parent 2.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.1: capture the existing GELU launch in a CUDA Graph

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_cuda` launch overhead: 0.023 -> 0.003 ms; total 0.413 -> 0.393 ms; because CUDA Graph replay removes most repeated host/driver launch setup while the DRAM-bound kernel remains unchanged..

**Evidence.** latency 0.413 -> 2.39 ms (0.17x vs parent 2.9); 1.1x T_SOL -> 6.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.2: 14 — preallocate and reuse the output tensor.

**Claim.** Pre-allocate input and output tensors during graph initialization and reuse them. Prediction: gelu_cuda_out` forward path: 0.413 -> 0.41 ms; total 0.413 -> 0.41 ms; because reusing the output buffer reduces per-call allocation overhead while the DRAM-bound kernel remains near its 0.39 ms lower limit..

**Evidence.** latency 0.413 -> 0.42 ms (0.98x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.3: 8 — pre-allocate and reuse the output tensor.

**Claim.** Pre-allocate input and output tensors during graph initialization and reuse them. Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.409 ms; because it removes repeated output-allocation overhead while the kernel remains DRAM-bound near the 0.39 ms floor.

**Evidence.** latency 0.413 -> 0.419 ms (0.99x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: CUDA graph capture (16)

**Claim.** Use CUDA graph capture. Prediction: gelu call host dispatch: 0.023 -> 0.005 ms; total 0.413 -> 0.395 ms; because graph replay reduces per-call Python and CUDA launch overhead while the 0.390 ms memory-bound kernel remains essentially unchanged.

**Evidence.** latency 0.413 -> 2.49 ms (0.17x vs parent 5.6); 1.1x T_SOL -> 6.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: capture and replay the GELU call with a CUDA graph

**Claim.** (unlabeled). Prediction: gelu_kernel launch path (host overhead): 0.023 -> 0.01 ms; total 0.413 -> 0.4 ms; because CUDA graph replay reduces per-call Python/CUDA submission overhead while the already bandwidth-saturated kernel remains about 0.39 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.6: The useful target is the host-side launch path, not the kernel’s memory traffic: the kernel is already at the stated ...

**Claim.** (unlabeled). Prediction: GELU host launch path: 0.023 -> 0.003 ms; total 0.413 -> 0.393 ms; because CUDA Graph replay reduces repeated host-side kernel-launch submission overhead while the bandwidth-bound kernel remains near its 0.39 ms limit.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.7: loop unrolling (5). The current kernel handles one float4 per thread. I would have each thread handle two float4 chun...

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_kernel: 0.39 -> 0.38 ms; total 0.413 -> 0.403 ms; because additional independent loads per thread reduce memory-latency bubbles that keep DRAM below peak bandwidth..

**Evidence.** latency 0.413 -> 0.417 ms (0.99x vs parent 5.6); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: Apply optimization 2: reduce launch overhead with CUDA Graph replay. The kernel already accounts for essentially all ...

**Claim.** Reduce PyTorch launch overhead. Prediction: CUDA kernel launch/dispatch overhead: 0.024 -> 0.008 ms; total 0.414 -> 0.398 ms; because graph replay removes most per-call host-side kernel launch overhead while the kernel itself remains at the bandwidth limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.9: The kernel already performs aligned float4 loads and stores, and the profile shows DRAM at 90% of peak with essential...

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.414 -> 0.414 ms; because bypassing unproductive L1 lookups and reducing cache pollution cannot remove the compulsory DRAM traffic that already sets the bandwidth floor.

**Evidence.** latency 0.414 -> 0.413 ms (1.00x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel(float const*, float*, long)` 0.39 -> 0.39 ms; counters: gelu_kernel(const float *, float *, long): 0.38 ms, DRAM 89% of peak, SM 14%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 57%, 16 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.10: reuse the output allocation (optimization 16)

**Claim.** Pre-allocate input and output tensors during graph initialization and reuse them. Prediction: ModelNew.forward: 0.414 -> 0.408 ms; total 0.414 -> 0.408 ms; because reusing the output buffer removes per-call allocation overhead while the DRAM-bound kernel is already at the 0.39 ms floor.

**Evidence.** latency 0.414 -> 0.414 ms (1.00x vs parent 2.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: 14, CUDA graph capture.

**Claim.** Use CUDA graph capture. Prediction: gelu host dispatch: 0.024 -> 0.021 ms; total 0.414 -> 0.411 ms; because CUDA graph replay reduces per-call launch overhead while the kernel remains DRAM-bandwidth-bound..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.12: capture the custom GELU launch in a CUDA Graph

**Claim.** (unlabeled). Prediction: GELU forward: 0.415 -> 0.395 ms; total 0.415 -> 0.395 ms; because CUDA Graph replay removes most per-call Python and driver launch overhead outside the 0.39 ms memory-bound kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.13: Capture the GELU launch in a CUDA Graph

**Claim.** (unlabeled). Prediction: GELU forward launch path: 0.415 -> 0.395 ms; total 0.415 -> 0.395 ms; because CUDA Graph replay reduces host-side launch overhead while preserving the existing near-bandwidth-limit kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: choose a larger block size (6)

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_vec4_kernel: 0.39 -> 0.38 ms; total 0.415 -> 0.405 ms; because the larger blocks reduce grid-stride loop-control overhead while the coalesced memory stream remains close to the DRAM bandwidth limit.

**Evidence.** latency 0.415 -> 0.422 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.15: enable CUDA fast math

**Claim.** (unlabeled). Prediction: gelu_vec4_kernel: 0.39 -> 0.389 ms; total 0.415 -> 0.414 ms; because fast-math compilation may trim residual arithmetic overhead, though DRAM traffic remains the dominant bottleneck..

**Evidence.** latency 0.415 -> 0.422 ms (0.98x vs parent 2.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: hoist the alignment test out of the kernel

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.412 -> 0.411 ms; because it removes the repeated per-thread alignment test while DRAM traffic remains the bottleneck..

**Evidence.** latency 0.415 -> 0.415 ms (1.00x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: 16 — CUDA Graph capture.

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_cuda` host launch/dispatch: 0.022 -> 0.005 ms; total 0.412 -> 0.395 ms; because CUDA Graph replay reduces per-call host-side kernel launch overhead..

**Evidence.** latency 0.415 -> 0.416 ms (1.00x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: 3 — use a grid-stride loop. The existing kernel launches one CTA per 1,024 elements, producing tens of thousands of C...

**Claim.** Use grid-stride loops. Prediction: ModelNew.forward: 0.412 -> 0.405 ms; total 0.412 -> 0.405 ms; because the capped grid reduces excess CTA scheduling while preserving the bandwidth-bound work..

**Evidence.** latency 0.415 -> 0.435 ms (0.95x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: capture and replay the GELU launch with CUDA Graphs (optimization 9).

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: CUDA-graph-replayed `gelu_cuda` invocation: 0.412 -> 0.395 ms; total 0.412 -> 0.395 ms; because graph replay reduces host-side launch and dispatch overhead while the kernel remains near the DRAM-bandwidth limit.**.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.4: replace the slower tanhf path with CUDA’s fast approximate intrinsic

**Claim.** (unlabeled). Prediction: gelu_vectorized_kernel: 0.39 -> 0.38 ms; total 0.413 -> 0.403 ms; because the faster tanh intrinsic reduces math instruction latency while preserving the existing bandwidth-efficient access pattern.

**Evidence.** latency 0.413 -> 0.413 ms (1.00x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.5: The kernel is already close to the DRAM bandwidth limit, so there is little headroom to remove. This version targets ...

**Claim.** (unlabeled). Prediction: gelu_streaming_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because the measured kernel is already near the DRAM bandwidth floor, leaving little removable bottleneck.

**Evidence.** latency 0.413 -> 0.423 ms (0.98x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Apply optimization 20: CUDA Graph capture and replay. The kernel already uses coalesced float4 accesses and achieves ...

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_cuda call: 0.413 -> 0.392 ms; total 0.413 -> 0.392 ms; because CUDA Graph replay reduces per-call launch overhead while the bandwidth-bound kernel remains near the DRAM limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.7: Apply optimization 11: CUDA graph capture. The kernel already uses float4 accesses, and the profile shows it is near ...

**Claim.** Use CUDA graph capture. Prediction: CUDA graph replay dispatch: 0.023 -> 0.02 ms; total 0.413 -> 0.41 ms; because it reduces repeated host-side kernel launch overhead while the GPU kernel remains DRAM-bandwidth-bound..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.8: The kernel already fuses GELU into one pass and is close to the DRAM roofline, so the remaining opportunity is small....

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.385 ms; total 0.413 -> 0.408 ms; because the larger per-thread work amortizes index and control overhead while retaining the same coalesced memory traffic near the DRAM limit.

**Evidence.** latency 0.413 -> 0.545 ms (0.76x vs parent 5.6); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: Apply optimization 6: use wider per-thread work. The kernel already uses float4 loads and stores, so preserve those v...

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_kernel (rounded): 0.39 -> 0.39 ms; total 0.413 -> 0.41 ms; because per-thread indexing and CTA scheduling are amortized over more elements while DRAM traffic remains the bottleneck.

**Evidence.** latency 0.413 -> 0.534 ms (0.77x vs parent 5.6); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: Plan — use grid-stride loops

**Claim.** Use grid-stride loops. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.41 ms; because fewer CTAs trim scheduling overhead while preserving the coalesced, bandwidth-bound memory stream.

**Evidence.** latency 0.413 -> 0.435 ms (0.95x vs parent 5.6); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: CUDA Graph capture/replay (optimization 20).

**Claim.** Use CUDA graph capture. Prediction: GELU forward invocation: 0.413 -> 0.394 ms; total 0.413 -> 0.394 ms; because CUDA Graph replay reduces host/driver launch overhead while the kernel already runs near the DRAM bandwidth limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.12: The original kernel already uses coalesced 128-bit loads and stores, streaming cache hints, and reaches 89% of peak D...

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because two independent vector loads per thread may reduce memory-latency bubbles, though required DRAM traffic remains the limiting factor.

**Evidence.** latency 0.413 -> 0.592 ms (0.70x vs parent 6.9); 1.1x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: 11 — CUDA Graph capture. The CUDA kernel already performs one fused pass and the measured GPU time is at the stated 0...

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: captured GELU forward: 0.413 -> 0.395 ms; total 0.413 -> 0.395 ms; because CUDA Graph replay removes most per-call Python/driver launch overhead while the kernel remains near the 0.39 ms DRAM floor.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.14: The kernel already performs the minimum input and output traffic, and its measured time is at the stated DRAM lower b...

**Claim.** (unlabeled). Prediction: gelu_kernel_8: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because mandatory DRAM traffic already sets the reported lower bound..

**Evidence.** latency 0.413 -> 0.569 ms (0.73x vs parent 6.9); 1.1x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: 16 — capture and replay the GELU launch with a CUDA graph.

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu forward dispatch: 0.413 -> 0.402 ms; total 0.413 -> 0.402 ms; because graph replay reduces repeated host launch overhead while the GPU kernel is already near the memory-bandwidth limit.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.0: 14 — hoist the redundant alignment check.

**Claim.** Hoist redundant operations out of loops. Prediction: gelu_vectorized_kernel: 0.39 -> 0.39 ms; total 0.412 -> 0.411 ms; because it removes the repeated per-thread alignment test while the remaining runtime is dominated by DRAM traffic at the bandwidth limit..

**Evidence.** latency 0.415 -> 0.414 ms (1.00x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: 8 — choose the block’s work size for this bandwidth-bound kernel.

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_eight_per_thread_kernel: 0.39 -> 0.39 ms; total 0.412 -> 0.412 ms; because the measured kernel is already at the stated DRAM-bandwidth lower bound, leaving only negligible block-scheduling overhead to tune..

**Evidence.** latency 0.415 -> 0.527 ms (0.79x vs parent 4.1); 1.1x T_SOL -> 1.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: Classical compiler optimization

**Claim.** (unlabeled). Prediction: gelu_vectorized_kernel` (aligned specialization): 0.39 -> 0.39 ms; total 0.412 -> 0.411 ms; because it removes redundant per-thread alignment checks, while DRAM bandwidth remains the bottleneck..

**Evidence.** latency 0.415 -> 0.414 ms (1.00x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.3: tune the CUDA block size

**Claim.** (unlabeled). Prediction: gelu_cuda` forward: 0.412 -> 0.411 ms; total 0.412 -> 0.411 ms; because halving the CTA count may trim a small amount of scheduling overhead, while the DRAM-bound kernel remains essentially at its bandwidth limit..

**Evidence.** latency 0.415 -> 0.417 ms (1.00x vs parent 4.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.4: CUDA Graph replay (optimization 12).

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_cuda forward path: 0.413 -> 0.4 ms; total 0.413 -> 0.4 ms; because CUDA Graph replay reduces per-call host launch overhead while the already bandwidth-saturated 0.39 ms kernel remains unchanged..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.5: CUDA Graph replay to remove steady-state host dispatch overhead.

**Claim.** (unlabeled). Prediction: gelu_cuda` host dispatch and allocation overhead: 0.023 -> 0 ms; total 0.413 -> 0.39 ms; because CUDA Graph replay removes per-call host overhead while the DRAM-bound kernel remains at its approximately 0.39 ms floor..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.6: The kernel already has coalesced float4 accesses, so there is little opportunity to reduce the required DRAM traffic....

**Claim.** (unlabeled). Prediction: gelu_streaming_kernel: 0.37 -> 0.36 ms; total 0.413 -> 0.403 ms; because bypassing zero-hit L1 allocations and marking one-pass output stores streaming reduces cache pollution while leaving the required DRAM traffic unchanged.

**Evidence.** latency 0.413 -> 0.423 ms (0.98x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: CUDA Graph replay (optimization 14).

**Claim.** Use CUDA graph capture. Prediction: host submission of `gelu_vectorized_kernel: 0.023 -> 0.01 ms; total 0.413 -> 0.4 ms; because graph replay reduces CPU launch overhead while the DRAM-bound kernel remains near its bandwidth limit..

**Evidence.** latency 0.413 -> 0.422 ms (0.98x vs parent 2.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.8: CUDA Graph capture

**Claim.** Use CUDA graph capture. Prediction: gelu_kernel host submission: 0.413 -> 0.395 ms; total 0.413 -> 0.395 ms; because CUDA Graph replay removes most per-call host launch overhead while the kernel remains at the DRAM-bound floor..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: Plan — optimize the streaming input load in the CUDA kernel

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.385 ms; total 0.413 -> 0.408 ms; because it bypasses the zero-hit L1 path for streaming input loads while preserving L2 access.

**Evidence.** latency 0.413 -> 0.413 ms (1.00x vs parent 5.6); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.10: Apply optimization 16: CUDA graph capture. The kernel already uses contiguous vectorized loads and stores, and its pr...

**Claim.** Use CUDA graph capture. Prediction: gelu forward dispatch: 0.413 -> 0.397 ms; total 0.413 -> 0.397 ms; because CUDA-graph replay removes most per-call host launch submission overhead while leaving the already bandwidth-bound 0.39 ms kernel unchanged.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.11: CUDA Graph replay (optimization 12).

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: GELU forward with CUDA-Graph replay: 0.413 -> 0.39 ms; total 0.413 -> 0.39 ms; because graph replay removes per-call host dispatch/launch overhead while retaining the already bandwidth-saturated kernel**.

**Evidence.** latency 0.413 -> 0.416 ms (0.99x vs parent 5.6); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.12: Apply optimization 3: use a capped grid-stride loop. The current launch creates one CTA for every 1,024 elements, res...

**Claim.** Use grid-stride loops. Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because capping the oversized CTA grid reduces block-scheduling overhead while retaining coalesced DRAM traffic.

**Evidence.** latency 0.413 -> 0.438 ms (0.94x vs parent 6.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: use an L2 persisting window for the repeatedly reused input

**Claim.** Use L2 persisting cache window to keep frequently reused tensors resident in L2. Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.408 ms; because persisting a reused input subset can reduce repeat DRAM reads while the existing streaming stores limit cache pollution.

**Evidence.** latency 0.413 -> 0.677 ms (0.61x vs parent 6.9); 1.1x T_SOL -> 1.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: The kernel already performs the minimum required input and output traffic, so this change does not reduce DRAM bytes....

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.389 ms; total 0.413 -> 0.412 ms; because halving the CTA count reduces a small amount of CTA scheduling overhead while the unchanged DRAM traffic remains the dominant cost..

**Evidence.** latency 0.413 -> 0.422 ms (0.98x vs parent 6.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: The kernel already transfers the minimum 537 MB and takes about 0.39 ms—the stated DRAM speed-of-light time. There is...

**Claim.** (unlabeled). Prediction: gelu_kernel: 0.39 -> 0.39 ms; total 0.413 -> 0.413 ms; because the compulsory 537 MB read/write traffic already takes the stated DRAM speed-of-light time, leaving no bandwidth bottleneck to remove.

**Evidence.** latency 0.413 -> 0.42 ms (0.98x vs parent 6.9); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
