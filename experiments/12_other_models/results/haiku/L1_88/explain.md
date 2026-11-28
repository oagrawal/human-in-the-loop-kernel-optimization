# Why each kernel change worked (or didn't): Prob(kb-level1, 88)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.389 ms (0.0 GFLOP, 537 MB, memory-bound).

Best kernel 6.4: 0.416 ms = 93% of speed of light.

Verdicts: confirmed 4, failed 7, refuted 105.

## Changes

### 1.2: Fuse the GELU into one custom CUDA kernel (inline CUDA via loadinline) (best path)

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.425 ms (8.35x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 32%, occupancy 85%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 29 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.11: Increase memory-level parallelism with per-thread ILP unrolling (optimization 19, "any other") (best path)

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.4 -> 0.39 ms; total 0.4 -> 0.39 ms; because too few 16 B loads are in flight per thread (loads serialized behind stores), leaving about 11% of DRAM bandwidth unused..

**Evidence.** latency 0.425 -> 0.422 ms (1.01x vs parent 1.2); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vec4(float4 const*, float4*, long)` 0.40 -> 0.40 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 32%, occupancy 63%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 40 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.7: Substitute tanhf with the hardware tanh.approx.f32 instruction (optimization 12) (best path)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because the per-element full-precision tanhf instruction cost limits memory-level parallelism, leaving DRAM at 89% of peak instead of near saturation..

**Evidence.** latency 0.422 -> 0.421 ms (1.00x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vec4(float4 const*, float4*, long)` 0.40 -> 0.39 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 88% of peak, SM 15%, occupancy 55%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 37 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: Reduce PyTorch launch overhead (best path)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.38 -> 0.38 ms; total 0.421 -> 0.4 ms; because per-call Python and pybind dispatch overhead adds about 30 µs on top of a kernel that is already at 88% of DRAM peak..

**Evidence.** latency 0.421 -> 0.416 ms (1.01x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vec4(float4 const*, float4*, long)` 0.39 -> 0.39 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 13%, occupancy 62%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 37 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.0: Optimization: Fuse the whole GELU expression into one vectorized CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.423 ms (8.39x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_fused_vec4_kernel(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 34%, occupancy 74%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 29 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.1: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.423 ms (8.39x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_fwd_kernel(const float4 *, float4 *, long): 0.39 ms, DRAM 87% of peak, SM 29%, occupancy 93%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 29 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: Fuse the GELU into one custom CUDA elementwise kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 3.55 -> 0.453 ms (7.84x vs parent 0); 9.1x T_SOL -> 1.2x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_fused_kernel(const float4 *, float4 *, long): 0.37 ms, DRAM 89% of peak, SM 30%, occupancy 87%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.452 ms (0.94x vs parent 1.0); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.1: Tune the existing inline CUDA GELU kernel for streaming memory access

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.456 ms (0.93x vs parent 1.0); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.2: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 2.3: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.431 ms (0.98x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_fused_kernel(float4 const*, float4*, float const*, floa` 0.00 -> 0.41 ms; `gelu_fused_vec4_kernel(float4 const*, float4*, long)` 0.39 -> 0.00 ms; counters: gelu_fused_kernel(const float4 *, float4 *, const float *, float *, long, long, long): 0.38 ms, DRAM 89% of peak, SM 32%, occupancy 76%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.4: Assessment

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.453 ms (0.93x vs parent 1.1); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.5: Inline CUDA GELU with streaming memory access and a size-aware launch

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.454 ms (0.93x vs parent 1.1); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.6: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.681 ms (0.62x vs parent 1.1); 1.1x T_SOL -> 1.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.7: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.423 -> 0.437 ms (0.97x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.8: Optimization 1 (Convert a PyTorch operation to inline CUDA C++) is already applied

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.425 -> 0.433 ms (0.98x vs parent 1.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.9: Assessment

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.425 -> 0.458 ms (0.93x vs parent 1.2); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.10: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.425 -> 0.612 ms (0.69x vs parent 1.2); 1.1x T_SOL -> 1.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.11: Refine the inline CUDA conversion to close the DRAM-bandwidth gap

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.425 -> 1.88 ms (0.23x vs parent 1.2); 1.1x T_SOL -> 4.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.12: Inline CUDA C++ kernel, refined for streaming memory access

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.453 -> 0.611 ms (0.74x vs parent 1.3); 1.2x T_SOL -> 1.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.13: Refine the inline CUDA GELU kernel to close the remaining gap to TSOL

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.453 -> 0.491 ms (0.92x vs parent 1.3); 1.2x T_SOL -> 1.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.14: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.453 -> 0.445 ms (1.02x vs parent 1.3); 1.2x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.15: Tune the existing inline CUDA GELU kernel for bandwidth

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.453 -> 0.449 ms (1.01x vs parent 1.3); 1.2x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.0: Phase 3 plan: loop unrolling with independent loads per thread (optimization 4)

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_fused_vec4_kernel: 0.38 -> 0.37 ms; total 0.39 -> 0.38 ms; because the one-load-in-flight-per-thread load→compute→store chain leaves DRAM at 89% of peak, and issuing several independent float4 loads per thread raises memory-level parallelism toward the bandwidth ceiling..

**Evidence.** latency 0.423 -> 0.456 ms (0.93x vs parent 1.0); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.1: Convert the one-shot launch into a persistent grid-stride loop (optimization 4)

**Claim.** Use grid-stride loops. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because 65K one-shot block dispatches and last-wave tail imbalance keep DRAM below its achievable streaming ceiling.

**Evidence.** latency 0.423 -> 0.441 ms (0.96x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.39 ms; total 0.423 -> 0.4 ms; because per-call host-side dispatch and tensor-setup overhead sits on top of an already DRAM-saturated kernel..

**Evidence.** latency 0.423 -> 0.423 ms (1.00x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.3: Reduce PyTorch launch overhead (optimization 2), phase 3 of 8

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.39 ms.

**Evidence.** latency 0.423 -> 0.423 ms (1.00x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.4: Phase 3 plan: streaming cache hints (ldcs / stcs) for single-pass DRAM traffic

**Claim.** (unlabeled). Prediction: gelu_fwd_kernel: 0.4 -> 0.37 ms; total 0.423 -> 0.39 ms; because L2 pollution from default allocating loads and stores, which lowers effective DRAM bandwidth below the achievable peak..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 3.5: Unroll the grid-stride loop for more memory-level parallelism (optimization 10, "other")

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_fwd_kernel: 0.4 -> 0.39 ms; total 0.423 -> 0.41 ms; because the kernel is within about 3% of the DRAM roofline, and the remaining gap comes from too few in-flight 16 B loads per thread..

**Evidence.** latency 0.423 -> 0.441 ms (0.96x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.6: Bottleneck analysis

**Claim.** (unlabeled). Prediction: gelu_fwd_kernel: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because streaming input and output through L2 with default allocation wastes L2 capacity and causes dirty-line write-back churn, which keeps the kernel at 87% of DRAM peak instead of the roughly 90% sustained streaming rate..

**Evidence.** latency 0.423 -> 0.436 ms (0.97x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.7: Diagnosis

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: gelu_fwd_kernel: 0.39 -> 0.38 ms; total 0.4 -> 0.39 ms; because each thread previously kept only one 16-byte load in flight, which left DRAM request-queue depth underused, and paired loads raise the in-flight bytes per SM so the kernel approaches the 1381 GB/s ceiling..

**Evidence.** latency 0.423 -> 0.568 ms (0.74x vs parent 1.1); 1.1x T_SOL -> 1.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.8: Minimize global memory accesses with streaming cache hints

**Claim.** Minimize global memory accesses. Prediction: gelu_kernel_vec4: 0.38 -> 0.37 ms; total 0.425 -> 0.415 ms; because streaming loads and stores with default L2 policy waste cache capacity and keep the kernel just below the DRAM peak (89%).

**Evidence.** latency 0.425 -> 0.441 ms (0.96x vs parent 1.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.9: Phase 3 plan: Maximize occupancy and memory-level parallelism without excessive register use (optimization 7)

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.4 -> 0.39 ms; total 0.4 -> 0.39 ms; because the kernel is limited by too few outstanding DRAM requests per SM (one load in flight per thread, 85% occupancy), and more independent loads per thread plus a device-sized grid let it approach the 1381 GB/s ceiling..

**Evidence.** latency 0.425 -> 0.432 ms (0.98x vs parent 1.2); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.10: Unroll the grid-stride loop so each thread keeps several independent float4 loads in flight (optimization 18, classic...

**Claim.** Classical compiler optimizations. Prediction: gelu_kernel_vec4 (unrolled 4x): 0.4 -> 0.38 ms; total 0.425 -> 0.405 ms; because one outstanding 16-byte load per thread leaves DRAM short of peak (89%), and four independent loads per thread raise bytes in flight to close the remaining gap to the 0.39 ms speed-of-light bound..

**Evidence.** latency 0.425 -> 0.419 ms (1.01x vs parent 1.2); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vec4(float4 const*, float4*, long)` 0.40 -> 0.39 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 34%, occupancy 79%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.12: Loop unrolling (optimization 8) to add memory-level parallelism in the fused GELU kernel

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_fused_kernel: 0.41 -> 0.39 ms; total 0.4 -> 0.39 ms; because each thread waits on a single 16-byte load per iteration, so DRAM is only about 89% utilized and unrolling to four independent loads per thread should saturate it near the 0.39 ms speed-of-light..

**Evidence.** latency 0.431 -> 0.437 ms (0.99x vs parent 2.3); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.13: Optimization: Persistent grid with per-thread memory-level parallelism (ILP unroll)

**Claim.** (unlabeled). Prediction: gelu_fused_kernel: 0.41 -> 0.395 ms; total 0.4 -> 0.39 ms; because the 65,536-block one-element-per-thread launch leaves DRAM at 89% of peak, and the persistent grid with 4-way load unrolling keeps more bytes in flight to approach the ~92% sustained ceiling..

**Evidence.** latency 0.431 -> 0.484 ms (0.89x vs parent 2.3); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: Choose optimal block sizes with a persistent, occupancy-matched grid

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_fused_kernel: 0.41 -> 0.39 ms; total 0.4 -> 0.38 ms; because the 65,536-block launch leaves occupancy at 76% and adds block scheduling overhead, so a persistent grid at full occupancy should push DRAM throughput closer to peak..

**Evidence.** latency 0.431 -> 0.44 ms (0.98x vs parent 2.3); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.15: Substitute the tanhf call with an equivalent, cheaper exp-based formulation

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: gelu_fused_kernel: 0.41 -> 0.39 ms; total 0.4 -> 0.39 ms; because per-element tanhf instruction cost slows the memory pipeline, and the cheaper exp-based tanh lets the kernel run closer to the 1381 GB/s DRAM roofline..

**Evidence.** latency 0.431 -> 1.31 ms (0.33x vs parent 2.3); 1.1x T_SOL -> 3.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.0: Streaming cache hints on the vec4 GELU kernel (Optimization 9, data access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms.

**Evidence.** latency 0.419 -> 0.832 ms (0.50x vs parent 3.10); 1.1x T_SOL -> 2.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.1: Phase 4 Plan: Simplify the GELU Math (Optimization 13)

**Claim.** Simplify operations where possible. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.39 -> 0.38 ms; because the per-element `tanhf` routine adds instruction and register overhead on top of a kernel that already runs at 89% of the 1381 GB/s DRAM peak (SOL 0.389 ms)..

**Evidence.** latency 0.419 -> 0.423 ms (0.99x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: streaming cache hints (ldcs / stcs) on the vec4 GELU kernel

**Claim.** Minimize divergent branches within warps. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.419 -> 0.4 ms; because the streaming 537 MB of traffic competes with L2 write-back and normal caching, keeping DRAM at 89% of peak instead of the ~92–93% streaming ceiling..

**Evidence.** latency 0.419 -> 0.439 ms (0.95x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.3: Streaming cache hints via CUDA built-in intrinsics (ldcs / stcs)

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because L2 is polluted by single-use streaming data, which keeps DRAM bandwidth below peak (89%)..

**Evidence.** latency 0.419 -> 0.429 ms (0.98x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.4: Substitute tanhf with a cheaper exp-based identity (optimization 13)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: gelu_kernel_vec4: 0.4 -> 0.39 ms; total 0.4 -> 0.39 ms; because per-element `tanhf` instruction cost limits how fully the kernel keeps DRAM saturated, which is the remaining gap to the 0.39 ms speed-of-light bound..

**Evidence.** latency 0.422 -> 0.422 ms (1.00x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: Optimization: streaming cache hints (evict-first loads and stores)

**Claim.** (unlabeled). Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because streaming single-use data through the default L2 policy wastes cache capacity and causes write-back contention, which caps DRAM efficiency at 89% of peak..

**Evidence.** latency 0.422 -> 0.43 ms (0.98x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.6: Double buffering (optimization 12) in the vectorized GELU kernel

**Claim.** Double buffering. Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because the kernel alternates read and write phases with idle DRAM time between them, and double buffering overlaps the next chunk's loads with the current chunk's stores..

**Evidence.** latency 0.422 -> 0.447 ms (0.94x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.8: Loop unrolling with independent loads per thread (optimization 10)

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.423 -> 0.41 ms; because the kernel runs at 89% of DRAM peak with too few independent loads per thread to fully saturate the memory system, so unrolling raises bytes in flight to close the remaining gap to the 0.389 ms roofline..

**Evidence.** latency 0.423 -> 0.651 ms (0.65x vs parent 1.0); 1.1x T_SOL -> 1.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.9: Grid-stride loop with a bounded persistent grid (Optimization 6)

**Claim.** Use grid-stride loops. Prediction: gelu_fused_vec4_kernel: 0.38 -> 0.37 ms; total 0.423 -> 0.41 ms; because 65,536 tiny blocks and one in-flight 16-byte load per thread leave the DRAM pipeline short of its ceiling..

**Evidence.** latency 0.423 -> 0.444 ms (0.95x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.10: streaming cache hints for the vec4 GELU kernel (optimization 15, memory access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because the kernel runs at 89% of DRAM peak and the L2 retains single-use streaming lines, which the streaming cache hints remove..

**Evidence.** latency 0.423 -> 0.427 ms (0.99x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.11: Maximize occupancy with a persistent grid (optimization 5)

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because block-scheduling churn from 65,536 short-lived blocks leaves occupancy at 74% and DRAM at 89% of peak.

**Evidence.** latency 0.423 -> 0.441 ms (0.96x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.12: Optimization: Streaming cache hints (evict-first loads, streaming stores) for the one-pass GELU

**Claim.** (unlabeled). Prediction: gelu_fwd_kernel: 0.4 -> 0.39 ms; total 0.42 -> 0.41 ms; because the streaming traffic (537 MB with no reuse) was competing for L2 and generating write-back pressure, which kept the kernel at 87% of DRAM peak instead of the near-roofline rate..

**Evidence.** latency 0.423 -> 0.44 ms (0.96x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.13: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_fwd_kernel: 0.4 -> 0.4 ms; total 0.423 -> 0.405 ms; because per-call Python and pybind11 dispatch plus tensor-allocation host overhead (about 0.02 ms) is removed, while the DRAM-bound kernel itself is already at its roofline..

**Evidence.** latency 0.423 -> 0.43 ms (0.98x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: Phase 4 plan: loop unrolling for memory-level parallelism

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_fwd_kernel: 0.4 -> 0.39 ms; total 0.42 -> 0.41 ms; because the kernel runs at 87% of DRAM peak with only one 16-byte load in flight per thread, so unrolling adds outstanding loads to close part of the gap to the 0.39 ms bandwidth floor..

**Evidence.** latency 0.423 -> 0.431 ms (0.98x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: Phase 4/8 Plan: Use built-in CUDA streaming cache intrinsics (ldcs / stcs) in the GELU kernel

**Claim.** (unlabeled). Prediction: gelu_fwd_kernel: 0.4 -> 0.38 ms; total 0.423 -> 0.4 ms; because the kernel runs at 87% of DRAM peak with default cache policy, which leaves L2 capacity and write bandwidth under-used for a one-pass streaming workload..

**Evidence.** latency 0.423 -> 0.44 ms (0.96x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: Use streaming cache-hint intrinsics (ldcs / stcs) in the vectorized GELU kernel

**Claim.** Use built-in CUDA primitive functions. Prediction:  gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.419 -> 0.41 ms; because the default cache policy on a single-pass streaming workload leaves DRAM at 89% of peak instead of its sustainable rate..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.1: Call the op from C++ with minimal host-side overhead (optimization 7)

**Claim.** Call torch:: functions from C++ rather than from Python. Prediction: gelu_kernel_vec4: 0.38 -> 0.38 ms; total 0.419 -> 0.4 ms; because per-call host-side Python and dispatch overhead sits on top of an already DRAM-bound (89% of peak) kernel..

**Evidence.** latency 0.419 -> 0.425 ms (0.99x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.2: CUDA graph capture around the existing GELU kernel (optimization 10)

**Claim.** Use CUDA graph capture. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.42 -> 0.395 ms; because per-call host dispatch and launch overhead (about 0.03 ms beyond GPU time) is replaced by a single graph replay, while the kernel stays at its DRAM-bound limit..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.3: Optimization: Streaming cache-policy hints for single-use data

**Claim.** (unlabeled). Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.419 -> 0.4 ms; because streaming L2 policy reduces read/write interleaving and cache displacement on the DRAM-bound (89% of peak) kernel.

**Evidence.** latency 0.419 -> 0.437 ms (0.96x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.4: Maximize occupancy by capping registers and sizing the grid to resident capacity (optimization 4)

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because 55% achieved occupancy (37-register footprint and partial-wave tail across 16,384 blocks) leaves DRAM at 88% of peak with too few warps keeping 16 B loads in flight..

**Evidence.** latency 0.421 -> 0.439 ms (0.96x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.5: Streaming cache hints for the vec4 GELU kernel (optimization 19, other)

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.421 -> 0.4 ms; because the read-once input and write-once output compete for L2 lines under default caching, which keeps DRAM throughput at about 88% of peak instead of the roughly 95% achievable for streaming access..

**Evidence.** latency 0.421 -> 0.435 ms (0.97x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: Optimization: Streaming cache-hint memory instructions (ld/st.global.cs)

**Claim.** (unlabeled). Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.421 -> 0.4 ms; because the kernel sits at 88% of DRAM peak and single-use input and output lines compete for L2 capacity and write-back bandwidth, which evict-first streaming hints reduce..

**Evidence.** latency 0.421 -> 0.429 ms (0.98x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.7: Capture the GELU launch in a CUDA graph (optimization 19)

**Claim.** Use CUDA graph capture. Prediction: gelu_kernel_vec4: 0.38 -> 0.38 ms; total 0.421 -> 0.39 ms; because per-call host launch and Python dispatch overhead (about 30 µs, roughly 7% of the latency) sits outside the memory-bound kernel and is removed by CUDA graph replay..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.8: tune block size and grid for full occupancy (optimization 6)

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_kernel_vec4: 0.4 -> 0.39 ms; total 0.4 -> 0.39 ms; because the kernel is limited by memory-latency hiding at 63% occupancy (75% theoretical cap from 40 registers), and more resident warps let DRAM run closer to its 1381 GB/s peak..

**Evidence.** latency 0.422 -> 0.481 ms (0.88x vs parent 3.11); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: Choose optimal block sizes (persistent, occupancy-sized grid)

**Claim.** Convert an operation to CUDA C++ code. Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because 16,384 small blocks and the ragged final wave leave the kernel at 63% occupancy and 89% DRAM, short of the 0.39 ms bandwidth limit..

**Evidence.** latency 0.422 -> 1.52 ms (0.28x vs parent 3.11); 1.1x T_SOL -> 3.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: streaming cache hints on the vectorized GELU kernel (optimization 13, other)

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because L2 is filled with single-use streaming lines, which limits achieved DRAM bandwidth to 89% of peak..

**Evidence.** latency 0.422 -> 0.428 ms (0.99x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: Streaming cache hints on the vectorized load/store path (optimization 12, built-in CUDA primitives)

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.422 -> 0.4 ms; because the kernel is DRAM-bound at 89% of peak, and L2 pollution from streaming input and write-allocated output keeps effective bandwidth below the achievable ceiling..

**Evidence.** latency 0.422 -> 0.429 ms (0.98x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.12: streaming cache hints on the vectorized GELU kernel

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.423 -> 0.41 ms; because L2 is churned by 537 MB of never-reused streaming data under default caching, which costs some of the DRAM efficiency the kernel could otherwise reach..

**Evidence.** latency 0.423 -> 0.442 ms (0.96x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.13: Grid-stride loop with a persistent grid and multiple 16-byte loads in flight

**Claim.** Use grid-stride loops. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because block-scheduling overhead across 65,536 tiny blocks and too few 16-byte loads in flight keep DRAM below its achievable peak..

**Evidence.** latency 0.423 -> 0.445 ms (0.95x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.14: maximize occupancy with a persistent, occupancy-sized grid

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because the kernel loses occupancy to block-dispatch churn and per-thread retirement (74% achieved vs 100% theoretical), which leaves some DRAM bandwidth unused..

**Evidence.** latency 0.423 -> 0.44 ms (0.96x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.15: streaming cache hints on the vec4 GELU kernel (optimization 18, other)

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because the input and output streams pollute L2 (62% hit rate) and add write-allocate and writeback traffic on top of the 537 MB DRAM roofline..

**Evidence.** latency 0.423 -> 0.429 ms (0.99x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.0: reduce per-call launch overhead (Optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.419 -> 0.4 ms; because per-call host dispatch and the extra tail-path launch add about 0.03 ms on top of a kernel already at 89% of DRAM peak..

**Evidence.** latency 0.419 -> 0.426 ms (0.98x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.1: Compile the CUDA kernel with --usefastmath (optimization 2)

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.419 -> 0.41 ms; because the kernel spends extra ALU instructions in full-precision tanhf that are not needed for a DRAM-bound elementwise op..

**Evidence.** latency 0.419 -> 0.423 ms (0.99x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.2: Optimization: Streaming cache hints (evict-first loads and stores) for the read-once/write-once GELU stream

**Claim.** (unlabeled). Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because default L2 allocation on write-once/read-once streaming data wastes capacity and forces write-back churn, which keeps DRAM utilization at about 89% instead of near peak..

**Evidence.** latency 0.419 -> 0.433 ms (0.97x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.3: Maximize occupancy with a wave-matched persistent grid (Optimization 6)

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because wave quantization (8192 blocks ≈ 9.5 waves over 864 resident slots) leaves a half-empty final wave and 79% achieved occupancy, so DRAM streaming is not fully saturated..

**Evidence.** latency 0.419 -> 0.44 ms (0.95x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.38 -> 0.38 ms; total 0.421 -> 0.4 ms; because per-call Python and C++ dispatch overhead (about 0.03 ms beyond GPU time) is removed while the DRAM-bound kernel stays unchanged..

**Evidence.** latency 0.421 -> 0.422 ms (1.00x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.421 -> 0.4 ms; because per-call host-side dispatch and the redundant tail-launch and error-check path add about 0.03 ms on top of an already DRAM-bound kernel..

**Evidence.** latency 0.421 -> 0.419 ms (1.00x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.7: Diagnosis

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.38 -> 0.38 ms; total 0.421 -> 0.4 ms; because per-call host-side dispatch, allocation, and launch latency (~0.03 ms) sit outside the DRAM-bound kernel's execution window..

**Evidence.** latency 0.421 -> 0.424 ms (0.99x vs parent 4.7); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: streaming cache hints on the vectorized GELU kernel (Optimization 2, minimize global memory accesses)

**Claim.** Minimize global memory accesses. Prediction: gelu_kernel_vec4: 0.4 -> 0.37 ms; total 0.4 -> 0.37 ms; because L2 is polluted by streaming input and output lines under default caching, which holds DRAM efficiency at 89% of peak instead of near the roofline.

**Evidence.** latency 0.422 -> 2.51 ms (0.17x vs parent 3.11); 1.1x T_SOL -> 6.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.9: Grid-stride persistent kernel (optimization 5)

**Claim.** Use grid-stride loops. Prediction: gelu_kernel_vec4: 0.4 -> 0.37 ms; total 0.4 -> 0.37 ms; because 16,384 short-lived blocks cause repeated block-scheduling and wave-tail overhead, which keeps DRAM at 89% of peak instead of about 95%..

**Evidence.** latency 0.422 -> 0.431 ms (0.98x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.10: Tune block size (optimization 5)

**Claim.** Choose optimal block sizes (typically multiples of 32 threads). Prediction: gelu_kernel_vec4: 0.4 -> 0.38 ms; total 0.4 -> 0.38 ms; because 256-thread blocks at 63% achieved occupancy leave DRAM at 89% of peak, and the 16K-block launch adds per-block scheduling and tail-wave overhead..

**Evidence.** latency 0.422 -> 0.473 ms (0.89x vs parent 3.11); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: Apply --usefastmath to the CUDA build (optimization 2)

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_kernel_vec4: 0.4 -> 0.39 ms; total 0.4 -> 0.39 ms; because per-element full-precision tanhf instruction cost keeps the kernel slightly off the DRAM bandwidth floor..

**Evidence.** latency 0.422 -> 0.418 ms (1.01x vs parent 3.11); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vec4(float4 const*, float4*, long)` 0.40 -> 0.39 ms; counters: gelu_kernel_vec4(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 16%, occupancy 62%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 38 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.12: Persistent grid-stride loop with unrolled float4 loads (Optimization 6)

**Claim.** Use grid-stride loops. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because the kernel is launched with 65K one-shot blocks that leave only one 16-byte load in flight per thread, so DRAM runs at 89% of peak instead of near its ceiling..

**Evidence.** latency 0.423 -> 0.447 ms (0.95x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.13: simplify the GELU math (optimization 18)

**Claim.** Simplify operations where possible. Prediction: gelu_fused_vec4_kernel: 0.38 -> 0.37 ms; total 0.423 -> 0.41 ms; because the per-element `tanhf` expansion adds instruction-issue and latency overhead that keeps DRAM at 89% instead of saturating it..

**Evidence.** latency 0.423 -> 0.416 ms (1.02x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_fused_vec4_kernel(float4 const*, float4*, long)` 0.39 -> 0.39 ms; counters: gelu_fused_vec4_kernel(const float4 *, float4 *, long): 0.38 ms, DRAM 89% of peak, SM 34%, occupancy 82%, tensor pipe 1%, L1 hit 0%, L2 hit 62%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.14: Streaming cache hints on the vec4 GELU kernel (optimization 15, "other")

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.423 -> 0.4 ms; because DRAM is at 89% of peak and streaming data pollutes L2 with lines that are never reused.

**Evidence.** latency 0.423 -> 0.428 ms (0.99x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.15: Pipeline the memory accesses with batched, independent 16-byte loads per thread (optimization 15)

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: vec4 GELU kernel: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because the kernel issues one 16-byte load per thread and stalls on it, so batching four independent loads per thread raises bytes in flight and closes the remaining gap to DRAM peak..

**Evidence.** latency 0.423 -> 0.422 ms (1.00x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: reduce PyTorch launch overhead (Optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.416 -> 0.4 ms; because per-call host-side dispatch (Python frame, pybind conversion, launch bookkeeping) adds about 26 µs of wall time on top of the DRAM-bound 0.39 ms GPU time..

**Evidence.** latency 0.416 -> 0.42 ms (0.99x vs parent 6.4); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: CUDA graph capture to remove per-call launch overhead

**Claim.** Use grid-stride loops. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.416 -> 0.4 ms; because per-call host dispatch and kernel launch overhead (~0.026 ms beyond the DRAM-bound kernel) is replaced by a single CUDA graph replay..

**Evidence.** latency 0.416 -> 1.4 ms (0.30x vs parent 6.4); 1.1x T_SOL -> 3.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: Pre-allocate and reuse the output buffer (optimization 7)

**Claim.** Pre-allocate input and output tensors during graph initialization and reuse them. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms.

**Evidence.** latency 0.416 -> 0.419 ms (0.99x vs parent 6.4); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: Maximize occupancy with a persistent, occupancy-sized grid

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.38 -> 0.36 ms; total 0.39 -> 0.37 ms; because wave-quantized block scheduling and ramp-up leave the SMs under-occupied (62% achieved vs 75% theoretical), so a persistent occupancy-sized grid keeps DRAM closer to its peak..

**Evidence.** latency 0.416 -> 0.438 ms (0.95x vs parent 6.4); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.4: Widen per-thread memory-level parallelism and use streaming cache hints (optimization 9)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.416 -> 0.4 ms; because too few 16-byte loads per thread are in flight to fully saturate DRAM, and streaming stores currently pollute L2..

**Evidence.** latency 0.416 -> 0.877 ms (0.47x vs parent 6.13); 1.1x T_SOL -> 2.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.5: streaming cache hints on the vec4 GELU kernel (Memory access optimization, 3/18)

**Claim.** Minimize global memory accesses. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because L2 pollution from ordinary (non-streaming) loads and stores keeps DRAM utilization at 89% of peak instead of near the roofline..

**Evidence.** latency 0.416 -> 0.426 ms (0.98x vs parent 6.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Loop unrolling (optimization 5) for the vectorized GELU kernel

**Claim.** Loop unrolling (#pragma unroll). Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.416 -> 0.405 ms; because the kernel issues only one 16-byte load per thread across about 65k block launches, which leaves DRAM at 89% of peak with limited memory-level parallelism..

**Evidence.** latency 0.416 -> 0.417 ms (1.00x vs parent 6.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: widen per-thread memory accesses to 8 floats (Optimization 7, vectorize with wider data)

**Claim.** Vectorize operations by using wider data types. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.416 -> 0.405 ms; because one 16-byte load per thread per iteration leaves DRAM at 89% of peak, and issuing two loads per thread increases bytes in flight to close part of that gap..

**Evidence.** latency 0.416 -> 0.639 ms (0.65x vs parent 6.13); 1.1x T_SOL -> 1.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: streaming cache hints on the vectorized GELU kernel (optimization 8, memory access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because L2 is churned by read-once input and write-once output lines, which lowers effective DRAM bandwidth below the 89% of peak achieved now..

**Evidence.** latency 0.418 -> 0.436 ms (0.96x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: Diagnosis

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: gelu_kernel_vec4: 0.38 -> 0.37 ms; total 0.39 -> 0.38 ms; because per-element `tanhf` instruction overhead keeps DRAM at 89% instead of the ~93% practical ceiling, so the kernel is not fully bandwidth-saturated.

**Evidence.** latency 0.418 -> 0.421 ms (0.99x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: streaming cache hints on the vectorized GELU kernel (Optimization 1, minimize global memory accesses)

**Claim.** Minimize global memory accesses. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.418 -> 0.4 ms; because the streamed input and output traffic allocates in L2 and holds DRAM at 89% of peak, adding eviction and write-back overhead that evict-first cache hints remove..

**Evidence.** latency 0.418 -> 0.438 ms (0.95x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: Streaming cache hints on the vec4 load and store path (optimization 6, memory access patterns)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because the kernel leaves about 11% of DRAM peak unused, and streaming cache hints keep the read-once and write-once traffic from polluting L2 and contending with write-backs..

**Evidence.** latency 0.418 -> 0.439 ms (0.95x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: Reduce PyTorch launch overhead (optimization 2)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.419 -> 0.4 ms; because per-call Python and C++ dispatch overhead is not overlapped with the DRAM-bound kernel..

**Evidence.** latency 0.419 -> 0.424 ms (0.99x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: persistent grid-stride launch for gelukernelvec4

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.39 -> 0.38 ms; because wave quantization and per-block scheduling overhead from an oversized 8192-block grid leave DRAM at 89% of peak instead of close to saturation..

**Evidence.** latency 0.419 -> 0.445 ms (0.94x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.14: Streaming cache hints on the vectorized GELU kernel (optimization 18, "other")

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.419 -> 0.41 ms; because L2 is being polluted by streaming input and output lines, which lowers effective DRAM throughput below the ~90% a pure copy can reach..

**Evidence.** latency 0.419 -> 0.439 ms (0.95x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: streaming cache hints on the vectorized GELU kernel (optimization 11, memory access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.38 -> 0.36 ms; total 0.39 -> 0.37 ms; because L2 is polluted by streamed read and write lines (62% L2 hit rate with no reuse), which adds write-allocate traffic on top of the 537 MB DRAM floor..

**Evidence.** latency 0.419 -> 0.44 ms (0.95x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.0: streaming cache hints for the vectorized GELU kernel (optimization 16, memory access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.38 -> 0.37 ms; total 0.39 -> 0.38 ms; because L2 is currently churned by streaming input and output lines (62% L2 hit rate on data that is never reused), which evict-first cache hints remove, leaving the kernel closer to the DRAM bandwidth limit..

**Evidence.** latency 0.416 -> 0.43 ms (0.97x vs parent 6.4); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: Classical compiler optimizations (loop specialization, predication removal, 32-bit index math)

**Claim.** Classical compiler optimizations. Prediction: gelu_kernel_vec4: 0.38 -> 0.37 ms; total 0.39 -> 0.37 ms; because per-element bounds predication and 64-bit index math in the hot loop keep DRAM at 89% of peak instead of the roughly 95% streaming ceiling..

**Evidence.** latency 0.416 -> 2.64 ms (0.16x vs parent 6.4); 1.1x T_SOL -> 6.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: Use built-in streaming cache intrinsics (ldcs / stcs) in the vectorized GELU kernel

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_kernel_vec4: 0.39 -> 0.38 ms; total 0.39 -> 0.38 ms; because the kernel is DRAM-bound at 89% of peak and default cache policy wastes L2 capacity on streaming data that is never reused..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.3: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms; total 0.416 -> 0.4 ms; because about 26 µs of host-side dispatch, launch checks, and config recomputation sits in front of a kernel already at 89% of DRAM peak..

**Evidence.** latency 0.416 -> 2.46 ms (0.17x vs parent 6.4); 1.1x T_SOL -> 6.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.4: Minimize global memory traffic with streaming (evict-first) cache hints

**Claim.** Minimize global memory accesses. Prediction: gelu_fused_vec4_kernel: 0.38 -> 0.365 ms; total 0.39 -> 0.37 ms; because the kernel streams 537 MB through L2 with default caching, which pollutes L2 with read-once and write-once lines and limits achieved DRAM bandwidth to 89% of peak..

**Evidence.** latency 0.416 -> 0.441 ms (0.94x vs parent 6.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: streaming cache hints on the vec4 load and store (optimization 12, other)

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.416 -> 0.4 ms; because the streaming input and output compete for L2 capacity and hold DRAM throughput at 89% of peak instead of the achievable ~95%..

**Evidence.** latency 0.416 -> 1.65 ms (0.25x vs parent 6.13); 1.1x T_SOL -> 4.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.6: Loop unrolling with multiple in-flight 16-byte loads per thread

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.37 ms; total 0.416 -> 0.39 ms; because the kernel runs at 89% of DRAM peak with only one 16-byte load in flight per thread, so unrolling adds memory-level parallelism to push toward the roughly 93% achievable ceiling..

**Evidence.** latency 0.416 -> 0.509 ms (0.82x vs parent 6.13); 1.1x T_SOL -> 1.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: Substitute the default loads and stores with streaming cache-hinted intrinsics (optimization 14)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: gelu_fused_vec4_kernel: 0.39 -> 0.38 ms; total 0.416 -> 0.406 ms; because streaming loads and stores avoid L2 pollution and write-allocate overhead on single-use data, leaving the kernel at the DRAM bandwidth ceiling..

**Evidence.** latency 0.416 -> 0.426 ms (0.98x vs parent 6.13); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.8: Maximize occupancy by capping registers per thread

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because 38 registers per thread cap resident threads at 75% (62% achieved), limiting the outstanding loads needed to saturate DRAM..

**Evidence.** latency 0.418 -> 0.43 ms (0.97x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.9: Capture the GELU launch in a CUDA graph (optimization 14)

**Claim.** Profile the code and capture CUDA graphs in the __init__ function. Prediction: gelu_kernel_vec4: 0.39 -> 0.39 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.10: Maximize occupancy by capping register usage (Optimization 5)

**Claim.** Maximize occupancy without excessive register usage. Prediction: gelu_kernel_vec4: 0.38 -> 0.37 ms; total 0.39 -> 0.37 ms; because register-limited occupancy (6 blocks/SM, 75% theoretical) leaves DRAM request concurrency below what the 100%-occupancy configuration can sustain..

**Evidence.** latency 0.418 -> 0.43 ms (0.97x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.11: streaming cache hints (ldcs / stcs) for the GELU kernel

**Claim.** (unlabeled). Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.418 -> 0.4 ms; because the kernel runs at 89% of peak DRAM bandwidth and streaming data currently pollutes L2 with default caching, so cache-hinted loads and stores raise effective DRAM efficiency..

**Evidence.** latency 0.418 -> 0.438 ms (0.95x vs parent 6.11); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.12: streaming cache hints for the GELU kernel (optimization 10, memory access pattern)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because streaming data is evicting through L2 with normal write-allocate policy, and DRAM sits at 89% of peak, leaving a small gap to the 0.39 ms SOL..

**Evidence.** latency 0.419 -> 0.437 ms (0.96x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: streaming cache hints on the vectorized GELU kernel

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.419 -> 0.4 ms; because L2 pollution from streaming, no-reuse traffic keeps DRAM efficiency below peak..

**Evidence.** latency 0.419 -> 0.436 ms (0.96x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: Streaming (evict-first) cache hints on the float4 loads and stores

**Claim.** Any other optimizations that you think are relevant. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.419 -> 0.4 ms; because streaming L2 allocation on loads and stores causes eviction churn (62% L2 hit on a single-pass stream), which keeps DRAM below its achievable peak..

**Evidence.** latency 0.419 -> 0.438 ms (0.96x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: streaming cache hints on the vectorized GELU kernel

**Claim.** Use built-in CUDA primitive functions. Prediction: gelu_kernel_vec4: 0.39 -> 0.37 ms; total 0.39 -> 0.37 ms; because streaming reads and writes with default cache policy leave the kernel at 89% of DRAM peak with 62% L2 hits on data that is never reused, so non-temporal hints should lift effective DRAM throughput toward ~94%..

**Evidence.** latency 0.419 -> 0.436 ms (0.96x vs parent 3.10); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
