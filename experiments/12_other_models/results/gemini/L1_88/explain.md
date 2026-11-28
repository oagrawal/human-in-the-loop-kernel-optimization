# Why each kernel change worked (or didn't): Prob(kb-level1, 88)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.389 ms (0.0 GFLOP, 537 MB, memory-bound).

Best kernel 1.1: 0.414 ms = 94% of speed of light.

Verdicts: confirmed 8, refuted 12.

## Changes

### 1.1: To optimize the GELU activation function, we need to address the inefficiency caused by the multiple PyTorch kernel l... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.53 -> 0.414 ms (8.53x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_kernel_vectorized(const float *, float *, int): 0.38 ms, DRAM 89% of peak, SM 15%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 20 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.0: To address the inefficiencies of the original code, we have identified that the operation is memory-bound and suffers...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.53 -> 0.424 ms (8.33x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_kernel_vec4(const float *, float *, int): 0.40 ms, DRAM 88% of peak, SM 29%, occupancy 85%, tensor pipe 0%, L1 hit 0%, L2 hit 63%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: To optimize the given GELU implementation, we need to address the inefficiency of having multiple sequential PyTorch ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 3.53 -> 0.417 ms (8.47x vs parent 0); 9.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_kernel_vec(const float *, float *, int): 0.38 ms, DRAM 89% of peak, SM 15%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 20 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: The original implementation calculates the GELU activation function by executing a chain of individual PyTorch operat...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 3.53 -> 0.539 ms (6.55x vs parent 0); 9.1x T_SOL -> 1.4x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 1.17 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.59 -> 0.00 ms; counters: gelu_kernel(const float *, float *, unsigned long): 0.39 ms, DRAM 87% of peak, SM 23%, occupancy 85%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 16 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: The provided GELU implementation is already vectorized using float4 and is memory-bound. Given that the kernel is alr...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.414 -> 0.414 ms (1.00x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vectorized(float const*, float*, int)` 0.39 -> 0.39 ms; counters: gelu_kernel_vectorized(const float *, float *, int): 0.38 ms, DRAM 89% of peak, SM 15%, occupancy 84%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 18 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.1: To optimize the GELU implementation, we will perform the following steps:

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.414 -> 0.447 ms (0.93x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.2: To optimize the GELU kernel, I have identified and implemented the following improvements:

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.414 -> 0.414 ms (1.00x vs parent 1.1); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_vectorized(float const*, float*, int)` 0.39 -> 0.39 ms; counters: gelu_kernel_vectorized(const float *, float *, int): 0.38 ms, DRAM 89% of peak, SM 15%, occupancy 91%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 20 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.3: To optimize the GELU activation kernel, we will focus on maximizing memory throughput and minimizing instruction over...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.414 -> 0.655 ms (0.63x vs parent 1.1); 1.1x T_SOL -> 1.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.4: To improve the performance of the memory-bound GELU kernel, we will implement the following optimizations:

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.417 -> 0.867 ms (0.48x vs parent 1.2); 1.1x T_SOL -> 2.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.5: To optimize the GELU implementation, I will focus on reducing the overhead of kernel launches and improving the instr...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.417 -> 0.462 ms (0.90x vs parent 1.2); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.6: The original code is already quite efficient, utilizing a fused kernel and float4 vectorization. To further optimize ...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.417 -> 0.465 ms (0.90x vs parent 1.2); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.7: To improve the performance of the GELU activation function beyond the current 1.1x TSOL, we will optimize the CUDA ke...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.417 -> 0.62 ms (0.67x vs parent 1.2); 1.1x T_SOL -> 1.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.8: To address the inefficiencies in the original GELU CUDA kernel and move closer to the memory bandwidth speed of light...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.424 -> 0.463 ms (0.92x vs parent 1.0); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.9: To optimize the performance, I have refactored the GELU operation to move the PyTorch-side contiguous check and memor...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.424 -> 0.464 ms (0.91x vs parent 1.0); 1.1x T_SOL -> 1.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.10: The original code's GELU implementation is memory-bound (indicated by the 88% DRAM bandwidth usage) and uses a lambda...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.424 -> 0.425 ms (1.00x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.11: python

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 0.424 -> 0.414 ms (1.02x vs parent 1.0); 1.1x T_SOL -> 1.1x T_SOL; largest GPU-time changes: `gelu_kernel_main(float const*, float*, long)` 0.00 -> 0.39 ms; `gelu_kernel_vec4(float const*, float*, int)` 0.38 -> 0.00 ms; counters: gelu_kernel_main(const float *, float *, long): 0.38 ms, DRAM 89% of peak, SM 15%, occupancy 83%, tensor pipe 0%, L1 hit 0%, L2 hit 62%, 16 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.12: To optimize the latency of the memory-bound GELU kernel, we need to improve the utilization of the available DRAM ban...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.539 -> 0.414 ms (1.30x vs parent 1.3); 1.4x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.13: To optimize the existing GELU implementation, we will apply vectorized memory access using float4. The current implem...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.539 -> 0.415 ms (1.30x vs parent 1.3); 1.4x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.14: The execution of the GELU kernel is memory-bound, as indicated by the Nsight Compute profile showing 87% DRAM utiliza...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.539 -> 0.417 ms (1.29x vs parent 1.3); 1.4x T_SOL -> 1.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.15: To optimize the execution time of the provided GELU kernel, the most effective approach given the kernel is memory-bo...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 0.539 -> 0.465 ms (1.16x vs parent 1.3); 1.4x T_SOL -> 1.2x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).
