# Why each kernel change worked (or didn't): Prob(kb-level2, 26)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 1.6 ms (58.0 GFLOP, 2215 MB, memory-bound).

Best kernel 5.3: 4.34 ms = 37% of speed of light.

Verdicts: confirmed 19, failed 46, inconclusive 5, refuted 43.

## Changes

### 1.0: Chosen optimization: fuse the memory-bound epilogue into one custom kernel (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.3 -> 7.46 ms (1.51x vs parent 0); 7.0x T_SOL -> 4.7x T_SOL; largest GPU-time changes: `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; `epi_vec4_kernel(float4 const*, float4 const*, float4*, long)` 0.00 -> 2.27 ms; counters: epi_vec4_kernel(const float4 *, const float4 *, float4 *, long): 2.33 ms, DRAM 89% of peak, SM 9%, occupancy 88%, tensor pipe 0%, L1 hit 0%, L2 hit 50%, 32 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.6: Diagnosis (best path)

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.46 -> 5.77 ms (1.29x vs parent 1.0); 4.7x T_SOL -> 3.6x T_SOL; largest GPU-time changes: `epi_bias_vec4_kernel(float4 const*, float const*, float4 con` 0.00 -> 2.29 ms; `epi_vec4_kernel(float4 const*, float4 const*, float4*, long)` 2.27 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.19 -> 0.00 ms; counters: epi_bias_vec4_kernel(const float4 *, const float *, const float4 *, float4 *, long, uns...: 2.35 ms, DRAM 88% of peak, SM 11%, occupancy 95%, tensor pipe 0%, L1 hit 2%, L2 hit 50%, 25 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.7: (untitled) (best path)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 5.77 -> 4.48 ms (1.29x vs parent 2.6); 3.6x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `nhwc_to_nchw_epi_kernel(float const*, float const*, float co` 0.00 -> 2.60 ms; `epi_bias_vec4_kernel(float4 const*, float const*, float4 con` 2.29 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 1.54 -> 0.00 ms; counters: nhwc_to_nchw_epi_kernel(const float *, const float *, const float *, float *, long, long): 2.40 ms, DRAM 86% of peak, SM 29%, occupancy 95%, tensor pipe 0%, L1 hit 8%, L2 hit 50%, 26 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 4.0: Vectorize the epilogue's global-memory accesses (Optimization 2, coalesced/wide access) (best path)

**Claim.** Coalesce global memory accesses. Prediction: nhwc_to_nchw_epi_kernel: 2.6 -> 2.15 ms; total 5.87 -> 5.42 ms; because scalar 4-byte global loads and stores in the epilogue leave the kernel issuing many small memory requests and under-using DRAM bandwidth..

**Evidence.** latency 4.48 -> 4.4 ms (1.02x vs parent 3.7); 2.8x T_SOL -> 2.7x T_SOL; largest GPU-time changes: `nhwc_to_nchw_epi_kernel(float const*, float const*, float co` 2.60 -> 0.00 ms; `nhwc_to_nchw_epi_v4_kernel(float const*, float const*, float` 0.00 -> 2.29 ms; `sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 2.85 -> 2.31 ms; counters: nhwc_to_nchw_epi_v4_kernel(const float *, const float *, const float *, float *, long, ...: 2.33 ms, DRAM 89% of peak, SM 14%, occupancy 95%, tensor pipe 0%, L1 hit 50%, L2 hit 51%, 20 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.63 ms, DRAM 63% of peak, SM 37%, occupancy 13%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: Enable cuDNN autotuning for the transposed-conv (dgrad) kernel (best path)

**Claim.** Any other optimizations that you think are relevant. Prediction: nhwc dgrad conv kernel (sm80_xmma_dgrad_implicit_gemm): 2.31 -> 1.8 ms; total 4.96 -> 4.45 ms; because the transposed-conv kernel runs at 13% occupancy and 23% tensor-pipe utilization with a heuristically selected configuration..

**Evidence.** latency 4.4 -> 4.34 ms (1.01x vs parent 4.0); 2.7x T_SOL -> 2.7x T_SOL; largest GPU-time changes: `sm80_xmma_dgrad_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_n` 0.00 -> 4.78 ms; `sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 2.31 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 0.18 -> 0.13 ms; counters: nhwc_to_nchw_epi_v4_kernel(const float *, const float *, const float *, float *, long, ...: 2.34 ms, DRAM 89% of peak, SM 14%, occupancy 95%, tensor pipe 0%, L1 hit 50%, L2 hit 51%, 20 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.1: Fuse the post-convolution elementwise chain into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.3 -> 7.54 ms (1.50x vs parent 0); 7.0x T_SOL -> 4.7x T_SOL; largest GPU-time changes: `fused_add_hardswish_mul_kernel(float const*, float const*, f` 0.00 -> 2.30 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; counters: fused_add_hardswish_mul_kernel(const float *, const float *, float *, long, bool): 2.34 ms, DRAM 89% of peak, SM 13%, occupancy 72%, tensor pipe 0%, L1 hit 0%, L2 hit 50%, 40 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: Fuse the post-convolution elementwise chain into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.3 -> 6.95 ms (1.63x vs parent 0); 7.0x T_SOL -> 4.3x T_SOL; largest GPU-time changes: `fused_bias_hardswish_mul_kernel(float const*, float const*, ` 0.00 -> 5.59 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; counters: fused_bias_hardswish_mul_kernel(const float *, const float *, const float *, float *, l...: 3.03 ms, DRAM 69% of peak, SM 71%, occupancy 66%, tensor pipe 1%, L1 hit 8%, L2 hit 50%, 36 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: Fuse the post-convolution elementwise chain into one custom CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.3 -> 7.48 ms (1.51x vs parent 0); 7.0x T_SOL -> 4.7x T_SOL; largest GPU-time changes: `fused_add_hardswish_mul_kernel(float const*, float const*, f` 0.00 -> 2.42 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 2.30 -> 0.00 ms; counters: fused_add_hardswish_mul_kernel(const float *, const float *, float *, long): 2.42 ms, DRAM 86% of peak, SM 11%, occupancy 94%, tensor pipe 0%, L1 hit 0%, L2 hit 50%, 32 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: Replace F.convtranspose3d and the elementwise kernel with one inline CUDA direct transposed-convolution kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.1: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.2: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 6.95 -> 4.55 ms (1.53x vs parent 1.2); 4.3x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `fused_bias_hardswish_mul_kernel(float const*, float const*, ` 5.59 -> 0.00 ms; `bias_hardswish_mul_tiled_kernel(float const*, float const*, ` 0.00 -> 2.27 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 1.54 -> 0.00 ms; counters: bias_hardswish_mul_tiled_kernel(const float *, const float *, const float *, float *, i...: 2.33 ms, DRAM 89% of peak, SM 16%, occupancy 95%, tensor pipe 0%, L1 hit 8%, L2 hit 50%, 28 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.3: Fuse the NHWC→NCHW layout transform and the post-conv elementwise chain into one inline CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.4: fold the conv bias add into the custom fused epilogue kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.46 -> 5.86 ms (1.27x vs parent 1.0); 4.7x T_SOL -> 3.7x T_SOL; largest GPU-time changes: `epi_bias_vec4_kernel(float4 const*, float4 const*, float con` 0.00 -> 2.35 ms; `epi_vec4_kernel(float4 const*, float4 const*, float4*, long)` 2.27 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.19 -> 0.00 ms; counters: epi_bias_vec4_kernel(const float4 *, const float4 *, const float *, float4 *, long, lon...: 2.35 ms, DRAM 88% of peak, SM 17%, occupancy 95%, tensor pipe 0%, L1 hit 2%, L2 hit 50%, 30 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.5: fold the ConvTranspose3d bias add into the existing inline CUDA epilogue

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.46 -> 5.76 ms (1.30x vs parent 1.0); 4.7x T_SOL -> 3.6x T_SOL; largest GPU-time changes: `epi_vec4_kernel(float4 const*, float4 const*, float4*, float` 0.00 -> 2.29 ms; `epi_vec4_kernel(float4 const*, float4 const*, float4*, long)` 2.27 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.19 -> 0.00 ms; counters: epi_vec4_kernel(const float4 *, const float4 *, float4 *, const float *, long, int, long): 2.35 ms, DRAM 88% of peak, SM 17%, occupancy 95%, tensor pipe 0%, L1 hit 2%, L2 hit 50%, 30 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 13%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.7: Fold the bias add into the existing inline CUDA epilogue kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.46 -> 5.91 ms (1.26x vs parent 1.0); 4.7x T_SOL -> 3.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.8: Move the ConvTranspose3d bias add into the existing fused CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.48 -> 6.24 ms (1.20x vs parent 1.3); 4.7x T_SOL -> 3.9x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.9: Fold the ConvTranspose3d bias add into the fused inline CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.48 -> 6.14 ms (1.22x vs parent 1.3); 4.7x T_SOL -> 3.8x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.10: Fuse the NHWC→NCHW layout conversion into the inline CUDA elementwise kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 2.11: Fold the ConvTranspose3d bias add into the existing fused CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.48 -> 5.9 ms (1.27x vs parent 1.3); 4.7x T_SOL -> 3.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.12: fuse the bias add into the existing custom CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.54 -> 5.86 ms (1.29x vs parent 1.1); 4.7x T_SOL -> 3.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.13: Chosen optimization: Convert a PyTorch operation to inline CUDA C++ code

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.54 -> 5.86 ms (1.29x vs parent 1.1); 4.7x T_SOL -> 3.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.14: Bottleneck

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 2.15: Fuse the ConvTranspose3d bias-add into the custom CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 7.54 -> 5.93 ms (1.27x vs parent 1.1); 4.7x T_SOL -> 3.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: Diagnosis

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: phase-decomposed TF32 tensor-core kernel (replaces cuDNN dgrad + bias_hardswish_mul_tiled_kernel): 4.77 -> 1.9 ms; total 5.14 -> 2 ms; because the 2.1 GB NDHWC intermediate write+read and the low-occupancy, 23%-tensor-pipe cuDNN dgrad are both removed..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 3.1: 13, reorder/block the computation (batch-chunked producer-consumer blocking)

**Claim.** Reorder operations or blocks of operations. Prediction: bias_hardswish_mul_tiled_kernel: 2.27 -> 1.8 ms; total 5.14 -> 4.7 ms; because the conv output round-trips through DRAM (about 2.1 GB of avoidable traffic) between cuDNN and the epilogue kernel..

**Evidence.** latency 4.55 -> 7.62 ms (0.60x vs parent 2.2); 2.8x T_SOL -> 4.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 3.3: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 5.76 -> 4.74 ms (1.22x vs parent 2.5); 3.6x T_SOL -> 3.0x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.4: Shared-memory tile transpose fused into the epilogue (optimization 1)

**Claim.** Use shared memory to reduce global memory bandwidth usage. Prediction: fused epilogue (epi_vec4_kernel + nhwcToNchwKernel): 3.83 -> 2.35 ms; total 6.99 -> 5.45 ms; because the NHWC-to-NCHW round trip through DRAM is folded into the epilogue's single pass over the data..

**Evidence.** latency 5.76 -> 5.05 ms (1.14x vs parent 2.5); 3.6x T_SOL -> 3.1x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.5: Remove the NHWC→NCHW layout round-trip with a shared-memory tile transpose in the epilogue (Optimization 10)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: nhwcToNchwKernel (layout transpose): 1.54 -> 0 ms; total 6.99 -> 5.45 ms; because the NHWC→NCHW round-trip of the 1.07 GB conv output is folded into the fused epilogue's shared-memory tile..

**Evidence.** latency 5.76 -> 4.64 ms (1.24x vs parent 2.5); 3.6x T_SOL -> 2.9x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.6: Diagnosis

**Claim.** Convert an operation to CUDA C++ code. Prediction: nhwcToNchwKernel: 1.54 -> 0 ms; total 6.99 -> 5.45 ms; because the NHWC-to-NCHW layout round trip (2 GB of DRAM traffic) is removed by fusing the transpose into the epilogue.

**Evidence.** latency 5.76 -> 5.1 ms (1.13x vs parent 2.5); 3.6x T_SOL -> 3.2x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.8: Shared-memory tiled transpose fused into the epilogue (optimization 2)

**Claim.** Use shared memory to reduce global memory bandwidth usage. Prediction: nhwcToNchwKernel (NHWC→NCHW output transpose): 1.54 -> 0 ms.

**Evidence.** latency 5.77 -> 4.81 ms (1.20x vs parent 2.6); 3.6x T_SOL -> 3.0x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.9: Diagnosis

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel (cuDNN NHWC→NCDHW output conversion): 1.54 -> 0 ms; total 6.99 -> 5.45 ms; because the NHWC-to-NCHW round trip forces an extra full read and write of the 1.07 GB output that is removed when the convolution and epilogue both work in channels_last_3d..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 3.10: coalesced, shared-memory-tiled fused epilogue that absorbs the NHWC→NCHW transpose

**Claim.** Coalesce global memory accesses. Prediction: fused epilogue (epi_bias_vec4_kernel + nhwcToNchwKernel): 3.83 -> 2.4 ms; total 6.99 -> 5.6 ms; because the NHWC→NCHW layout round trip adds a second full DRAM sweep over the 1.07 GB output, and uncoalesced access would be the cost of removing it..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 3.11: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 5.86 -> 4.52 ms (1.30x vs parent 2.4); 3.7x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `epi_ndhwc_tile_kernel(float const*, float const*, float cons` 0.00 -> 2.39 ms; `epi_bias_vec4_kernel(float4 const*, float4 const*, float con` 2.35 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 1.54 -> 0.00 ms; counters: epi_ndhwc_tile_kernel(const float *, const float *, const float *, float *, long): 2.38 ms, DRAM 87% of peak, SM 23%, occupancy 72%, tensor pipe 0%, L1 hit 1%, L2 hit 50%, 36 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.12: Switch the conv output and epilogue to channelslast3d (NDHWC)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel (NCHW conversion after conv_transpose): 1.54 -> 0 ms; total 5.69 -> 4.1 ms; because the conv output is NCDHW while cuDNN computes in NHWC, forcing a full 1 GB read and write transpose that the channels_last_3d layout eliminates..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.13: Switch the conv to channelslast3d (Optimization 16)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel + nchwToNhwcKernel (layout conversions): 1.65 -> 0 ms; total 5.69 -> 4.7 ms; because the NCHW round-trip after the NHWC dgrad kernel is eliminated by keeping conv input, weight, and output in channels_last_3d..

**Evidence.** latency 5.86 -> 4.49 ms (1.31x vs parent 2.4); 3.7x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `epi_bias_vec4_kernel(float4 const*, float4 const*, float con` 2.35 -> 0.00 ms; `epi_tiled_transpose_kernel(float const*, float const*, float` 0.00 -> 2.33 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 1.54 -> 0.00 ms; counters: epi_tiled_transpose_kernel(const float *, const float *, const float *, float *, long, ...: 2.35 ms, DRAM 88% of peak, SM 35%, occupancy 98%, tensor pipe 0%, L1 hit 8%, L2 hit 50%, 31 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target (1.64 ms) no longer appears in the profile (fused or replaced), so whether it got faster can't be told.

### 3.14: switch the convolution to channelslast3d and fold the layout change into the epilogue (optimization 15)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction:  nhwcToNchwKernel + nchwToNhwcKernel (cuDNN layout transposes): 1.65 -> 0.11 ms.

**Evidence.** latency 5.86 -> 4.52 ms (1.30x vs parent 2.4); 3.7x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `epi_bias_vec4_kernel(float4 const*, float4 const*, float con` 2.35 -> 0.00 ms; `epi_transpose_kernel(float const*, float const*, float const` 0.00 -> 2.27 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 1.54 -> 0.00 ms; counters: epi_transpose_kernel(const float *, const float *, const float *, float *, long, long): 2.33 ms, DRAM 89% of peak, SM 18%, occupancy 96%, tensor pipe 0%, L1 hit 8%, L2 hit 50%, 26 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (1.68 -> 0.18 ms).

### 4.1: Tensor Core implicit-GEMM transposed conv with fused epilogue (optimization 8)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cuDNN dgrad + nhwc_to_nchw_epi_kernel (2.85 + 2.60 ms): 5.45 -> 2.1 ms; total 5.87 -> 2.3 ms; because the 2.15 GB DRAM round trip of the intermediate conv output (written by dgrad, reread by the epilogue) is eliminated, leaving only the 2.2 GB input/add/output floor plus overlapped TF32 compute..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 4.2: Dedicated CUDA streams to overlap the cuDNN dgrad with the fused epilogue (optimization 13)

**Claim.** Use dedicated CUDA streams. Prediction: nhwc_to_nchw_epi_kernel: 2.6 -> 2.6 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 4.3: Substitute the transposed-conv algorithm with a faster cuDNN choice (cudnn.benchmark)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: sm80_xmma dgrad implicit-GEMM conv: 2.85 -> 1.8 ms; total 5.87 -> 4.82 ms; because the default cuDNN heuristic picks a register-heavy, 12%-occupancy tile for the transposed convolution, and autotuning selects a faster algorithm for this fixed shape..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 4.4: Optimization 6, choose a better convolution algorithm

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: sm80_xmma dgrad implicit-GEMM kernel: 2.59 -> 1.6 ms; total 5.3 -> 4.3 ms; because cuDNN's heuristic-chosen dgrad algorithm runs at 12% occupancy with 227 registers and 23% tensor-pipe utilization, so autotuning should select a better-matched implicit-GEMM tiling..

**Evidence.** latency 4.49 -> 4.6 ms (0.98x vs parent 3.13); 2.8x T_SOL -> 2.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: Lower-precision tensor-core convolution (optimization 7)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: sm80_xmma_dgrad_implicit_gemm (TF32 fp32 -> FP16 tensor cores): 2.59 -> 1.2 ms; total 5.3 -> 3.6 ms; because the fp32 TF32 dgrad writes a 1.07 GB output at low tensor-pipe utilization, and halving that output in fp16 cuts both conv write traffic and the epilogue's read traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.6: vectorize the epilogue kernel's global memory accesses (Optimization 11/12)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: epi_tiled_transpose_kernel: 2.33 -> 2.15 ms; total 5.3 -> 5.12 ms; because the kernel issues 4-byte scalar global loads and stores, which limits memory-level parallelism and leaves DRAM bandwidth underused (88% of peak)..

**Evidence.** latency 4.49 -> 4.4 ms (1.02x vs parent 3.13); 2.8x T_SOL -> 2.7x T_SOL; largest GPU-time changes: `epi_tiled_transpose_kernel(float const*, float const*, float` 2.33 -> 0.00 ms; `epi_tiled_transpose_vec_kernel(float const*, float const*, f` 0.00 -> 2.32 ms; `sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 2.59 -> 2.42 ms; counters: epi_tiled_transpose_vec_kernel(const float *, const float *, const float *, float *, lo...: 2.35 ms, DRAM 88% of peak, SM 19%, occupancy 73%, tensor pipe 0%, L1 hit 2%, L2 hit 50%, 34 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.7: multi-stream batch pipelining of the conv and epilogue (Optimization 9)

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: epi_tiled_transpose_kernel: 2.33 -> 2.35 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 4.8: Diagnosis

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: fused transposed conv + epilogue (replaces `sm80_xmma_dgrad` 2.58 ms + `epi_ndhwc_tile_kernel` 2.39 ms): 4.97 -> 2 ms; total 5.36 -> 2.4 ms; because the 1.07 GB fp32 conv intermediate is written by the dgrad and re-read by the epilogue through DRAM, and the dgrad runs at 23% tensor pipe with 12% occupancy..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 4.9: Bottleneck

**Claim.** (unlabeled). Prediction: epi_ndhwc_tile_kernel (epilogue): 2.38 -> 1.6 ms; total 5.36 -> 4.6 ms; because the 1.07 GB conv intermediate is written to DRAM and read back, and chunking keeps the read in L2..

**Evidence.** latency 4.52 -> 8.15 ms (0.55x vs parent 3.11); 2.8x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.10: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 4.52 -> 8.67 ms (0.52x vs parent 3.11); 2.8x T_SOL -> 5.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.11: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 4.12: fuse the transposed convolution with the epilogue (optimization 3, kernel fusion)

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: fused transposed-conv+epilogue kernel (replaces sm80_xmma_dgrad 2.49 ms + epi_transpose_kernel 2.27 ms): 4.76 -> 2.2 ms; total 5.13 -> 2.5 ms; because the 1 GiB fp32 conv intermediate is written by dgrad and re-read by the epilogue, and the NCDHW→NDHWC input copy adds another full pass..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 4.13: Pipeline the batch across CUDA streams (optimization 7, multiple CUDA streams)

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: epi_transpose_kernel: 2.27 -> 2.27 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.14: Use FP16 Tensor Cores (optimization 9) for the conv path, with an FP16 intermediate

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: epi_transpose_kernel: 2.27 -> 1.8 ms; total 5.13 -> 3.7 ms; because the FP32 conv intermediate round-trip (1 GB write plus 1 GB read) dominates DRAM traffic, and FP16 halves the intermediate's bytes..

**Evidence.** latency 4.52 -> 4.48 ms (1.01x vs parent 3.14); 2.8x T_SOL -> 2.8x T_SOL; largest GPU-time changes: `epi_transpose_v4_kernel(float const*, float const*, float co` 0.00 -> 2.28 ms; `epi_transpose_kernel(float const*, float const*, float const` 2.27 -> 0.00 ms; `sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 2.49 -> 2.85 ms; counters: epi_transpose_v4_kernel(const float *, const float *, const float *, float *, long, long): 2.33 ms, DRAM 89% of peak, SM 13%, occupancy 95%, tensor pipe 0%, L1 hit 2%, L2 hit 50%, 22 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: Optimization: L2-resident batch-chunked producer-consumer pipelining

**Claim.** (unlabeled). Prediction: nhwc_to_nchw_epi_v4_kernel (now chunk_epi_v4_kernel): 2.29 -> 1.5 ms; total 4.96 -> 4.2 ms; because the full 1.07 GB conv intermediate is evicted from L2 and re-read from DRAM before the epilogue runs..

**Evidence.** latency 4.4 -> 8.22 ms (0.54x vs parent 4.0); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.1: pipeline the conv and the epilogue across batch chunks on two CUDA streams

**Claim.** Minimize global memory accesses. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 2.3 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.2: Pipeline the batch across CUDA streams (optimization 7)

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: nhwc_to_nchw_epi_v4_kernel (overlapped with dgrad conv): 2.29 -> 2.3 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.4: batch-chunk tiling so the conv output stays in L2 between dgrad and the epilogue

**Claim.** Tile operations for optimal cache utilization. Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.45 ms; total 5.1 -> 4.2 ms; because the epilogue re-reads the 1 GB conv output from DRAM after it has been evicted from L2, and batch chunking keeps each conv output chunk L2-resident so that read is served from cache..

**Evidence.** latency 4.4 -> 8.14 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.5: fuse the conv-output epilogue into the transposed-conv kernel (optimization 19)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: fused transposed-conv + epilogue kernel (replaces sm80 dgrad 2.42 ms + epi_tiled_transpose_vec 2.32 ms): 4.74 -> 2.4 ms; total 5.1 -> 2.7 ms; because the 2.1 GB DRAM round trip of the materialized NDHWC conv output between the conv and the epilogue is eliminated..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 5.6: batch-chunked epilogue so the conv intermediate stays in L2 (optimization 16)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.4 ms; because the epilogue re-reads the 1.07 GB conv intermediate from DRAM (88% DRAM utilization on about 3.2 GB of traffic), and batch chunking lets that intermediate hit in L2..

**Evidence.** latency 4.4 -> 6.18 ms (0.71x vs parent 4.6); 2.7x T_SOL -> 3.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.7: fuse the transposed convolution and its epilogue into one pass (optimization 17)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: cuDNN dgrad + epi_tiled_transpose_vec_kernel (fused into one phase-GEMM epilogue kernel): 4.74 -> 2 ms; total 5.1 -> 2.2 ms; because the conv output round-trips through DRAM (about 2.1 GB of write-then-read traffic) and the layout copies exist only to feed cuDNN's NDHWC dgrad..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 5.8: Phase 5, Optimization 7 (tensor cores via reduced precision)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: nhwc dgrad conv (sm80_xmma_dgrad_implicit_gemm, FP16 path): 2.85 -> 1.3 ms; total 5.87 -> 3.9 ms; because the FP32 TF32 implicit-GEMM kernel is register- and occupancy-limited at 23% tensor-pipe utilization and writes a 1.07 GB FP32 intermediate, which FP16 tensor-core execution with half-size output removes..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.9: Reduce global-memory passes by fusing the transposed convolution with its epilogue (optimization 16)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: nhwc dgrad + nhwc_to_nchw_epi_kernel (fused into one kernel): 5.45 -> 2 ms; total 5.87 -> 2.1 ms; because the 1 GB conv intermediate is written and re-read through DRAM and the separate layout-conversion passes are removed..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.10: Diagnosis

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: sm80_xmma_dgrad + nhwc_to_nchw_epi_kernel (serialized critical path, 2.85 + 2.60 ms): 5.45 -> 4.3 ms; total 5.87 -> 4.8 ms; because the DRAM-bound epilogue and the low-occupancy dgrad run back to back, leaving idle DRAM and SM capacity that pipelining fills..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.11: batch-chunked pipelining to keep the conv intermediate in L2 (optimization 13, Minimize data movement)

**Claim.** Minimize data movement. Prediction: nhwc_to_nchw_epi_kernel: 2.6 -> 1.8 ms; total 5.87 -> 5.07 ms; because the 1.07 GB NDHWC conv intermediate is written to and re-read from DRAM, so the epilogue is DRAM-bound at about 3.2 GB instead of about 2.15 GB..

**Evidence.** latency 4.48 -> 8.67 ms (0.52x vs parent 3.7); 2.8x T_SOL -> 5.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.12: Use registers efficiently (two spatial tiles per thread)

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: epi_transpose_v4_kernel: 2.28 -> 2.05 ms; total 5.55 -> 5.32 ms; because per-block overhead (262k small blocks with barriers and redundant bias loads) and limited bytes in flight keep the kernel below its DRAM roofline..

**Evidence.** latency 4.48 -> 4.49 ms (1.00x vs parent 4.14); 2.8x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.13: Diagnosis

**Claim.** Double buffering. Prediction: epi_transpose_v4_kernel: 2.28 -> 1.6 ms; total 5.55 -> 4.9 ms; because the conv output's DRAM round trip (about 1.07 GB of the epilogue's ~3.2 GB traffic) is replaced by L2 hits within each batch chunk..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 5.14: Optimization: L2-resident batch chunking with streaming cache hints

**Claim.** Convert an operation to CUDA C++ code. Prediction: epi_transpose_v4_kernel: 2.28 -> 1.55 ms; total 5.55 -> 4.8 ms; because the conv output makes a full DRAM round trip (about 1.07 GB of extra reads) between cuDNN and the epilogue, which L2-resident chunking removes..

**Evidence.** latency 4.48 -> 8.11 ms (0.55x vs parent 4.14); 2.8x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.15: Diagnosis

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: conv dgrad + epi_transpose_v4_kernel (2.85 + 2.28 ms) -> fused TF32 wmma convT+epilogue kernel (2.0 ms): 5.13 -> 2 ms; total 5.55 -> 2.25 ms; because the 1 GiB NDHWC conv intermediate is written by cuDNN and re-read by the epilogue (about 2 GiB of extra DRAM traffic), and the cuDNN dgrad kernel runs at 12% occupancy with only 23% tensor-pipe utilization..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 6.0: pipeline the dgrad and epilogue across two CUDA streams (optimization 17)

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.33 -> 1.3 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.1: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 4.34 -> 5.91 ms (0.73x vs parent 5.3); 2.7x T_SOL -> 3.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.2: Choose a better convolution algorithm (optimization 5)

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: sm80_xmma_dgrad_implicit_gemm (NHWC, 227 regs, 12% occupancy): 4.78 -> 2.5 ms; total 7.35 -> 5.1 ms; because the NHWC dgrad kernel is occupancy- and latency-bound (12% occupancy, 23% tensor pipe) far above its ~0.45 ms TF32 compute bound..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.3: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 4.4 -> 4.48 ms (0.98x vs parent 4.0); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: Bottleneck review

**Claim.** Minimize global memory accesses. Prediction: direct_copy (x NCDHW→NDHWC layout copy): 0.18 -> 0.11 ms; total 4.96 -> 4.89 ms; because the generic PyTorch copy streams the input activation through DRAM at only 59% of peak, an extra un-tiled round trip that a vectorized shared-memory transpose removes..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 6.5: Diagnosis

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). (The plan's Prediction line is not in the expected format.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.6: overlap the cuDNN dgrad and the epilogue by pipelining over batch chunks on two CUDA streams

**Claim.** Pipeline operations to better overlap computation and data movement. (The plan's Prediction line is not in the expected format.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.7: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** latency 4.4 -> 8.22 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: Minimize global memory accesses by chunking the batch so the conv intermediate stays in L2

**Claim.** Minimize global memory accesses. Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.35 ms; because the epilogue re-reads the 1.07 GB conv intermediate from DRAM (only 50% L2 hits), which chunking the batch so each chunk stays L2-resident removes..

**Evidence.** latency 4.4 -> 8.14 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.9: L2-resident batch chunking of the conv-transpose output (optimization 5)

**Claim.** Use L2 persisting cache window to keep frequently reused tensors resident in L2. Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.4 ms; because the full 1.07 GB conv intermediate round-trips through DRAM between cuDNN dgrad and the epilogue, and chunking keeps each chunk's intermediate resident in L2..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.10: multi-stream batch pipelining of the dgrad conv and the fused epilogue (Optimization 2)

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: epi_tiled_transpose_vec_kernel (exposed wall time): 2.32 -> 1.8 ms; total 4.4 -> 3.6 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 6.11: (untitled)

**Claim.** (unlabeled). (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 6.12: fuse the transposed convolution and epilogue into one tensor-core kernel (optimization 8)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: conv dgrad + nhwc_to_nchw_epi_kernel: 5.45 -> 2.3 ms; total 5.87 -> 2.7 ms; because the 1.07 GB conv intermediate is written and re-read through DRAM and the epilogue runs as a separate bandwidth-bound pass..

**Evidence.** latency 4.48 -> 4.62 ms (0.97x vs parent 3.7); 2.8x T_SOL -> 2.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.13: Diagnosis

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: nhwc dgrad implicit-GEMM conv kernel: 2.85 -> 1.9 ms; total 5.87 -> 4.92 ms; because the convolution's low occupancy (12%) and 227-register tile from the default cuDNN heuristic leave it about 3x above its memory floor, and autotuning selects a faster algorithm for this exact shape..

**Evidence.** latency 4.48 -> 4.54 ms (0.99x vs parent 3.7); 2.8x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.14: choose a better cuDNN convolution algorithm (optimization 9)

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: dgrad implicit-GEMM conv kernel: 2.85 -> 1.9 ms; total 5.87 -> 4.9 ms; because the heuristic-selected conv algorithm runs at 12% occupancy with 23% tensor-pipe utilization, and autotuning selects a faster algorithm for this shape..

**Evidence.** latency 4.48 -> 4.4 ms (1.02x vs parent 3.7); 2.8x T_SOL -> 2.7x T_SOL; largest GPU-time changes: `nhwc_to_nchw_epi_kernel(float const*, float const*, float co` 2.60 -> 0.00 ms; `nhwc_to_nchw_epi_vec_kernel(float const*, float const*, floa` 0.00 -> 2.29 ms; `sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 2.85 -> 2.49 ms; counters: nhwc_to_nchw_epi_vec_kernel(const float *, const float *, const float *, float *, long,...: 2.33 ms, DRAM 89% of peak, SM 14%, occupancy 95%, tensor pipe 0%, L1 hit 50%, L2 hit 51%, 20 registers/thread; sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize256x64x...: 1.64 ms, DRAM 63% of peak, SM 37%, occupancy 12%, tensor pipe 23%, L1 hit 2%, L2 hit 83%, 227 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: Restructure the pipeline to cut DRAM passes (optimization 17)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: nhwc_to_nchw_epi_v4_kernel: 2.33 -> 1.6 ms; total 7.35 -> 6.6 ms; because the conv output round-trips through DRAM (1.07 GB written by dgrad, then re-read by the epilogue), and chunking keeps that read in L2..

**Evidence.** latency 4.34 -> 8.26 ms (0.53x vs parent 5.3); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: Replace the stride-2 transposed conv with a sub-pixel (phase-decomposed) stride-1 forward conv

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: sm80_xmma_dgrad_implicit_gemm (transposed conv, cuDNN) → fprop phase-decomposed conv: 4.78 -> 1.8 ms; total 7.35 -> 4.4 ms; because the stride-2 transposed conv runs as a low-occupancy, 227-register dgrad kernel at about 12 TFLOP/s, and the phase-decomposed stride-1 forward conv replaces it with a well-tiled implicit GEMM..

**Evidence.** latency 4.34 -> 4.48 ms (0.97x vs parent 5.3); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: Bottleneck

**Claim.** Minimize global memory accesses. Prediction: conv dgrad + nhwc_to_nchw_epi_v4_kernel (NCU: 1.64 + 2.34 ms): 3.97 -> 2 ms; total 4.34 -> 2.3 ms; because the 1.07 GB NDHWC intermediate is written by dgrad and re-read by the epilogue, which adds about 2.1 GB of DRAM traffic on top of the 2.2 GB minimum..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 7.3: Diagnosis

**Claim.** Pipeline operations to better overlap computation and data movement. Prediction: nhwc_to_nchw_epi_v4_kernel exposed time: 2.34 -> 1.2 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.4: Overlap the cuDNN dgrad with the epilogue using multiple CUDA streams (optimization 7)

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 2.29 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.5: Batch-tiled epilogue so the conv intermediate stays in L2 (Optimization 8: tile for cache utilization)

**Claim.** Tile operations for optimal cache utilization. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 1.6 ms; total 4.96 -> 4.3 ms; because its 1 GB read of the conv output goes to DRAM, and the batch-tiled chunks keep that intermediate L2-resident so the epilogue reads it from L2..

**Evidence.** latency 4.4 -> 8.33 ms (0.53x vs parent 4.0); 2.7x T_SOL -> 5.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Optimization 10, select a faster cuDNN convolution algorithm

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: sm80_xmma_dgrad_implicit_gemm (cuDNN conv-transpose kernel): 2.31 -> 1.4 ms; total 4.96 -> 4.05 ms; because the heuristic-selected kernel runs at 13% occupancy with 227 registers and only 23% tensor-pipe utilization, and autotuning should find a configuration closer to the DRAM bound for the 1.07 GB output write..

**Evidence.** latency 4.4 -> 4.54 ms (0.97x vs parent 4.0); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: Diagnosis

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 1.7 ms; total 4.96 -> 4.3 ms; because the 1 GB conv intermediate is written by cuDNN and re-read from DRAM by the epilogue, and batch tiling keeps that re-read in L2..

**Evidence.** latency 4.4 -> 8.26 ms (0.53x vs parent 4.0); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: chunk the batch so the conv intermediate stays in L2 (Minimize global memory accesses)

**Claim.** Minimize global memory accesses. Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.3 ms; because the 1.07 GB conv-intermediate DRAM read-back is removed by consuming each 16 MB chunk from L2..

**Evidence.** latency 4.4 -> 8.21 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: Bottleneck: The epilogue kernel epitiledtransposeveckernel takes 2.32 ms (45% of the 5.10 ms profile) and runs at 88%...

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.7 ms; total 5.1 -> 4.5 ms; because the epilogue re-reads the full 1.07 GB conv tensor from DRAM after dgrad has evicted it from L2 (DRAM at 88% of peak, L2 hit 50%).

**Evidence.** latency 4.4 -> 8.2 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: Bottleneck

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.7 ms; total 5.1 -> 4.5 ms; because the 1.07 GB conv output round-trips through DRAM between the cuDNN dgrad and the epilogue, and the chunked streaming lets the epilogue read it from L2..

**Evidence.** latency 4.4 -> 8.07 ms (0.55x vs parent 4.6); 2.7x T_SOL -> 5.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: Merge the ConvTranspose3d (dgrad) and the epilogue into one kernel (optimization 9, merge high-level operations)

**Claim.** Merge high-level operations. Prediction: dgrad + epi_tiled_transpose_vec_kernel (4.74 ms combined): 4.74 -> 2 ms; total 5.1 -> 2.1 ms; because the NDHWC intermediate (1.07 GB written by cuDNN and re-read by the epilogue) and the layout-conversion copies are eliminated by a single fused gather-GEMM kernel that writes NCDHW output directly..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 7.12: Merge the conv and epilogue into a batch-chunked pipeline (optimization 10, merge high-level operations)

**Claim.** Merge high-level operations. Prediction: nhwc_to_nchw_epi_vec_kernel: 2.29 -> 1.6 ms; total 5.15 -> 4.4 ms; because the conv output round-trip through DRAM (1.07 GB write-back plus 1.07 GB re-read) is replaced by an L2-resident hand-off between the conv and epilogue on each batch chunk..

**Evidence.** latency 4.4 -> 8.33 ms (0.53x vs parent 6.14); 2.7x T_SOL -> 5.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: overlap the convolution and the epilogue with multiple CUDA streams (optimization 4)

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: nhwc_to_nchw_epi_vec_kernel: 2.29 -> 2.3 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.14: Substitute the cuDNN dgrad algorithm with an autotuned one (cudnn.benchmark)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: sm80_xmma_dgrad_implicit_gemm (cuDNN conv_transpose3d dgrad): 2.49 -> 1.5 ms; total 5.15 -> 4.16 ms; because the default heuristic selects a 227-register, 12%-occupancy tile that leaves the tensor pipe at 23% and DRAM underused, and autotuning replaces it with a faster algorithm..

**Evidence.** latency 4.4 -> 4.57 ms (0.96x vs parent 6.14); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: Fuse the transposed conv and epilogue into one pass (optimization 17)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: fused_convT_epi_kernel (replaces dgrad + epilogue): 4.78 -> 2.4 ms; total 5.15 -> 2.4 ms; because the 1.07 GB NDHWC intermediate is written and re-read (about 2.1 GB of avoidable DRAM traffic) and the input channels-last copy pass is eliminated..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 8.0: Optimization: Sub-pixel (parity) decomposition of the transposed convolution, with a fused TF32 WMMA kernel and in-ke...

**Claim.** (unlabeled). Prediction: sm80_xmma_dgrad + nhwc_to_nchw_epi_v4_kernel: 7.11 -> 2.3 ms; total 4.34 -> 2 ms; because the 1.07 GB conv intermediate (written by dgrad, re-read by the epilogue, plus a layout transpose) and the 227-register, 12%-occupancy dgrad kernel are replaced by one fused kernel whose DRAM traffic drops to the 2.2 GB floor..

**Evidence.** latency 4.34 -> 11 ms (0.39x vs parent 5.3); 2.7x T_SOL -> 6.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: Optimization: L2-resident batch chunking of the transposed convolution and epilogue

**Claim.** Convert an operation to CUDA C++ code. Prediction: nhwc_to_nchw_epi_v4_kernel (epilogue, now epi_chunk_kernel): 2.33 -> 1.6 ms; total 4.34 -> 3.6 ms; because the epilogue re-reads the 1.07 GB conv intermediate from DRAM, and chunked execution lets that read hit the 40 MB L2 instead..

**Evidence.** latency 4.34 -> 7.87 ms (0.55x vs parent 5.3); 2.7x T_SOL -> 4.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: overlap the epilogue with the transposed convolution using CUDA streams

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.33 -> 1.9 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.3: Tensor-core implicit GEMM for the transposed conv, with the epilogue fused into its store stage

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: dgrad + nhwc_to_nchw_epi_v4_kernel: 7.11 -> 2.3 ms; total 7.35 -> 2.4 ms; because the conv output round-trips through DRAM (2 × 1.07 GB) and the cuDNN dgrad runs at 12% occupancy with only 23% tensor-pipe use instead of using TF32 tensor cores at full rate.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 8.4: Autotune the cuDNN transposed-convolution algorithm (optimization 17)

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: sm80_xmma dgrad implicit-GEMM conv kernel: 2.31 -> 1.3 ms; total 4.96 -> 3.95 ms; because the cuDNN heuristic chose a low-occupancy 256x64x32 TF32 tile (227 registers, 13% occupancy, 23% tensor pipe) for this transposed-conv shape, and autotuning should select a more efficient algorithm..

**Evidence.** latency 4.4 -> 8.08 ms (0.54x vs parent 4.0); 2.7x T_SOL -> 5.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: Optimization: L2-resident batch chunking of the conv → epilogue pipeline

**Claim.** (unlabeled). Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 1.7 ms; total 4.96 -> 4.4 ms; because the epilogue re-reads the 1.07 GB conv intermediate from DRAM after cuDNN writes it, and chunking keeps each 33.5 MB chunk L2-resident so that read becomes an L2 hit..

**Evidence.** latency 4.4 -> 13 ms (0.34x vs parent 4.0); 2.7x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.6: Tile the work over the batch dimension for L2 reuse (optimization 2)

**Claim.** Tile operations for optimal cache utilization. Prediction: nhwc_to_nchw_epi_v4_kernel: 2.29 -> 1.7 ms; total 4.96 -> 4.4 ms; because the epilogue re-reads the 1.07 GB conv output from DRAM after the dgrad kernel has written it, and chunking lets those reads hit in L2..

**Evidence.** latency 4.4 -> 7.98 ms (0.55x vs parent 4.0); 2.7x T_SOL -> 5.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: enable cuDNN algorithm autotuning for the transposed convolution (optimization 10)

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: cudnn dgrad implicit-GEMM kernel: 2.31 -> 1.7 ms; total 4.96 -> 4.4 ms; because the default cuDNN heuristic chose a low-occupancy, register-heavy dgrad kernel (227 regs, 13% occupancy, 23% tensor pipe) for this shape, and benchmarking selects a better-suited algorithm..

**Evidence.** latency 4.4 -> 4.4 ms (1.00x vs parent 4.0); 2.7x T_SOL -> 2.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.8: Bottleneck

**Claim.** (unlabeled). Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.4 ms; because the conv intermediate is written to and re-read from DRAM (about 2.1 GB of avoidable round-trip traffic), so the epilogue is DRAM-bound at 88% of peak..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: Let cuDNN autotune the transposed-convolution algorithm (optimization 9)

**Claim.** Use cuBLASLt, cuBLAS, or cuDNN for GEMM and convolution operations instead of custom kernels. Prediction: sm80_xmma_dgrad_implicit_gemm (cuDNN ConvTranspose3d dgrad): 2.42 -> 1.6 ms; total 5.1 -> 4.3 ms; because the heuristic-selected indexed implicit-GEMM kernel runs at 12% occupancy with 227 registers/thread and only 23% tensor-pipe utilization, and autotuning selects a better-occupied algorithm..

**Evidence.** latency 4.4 -> 4.42 ms (1.00x vs parent 4.6); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.10: Merge the transposed convolution and its epilogue into one kernel (optimization 8, Merge high-level operations)

**Claim.** Merge high-level operations. Prediction: dgrad + epi_tiled_transpose_vec_kernel (fused into one kernel): 4.74 -> 2 ms; total 5.1 -> 2.1 ms; because the 1.07 GB NDHWC conv intermediate is written and then re-read (about 2.1 GB of avoidable DRAM traffic), and the input layout copy and convertTensor exist only to feed cuDNN..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 8.11: Diagnosis

**Claim.** Minimize data movement. Prediction: epi_tiled_transpose_vec_kernel: 2.32 -> 1.6 ms; total 5.1 -> 4.4 ms; because the epilogue re-reads the 1.07 GB conv intermediate from DRAM after cuDNN has written it, and L2-resident batch chunks remove those reads..

**Evidence.** latency 4.4 -> 8.11 ms (0.54x vs parent 4.6); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.12: Use global-memory pointers in the epilogue instead of staging through shared memory

**Claim.** Use pointers to global memory rather than copying to shared memory. Prediction: nhwc_to_nchw_epi_vec_kernel: 2.29 -> 2.1 ms; total 5.15 -> 4.96 ms; because shared-memory staging with a barrier and a single 16-byte load per thread leaves the epilogue at 89% of peak DRAM bandwidth, and the register-transpose version removes the barriers and issues 12 independent loads per thread to close part of that gap..

**Evidence.** latency 4.4 -> 4.64 ms (0.95x vs parent 6.14); 2.7x T_SOL -> 2.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: Restructure the epilogue to keep the conv output in L2 (optimization 21: reduce DRAM passes)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: nhwc_to_nchw_epi_vec_kernel: 2.29 -> 1.6 ms; total 5.15 -> 4.5 ms; because the 1.07 GB conv-output round trip through DRAM is replaced by L2-resident reads, so the epilogue no longer pays for re-reading the intermediate..

**Evidence.** latency 4.4 -> 8.25 ms (0.53x vs parent 6.14); 2.7x T_SOL -> 5.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: Fuse the input NCDHW→NDHWC conversion into one custom tiled kernel (optimization 15)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: aten::copy_ (input channels-last conversion): 0.2 -> 0.16 ms; total 5.15 -> 5.11 ms; because the input layout conversion is a separate generic full-tensor pass that a single vectorized shared-memory transpose kernel can make cheaper..

**Evidence.** latency 4.4 -> 4.48 ms (0.98x vs parent 6.14); 2.7x T_SOL -> 2.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: Bottleneck

**Claim.** (unlabeled). Prediction: nhwc_to_nchw_epi_vec_kernel: 2.29 -> 1.6 ms; total 4.4 -> 3.7 ms; because the epilogue re-reads the 1.07 GB NDHWC conv intermediate from DRAM (89% of peak bandwidth) instead of from L2.

**Evidence.** latency 4.4 -> 8.31 ms (0.53x vs parent 6.14); 2.7x T_SOL -> 5.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
