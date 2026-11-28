# Why each kernel change worked (or didn't): Prob(kb-level2, 21)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1378 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.962 ms (38.1 GFLOP, 1325 MB, memory-bound).

Best kernel 6.13: 6.39 ms = 15% of speed of light.

Verdicts: confirmed 22, failed 17, inconclusive 5, refuted 72.

## Changes

### 1.3: fuse the post-convolution pipeline in inline CUDA (best path)

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 10.7 ms (1.39x vs parent 0); 15.5x T_SOL -> 11.1x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.40 -> 1.58 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.20 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.14 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.58 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.86 ms, DRAM 73% of peak, SM 56%, occupancy 97%, tensor pipe 3%, L1 hit 43%, L2 hit 63%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.3: The aten::add kernel adds self.conv.bias to the convolution output, costing about 1.58 ms. Keep the Conv2d bias param... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 10.7 -> 9.23 ms (1.16x vs parent 1.3); 11.1x T_SOL -> 9.6x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 0.00 -> 2.92 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 5.59 -> 7.31 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 1.58 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.57 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 58%, occupancy 97%, tensor pipe 3%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.4: enable CUDA fast math (best path)

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. (The plan's Prediction line is not in the expected format.)

**Evidence.** latency 9.23 -> 8.52 ms (1.08x vs parent 2.3); 9.6x T_SOL -> 8.9x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 2.92 -> 1.73 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 3.02 -> 2.30 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.31 -> 7.30 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.59 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 71%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.76 ms, DRAM 78% of peak, SM 42%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: inconclusive.** faster, but the plan's Prediction line could not be parsed, so it was not checked.

### 4.10: The main inefficiency in the two custom kernels is their repeated Welford bookkeeping: each input updates a count, me... (best path)

**Claim.** (unlabeled). Prediction: transform_and_partial_stats_kernel + normalize_and_write_kernel: 4.03 -> 3.45 ms; total 8.52 -> 7.94 ms; because replacing repeated Welford updates and count merges with bounded raw-moment reductions reduces reduction arithmetic and partial-buffer traffic..

**Evidence.** latency 8.52 -> 8.43 ms (1.01x vs parent 3.4); 8.9x T_SOL -> 8.8x T_SOL; largest GPU-time changes: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.30 -> 6.98 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 2.30 -> 2.00 ms; `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 1.73 -> 1.46 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.60 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.71 ms, DRAM 79% of peak, SM 40%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: use TF32 Tensor Cores for the convolution (best path)

**Claim.** (unlabeled). Prediction: _5x_cudnn_ampere_scudnn_winograd` convolution kernel: 5.6 -> 1.8 ms; total 8.43 -> 4.63 ms; because the FP32 convolution can use A100 TF32 Tensor Core throughput instead of the slower Winograd path..

**Evidence.** latency 8.43 -> 8.42 ms (1.00x vs parent 4.10); 8.8x T_SOL -> 8.8x T_SOL; largest GPU-time changes: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 6.98 -> 7.31 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 2.00 -> 2.12 ms; `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 1.46 -> 1.58 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.60 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.72 ms, DRAM 79% of peak, SM 40%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.13: autotune cuDNN’s convolution algorithm (best path)

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.31 -> 2.6 ms; total 11 -> 6.31 ms; because autotuning can replace the low-occupancy Winograd FP32 kernel with a faster TF32-capable convolution algorithm..

**Evidence.** latency 8.42 -> 6.39 ms (1.32x vs parent 5.9); 8.8x T_SOL -> 6.6x T_SOL; largest GPU-time changes: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.31 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 1.58 ms; `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 0.00 -> 1.24 ms; counters: <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.72 ms, DRAM 79% of peak, SM 40%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 1.58 ms, DRAM 86% of peak, SM 27%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.32 -> 2.15 ms).

### 1.0: The main avoidable cost is materializing the convolution output after each of the add, multiply, and sigmoid operatio...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 23.8 ms (0.63x vs parent 0); 15.5x T_SOL -> 24.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.1: Replace the separate bias-add, scale, and sigmoid operations with one inline CUDA kernel. It reads each convolution o...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 11.7 ms (1.27x vs parent 0); 15.5x T_SOL -> 12.2x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.40 -> 1.58 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.20 -> 0.00 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.32 -> 5.57 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.58 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; affine_sigmoid_kernel(float *, const float *, const float *, long, long): 1.67 ms, DRAM 81% of peak, SM 55%, occupancy 86%, tensor pipe 2%, L1 hit 65%, L2 hit 62%, 18 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: convert the post-convolution operations to inline CUDA C++

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 12.2 ms (1.22x vs parent 0); 15.5x T_SOL -> 12.7x T_SOL; largest GPU-time changes: `output_kernel(float const*, float const*, float const*, floa` 0.00 -> 2.89 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.40 -> 1.58 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 2.20 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.58 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; output_kernel(const float *, const float *, const float *, const float *, const float *...: 2.72 ms, DRAM 50% of peak, SM 81%, occupancy 90%, tensor pipe 0%, L1 hit 43%, L2 hit 62%, 26 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: The profile shows a separate aten::add taking 1.58 ms, consistent with adding nn.Conv2d’s bias after the convolution....

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 10.7 -> 9.22 ms (1.16x vs parent 1.3); 11.1x T_SOL -> 9.6x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 0.00 -> 2.91 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 5.59 -> 7.29 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 1.58 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.58 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 58%, occupancy 97%, tensor pipe 3%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.1: fuse the Conv2d bias addition into the existing CUDA post-processing

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 10.7 -> 9.25 ms (1.16x vs parent 1.3); 11.1x T_SOL -> 9.6x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 0.00 -> 2.65 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 1.58 -> 0.00 ms; `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 1.54 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.59 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 58%, occupancy 97%, tensor pipe 3%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.2: The aten::add kernel is likely applying nn.Conv2d’s bias as a separate operation after cuDNN convolution. The selecte...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 10.7 -> 9.26 ms (1.16x vs parent 1.3); 11.1x T_SOL -> 9.6x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 0.00 -> 2.91 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 5.59 -> 7.31 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 1.58 -> 0.00 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.60 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 71%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 58%, occupancy 97%, tensor pipe 3%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.4: convert GroupNorm to inline CUDA. Keep the convolution unchanged, but replace the separate affine/sigmoid kernel and ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.7 -> 11.8 ms (0.99x vs parent 1.1); 12.2x T_SOL -> 12.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.5: The selected optimization is converting GroupNorm to inline CUDA C++. The custom operation also applies the existing ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.7 -> 14.3 ms (0.82x vs parent 1.1); 12.2x T_SOL -> 14.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.6: Use the permitted optimization to replace PyTorch’s GroupNorm operation with inline CUDA code. The CUDA path also com...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.7 -> 11.7 ms (1.00x vs parent 1.1); 12.2x T_SOL -> 12.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.7: Keep the convolution in PyTorch, but replace the separate affine-sigmoid kernel and GroupNorm call with one inline CU...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 11.7 -> 11.7 ms (1.00x vs parent 1.1); 12.2x T_SOL -> 12.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.8: The main removable overhead is the separate aten::add after the convolution: it adds self.conv.bias to the convolutio...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 12.2 -> 10.7 ms (1.14x vs parent 1.2); 12.7x T_SOL -> 11.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.9: The 1.58 ms aten::add is the Conv2d bias being applied as a separate full-tensor pass. I would keep the same convolut...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 12.2 -> 10.7 ms (1.14x vs parent 1.2); 12.7x T_SOL -> 11.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.10: The separate aten::add is the convolution bias being added after the cuDNN convolution. Keep self.conv.bias as a para...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 12.2 -> 10.6 ms (1.15x vs parent 1.2); 12.7x T_SOL -> 11.0x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.11: The main avoidable cost is the separate convolution-bias addition: the profile shows a standalone aten::add taking 1....

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 12.2 -> 10.7 ms (1.14x vs parent 1.2); 12.7x T_SOL -> 11.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.12: Apply the inline-CUDA optimization to the three pointwise operations after the convolution. Replace x + bias, x  scal...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 11.7 ms (1.27x vs parent 0); 15.5x T_SOL -> 12.2x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.13: Keep the convolution on cuDNN and replace the separate bias, scale, sigmoid, and GroupNorm operations with inline CUD...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 10.5 ms (1.42x vs parent 0); 15.5x T_SOL -> 10.9x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.14: Keep nn.Conv2d unchanged so cuDNN continues to handle the convolution. Replace the separate post-convolution add, mul...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 10.6 ms (1.41x vs parent 0); 15.5x T_SOL -> 11.0x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.15: The main avoidable cost is the sequence of full-tensor elementwise kernels between convolution and group normalizatio...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 14.9 -> 11.3 ms (1.32x vs parent 0); 15.5x T_SOL -> 11.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: Plan — use channels-last layout (optimization 19)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: the cuDNN convolution: 7.29 -> 2.5 ms; total 9.22 -> 4.43 ms; because channels-last should replace the low-utilization NCHW Winograd bottleneck with a more efficient convolution kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.1: substitute raw-moment statistics for Welford (optimization 9).

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: the two group-statistics kernels: 5.93 -> 4.7 ms; total 9.22 -> 8.3 ms; because this removes Welford’s repeated divisions and merge arithmetic from both custom kernels..

**Evidence.** latency 9.22 -> 8.94 ms (1.03x vs parent 2.0); 9.6x T_SOL -> 9.3x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.2: replace Welford reductions with sum/squared-sum reductions (14)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: transform_and_partial_stats_kernel: 2.91 -> 2.25 ms; total 9.22 -> 8.56 ms; because it removes serial per-element Welford updates and simplifies the partial-statistics reductions.

**Evidence.** latency 9.22 -> 8.93 ms (1.03x vs parent 2.0); 9.6x T_SOL -> 9.3x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.3: Plan — optimize cuDNN convolution algorithm selection

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.29 -> 6.2 ms; total 13.2 -> 12.1 ms; because cuDNN can replace the current low-occupancy Winograd kernel with a faster algorithm for the fixed shapes..

**Evidence.** latency 9.22 -> 7.35 ms (1.25x vs parent 2.0); 9.6x T_SOL -> 7.6x T_SOL; largest GPU-time changes: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.29 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 1.58 ms; `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 2.91 -> 1.60 ms; counters: <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 58%, occupancy 97%, tensor pipe 3%, L1 hit 47%, L2 hit 63%, 28 registers/thread; <unnamed>::transform_and_partial_stats_kernel(const float *, const float *, const float...: 1.60 ms, DRAM 43% of peak, SM 72%, occupancy 99%, tensor pipe 2%, L1 hit 45%, L2 hit 25%, 25 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.30 -> 2.15 ms).

### 3.5: minimize synchronization points.

**Claim.** (unlabeled). Prediction: the two GroupNorm reduction kernels: 5.94 -> 5.65 ms; total 9.23 -> 8.94 ms; because warp shuffles replace repeated block-wide synchronization during the reductions..

**Evidence.** latency 9.23 -> 9.35 ms (0.99x vs parent 2.3); 9.6x T_SOL -> 9.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.6: Plan — use cuDNN TF32 for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 7.31 -> 2.8 ms; total 9.23 -> 4.72 ms; because the FP32 convolution bottleneck can use A100 Tensor Core TF32 throughput instead of a non-Tensor-Core Winograd kernel..

**Evidence.** latency 9.23 -> 9.21 ms (1.00x vs parent 2.3); 9.6x T_SOL -> 9.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.7: use faster CUDA math intrinsics via compiler flags.

**Claim.** (unlabeled). Prediction: transform_and_partial_stats_kernel and normalize_and_write_kernel: 5.94 -> 5.2 ms; total 9.23 -> 8.49 ms; because faster exponential evaluation reduces the repeated sigmoid cost in both custom kernels..

**Evidence.** latency 9.23 -> 8.52 ms (1.08x vs parent 2.3); 9.6x T_SOL -> 8.9x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 2.92 -> 1.73 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 3.02 -> 2.30 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.31 -> 7.30 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.57 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 71%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.76 ms, DRAM 78% of peak, SM 42%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (5.93 -> 4.03 ms).

### 3.8: use channels-last memory format end-to-end (optimization 12)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN convolution: 6.97 -> 3.5 ms; total 12.4 -> 8.93 ms; because channels-last lets cuDNN use a more suitable, potentially Tensor Core-friendly convolution algorithm instead of the profiled Winograd FP32 kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.9: Enable cuDNN TF32 for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 6.97 -> 2.5 ms; total 9.25 -> 4.78 ms; because enabling TF32 lets the convolution use A100 Tensor Cores instead of the currently unused tensor pipe..

**Evidence.** latency 9.25 -> 11.7 ms (0.79x vs parent 2.1); 9.6x T_SOL -> 12.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.10: Plan — apply optimization 21: use channels-last layout throughout

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 6.97 -> 3.5 ms; total 9.25 -> 6.7 ms; because channels-last should let cuDNN use a more efficient convolution algorithm than the low-utilization Winograd path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.11: Apply optimization 6: enable TF32 Tensor Core execution for the convolution. The cuDNN convolution is the largest ind...

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: aten::cudnn_convolution: 6.98 -> 2.5 ms; total 9.25 -> 4.8 ms; because TF32 Tensor Core execution removes the slow non-Tensor-Core FP32 convolution bottleneck.

**Evidence.** latency 9.25 -> 9.23 ms (1.00x vs parent 2.1); 9.6x T_SOL -> 9.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.12: The two post-processing kernels use Welford updates and merges, which perform extra per-element arithmetic and divisi...

**Claim.** (unlabeled). Prediction: transform_and_partial_stats_kernel + normalize_and_write_kernel: 3.47 -> 3.05 ms; total 9.26 -> 8.84 ms; because replacing per-element Welford updates with centered sum/squared-sum reductions reduces statistics arithmetic while leaving the convolution and memory traffic unchanged.

**Evidence.** latency 9.26 -> 8.95 ms (1.03x vs parent 2.2); 9.6x T_SOL -> 9.3x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.13: 12 — use Tensor Cores for the convolution.

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: aten::cudnn_convolution: 7.31 -> 1.5 ms; total 9.26 -> 5.2 ms; because TF32 Tensor Core execution removes the dominant FP32 convolution throughput bottleneck..

**Evidence.** latency 9.26 -> 9.23 ms (1.00x vs parent 2.2); 9.6x T_SOL -> 9.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: enable fast CUDA math

**Claim.** (unlabeled). Prediction: transform_and_partial_stats_kernel: 2.91 -> 2.35 ms; total 9.26 -> 8.55 ms; because fast math reduces the per-element cost of sigmoid and reduction arithmetic in the custom kernels..

**Evidence.** latency 9.26 -> 8.51 ms (1.09x vs parent 2.2); 9.6x T_SOL -> 8.8x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 2.91 -> 1.73 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 3.02 -> 2.30 ms; `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.31 -> 7.33 ms; counters: _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1: 5.60 ms, DRAM 35% of peak, SM 22%, occupancy 24%, tensor pipe 0%, L1 hit 30%, L2 hit 70%, 126 registers/thread; <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.76 ms, DRAM 78% of peak, SM 42%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 62%, 28 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (2.91 -> 1.73 ms).

### 3.15: 15. Simplify operations.

**Claim.** Simplify operations where possible. Prediction: transform_and_partial_stats_kernel: 2.91 -> 2.15 ms; total 9.26 -> 8.5 ms; because this removes Welford’s serial accumulation dependency and merge arithmetic from the statistics pass..

**Evidence.** latency 9.26 -> 8.94 ms (1.04x vs parent 2.2); 9.6x T_SOL -> 9.3x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 4.0: keep the convolution and fused post-op in channels-last format

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.4 -> 1.25 ms; total 6.87 -> 5.3 ms; because channels-last input and weights avoid cuDNN’s NHWC↔NCHW staging conversions..

**Evidence.** latency 7.35 -> 8.31 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.1: Plan — keep the convolution and post-processing in channels-last layout

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 7.35 -> 5.77 ms; because post-processing consumes the convolution output in its existing channels-last layout and avoids writing a full NCHW copy.

**Evidence.** latency 7.35 -> 9 ms (0.82x vs parent 3.3); 7.6x T_SOL -> 9.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: keep convolution data channels-last end to end (optimization 9)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms.

**Evidence.** latency 7.35 -> 8.31 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.3: 15 — keep convolution data in channels-last format

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 7.35 -> 5.77 ms; because keeping the convolution output channels-last removes the costly conversion back to NCHW..

**Evidence.** latency 7.35 -> 8.39 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.4: Plan — use cuDNN’s TF32 Tensor Core path for the convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.33 -> 1.8 ms; total 11.4 -> 5.83 ms; because the current convolution uses a non-Tensor-Core Winograd kernel and TF32 lets cuDNN use A100 Tensor Core throughput..

**Evidence.** latency 8.51 -> 8.52 ms (1.00x vs parent 3.14); 8.8x T_SOL -> 8.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: use channels-last layout throughout

**Claim.** (unlabeled). Prediction: cuDNN convolution: 5.6 -> 2.5 ms; total 8.51 -> 5.41 ms; because channels-last layout can replace the dominant NCHW Winograd path with a more efficient cuDNN convolution path on A100..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.6: Apply optimization 16: use channels-last memory layout. The convolution is the largest bottleneck: cuDNN’s current FP...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 7.33 -> 3 ms; total 8.51 -> 5.2 ms; because channels-last enables cuDNN to select a more efficient convolution algorithm instead of the current tensor-pipe-idle Winograd path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.7: The selected optimization is channels-last memory format. The convolution dominates the profile at 7.33 ms, so the pl...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.33 -> 3.5 ms; total 11.4 -> 7.53 ms; because channels-last lets cuDNN use a more efficient convolution layout and avoids the slow NCHW Winograd path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.8: channels-last memory layout (15)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 7.3 -> 4.9 ms; total 8.52 -> 6.2 ms; because channels-last input and weights give cuDNN a more efficient NHWC convolution path, with only the required input layout conversion added when the caller supplies NCHW data..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.9: Optimization: shape-specific cuDNN algorithm autotuning

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.3 -> 5.5 ms; total 11.3 -> 9.54 ms; because shape-specific algorithm search can replace the low-occupancy Winograd convolution kernel with a faster cuDNN implementation..

**Evidence.** latency 8.52 -> 6.53 ms (1.30x vs parent 3.4); 8.9x T_SOL -> 6.8x T_SOL; largest GPU-time changes: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile` 7.30 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 1.58 ms; `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 0.00 -> 1.25 ms; counters: <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.76 ms, DRAM 77% of peak, SM 42%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 63%, 28 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 1.58 ms, DRAM 86% of peak, SM 27%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.31 -> 2.16 ms).

### 4.11: 13 — use A100 Tensor Cores for the convolution

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 7.3 -> 2 ms; total 11.3 -> 6.04 ms; because TF32 Tensor Cores accelerate the dominant convolution work that currently runs without Tensor Core utilization.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.12: change the convolution and custom-kernel layout to channels-last

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.3 -> 3 ms; total 8.52 -> 4.8 ms; because channels-last gives cuDNN a more suitable A100 convolution layout and makes the custom kernels access the data in that same layout.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.13: Enable cuDNN TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 7.3 -> 2.5 ms; total 8.52 -> 4.2 ms; because TF32 Tensor Cores accelerate the dominant convolution that currently has zero tensor-pipe utilization.

**Evidence.** latency 8.52 -> 8.53 ms (1.00x vs parent 3.7); 8.9x T_SOL -> 8.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: 8 — use Tensor Cores for the FP32 convolution via TF32.

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cuDNN convolution: 7.3 -> 1.5 ms; total 8.52 -> 2.72 ms; because the FP32 Winograd convolution bottleneck is replaced by a TF32 Tensor Core path.

**Evidence.** latency 8.52 -> 8.93 ms (0.95x vs parent 3.7); 8.9x T_SOL -> 9.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: use cuDNN TF32 Tensor Cores for the convolution (optimization 8)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: aten::cudnn_convolution: 7.3 -> 2.5 ms; total 11.3 -> 6.54 ms; because TF32 Tensor Cores increase throughput for the dominant FP32 convolution..

**Evidence.** latency 8.52 -> 8.52 ms (1.00x vs parent 3.7); 8.9x T_SOL -> 8.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: Keep the convolution output in channels-last format

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the bottleneck this removes is the convolution output’s redundant NHWC-to-NCHW layout conversion..

**Evidence.** latency 6.53 -> 7.81 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.1: 19 — use channels-last layout for the convolution and adapt the custom kernels to it.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the convolution result stays channels-last for the custom post-processing instead of being materialized in NCHW layout..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.2: merge the convolution output layout conversion into the custom postprocessing path

**Claim.** (unlabeled). Prediction:  `nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the custom postprocessing consumes the convolution output directly instead of paying for a full output-layout copy..

**Evidence.** latency 6.53 -> 7.74 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: 11 — Reorder the memory layout to avoid cuDNN’s output conversion

**Claim.** Reorder operations or blocks of operations. Prediction: NHWC-to-NCHW conversion: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because this removes the costly convolution-output layout materialization before the custom post-processing..

**Evidence.** latency 6.53 -> 8.31 ms (0.79x vs parent 4.9); 6.8x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.4: memory layout and coalesced access (optimization 11).

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: cuDNN convolution path: 3.4 -> 1.82 ms; total 7.35 -> 5.77 ms; because keeping the convolution result channels-last removes the 1.58 ms NHWC-to-NCHW conversion..

**Evidence.** latency 7.35 -> 8.31 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.5: keep the convolution path channels-last

**Claim.** (unlabeled). Prediction: cudnn_convolution: 3.4 -> 1.25 ms; total 7.35 -> 6.8 ms; because the NHWC convolution path removes the output layout conversion while the explicit input conversion replaces cuDNN’s input conversion..

**Evidence.** latency 7.35 -> 9.04 ms (0.81x vs parent 3.3); 7.6x T_SOL -> 9.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: Plan — apply optimization 16: minimize data movement with a channels-last convolution-to-output path

**Claim.** Minimize data movement. Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 7.35 -> 5.77 ms; because the channels-last path removes the convolution-output transpose before the custom kernels..

**Evidence.** latency 7.35 -> 8.35 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.7: Apply optimization 2: use fast CUDA math for the repeated sigmoid evaluation. In transformedvalue, replace expf(-v) w...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: transform_and_partial_stats_kernel and normalize_and_write_kernel: 3.48 -> 3.05 ms; total 7.35 -> 6.92 ms; because this reduces the cost of the repeated sigmoid evaluations in both custom kernels..

**Evidence.** latency 7.35 -> 6.57 ms (1.12x vs parent 3.3); 7.6x T_SOL -> 6.8x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 1.60 -> 1.09 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 1.88 -> 1.75 ms; `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 1.25 -> 1.24 ms; counters: <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.76 ms, DRAM 78% of peak, SM 42%, occupancy 97%, tensor pipe 0%, L1 hit 47%, L2 hit 63%, 28 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 1.58 ms, DRAM 86% of peak, SM 27%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (3.47 -> 2.84 ms).

### 5.8: enable TF32 Tensor Core execution for the cuDNN convolution

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution: 6.98 -> 2.5 ms; total 8.43 -> 3.95 ms; because TF32 Tensor Core execution reduces the dominant FP32 convolution time while leaving the post-processing kernels unchanged..

**Evidence.** latency 8.43 -> 8.43 ms (1.00x vs parent 4.10); 8.8x T_SOL -> 8.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: enable cuDNN TF32 for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 6.98 -> 2.3 ms; total 8.43 -> 3.75 ms; because TF32 tensor-core execution reduces the FP32 convolution bottleneck..

**Evidence.** latency 8.43 -> 10.8 ms (0.78x vs parent 4.10); 8.8x T_SOL -> 11.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: convert the convolution to an FP16 Tensor Core operation

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 6.98 -> 1.1 ms; total 10.4 -> 4.8 ms; because the convolution switches from the slow non-Tensor-Core Winograd path to A100 FP16 Tensor Core execution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.12: Plan — convert the convolution to a Tensor Core implicit-GEMM kernel

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: cuDNN Winograd convolution: 7.33 -> 1.4 ms; total 8.51 -> 2.58 ms; because the current FP32 convolution uses no Tensor Cores and the implicit-GEMM kernel uses the A100’s higher-throughput TF32 Tensor Cores..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.13: use channels-last layout for the convolution and adapt the custom kernels to it

**Claim.** (unlabeled). Prediction: cuDNN convolution: 7.33 -> 4.8 ms; total 8.51 -> 6 ms; because channels-last enables a more efficient cuDNN convolution path than the poorly utilized NCHW Winograd path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.14: 15 — use channels-last layout for convolution.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 7.33 -> 2 ms; total 8.51 -> 5.2 ms; because the channels-last convolution layout should let cuDNN avoid the slow NCHW Winograd path and use a faster A100 convolution algorithm..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.15: Plan — enable cuDNN TF32 convolution (optimization 10)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution: 5.6 -> 1.5 ms; total 8.51 -> 4.41 ms; because it replaces the non-Tensor-Core Winograd path with an A100 TF32 Tensor Core path..

**Evidence.** latency 8.51 -> 8.51 ms (1.00x vs parent 3.14); 8.8x T_SOL -> 8.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.0: keep the convolution output in channels-last format

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because keeping the output channels-last removes cuDNN’s costly NHWC-to-NCHW conversion..

**Evidence.** latency 6.53 -> 7.81 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.1: Plan — use a channels-last contiguous layout (optimization 8)

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because it removes the bandwidth-heavy conversion of the convolution output from NHWC to NCHW..

**Evidence.** latency 6.53 -> 7.84 ms (0.83x vs parent 4.9); 6.8x T_SOL -> 8.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.2: 11 — use a channels-last layout end-to-end.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the convolution output no longer needs a full NHWC-to-NCHW reorder..

**Evidence.** latency 6.53 -> 7.81 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.3: Reorder work to materialize and reuse the transformed activation

**Claim.** (unlabeled). Prediction: normalize_and_write_kernel: 1.75 -> 1.35 ms; total 6.53 -> 6.2 ms; because it removes the repeated sigmoid and per-channel affine loads from the normalization pass..

**Evidence.** latency 6.53 -> 7.41 ms (0.88x vs parent 4.9); 6.8x T_SOL -> 7.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: 12 — keep the convolution and post-processing tensors in channels-last format.

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: cudnn::engines_precompiled::nhwcToNchwKernel: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because keeping convolution output in channels-last removes the output-layout conversion..

**Evidence.** latency 6.57 -> 7.78 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: keep the convolution and post-op in channels-last layout

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because it removes the full NHWC-to-NCHW output-layout copy after cuDNN..

**Evidence.** latency 6.57 -> 7.81 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: 8 — keep the convolution and post-processing in channels-last layout

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because the convolution output can remain channels-last through the fused post-processing instead of being reordered to NCHW..

**Evidence.** latency 6.57 -> 8.9 ms (0.74x vs parent 5.7); 6.8x T_SOL -> 9.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.7: 17 — use channels-last memory format throughout the convolution and post-processing path.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because keeping the convolution result in channels-last format removes the NCHW materialization before post-processing..

**Evidence.** latency 6.57 -> 7.8 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: keep the convolution and fused post-processing in channels-last format

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.4 -> 1.25 ms; total 7.35 -> 5.77 ms; because the channels-last path removes cuDNN’s layout-conversion bottleneck, with one input-format copy replacing the input-side conversion..

**Evidence.** latency 7.35 -> 8.3 ms (0.89x vs parent 3.3); 7.6x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.9: preserve channels-last layout through convolution and postprocessing

**Claim.** (unlabeled). Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 7.35 -> 5.77 ms; because the convolution output remains channels-last through postprocessing, eliminating the output layout conversion..

**Evidence.** latency 7.35 -> 8.31 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.10: keep the convolution output in channels-last layout

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN layout-conversion path: 2.15 -> 0.57 ms; total 7.35 -> 5.77 ms; because it removes the NHWC-to-NCHW output reorder from the convolution path..

**Evidence.** latency 7.35 -> 8.38 ms (0.88x vs parent 3.3); 7.6x T_SOL -> 8.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: 11 — reduce shared-memory and synchronization overhead in the group-statistics reductions.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: transform_and_partial_stats_kernel: 1.6 -> 1.2 ms; total 7.35 -> 6.95 ms; because the statistics pass no longer performs sequential Welford updates for every transformed element.

**Evidence.** latency 7.35 -> 7.02 ms (1.05x vs parent 3.3); 7.6x T_SOL -> 7.3x T_SOL; largest GPU-time changes: `(anonymous namespace)::transform_and_partial_stats_kernel(fl` 1.60 -> 1.31 ms; `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 1.25 -> 1.25 ms; `(anonymous namespace)::normalize_and_write_kernel(float cons` 1.88 -> 1.87 ms; counters: <unnamed>::normalize_and_write_kernel(const float *, const float *, const float *, cons...: 1.88 ms, DRAM 72% of peak, SM 60%, occupancy 97%, tensor pipe 1%, L1 hit 47%, L2 hit 62%, 23 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 1.56 ms, DRAM 86% of peak, SM 28%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (1.60 -> 1.31 ms).

### 6.12: Plan — use Tensor Core convolution (optimization 11)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: cuDNN convolution: 7.31 -> 2 ms; total 8.42 -> 3.11 ms; because Tensor Core execution accelerates the dominant convolution that currently uses no Tensor Cores.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: use a channels-last layout to expose the cuDNN Tensor Core convolution path

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 5.6 -> 1 ms; total 8.42 -> 3.82 ms; because the channels-last layout enables cuDNN to replace the profiled scalar-FP32 Winograd bottleneck with an A100 TF32 Tensor Core convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.15: 10, merge low-level operations. Replace the two post-processing kernels with one kernel per batch/group. Each CTA com...

**Claim.** Merge low-level operations. Prediction: the post-processing kernels: 3.7 -> 2.8 ms; total 8.42 -> 7.52 ms; because this removes the separate partial-statistics buffer and kernel launch, with the per-group reduction and output handled in one CTA..

**Evidence.** latency 8.42 -> 9.25 ms (0.91x vs parent 5.9); 8.8x T_SOL -> 9.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: minimize data movement by keeping the convolution and fused post-processing in channels-last format.

**Claim.** Minimize data movement. Prediction: aten::cudnn_convolution: 3.39 -> 1.24 ms; total 6.14 -> 4.56 ms; because the large NHWC-to-NCHW output copy is removed while the input layout conversion is still paid for..

**Evidence.** latency 6.39 -> 7.78 ms (0.82x vs parent 6.13); 6.6x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: Plan — use channels-last throughout the convolution and fused post-op

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 6.39 -> 4.81 ms; because this removes the full convolution-output layout conversion before the fused post-op..

**Evidence.** latency 6.39 -> 7.78 ms (0.82x vs parent 6.13); 6.6x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: Plan — apply optimization 13: reduce full-tensor memory passes

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: NHWC-to-NCHW conversion kernel: 1.58 -> 0 ms; total 6.39 -> 4.81 ms; because keeping the convolution result channels-last removes a full-tensor layout-conversion pass..

**Evidence.** latency 6.39 -> 7.79 ms (0.82x vs parent 6.13); 6.6x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: The selected optimization is 13: use channels-last layout for the convolution and adapt the custom kernels to that la...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel` output-layout conversion: 1.58 -> 0 ms; total 6.39 -> 4.81 ms; because the convolution output remains channels-last for the custom post-processing kernels, eliminating the output layout conversion..

**Evidence.** latency 6.39 -> 7.78 ms (0.82x vs parent 6.13); 6.6x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.4: arrange convolution and post-processing in channels-last format (optimization 12)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: NHWC-to-NCHW layout conversion: 1.58 -> 0 ms; total 6.24 -> 4.66 ms; because the convolution output no longer needs to be materialized in NCHW before post-processing..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.5: keep the convolution and post-processing tensors in channels-last format.

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because it removes the full-output layout transpose, a major avoidable bandwidth pass..

**Evidence.** latency 6.53 -> 7.82 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: 18 — Minimize data movement

**Claim.** Minimize data movement. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the channels-last post-processing kernels consume the cuDNN output directly, eliminating the output layout conversion..

**Evidence.** latency 6.53 -> 8.74 ms (0.75x vs parent 4.9); 6.8x T_SOL -> 9.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: improve global-memory access/layout (2)

**Claim.** Coalesce global memory accesses. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the convolution result no longer makes a full-memory pass to convert it back to NCHW before postprocessing..

**Evidence.** latency 6.53 -> 7.81 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: keep the convolution and post-processing tensors channels-last (optimization 14).

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchwKernel` layout conversion: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because the convolution output no longer needs to be converted from NHWC to NCHW..

**Evidence.** latency 6.57 -> 8.3 ms (0.79x vs parent 5.7); 6.8x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: 8 — keep convolution tensors in channels-last contiguous memory format.

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.57 -> 5 ms; because retaining channels-last convolution output avoids the costly reorder before the custom post-processing kernels..

**Evidence.** latency 6.57 -> 9.65 ms (0.68x vs parent 5.7); 6.8x T_SOL -> 10.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: The targeted optimization is to keep the convolution output in channels-last (NHWC) layout through the custom post-pr...

**Claim.** (unlabeled). Prediction: normalize_and_write_kernel: 1.75 -> 1 ms; total 6.57 -> 3.9 ms; because the channels-last pipeline removes cuDNN's output NHWC-to-NCHW reorder and makes post-kernel accesses contiguous..

**Evidence.** latency 6.57 -> 10.3 ms (0.64x vs parent 5.7); 6.8x T_SOL -> 10.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: Optimization 18: Keep the convolution and post-processing tensors in channels-last memory format

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: NHWCToNCHW` layout conversion: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because keeping the convolution output in channels-last format removes the conversion before post-processing..

**Evidence.** latency 6.57 -> 11.6 ms (0.57x vs parent 5.7); 6.8x T_SOL -> 12.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: use channels-last layout throughout the convolution and custom post-processing

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.41 -> 1.83 ms; total 7.02 -> 5.44 ms; because keeping the convolution result in channels-last avoids the output-side cuDNN layout conversion..

**Evidence.** latency 7.02 -> 13.4 ms (0.52x vs parent 6.11); 7.3x T_SOL -> 13.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: keep the convolution dataflow in channels-last format

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.41 -> 1.83 ms; total 7.02 -> 5.44 ms; because the 1.58 ms NHWC-to-NCHW output reorder is eliminated..

**Evidence.** latency 7.02 -> 21.2 ms (0.33x vs parent 6.11); 7.3x T_SOL -> 22.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.14: Apply optimization 13: keep the convolution result and the fused post-processing in channels-last format so cuDNN doe...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because the convolution output stays channels-last and no longer needs a full-layout conversion before post-processing..

**Evidence.** latency 7.02 -> 9.55 ms (0.74x vs parent 6.11); 7.3x T_SOL -> 9.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: Apply optimization 12: use channels-last layout end-to-end for the convolution and fused post-processing.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because keeping the convolution output in channels-last format removes the profiled output-layout conversion..

**Evidence.** latency 7.02 -> 22.1 ms (0.32x vs parent 6.11); 7.3x T_SOL -> 23.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.0: 16 — keep convolution data in channels-last layout.

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchwKernel: 1.58 -> 0.05 ms; total 6.14 -> 4.61 ms; because the convolution output no longer needs a full NHWC-to-NCHW layout conversion..

**Evidence.** latency 6.39 -> 7.74 ms (0.83x vs parent 6.13); 6.6x T_SOL -> 8.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: Apply optimization 18: minimize data movement by keeping the convolution output in channels-last format through the f...

**Claim.** Minimize data movement. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 6.39 -> 4.81 ms; because keeping the convolution result in channels-last format removes the full output-layout conversion..

**Evidence.** latency 6.39 -> 7.78 ms (0.82x vs parent 6.13); 6.6x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: keep the convolution output in channels-last format

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: NHWC-to-NCHW conversion kernel: 1.58 -> 0 ms; total 6.39 -> 4.81 ms; because preserving channels-last output removes the avoidable layout conversion before the custom kernels..

**Evidence.** latency 6.39 -> 7.73 ms (0.83x vs parent 6.13); 6.6x T_SOL -> 8.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.3: keep the convolution and post-processing tensors in channels-last format. The profile shows a 1.58 ms cuDNN NHWC-to-N...

**Claim.** (unlabeled). Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 6.14 -> 4.56 ms; because retaining channels-last layout removes the convolution-output layout conversion..

**Evidence.** latency 6.39 -> 7.74 ms (0.83x vs parent 6.13); 6.6x T_SOL -> 8.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.4: keep the convolution path channels-last

**Claim.** (unlabeled). Prediction: cuDNN NHWC-to-NCHW reorder: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the convolution output no longer needs a full-tensor layout conversion before the fused post-processing..

**Evidence.** latency 6.53 -> 8.67 ms (0.75x vs parent 4.9); 6.8x T_SOL -> 9.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: preserve channels-last layout through convolution and the custom post-processing kernels. The profile spends 2.15 ms ...

**Claim.** (unlabeled). Prediction: cuDNN layout-conversion kernels (combined): 2.15 -> 0.57 ms; total 6.53 -> 4.95 ms; because keeping the convolution output in channels-last format removes the costly NHWC-to-NCHW conversion before post-processing..

**Evidence.** latency 6.53 -> 9.71 ms (0.67x vs parent 4.9); 6.8x T_SOL -> 10.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.6: Plan — preserve channels-last layout through the fused postprocessing

**Claim.** (unlabeled). Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because it removes a full-tensor memory-bound layout-conversion pass..

**Evidence.** latency 6.53 -> 7.82 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: minimize data movement with a channels-last convolution path

**Claim.** Minimize data movement. Prediction: cuDNN NHWC-to-NCHW output-layout conversion: 1.58 -> 0 ms; total 6.53 -> 4.95 ms; because the convolution output stays channels-last through the custom kernels, removing the profiled output transpose..

**Evidence.** latency 6.53 -> 7.81 ms (0.84x vs parent 4.9); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.8: Minimize data movement

**Claim.** Minimize data movement. Prediction: cuDNN layout-conversion path: 2.15 -> 0.57 ms; total 6.57 -> 4.99 ms; because keeping the convolution result in channels-last format removes the costly NHWC-to-NCHW output copy while replacing, rather than adding, the input conversion.

**Evidence.** latency 6.57 -> 7.86 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.9: Plan — apply optimization 14: avoid recomputing the transformed values

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: (anonymous namespace)::normalize_and_write_kernel: 1.75 -> 1.45 ms; total 6.57 -> 6.27 ms; because the normalization pass no longer recomputes the sigmoid transform and reloads its channel parameters for every element.

**Evidence.** latency 6.57 -> 8.06 ms (0.82x vs parent 5.7); 6.8x T_SOL -> 8.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.10: Use channels-last storage throughout the convolution and fused post-processing path. cuDNN already selects an NHWC co...

**Claim.** (unlabeled). Prediction: NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 6.57 -> 4.99 ms; because the convolution output stays channels-last for the fused post-processing instead of paying the measured output-layout conversion cost.

**Evidence.** latency 6.57 -> 7.82 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.11: keep tensors in channels-last layout

**Claim.** (unlabeled). Prediction: NHWC-to-NCHW output layout conversion: 1.58 -> 0 ms; total 6.23 -> 4.65 ms; because retaining channels-last output removes the full-tensor conversion before post-processing..

**Evidence.** latency 6.57 -> 7.8 ms (0.84x vs parent 5.7); 6.8x T_SOL -> 8.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.12: coalesce global-memory accesses with a channels-last layout

**Claim.** (unlabeled). Prediction: cudnn::nhwcToNchwKernel: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because the convolution output no longer needs to be materialized in NCHW format.

**Evidence.** latency 7.02 -> 8.08 ms (0.87x vs parent 6.11); 7.3x T_SOL -> 8.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: preserve channels-last layout to remove the convolution output conversion

**Claim.** (unlabeled). Prediction: cuDNN NHWC-to-NCHW output conversion: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because preserving channels-last layout removes the full-tensor output reformat before the custom kernels..

**Evidence.** latency 7.02 -> 8 ms (0.88x vs parent 6.11); 7.3x T_SOL -> 8.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: 19 — Reorder operations around a channels-last layout

**Claim.** Reorder operations or blocks of operations. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because it removes the conversion of the convolution result back to NCHW before normalization..

**Evidence.** latency 7.02 -> 8.31 ms (0.84x vs parent 6.11); 7.3x T_SOL -> 8.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: Apply optimization 3: minimize global memory accesses by keeping the convolution in channels-last format.

**Claim.** Minimize global memory accesses. Prediction: nhwcToNchwKernel: 1.58 -> 0 ms; total 7.02 -> 5.44 ms; because the post-convolution layout conversion is eliminated..

**Evidence.** latency 7.02 -> 8.75 ms (0.80x vs parent 6.11); 7.3x T_SOL -> 9.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
