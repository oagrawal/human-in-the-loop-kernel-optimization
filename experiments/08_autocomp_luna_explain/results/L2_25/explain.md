# Why each kernel change worked (or didn't): Prob(kb-level2, 25)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1378 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 254 TFLOP/s.

Speed of light: T_SOL = 0.599 ms (152.2 GFLOP, 570 MB, compute-bound).

Best kernel 7.5: 7.83 ms = 8% of speed of light.

Verdicts: confirmed 11, failed 42, inconclusive 4, refuted 55.

## Changes

### 2.10: Use the single listed optimization: replace the separate bias addition, channel-wise minimum, and two tanh operations... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 17.1 ms (1.22x vs parent 0); 34.7x T_SOL -> 28.5x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.30 -> 19.28 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.39 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.32 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 14.50 ms, DRAM 14% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 91%, 80 registers/thread; fused_post_kernel(const float *, const float *, float *, long, long, long): 1.61 ms, DRAM 86% of peak, SM 20%, occupancy 98%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.7: The dominant cost is cuDNN’s convolution: the profile shows it selecting an implicitconvolvesgemm kernel. A distinct ... (best path)

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19.3 -> 10.5 ms; total 20.9 -> 12.1 ms; because shape-specific autotuning can replace the heuristic-selected SGEMM convolution with a faster eligible cuDNN algorithm..

**Evidence.** latency 17.1 -> 9.32 ms (1.83x vs parent 2.10); 28.5x T_SOL -> 15.6x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 19.28 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.41 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.12 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.38 ms, DRAM 50% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 3.12 ms, DRAM 87% of peak, SM 22%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: inconclusive.** faster, but no profiled kernel matches the target 'aten::cudnn_convolution'.

### 5.12: minimize data movement (18) (best path)

**Claim.** Minimize data movement. Prediction: cudnn::engines_precompiled::nhwcToNchwKernel: 3.12 -> 0 ms; total 9.32 -> 5.5 ms; because keeping the convolution output channels-last removes the full-tensor layout conversion before the reduction.

**Evidence.** latency 9.32 -> 8.26 ms (1.13x vs parent 3.7); 15.6x T_SOL -> 13.8x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 0.00 -> 5.11 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.41 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.86 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 89%, 158 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long): 2.38 ms, DRAM 59% of peak, SM 75%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 30 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.34 -> 0.88 ms).

### 6.8: vectorize the post-processing loads. The current kernel loads x and bias one float at a time for each channel. When t... (best path)

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.38 -> 1.95 ms; total 8.26 -> 7.83 ms; because vector loads reduce per-channel load instruction overhead in the post-processing bottleneck.

**Evidence.** latency 8.26 -> 8 ms (1.03x vs parent 5.12); 13.8x T_SOL -> 13.4x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 5.11 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.42 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.48 -> 2.18 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 90%, 244 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long): 2.04 ms, DRAM 68% of peak, SM 88%, occupancy 87%, tensor pipe 0%, L1 hit 52%, L2 hit 30%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.59 -> 5.60 ms).

### 7.5: A distinct option is saturation-certified early termination in the post-kernel. The outer tanh(tanh(x)) is effectivel... (best path)

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.18 -> 1.85 ms; total 8 -> 7.67 ms; because saturated reductions can stop reading the remaining channel data early.

**Evidence.** latency 8 -> 7.83 ms (1.02x vs parent 6.8); 13.4x T_SOL -> 13.1x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.86 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.42 -> 0.00 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.18 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.86 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 90%, 158 registers/thread; fused_post_kernel(const float *, const float *, float *, long, long): 1.96 ms, DRAM 71% of peak, SM 73%, occupancy 86%, tensor pipe 0%, L1 hit 52%, L2 hit 30%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 1.0: The main optimization is to run the convolution in channels-last format with TF32 enabled, encouraging cuDNN to use t...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 1.1: Keep cuDNN for the convolution, but call it without bias. Replace the separate bias addition, channel-wise minimum, a...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 17.6 ms (1.18x vs parent 0); 34.7x T_SOL -> 29.4x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.39 -> 0.00 ms; `bias_min_tanh_kernel(float const*, float const*, float*, lon` 0.00 -> 2.65 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.32 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 16.04 ms, DRAM 13% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 92%, 80 registers/thread; bias_min_tanh_kernel(const float *, const float *, float *, long, long, int): 2.16 ms, DRAM 64% of peak, SM 27%, occupancy 97%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 16 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: fuse bias addition, channel minimum, and both Tanh operations in one inline CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 17.5 ms (1.19x vs parent 0); 34.7x T_SOL -> 29.2x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.39 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.32 -> 0.00 ms; `min_tanh_kernel(float const*, float const*, float*, long, in` 0.00 -> 1.66 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 14.80 ms, DRAM 14% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 92%, 80 registers/thread; min_tanh_kernel(const float *, const float *, float *, long, int, long, long, long, lon...: 1.62 ms, DRAM 86% of peak, SM 38%, occupancy 98%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: replace the PyTorch convolution and post-operations with one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.0: The main bottleneck is the cuDNN convolution, which is using an FP32 implicit-GEMM kernel with very little tensor-cor...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.1: The main inefficiency is the cuDNN FP32 convolution, which uses little of the A100’s tensor-core capacity. Replace th...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.2: The main bottleneck is the FP32 convolution, which accounts for about 94% of the profiled GPU time. The change below ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.3: Replace F.conv2d with an inline CUDA implicit-GEMM path. A CUDA kernel gathers the input patches into an im2col matri...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 17.5 -> 38.6 ms (0.45x vs parent 1.2); 29.2x T_SOL -> 64.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.4: Replace F.conv2d with an inline CUDA implicit-GEMM convolution. The kernel uses A100 TF32 tensor cores with a three-p...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.5: Replace F.conv2d—the dominant 90% of the profiled time—with an inline CUDA implementation. A custom im2col kernel mat...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.6: Replace F.conv2d with an inline CUDA implementation of the convolution: a CUDA kernel builds an im2col matrix, then c...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.7: Plan — convert the convolution to inline CUDA/C++ code. Replace F.conv2d with a CUDA im2col kernel followed by an FP3...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.8: Keep the convolution unchanged and fuse the channel-wise minimum plus both tanh operations into one CUDA kernel. This...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 20.6 ms (1.01x vs parent 0); 34.7x T_SOL -> 34.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.9: Keep cuDNN for the convolution, but call it without its bias. Replace the separate bias addition, channelwise minimum...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 17 ms (1.22x vs parent 0); 34.7x T_SOL -> 28.4x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.30 -> 19.56 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.39 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.32 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 13.87 ms, DRAM 15% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 91%, 80 registers/thread; fused_min_tanh_kernel(const float *, const float *, float *, int, int): 1.61 ms, DRAM 86% of peak, SM 15%, occupancy 97%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.11: Keep the cuDNN convolution, but run it without bias. Replace the separate bias addition, channel-wise minimum, and tw...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 20.8 -> 17.3 ms (1.20x vs parent 0); 34.7x T_SOL -> 28.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.30 -> 20.17 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 4.39 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.32 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 15.01 ms, DRAM 14% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 91%, 80 registers/thread; fused_bias_min_tanh_kernel(const float *, const float *, float *, int, int, int, long): 1.61 ms, DRAM 86% of peak, SM 20%, occupancy 97%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: enable TF32 Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 19.6 -> 3 ms; total 21.2 -> 4.63 ms; because TF32 enables A100 Tensor Core execution instead of the dominant FP32 implicit-SGEMM path.

**Evidence.** latency 17 -> 17.2 ms (0.99x vs parent 2.9); 28.4x T_SOL -> 28.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.1: use TF32 for the cuDNN convolution. The profiled convolution is the dominant cost and runs as an FP32 SIMT kernel. Ex...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19.6 -> 2.5 ms; total 17 -> 3.5 ms; because TF32 tensor-core execution removes the FP32 SIMT convolution throughput bottleneck.

**Evidence.** latency 17 -> 17 ms (1.00x vs parent 2.9); 28.4x T_SOL -> 28.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: channels-last layout (19)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 19.6 -> 3 ms; total 17 -> 5 ms; because the channels-last layout can replace the low-tensor-pipe implicit-GEMM path with a tensor-op-friendly cuDNN convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.3: 7 — enable cuDNN TF32 Tensor Core convolution. The profile shows the convolution uses an FP32 implicit-GEMM kernel wi...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: aten::cudnn_convolution: 19.6 -> 2 ms; total 21.2 -> 3.63 ms; because enabling cuDNN TF32 lets the A100 use Tensor Cores instead of the profiled FP32 SIMT implicit-GEMM path, removing most convolution compute time.

**Evidence.** latency 17 -> 17.3 ms (0.98x vs parent 2.9); 28.4x T_SOL -> 28.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.4: Use optimization 7: select a TF32 Tensor Core convolution algorithm. The profiled convolution is the bottleneck: it r...

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: cuDNN FP32 convolution: 19.3 -> 1.8 ms; total 17.1 -> 3.4 ms; because the convolution can use the A100’s much higher-throughput TF32 Tensor Cores instead of the profiled SIMT FP32 implicit-SGEMM path.

**Evidence.** latency 17.1 -> 17.1 ms (1.00x vs parent 2.10); 28.5x T_SOL -> 28.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.5: Enable TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution` (implicit-SGEMM convolution): 14.5 -> 2 ms; total 17.1 -> 4 ms; because TF32 Tensor Cores replace the convolution’s compute-bound scalar FP32 path..

**Evidence.** latency 17.1 -> 21.1 ms (0.81x vs parent 2.10); 28.5x T_SOL -> 35.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.6: The main inefficiency is that the convolution runs as an FP32 implicit-GEMM kernel with very low tensor-pipe utilizat...

**Claim.** (unlabeled). Prediction: cuDNN convolution: 19.3 -> 2.2 ms; total 20.9 -> 2.7 ms; because the FP32 implicit-GEMM bottleneck is replaced by a channels-last TF32 tensor-core convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.8: enable cuDNN algorithm benchmarking (optimization 5)

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: implicit_convolve_sgemm` convolution: 20.2 -> 8.5 ms; total 21.8 -> 10.1 ms; because cuDNN autotuning can replace the current slow convolution algorithm with a faster algorithm for this fixed shape..

**Evidence.** latency 17.3 -> 9.39 ms (1.84x vs parent 2.11); 28.9x T_SOL -> 15.7x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 20.17 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.42 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.12 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.38 ms, DRAM 50% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 3.11 ms, DRAM 87% of peak, SM 22%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target (20.17 ms) no longer appears in the profile (fused or replaced), so whether it got faster can't be told.

### 3.9: The selected optimization is to fuse the convolution, channel-wise bias/min reduction, and activation into one CUDA k...

**Claim.** (unlabeled). Prediction: convolution plus reduction: 21.8 -> 10.5 ms; total 17.3 -> 11.2 ms; because the fused kernel removes the full convolution-output write and reread..

**Evidence.** latency 17.3 -> 136 ms (0.13x vs parent 2.11); 28.9x T_SOL -> 227.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.10: Use optimization 9: Tensor Core convolution. The profile shows the cuDNN convolution is the dominant cost and uses th...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 15 -> 1.6 ms; total 17.3 -> 3.9 ms; because the convolution moves from the slow FP32 path to the A100 TF32 Tensor Core path..

**Evidence.** latency 17.3 -> 17.1 ms (1.01x vs parent 2.11); 28.9x T_SOL -> 28.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.11: Plan — enable cuDNN TF32 Tensor Core math for the convolution. The convolution dominates the profiled time (20.17 ms)...

**Claim.** (unlabeled). Prediction: implicit_convolve_sgemm: 20.2 -> 2.4 ms; total 21.8 -> 4.03 ms; because the convolution switches from FP32 SIMT execution to the faster TF32 Tensor Core path..

**Evidence.** latency 17.3 -> 17.1 ms (1.01x vs parent 2.11); 28.9x T_SOL -> 28.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.12: change the convolution layout to channels-last (optimization 20).

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn_convolution: 25.3 -> 3.6 ms; total 27 -> 5.3 ms; because channels-last enables cuDNN to use a more efficient convolution algorithm and better utilize the A100 tensor cores..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.13: Optimization 12: Use Tensor Cores for the convolution.

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 25.3 -> 2.5 ms; total 27 -> 4.2 ms; because the convolution moves from the slow FP32 SIMT path to A100 TF32 Tensor Cores..

**Evidence.** latency 17.5 -> 21.1 ms (0.83x vs parent 1.2); 29.2x T_SOL -> 35.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: enable TF32 Tensor Core execution for the existing cuDNN convolution. The profile shows aten::cudnnconvolution taking...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 2 ms; total 27 -> 3.66 ms; because the FP32 CUDA-core convolution is replaced by a much higher-throughput TF32 Tensor Core path..

**Evidence.** latency 17.5 -> 21.3 ms (0.82x vs parent 1.2); 29.2x T_SOL -> 35.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.15: enable cuDNN TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 3.5 ms; total 17.5 -> 4.7 ms; because TF32 Tensor Cores accelerate the FP32 convolution that dominates the runtime.

**Evidence.** latency 17.5 -> 17.2 ms (1.02x vs parent 1.2); 29.2x T_SOL -> 28.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.0: reduce global-memory passes by preserving the convolution’s channels-last layout through the post-op.

**Claim.** (unlabeled). Prediction: cudnn NHWC-to-NCHW output conversion: 3.12 -> 0 ms; total 9.32 -> 6.2 ms; because this removes a full convolution-output layout-reordering pass..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.1: 9 — use a channels-last memory layout

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchw` conversion: 3.12 -> 0 ms; total 9.32 -> 6.2 ms; because the convolution output no longer needs a separate layout-conversion kernel.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.2: Plan — apply optimization 1: minimize global memory accesses

**Claim.** Minimize global memory accesses. Prediction: cuDNN NHWC-to-NCHW conversion: 3.12 -> 0 ms; total 9.32 -> 6.2 ms; because the intermediate layout-conversion pass over the convolution output is eliminated.

**Evidence.** latency 9.32 -> 8.64 ms (1.08x vs parent 3.7); 15.6x T_SOL -> 14.4x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 0.00 -> 5.11 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.41 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; counters: sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesiz...: 4.08 ms, DRAM 42% of peak, SM 49%, occupancy 31%, tensor pipe 24%, L1 hit 78%, L2 hit 93%, 96 registers/thread; fused_post_channels_last_kernel(const float *, const float *, float *, long, long): 2.43 ms, DRAM 57% of peak, SM 76%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 30%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.34 -> 5.98 ms).

### 4.3: keep the convolution in channels-last format

**Claim.** (unlabeled). Prediction: cuDNN layout-conversion kernels: 3.94 -> 0 ms; total 9.32 -> 4.5 ms; because keeping convolution data channels-last removes the input/output layout conversions that dominate the profiled overhead.

**Evidence.** latency 9.32 -> 8.56 ms (1.09x vs parent 3.7); 15.6x T_SOL -> 14.3x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.86 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.41 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.86 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 90%, 158 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long): 2.42 ms, DRAM 57% of peak, SM 76%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.34 -> 4.73 ms).

### 4.4: Plan — apply optimization 9: keep the convolution path in channels-last format

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: cudnn::engines_precompiled::nhwcToNchwKernel: 3.12 -> 0 ms; total 9.39 -> 6.3 ms; because keeping the convolution output in channels-last format removes the full output-layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.5: preserve the channels-last layout to avoid a full-tensor conversion

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel` conversion: 3.12 -> 0 ms; total 9.39 -> 5.1 ms; because preserving the convolution’s channels-last result removes the full-tensor conversion before the reduction..

**Evidence.** latency 9.39 -> 8.38 ms (1.12x vs parent 3.8); 15.7x T_SOL -> 14.0x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.86 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.42 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.86 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 89%, 158 registers/thread; fused_bias_min_tanh_channels_last_kernel(const float *, const float *, float *, int, long): 2.44 ms, DRAM 57% of peak, SM 74%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 32 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target (3.12 ms) no longer appears in the profile (fused or replaced), so whether it got faster can't be told.

### 4.6: Use channels-last layout for the convolution input and weights, and keep the convolution output in that layout throug...

**Claim.** (unlabeled). Prediction: nhwcToNchw` conversion: 3.12 -> 0 ms; total 8.98 -> 5.86 ms; because retaining channels-last output removes the large output-layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.7: The main avoidable cost is materializing the convolution result in NCHW for a consumer that only reduces over channel...

**Claim.** (unlabeled). Prediction: cudnn::engines_precompiled::nhwcToNchwKernel: 3.12 -> 0 ms; total 9.39 -> 6.25 ms; because the convolution output stays channels-last instead of being transposed to NCHW before reduction.

**Evidence.** latency 9.39 -> 9.56 ms (0.98x vs parent 3.8); 15.7x T_SOL -> 16.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.8: Enable cuDNN TF32 for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 19.6 -> 2.5 ms; total 17 -> 3.4 ms; because TF32 tensor cores replace the dominant SIMT FP32 convolution work..

**Evidence.** latency 17 -> 17.4 ms (0.98x vs parent 2.9); 28.4x T_SOL -> 29.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.9: enable cuDNN TF32 for the convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19.6 -> 2.73 ms; total 21.2 -> 4.36 ms; because TF32 Tensor Core throughput replaces the FP32-bound implicit-GEMM convolution while the postprocessing kernel remains unchanged..

**Evidence.** latency 17 -> 17.2 ms (0.99x vs parent 2.9); 28.4x T_SOL -> 28.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.10: change the convolution layout to channels-last

**Claim.** (unlabeled). Prediction: cudnn_convolution: 13.9 -> 2.4 ms; total 17 -> 3.5 ms; because channels-last enables cuDNN to use an A100 Tensor Core convolution path instead of the observed FP32 implicit-SGEMM path.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.11: enable cuDNN TF32 Tensor Cores

**Claim.** (unlabeled). Prediction: cuDNN convolution (implicit SGEMM to TF32 Tensor Core): 19.6 -> 2.7 ms; total 21.2 -> 4.33 ms; because this moves the compute-heavy convolution from FP32 CUDA cores to A100 TF32 Tensor Cores..

**Evidence.** latency 17 -> 17.4 ms (0.98x vs parent 2.9); 28.4x T_SOL -> 29.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.12: Optimization: use TF32 tensor cores for the convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19.3 -> 2.4 ms; total 20.9 -> 4.03 ms; because TF32 tensor cores raise convolution throughput beyond the current FP32 non-tensor-core path..

**Evidence.** latency 17.1 -> 17.1 ms (1.00x vs parent 2.10); 28.5x T_SOL -> 28.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.13: Plan — use TF32 Tensor Cores for the convolution

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 19.3 -> 2.4 ms; total 20.9 -> 4.03 ms; because TF32 Tensor Cores replace the FP32 SIMT convolution bottleneck.

**Evidence.** latency 17.1 -> 21.2 ms (0.81x vs parent 2.10); 28.5x T_SOL -> 35.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: The dominant inefficiency is the cuDNN convolution: it takes 19.28 ms, uses an FP32 SIMT kernel, and barely uses the ...

**Claim.** (unlabeled). Prediction: cuDNN FP32 convolution: 19.3 -> 2 ms; total 20.9 -> 3.63 ms; because TF32 Tensor Cores replace the convolution’s slower FP32 SIMT computation..

**Evidence.** latency 17.1 -> 17.5 ms (0.98x vs parent 2.10); 28.5x T_SOL -> 29.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: 8 — enable cuDNN TF32 Tensor Core execution. The convolution accounts for most of the measured time, yet its Nsight C...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution: 14.5 -> 2 ms; total 17.1 -> 4.1 ms; because TF32 Tensor Core execution targets the dominant convolution that currently has only 1% tensor-pipe utilization.

**Evidence.** latency 17.1 -> 21 ms (0.81x vs parent 2.10); 28.5x T_SOL -> 35.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.0: run the convolution in FP16 on A100 Tensor Cores

**Claim.** (unlabeled). Prediction: cudnn_convolution: 3.86 -> 2.3 ms; total 8.27 -> 6.5 ms; because the convolution is the largest kernel and FP16 Tensor Core throughput is about twice TF32 throughput on this GPU..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.1: use fast-math compilation (optimization 3).

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: fused_bias_min_tanh_channels_last_kernel: 2.55 -> 2.3 ms; total 8.38 -> 8.13 ms; because faster approximate `tanhf` implementations reduce instruction pressure in the reduction kernel..

**Evidence.** latency 8.38 -> 8.15 ms (1.03x vs parent 4.5); 14.0x T_SOL -> 13.6x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 0.00 -> 5.11 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 3.86 -> 0.00 ms; `fused_bias_min_tanh_channels_last_kernel(float const*, float` 2.55 -> 2.33 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 58%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; fused_bias_min_tanh_channels_last_kernel(const float *, const float *, float *, int, long): 2.18 ms, DRAM 64% of peak, SM 64%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 28%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.2: optimize data layout and coalescing (optimization 8)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: layout-conversion ops (`aten::copy_` + cuDNN `convertTensor`): 1.87 -> 0.05 ms; total 8.38 -> 6.56 ms; because keeping the convolution and reduction in NCHW removes the input and output layout conversions..

**Evidence.** latency 8.38 -> 9.45 ms (0.89x vs parent 4.5); 14.0x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: Apply optimization 6: run the convolution in FP16 to use A100 Tensor Cores more effectively. The profiled cuDNN convo...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cudnn_convolution` kernel: 3.86 -> 2.2 ms; total 8.38 -> 6.72 ms; because FP16 Tensor Cores provide more throughput than the current convolution path with low Tensor Pipe utilization..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.4: use Tensor Core FP16 convolution (optimization 12). The convolution is the largest kernel at 3.86 ms, while the curre...

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 3.86 -> 2 ms; total 8.56 -> 6.7 ms; because FP16 Tensor Core execution raises throughput for the dominant convolution workload..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.5: cuDNN convolution+bias fusion (optimization 13). Pass self.conv.bias directly to F.conv2d, allowing cuDNN to apply th...

**Claim.** Leverage fused operations in cuDNN (e.g. convolution + bias + ReLU). Prediction: fused_post_nhwc_kernel: 2.53 -> 2.48 ms; total 8.56 -> 8.51 ms; because cuDNN applies bias during convolution, removing the custom kernel’s per-channel bias loads and additions..

**Evidence.** latency 8.56 -> 11.3 ms (0.76x vs parent 4.3); 14.3x T_SOL -> 18.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: The main custom-kernel opportunity is to reduce the instruction overhead of the channel-wise minimum. The current ker...

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.53 -> 2.1 ms; total 8.56 -> 8.13 ms; because four-channel lane vectors reduce scalar load and loop instruction overhead in the channel reduction..

**Evidence.** latency 8.56 -> 7.92 ms (1.08x vs parent 4.3); 14.3x T_SOL -> 13.2x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 3.86 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.42 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.53 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.86 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 90%, 158 registers/thread; fused_post_nhwc_vector_kernel(const float *, const float *, float *, long, long): 2.03 ms, DRAM 69% of peak, SM 86%, occupancy 87%, tensor pipe 0%, L1 hit 52%, L2 hit 30%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (6.38 -> 5.57 ms).

### 5.7: Merge the convolution and postprocessing

**Claim.** (unlabeled). Prediction: convolution plus postprocessing pipeline: 7.27 -> 4.8 ms; total 8.25 -> 5.78 ms; because it removes the standalone channel-reduction kernel and the materialized convolution output/conversion path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.8: keep the convolution pipeline in NCHW to eliminate layout conversions

**Claim.** (unlabeled). Prediction: aten::copy_` + `cudnn::convertTensor_kernel: 1.87 -> 0.05 ms; total 8.64 -> 6.8 ms; because keeping the convolution and post-processing in NCHW removes the input-layout copy and cuDNN tensor conversion..

**Evidence.** latency 8.64 -> 9.33 ms (0.93x vs parent 4.2); 14.4x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: Plan — vectorize the coalesced loads in the post-processing kernel (optimization 1)

**Claim.** Coalesce global memory accesses. Prediction: fused_post_channels_last_kernel: 2.54 -> 2 ms; total 8.64 -> 8.1 ms; because vectorized loads reduce scalar load and address-generation overhead in the channel reduction..

**Evidence.** latency 8.64 -> 8.85 ms (0.98x vs parent 4.2); 14.4x T_SOL -> 14.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: coalesce the NCHW-to-channels-last input conversion

**Claim.** Coalesce global memory accesses. Prediction: aten::copy_` input layout conversion: 0.99 -> 0.8 ms; total 8.64 -> 8.45 ms; because the tiled transpose improves coalescing for the input conversion, while leaving the convolution and post-processing costs unchanged..

**Evidence.** latency 8.64 -> 8.85 ms (0.98x vs parent 4.2); 14.4x T_SOL -> 14.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: use fast-math CUDA intrinsics (optimization 2).

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: fused_post_channels_last_kernel: 2.54 -> 2.1 ms; total 9.51 -> 9.07 ms; because faster approximate tanh removes some special-function work from the post-processing kernel.

**Evidence.** latency 8.64 -> 8.3 ms (1.04x vs parent 4.2); 14.4x T_SOL -> 13.9x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 5.11 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.42 ms; `fused_post_channels_last_kernel(float const*, float const*, ` 2.54 -> 2.31 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; fused_post_channels_last_kernel(const float *, const float *, float *, long, long): 2.18 ms, DRAM 64% of peak, SM 66%, occupancy 88%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (2.54 -> 2.31 ms).

### 5.13: Chosen optimization: 1. Coalesce global memory accesses using a channels-last layout.

**Claim.** Coalesce global memory accesses. Prediction: cudnn NHWC-to-NCHW output conversion: 3.12 -> 0 ms; total 9.32 -> 6.2 ms; because keeping the convolution output channels-last removes the layout conversion before post-processing..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.14: memory coalescing with channels-last layout

**Claim.** (unlabeled). Prediction: fused_post_kernel: 1.62 -> 0.55 ms; total 9.32 -> 5.2 ms; because the channels-last path removes the 3.12 ms output reformat and coalesces the channel reduction..

**Evidence.** latency 9.32 -> 8.36 ms (1.11x vs parent 3.7); 15.6x T_SOL -> 14.0x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 5.15: 16 — remove the convolution-output layout conversion by keeping the convolution result channels-last through postproc...

**Claim.** Merge low-level operations. Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 9.32 -> 6.2 ms; because it removes the convolution-output layout conversion and its associated memory traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 6.0: use FP16 Tensor Core convolution (11)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: cuDNN convolution: 3.42 -> 1.8 ms; total 7.92 -> 5.9 ms; because FP16 lets the A100 process the convolution with higher-throughput Tensor Core arithmetic and halves the convolution output traffic read by the post kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.1: Apply optimization 8: use FP16 Tensor Core convolution. The current convolution uses a TF32 cuDNN kernel, while the A...

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: cutlass__5x_cudnn::Kernel` convolution: 3.42 -> 1.8 ms; total 7.92 -> 5.2 ms; because FP16 Tensor Cores provide substantially more convolution throughput than the current TF32 path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.2: use FP16 for the cuDNN convolution. The profiled convolution is the largest kernel at 3.42 ms, and the A100’s FP16 te...

**Claim.** (unlabeled). Prediction: cuDNN convolution: 3.42 -> 1.9 ms; total 7.92 -> 6.4 ms; because FP16 uses the A100’s higher-throughput tensor-core path for the dominant convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.3: Plan — apply optimization 9: keep the convolution in NCHW layout

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: layout-conversion path (`aten::copy_` + `cudnn::convertTensor_kernel`): 1.87 -> 0 ms; total 7.92 -> 6.05 ms; because keeping the convolution and reduction in NCHW avoids the input and cuDNN layout-conversion passes..

**Evidence.** latency 7.92 -> 9.46 ms (0.84x vs parent 5.6); 13.2x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: Plan — apply optimization 7: loop unrolling

**Claim.** Loop unrolling (#pragma unroll). Prediction: fused_bias_min_tanh_channels_last_kernel: 2.18 -> 1.8 ms; total 9.31 -> 8.93 ms; because four-way unrolling exposes independent channel loads and reductions to hide the serial dependency in the reduction loop..

**Evidence.** latency 8.15 -> 8.18 ms (1.00x vs parent 5.1); 13.6x T_SOL -> 13.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: 12 — reduce global-memory passes by removing the convolution-output layout conversion

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: y.contiguous(memory_format=torch.channels_last)` conversion: 0.88 -> 0 ms; total 8.15 -> 7.3 ms; because it removes an intermediate layout materialization before the reduction..

**Evidence.** latency 8.15 -> 8.04 ms (1.01x vs parent 5.1); 13.6x T_SOL -> 13.4x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f3` 5.11 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.42 ms; `fused_bias_min_tanh_channels_last_kernel(float const*, float` 2.33 -> 2.31 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 58%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; fused_bias_min_tanh_channels_last_kernel(const float *, const float *, float *, int, long): 2.18 ms, DRAM 64% of peak, SM 64%, occupancy 89%, tensor pipe 0%, L1 hit 52%, L2 hit 28%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: 9, minimize data movement by keeping the convolution in NCHW format. The current forward path converts the input to c...

**Claim.** Minimize data movement. Prediction: aten::copy_ + cudnn::convertTensor_kernel: 1.87 -> 0.2 ms; total 8.15 -> 6.48 ms; because the input and convolution-output layout conversions are removed..

**Evidence.** latency 8.15 -> 9.32 ms (0.87x vs parent 5.1); 13.6x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.7: use FP16 Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: sm80_xmma_fprop` convolution: 5.11 -> 2.9 ms; total 8.15 -> 5.5 ms; because FP16 Tensor Cores provide higher throughput than the current TF32 convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.9: 10 — use FP16 Tensor Core convolution. The profiled convolution is the largest kernel (5.11 ms) and already uses TF32...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution: 5.11 -> 3 ms; total 8.26 -> 6.1 ms; because FP16 Tensor Cores accelerate the dominant convolution workload.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.10: 11 — use FP16 Tensor Cores for the convolution.

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cuDNN convolution: 5.11 -> 2.8 ms; total 8.26 -> 5.6 ms; because FP16 Tensor Cores accelerate the dominant convolution and the half-sized convolution output reduces post-kernel read traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.11: minimize warp synchronization points (optimization 1).

**Claim.** Minimize number of synchronization points. Prediction: fused_post_nhwc_kernel: 2.48 -> 2.1 ms; total 8.26 -> 7.88 ms; because this removes four dependent warp-reduction steps from the post-processing kernel..

**Evidence.** latency 8.26 -> 8.22 ms (1.00x vs parent 5.12); 13.8x T_SOL -> 13.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.12: Plan — apply optimization 11: vectorize the fused post-kernel’s memory accesses.

**Claim.** Vectorize operations by using wider data types. Prediction: fused_post_channels_last_kernel: 2.31 -> 1.85 ms; total 8.3 -> 7.8 ms; because vectorized loads reduce scalar load instructions and loop overhead in the post-kernel..

**Evidence.** latency 8.3 -> 8.32 ms (1.00x vs parent 5.11); 13.9x T_SOL -> 13.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.13: Apply optimization 12: keep the convolution path in contiguous NCHW layout to avoid layout conversions.

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::copy_` + `cudnn::convertTensor: 1.87 -> 0.05 ms; total 8.3 -> 6.5 ms; because keeping input, weights, and convolution output in NCHW removes the measured layout-conversion work..

**Evidence.** latency 8.3 -> 9.34 ms (0.89x vs parent 5.11); 13.9x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.14: Plan — Optimization 12: keep the convolution input and output in contiguous NCHW layout

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::copy_` input layout conversion: 0.99 -> 0 ms; total 8.3 -> 7.3 ms; because it removes the per-forward NCHW-to-channels-last input copy.

**Evidence.** latency 8.3 -> 9.55 ms (0.87x vs parent 5.11); 13.9x T_SOL -> 15.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.15: Plan — optimization 15: minimize data movement. The current path converts the input to channels-last and incurs an ad...

**Claim.** Minimize data movement. Prediction: aten::copy_ + cudnn::convertTensor_kernel: 1.87 -> 0.15 ms; total 8.3 -> 6.6 ms; because keeping the convolution path in NCHW removes the channels-last layout materializations..

**Evidence.** latency 8.3 -> 9.43 ms (0.88x vs parent 5.11); 13.9x T_SOL -> 15.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: 9 — use FP16 Tensor Cores for the convolution.

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cudnn_convolution: 3.42 -> 1.8 ms; total 7.92 -> 5.9 ms; because FP16 Tensor Cores increase convolution throughput and the half-precision convolution output reduces post-processing read traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.1: 13 — use NCHW throughout. The current forward pass converts the NCHW input to channels-last, and the profile shows bo...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::copy_` and `cudnn::convertTensor_kernel` combined: 1.87 -> 0.3 ms; total 7.92 -> 6.6 ms; because the NCHW layout avoids the explicit channels-last input copy and the associated cuDNN tensor reformat..

**Evidence.** latency 7.92 -> 9.33 ms (0.85x vs parent 5.6); 13.2x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: 3 — fuse away the separate layout-conversion path.

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: aten::copy_` + `cudnn::convertTensor_kernel: 1.87 -> 0.05 ms; total 7.92 -> 6.2 ms; because the native NCHW path removes the standalone layout-conversion work..

**Evidence.** latency 7.92 -> 8.72 ms (0.91x vs parent 5.6); 13.2x T_SOL -> 14.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: use FP16 Tensor Core convolution

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN CUTLASS convolution: 3.42 -> 2.1 ms; total 7.92 -> 6 ms; because FP16 Tensor Core execution reduces the convolution’s compute time and halves the convolution-output traffic read by the post-op..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.4: apply optimization 10, memory coalescing

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: aten::copy_` input layout conversion: 0.99 -> 0.05 ms; total 7.46 -> 6.52 ms; because the channels-last input materialization is removed while preserving coalesced spatial loads in the post-processing kernel..

**Evidence.** latency 8 -> 9.53 ms (0.84x vs parent 6.8); 13.4x T_SOL -> 15.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: 15 — keep tensors contiguous in their native NCHW layout. The current x.contiguous(memoryformat=torch.channelslast) i...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::copy_` (forced channels-last input reformat): 0.99 -> 0.05 ms; total 8 -> 7.1 ms; because preserving NCHW removes the explicit input layout-copy pass..

**Evidence.** latency 8 -> 8.81 ms (0.91x vs parent 6.8); 13.4x T_SOL -> 14.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: The single change is optimization 1: enable CUDA fast math for the existing custom kernel. The kernel’s two tanhf cal...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: fused_post_nhwc_kernel: 2.18 -> 2.05 ms; total 8 -> 7.87 ms; because faster approximate `tanhf` reduces special-function work in the post-processing kernel..

**Evidence.** latency 8 -> 7.83 ms (1.02x vs parent 6.8); 13.4x T_SOL -> 13.1x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.86 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.42 -> 0.00 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.18 -> 1.89 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 58%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long): 1.76 ms, DRAM 79% of peak, SM 79%, occupancy 86%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: simplify the tensor layout path to avoid the channels-last input copy.

**Claim.** (unlabeled). Prediction: aten::copy_` for the input layout conversion: 0.99 -> 0 ms; total 8.04 -> 7.05 ms; because the convolution no longer needs a materialized channels-last copy of the input..

**Evidence.** latency 8.04 -> 9.45 ms (0.85x vs parent 6.5); 13.4x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: Selected optimization 9 — substitute FP16 tensor-core convolution

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: cuDNN convolution: 3.42 -> 1.85 ms; total 8.04 -> 6 ms; because FP16 tensor cores accelerate the convolution and halve the convolution-output traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.10: 16 — use NCHW end-to-end to avoid layout conversions.

**Claim.** (unlabeled). Prediction: layout-conversion ops (`aten::copy_` + `cudnn::convertTensor_kernel`): 1.87 -> 0.15 ms; total 8.04 -> 6.4 ms; because it removes the full-tensor layout conversion and staging overhead..

**Evidence.** latency 8.04 -> 8.58 ms (0.94x vs parent 6.5); 13.4x T_SOL -> 14.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: Keep the convolution and reduction in NCHW format

**Claim.** (unlabeled). Prediction: layout-conversion path (`aten::copy_` plus cuDNN `convertTensor_kernel`): 1.87 -> 0.2 ms; total 7.59 -> 5.92 ms; because it removes the channels-last materialization and associated conversion overhead..

**Evidence.** latency 8.04 -> 9.56 ms (0.84x vs parent 6.5); 13.4x T_SOL -> 16.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: 7 — Use FP16 Tensor Cores for the convolution

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: aten::cudnn_convolution: 5.99 -> 3 ms; total 8.15 -> 5.2 ms; because FP16 Tensor Cores provide roughly twice the stated throughput of the current TF32 convolution path**.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.13: Plan — apply optimization 10: merge high-level operations

**Claim.** Merge high-level operations. Prediction: convolution plus fused reduction: 7.44 -> 5.6 ms; total 8.15 -> 6.3 ms; because it removes the intermediate convolution-output write/read and the separate reduction launch..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.14: keep convolution and reduction in NCHW format

**Claim.** (unlabeled). Prediction: layout-conversion ops: 1.87 -> 0.2 ms; total 8.15 -> 6.5 ms; because this removes the channels-last materialization and its associated conversion traffic..

**Evidence.** latency 8.15 -> 9.44 ms (0.86x vs parent 5.1); 13.6x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: use FP16 for the cuDNN convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 5.11 -> 2.6 ms; total 9.31 -> 6 ms; because FP16 Tensor Core convolution reduces the dominant compute cost, and the reduction reads half-width convolution values..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.0: keep the convolution in NCHW layout to avoid materializing a channels-last copy of the input. The postprocessing kern...

**Claim.** (unlabeled). Prediction: aten::copy_` input layout conversion: 0.99 -> 0 ms; total 7.83 -> 6.84 ms; because the convolution no longer needs an explicit NCHW-to-channels-last input materialization..

**Evidence.** latency 7.83 -> 8.63 ms (0.91x vs parent 7.5); 13.1x T_SOL -> 14.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: use FP16 Tensor Cores for the convolution.

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.86 -> 2.4 ms; total 7.83 -> 6.3 ms; because the FP16 convolution can use A100 Tensor Cores at higher throughput than the current TF32 path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.2: Memory coalescing

**Claim.** (unlabeled). Prediction: layout-conversion ops (`aten::copy_` and `cudnn::convertTensor`): 1.87 -> 0.1 ms; total 7.75 -> 5.2 ms; because the NCHW-native path avoids channels-last conversion traffic and the reduction reads contiguous spatial values across each warp..

**Evidence.** latency 7.83 -> 10.1 ms (0.78x vs parent 7.5); 13.1x T_SOL -> 16.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.3: minimize global memory accesses (optimization 2).

**Claim.** Minimize global memory accesses. Prediction: fused_post_kernel: 2.02 -> 1.6 ms; total 7.83 -> 7.41 ms; because it stops reading later channel tiles after finding a value that guarantees the saturated result..

**Evidence.** latency 7.83 -> 7.96 ms (0.98x vs parent 7.5); 13.1x T_SOL -> 13.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.4: 8 — improve memory access through coalesced, tiled data movement.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::copy_` input layout conversion: 0.99 -> 0.7 ms; total 7.83 -> 7.54 ms; because the tiled transpose coalesces both the NCHW reads and NHWC writes, reducing the layout-conversion bandwidth cost..

**Evidence.** latency 7.83 -> 8.26 ms (0.95x vs parent 7.7); 13.1x T_SOL -> 13.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: use FP16 Tensor Core convolution (optimization 15).

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 3.86 -> 2.1 ms; total 7.83 -> 5.8 ms; because it replaces the slower TF32 convolution with higher-throughput FP16 Tensor Core computation..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.6: keep the convolution in NCHW format end-to-end

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: input/layout conversion kernels: 1.87 -> 0.1 ms; total 7.83 -> 6.1 ms; because keeping the convolution NCHW avoids the explicit input copy and the profiled cuDNN format conversion..

**Evidence.** latency 7.83 -> 9.63 ms (0.81x vs parent 7.7); 13.1x T_SOL -> 16.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: tiled, coalesced NCHW-to-NHWC conversion

**Claim.** (unlabeled). Prediction: NCHW-to-NHWC `aten::copy_` layout conversion: 0.99 -> 0.75 ms; total 7.83 -> 7.59 ms; because the tiled transpose coalesces both the input reads and NHWC output writes, reducing the layout-conversion bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.8: 7 — use FP16 Tensor Cores for the convolution.

**Claim.** (unlabeled). Prediction: convolution kernel: 3.42 -> 1.8 ms; total 7.92 -> 6.3 ms; because the convolution is the largest compute cost and FP16 Tensor Cores provide substantially higher throughput than the current TF32 path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: The selected optimization is to move the channel bias addition into cuDNN’s convolution epilogue. The original convol...

**Claim.** (unlabeled). Prediction: fused_post_nhwc_vector_kernel: 2.16 -> 2 ms; total 7.92 -> 7.76 ms; because the convolution epilogue absorbs the bias addition and removes repeated bias loads and additions from the bandwidth-heavy reduction pass.

**Evidence.** latency 7.92 -> 10.9 ms (0.73x vs parent 5.6); 13.2x T_SOL -> 18.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.10: use FP16 Tensor Cores for the convolution. The profiled convolution is the largest kernel at 3.42 ms, while the A100 ...

**Claim.** (unlabeled). Prediction: cudnn_convolution: 3.42 -> 1.8 ms; total 7.44 -> 5.1 ms; because FP16 Tensor Cores accelerate the dominant convolution and the FP16 convolution output reduces post-processing traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.11: Apply optimization 16: use NCHW end-to-end instead of converting the input to channels-last. The profile shows an ate...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::copy_: 0.99 -> 0 ms; total 7.92 -> 6.93 ms; because the forced NCHW-to-NHWC input copy is removed..

**Evidence.** latency 7.92 -> 8.66 ms (0.91x vs parent 5.6); 13.2x T_SOL -> 14.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.12: compilation with fast math (optimization 1). The postprocessing kernel performs two tanh evaluations per output. Comp...

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: fused_post_nhwc_kernel: 2.18 -> 1.98 ms; total 8 -> 7.8 ms; because approximate `tanh` reduces special-function latency in the postprocessing kernel..

**Evidence.** latency 8 -> 7.85 ms (1.02x vs parent 6.8); 13.4x T_SOL -> 13.1x T_SOL; largest GPU-time changes: `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.18 -> 1.89 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 0.99 -> 0.99 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.42 -> 3.42 ms; counters: sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesiz...: 5.09 ms, DRAM 33% of peak, SM 54%, occupancy 30%, tensor pipe 26%, L1 hit 72%, L2 hit 93%, 92 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long): 1.76 ms, DRAM 79% of peak, SM 79%, occupancy 86%, tensor pipe 0%, L1 hit 52%, L2 hit 29%, 32 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.13: optimize the custom CUDA postprocessing kernel (optimization 1).

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: fused_post_nhwc_kernel: 2.18 -> 1.7 ms; total 7.46 -> 6.98 ms; because subwarp groups reduce idle lanes and per-pixel reduction overhead when the channel count is below a warp-sized tile..

**Evidence.** latency 8 -> 7.91 ms (1.01x vs parent 6.8); 13.4x T_SOL -> 13.2x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.86 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.42 -> 0.00 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.18 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.37 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 90%, 244 registers/thread; fused_post_nhwc_kernel(const float *, const float *, float *, long, long, int): 1.94 ms, DRAM 72% of peak, SM 80%, occupancy 67%, tensor pipe 0%, L1 hit 36%, L2 hit 28%, 40 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.14: 14 — use FP16 Tensor Cores for the convolution.

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cudnn_convolution: 3.42 -> 1.8 ms; total 8 -> 6.4 ms; because FP16 Tensor Cores reduce the dominant convolution time compared with the current TF32 path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.15: Merge the convolution and post-processing into one operation

**Claim.** (unlabeled). Prediction: conv-plus-post operation: 5.6 -> 3.8 ms; total 8 -> 6.2 ms; because it removes the separate post kernel and the full convolution-output write/read intermediate traffic.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.
