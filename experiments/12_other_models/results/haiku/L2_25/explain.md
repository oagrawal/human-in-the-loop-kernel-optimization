# Why each kernel change worked (or didn't): Prob(kb-level2, 25)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.596 ms (152.2 GFLOP, 570 MB, compute-bound).

Best kernel 7.15: 7.21 ms = 8% of speed of light.

Verdicts: confirmed 11, failed 50, inconclusive 10, refuted 45.

## Changes

### 2.14: Fuse bias-add, channel-min, and both tanh ops into one inline CUDA kernel (best path)

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 17.3 ms (1.34x vs parent 0); 38.8x T_SOL -> 29.0x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 17.17 -> 21.61 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 3.72 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.07 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 15.96 ms, DRAM 13% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 91%, 80 registers/thread; fused_bias_min_tanh_vec4_kernel(const float4 *, const float *, float4 *, int, int, int): 1.51 ms, DRAM 92% of peak, SM 7%, occupancy 75%, tensor pipe 0%, L1 hit 3%, L2 hit 27%, 36 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.10: Substitute the FP32 implicit-GEMM convolution with a TF32 tensor-core convolution (optimization 15) (best path)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: implicit_convolve_sgemm (cuDNN conv): 21.6 -> 3 ms; total 23.1 -> 4.5 ms; because the conv runs FP32 scalar FMAs on CUDA cores (tensor pipe 1%) instead of TF32 tensor cores..

**Evidence.** latency 17.3 -> 9.34 ms (1.85x vs parent 2.14); 29.0x T_SOL -> 15.7x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 21.61 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.39 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.12 ms; counters: sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw_tilesize128x64x32_stage...: 5.83 ms, DRAM 29% of peak, SM 34%, occupancy 6%, tensor pipe 34%, L1 hit 8%, L2 hit 95%, 224 registers/thread; fused_bias_min_tanh_vec4_kernel(const float4 *, const float *, float4 *, int, int, int): 1.52 ms, DRAM 92% of peak, SM 7%, occupancy 74%, tensor pipe 0%, L1 hit 3%, L2 hit 27%, 36 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (21.61 -> 7.33 ms).

### 4.4: Diagnosis (best path)

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: cudnn::nhwcToNchwKernel: 3.12 -> 0 ms; total 8.84 -> 5.7 ms; because the NHWC→NCHW transpose round-trips the full conv output through DRAM, and the reduction gets contiguous channel-major reads..

**Evidence.** latency 9.34 -> 7.44 ms (1.26x vs parent 3.10); 15.7x T_SOL -> 12.5x T_SOL; largest GPU-time changes: `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; `fused_bias_min_tanh_cl_kernel(float4 const*, float4 const*, ` 0.00 -> 1.65 ms; `fused_bias_min_tanh_vec4_kernel(float4 const*, float const*,` 1.51 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.36 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; fused_bias_min_tanh_cl_kernel(const float4 *, const float4 *, float *, int, int): 1.65 ms, DRAM 85% of peak, SM 7%, occupancy 71%, tensor pipe 0%, L1 hit 53%, L2 hit 51%, 34 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (7.33 -> 4.27 ms).

### 7.15: fuse the input layout conversion and channel padding into one custom CUDA kernel (optimization 3, fuse kernels) (best path)

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: aten::copy_ + cudnn convertTensor_kernel (input layout path): 1.87 -> 0.8 ms; total 6.92 -> 5.85 ms; because two separate full-activation layout passes (strided NCHW→NHWC copy and cuDNN's internal channel-alignment convert) are merged into one coalesced read and write of the padded NHWC buffer..

**Evidence.** latency 7.44 -> 7.21 ms (1.03x vs parent 4.4); 12.5x T_SOL -> 12.1x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 1.00 -> 0.00 ms; `nchw_to_nhwc_pad_kernel(float const*, float*, int, int, int)` 0.00 -> 0.81 ms; `void cudnn::engines_precompiled::convertTensor_kernel<float,` 0.87 -> 0.88 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.85 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 89%, 158 registers/thread; fused_bias_min_tanh_cl_kernel(const float4 *, const float4 *, float *, int, int): 1.65 ms, DRAM 85% of peak, SM 7%, occupancy 71%, tensor pipe 0%, L1 hit 52%, L2 hit 51%, 34 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (5.27 -> 4.28 ms).

### 1.0: Bottleneck analysis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 17.3 ms (1.34x vs parent 0); 38.8x T_SOL -> 29.0x T_SOL; largest GPU-time changes: `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 3.72 -> 0.00 ms; `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 17.17 -> 14.12 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.07 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 14.27 ms, DRAM 14% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 91%, 80 registers/thread; fused_bias_min_tanh_kernel(const float *, const float *, float *, int, int, long long): 1.61 ms, DRAM 87% of peak, SM 13%, occupancy 98%, tensor pipe 0%, L1 hit 11%, L2 hit 32%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.1: Fuse min, bias add, and double tanh into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 17.4 ms (1.33x vs parent 0); 38.8x T_SOL -> 29.2x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 17.17 -> 25.27 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 3.72 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 2.07 -> 0.00 ms; counters: void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, 0, 0, 1>(int, in...: 13.92 ms, DRAM 15% of peak, SM 80%, occupancy 37%, tensor pipe 1%, L1 hit 77%, L2 hit 92%, 80 registers/thread; min_bias_tanh2_kernel(const float *, const float *, float *, int, int, int): 1.61 ms, DRAM 86% of peak, SM 14%, occupancy 97%, tensor pipe 0%, L1 hit 28%, L2 hit 33%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: Fuse conv + bias + channel-min + double tanh into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 14.4 ms (1.60x vs parent 0); 38.8x T_SOL -> 24.2x T_SOL; largest GPU-time changes: `fused_conv_min_tanh_kernel(float const*, float const*, float` 0.00 -> 19.23 ms; `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 17.17 -> 0.00 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 3.72 -> 0.00 ms; counters: fused_conv_min_tanh_kernel(const float *, const float *, const float *, float *, int, int): 13.94 ms, DRAM 3% of peak, SM 59%, occupancy 25%, tensor pipe 0%, L1 hit 96%, L2 hit 55%, 32 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: Fuse the post-convolution ops into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.0: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.1: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 2.2: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.3: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.4: Replace the cuDNN convolution with a fused inline-CUDA implicit-GEMM convolution (TF32 tensor cores) plus the min/tan...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.5: Diagnosis

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.6: Replace the cuDNN convolution with a fused inline-CUDA TF32 implicit-GEMM kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.7: Replace F.conv2d with a fused inline CUDA implicit-GEMM convolution (TF32 tensor cores) plus the bias/min/tanh epilogue

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.8: Diagnosis

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 17.4 -> 28 ms (0.62x vs parent 1.1); 29.2x T_SOL -> 47.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.9: Replace the cuDNN convolution with a fused inline-CUDA implicit-GEMM kernel that does the channel-min, bias, and doub...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.10: Replace F.conv2d with a fused inline CUDA convolution + channel-min + double-tanh kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 17.4 -> 19.4 ms (0.90x vs parent 1.1); 29.2x T_SOL -> 32.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.11: fuse the convolution, channel-min, and double tanh into one inline CUDA tensor-core kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.12: Optimization: Convert the post-convolution PyTorch ops to an inline CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 17.4 ms (1.33x vs parent 0); 38.8x T_SOL -> 29.2x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.13: Fuse the post-convolution chain (bias, channel-min, tanh, tanh) into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 2.15: Fuse conv + bias + channel-min + double tanh into one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 23.1 -> 28.2 ms (0.82x vs parent 0); 38.8x T_SOL -> 47.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.0: Phase 3 Optimization: TF32 Tensor-Core Implicit GEMM with a Register-Resident Channel-Min Epilogue

**Claim.** (unlabeled). Prediction: fused_conv_min_tanh_kernel: 19.2 -> 3.2 ms; total 19.2 -> 3.2 ms; because the 3x3 convolution runs on FP32 CUDA-core FMAs (tensor pipe 0%, 25% occupancy, 8.5 ms arithmetic floor at 18 TFLOP/s), and TF32 MMA moves the K=144 reduction onto tensor cores..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.1: Tensor-core GEMM (Optimization 3, implemented with WMMA TF32 inside the fused kernel)

**Claim.** Use cuBLASLt for Tensor Core GEMM operations. Prediction: fused_conv_min_tanh_kernel: 19.2 -> 5 ms; total 19.2 -> 5 ms; because the 8-wide FP32 FMA path is compute-bound at about 61% of FP32 peak and limited to 25% occupancy by shared memory, and Tensor Core TF32 MMA removes that ceiling..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.2: Convert the convolution to Tensor-core GEMMs (TF32 WMMA)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: fused_conv_min_tanh_kernel: 19.2 -> 4.5 ms; total 19.2 -> 4.5 ms; because the FP32 CUDA-core FMA path (tensor pipe 0%, FP32 ceiling 18 TFLOP/s) is replaced by TF32 tensor-core MMAs (129 TFLOP/s peak), which removes the compute bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.3: Diagnosis

**Claim.** (unlabeled). Prediction: fused_conv_min_tanh_kernel: 19.2 -> 9 ms; total 19.2 -> 9 ms; because direct 3x3 convolution spends 36 FP32 FMAs per 2x2 output patch per channel pair, 2.25x the Winograd minimum, and the kernel runs at about 44% of the 18 TFLOP/s FP32 peak.

**Evidence.** latency 14.4 -> 11.9 ms (1.21x vs parent 1.2); 24.2x T_SOL -> 20.0x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.4: Move the convolution onto Tensor Cores (TF32) with cuDNN autotuning

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: implicit_convolve_sgemm (cuDNN conv): 14.1 -> 3.5 ms; total 15.7 -> 5.1 ms.

**Evidence.** latency 17.3 -> 9.57 ms (1.81x vs parent 1.0); 29.0x T_SOL -> 16.1x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.5: Replace the cuDNN convolution with a custom Tensor Core implicit-GEMM kernel (Optimization 10)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: implicit_convolve_sgemm (cuDNN FP32 conv) -> custom TF32 tensor-core implicit-GEMM conv kernel: 14.1 -> 3 ms; total 15.7 -> 4.6 ms; because the convolution runs on FP32 SIMT cores at about 10.8 TFLOP/s with tensor pipe at 1%, and moving it to TF32 Tensor Cores removes that bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.6: Fuse the convolution with the channel-min epilogue (optimization 16)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: conv (cudnn 14.12 ms) + fused_bias_min_tanh (1.61 ms) -> one fused conv+epilogue kernel: 15.7 -> 13 ms; total 15.7 -> 13 ms; because the 2.1 GB intermediate `y` is written and then re-read from DRAM, and that round trip is removed along with the separate epilogue pass..

**Evidence.** latency 17.3 -> 13.8 ms (1.25x vs parent 1.0); 29.0x T_SOL -> 23.2x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.7: Diagnosis

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: implicit_convolve_sgemm (cuDNN FP32 conv): 14.1 -> 4 ms; total 15.7 -> 5.6 ms; because the convolution runs on the FP32 CUDA-core pipe at 1% tensor utilization, and TF32 wmma tensor cores remove that bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.8: Phase 3 plan: enable cuDNN autotuning for the convolution

**Claim.** Use cuBLASLt, cuBLAS, or cuDNN for GEMM and convolution operations instead of custom kernels. Prediction: implicit_convolve_sgemm (cuDNN conv): 21.6 -> 3 ms; total 23.1 -> 4.5 ms; because the convolution runs on the FP32 non-tensor-core SGEMM path (tensor pipe 1%) instead of a TF32 tensor-core algorithm.

**Evidence.** latency 17.3 -> 9.49 ms (1.82x vs parent 2.14); 29.0x T_SOL -> 15.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 21.61 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.40 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.12 ms; counters: sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw_tilesize128x64x32_stage...: 5.83 ms, DRAM 29% of peak, SM 34%, occupancy 6%, tensor pipe 34%, L1 hit 8%, L2 hit 95%, 224 registers/thread; fused_bias_min_tanh_vec4_kernel(const float4 *, const float *, float4 *, int, int, int): 1.50 ms, DRAM 92% of peak, SM 7%, occupancy 71%, tensor pipe 0%, L1 hit 3%, L2 hit 27%, 36 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (21.61 -> 7.33 ms).

### 3.9: Phase 3 plan: Convert the convolution to a Tensor Core GEMM (optimization 12)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: implicit_convolve_sgemm (cuDNN conv, FP32 SIMT): 21.6 -> 2.5 ms; total 23.1 -> 4 ms; because the FP32 SIMT convolution uses only 1% of the tensor pipe, and TF32 WMMA tensor-core GEMM replaces it..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.11: Convert the convolution to a Tensor Core GEMM (optimization 10)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: implicit_convolve_sgemm (cuDNN FP32 conv): 21.6 -> 3.5 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.12: Move the convolution onto Tensor Cores (TF32 + channelslast + cuDNN autotuning)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cudnn convolution (implicit_convolve_sgemm): 25.3 -> 3.2 ms; total 26.9 -> 4.8 ms; because the convolution runs on FP32 CUDA cores at 1% tensor-pipe use instead of on TF32 Tensor Cores..

**Evidence.** latency 17.4 -> 7.44 ms (2.34x vs parent 1.1); 29.2x T_SOL -> 12.5x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.27 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.85 ms; `min_bias_tanh2_nhwc_kernel(float const*, float const*, float` 0.00 -> 1.65 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.36 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; min_bias_tanh2_nhwc_kernel(const float *, const float *, float *, int, int, int): 1.65 ms, DRAM 85% of peak, SM 7%, occupancy 71%, tensor pipe 0%, L1 hit 52%, L2 hit 51%, 34 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (25.27 -> 4.72 ms).

### 3.13: Phase 3 plan: Enable Tensor Cores for the convolution (optimization 9)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: aten::cudnn_convolution (implicit_convolve_sgemm, FP32 SIMT): 25.3 -> 3 ms; total 26.9 -> 4.7 ms; because the convolution runs on FP32 CUDA cores at 1% tensor-pipe utilization, and TF32 tensor cores with autotuned algorithm selection remove that compute bottleneck..

**Evidence.** latency 17.4 -> 9.57 ms (1.82x vs parent 1.1); 29.2x T_SOL -> 16.1x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 3.14: Enable TF32 tensor cores for the cuDNN convolution

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: implicit_convolve_sgemm (cuDNN conv): 25.3 -> 4 ms; total 26.9 -> 5.6 ms; because the convolution runs on FP32 CUDA cores at 1% tensor-pipe use instead of on TF32 tensor cores..

**Evidence.** latency 17.4 -> 9.43 ms (1.85x vs parent 1.1); 29.2x T_SOL -> 15.8x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.27 -> 0.00 ms; `sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_n` 0.00 -> 5.93 ms; `void cudnn::engines_precompiled::nchwToNhwcKernel<float, flo` 0.00 -> 0.82 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.36 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; void cudnn::nhwcToNchwKernel<float, float, float, 1, 0, 0>(cudnn::nhwc2nchw_params_t<T3...: 3.12 ms, DRAM 87% of peak, SM 22%, occupancy 96%, tensor pipe 0%, L1 hit 0%, L2 hit 64%, 32 registers/thread.

**Verdict: confirmed.** faster, and the predicted target got faster (25.27 -> 6.75 ms).

### 3.15: Tensor cores (TF32 WMMA) for the convolution

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: implicit_convolve_sgemm (cudnn conv): 25.3 -> 3.5 ms; total 26.9 -> 5.2 ms; because the convolution runs as FP32 SIMT math with 1% tensor-pipe utilization, and moving it onto TF32 tensor cores removes that compute bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.0: Diagnosis

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: fused conv+min+tanh2 kernel (replaces cutlass conv 3.85 ms + min_bias_tanh2 1.65 ms): 5.5 -> 2.6 ms; total 7.36 -> 2.7 ms; because the 2.1 GB conv output is written and re-read from DRAM, and the NHWC layout copies add 1.86 ms of pure data movement..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.1: Tile the channel-min kernel through shared memory (optimization 5)

**Claim.** Tile operations for optimal cache utilization. Prediction: min_bias_tanh2_nhwc_kernel: 1.65 -> 0.45 ms; total 7.36 -> 6.2 ms; because the strided per-thread row reads overfetch DRAM about 3.7x (≈1.9 GB moved for 528 MB needed), and tiled coalesced staging removes that overfetch..

**Evidence.** latency 7.44 -> 7.45 ms (1.00x vs parent 3.12); 12.5x T_SOL -> 12.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: Phase 4 Plan: Replace the cuDNN Conv + Min Kernel with One Fused Tensor-Core CUDA Kernel

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: conv+min fused kernel (replaces cudnn_convolution 3.85 ms + min_bias_tanh2_nhwc_kernel 1.65 ms): 5.5 -> 2.6 ms; total 7.36 -> 2.6 ms; because the 2.11 GB fp32 conv output is written and re-read through DRAM, and the NCHW-to-NHWC copies (0.99 ms + 0.87 ms) are no longer needed..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.3: Minimize global memory accesses by removing the layout-conversion passes

**Claim.** Minimize global memory accesses. Prediction: aten::copy_ (input NHWC layout copy): 0.99 -> 0 ms; total 7.36 -> 6.4 ms; because the 537 MB input is re-materialized in channels_last on every call, adding a full read and write pass before the convolution even starts..

**Evidence.** latency 7.44 -> 9.41 ms (0.79x vs parent 3.12); 12.5x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.5: Diagnosis

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchw + nchwToNhwc layout conversion kernels: 3.94 -> 0 ms; total 8.84 -> 4.9 ms; because the NCHW/NHWC round trip through DRAM around the cuDNN convolution is eliminated by running the conv and the fused reduction in channels-last layout..

**Evidence.** latency 9.34 -> 9.19 ms (1.02x vs parent 3.10); 15.7x T_SOL -> 15.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.6: Keep activations in NHWC end-to-end (optimization 14, fewer global-memory passes)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: cudnn nhwcToNchwKernel (output transpose): 3.12 -> 0 ms; total 8.84 -> 5.7 ms; because the NHWC conv output is transposed back to NCHW, a full extra read and write of the largest tensor, only to be re-read by the reduction kernel..

**Evidence.** latency 9.34 -> 8.31 ms (1.12x vs parent 3.10); 15.7x T_SOL -> 14.0x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 4.7: Diagnosis

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel (output layout conversion): 3.12 -> 0 ms; total 8.84 -> 5.7 ms; because the NHWC→NCHW round-trip that cuDNN's NHWC tensor-core conv must perform to return an NCHW tensor is eliminated.

**Evidence.** latency 9.34 -> 8.31 ms (1.12x vs parent 3.10); 15.7x T_SOL -> 14.0x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 4.8: Minimize data movement by consuming the convolution's native NHWC output

**Claim.** Minimize data movement. Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.37 -> 4.7 ms; because the 1.06 GB conv output is transposed NHWC->NCHW (plus the matching NCHW->NHWC on the input) purely to satisfy the NCHW layout, and consuming NHWC directly removes that round trip..

**Evidence.** latency 9.43 -> 10.1 ms (0.93x vs parent 3.14); 15.8x T_SOL -> 17.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.9: Phase 4 of 8: Channels-last layout (optimization 22)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: min_bias_tanh2_kernel: 1.61 -> 0.5 ms; total 8.37 -> 4.7 ms; because the NCHW output transpose (nhwcToNchwKernel, 3.12 ms) is eliminated and the reduction reads contiguous per-pixel channel vectors instead of strided planes..

**Evidence.** latency 9.43 -> 7.29 ms (1.29x vs parent 3.14); 15.8x T_SOL -> 12.2x T_SOL; largest GPU-time changes: `sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_n` 5.93 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.85 ms; `min_bias_tanh2_kernel(float const*, float const*, float*, in` 1.61 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.36 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; min_bias_tanh2_nhwc_kernel(const float4 *, const float4 *, float *, int, int): 1.61 ms, DRAM 87% of peak, SM 7%, occupancy 69%, tensor pipe 0%, L1 hit 50%, L2 hit 50%, 34 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target did not get faster (1.61 -> 1.61 ms).

### 4.10: Optimization: Channels-last layout to remove the output transpose

**Claim.** (unlabeled). Prediction: cudnn::nhwcToNchwKernel (output transpose): 3.12 -> 0 ms; total 8.37 -> 4.6 ms; because the conv output is written in NHWC and then transposed back to NCHW, a full 1 GB read-and-write pass that the channel-min reduction does not need..

**Evidence.** latency 9.43 -> 7.83 ms (1.20x vs parent 3.14); 15.8x T_SOL -> 13.1x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 4.11: Diagnosis

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: fused conv+min kernel (replaces cuDNN fprop 5.93 ms, NCHW↔NHWC transposes 0.82 ms, and min_bias_tanh2_kernel 1.61 ms): 8.37 -> 3 ms; total 8.37 -> 3 ms; because the 1 GB conv-output intermediate is written, transposed, and re-read through DRAM, and the fused epilogue removes all of that traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.12: Minimize data movement by removing the NCHW↔NHWC round-trip

**Claim.** Minimize data movement. Prediction: cudnn nhwcToNchw + nchwToNhwc transposes: 3.94 -> 0 ms; total 8.84 -> 4.9 ms; because the full conv output is round-tripped through NCHW layout conversions, which are pure DRAM copy traffic.

**Evidence.** latency 9.49 -> 9.17 ms (1.03x vs parent 3.8); 15.9x T_SOL -> 15.4x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 4.13: Optimization: Keep the convolution in channels-last (NHWC) and reduce over contiguous channels

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: fused_bias_min_tanh (NHWC warp-per-pixel reduction; the nhwcToNchw/nchwToNhwc transposes of 3.94 ms are removed entirely): 1.51 -> 1.4 ms; total 8.84 -> 4.9 ms; because the 3.94 ms of NCHW<->NHWC layout transposes and the extra full-tensor round trip through DRAM they cause are eliminated..

**Evidence.** latency 9.49 -> 9.81 ms (0.97x vs parent 3.8); 15.9x T_SOL -> 16.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: Contiguous channels-last (NHWC) data path (optimization 11)

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.84 -> 5.7 ms; because the conv output is transposed back to NCHW and the reduction reads it with a strided channel layout, both of which are removed by keeping NHWC contiguous end to end..

**Evidence.** latency 9.49 -> 10.7 ms (0.89x vs parent 3.8); 15.9x T_SOL -> 18.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: Eliminate the NCHW output transpose by keeping the convolution in channels-last (NHWC) layout (optimization 2, minimi...

**Claim.** Minimize global memory accesses. Prediction: aten::cudnn_convolution (conv + output nhwcToNchw): 7.33 -> 4.2 ms; total 8.84 -> 5.7 ms; because the NCHW output transpose re-reads and re-writes the full conv output through DRAM, which the channels-last layout removes..

**Evidence.** latency 9.49 -> 7.77 ms (1.22x vs parent 3.8); 15.9x T_SOL -> 13.0x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.40 -> 6.74 ms; `fused_bias_min_tanh_nhwc_kernel(float const*, float const*, ` 0.00 -> 3.16 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.85 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 90%, 158 registers/thread; fused_bias_min_tanh_nhwc_kernel(const float *, const float *, float *, int, int): 2.03 ms, DRAM 69% of peak, SM 40%, occupancy 25%, tensor pipe 0%, L1 hit 1%, L2 hit 26%, 30 registers/thread.

**Verdict: inconclusive.** faster, but the predicted target did not get faster (7.33 -> 7.61 ms).

### 5.0: Stage the min/bias/tanh input through shared memory with coalesced loads (optimization 2)

**Claim.** Use shared memory to reduce global memory bandwidth usage. Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.45 ms; total 7.33 -> 6.2 ms; because strided per-thread float4 row reads waste DRAM/L2 sector bandwidth (each sector fetched about twice), and staging through padded shared memory with coalesced loads makes each byte move once..

**Evidence.** latency 7.29 -> 7.74 ms (0.94x vs parent 4.9); 12.2x T_SOL -> 13.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.1: Reduce global-memory passes by removing the NCHW→NHWC input copy (Optimization 9)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: aten::copy_ (direct_copy input layout conversion): 0.99 -> 0 ms; total 7.29 -> 6.3 ms; because the NCHW→NHWC round trip over the 537 MB input is an unnecessary full-tensor DRAM pass that the algorithm does not need..

**Evidence.** latency 7.29 -> 9.38 ms (0.78x vs parent 4.9); 12.2x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.2: Minimize data movement in the channel-min kernel (NHWC, coalesced, no extra copies)

**Claim.** Minimize data movement. Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.85 ms; total 7.29 -> 6.5 ms; because the kernel's uncoalesced per-thread 256-byte row reads waste most of each DRAM sector and cap effective bandwidth at about 48% of peak..

**Evidence.** latency 7.29 -> 7.34 ms (0.99x vs parent 4.9); 12.2x T_SOL -> 12.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.3: The profile shows that the cost is mostly memory traffic, not arithmetic:

**Claim.** Minimize global memory accesses. Prediction: cuDNN conv + min_bias_tanh2_nhwc_kernel + NCHW→NHWC copies: 7.33 -> 3 ms; total 7.29 -> 3.1 ms; because the 1.65 GB fp32 conv output is written and re-read (about 3.3 GB of DRAM traffic, ~2.4 ms) and the input is copied to NHWC (~1.9 ms of copy kernels), and the fused kernel removes both..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.4: Tensor Cores with FP16 (optimization 7)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: min_bias_tanh2_nhwc_kernel: 1.65 -> 0.85 ms; total 7.36 -> 3.9 ms; because the kernel is DRAM-bound reading the 2.1 GB fp32 conv intermediate, and FP16 halves those bytes while the conv gets FP16 tensor-core throughput..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.5: Coalesce the global-memory reads in the fused min/bias/tanh kernel (Optimization 2)

**Claim.** Coalesce global memory accesses. Prediction: min_bias_tanh2_nhwc_kernel: 1.65 -> 0.45 ms; total 7.36 -> 6.16 ms; because the per-thread 256-byte-stride float4 loads waste sectors and cause ~3.6x redundant DRAM traffic (about 1.9 GB moved for a 0.54 GB tensor).

**Evidence.** latency 7.44 -> 7.4 ms (1.01x vs parent 3.12); 12.5x T_SOL -> 12.4x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 3.85 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.40 ms; `min_bias_tanh2_nhwc_kernel(float const*, float const*, float` 1.65 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_analytic_tf32_128x64_16x6_nh...: 3.85 ms, DRAM 44% of peak, SM 54%, occupancy 12%, tensor pipe 26%, L1 hit 30%, L2 hit 90%, 158 registers/thread; min_bias_tanh2_coalesced_kernel(const float *, const float *, float *, int): 1.53 ms, DRAM 91% of peak, SM 34%, occupancy 89%, tensor pipe 1%, L1 hit 36%, L2 hit 28%, 16 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.6: Bottleneck analysis

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cutlass tensorop conv kernel (TF32 → FP16 HMMA): 3.85 -> 1.9 ms; total 7.36 -> 4 ms; because the conv is limited by TF32 tensor throughput and fp32 memory traffic on the 2.1 GB conv output, and FP16 halves both..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.7: Fuse the convolution with the channel-min so the 2.1 GB intermediate is never written

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: conv (cutlass TF32 fprop) + min_bias_tanh2_nhwc_kernel, fused into one kernel: 5.52 -> 2.8 ms; total 7.36 -> 2.8 ms; because the 2.1 GB fp32 conv intermediate is written by the conv and re-read by the min kernel (about 3.2 ms of DRAM traffic), and the 1.86 ms of NCHW/NHWC copy and cuDNN layout conversion kernels are removed as well..

**Evidence.** latency 7.44 -> 15.6 ms (0.48x vs parent 3.12); 12.5x T_SOL -> 26.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.8: Substitute the channels-last pipeline with a plain NCHW path (optimization 15)

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: layout passes (`direct_copy` + `cudnn::convertTensor`): 1.87 -> 0 ms; total 6.92 -> 5.1 ms; because the NHWC round-trip (input transpose and cuDNN output conversion) over DRAM is eliminated, and the reduction reads NCHW directly with coalesced access..

**Evidence.** latency 7.44 -> 9.9 ms (0.75x vs parent 4.4); 12.5x T_SOL -> 16.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.9: Remove the layout-conversion passes over global memory (optimization 17)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: aten::copy_ (direct_copy) + cudnn convertTensor: 1.87 -> 0 ms; total 6.92 -> 5.05 ms; because the NHWC round-trip adds two extra full-tensor read/write passes over global memory that the NCHW-coalesced single-pass reduction eliminates..

**Evidence.** latency 7.44 -> 9.19 ms (0.81x vs parent 4.4); 12.5x T_SOL -> 15.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.10: Reduce global-memory passes by streaming the channel reduction over conv output tiles (optimization 13)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.5 ms; total 6.92 -> 5.4 ms; because the full conv output (about 2.3 GB of DRAM round trips) is materialized and re-read, and tile-wise folding keeps each partial result L2-resident..

**Evidence.** latency 7.44 -> 13.7 ms (0.54x vs parent 4.4); 12.5x T_SOL -> 23.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.11: Optimization: coalesced, smem-staged channel reduction

**Claim.** Reduce PyTorch launch overhead. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.6 ms; total 6.92 -> 5.87 ms; because thread-per-pixel strided gathers cause sector refetches (DRAM 85% at low SM use) that the coalesced shared-memory tile removes..

**Evidence.** latency 7.44 -> 7.61 ms (0.98x vs parent 4.4); 12.5x T_SOL -> 12.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.12: Diagnosis

**Claim.** Maximize occupancy without excessive register usage. Prediction: fused_bias_min_tanh_nhwc_kernel: 3.16 -> 2.5 ms; total 13 -> 12.4 ms; because the kernel is limited by shared-memory-bound occupancy (25%) rather than by DRAM bandwidth, so removing the tile raises resident warps and memory-level parallelism..

**Evidence.** latency 7.77 -> 9.5 ms (0.82x vs parent 4.15); 13.0x T_SOL -> 16.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.13: Shared-memory tiled NCHW→NHWC input transpose (optimization 2)

**Claim.** Use shared memory to reduce global memory bandwidth usage. Prediction: direct_copy (aten::copy_ input transpose): 2.26 -> 1.2 ms; total 13 -> 12 ms; because the uncoalesced strided NCHW→NHWC gather in PyTorch's generic copy wastes DRAM bandwidth, and the shared-memory tile fixes both access patterns..

**Evidence.** latency 7.77 -> 7.91 ms (0.98x vs parent 4.15); 13.0x T_SOL -> 13.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.14: Reduced-precision Tensor Core convolution (optimization 8)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cutlass tf32 fprop conv kernel: 6.74 -> 3.4 ms; total 13 -> 8.1 ms; because the TF32 tensor-core conv runs at only 26% tensor-pipe utilization and the fused reduction is DRAM-bound on FP32 conv output, both of which FP16 halves..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.15: Move the convolution to FP16 Tensor Cores (optimization 7, mixed precision)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: fused_bias_min_tanh_nhwc_kernel: 3.16 -> 1.6 ms; total 13 -> 6.3 ms; because the convolution runs in TF32 rather than FP16 Tensor Cores, and the fused kernel reads a 4-byte fp32 conv output where 2 bytes would do..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.0: Diagnosis

**Claim.** Reduce PyTorch launch overhead. Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.7 ms; total 7.29 -> 6.3 ms; because the 530 MB conv intermediate is re-read from DRAM (DRAM at 87% of peak), and tiling the batch keeps it L2-resident between the conv and the fused reduction..

**Evidence.** latency 7.29 -> 8.33 ms (0.88x vs parent 4.9); 12.2x T_SOL -> 14.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.1: Diagnosis

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cuDNN TF32 conv + min_bias_tanh2_nhwc_kernel: 5.46 -> 2.2 ms; total 7.33 -> 2.4 ms; because the conv runs at about 31% of TF32 peak with 12% occupancy and the 528 MB conv output round-trips through DRAM before the min reduction, plus the NCHW↔NHWC layout copies add about 1.9 ms..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.2: fuse the channel-min and bias/tanh epilogue into the convolution (optimization 14: fewer passes over global memory)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: conv+min pipeline (cutlass TF32 conv 3.85 ms + min_bias_tanh2 kernel 1.61 ms = 5.46 ms, plus 1.87 ms of layout copy and convertTensor): 5.46 -> 3 ms; total 7.29 -> 3.1 ms; because the 1.06 GB conv output is written and re-read from DRAM, and the input is transposed, purely to reduce 64 channels to one value per pixel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.3: Optimization: Full-channel epilogue fusion into a TF32 implicit-GEMM convolution

**Claim.** (unlabeled). Prediction: fused conv+min pipeline (cutlass conv 3.85 ms + min_bias_tanh2 1.61 ms + layout copies 1.87 ms): 7.33 -> 4 ms; total 7.29 -> 4.2 ms; because the 2.1 GB fp32 channel-expanded conv output round-trips through DRAM and is re-read by the min kernel at 87% DRAM peak, and the NCHW/NHWC copies are no longer needed..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.4: coalesced NCHW access, removing the input layout repack (Optimization 6)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::copy_ (direct_copy_kernel, input NHWC repack): 0.99 -> 0 ms; total 6.8 -> 5.81 ms; because the explicit NCHW->NHWC repack moves about 1.07 GB of DRAM traffic on a 537 MB input that the convolution does not need repacked..

**Evidence.** latency 7.4 -> 9.45 ms (0.78x vs parent 5.5); 12.4x T_SOL -> 15.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: Diagnosis

**Claim.** (unlabeled). Prediction: conv (cutlass fprop) + min_bias_tanh2_coalesced_kernel: 4.93 -> 2.5 ms; total 6.8 -> 2.5 ms; because the 1.06 GB conv output is written to and re-read from DRAM, and NCHW/NHWC layout copies add 1.87 ms, all of which the fused tensor-core kernel eliminates..

**Evidence.** latency 7.4 -> 12.7 ms (0.58x vs parent 5.5); 12.4x T_SOL -> 21.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: Replace the cuDNN convolution and channel-min with a single WMMA TF32 Tensor Core kernel

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cutlass conv + min_bias_tanh2 kernels: 4.93 -> 3 ms; total 6.8 -> 3 ms; because the conv runs at 26% tensor-pipe utilization and the 1 GB fp32 conv output round trip plus the layout-conversion copies dominate the GPU time..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.7: tile the batch so the conv-to-min intermediate stays in L2 (optimization 6)

**Claim.** Tile operations for optimal cache utilization. Prediction: min_bias_tanh2_coalesced_kernel: 1.53 -> 0.75 ms; total 6.8 -> 6 ms; because the 2.1 GB y intermediate currently round-trips DRAM (the kernel is at 91% of DRAM peak with only 28% L2 hits), and chunked processing lets the min kernel read y from L2..

**Evidence.** latency 7.4 -> 8.72 ms (0.85x vs parent 5.5); 12.4x T_SOL -> 14.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.8: Diagnosis

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: conv (cutlass 3.85 ms) + min_bias_tanh2 (1.65 ms) fused into one conv+min kernel: 5.5 -> 3.2 ms; total 7.36 -> 3.3 ms; because the 2.12 GB fp32 intermediate write and readback, plus the NCHW→NHWC copy and cuDNN convertTensor (1.86 ms), are eliminated by fusing the channel reduction into the convolution epilogue..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.

### 6.9: Tile the batch so the fp32 intermediate stays in L2 (optimization 6)

**Claim.** Tile operations for optimal cache utilization. Prediction: min_bias_tanh2_nhwc_kernel: 1.65 -> 0.6 ms; total 7.36 -> 5.8 ms; because the 2.1 GB fp32 intermediate `y` round-trips through DRAM, and per-sample tiling keeps each 16.5 MB slice resident in the 40 MB L2 so the min kernel reads it from cache..

**Evidence.** latency 7.44 -> 9.44 ms (0.79x vs parent 3.12); 12.5x T_SOL -> 15.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.10: Minimize data movement (optimization 13)

**Claim.** Minimize data movement. Prediction: aten::copy_ (direct_copy_kernel, NHWC conversion of the 537 MB input): 0.99 -> 0 ms; total 7.36 -> 6.37 ms; because the forward pass pays a full DRAM read and write of the input purely to change its layout to NHWC..

**Evidence.** latency 7.44 -> 9.43 ms (0.79x vs parent 3.12); 12.5x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: Option 3, mixed precision with FP16 tensor cores (torch.amp-style half-precision path)

**Claim.** (unlabeled). Prediction: min_bias_tanh2_nhwc_kernel: 1.65 -> 0.85 ms; total 7.44 -> 4.3 ms; because the fp32 intermediate `y` (2.1 GB written by the conv and read back by the min kernel) and the fp32 input conversion dominate DRAM traffic, and FP16 halves both while the conv moves onto FP16 tensor cores..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.12: Minimize global memory accesses by staying in NCHW end-to-end

**Claim.** Minimize global memory accesses. Prediction: aten::copy_ + convertTensor_kernel (NHWC layout conversions): 1.87 -> 0 ms; total 6.92 -> 5.1 ms; because the input copy and cuDNN format conversion are full-tensor memory passes that NCHW end-to-end execution removes..

**Evidence.** latency 7.44 -> 9.41 ms (0.79x vs parent 4.4); 12.5x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.13: Tile the batch so the intermediate conv output stays in L2 (optimization 7)

**Claim.** Tile operations for optimal cache utilization. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.65 ms; total 6.92 -> 5.7 ms; because the 1.04 GB conv output is written to and re-read from DRAM (the kernel is at 85% of peak DRAM bandwidth), and tiling keeps each 16 MB tile resident in the 40 MB L2..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: warp-cooperative min-reduction in the fused bias/min/tanh kernel (optimization 3)

**Claim.** Use CUDA warp-level primitives for synchronization. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.45 ms; total 6.92 -> 5.72 ms; because the thread-per-pixel strided float4 access re-fetches sectors from DRAM (about 85% of peak for several times the necessary bytes), and the warp-cooperative coalesced read with shuffle reduction makes it a single pass..

**Evidence.** latency 7.44 -> 15.4 ms (0.48x vs parent 4.4); 12.5x T_SOL -> 25.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.15: Chunk the batch so the conv output stays L2-resident for the reduction (optimization 14, reorder blocks of operations)

**Claim.** Reorder operations or blocks of operations. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.85 ms; total 6.92 -> 6.1 ms; because the conv output is re-read from DRAM (about 2 GB of traffic at 85% of DRAM peak) and chunking lets the reduction hit L2 instead..

**Evidence.** latency 7.44 -> 9.64 ms (0.77x vs parent 4.4); 12.5x T_SOL -> 16.2x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.0: Diagnosis

**Claim.** Use multiple CUDA streams to overlap computation and data movement. Prediction: direct_copy (input NCHW→channels_last): 0.99 -> 0.25 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.1: Optimization: Chunked batch pipeline across two CUDA streams, so the conv output stays in L2

**Claim.** (unlabeled). Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.6 ms; total 7.29 -> 5.6 ms; because the reduction re-reads the 2.1 GB conv output from DRAM (87% of peak bandwidth), and the chunked pipeline serves those reads from L2 while overlapping the memory-bound reduction with the tensor-bound convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 7.2: Convert the convolution to a fused Tensor Core implicit GEMM (optimization 7)

**Claim.** Convert convolution operations to Tensor core GEMMs. (The plan's Prediction line is not in the expected format.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.3: Diagnosis

**Claim.** Merge high-level operations. Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.75 ms; total 7.33 -> 6.4 ms; because the kernel streams the full 2.1 GB conv output from DRAM at 87% of peak, and chunked processing lets most of each 33 MB chunk be served from L2..

**Evidence.** latency 7.29 -> 11.7 ms (0.62x vs parent 4.9); 12.2x T_SOL -> 19.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.4: Merge the convolution, channel-min, and bias/tanh epilogue into one implicit-GEMM kernel (optimization 14, merge high...

**Claim.** Merge high-level operations. Prediction: conv (cutlass tf32 fprop) + min_bias_tanh2_coalesced_kernel: 4.93 -> 2.6 ms; total 6.8 -> 2.6 ms; because the 2.1 GB intermediate `y` round trip and the two input layout passes (copy_ + convertTensor, 1.87 ms) are removed by fusing conv, channel-min, and tanh into one kernel that reads NCHW input directly.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.5: Fuse the conv output into the min kernel with batch-chunked producer-consumer tiling (optimization 5, kernel fusion)

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: min_bias_tanh2_coalesced_kernel: 1.53 -> 0.55 ms; total 6.8 -> 5.8 ms; because the full 527 MB `y` round-trip through DRAM is replaced by L2-resident reads of 16.5 MB chunks produced just before..

**Evidence.** latency 7.4 -> 8.23 ms (0.90x vs parent 5.5); 12.4x T_SOL -> 13.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Diagnosis

**Claim.** Minimize global memory accesses. Prediction: fused conv+min pipeline (cutlass conv 3.40 ms + min_bias_tanh2 1.53 ms): 4.93 -> 3 ms; total 6.8 -> 3 ms; because the 2.11 GB fp32 intermediate `y` is written and re-read through DRAM, and the NCHW→NHWC copies plus cuDNN convertTensor (1.87 ms) are eliminated by reading the input directly..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.7: Minimize global memory accesses by removing the layout round trips on the input

**Claim.** Minimize global memory accesses. Prediction: layout copy kernels (`aten::copy_` 0.99 ms + `convertTensor` 0.88 ms): 1.87 -> 0 ms; total 6.8 -> 4.9 ms; because redundant NCHW↔NHWC round trips move about 1 GB of input-sized data through DRAM for no arithmetic benefit..

**Evidence.** latency 7.4 -> 9.29 ms (0.80x vs parent 5.5); 12.4x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.8: Tile the fused min kernel through shared memory

**Claim.** Tile operations for optimal cache utilization. Prediction: min_bias_tanh2_nhwc kernel: 1.65 -> 0.9 ms; total 7.44 -> 6.6 ms; because the strided per-pixel row reads waste DRAM sector bandwidth and re-fetch the 1.06 GB conv output through L1/L2, and tiling through shared memory makes each load coalesced and reads each byte once..

**Evidence.** latency 7.44 -> 7.26 ms (1.02x vs parent 3.12); 12.5x T_SOL -> 12.2x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 3.85 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.40 ms; `min_bias_tanh2_nhwc_kernel(float const*, float const*, float` 1.65 -> 0.00 ms; counters: void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x128_16x4_...: 3.36 ms, DRAM 51% of peak, SM 59%, occupancy 12%, tensor pipe 59%, L1 hit 33%, L2 hit 89%, 244 registers/thread; min_bias_tanh2_tiled_kernel(const float *, const float *, float *, int, int): 1.55 ms, DRAM 90% of peak, SM 22%, occupancy 69%, tensor pipe 0%, L1 hit 1%, L2 hit 26%, 33 registers/thread.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: 11, Merge low-level operations

**Claim.** Merge low-level operations. Prediction: cuDNN conv + min_bias_tanh2 (3.85 + 1.65 ms) -> fused conv+min+tanh WMMA kernel: 5.5 -> 3.3 ms; total 7.36 -> 4.3 ms; because the 2.1 GB FP32 conv-output write and read-back through DRAM, plus cuDNN's layout-conversion kernel, are eliminated..

**Evidence.** latency 7.44 -> 10.3 ms (0.72x vs parent 3.12); 12.5x T_SOL -> 17.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: fuse the convolution with the channel-min epilogue (optimization 6)

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: fused conv+min kernel (replaces cutlass fprop 3.85 ms + min_bias_tanh2 1.65 ms): 5.5 -> 2.6 ms; total 7.36 -> 4.5 ms; because the 2.1 GB fp32 conv intermediate is written to DRAM and read back, and this fusion removes that round trip..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.11: 14, Simplify operations where possible

**Claim.** Simplify operations where possible. Prediction: aten copy_ (direct_copy_kernel) layout transpose: 0.99 -> 0 ms; total 7.36 -> 6.4 ms; because the NCHW->NHWC transpose of the 537 MB input and the associated cuDNN convertTensor reformat are full DRAM round trips that the convolution does not need once it runs in its native NCHW layout.

**Evidence.** latency 7.44 -> 8.86 ms (0.84x vs parent 3.12); 12.5x T_SOL -> 14.9x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: Keep tensors in their native contiguous layout (optimization 8)

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction:  aten::copy_ (direct_copy NCHW→NHWC transpose of the input): 1 -> 0 ms; total 6.92 -> 5.9 ms; because the explicit layout transpose of the input is pure DRAM read/write traffic with no arithmetic..

**Evidence.** latency 7.44 -> 8.7 ms (0.86x vs parent 4.4); 12.5x T_SOL -> 14.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: Option 6, keep the weight in contiguous channels-last storage

**Claim.** Minimize global memory accesses. Prediction: cudnn convertTensor_kernel: 0.87 -> 0 ms; total 6.92 -> 6.05 ms; because the NCHW filter is reformatted to NHWC on every forward call, which this change moves out of the forward path into one-time initialization..

**Evidence.** latency 7.44 -> 7.46 ms (1.00x vs parent 4.4); 12.5x T_SOL -> 12.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.14: Streaming over batch chunks so the conv output stays in L2 (optimization 14)

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.9 ms; total 6.92 -> 6.1 ms; because each forward pass writes and then re-reads the full conv output `y` through DRAM, and chunking over batch keeps each chunk L2-resident between the conv and the reduction..

**Evidence.** latency 7.44 -> 9.87 ms (0.75x vs parent 4.4); 12.5x T_SOL -> 16.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.0: warp-level shuffle reduction in the fused bias-min-tanh kernel

**Claim.** Avoid bank conflicts in shared memory. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.45 ms; total 6.74 -> 5.54 ms; because the per-thread row walk issues uncoalesced 16-byte loads, so the kernel re-fetches cache lines and moves about 2 GB of DRAM traffic instead of one pass over the conv output..

**Evidence.** latency 7.21 -> 7.48 ms (0.96x vs parent 7.15); 12.1x T_SOL -> 12.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.1: Reduce PyTorch launch overhead (optimization 1)

**Claim.** Reduce PyTorch launch overhead. (The plan's Prediction line is not in the expected format.)

**Evidence.** latency 7.21 -> 7.53 ms (0.96x vs parent 7.15); 12.1x T_SOL -> 12.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: vectorized, fully coalesced channel-min reduction (optimization 8)

**Claim.** Vectorize operations by using wider data types. Prediction: fused_bias_min_tanh_cl_kernel: 1.65 -> 0.8 ms; total 6.74 -> 5.89 ms; because the strided per-pixel float4 gather wastes sector bandwidth and re-reads y from DRAM, and vectorized coalesced streaming removes that waste..

**Evidence.** latency 7.21 -> 7.39 ms (0.98x vs parent 7.15); 12.1x T_SOL -> 12.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.3: FP16 tensor-core mixed precision (optimization 5)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cutlass TF32 fprop conv kernel (cuDNN conv): 3.4 -> 1.8 ms; total 6.74 -> 4 ms; because the conv runs on the TF32 tensor-core path at half the FP16 peak, and the fp32 operands and output move twice the DRAM bytes of an fp16 pipeline..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.4: Merge the layout conversions into the min-bias-tanh reduction (Optimization 12, "Merge high-level operations")

**Claim.** Merge high-level operations. Prediction: layout-conversion kernels (direct_copy + convertTensor): 1.87 -> 0 ms; total 6.82 -> 4.95 ms; because the NHWC round-trip of the 537 MB input and the conv-output format conversion are removed by merging layout handling into the NCHW reduction kernel..

**Evidence.** latency 7.26 -> 10.3 ms (0.70x vs parent 7.8); 12.2x T_SOL -> 17.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: Diagnosis

**Claim.** Merge low-level operations. Prediction: cutlass conv + min_bias_tanh2 (fused into one WMMA kernel): 4.95 -> 2.4 ms; total 6.82 -> 2.5 ms; because the 2.1 GB conv intermediate is written to and re-read from DRAM, and the 0.99 ms and 0.88 ms layout conversions are removed..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.6: Coalesced NCHW→NHWC input transpose (optimization 3)

**Claim.** Coalesce global memory accesses. Prediction: direct_copy (input NCHW→NHWC transpose): 0.99 -> 0.8 ms; total 6.82 -> 6.63 ms; because the generic PyTorch copy reaches only 71% of DRAM peak on a 16-channel layout, and a shared-memory transpose with coalesced reads and writes brings it close to the bandwidth limit..

**Evidence.** latency 7.26 -> 7.4 ms (0.98x vs parent 7.8); 12.2x T_SOL -> 12.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: FP16 Tensor Cores for the convolution and the intermediate tensor (Optimization 8)

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cutlass TF32 fprop conv kernel (replaced by FP16 cuDNN NHWC implicit GEMM): 3.4 -> 1.5 ms; total 6.82 -> 2.9 ms; because the conv is limited by TF32 tensor throughput (half the FP16 peak) and the 1.58 GB fp32 intermediate that the conv writes and the min kernel reads back..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.8: FP16 tensor-core convolution (Optimization 8)

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: TF32 conv kernel (cutlass fprop) plus the fp32 conv output traffic: 3.85 -> 2 ms; total 7.33 -> 4.3 ms; because TF32 tensor cores run at half the FP16 peak, and the FP32 conv output doubles the DRAM traffic that the min kernel must re-read..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: Move the convolution to FP16 tensor cores (torch.amp-style mixed precision)

**Claim.** Reduce PyTorch launch overhead. (The plan's Prediction line is not in the expected format.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.10: Tile the batch so the conv intermediate stays in L2

**Claim.** Tile operations for optimal cache utilization. Prediction: min_bias_tanh2_nhwc_kernel: 1.61 -> 0.65 ms; total 7.33 -> 6.4 ms; because the 2.1 GB conv output is currently re-read from DRAM by the min kernel, and tiling keeps each tile's output in L2..

**Evidence.** latency 7.29 -> 9.29 ms (0.78x vs parent 4.9); 12.2x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.11: Remove the NHWC transpose pass by reducing directly over the conv output

**Claim.** Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation). Prediction: aten::copy_ (direct_copy elementwise transpose): 0.99 -> 0 ms; total 7.33 -> 6.3 ms; because the extra full read and write of the 2.1 GB conv output is removed by reducing directly over the native layout..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 8.12: Minimize data movement by fusing convolution, channel-min, bias, and double tanh into one custom TF32 kernel

**Claim.** Minimize data movement. Prediction: fused conv+min+bias+tanh2 kernel (replaces cutlass conv 3.40 ms + min_bias_tanh2 1.53 ms): 4.93 -> 2.4 ms; total 6.8 -> 2.4 ms; because the 1.04 GB fp32 intermediate is written and re-read (about 2 GB of DRAM traffic), and the NCHW→NHWC copy plus cuDNN layout conversion (1.9 ms) are eliminated by reading the original input directly..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.13: Replace the cuDNN convolution and separate min kernel with one Tensor-core implicit-GEMM kernel (optimization 13)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: fused conv + channel-min kernel (replaces cutlass fprop 3.40 ms + min_bias_tanh2 1.53 ms): 4.93 -> 3.2 ms; total 6.8 -> 3.2 ms; because the 2.1 GB conv output round trip through DRAM and the cuDNN layout conversions (copy 0.99 ms, convertTensor 0.88 ms) are eliminated, leaving only the Tensor-core GEMM work..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.14: Simplify operations by removing the input layout repack

**Claim.** Simplify operations where possible. Prediction: at::native elementwise direct_copy (input channels_last repack): 0.99 -> 0 ms; total 6.8 -> 5.8 ms; because the 537 MB NCHW→NHWC repack of the input is a full DRAM read and write that the convolution does not need once the pipeline is simplified to NCHW end to end..

**Evidence.** latency 7.4 -> 9.58 ms (0.77x vs parent 5.5); 12.4x T_SOL -> 16.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.15: Convert the convolution to a Tensor-core implicit GEMM with a fused channel-min epilogue (Optimization 8)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: fused conv + min_bias_tanh2 (cutlass conv 3.40 ms + min kernel 1.53 ms + layout copies 1.87 ms): 6.8 -> 2.6 ms; total 6.8 -> 2.6 ms; because the 2.1 GB intermediate `y` is written and re-read (about 4.2 GB of DRAM traffic) and the TF32 conv runs at only about 35% of peak..

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: no CUDA kernel.
