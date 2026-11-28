# Why each kernel change worked (or didn't): Prob(kb-level2, 25)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1381 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.596 ms (152.2 GFLOP, 570 MB, compute-bound).

Best kernel 8.9: 8.14 ms = 7% of speed of light.

Verdicts: confirmed 7, failed 50, inconclusive 6, refuted 49.

## Changes

### 2.8: Use one inline CUDA optimization to fuse the convolution’s bias addition, channel-wise minimum, and both tanh operati... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 17.3 ms (3.88x vs parent 0); 112.7x T_SOL -> 29.0x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 62.83 -> 18.98 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 11.79 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 5.20 -> 0.00 ms.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 4.7: enable TF32 Tensor Core convolution (best path)

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19 -> 1.2 ms; total 17.3 -> 2.8 ms; because TF32 Tensor Cores replace the FP32 implicit-SGEMM convolution bottleneck with higher-throughput matrix operations..

**Evidence.** latency 17.3 -> 17.2 ms (1.01x vs parent 2.8); 29.0x T_SOL -> 28.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 18.98 -> 14.36 ms; `fused_post_kernel(float const*, float const*, float*, int, i` 1.63 -> 1.70 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.14: The main opportunity is that cuDNN is currently using an implicit-SGEMM convolution taking 14.36 ms. Enable cuDNN’s p... (best path)

**Claim.** (unlabeled). Prediction: cuDNN convolution: 14.4 -> 3.4 ms; total 17.2 -> 6.24 ms; because autotuning can replace the slow implicit-SGEMM choice with a faster cuDNN algorithm..

**Evidence.** latency 17.2 -> 8.66 ms (1.99x vs parent 4.7); 28.9x T_SOL -> 14.5x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 14.36 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.40 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.12 ms.

**Verdict: inconclusive.** faster, but no profiled kernel matches the target 'cuDNN convolution'.

### 6.1: The main waste is a layout round trip: cuDNN computes in NHWC, then converts the convolution result to NCHW before th... (best path)

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.95 -> 4.77 ms; because keeping the convolution result in NHWC removes its full output reformat and enables coalesced channel reduction..

**Evidence.** latency 8.66 -> 8.65 ms (1.00x vs parent 5.14); 14.5x T_SOL -> 14.5x T_SOL; largest GPU-time changes: `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, i` 0.00 -> 2.71 ms; `fused_post_kernel(float const*, float const*, float*, int, i` 1.62 -> 0.00 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.9: compiler fast math (optimization 2). Keep the convolution, tensor layouts, and reduction unchanged. Compile the custo... (best path)

**Claim.** Use compilation flags like -O3 and --use_fast_math when compiling CUDA code. Prediction: fused_post_nhwc_kernel: 2.71 -> 2.3 ms; total 8.65 -> 8.24 ms; because approximate tanh reduces transcendental instruction latency in the post-processing kernel.

**Evidence.** latency 8.65 -> 8.14 ms (1.06x vs parent 6.1); 14.5x T_SOL -> 13.7x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.84 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.40 -> 0.00 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, i` 2.71 -> 2.35 ms.

**Verdict: inconclusive.** faster, but the predicted target did not get faster (6.10 -> 6.20 ms).

### 1.0: The main optimization is to run the convolution in channels-last format, giving cuDNN a chance to use the A100’s TF32...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 1.1: Use one fused inline CUDA kernel for the convolution’s postprocessing. Run conv2d without its bias, then have the cus...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 17.3 ms (3.88x vs parent 0); 112.7x T_SOL -> 29.0x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 62.83 -> 20.81 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 11.79 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 5.20 -> 0.00 ms.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: fuse the bias, channel minimum, and two Tanh operations into one CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 17.7 ms (3.79x vs parent 0); 112.7x T_SOL -> 29.7x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 62.83 -> 25.30 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 11.79 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 5.20 -> 0.00 ms.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: replace the convolution and its post-processing with one inline CUDA kernel

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.0: Plan — optimization 1: convert the convolution to inline CUDA/C++. The original F.conv2d accounts for 93% of the prof...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.1: Plan — convert the convolution to inline CUDA/C++ code. The convolution accounts for 93% of the profiled time. Replac...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.2: Replace F.conv2d with an inline CUDA implementation of the convolution: a CUDA kernel lowers each convolution patch t...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.3: The selected optimization is to replace F.conv2d with an inline CUDA convolution path: a custom kernel forms an im2co...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.4: Apply one optimization: replace F.conv2d with an inline CUDA/C++ convolution path. A CUDA kernel materializes the con...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.5: Replace F.conv2d with an inline CUDA implementation that builds an im2col matrix and calls FP32 cuBLAS SGEMM. This ke...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 17.7 -> 31.2 ms (0.57x vs parent 1.2); 29.7x T_SOL -> 52.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 2.6: Replace the F.conv2d call with an inline CUDA implicit-GEMM convolution using A100 TF32 Tensor Cores. The kernel form...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 2.7: The convolution dominates the runtime, so the selected optimization is to replace F.conv2d with inline CUDA code. The...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.9: Keep the convolution in PyTorch, but replace its separate bias add, channel-wise minimum, and two tanh operations wit...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 17.3 ms (3.88x vs parent 0); 112.7x T_SOL -> 29.0x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 62.83 -> 25.29 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 11.79 -> 0.00 ms; `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<` 5.20 -> 0.00 ms.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.10: Keep the convolution unchanged, but replace the channel-wise minimum and both tanh calls with one inline CUDA kernel....

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 21.9 ms (3.06x vs parent 0); 112.7x T_SOL -> 36.8x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.11: Apply one optimization: replace the separate bias addition, channel-wise minimum, and two tanh calls with a single in...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 67.1 -> 18.9 ms (3.55x vs parent 0); 112.7x T_SOL -> 31.7x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: The dominant cost is the FP32 convolution. On the A100, running it in FP16 lets cuDNN use Tensor Cores, whose dense t...

**Claim.** (unlabeled). Prediction: cudnn_convolution: 20.8 -> 2.1 ms; total 22.5 -> 4 ms; because FP16 Tensor Core execution replaces the much slower FP32 convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.1: enable cuDNN TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 20.8 -> 1.18 ms; total 17.3 -> 2.2 ms; because TF32 Tensor Cores replace the FP32 convolution’s dominant compute path..

**Evidence.** latency 17.3 -> 17.3 ms (1.00x vs parent 1.1); 29.0x T_SOL -> 29.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.2: enable TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cudnn_convolution: 20.8 -> 3 ms; total 22.5 -> 4.65 ms; because TF32 Tensor Core execution replaces the slow FP32 implicit-SGEMM convolution bottleneck..

**Evidence.** latency 17.3 -> 21.2 ms (0.82x vs parent 1.1); 29.0x T_SOL -> 35.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.3: 8 — use TF32 Tensor Cores for the convolution. The profile shows the cuDNN convolution dominates runtime and is using...

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction: cuDNN convolution: 20.8 -> 3 ms; total 22.5 -> 4.65 ms; because the convolution can use Tensor Cores instead of the profiled SIMT FP32 kernel..

**Evidence.** latency 17.3 -> 17.6 ms (0.98x vs parent 1.1); 29.0x T_SOL -> 29.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.4: 11 — substitute the FP32 convolution with cuDNN’s TF32 tensor-core path. Enable TF32 for cuDNN; leave the convolution...

**Claim.** Substitute operations with equivalent operations that are faster. Prediction: cuDNN convolution: 19 -> 2.5 ms; total 20.6 -> 4.13 ms; because TF32 tensor-core execution replaces the FP32 SIMT convolution bottleneck while the fused post kernel is unchanged.

**Evidence.** latency 17.3 -> 18.9 ms (0.92x vs parent 2.8); 29.0x T_SOL -> 31.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.5: 6 — use PyTorch AMP to run the convolution with FP16 Tensor Cores.

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: aten::cudnn_convolution: 19 -> 1.5 ms; total 20.6 -> 3.13 ms; because FP16 Tensor Core execution removes the FP32 SIMT convolution bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.6: Use optimization 5: enable TF32 Tensor Core execution for the FP32 cuDNN convolution. The profile shows aten::cudnnco...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 19 -> 2.7 ms; total 20.6 -> 4.33 ms; because TF32 Tensor Core execution replaces the FP32 implicit-SGEMM bottleneck while fused post remains unchanged..

**Evidence.** latency 17.3 -> 17.3 ms (1.00x vs parent 2.8); 29.0x T_SOL -> 29.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.7: Plan — apply optimization 13: use channels-last for the convolution

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution` / implicit SGEMM: 19 -> 1.8 ms; total 20.6 -> 2.9 ms; because channels-last allows cuDNN to use an A100 Tensor Core convolution algorithm instead of the profiled SIMT-heavy path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.8: change the convolution layout to channels-last

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 3.5 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.9: use channels-last layout for the convolution

**Claim.** (unlabeled). Prediction: cuDNN implicit convolution: 25.3 -> 2.4 ms; total 26.9 -> 3 ms; because channels-last enables a Tensor Core-capable convolution path instead of the profiled FP32 implicit-SGEMM bottleneck.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.10: The profiled convolution is a valid 3×3 convolution, so this version replaces its direct convolution algorithm with W...

**Claim.** (unlabeled). Prediction: 3×3 convolution: 25.3 -> 7.5 ms; total 26.9 -> 9.1 ms; because Winograd reduces the direct convolution’s multiplication work substantially..

**Evidence.** latency 17.3 -> 37.9 ms (0.46x vs parent 2.9); 29.0x T_SOL -> 63.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.11: Apply optimization 6: allow cuDNN to use TF32 Tensor Cores for the float32 convolution. This targets the dominant cos...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: aten::cudnn_convolution: 25.3 -> 1.5 ms; total 26.9 -> 3.1 ms; because TF32 Tensor Cores accelerate the dominant FP32 convolution work..

**Evidence.** latency 17.3 -> 17.9 ms (0.97x vs parent 2.9); 29.0x T_SOL -> 30.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.12: Enable TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 3.5 ms; total 27.9 -> 6.06 ms; because TF32 Tensor Core throughput reduces the dominant FP32 convolution cost..

**Evidence.** latency 17.7 -> 17.7 ms (1.00x vs parent 1.2); 29.7x T_SOL -> 29.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.13: enable cuDNN TF32 Tensor Cores for the convolution. The convolution accounts for 25.30 ms of the profiled 27.85 ms. R...

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 2 ms; total 27.9 -> 4.56 ms; because TF32 Tensor Cores remove the FP32 convolution throughput bottleneck while leaving postprocessing unchanged..

**Evidence.** latency 17.7 -> 21.8 ms (0.81x vs parent 1.2); 29.7x T_SOL -> 36.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.14: 9 — run the convolution using A100 TF32 Tensor Cores.

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: aten::cudnn_convolution: 25.3 -> 2.5 ms; total 27.9 -> 5.2 ms; because TF32 Tensor Cores replace the profiled non-Tensor-Core FP32 convolution bottleneck.

**Evidence.** latency 17.7 -> 22.4 ms (0.79x vs parent 1.2); 29.7x T_SOL -> 37.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 3.15: Run the convolution using TF32 Tensor Cores

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 2 ms; total 27.9 -> 4.55 ms; because TF32 Tensor Cores reduce the dominant convolution time while postprocessing remains unchanged.

**Evidence.** latency 17.7 -> 21.7 ms (0.82x vs parent 1.2); 29.7x T_SOL -> 36.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.0: Plan — apply optimization 7: enable cuDNN TF32 for the convolution. The profiled convolution accounts for 20.81 ms an...

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution (implicit GEMM): 20.8 -> 2.9 ms; total 22.5 -> 4.55 ms; because enabling TF32 lets cuDNN use A100 Tensor Cores instead of the FP32 SIMT SGEMM bottleneck.

**Evidence.** latency 17.3 -> 17.2 ms (1.01x vs parent 1.1); 29.0x T_SOL -> 28.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 20.81 -> 25.26 ms; `fused_post_kernel(float const*, float const*, float*, long, ` 1.65 -> 1.65 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.1: use cuDNN’s TF32 tensor-core convolution path. The profile shows the convolution’s FP32 implicit-SGEMM kernel account...

**Claim.** (unlabeled). Prediction: cuDNN convolution: 20.8 -> 3 ms; total 22.5 -> 4.65 ms; because the TF32 tensor-core path replaces the profiled SIMT FP32 implicit-SGEMM bottleneck..

**Evidence.** latency 17.3 -> 17.2 ms (1.01x vs parent 1.1); 29.0x T_SOL -> 28.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 20.81 -> 25.27 ms; `fused_post_kernel(float const*, float const*, float*, long, ` 1.65 -> 1.66 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.2: enable TF32 Tensor Core execution for the FP32 convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 20.8 -> 2.8 ms; total 22.5 -> 4.45 ms; because TF32 Tensor Cores accelerate the profiled FP32 convolution bottleneck while leaving the fused post-processing unchanged..

**Evidence.** latency 17.3 -> 17.2 ms (1.01x vs parent 1.1); 29.0x T_SOL -> 28.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 20.81 -> 28.04 ms; `fused_post_kernel(float const*, float const*, float*, long, ` 1.65 -> 1.66 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.3: 20 — use channels-last layout for the convolution. Store the convolution weights in channels-last format and convert ...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 20.8 -> 2.5 ms; total 22.5 -> 3.1 ms; because the channels-last layout lets cuDNN use a much faster convolution algorithm on the A100..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.4: use FP16 Tensor Core convolution. Run only the convolution under CUDA autocast so cuDNN can use A100 Tensor Cores wit...

**Claim.** (unlabeled). Prediction: cuDNN convolution: 19 -> 1.2 ms; total 20.6 -> 2.84 ms; because FP16 Tensor Cores remove most of the FP32 convolution compute bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.5: Plan — enable cuDNN’s TF32 convolution path (optimization 8). The profiled convolution is the dominant cost: it takes...

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: cuDNN convolution: 19 -> 1.5 ms; total 20.6 -> 3.13 ms; because TF32 Tensor Core throughput reduces the dominant FP32 SIMT convolution bottleneck.

**Evidence.** latency 17.3 -> 21.2 ms (0.82x vs parent 2.8); 29.0x T_SOL -> 35.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.6: Plan — use TF32 Tensor Cores for the convolution (optimization 9). The profiled convolution is the dominant cost at 1...

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: cuDNN convolution: 19 -> 2.5 ms; total 20.6 -> 4.13 ms; because TF32 Tensor Cores reduce the dominant convolution’s compute time..

**Evidence.** latency 17.3 -> 21.2 ms (0.82x vs parent 2.8); 29.0x T_SOL -> 35.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.8: Use optimization 16: channels-last memory layout. The profiled bottleneck is the cuDNN convolution (25.29 ms), curren...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN convolution: 25.3 -> 2.2 ms; total 26.9 -> 3.83 ms; because channels-last can steer cuDNN away from the slow implicit SGEMM path toward a Tensor-Core-friendly convolution algorithm..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.9: 21 — use channels-last memory format so cuDNN can select a Tensor Core convolution algorithm.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN convolution: 25.3 -> 2.8 ms; total 26.9 -> 3.8 ms; because channels-last enables cuDNN to use A100 Tensor Core convolution algorithms instead of the profiled implicit SGEMM path.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.10: enable cuDNN TF32 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN FP32 implicit-convolution kernel: 25.3 -> 2.2 ms; total 26.9 -> 3.83 ms; because enabling TF32 lets cuDNN use A100 Tensor Cores for the convolution instead of SIMT FP32..

**Evidence.** latency 17.3 -> 21.2 ms (0.82x vs parent 2.9); 29.0x T_SOL -> 35.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.11: use Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 3 ms; total 26.9 -> 4.63 ms; because TF32 Tensor Core execution removes the slow FP32 SIMT convolution bottleneck.

**Evidence.** latency 17.3 -> 28.6 ms (0.60x vs parent 2.9); 29.0x T_SOL -> 48.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.12: 6 — use Tensor Core convolution.

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: cuDNN convolution: 25.3 -> 1.8 ms; total 27.9 -> 4.36 ms; because this replaces the profiled FP32 SIMT convolution bottleneck with Tensor Core TF32 convolution.

**Evidence.** latency 17.7 -> 17.7 ms (1.00x vs parent 1.2); 29.7x T_SOL -> 29.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.13: convert the convolution to a Tensor Core operation. The profile shows the convolution dominates GPU time. Enable cuDN...

**Claim.** (unlabeled). Prediction: cudnn_convolution: 25.3 -> 2 ms; total 27.9 -> 4.56 ms; because the FP32 SIMT convolution bottleneck is replaced by TF32 Tensor Core throughput..

**Evidence.** latency 17.7 -> 17.6 ms (1.01x vs parent 1.2); 29.7x T_SOL -> 29.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.14: The convolution dominates the profile: it takes 25.30 ms and runs as an FP32 implicit-GEMM kernel. The selected optim...

**Claim.** (unlabeled). Prediction: FP32 cuDNN convolution: 25.3 -> 2 ms.

**Evidence.** latency 17.7 -> 17.7 ms (1.00x vs parent 1.2); 29.7x T_SOL -> 29.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.15: 22 — use channels-last memory layout.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_convolution: 25.3 -> 5 ms; total 27.9 -> 7 ms; because channels-last gives cuDNN an opportunity to use an A100-friendly convolution algorithm instead of the profiled FP32 implicit-GEMM path..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.0: use Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: FP32 cuDNN implicit-SGEMM convolution: 25.3 -> 1.5 ms; total 26.9 -> 4 ms; because FP16 Tensor Cores replace the much slower FP32 convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.1: Optimization: Use FP16 Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 1.2 ms; total 26.9 -> 3.1 ms; because FP16 Tensor Cores replace the much slower FP32 convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.2: use cuDNN autotuning to select a faster convolution algorithm

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: cuDNN convolution: 25.3 -> 2.5 ms; total 26.9 -> 4.15 ms; because autotuning can replace the slow implicit SGEMM convolution with a faster algorithm suited to this fixed shape..

**Evidence.** latency 17.2 -> 9.49 ms (1.81x vs parent 4.0); 28.9x T_SOL -> 15.9x T_SOL; largest GPU-time changes: `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3` 25.26 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 6.12 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 0.00 -> 3.18 ms.

**Verdict: inconclusive.** faster, but no profiled kernel matches the target 'cuDNN convolution'.

### 5.3: Use optimization 13: channels-last memory format. The current NCHW convolution uses a slow implicitconvolvesgemm path...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 1.8 ms; total 26.9 -> 2.8 ms; because channels-last enables a Tensor Core convolution path and contiguous channel loads in the postprocessing kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.4: The dominant cost is the 3×3 convolution, not the fused post-op. This version replaces the direct convolution with Wi...

**Claim.** (unlabeled). Prediction: 3x3 convolution (replacing implicit_convolve_sgemm): 25.3 -> 8.5 ms; total 26.9 -> 10.2 ms; because Winograd F(2x2,3x3) reduces the dominant convolution’s per-output channel multiplications from 9 to 4..

**Evidence.** latency 17.2 -> 101 ms (0.17x vs parent 4.1); 28.9x T_SOL -> 169.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 5.5: Run the convolution in FP16 to use A100 Tensor Cores

**Claim.** (unlabeled). Prediction: cuDNN convolution (FP16 Tensor Core): 25.3 -> 2 ms; total 26.9 -> 3.66 ms; because it replaces the dominant FP32 SIMT convolution with Tensor Core computation..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.6: use FP16 Tensor Core convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 1.5 ms; total 26.9 -> 3.16 ms; because FP16 Tensor Core convolution removes the slow SIMT convolution bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.7: Plan — use channels-last layout to make cuDNN’s FP32/TF32 convolution eligible for the A100 Tensor Core path. The pro...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 25.3 -> 3.5 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.8: Plan — apply optimization 13: use cuBLASLt Tensor Core GEMM

**Claim.** Use cuBLASLt for Tensor Core GEMM operations. Prediction: implicit_convolve_sgemm` convolution: 28 -> 1.8 ms; total 29.7 -> 3.5 ms; because the bottleneck is FP32 CUDA-core convolution, replaced by TF32 Tensor Core GEMM..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.9: Use optimization 19: switch the convolution path to channels-last. Store the convolution weights in channels-last for...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN convolution (implicit SGEMM to channels-last Tensor Core path): 28 -> 2.5 ms; total 29.7 -> 4.5 ms; because the NCHW convolution path is not using Tensor Cores for this workload.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.10: use FP16 Tensor Cores for the convolution. The profiled convolution is the bottleneck at 28.04 ms and is running an F...

**Claim.** (unlabeled). Prediction: profiled convolution: 28 -> 1.2 ms; total 29.7 -> 3.4 ms; because FP16 Tensor Cores replace the FP32 implicit-SGEMM convolution bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.11: run the convolution in FP16 on Tensor Cores

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution` / `implicit_convolve_sgemm: 28 -> 1.5 ms; total 29.7 -> 3.5 ms; because the FP32 SGEMM convolution is replaced by the A100 FP16 Tensor Core path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.12: use FP16 autocast for the convolution so cuDNN can use the A100’s FP16 Tensor Cores. The profile shows the FP32 convo...

**Claim.** (unlabeled). Prediction: implicit_convolve_sgemm` / FP16 cuDNN convolution: 14.4 -> 2 ms; total 17.2 -> 4.8 ms; because FP16 Tensor Core convolution reduces the dominant FP32 convolution time..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.13: use FP16 Tensor Cores for the convolution. The profiled implicitconvolvesgemm kernel spends 14.36 ms doing FP32 convo...

**Claim.** (unlabeled). Prediction: implicit_convolve_sgemm: 14.4 -> 2.3 ms; total 17.2 -> 5.3 ms; because the FP32 SIMT convolution is replaced by an FP16 Tensor Core convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.15: use channels-last memory layout for convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 14.4 -> 2.5 ms; total 17.2 -> 4.7 ms; because channels-last storage enables cuDNN to use a Tensor Core convolution algorithm instead of the profiled implicit SGEMM bottleneck.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.0: Use channels-last layout end-to-end so cuDNN’s NHWC convolution output does not need to be converted back to NCHW. Co...

**Claim.** (unlabeled). Prediction: cuDNN NHWC-to-NCHW output conversion: 3.12 -> 0 ms; total 8.95 -> 5.83 ms; because keeping the convolution output channels-last avoids materializing its expensive NCHW copy while the input layout conversion remains..

**Evidence.** latency 8.66 -> 9 ms (0.96x vs parent 5.14); 14.5x T_SOL -> 15.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.2: use channels-last layout end-to-end

**Claim.** (unlabeled). Prediction: NHWC-to-NCHW output conversion: 3.12 -> 0 ms; total 8.66 -> 5.5 ms; because keeping the convolution output channels-last avoids the large output-layout conversion..

**Evidence.** latency 8.66 -> 8.91 ms (0.97x vs parent 5.14); 14.5x T_SOL -> 15.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.3: 14, memory coalescing. Keep convolution output in channels-last (NHWC) layout, matching the layout cuDNN already comp...

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: NHWC-to-NCHW layout conversion: 3.12 -> 0 ms; total 8.95 -> 5.84 ms; because the expensive convolution-output layout copy is eliminated..

**Evidence.** latency 8.66 -> 8.58 ms (1.01x vs parent 5.14); 14.5x T_SOL -> 14.4x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.85 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.40 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.4: 14 — use channels-last layout for the convolution. The profile shows cuDNN spending 4.22 ms on layout-conversion kern...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN layout-conversion kernels: 4.22 -> 1.04 ms; total 9.49 -> 6.31 ms; because the channels-last convolution output avoids the costly output reorder before the fused post-operation..

**Evidence.** latency 9.49 -> 10.1 ms (0.94x vs parent 5.2); 15.9x T_SOL -> 17.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.5: 8 — keep the convolution in channels-last memory format. The cuDNN profile shows layout-conversion kernels taking 4.2...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: cudnn_convolution` self time: 10.3 -> 6.12 ms; total 9.49 -> 8.45 ms; because the channels-last path avoids the cuDNN output layout reorder before the fused post-kernel..

**Evidence.** latency 9.49 -> 9.42 ms (1.01x vs parent 5.2); 15.9x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.6: 1 — minimize global memory accesses by eliminating the convolution output layout conversion.

**Claim.** Minimize global memory accesses. Prediction: nhwcToNchwKernel: 3.18 -> 0 ms; total 12 -> 8.83 ms; because the channels-last convolution output can be consumed directly, avoiding its output layout conversion..

**Evidence.** latency 9.49 -> 8.86 ms (1.07x vs parent 5.2); 15.9x T_SOL -> 14.9x T_SOL; largest GPU-time changes: `fused_post_nhwc_kernel(float const*, float const*, float*, l` 0.00 -> 4.67 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.18 -> 0.00 ms; `fused_post_kernel(float const*, float const*, float*, long, ` 1.66 -> 0.00 ms.

**Verdict: inconclusive.** faster, but the predicted target (3.18 ms) no longer appears in the profile (fused or replaced), so whether it got faster can't be told.

### 6.7: 15 — use channels-last layout for convolution. The profile shows significant cuDNN layout-conversion overhead around ...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: NHWC-to-NCHW cuDNN output conversion: 3.18 -> 0 ms; total 9.49 -> 6 ms; because keeping the convolution output channels-last avoids materializing the NCHW output before the fused kernel..

**Evidence.** latency 9.49 -> 9.04 ms (1.05x vs parent 5.2); 15.9x T_SOL -> 15.2x T_SOL.

**Verdict: inconclusive.** faster, but there is no profile of both kernels to check the predicted target.

### 6.8: enable FP16 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 2 ms; total 26.9 -> 4.2 ms; because FP16 Tensor Core execution replaces the profiled FP32 SGEMM convolution bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.9: move the convolution onto the FP16 Tensor Core path

**Claim.** (unlabeled). Prediction: cuDNN FP16 Tensor Core convolution: 25.3 -> 1.5 ms; total 26.9 -> 3.15 ms; because it replaces the profiled FP32 SIMT convolution bottleneck with an A100 Tensor Core path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.10: The convolution dominates the profiled time, and it is running as an implicitconvolvesgemm kernel. The selected optim...

**Claim.** (unlabeled). Prediction: cuDNN convolution algorithm selection: 25.3 -> 2.5 ms; total 26.9 -> 4.15 ms; because it replaces the profiled slow SGEMM convolution choice with a faster measured cuDNN algorithm..

**Evidence.** latency 17.2 -> 20.7 ms (0.83x vs parent 4.0); 28.9x T_SOL -> 34.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 6.11: use channels-last layout for the convolution

**Claim.** (unlabeled). Prediction: cudnn_convolution (implicit_convolve_sgemm to channels-last Tensor Core kernel): 25.3 -> 1.8 ms; total 26.9 -> 3.6 ms; because channels-last enables cuDNN to use the A100’s much faster Tensor Core convolution path instead of the profiled SGEMM kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.12: Plan — optimization 17: use channels-last for the convolution

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn_convolution: 25.3 -> 3 ms; total 17.2 -> 3.8 ms; because channels-last enables a Tensor-Core-friendly TF32 convolution instead of the slow NCHW implicit-SGEMM bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.13: use FP16 Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 25.3 -> 1.8 ms; total 17.2 -> 3 ms; because FP16 Tensor Cores replace the profiled FP32 SIMT convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: Plan — Convert the convolution to a Tensor Core path (optimization 8)

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: implicit_convolve_sgemm: 25.3 -> 1.5 ms.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.15: convert the convolution to a Tensor Core GEMM (optimization 13). Cast the FP32 input and weights to FP16 for F.conv2d...

**Claim.** Convert convolution operations to Tensor core GEMMs. Prediction: implicit convolution: 25.3 -> 2.8 ms; total 26.9 -> 5 ms; because FP16 Tensor Core convolution replaces the much slower FP32 implicit SGEMM bottleneck.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.0: The main opportunity is to avoid making the activation channels-last just to run the convolution and then consume it ...

**Claim.** (unlabeled). Prediction: fused_post_nchw_kernel (NCHW spatial-lane reduction): 2.55 -> 1.7 ms; total 8.58 -> 6.1 ms; because keeping the pipeline NCHW avoids the input copy and cuDNN layout conversion while retaining coalesced reduction reads.

**Evidence.** latency 8.58 -> 9.41 ms (0.91x vs parent 6.3); 14.4x T_SOL -> 15.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.1: 5 — tile the custom post-processing kernel

**Claim.** Tile operations for optimal cache utilization. Prediction: fused_post_nhwc_kernel: 2.55 -> 1.6 ms; total 8.58 -> 7.63 ms; because vectorized channel tiles reduce scalar load-instruction overhead in the post-processing scan.

**Evidence.** latency 8.58 -> 9.55 ms (0.90x vs parent 6.3); 14.4x T_SOL -> 16.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.2: The main avoidable cost is the forced conversion of the input to channels-last. Keep the convolution in the input’s n...

**Claim.** (unlabeled). Prediction: aten::copy_: 0.99 -> 0 ms; total 8.58 -> 7.59 ms; because the forced input layout conversion is removed..

**Evidence.** latency 8.58 -> 10.4 ms (0.82x vs parent 6.3); 14.4x T_SOL -> 17.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.3: 6 — use FP16 Tensor Cores for the convolution.

**Claim.** Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8). Prediction:  cuDNN convolution (FP16 Tensor Core): 3.85 -> 1.7 ms; total 8.58 -> 6.43 ms; because it replaces the slower TF32 convolution with the A100’s higher-throughput FP16 Tensor Core path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.4: tile the fused post-reduction across more warps per pixel.

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.71 -> 1.6 ms; total 8.65 -> 7.54 ms; because the per-pixel channel reduction no longer serializes as many loads through one warp..

**Evidence.** latency 8.65 -> 12.1 ms (0.71x vs parent 6.1); 14.5x T_SOL -> 20.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.5: Plan — optimize memory access in the fused post-processing kernel

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: fused_post_nhwc_kernel: 2.71 -> 1.85 ms; total 8.65 -> 7.79 ms; because vectorized coalesced loads reduce scalar load instruction overhead in the post-processing bottleneck.

**Evidence.** latency 8.65 -> 8.59 ms (1.01x vs parent 6.1); 14.5x T_SOL -> 14.4x T_SOL; largest GPU-time changes: `fused_post_nhwc_kernel(float const*, float const*, float*, i` 2.71 -> 2.83 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.40 -> 3.40 ms; `void cudnn::engines_precompiled::convertTensor_kernel<float,` 0.88 -> 0.88 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.6: Vectorize the fused post-processing kernel’s NHWC channel loads

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.71 -> 1.65 ms; total 8.65 -> 7.59 ms; because vectorized channel loads reduce the post-kernel’s load-instruction and loop overhead..

**Evidence.** latency 8.65 -> 9.09 ms (0.95x vs parent 6.1); 14.5x T_SOL -> 15.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.7: 4 — fuse kernels.

**Claim.** Fuse kernels when possible to reduce kernel launch overhead. Prediction: conv2d + conversion + fused_post path: 6.99 -> 4 ms; total 8.65 -> 5.7 ms; because it removes the full convolution-output materialization and the separate read, reduction, and write in the post-processing kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.8: preserve the convolution’s channels-last layout through the fused post-op, removing the output layout-conversion pass.

**Claim.** (unlabeled). Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.66 -> 5.54 ms; because the fused post-op consumes the convolution’s channels-last output directly, eliminating the intermediate layout-conversion pass.

**Evidence.** latency 8.66 -> 10.1 ms (0.86x vs parent 5.14); 14.5x T_SOL -> 17.0x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.9: propagate a channels-last layout end-to-end (optimization 11). The profile shows a 3.12 ms nhwcToNchwKernel conversio...

**Claim.** Any other optimizations that you think are relevant. Prediction: nhwcToNchwKernel` output-layout conversion: 3.12 -> 0 ms; total 8.66 -> 5.54 ms; because the channels-last convolution output can feed the custom post-processing kernel directly, removing the measured output reformat..

**Evidence.** latency 8.66 -> 9.32 ms (0.93x vs parent 5.14); 14.5x T_SOL -> 15.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.10: 10 — use a channels-last layout to avoid the convolution’s NHWC-to-NCHW output conversion.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: nhwcToNchwKernel` output conversion: 3.12 -> 0 ms; total 8.95 -> 5.83 ms; because the channels-last convolution output can feed the custom post-processing kernel directly without the costly layout conversion..

**Evidence.** latency 8.66 -> 20.9 ms (0.41x vs parent 5.14); 14.5x T_SOL -> 35.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.11: minimize data movement with an end-to-end channels-last layout

**Claim.** Minimize data movement. Prediction: cuDNN layout conversions (NCHW↔NHWC): 3.94 -> 0.82 ms; total 8.66 -> 5.54 ms; because the convolution output no longer needs the costly NHWC-to-NCHW conversion before the post-op..

**Evidence.** latency 8.66 -> 19.7 ms (0.44x vs parent 5.14); 14.5x T_SOL -> 33.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.12: 8, vectorize global-memory loads in the fused post-op. The current kernel assigns one channel to each lane per loop i...

**Claim.** Vectorize operations by using wider data types. Prediction: fused_post_nhwc_kernel: 4.67 -> 3.5 ms; total 8.86 -> 7.69 ms; because four-value vector loads reduce the post-op’s per-channel load instructions and loop overhead..

**Evidence.** latency 8.86 -> 10 ms (0.89x vs parent 6.6); 14.9x T_SOL -> 16.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.13: run the convolution using FP16 Tensor Cores

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 6.13 -> 3.1 ms; total 8.86 -> 5.8 ms; because the FP16 Tensor Core convolution reduces the cost of the dominant TF32 convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.14: The main issue is that the current path converts the input to channels-last, then pays for a costly post-convolution ...

**Claim.** (unlabeled). Prediction: format-conversion ops plus fused post-processing: 6.9 -> 2.4 ms; total 8.86 -> 4.4 ms; because the NCHW path avoids the channels-last conversion round trip and replaces the channel-oriented reduction with coalesced spatial loads..

**Evidence.** latency 8.86 -> 9.81 ms (0.90x vs parent 6.6); 14.9x T_SOL -> 16.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 7.15: run the convolution on FP16 Tensor Cores.

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 7.14 -> 4.2 ms; total 8.86 -> 5.9 ms; because the convolution uses the A100’s higher-throughput FP16 Tensor Core path instead of TF32..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.0: use fast approximate math in the fused postprocessing kernel

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.55 -> 2.3 ms; total 8.58 -> 8.33 ms; because it reduces the cost of the two tanh evaluations in the postprocessing kernel.

**Evidence.** latency 8.58 -> 8.31 ms (1.03x vs parent 6.3); 14.4x T_SOL -> 14.0x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 3.85 -> 0.00 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 0.00 -> 3.40 ms; `fused_post_nhwc_kernel(float const*, float const*, float*, l` 2.55 -> 2.30 ms.

**Verdict: confirmed.** faster, and the predicted target got faster (6.40 -> 5.70 ms).

### 8.1: fuse convolution and bias in cuDNN

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.55 -> 2.4 ms; total 8.58 -> 8.43 ms; because the custom post kernel no longer loads and adds the bias for every channel element..

**Evidence.** latency 8.58 -> 11.4 ms (0.75x vs parent 6.3); 14.4x T_SOL -> 19.1x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: use FP16 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cuDNN convolution: 3.85 -> 1.9 ms; total 8.27 -> 5.4 ms; because FP16 Tensor Core execution roughly doubles the available math throughput versus TF32 and halves convolution-output traffic to the post-processing kernel..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.3: use FP16 Tensor Cores for the convolution

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 3.85 -> 1.7 ms; total 8.58 -> 6.2 ms; because FP16 Tensor Cores increase convolution throughput compared with the current TF32 path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.4: remove data-dependent branches from the fused reduction (optimization 2)

**Claim.** Minimize divergent branches within warps. Prediction: fused_post_nhwc_kernel: 2.83 -> 2.6 ms; total 8.59 -> 8.36 ms; because this removes data-dependent branches from the per-value minimum update and avoids warp divergence on those checks..

**Evidence.** latency 8.59 -> 8.52 ms (1.01x vs parent 7.5); 14.4x T_SOL -> 14.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.5: use higher-throughput Tensor Core math for the convolution (9).

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: TF32 cuDNN convolution kernel: 3.4 -> 1.7 ms; total 8.59 -> 6.89 ms; because the convolution can use the A100’s roughly 2× higher FP16 Tensor Core throughput than TF32..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.6: The postprocessing kernel reduces each pixel’s channel values with a five-step warp-shuffle tree for the minimum and ...

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.83 -> 2.7 ms; total 8.59 -> 8.46 ms; because the hardware warp reduction and vote replace the repeated shuffle trees used for minimum and NaN aggregation.

**Evidence.** latency 8.59 -> 8.82 ms (0.97x vs parent 7.5); 14.4x T_SOL -> 14.8x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.7: rewrite the fused post-processing kernel as a block-wide channel reduction.

**Claim.** (unlabeled). Prediction: fused_post_nhwc_kernel: 2.83 -> 1.8 ms; total 8.59 -> 7.56 ms; because four warps cooperate on each pixel instead of serially processing its channel groups in one warp..

**Evidence.** latency 8.59 -> 14.1 ms (0.61x vs parent 7.5); 14.4x T_SOL -> 23.7x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.8: 4 — minimize synchronization points in the post-processing kernel.

**Claim.** Minimize number of synchronization points. Prediction: fused_post_nhwc_kernel: 2.71 -> 2.15 ms; total 8.65 -> 8.09 ms; because it replaces ten per-warp shuffle operations with one warp-level reduction for the minimum and NaN propagation.

**Evidence.** latency 8.65 -> 8.51 ms (1.02x vs parent 6.1); 14.5x T_SOL -> 14.3x T_SOL; largest GPU-time changes: `fused_post_nhwc_kernel(float const*, float const*, float*, i` 2.71 -> 2.44 ms; `void cudnn::engines_precompiled::convertTensor_kernel<float,` 0.88 -> 0.88 ms; `void at::native::elementwise_kernel<128, 2, at::native::gpu_` 0.99 -> 0.99 ms.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.10: use FP16 autocast for the convolution

**Claim.** Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores. Prediction: cuDNN convolution: 3.4 -> 2.1 ms; total 8.65 -> 7.5 ms; because FP16 Tensor Cores provide higher throughput than the current TF32 path for the compute-bound convolution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.11: use FP16 Tensor Core convolution

**Claim.** (unlabeled). Prediction: cudnn_convolution: 3.4 -> 1.8 ms; total 8.65 -> 7.05 ms; because FP16 enables the A100’s higher-throughput Tensor Core path instead of TF32..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.12: Plan — use channels-last layout for the convolution and postprocessing

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.95 -> 5.83 ms; because it removes the convolution-output layout conversion before postprocessing while leaving the required input conversion in place..

**Evidence.** latency 8.66 -> 8.37 ms (1.03x vs parent 5.14); 14.5x T_SOL -> 14.1x T_SOL; largest GPU-time changes: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_a` 0.00 -> 3.84 ms; `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_o` 3.40 -> 0.00 ms; `void cudnn::engines_precompiled::nhwcToNchwKernel<float, flo` 3.12 -> 0.00 ms.

**Verdict: inconclusive.** faster, but the predicted target (3.12 ms) no longer appears in the profile (fused or replaced), so whether it got faster can't be told.

### 8.13: 8 — keep the convolution path in channels-last layout

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_convolution: 7.33 -> 3.4 ms; total 8.95 -> 5.83 ms; because the NHWC-to-NCHW output conversion is removed..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.14: channels-last layout to eliminate the convolution output transpose

**Claim.** (unlabeled). Prediction: cuDNN NHWC-to-NCHW output-conversion kernel: 3.12 -> 0 ms; total 8.66 -> 5.54 ms; because retaining the convolution output in channels-last format removes the profiled output transpose..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.15: coalesced memory access through channels-last layout (8)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: nhwcToNchwKernel: 3.12 -> 0 ms; total 8.66 -> 5.54 ms; because the custom post-processing kernel now consumes the NHWC convolution output directly, removing cuDNN’s costly output-layout conversion..

**Evidence.** latency 8.66 -> 8.72 ms (0.99x vs parent 5.14); 14.5x T_SOL -> 14.6x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).
