# Why each kernel change worked (or didn't): Prob(kb-level3, 8)

GPU: NVIDIA A100-PCIE-40GB. Measured DRAM 1378 GB/s; dense FP32 / TF32 / FP16 18 / 129 / 256 TFLOP/s.

Speed of light: T_SOL = 0.152 ms (38.9 GFLOP, 135 MB, compute-bound).

Best kernel 2.14: 3.23 ms = 5% of speed of light.

Verdicts: confirmed 6, failed 107, refuted 3.

## Changes

### 2.14: Convert the residual addition followed immediately by the final ReLU into one inline CUDA kernel. The current code la... (best path)

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.23 ms (1.27x vs parent 0); 27.0x T_SOL -> 21.3x T_SOL; largest GPU-time changes: `void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512` 1.62 -> 2.44 ms; `sm80_xmma_fprop_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 0.43 -> 0.77 ms; `add_relu_kernel(float const*, float const*, float*, long)` 0.00 -> 0.31 ms; counters: void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread; void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.0: The main optimization is to keep the entire convolutional path in channels-last (NHWC) memory format. This lets cuDNN...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 1.1: Plan — fuse the residual addition and final ReLU in one inline CUDA kernel.

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.4 ms (1.21x vs parent 0); 27.0x T_SOL -> 22.4x T_SOL; largest GPU-time changes: `void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512` 1.62 -> 2.44 ms; `sm80_xmma_fprop_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 0.43 -> 0.77 ms; `residual_relu_kernel(float const*, float const*, float*, lon` 0.00 -> 0.31 ms; counters: void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread; void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.2: fuse the residual add and final ReLU in one CUDA kernel

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.43 ms (1.20x vs parent 0); 27.0x T_SOL -> 22.6x T_SOL; largest GPU-time changes: `void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512` 1.62 -> 2.44 ms; `sm80_xmma_fprop_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 0.43 -> 0.77 ms; `residual_add_relu_kernel(float*, float const*, long)` 0.00 -> 0.30 ms; counters: void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread; void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 1.3: Apply one optimization: replace the final PyTorch residual addition and ReLU with a single inline CUDA kernel. The cu...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.25 ms (1.26x vs parent 0); 27.0x T_SOL -> 21.4x T_SOL; largest GPU-time changes: `void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512` 1.62 -> 2.44 ms; `sm80_xmma_fprop_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 0.43 -> 0.77 ms; `fused_add_relu_kernel(float const*, float const*, float*, lo` 0.00 -> 0.31 ms; counters: void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.54 ms, DRAM 46% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread; void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.54 ms, DRAM 47% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.0: The largest avoidable cost is the three BatchNorm calls, which account for most of the profiled GPU time. Replace tho...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.1: Replace the three BatchNorm2d calls with an inline CUDA implementation. In training mode, a first kernel computes per...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.2: The largest avoidable cost is the three BatchNorm2d calls. I would replace those PyTorch operations with inline CUDA ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.3: Apply only optimization 1: replace the three BatchNorm operations with inline CUDA code. The profile shows BatchNorm ...

**Claim.** Convert a PyTorch operation to inline CUDA C++ code. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.4: The largest avoidable cost is the three BatchNorm calls. Replace them with custom CUDA BatchNorm kernels: compute per...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.5: The largest reported cost is batch normalization, accounting for 55% of GPU time. Replace the three BatchNorm2d calls...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.6: The largest removable cost is the three cuDNN BatchNorm calls. Replace them with custom CUDA BatchNorm kernels: one f...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.7: Replace the three BatchNorm2d calls with one inline-CUDA batch-normalization implementation. For training mode, compu...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.8: replace the three BatchNorm2d calls with an inline CUDA batch-normalization implementation. In training mode, it comp...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.9: The largest avoidable cost is the three cuDNN BatchNorm calls and their separate activation/residual work. This versi...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.10: Replace the three BatchNorm2d forward calls with an inline CUDA implementation. For training, one kernel computes per...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.11: The main target is the three BatchNorm calls: they account for most of the profiled GPU time. Replace them with a cus...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.12: The main inefficiency is the separate BatchNorm and pointwise kernels. I would use one inline CUDA extension to fuse ...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 2.13: fuse the pointwise residual operations in inline CUDA

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.25 ms (1.26x vs parent 0); 27.0x T_SOL -> 21.4x T_SOL; largest GPU-time changes: `void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512` 1.62 -> 2.44 ms; `void at::native::vectorized_elementwise_kernel<4, at::native` 0.37 -> 0.00 ms; `sm80_xmma_fprop_implicit_gemm_indexed_tf32f32_tf32f32_f32_nh` 0.43 -> 0.77 ms; counters: void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread; void cudnn::bn_fw_tr_1C11_kernel_NCHW<float, float, int, 512, 1, 1, 1>(cudnnTensorStruc...: 0.53 ms, DRAM 45% of peak, SM 8%, occupancy 25%, tensor pipe 0%, L1 hit 0%, L2 hit 49%, 40 registers/thread.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 2.15: Use one custom CUDA kernel to fuse the residual addition and final ReLU. The current code launches separate GPU opera...

**Claim.** translate to CUDA. (No Prediction line in the plan.)

**Evidence.** latency 4.11 -> 3.51 ms (1.17x vs parent 0); 27.0x T_SOL -> 23.1x T_SOL.

**Verdict: confirmed.** faster than its parent (the plan named no target to check).

### 3.0: change the tensor memory layout to channels-last.

**Claim.** (unlabeled). Prediction: cudnn_batch_norm: 2.44 -> 0.9 ms; total 3.23 -> 1.95 ms; because channels-last avoids costly NCHW batch-normalization execution and layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.1: Plan — apply optimization 6: use a channels-last memory layout throughout the block. The profile shows BatchNorm and ...

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: cudnn_batch_norm` and NCHW-to-NHWC conversion: 2.44 -> 0.9 ms; total 3.23 -> 1.7 ms; because channels-last avoids the costly NCHW layout path and its conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.2: use channels-last layout throughout the block. The profile shows an NCHW-to-NHWC conversion kernel, while the convolu...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm` and `aten::cudnn_convolution: 3.91 -> 3.1 ms; total 3.23 -> 2.55 ms; because channels-last avoids NCHW/NHWC layout conversions and gives cuDNN a layout better suited to the convolution and batch-normalization paths..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.3: improve memory coalescing with channels-last layout. The profile’s largest cost is aten::cudnnbatchnorm at 2.44 ms, w...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.05 ms; total 3.23 -> 1.85 ms; because channels-last improves the dominant batch-normalization memory access pattern and avoids NCHW-to-NHWC layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.4: Apply optimization 9: keep the convolution and batch-normalization tensors in channels-last memory format. The profil...

**Claim.** (unlabeled). Prediction: batch normalization (`aten::cudnn_batch_norm`): 2.44 -> 1.05 ms; total 3.25 -> 1.85 ms; because channels-last avoids the slow NCHW batch-normalization path and reduces layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.5: convert BatchNorm to a custom CUDA operation (optimization 1).

**Claim.** Convert an operation to optimized CUDA C++ code. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.25 -> 2.36 ms; because the custom CUDA BatchNorm reduces the repeated low-occupancy normalization cost..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.6: keep the residual block in channels-last memory format. The profile shows cuDNN convolution using an NHWC path that i...

**Claim.** (unlabeled). Prediction: cuDNN convolution plus NCHW-to-NHWC conversion: 1.7 -> 1.2 ms; total 3.25 -> 2.75 ms; because keeping activations channels-last avoids the profiled layout-conversion overhead and aligns the block with cuDNN’s NHWC path.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.7: Plan — use channels-last layout (optimization 13)

**Claim.** Any other optimizations that you think are relevant. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.8 ms; total 3.25 -> 2.6 ms; because the channels-last layout reduces NCHW batch-normalization and layout-conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.8: The selected optimization is channels-last memory layout. cuDNN is spending time on NCHW batch normalization and layo...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.1 ms; total 3.25 -> 2.1 ms; because channels-last activations avoid repeated NCHW batch-normalization and layout-conversion costs.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.9: use channels-last memory format throughout the convolution paths. The profile shows an NCHW-to-NHWC conversion and su...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.25 -> 2.35 ms; because channels-last avoids the NCHW layout conversion and improves the memory access pattern used by the batch-normalization and convolution paths..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.10: change the convolution and activation layout to channels-last. The profile shows a large cost in aten::cudnnbatchnorm...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.3 ms; total 3.25 -> 2.2 ms; because channels-last activations enable faster cuDNN paths and avoid NCHW layout-conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.11: Apply optimization 9: use a channels-last memory layout throughout the block. The profile shows an NCHW-to-NHWC conve...

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: cuDNN batch normalization kernels: 2.44 -> 1.35 ms; total 3.25 -> 2.05 ms; because channels-last removes the NCHW-oriented normalization path and its associated layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.12: This replaces the three BatchNorm calls with a custom cooperative, single-kernel batch-normalization path. In trainin...

**Claim.** (unlabeled). Prediction: BatchNorm forwards (including the first ReLU): 2.44 -> 1 ms; total 3.4 -> 1.96 ms; because a cooperative reduction-and-normalization kernel removes the dominant BatchNorm work and the separate first ReLU kernel.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.13: keep the model’s 4D tensors in channels-last format

**Claim.** (unlabeled). (The plan's Prediction line is not in the expected format.)

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 3.14: 10 — keep the convolution path in channels-last memory format. The profile shows a large NCHW batch-normalization cos...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.1 ms; total 3.4 -> 2.1 ms; because keeping activations channels-last targets the costly NCHW batch-normalization path and avoids layout conversions between convolutions..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 3.15: 12, memory coalescing. Use channels-last layout throughout the convolutions and batch-normalization layers. The curre...

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.3 ms; total 3.4 -> 2.2 ms; because consistent channels-last access should reduce NCHW layout overhead and improve coalescing for the batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.0: 12 — Minimize data movement

**Claim.** Minimize data movement. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.23 -> 1.99 ms; because the channels-last layout removes the slow NCHW BatchNorm path and avoids repeated layout conversion traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.1: keep the feature maps in channels-last format throughout the block. Convert the input once, store the convolution wei...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.8 ms; total 3.23 -> 2.6 ms; because consistent channels-last layout reduces format conversion and improves cuDNN’s feature-map access pattern..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.2: use channels-last layout throughout the block

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 0.85 ms; total 3.23 -> 1.85 ms; because channels-last avoids the slow NCHW batch-normalization path and reduces layout conversions.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.3: keep the model’s activations in channels-last format

**Claim.** (unlabeled). Prediction: batch-normalization/layout path: 2.44 -> 1.55 ms; total 3.23 -> 2.34 ms; because it avoids repeated NCHW-to-NHWC repacking and improves access locality for the batch-normalization and convolution path.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.4: keep activations in channels-last memory format

**Claim.** (unlabeled). Prediction:  cuDNN batch normalization: 2.44 -> 1.4 ms; total 3.25 -> 2.2 ms; because channels-last activations let cuDNN avoid the slower NCHW batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.5: fold each inference-time BatchNorm into its preceding convolution

**Claim.** (unlabeled). Prediction: three `aten::cudnn_batch_norm` calls: 2.44 -> 0 ms.

**Evidence.** latency 3.25 -> 3.25 ms (1.00x vs parent 1.3); 21.4x T_SOL -> 21.4x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 4.6: use channels-last memory format throughout the convolutional path. The profile shows cuDNN doing NCHW-to-NHWC convers...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 1.47 -> 1.05 ms; total 3.25 -> 2.8 ms; because channels-last avoids layout conversion and gives cuDNN a consistent layout for the convolution path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.7: fuse evaluation-mode BatchNorm into custom CUDA kernels.

**Claim.** (unlabeled). Prediction: standalone `aten::cudnn_batch_norm` path: 2.44 -> 0.35 ms; total 3.25 -> 1.6 ms; because the three standalone BatchNorm passes are replaced by affine work fused into the activation and residual CUDA kernels.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.8: 15 — use channels-last layout for the convolution and batch-normalization path.

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cudnn::bn_fw_tr_1C11_kernel_NCHW` (channels-last batch-normalization path): 2.44 -> 1.35 ms; total 3.25 -> 2.2 ms; because channels-last avoids the NCHW-oriented batch-normalization path and reduces layout conversions in the convolution block..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.9: 15 — use channels-last data layout.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm` and associated layout conversions: 2.44 -> 1.25 ms; total 3.25 -> 2 ms; because channels-last avoids repeated NCHW/NHWC conversions and lets cuDNN use the NHWC path throughout the block..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.10: 13 — let cuDNN use native channels-last convolution and batch-normalization kernels. The profile shows substantial NC...

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.6 ms; total 3.25 -> 2.4 ms; because native channels-last access reduces the layout-conversion overhead and improves the bandwidth-bound batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.11: use channels-last (NHWC) memory format for the convolution and batch-normalization path. The profile shows batch norm...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.25 -> 2.35 ms; because channels-last enables more efficient cuDNN processing and removes the NCHW layout-conversion bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.12: use FP16 Tensor Cores for the convolutions

**Claim.** (unlabeled). Prediction: convolution kernels: 1.48 -> 0.8 ms; total 3.4 -> 2.72 ms; because the convolutions move from the slower TF32 Tensor Core path to the higher-throughput FP16 Tensor Core path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.13: Plan — use channels-last memory layout

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 0.9 ms; total 3.4 -> 1.9 ms; because channels-last access reduces the NCHW batch-normalization memory-access bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 4.14: merge low-level operations (optimization 12). The inference profile shows batch normalization taking 2.44 ms, with se...

**Claim.** Merge low-level operations. Prediction: BatchNorm and activation/residual path: 2.44 -> 0.55 ms; total 3.4 -> 2 ms; because fusing the three standalone BatchNorms with adjacent operations removes repeated full-tensor passes and launch overhead.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 4.15: minimize data movement by keeping the convolution/normalization pipeline in channels-last format. The profile shows a...

**Claim.** Minimize data movement. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.75 ms; total 3.4 -> 2.6 ms; because keeping activations channels-last avoids layout conversions and lets cuDNN process the pipeline without repeatedly changing formats..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.0: keep the entire block in channels-last memory format. The profile shows aten::cudnnbatchnorm as the largest cost, and...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.25 ms; total 3.23 -> 2.05 ms; because channels-last activations enable cuDNN’s NHWC batch-normalization path and avoid repeated layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.1: minimize data movement with channels-last throughout

**Claim.** Minimize data movement. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.45 ms; total 3.23 -> 2.3 ms; because channels-last reduces the NCHW batch-normalization memory cost and avoids layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.2: Apply optimization 5: keep activations in channels-last memory format. The profile shows aten::cudnnbatchnorm—specifi...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.05 ms; total 3.23 -> 1.85 ms; because channels-last removes the costly NCHW batch-normalization path and avoids layout conversions between block operations..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.3: optimize memory layout and access patterns (6)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.1 ms; total 3.23 -> 1.9 ms; because the channels-last layout enables a faster batch-normalization path and avoids repeated NCHW-to-NHWC conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.4: 6 — select the cuDNN convolution path using channels-last layout

**Claim.** Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size. Prediction: NCHW cuDNN convolution/BN layout path: 3.91 -> 2.8 ms; total 3.25 -> 2.5 ms; because channels-last avoids internal layout conversions and enables cuDNN’s NHWC kernels..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.5: 14 — use a contiguous channels-last layout. The profile shows NCHW batch-normalization kernels account for 2.44 ms, a...

**Claim.** (unlabeled). Prediction: cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.25 -> 2 ms; because channels-last avoids the slow NCHW batch-normalization path and reduces layout conversion overhead.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.6: The most promising targeted change is to keep the entire residual block in channels-last (NHWC) format. The profile s...

**Claim.** (unlabeled). Prediction: batch-normalization and layout-conversion path: 2.67 -> 2 ms; total 3.25 -> 2.55 ms; because keeping intermediates channels-last avoids NCHW/NHWC conversion and enables layout-native cuDNN execution..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.7: Plan — use channels-last layout throughout

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.85 ms; total 3.25 -> 2.66 ms; because keeping activations channels-last reduces layout-conversion overhead and improves the repeated batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.8: 22 — use channelslast throughout the convolution block. Convert the input once and store the module’s 4D parameters i...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_batch_norm: 2.44 -> 0.9 ms; total 3.25 -> 1.7 ms; because keeping activations channels-last avoids repeated NCHW/NHWC conversions and the slower NCHW batch-normalization path.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.9: minimize redundant global-memory traffic with channels-last layout

**Claim.** Minimize global memory accesses. Prediction: cuDNN batch-normalization and layout-conversion path: 2.44 -> 1.55 ms; total 3.25 -> 2.35 ms; because keeping intermediates channels-last removes repeated layout conversion and improves memory access for the batch-normalization path.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.10: Plan — apply optimization 14: use channels-last memory layout.

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.8 ms; total 3.25 -> 2.5 ms; because channels-last removes repeated layout-conversion overhead and improves the memory access pattern for the dominant BatchNorm work.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.11: 3 — use a channels-last layout for better cache and memory access

**Claim.** Tile operations for optimal cache utilization. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.75 ms; total 3.25 -> 2.4 ms; because channels-last avoids NCHW-to-NHWC rearrangement and improves memory access for the bandwidth-limited batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.12: 12, use channels-last storage throughout the convolutional path. The profile shows substantial BatchNorm time and an ...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.4 -> 2.2 ms; because channels-last avoids the NCHW-oriented BatchNorm path and repeated layout conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.13: use channels-last memory format throughout the model. The profile shows cuDNN layout-conversion work and NCHW convolu...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution` plus layout-conversion work: 1.71 -> 1.1 ms; total 3.4 -> 2.79 ms; because channels-last avoids cuDNN’s NCHW-to-NHWC conversion and gives convolution kernels a layout suited to tensor-core execution..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 5.14: The largest measured bottleneck is BatchNorm: it accounts for 2.44 ms of GPU time. In inference, each BatchNorm is an...

**Claim.** (unlabeled). Prediction: BatchNorm kernels: 2.44 -> 0 ms; total 3.4 -> 1 ms; because baking fixed running-statistics transforms into convolution parameters removes the dominant runtime BatchNorm work..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 5.15: Plan — apply optimization 23: use channels-last throughout the convolutional block. The profile shows substantial tim...

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN batch normalization: 2.44 -> 1.05 ms; total 3.4 -> 1.9 ms; because consistent channels-last layout avoids layout conversions and enables faster cuDNN kernels..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.0: keep the residual block in channels-last memory format

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.35 ms; total 3.23 -> 2.14 ms; because keeping activations channels-last avoids repeated NCHW/NHWC layout conversions and lets cuDNN use channels-last kernels..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.1: The dominant inefficiency is that the block runs in NCHW format: cuDNN spends substantial time in batch normalization...

**Claim.** (unlabeled). Prediction: cudnn_batch_norm: 2.44 -> 0.55 ms; total 3.23 -> 1.55 ms; because channels-last avoids the costly NCHW batch-normalization path and reduces layout-conversion overhead.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.2: keep the residual block in channels-last format

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.65 ms; total 3.23 -> 2.4 ms; because keeping the block channels-last reduces NCHW-oriented batch-normalization traffic and layout reorders.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.3: use channels-last layout throughout the residual block.

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.35 ms; total 3.23 -> 2.2 ms; because channels-last gives BatchNorm a more efficient layout and removes NCHW/NHWC conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.4: 13 — keep the feature maps in channels-last memory format. The profile shows NCHW batch-normalization kernels dominat...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.5 ms; total 3.25 -> 2.3 ms; because channels-last avoids the inefficient NCHW batch-normalization path and layout conversion.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.5: use channels-last storage for the convolution and batch-normalization path. The profile shows NCHW batch normalizatio...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.25 -> 2.36 ms; because channels-last avoids the NCHW batch-normalization path and reduces layout-conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.6: convert the batch-normalization forward operations to custom CUDA code. Batch normalization is the largest cost in th...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.35 ms; total 3.25 -> 2.16 ms; because the custom CUDA implementation reduces batch-normalization intermediate traffic and fuses its pointwise consumers..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.7: 8 — improve memory coalescing with channels-last layout.

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: aten::cudnn_batch_norm: 2.44 -> 1 ms; total 3.25 -> 1.8 ms; because channels-last removes the NCHW layout penalty across the repeated batch-normalization and cuDNN operations**.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.8: use channels-last layout throughout the residual block

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_batch_norm: 2.44 -> 0.75 ms; total 3.25 -> 1.55 ms; because channels-last avoids the slow NCHW batch-normalization and layout-conversion path while enabling cuDNN’s channels-last kernels..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.9: convert the model’s convolutional path to channels-last memory format. This targets the NCHW batch-normalization cost...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.3 ms; total 3.25 -> 2 ms; because channels-last avoids costly layout conversions and enables more efficient cuDNN batch-normalization and convolution paths..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.10: 18 — use channels-last memory format. Convert the input and module weights to channels-last so cuDNN can use that lay...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.1 ms; total 3.25 -> 1.8 ms; because channels-last reduces the costly NCHW batch-normalization path and avoids repeated layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.11: Plan — use channels-last layout for the convolution path (optimization 10)

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_convolution` plus NCHW-to-NHWC conversion: 1.7 -> 1.35 ms; total 3.25 -> 2.9 ms; because the channels-last path avoids the explicit layout reformat and gives cuDNN coalesced access in its preferred layout..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 6.12: use multiple CUDA streams to overlap the downsample branch

**Claim.** (unlabeled). Prediction: downsample branch on the critical path (effective): 0.9 -> 0.3 ms; total 3.4 -> 2.8 ms; because the shortcut convolution and BatchNorm can overlap the main branch instead of extending its serial critical path.

**Evidence.** none (no measured latency).

**Verdict: failed.** static check: other.

### 6.13: use channels-last throughout the model

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm` and the NCHW-to-NHWC conversion: 2.44 -> 1 ms; total 3.4 -> 2 ms; because the channels-last path removes the NCHW batch-normalization and layout-conversion bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.14: enable FP16 autocast for convolution Tensor Cores

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 1.48 -> 0.75 ms; total 3.4 -> 2.7 ms; because convolution work moves from TF32 to faster FP16 Tensor Cores while the BatchNorm cost remains largely unchanged..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 6.15: The main optimization is to keep the entire residual block in channels-last memory format. The profile shows a costly...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.1 ms; total 3.4 -> 2.05 ms; because maintaining channels-last removes NCHW layout conversions and avoids the slower NCHW batch-normalization path.

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.0: use channelslast throughout the model

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 0.9 ms; total 3.23 -> 1.7 ms; because channels-last avoids the slow NCHW batch-normalization paths and the associated layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.1: use channels-last memory format throughout.

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.3 ms; total 3.23 -> 2.1 ms; because channels-last access improves the dominant batch-normalization work and avoids the NCHW-to-NHWC conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.2: use channels-last (NHWC) memory format throughout. The profile shows an NCHW-to-NHWC conversion and slow NCHW batch-n...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.23 -> 2.3 ms; because channels-last avoids NCHW layout conversions and enables more efficient cuDNN layouts..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.3: use channelslast throughout (12)

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.23 -> 1.95 ms; because keeping activations channels-last avoids layout conversions and improves the dominant batch-normalization access pattern..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.4: The largest opportunity is the three training-mode BatchNorm calls: they account for 2.44 ms in the profile, and thei...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.25 -> 2.01 ms; because the fused CUDA BatchNorm path removes separate activation and residual epilogue passes and their feature-map traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.5: The largest opportunity is the three training-mode BatchNorm calls. The code below replaces them with a custom one-CT...

**Claim.** (unlabeled). Prediction: cuDNN BatchNorm and the final residual BN/add/ReLU sequence: 2.44 -> 0.35 ms; total 3.25 -> 1.15 ms; because it removes separate low-occupancy BatchNorm passes and intermediate normalized branch outputs..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.6: keep the residual block in channels-last format. The profile shows NCHW batch normalization and convolution dominatin...

**Claim.** (unlabeled). Prediction: NCHW batch normalization and convolution: 3.25 -> 2.35 ms; total 3.25 -> 2.35 ms; because the channels-last layout removes the layout conversion and enables more efficient cuDNN paths for the dominant convolution and batch-normalization work..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.7: Apply optimization 10: minimize data movement with a channels-last layout throughout the model.

**Claim.** Minimize data movement. Prediction: NCHW batch-normalization/layout path: 2.44 -> 1.5 ms; total 3.25 -> 2.3 ms; because the channels-last path avoids NCHW-oriented batch normalization and redundant layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.8: 9 — arrange data access to improve coalescing and reduce layout conversions.

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.15 ms; total 3.25 -> 1.95 ms; because channels-last storage reduces the bandwidth cost of the NCHW batch-normalization path and avoids internal layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.9: Plan — apply optimization 9: use a channels-last layout for the convolution path. The profile shows cuDNN layout-conv...

**Claim.** Use Tensor core GEMMs for GEMM-like operations. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.7 ms; total 3.25 -> 2.4 ms; because the channels-last path reduces cuDNN layout-conversion overhead and improves the layout used by the batch-normalization and convolution kernels..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.10: channels-last memory layout. The profile shows an NCHW-to-NHWC conversion kernel, while the convolution and batch-nor...

**Claim.** (unlabeled). Prediction: NCHW-to-NHWC conversion: 0.23 -> 0.03 ms; total 3.25 -> 3.05 ms; because keeping intermediate activations channels-last reduces repeated layout conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.11: The selected optimization is 16: use a channels-last memory layout. The profile shows NCHW batch normalization is the...

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.25 -> 2.35 ms; because channels-last avoids the NCHW-to-NHWC conversion and gives cuDNN a more efficient layout for the dominant batch-normalization work..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.12: use channels-last (NHWC) throughout the residual block

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.7 ms; total 3.4 -> 2.5 ms; because channels-last removes the NCHW batch-normalization path and avoids cuDNN layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.13: coalesce global memory accesses using channels-last layout. The profile shows batch normalization dominates at 2.44 m...

**Claim.** Coalesce global memory accesses. Prediction: aten::cudnn_batch_norm: 2.44 -> 1 ms; total 3.4 -> 2 ms; because channels-last access avoids the inefficient NCHW batch-normalization path and its layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 7.14: Use channels-last memory format as the single optimization. The profile shows NCHW batch normalization and an NCHW-to...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.65 ms; total 3.4 -> 2.8 ms; because channels-last activations reduce NCHW batch-normalization and layout-conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 7.15: 12 — use a channels-last layout to improve memory access. The profile shows NCHW batch-normalization kernels taking 2...

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.55 ms; total 3.4 -> 2.5 ms; because channels-last improves the BatchNorm access pattern and avoids intermediate NCHW/NHWC layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.0: Plan — apply optimization 13: use channels-last layout throughout

**Claim.** Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding. Prediction: aten::cudnn_batch_norm: 2.44 -> 0.9 ms; total 3.23 -> 1.9 ms; because the channels-last layout reduces slow NCHW batch-normalization and format-conversion overhead.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.1: The main target is the three BatchNorm passes. In evaluation mode, BatchNorm with fixed running statistics can be fol...

**Claim.** (unlabeled). Prediction: BatchNorm forward kernels: 2.44 -> 0 ms; total 3.23 -> 1.45 ms; because folding fixed-statistics BatchNorm into the convolutions removes three full normalization passes..

**Evidence.** latency 3.23 -> 3.26 ms (0.99x vs parent 2.14); 21.3x T_SOL -> 21.5x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.2: The largest avoidable cost is the three batch-normalization passes. In inference mode, each BatchNorm is a fixed per-...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 0 ms; total 3.23 -> 1.45 ms; because folding fixed-statistics BatchNorm into the convolutions removes three separate normalization passes..

**Evidence.** latency 3.23 -> 3.23 ms (1.00x vs parent 2.14); 21.3x T_SOL -> 21.3x T_SOL.

**Verdict: refuted.** not faster than its parent (beyond the 3% noise band).

### 8.3: store activations and convolution weights in channels-last format. The profile shows substantial time in NCHW batch n...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.15 ms; total 3.23 -> 1.95 ms; because channels-last reduces the costly NCHW batch-normalization and layout-conversion work..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.4: 10, memory coalescing. Store the convolution weights and intermediate activations in channels-last format so cuDNN ca...

**Claim.** Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.25 -> 2.1 ms; because channels-last accesses reduce the poorly coalesced NCHW batch-normalization work and avoid the profiled NCHW-to-NHWC conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.5: 19 — use channels-last storage throughout.

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.25 ms; total 3.25 -> 2.05 ms; because channels-last avoids the costly NCHW batch-normalization path and the profiled NCHW-to-NHWC conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.6: Use FP16 autocast for the convolutions so cuDNN can use A100 FP16 Tensor Cores, while converting the residual branche...

**Claim.** (unlabeled). Prediction: aten::cudnn_convolution: 1.47 -> 0.85 ms; total 3.25 -> 2.63 ms; because FP16 Tensor Core execution reduces the convolution bottleneck’s compute time..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.7: use channels-last (NHWC) memory layout throughout the convolutions and batch-normalization layers. The profile shows ...

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.7 ms; total 3.25 -> 2.51 ms; because channels-last activations reduce the NCHW batch-normalization and layout-conversion overhead..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.8: 17 — use channels-last layout

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: cuDNN BatchNorm kernels: 2.44 -> 1.2 ms; total 3.25 -> 2 ms; because the channels-last path reduces the costly NCHW batch-normalization work and avoids layout conversions..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.9: The largest removable cost is the three evaluation-mode BatchNorm passes. With fixed running statistics, each BatchNo...

**Claim.** (unlabeled). Prediction: BatchNorm passes: 2.44 -> 0 ms; total 3.25 -> 0.9 ms; because folding fixed-statistics BatchNorm into each preceding convolution removes the standalone normalization kernels and their intermediate memory passes.

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.10: use channels-last memory layout for the convolution and BatchNorm path

**Claim.** (unlabeled). Prediction: NCHW cuDNN BatchNorm kernels: 2.44 -> 1.3 ms; total 3.25 -> 2 ms; because the channels-last layout gives cuDNN a better-coalesced BatchNorm path..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.11: merge high-level operations (optimization 8) by folding evaluation-mode BatchNorm into each preceding convolution.

**Claim.** Merge high-level operations. Prediction: aten::cudnn_batch_norm: 2.44 -> 0 ms; total 3.25 -> 1.49 ms; because folding removes the memory-bound BatchNorm passes and their intermediate-tensor traffic..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.12: keep the model’s activations in channels-last format

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.05 ms; total 3.4 -> 2 ms; because keeping activations channels-last reduces the repeated NCHW batch-normalization and layout-conversion bottleneck..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.13: 9 — store the feature maps in channels-last memory format. The profile shows NCHW batch-normalization kernels taking ...

**Claim.** Ensure data is stored in contiguous memory blocks. Prediction: aten::cudnn_batch_norm: 2.44 -> 0.95 ms; total 4.42 -> 2.5 ms; because channels-last avoids the costly NCHW batch-normalization path and the associated layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.

### 8.14: use channels-last layout to improve cuDNN memory access

**Claim.** (unlabeled). Prediction: aten::cudnn_batch_norm: 2.44 -> 1.4 ms; total 3.4 -> 2.4 ms; because channels-last improves the bandwidth-limited NCHW batch-normalization access pattern and avoids repeated layout conversion..

**Evidence.** none (no measured latency).

**Verdict: failed.** build / load failed.

### 8.15: use channels-last throughout the convolution path

**Claim.** Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout. Prediction: aten::cudnn_batch_norm: 2.44 -> 1.2 ms; total 3.4 -> 2.2 ms; because channels-last avoids the NCHW-to-NHWC conversion and improves memory access for the convolution and batch-normalization path..

**Evidence.** none (no measured latency).

**Verdict: failed.** wrong output or runtime error.
