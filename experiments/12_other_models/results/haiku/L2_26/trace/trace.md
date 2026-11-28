# Optimization trace: Prob(kb-level2, 26)

Run: `/work/10692/ayuj/ls6/hitl-models/experiments/12_other_models/runs/haiku/L2_26`

| | |
|---|---|
| Search | 8 rounds finished (2 translate + 6 optimize), beam 4, 4 plans per kernel |
| Kernels generated | 113 (67 correct real CUDA, 0 correct but PyTorch only) |
| Reference | eager -, torch.compile - (median over this run's evals) |
| Best real-CUDA kernel | 5.3: 4.34 ms, **2.60x eager**, - torch.compile |
| Wall-clock | 175 min |

## Best kernel's path

Each step applies one plan to its parent. *Technique* is what the agent's plan says it applies (not verified). Speedups are latency ratios vs the starting code's latency in this run.

| Step | Kernel | Round | Technique (agent's claim) | Plan says | Latency | vs parent | vs reference |
|---|---|---|---|---|---|---|---|
| 0 | 0 | start | - | PyTorch reference | 11.30 ms | - | 1.00x |
| 1 | 1.0 | translate | translate to CUDA | Chosen optimization: fuse the memory-bound epilogue into one custom kernel | 7.46 ms | 1.51x | 1.51x |
| 2 | 2.6 | translate | Convert a PyTorch operation to inline CUDA C++ code | Diagnosis | 5.77 ms | 1.29x | 1.96x |
| 3 | 3.7 | optimize | (unlabeled) |  | 4.48 ms | 1.29x | 2.52x |
| 4 | 4.0 | optimize | Coalesce global memory accesses | Vectorize the epilogue's global-memory accesses (Optimization 2, coalesced/wide access) | 4.40 ms | 1.02x | 2.57x |
| 5 | 5.3 | optimize | Any other optimizations that you think are relevant | Enable cuDNN autotuning for the transposed-conv (dgrad) kernel | 4.34 ms | 1.01x | 2.60x |

## Every kernel

`kept` = selected for the beam (a parent for the next round).

| Kernel | Parent | Round | Technique (agent's claim) | Outcome | Latency | vs parent | kept |
|---|---|---|---|---|---|---|---|
| 0 | - | start | - | start (PyTorch reference) | 11.30 ms | - | yes |
| 1.0 | 0 | translate | translate to CUDA | correct (real CUDA) | 7.46 ms | 1.51x | yes |
| 1.1 | 0 | translate | translate to CUDA | correct (real CUDA) | 7.54 ms | 1.50x | yes |
| 1.2 | 0 | translate | translate to CUDA | correct (real CUDA) | 6.95 ms | 1.63x | yes |
| 1.3 | 0 | translate | translate to CUDA | correct (real CUDA) | 7.48 ms | 1.51x | yes |
| 2.0 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | wrong output or runtime error | - | - |  |
| 2.1 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | build / load failed | - | - |  |
| 2.2 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 4.55 ms | 1.53x | yes |
| 2.3 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | wrong output or runtime error | - | - |  |
| 2.4 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.86 ms | 1.27x | yes |
| 2.5 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.76 ms | 1.30x | yes |
| 2.6 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.77 ms | 1.29x | yes |
| 2.7 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.91 ms | 1.26x |  |
| 2.8 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 6.24 ms | 1.20x |  |
| 2.9 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 6.14 ms | 1.22x |  |
| 2.10 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | static check: other | - | - |  |
| 2.11 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.90 ms | 1.27x |  |
| 2.12 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.86 ms | 1.29x |  |
| 2.13 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.86 ms | 1.29x |  |
| 2.14 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | static check: other | - | - |  |
| 2.15 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 5.93 ms | 1.27x |  |
| 3.0 | 2.2 | optimize | Convert convolution operations to Tensor core GEMMs | static check: no CUDA kernel | - | - |  |
| 3.1 | 2.2 | optimize | Reorder operations or blocks of operations | correct (real CUDA) | 7.62 ms | 0.60x |  |
| 3.2 | 2.2 | optimize | (unlabeled) | static check: other | - | - |  |
| 3.3 | 2.5 | optimize | (unlabeled) | correct (real CUDA) | 4.74 ms | 1.22x |  |
| 3.4 | 2.5 | optimize | Use shared memory to reduce global memory bandwidth usage | correct (real CUDA) | 5.05 ms | 1.14x |  |
| 3.5 | 2.5 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 4.64 ms | 1.24x |  |
| 3.6 | 2.5 | optimize | Convert an operation to CUDA C++ code | correct (real CUDA) | 5.10 ms | 1.13x |  |
| 3.7 | 2.6 | optimize | (unlabeled) | correct (real CUDA) | 4.48 ms | 1.29x | yes |
| 3.8 | 2.6 | optimize | Use shared memory to reduce global memory bandwidth usage | correct (real CUDA) | 4.81 ms | 1.20x |  |
| 3.9 | 2.6 | optimize | Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout | static check: other | - | - |  |
| 3.10 | 2.6 | optimize | Coalesce global memory accesses | static check: other | - | - |  |
| 3.11 | 2.4 | optimize | (unlabeled) | correct (real CUDA) | 4.52 ms | 1.30x | yes |
| 3.12 | 2.4 | optimize | Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout | build / load failed | - | - |  |
| 3.13 | 2.4 | optimize | Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout | correct (real CUDA) | 4.49 ms | 1.31x | yes |
| 3.14 | 2.4 | optimize | Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout | correct (real CUDA) | 4.52 ms | 1.30x | yes |
| 4.0 | 3.7 | optimize | Coalesce global memory accesses | correct (real CUDA) | 4.40 ms | 1.02x | yes |
| 4.1 | 3.7 | optimize | Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | static check: no CUDA kernel | - | - |  |
| 4.2 | 3.7 | optimize | Use dedicated CUDA streams | static check: other | - | - |  |
| 4.3 | 3.7 | optimize | Substitute operations with equivalent operations that are faster | static check: other | - | - |  |
| 4.4 | 3.13 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.60 ms | 0.98x |  |
| 4.5 | 3.13 | optimize | Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores | wrong output or runtime error | - | - |  |
| 4.6 | 3.13 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 4.40 ms | 1.02x | yes |
| 4.7 | 3.13 | optimize | Use multiple CUDA streams to overlap computation and data movement | static check: other | - | - |  |
| 4.8 | 3.11 | optimize | Convert convolution operations to Tensor core GEMMs | static check: no CUDA kernel | - | - |  |
| 4.9 | 3.11 | optimize | (unlabeled) | correct (real CUDA) | 8.15 ms | 0.55x |  |
| 4.10 | 3.11 | optimize | (unlabeled) | correct (real CUDA) | 8.67 ms | 0.52x |  |
| 4.11 | 3.14 | optimize | (unlabeled) | static check: no CUDA kernel | - | - |  |
| 4.12 | 3.14 | optimize | Fuse kernels when possible to reduce kernel launch overhead | static check: other | - | - |  |
| 4.13 | 3.14 | optimize | Use multiple CUDA streams to overlap computation and data movement | wrong output or runtime error | - | - |  |
| 4.14 | 3.14 | optimize | Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | correct (real CUDA) | 4.48 ms | 1.01x | yes |
| 5.0 | 4.0 | optimize | (unlabeled) | correct (real CUDA) | 8.22 ms | 0.54x |  |
| 5.1 | 4.0 | optimize | Minimize global memory accesses | static check: other | - | - |  |
| 5.2 | 4.0 | optimize | Pipeline operations to better overlap computation and data movement | static check: other | - | - |  |
| 5.3 | 4.0 | optimize | Any other optimizations that you think are relevant | correct (real CUDA) | 4.34 ms | 1.01x | yes |
| 5.4 | 4.6 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 8.14 ms | 0.54x |  |
| 5.5 | 4.6 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | static check: no CUDA kernel | - | - |  |
| 5.6 | 4.6 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 6.18 ms | 0.71x |  |
| 5.7 | 4.6 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | static check: no CUDA kernel | - | - |  |
| 5.8 | 3.7 | optimize | Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores | wrong output or runtime error | - | - |  |
| 5.9 | 3.7 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | build / load failed | - | - |  |
| 5.10 | 3.7 | optimize | Pipeline operations to better overlap computation and data movement | static check: other | - | - |  |
| 5.11 | 3.7 | optimize | Minimize data movement | correct (real CUDA) | 8.67 ms | 0.52x |  |
| 5.12 | 4.14 | optimize | Convert an operation to optimized CUDA C++ code | correct (real CUDA) | 4.49 ms | 1.00x |  |
| 5.13 | 4.14 | optimize | Double buffering | static check: other | - | - |  |
| 5.14 | 4.14 | optimize | Convert an operation to CUDA C++ code | correct (real CUDA) | 8.11 ms | 0.55x |  |
| 5.15 | 4.14 | optimize | Convert convolution operations to Tensor core GEMMs | static check: no CUDA kernel | - | - |  |
| 6.0 | 5.3 | optimize | Pipeline operations to better overlap computation and data movement | static check: other | - | - |  |
| 6.1 | 5.3 | optimize | (unlabeled) | correct (real CUDA) | 5.91 ms | 0.73x |  |
| 6.2 | 5.3 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | static check: other | - | - |  |
| 6.3 | 4.0 | optimize | (unlabeled) | correct (real CUDA) | 4.48 ms | 0.98x |  |
| 6.4 | 4.0 | optimize | Minimize global memory accesses | static check: no CUDA kernel | - | - |  |
| 6.5 | 4.0 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | static check: other | - | - |  |
| 6.6 | 4.0 | optimize | Pipeline operations to better overlap computation and data movement | static check: other | - | - |  |
| 6.7 | 4.6 | optimize | (unlabeled) | correct (real CUDA) | 8.22 ms | 0.54x |  |
| 6.8 | 4.6 | optimize | Minimize global memory accesses | correct (real CUDA) | 8.14 ms | 0.54x |  |
| 6.9 | 4.6 | optimize | Use L2 persisting cache window to keep frequently reused tensors resident in L2 | static check: other | - | - |  |
| 6.10 | 4.6 | optimize | Use multiple CUDA streams to overlap computation and data movement | static check: no CUDA kernel | - | - |  |
| 6.11 | 3.7 | optimize | (unlabeled) | static check: no CUDA kernel | - | - |  |
| 6.12 | 3.7 | optimize | Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | correct (real CUDA) | 4.62 ms | 0.97x |  |
| 6.13 | 3.7 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.54 ms | 0.99x |  |
| 6.14 | 3.7 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.40 ms | 1.02x | yes |
| 7.0 | 5.3 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 8.26 ms | 0.53x |  |
| 7.1 | 5.3 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.48 ms | 0.97x |  |
| 7.2 | 5.3 | optimize | Minimize global memory accesses | static check: no CUDA kernel | - | - |  |
| 7.3 | 5.3 | optimize | Pipeline operations to better overlap computation and data movement | static check: other | - | - |  |
| 7.4 | 4.0 | optimize | Use multiple CUDA streams to overlap computation and data movement | static check: other | - | - |  |
| 7.5 | 4.0 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 8.33 ms | 0.53x |  |
| 7.6 | 4.0 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.54 ms | 0.97x |  |
| 7.7 | 4.0 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 8.26 ms | 0.53x |  |
| 7.8 | 4.6 | optimize | Minimize global memory accesses | correct (real CUDA) | 8.21 ms | 0.54x |  |
| 7.9 | 4.6 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 8.20 ms | 0.54x |  |
| 7.10 | 4.6 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 8.07 ms | 0.55x |  |
| 7.11 | 4.6 | optimize | Merge high-level operations | static check: no CUDA kernel | - | - |  |
| 7.12 | 6.14 | optimize | Merge high-level operations | correct (real CUDA) | 8.33 ms | 0.53x |  |
| 7.13 | 6.14 | optimize | Use multiple CUDA streams to overlap computation and data movement | static check: other | - | - |  |
| 7.14 | 6.14 | optimize | Substitute operations with equivalent operations that are faster | correct (real CUDA) | 4.57 ms | 0.96x |  |
| 7.15 | 6.14 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | static check: no CUDA kernel | - | - |  |
| 8.0 | 5.3 | optimize | (unlabeled) | correct (real CUDA) | 11.00 ms | 0.39x |  |
| 8.1 | 5.3 | optimize | Convert an operation to CUDA C++ code | correct (real CUDA) | 7.87 ms | 0.55x |  |
| 8.2 | 5.3 | optimize | Use compilation flags like -O3 and --use_fast_math when compiling CUDA code | static check: other | - | - |  |
| 8.3 | 5.3 | optimize | Use Tensor core GEMMs for GEMM-like operations | static check: no CUDA kernel | - | - |  |
| 8.4 | 4.0 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 8.08 ms | 0.54x |  |
| 8.5 | 4.0 | optimize | (unlabeled) | correct (real CUDA) | 13.00 ms | 0.34x |  |
| 8.6 | 4.0 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 7.98 ms | 0.55x |  |
| 8.7 | 4.0 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 4.40 ms | 1.00x |  |
| 8.8 | 4.6 | optimize | (unlabeled) | wrong output or runtime error | - | - |  |
| 8.9 | 4.6 | optimize | Use cuBLASLt, cuBLAS, or cuDNN for GEMM and convolution operations instead of custom kernels | correct (real CUDA) | 4.42 ms | 1.00x |  |
| 8.10 | 4.6 | optimize | Merge high-level operations | static check: no CUDA kernel | - | - |  |
| 8.11 | 4.6 | optimize | Minimize data movement | correct (real CUDA) | 8.11 ms | 0.54x |  |
| 8.12 | 6.14 | optimize | Use pointers to global memory rather than copying to shared memory | correct (real CUDA) | 4.64 ms | 0.95x |  |
| 8.13 | 6.14 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 8.25 ms | 0.53x |  |
| 8.14 | 6.14 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 4.48 ms | 0.98x |  |
| 8.15 | 6.14 | optimize | (unlabeled) | correct (real CUDA) | 8.31 ms | 0.53x |  |

## Techniques tried

Per menu item the agent claimed. *Faster* = correct real-CUDA kernel >2% faster than its parent.

| Technique (agent's claim) | Tried | Correct | Faster than parent | Best gain over parent |
|---|---|---|---|---|
| Convert a PyTorch operation to inline CUDA C++ code | 16 | 11 | 11 | 1.53x |
| translate to CUDA | 4 | 4 | 4 | 1.63x |
| (unlabeled) | 16 | 12 | 3 | 1.30x |
| Change tensor memory layout to the one library kernels are fastest with (e.g. channels_last / channels_last_3d for convolutions, so cuDNN avoids layout conversions and can use Tensor Core algorithms), keeping the custom CUDA kernels and adapting their indexing to the new layout | 4 | 2 | 2 | 1.31x |
| Use shared memory to reduce global memory bandwidth usage | 2 | 2 | 2 | 1.20x |
| Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | 2 | 2 | 2 | 1.24x |
| Convert an operation to CUDA C++ code | 3 | 3 | 1 | 1.13x |
| Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | 12 | 7 | 0 | 0.98x |
| Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | 8 | 7 | 0 | 1.02x |
| Use multiple CUDA streams to overlap computation and data movement | 5 | 0 | 0 | - |
| Minimize global memory accesses | 5 | 2 | 0 | 0.54x |
| Pipeline operations to better overlap computation and data movement | 5 | 0 | 0 | - |
| Convert convolution operations to Tensor core GEMMs | 3 | 0 | 0 | - |
| Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | 3 | 2 | 0 | 1.01x |
| Tile operations for optimal cache utilization | 3 | 3 | 0 | 0.55x |
| Merge high-level operations | 3 | 1 | 0 | 0.53x |
| Coalesce global memory accesses | 2 | 1 | 0 | 1.02x |
| Substitute operations with equivalent operations that are faster | 2 | 1 | 0 | 0.96x |
| Use PyTorch's tensor core APIs (torch.eval_backends.cuda.matmul.allow_tf32, torch.eval_backends.cudnn.allow_tf32, torch.amp) to enable Tensor Cores | 2 | 0 | 0 | - |
| Minimize data movement | 2 | 2 | 0 | 0.54x |
| Reorder operations or blocks of operations | 1 | 1 | 0 | 0.60x |
| Use dedicated CUDA streams | 1 | 0 | 0 | - |
| Fuse kernels when possible to reduce kernel launch overhead | 1 | 0 | 0 | - |
| Any other optimizations that you think are relevant | 1 | 1 | 0 | 1.01x |
| Convert an operation to optimized CUDA C++ code | 1 | 1 | 0 | 1.00x |
| Double buffering | 1 | 0 | 0 | - |
| Use L2 persisting cache window to keep frequently reused tensors resident in L2 | 1 | 0 | 0 | - |
| Use compilation flags like -O3 and --use_fast_math when compiling CUDA code | 1 | 0 | 0 | - |
| Use Tensor core GEMMs for GEMM-like operations | 1 | 0 | 0 | - |
| Use cuBLASLt, cuBLAS, or cuDNN for GEMM and convolution operations instead of custom kernels | 1 | 1 | 0 | 1.00x |
| Use pointers to global memory rather than copying to shared memory | 1 | 1 | 0 | 0.95x |

## Search tree

Bold border: best kernel's path. Green: correct real CUDA. Red: failed. Grey: correct but PyTorch only.

```mermaid
flowchart LR
  n0["0<br/>start<br/>11.3 ms"]
  n1_0["1.0<br/>translate to CUDA<br/>7.5 ms"]
  n0 --> n1_0
  n1_1["1.1<br/>translate to CUDA<br/>7.5 ms"]
  n0 --> n1_1
  n1_2["1.2<br/>translate to CUDA<br/>7.0 ms"]
  n0 --> n1_2
  n1_3["1.3<br/>translate to CUDA<br/>7.5 ms"]
  n0 --> n1_3
  n2_0["2.0<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_2 --> n2_0
  n2_1["2.1<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_2 --> n2_1
  n2_2["2.2<br/>Convert a PyTorch operation to inline <br/>4.5 ms"]
  n1_2 --> n2_2
  n2_3["2.3<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_2 --> n2_3
  n2_4["2.4<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_0 --> n2_4
  n2_5["2.5<br/>Convert a PyTorch operation to inline <br/>5.8 ms"]
  n1_0 --> n2_5
  n2_6["2.6<br/>Convert a PyTorch operation to inline <br/>5.8 ms"]
  n1_0 --> n2_6
  n2_7["2.7<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_0 --> n2_7
  n2_8["2.8<br/>Convert a PyTorch operation to inline <br/>6.2 ms"]
  n1_3 --> n2_8
  n2_9["2.9<br/>Convert a PyTorch operation to inline <br/>6.1 ms"]
  n1_3 --> n2_9
  n2_10["2.10<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_3 --> n2_10
  n2_11["2.11<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_3 --> n2_11
  n2_12["2.12<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_1 --> n2_12
  n2_13["2.13<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_1 --> n2_13
  n2_14["2.14<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_1 --> n2_14
  n2_15["2.15<br/>Convert a PyTorch operation to inline <br/>5.9 ms"]
  n1_1 --> n2_15
  n3_0["3.0<br/>Convert convolution operations to Tens<br/>x"]
  n2_2 --> n3_0
  n3_1["3.1<br/>Reorder operations or blocks of operat<br/>7.6 ms"]
  n2_2 --> n3_1
  n3_2["3.2<br/>?<br/>x"]
  n2_2 --> n3_2
  n3_3["3.3<br/>?<br/>4.7 ms"]
  n2_5 --> n3_3
  n3_4["3.4<br/>Use shared memory to reduce global mem<br/>5.0 ms"]
  n2_5 --> n3_4
  n3_5["3.5<br/>Arrange data access patterns to maximi<br/>4.6 ms"]
  n2_5 --> n3_5
  n3_6["3.6<br/>Convert an operation to CUDA C++ code<br/>5.1 ms"]
  n2_5 --> n3_6
  n3_7["3.7<br/>?<br/>4.5 ms"]
  n2_6 --> n3_7
  n3_8["3.8<br/>Use shared memory to reduce global mem<br/>4.8 ms"]
  n2_6 --> n3_8
  n3_9["3.9<br/>Change tensor memory layout to the one<br/>x"]
  n2_6 --> n3_9
  n3_10["3.10<br/>Coalesce global memory accesses<br/>x"]
  n2_6 --> n3_10
  n3_11["3.11<br/>?<br/>4.5 ms"]
  n2_4 --> n3_11
  n3_12["3.12<br/>Change tensor memory layout to the one<br/>x"]
  n2_4 --> n3_12
  n3_13["3.13<br/>Change tensor memory layout to the one<br/>4.5 ms"]
  n2_4 --> n3_13
  n3_14["3.14<br/>Change tensor memory layout to the one<br/>4.5 ms"]
  n2_4 --> n3_14
  n4_0["4.0<br/>Coalesce global memory accesses<br/>4.4 ms"]
  n3_7 --> n4_0
  n4_1["4.1<br/>Use Tensor Cores e.g. wmma APIs for mi<br/>x"]
  n3_7 --> n4_1
  n4_2["4.2<br/>Use dedicated CUDA streams<br/>x"]
  n3_7 --> n4_2
  n4_3["4.3<br/>Substitute operations with equivalent <br/>x"]
  n3_7 --> n4_3
  n4_4["4.4<br/>Choose optimal convolution algorithms <br/>4.6 ms"]
  n3_13 --> n4_4
  n4_5["4.5<br/>Use PyTorch's tensor core APIs torch.e<br/>x"]
  n3_13 --> n4_5
  n4_6["4.6<br/>Arrange data access patterns to maximi<br/>4.4 ms"]
  n3_13 --> n4_6
  n4_7["4.7<br/>Use multiple CUDA streams to overlap c<br/>x"]
  n3_13 --> n4_7
  n4_8["4.8<br/>Convert convolution operations to Tens<br/>x"]
  n3_11 --> n4_8
  n4_9["4.9<br/>?<br/>8.2 ms"]
  n3_11 --> n4_9
  n4_10["4.10<br/>?<br/>8.7 ms"]
  n3_11 --> n4_10
  n4_11["4.11<br/>?<br/>x"]
  n3_14 --> n4_11
  n4_12["4.12<br/>Fuse kernels when possible to reduce k<br/>x"]
  n3_14 --> n4_12
  n4_13["4.13<br/>Use multiple CUDA streams to overlap c<br/>x"]
  n3_14 --> n4_13
  n4_14["4.14<br/>Use Tensor Cores e.g. wmma APIs for mi<br/>4.5 ms"]
  n3_14 --> n4_14
  n5_0["5.0<br/>?<br/>8.2 ms"]
  n4_0 --> n5_0
  n5_1["5.1<br/>Minimize global memory accesses<br/>x"]
  n4_0 --> n5_1
  n5_2["5.2<br/>Pipeline operations to better overlap <br/>x"]
  n4_0 --> n5_2
  n5_3["5.3<br/>Any other optimizations that you think<br/>4.3 ms"]
  n4_0 --> n5_3
  n5_4["5.4<br/>Tile operations for optimal cache util<br/>8.1 ms"]
  n4_6 --> n5_4
  n5_5["5.5<br/>Reduce the number of passes over globa<br/>x"]
  n4_6 --> n5_5
  n5_6["5.6<br/>Reduce the number of passes over globa<br/>6.2 ms"]
  n4_6 --> n5_6
  n5_7["5.7<br/>Reduce the number of passes over globa<br/>x"]
  n4_6 --> n5_7
  n5_8["5.8<br/>Use PyTorch's tensor core APIs torch.e<br/>x"]
  n3_7 --> n5_8
  n5_9["5.9<br/>Reduce the number of passes over globa<br/>x"]
  n3_7 --> n5_9
  n5_10["5.10<br/>Pipeline operations to better overlap <br/>x"]
  n3_7 --> n5_10
  n5_11["5.11<br/>Minimize data movement<br/>8.7 ms"]
  n3_7 --> n5_11
  n5_12["5.12<br/>Convert an operation to optimized CUDA<br/>4.5 ms"]
  n4_14 --> n5_12
  n5_13["5.13<br/>Double buffering<br/>x"]
  n4_14 --> n5_13
  n5_14["5.14<br/>Convert an operation to CUDA C++ code<br/>8.1 ms"]
  n4_14 --> n5_14
  n5_15["5.15<br/>Convert convolution operations to Tens<br/>x"]
  n4_14 --> n5_15
  n6_0["6.0<br/>Pipeline operations to better overlap <br/>x"]
  n5_3 --> n6_0
  n6_1["6.1<br/>?<br/>5.9 ms"]
  n5_3 --> n6_1
  n6_2["6.2<br/>Choose optimal convolution algorithms <br/>x"]
  n5_3 --> n6_2
  n6_3["6.3<br/>?<br/>4.5 ms"]
  n4_0 --> n6_3
  n6_4["6.4<br/>Minimize global memory accesses<br/>x"]
  n4_0 --> n6_4
  n6_5["6.5<br/>Reduce the number of passes over globa<br/>x"]
  n4_0 --> n6_5
  n6_6["6.6<br/>Pipeline operations to better overlap <br/>x"]
  n4_0 --> n6_6
  n6_7["6.7<br/>?<br/>8.2 ms"]
  n4_6 --> n6_7
  n6_8["6.8<br/>Minimize global memory accesses<br/>8.1 ms"]
  n4_6 --> n6_8
  n6_9["6.9<br/>Use L2 persisting cache window to keep<br/>x"]
  n4_6 --> n6_9
  n6_10["6.10<br/>Use multiple CUDA streams to overlap c<br/>x"]
  n4_6 --> n6_10
  n6_11["6.11<br/>?<br/>x"]
  n3_7 --> n6_11
  n6_12["6.12<br/>Use Tensor Cores e.g. wmma APIs for mi<br/>4.6 ms"]
  n3_7 --> n6_12
  n6_13["6.13<br/>Choose optimal convolution algorithms <br/>4.5 ms"]
  n3_7 --> n6_13
  n6_14["6.14<br/>Choose optimal convolution algorithms <br/>4.4 ms"]
  n3_7 --> n6_14
  n7_0["7.0<br/>Reduce the number of passes over globa<br/>8.3 ms"]
  n5_3 --> n7_0
  n7_1["7.1<br/>Choose optimal convolution algorithms <br/>4.5 ms"]
  n5_3 --> n7_1
  n7_2["7.2<br/>Minimize global memory accesses<br/>x"]
  n5_3 --> n7_2
  n7_3["7.3<br/>Pipeline operations to better overlap <br/>x"]
  n5_3 --> n7_3
  n7_4["7.4<br/>Use multiple CUDA streams to overlap c<br/>x"]
  n4_0 --> n7_4
  n7_5["7.5<br/>Tile operations for optimal cache util<br/>8.3 ms"]
  n4_0 --> n7_5
  n7_6["7.6<br/>Choose optimal convolution algorithms <br/>4.5 ms"]
  n4_0 --> n7_6
  n7_7["7.7<br/>Reduce the number of passes over globa<br/>8.3 ms"]
  n4_0 --> n7_7
  n7_8["7.8<br/>Minimize global memory accesses<br/>8.2 ms"]
  n4_6 --> n7_8
  n7_9["7.9<br/>Reduce the number of passes over globa<br/>8.2 ms"]
  n4_6 --> n7_9
  n7_10["7.10<br/>Reduce the number of passes over globa<br/>8.1 ms"]
  n4_6 --> n7_10
  n7_11["7.11<br/>Merge high-level operations<br/>x"]
  n4_6 --> n7_11
  n7_12["7.12<br/>Merge high-level operations<br/>8.3 ms"]
  n6_14 --> n7_12
  n7_13["7.13<br/>Use multiple CUDA streams to overlap c<br/>x"]
  n6_14 --> n7_13
  n7_14["7.14<br/>Substitute operations with equivalent <br/>4.6 ms"]
  n6_14 --> n7_14
  n7_15["7.15<br/>Reduce the number of passes over globa<br/>x"]
  n6_14 --> n7_15
  n8_0["8.0<br/>?<br/>11.0 ms"]
  n5_3 --> n8_0
  n8_1["8.1<br/>Convert an operation to CUDA C++ code<br/>7.9 ms"]
  n5_3 --> n8_1
  n8_2["8.2<br/>Use compilation flags like -O3 and --u<br/>x"]
  n5_3 --> n8_2
  n8_3["8.3<br/>Use Tensor core GEMMs for GEMM-like op<br/>x"]
  n5_3 --> n8_3
  n8_4["8.4<br/>Choose optimal convolution algorithms <br/>8.1 ms"]
  n4_0 --> n8_4
  n8_5["8.5<br/>?<br/>13.0 ms"]
  n4_0 --> n8_5
  n8_6["8.6<br/>Tile operations for optimal cache util<br/>8.0 ms"]
  n4_0 --> n8_6
  n8_7["8.7<br/>Choose optimal convolution algorithms <br/>4.4 ms"]
  n4_0 --> n8_7
  n8_8["8.8<br/>?<br/>x"]
  n4_6 --> n8_8
  n8_9["8.9<br/>Use cuBLASLt, cuBLAS, or cuDNN for GEM<br/>4.4 ms"]
  n4_6 --> n8_9
  n8_10["8.10<br/>Merge high-level operations<br/>x"]
  n4_6 --> n8_10
  n8_11["8.11<br/>Minimize data movement<br/>8.1 ms"]
  n4_6 --> n8_11
  n8_12["8.12<br/>Use pointers to global memory rather t<br/>4.6 ms"]
  n6_14 --> n8_12
  n8_13["8.13<br/>Reduce the number of passes over globa<br/>8.2 ms"]
  n6_14 --> n8_13
  n8_14["8.14<br/>Reduce the number of passes over globa<br/>4.5 ms"]
  n6_14 --> n8_14
  n8_15["8.15<br/>?<br/>8.3 ms"]
  n6_14 --> n8_15
  classDef ok fill:#d4edda,stroke:#2e7d32
  classDef bad fill:#f8d7da,stroke:#c62828
  classDef py fill:#e9ecef,stroke:#6c757d
  classDef path stroke-width:4px
  class n0 ok
  class n1_0 ok
  class n1_1 ok
  class n1_2 ok
  class n1_3 ok
  class n2_0 bad
  class n2_1 bad
  class n2_2 ok
  class n2_3 bad
  class n2_4 ok
  class n2_5 ok
  class n2_6 ok
  class n2_7 ok
  class n2_8 ok
  class n2_9 ok
  class n2_10 bad
  class n2_11 ok
  class n2_12 ok
  class n2_13 ok
  class n2_14 bad
  class n2_15 ok
  class n3_0 bad
  class n3_1 ok
  class n3_2 bad
  class n3_3 ok
  class n3_4 ok
  class n3_5 ok
  class n3_6 ok
  class n3_7 ok
  class n3_8 ok
  class n3_9 bad
  class n3_10 bad
  class n3_11 ok
  class n3_12 bad
  class n3_13 ok
  class n3_14 ok
  class n4_0 ok
  class n4_1 bad
  class n4_2 bad
  class n4_3 bad
  class n4_4 ok
  class n4_5 bad
  class n4_6 ok
  class n4_7 bad
  class n4_8 bad
  class n4_9 ok
  class n4_10 ok
  class n4_11 bad
  class n4_12 bad
  class n4_13 bad
  class n4_14 ok
  class n5_0 ok
  class n5_1 bad
  class n5_2 bad
  class n5_3 ok
  class n5_4 ok
  class n5_5 bad
  class n5_6 ok
  class n5_7 bad
  class n5_8 bad
  class n5_9 bad
  class n5_10 bad
  class n5_11 ok
  class n5_12 ok
  class n5_13 bad
  class n5_14 ok
  class n5_15 bad
  class n6_0 bad
  class n6_1 ok
  class n6_2 bad
  class n6_3 ok
  class n6_4 bad
  class n6_5 bad
  class n6_6 bad
  class n6_7 ok
  class n6_8 ok
  class n6_9 bad
  class n6_10 bad
  class n6_11 bad
  class n6_12 ok
  class n6_13 ok
  class n6_14 ok
  class n7_0 ok
  class n7_1 ok
  class n7_2 bad
  class n7_3 bad
  class n7_4 bad
  class n7_5 ok
  class n7_6 ok
  class n7_7 ok
  class n7_8 ok
  class n7_9 ok
  class n7_10 ok
  class n7_11 bad
  class n7_12 ok
  class n7_13 bad
  class n7_14 ok
  class n7_15 bad
  class n8_0 ok
  class n8_1 ok
  class n8_2 bad
  class n8_3 bad
  class n8_4 ok
  class n8_5 ok
  class n8_6 ok
  class n8_7 ok
  class n8_8 bad
  class n8_9 ok
  class n8_10 bad
  class n8_11 ok
  class n8_12 ok
  class n8_13 ok
  class n8_14 ok
  class n8_15 ok
  class n0,n1_0,n2_6,n3_7,n4_0,n5_3 path
```

## Step details

### Step 1: 0 -> 1.0, translate to CUDA (1.51x vs parent)

Code change: +96 / -15 lines ([step_1.diff](step_1.diff)). The agent's plan (before its code):

> ## Chosen optimization: fuse the memory-bound epilogue into one custom kernel
> 
> This is operator fusion, not a one-to-one op replacement. The cuDNN transposed convolution stays as it is. The three elementwise steps after it (`x + add_input`, `hardswish(x)`, and the multiply) are fused into a single vectorized CUDA kernel. That kernel reads the conv output and `add_input` once and writes the result once, so no intermediate tensors go to DRAM.
> 
> ### Why this is the largest gap
> 
> - The output tensor is 128×64×32³ floats ≈ 1.07 GB. Every elementwise pass over it moves about 2–3 GB through DRAM.
> - The eager epilogue runs `add` (≈2.3 ms), `hardswish` (≈1.5 ms), `mul` (≈2.3 ms), and `add_` (≈2.2 ms). That is about 8.4 ms of GPU time, roughly 64% of the 13.07 ms profile, and each pass is already at ~88% of DRAM peak.
> - Fused, the epilogue needs one read of the conv output, one read of `add_input`, and one write: about 3.2 GB, or ≈2.3 ms at 1381 GB/s. That removes roughly 5–6 ms of GPU time.
> 
> ### Math
> 
> With `t = conv + add`, `hardswish(t) = t · clamp(t+3, 0, 6) / 6`, so `t · hardswish(t) = t² · clamp(t+3, 0, 6) / 6`. The kernel computes this directly, which is numerically equivalent to the original up to float rounding.
> 
> ### Implementation details
> 
> - `float4` loads and stores (4 elements per thread) for coalesced, full-width DRAM access.
> - A grid-stride loop on the vectorized body, plus a scalar tail kernel for any leftover elements.
> - The unused `self.bias` parameter is kept so the module's state dict and initialization are unchanged. The original forward never used it, so the output is unchanged.
> 
> ### Code

### Step 2: 1.0 -> 2.6, Convert a PyTorch operation to inline CUDA C++ code (1.29x vs parent)

Code change: +67 / -32 lines ([step_2.diff](step_2.diff)). The agent's plan (before its code):

> ## Diagnosis
> 
> The profile shows `aten::add_` at 2.19 ms (22% of GPU time), but the code has no explicit `add_` call. It comes from `nn.ConvTranspose3d`, which defaults to `bias=True`. PyTorch applies that bias as a separate full-tensor `add_` pass over the 128×64×32³ output (about 1.07 GB read and 1.07 GB written) after cuDNN produces the convolution. The custom epilogue already fuses the `add_input` term, so the bias add is the only remaining extra pass over the output. Its traffic is about 2.1 GB of DRAM movement, which is roughly the 2.19 ms measured.
> 
> ## Optimization: convert the bias-add into the existing inline CUDA epilogue
> 
> Keep the `nn.ConvTranspose3d` parameters so initialization and state are unchanged, but call the convolution without a bias. Pass the per-channel bias into the custom kernel, which computes `t = conv + bias[c] + add`, followed by `t * hardswish(t)`. This removes the separate `add_` pass entirely.
> 
> ### Kernel changes (inline CUDA)
> 
> 1. **Add a bias pointer and channel mapping.** Pass `const float* bias`, `C_out`, and `DHW = D_out*H_out*W_out` to the vec4 and tail kernels. For a flat NCDHW index `e`, the channel is `(e / DHW) % C_out`.
> 2. **Vector path.** Require `DHW % 4 == 0` (true here: 32768) so each `float4` lies in one channel. Compute `ch` once per float4 with 32-bit unsigned arithmetic, since numel is about 2.7e8 and fits in 32 bits. Load `b = __ldg(bias + ch)` and use `epi(cv.x + b, av.x)` for each component. The kernel is DRAM-bound, so the integer division is hidden by memory latency.
> 3. **Tail path.** Compute `ch` per element the same way and add `bias[ch]`.
> 4. **Host checks.** Add `TORCH_CHECK` for bias being CUDA, float32, contiguous, and of size `C_out`, and for `DHW % 4 == 0`. Pass `bias.data_ptr<float>()` to both launches.
> 5. **Signature.** Change the exported function to `fused_bias_add_hardswish_mul(conv, add, bias)` and update `cpp_src` to match.
> 
> ### Python changes in `ModelNew`
> 
> - Keep `self.conv_transpose = nn.ConvTranspose3d(...)` with its default `bias=True`, so the bias parameter exists and is initialized as before. Keep `self.bias` as is.
> - In `forward`, call the convolution with no bias:

### Step 3: 2.6 -> 3.7, (unlabeled) (1.29x vs parent)

Code change: +76 / -91 lines ([step_3.diff](step_3.diff)). The agent's plan (before its code):

> 

### Step 4: 3.7 -> 4.0, Coalesce global memory accesses (1.02x vs parent)

Code change: +67 / -37 lines ([step_4.diff](step_4.diff)). The agent's plan (before its code):

> ## Plan: Vectorize the epilogue's global-memory accesses (Optimization 2, coalesced/wide access)
> 
> **Bottleneck.** The epilogue kernel, `nhwc_to_nchw_epi_kernel`, takes 2.60 ms of the 5.87 ms profile (44%). It moves three 1.07 GB tensors (conv read, `add` read, `out` write), so it is bandwidth-bound. Its scalar 4-byte accesses are coalesced across a warp but are issued one float at a time, so the LSU issues many small requests. That keeps DRAM at 86% of peak and leaves little headroom. The cuDNN dgrad kernel is the other large cost, but it is closed-source and I am not changing it in this phase.
> 
> **Change.** Keep the tile-transpose structure and the math, and switch every global access in the epilogue to 128-bit `float4` transactions. The `add` read and `out` write are along the spatial axis, which is contiguous in NCDHW, and S = 32768 is divisible by 4, so no tail handling is needed. C = 64 is also divisible by 4.
> 
> 1. **Load phase (NDHWC `conv`).** Channels are contiguous, so each thread loads one `float4` of 4 consecutive channels at a fixed spatial index. A 32-channel row is then 8 `float4` loads, which the block covers with 8 threads along x. Each `float4` is scattered into `tile[s][c..c+3]` in shared memory.
> 2. **Store phase (NCDHW `add` and `out`).** Each thread handles 4 consecutive spatial positions `s..s+3` for one channel `c`. It reads `tile[s+k][c-c0]` for k = 0..3, computes `t = tile + bias[c] + add` and the hardswish product, and writes one `float4` to `out`. The `add` read is also a `float4`.
> 3. **Block shape.** Change the launch to `block(8, 32)` (256 threads) with `grid((S+31)/32, (C+31)/32, N)`. Keep `tile[32][33]` padding and check shared-memory bank conflicts in Nsight Compute.
> 4. **Alignment.** Add `TORCH_CHECK` for 16-byte alignment of the three data pointers and for `S % 4 == 0`, so the vector path is always valid for this problem shape. Keep the bias load as `__ldg`.
> 
> **Expected effect.** Fewer, wider memory instructions raise effective DRAM throughput from about 86% toward roughly 95% of peak. Since the kernel already sits close to its traffic limit, the gain is moderate, not a 2x. Numerics are unchanged, since the arithmetic order per element is identical and only the access width changes.
> 
> **Files touched.** Only the CUDA source string of `fused_nhwc_epi_ext`. `ModelNew.forward` and the `load_inline` call stay the same.
> 
> Prediction: nhwc_to_nchw_epi_kernel: 2.60 ms -> 2.15 ms; total 5.87 ms -> 5.42 ms; because scalar 4-byte global loads and stores in the epilogue leave the kernel issuing many small memory requests and under-using DRAM bandwidth.

### Step 5: 4.0 -> 5.3, Any other optimizations that you think are relevant (1.01x vs parent)

Code change: +5 / -0 lines ([step_5.diff](step_5.diff)). The agent's plan (before its code):

> ## Plan: Enable cuDNN autotuning for the transposed-conv (dgrad) kernel
> 
> **Optimization chosen:** #14, another relevant optimization. Set `torch.backends.cudnn.benchmark = True` in `ModelNew.__init__` so cuDNN selects the fastest dgrad algorithm for this exact shape instead of using its heuristic pick.
> 
> ### Diagnosis
> 
> - **Epilogue (`nhwc_to_nchw_epi_v4_kernel`, 2.29 ms):** Already near its floor. It runs at 89% of DRAM peak, and its traffic (read conv 1.07 GB, read add 1.07 GB, write out 1.07 GB) is about 3.2 GB, or roughly 2.3 ms at 1381 GB/s. Further tuning of the kernel has little room. The only big reduction would be fusing it into the convolution, which needs a TF32 tensor-core kernel and is out of scope for this phase.
> - **Transposed conv (`sm80_xmma_dgrad_implicit_gemm...`, 2.31 ms):** This is the largest gap. The tensor pipe is only 23% active, occupancy is 13%, and the kernel uses 227 registers per thread. That pattern suggests the heuristically chosen tile/stage configuration is not a good fit for this shape (N=128, C 32→64, 16³→32³, stride 2, k=3).
> - **Layout copies (`direct_copy` 0.18 ms, `convertTensor` 0.12 ms):** These are small, and this phase does not target them.
> 
> ### Changes
> 
> 1. In `ModelNew.__init__`, add `torch.backends.cudnn.benchmark = True`. This is a global setting, so it can also go at module import time.
> 2. On the first forward call, cuDNN times candidate dgrad algorithms for the fixed input shape and caches the winner. That cost falls in warmup, not steady-state latency.
> 3. Leave the forward path unchanged: the channels-last input conversion, the `conv_transpose3d` call, and the `fused_ext.fused_nhwc_epi_v4_cuda` epilogue stay as they are. The custom CUDA kernel is still called every forward, so the rule requiring a `__global__` kernel is satisfied.
> 4. Keep `allow_tf32` at its default (True). Turning TF32 off would drop the conv to FP32 peak (18 TFLOP/s), which is slower than the current path.
> 
> ### Expected effect and risk
> 
> - Only the dgrad kernel selection changes. The epilogue and the numerical semantics are unchanged, aside from possible tiny TF32 rounding differences from a different algorithm, which stay within tolerance.
> - The gain depends on whether a better-suited algorithm exists for this shape. If the benchmark keeps the same kernel, the change is neutral. The autotune cost is one-time and happens during warmup.
> 
> Prediction: nhwc dgrad conv kernel (sm80_xmma_dgrad_implicit_gemm): 2.31 ms -> ~1.8 ms; total 4.96 ms -> ~4.45 ms; because the transposed-conv kernel runs at 13% occupancy and 23% tensor-pipe utilization with a heuristically selected configuration.

